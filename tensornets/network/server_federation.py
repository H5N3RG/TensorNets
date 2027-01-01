"""Broker federation client, background loop, and artifact transfer route."""
import hashlib
import json
import os
import re
import secrets
import socket
import threading
import time
import urllib.error
import urllib.request
from urllib.parse import urlparse

from flask import Response, request

import broker
import config
import server_auth
import server_openai
import server_state
import server_training
import server_uploads
from tensornets.network import server_workers


def _default_http_json(method, url, payload=None, headers=None, timeout=10):
    hdrs = dict(headers or {})
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as ex:
        raw = ex.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw) if raw.strip() else {"error": str(ex)}
        except ValueError:
            body = {"error": raw or str(ex)}
        return ex.code, body


def advertised_index_runs():
    """Summarize this Coordinator's open/running local run for the Broker index.

    Only safe scalars are reported: run id, status, parameter count and expert slot
    occupancy. No corpus names, paths, worker names or addresses are included.
    """
    import core
    with server_state.lock:
        rid = server_state.active_run_id
        if not rid:
            return []
        try:
            meta = server_training.load_run_meta(rid)
            rdir = server_training.run_dir_for(rid)
        except (ValueError, OSError):
            return []
        training = meta["training"]
        n_exp = len(training["experts"])
        if n_exp == 0:
            return []  # dense runs have no federatable expert slots
        jobs = [j for j in [*server_state.jobs.values(), *server_state.active.values()] if isinstance(j, dict)]
        run_jobs = [j for j in jobs if j.get("run_id", rid) == rid]
        busy_slots = {j.get("slot") for j in run_jobs if j.get("type") == "expert"}
        running = bool(run_jobs) or bool(server_state.merge_running)
    occupied = 0
    for i in range(n_exp):
        done = False
        try:
            done = (rdir / f"expert{i}.pt").is_file()
        except OSError:
            done = False
        if done or i in busy_slots:
            occupied += 1
    try:
        params = int(core.count_parameters(training)["total"])
    except Exception:
        params = 0
    free = max(0, n_exp - occupied)
    if not running and free == 0:
        return []
    return [{
        "run_id": rid,
        "status": "running" if running else "open",
        "model_parameters": params,
        "slots_total": n_exp,
        "slots_occupied": occupied,
        "slots_free": free,
    }]


class FederationClient:
    """Outbound Coordinator -> Broker client and lease-token registry."""

    def __init__(self, http_fn=None):
        self._lock = threading.RLock()
        self._http = http_fn or _default_http_json
        self.network_id = None
        self.registered_broker_url = ""
        self.last_heartbeat = None
        self.last_error = ""
        self.pending_leases = {}
        self.active_leases = {}
        self.requested_runs = {}
        self.lease_tokens = {}  # token -> {run_id, lease_id, expires_at}

    def reset_registration(self):
        with self._lock:
            self.network_id = None
            self.registered_broker_url = ""
            self.last_error = ""
            self.last_heartbeat = None

    def _broker_endpoint(self):
        with server_state.lock:
            brk = dict(server_state.settings["broker"])
            url = config.active_broker_url(server_state.settings)
            net_name = brk.get("network_name") or socket.gethostname()
            adv = f"http://{server_state.settings['network']['advertise_host']}:{server_state.active_address['port']}"
        return url, brk, net_name, adv

    def is_configured(self):
        with server_state.lock:
            if not server_state.settings["roles"].get("coordinator"):
                return False
            brk = server_state.settings["broker"]
            if not brk.get("enabled"):
                return False
            url = config.active_broker_url(server_state.settings)
            tok = brk.get("token", "")
        if not url:
            return False
        if tok:
            return True
        return server_state.radar_manager.get_outbound_auth(url) is not None

    def _call(self, method, path, payload=None):
        url, brk, _, _ = self._broker_endpoint()
        if not url:
            raise ValueError("No active Broker URL is configured.")
        tok = brk.get("token", "")
        peer_auth = server_state.radar_manager.get_outbound_auth(url)
        headers = {}
        if peer_auth is not None:
            headers["X-Peer-Id"] = peer_auth[0]
            headers["X-Peer-Secret"] = peer_auth[1]
        elif tok:
            headers["X-Broker-Token"] = tok
        else:
            raise ValueError("Broker is not authenticated: connect via Radar & Firewall or configure a broker token.")
        full_url = f"{url}{path}"
        code, data = self._http(method, full_url, payload=payload, headers=headers)
        if code >= 400:
            msg = data.get("error", f"Broker HTTP {code}") if isinstance(data, dict) else f"Broker HTTP {code}"
            raise RuntimeError(msg)
        return data

    def register_lease_token(self, run_id, lease_id, token, expires_at=None):
        if not token or not run_id:
            return
        with self._lock:
            self.lease_tokens[token] = {
                "run_id": run_id,
                "lease_id": lease_id,
                "expires_at": expires_at or (time.time() + 3600),
            }

    def authorize_lease_token(self, run_id, provided_token):
        if not isinstance(provided_token, str) or not provided_token:
            return False
        now = time.time()
        with self._lock:
            for tok, info in list(self.lease_tokens.items()):
                if info.get("expires_at", 0) < now:
                    del self.lease_tokens[tok]
                    continue
                if info["run_id"] == run_id and secrets.compare_digest(tok.encode("utf-8"), provided_token.encode("utf-8")):
                    return True
        return False

    def register(self):
        url, brk, net_name, adv = self._broker_endpoint()
        payload = {
            "name": net_name,
            "advertise_url": adv,
            "inference_base_url": f"{adv}/v1",
            "inference_models": server_openai.advertised_inference_models(),
            "capabilities": server_workers.aggregate_worker_capabilities(),
            "share_capacity": bool(brk.get("share_capacity", True)),
            "max_concurrent_leases": int(brk.get("max_concurrent_leases", 2)),
            "runs": advertised_index_runs(),
        }
        with self._lock:
            if self.network_id and self.registered_broker_url == url:
                payload["network_id"] = self.network_id
        try:
            res = self._call("POST", "/api/broker/v1/networks/register", payload)
            with self._lock:
                self.network_id = res["network_id"]
                self.registered_broker_url = url
                self.last_heartbeat = time.time()
                self.last_error = ""
            server_state.event("Federation", f"Registered network {net_name} ({self.network_id}) with {url}")
            return res
        except Exception as ex:
            with self._lock:
                self.last_error = str(ex)
            raise

    def heartbeat(self):
        url, brk, _, adv = self._broker_endpoint()
        with self._lock:
            nid = self.network_id
            reg_url = self.registered_broker_url
        if not nid or reg_url != url:
            self.register()
            with self._lock:
                nid = self.network_id
        payload = {
            "advertise_url": adv,
            "inference_base_url": f"{adv}/v1",
            "inference_models": server_openai.advertised_inference_models(),
            "capabilities": server_workers.aggregate_worker_capabilities(),
            "share_capacity": bool(brk.get("share_capacity", True)),
            "max_concurrent_leases": int(brk.get("max_concurrent_leases", 2)),
            "runs": advertised_index_runs(),
        }
        try:
            res = self._call("POST", f"/api/broker/v1/networks/{nid}/heartbeat", payload)
        except Exception as ex:
            with self._lock:
                self.last_error = str(ex)
            raise
        pending = res.get("pending_leases") or []
        active_list = res.get("active_leases") or []
        with self._lock:
            self.last_heartbeat = time.time()
            self.last_error = ""
            self.pending_leases = {l["lease_id"]: l for l in pending}
            self.active_leases = {l["lease_id"]: l for l in active_list}
            for l in pending + active_list:
                self.register_lease_token(l.get("run_id"), l.get("lease_id"), l.get("lease_token"), l.get("expires_at"))
        if brk.get("auto_accept_leases"):
            for l in pending:
                try:
                    self.accept_lease(l["lease_id"])
                except Exception as ex:
                    server_state.event("Federation", f"Auto-accept failed for {l['lease_id']}: {ex}", "WARN")
        return res

    def request_run(self, *, training=None, requested_slots=None, resource_requirements=None, artifacts=None, include_requester=False):
        with server_state.lock:
            t_spec = training if training is not None else server_state.settings["training"]
        t_spec = config.validate_training(t_spec)
        with self._lock:
            nid = self.network_id or ""
        payload = {
            "requester_network_id": nid,
            "training": t_spec,
            "arch_hash": config.arch_hash(t_spec),
            "include_requester": bool(include_requester),
        }
        if requested_slots is not None:
            payload["requested_slots"] = requested_slots
        if resource_requirements is not None:
            payload["resource_requirements"] = resource_requirements
        if artifacts is not None:
            payload["artifacts"] = artifacts
        res = self._call("POST", "/api/broker/v1/runs/request", payload)
        with self._lock:
            self.requested_runs[res["run_id"]] = res
            for l in res.get("leases") or []:
                self.register_lease_token(res["run_id"], l.get("lease_id"), l.get("lease_token"), l.get("expires_at"))
        server_state.event("Federation", f"Requested federated run {res['run_id']} ({res.get('status')})")
        return res

    def accept_lease(self, lease_id):
        res = self._call("POST", f"/api/broker/v1/leases/{lease_id}/accept", {})
        lease = res.get("lease")
        if lease:
            with self._lock:
                self.pending_leases.pop(lease_id, None)
                self.active_leases[lease_id] = lease
                self.register_lease_token(lease.get("run_id"), lease_id, lease.get("lease_token"), lease.get("expires_at"))
        server_state.event("Federation", f"Accepted lease {lease_id}")
        return res

    def decline_lease(self, lease_id, reason=""):
        res = self._call("POST", f"/api/broker/v1/leases/{lease_id}/decline", {"reason": reason})
        with self._lock:
            self.pending_leases.pop(lease_id, None)
            self.active_leases.pop(lease_id, None)
        server_state.event("Federation", f"Declined lease {lease_id}")
        return res

    def report_lease_status(self, lease_id, status, metrics=None):
        payload = {"status": status}
        if metrics is not None:
            payload["metrics"] = metrics
        res = self._call("POST", f"/api/broker/v1/leases/{lease_id}/status", payload)
        lease = res.get("lease")
        if lease:
            with self._lock:
                if status in ("done", "failed"):
                    self.active_leases.pop(lease_id, None)
                else:
                    self.active_leases[lease_id] = lease
        return res

    def register_artifact(self, run_id, descriptor):
        return self._call("POST", f"/api/broker/v1/runs/{run_id}/artifacts", descriptor)

    def fetch_broker_runs(self):
        return self._call("GET", "/api/broker/v1/runs")

    def discover_inference_models(self):
        return self._call("GET", "/api/broker/v1/inference/models")

    def fetch_index(self):
        """Fetch the Broker index; returns (http_code, body). code 0 means connection failure."""
        url, brk, _, _ = self._broker_endpoint()
        if not url:
            raise ValueError("No active Broker URL is configured.")
        tok = brk.get("token", "")
        peer_auth = server_state.radar_manager.get_outbound_auth(url)
        headers = {}
        if peer_auth is not None:
            headers["X-Peer-Id"] = peer_auth[0]
            headers["X-Peer-Secret"] = peer_auth[1]
        elif tok:
            headers["X-Broker-Token"] = tok
        else:
            return 401, {"error": "not authenticated"}
        try:
            return self._http("GET", f"{url}/api/broker/v1/index", payload=None, headers=headers, timeout=6)
        except Exception:
            return 0, {"error": "unreachable"}

    def broker_index_for_ui(self):
        """Structured, token-free Broker index status for the Network -> Broker panel."""
        with server_state.lock:
            coordinator = bool(server_state.settings["roles"].get("coordinator"))
            enabled = bool(server_state.settings["broker"].get("enabled"))
            local_broker = bool(server_state.settings["roles"].get("broker", False))
            url = config.active_broker_url(server_state.settings)
            has_token = bool(server_state.settings["broker"].get("token", ""))
        empty_index = broker.sanitize_index({})
        outbound = server_state.radar_manager.public_state().get("outbound") or []
        pending_broker = next(
            (l for l in outbound if l.get("status") == "pending" and (l.get("resolved_role") == "broker" or (url and l.get("target_address") == url))),
            None,
        )
        approved_broker = next(
            (l for l in outbound if l.get("status") == "approved" and (l.get("resolved_role") == "broker" or (url and l.get("target_address") == url))),
            None,
        )
        if coordinator and enabled and url:
            has_auth = has_token or (server_state.radar_manager.get_outbound_auth(url) is not None)
            if not has_auth:
                if pending_broker:
                    return {
                        "state": "unreachable",
                        "source": "broker",
                        "reason": "approval_pending",
                        "can_activate_broker": False,
                        "message": "Broker connection is awaiting approval on the remote instance.",
                        "index": empty_index,
                    }
                return {
                    "state": "unreachable",
                    "source": "broker",
                    "reason": "no_credentials",
                    "can_activate_broker": False,
                    "message": "No credentials configured for the active Broker. Connect via Connections or add a broker token under Security & Access.",
                    "index": empty_index,
                }
            code, data = self.fetch_index()
            if code == 200 and isinstance(data, dict) and isinstance(data.get("networks"), list):
                index = broker.sanitize_index(data)
                if not index["networks"]:
                    return {"state": "empty", "source": "broker", "reason": "", "can_activate_broker": False,
                            "message": "The Broker is reachable, but no networks are registered yet.", "index": index}
                return {"state": "ok", "source": "broker", "reason": "", "can_activate_broker": False, "message": "", "index": index}
            reason = "unreachable"
            if code in (401, 403):
                reason = "no_credentials"
                msg = "The Broker rejected this Coordinator's credentials."
            elif code == 404:
                msg = "The Broker does not offer an index (it may run an older TensorNets version)."
            elif code == 409:
                reason = "remote_broker_disabled"
                msg = "The Broker role is disabled on the configured Broker."
            elif code and code >= 400:
                msg = f"The Broker returned an error (HTTP {int(code)})."
            elif code and code != 200:
                msg = f"Unexpected Broker response (HTTP {int(code)})."
            else:
                msg = "The Broker could not be reached (connection failed or timed out)."
            return {"state": "unreachable", "source": "broker", "reason": reason, "can_activate_broker": False, "message": msg, "index": empty_index}
        if local_broker:
            index = broker.sanitize_index(server_state.broker_service.index())
            if not index["networks"]:
                return {"state": "empty", "source": "local_broker", "reason": "", "can_activate_broker": False,
                        "message": "This instance's Broker has no registered networks yet.", "index": index}
            return {"state": "ok", "source": "local_broker", "reason": "", "can_activate_broker": False, "message": "", "index": index}
        can_activate = bool(coordinator and not enabled and (approved_broker is not None or (url and has_token)))
        if not coordinator:
            reason = "coordinator_off"
            msg = "No Broker configured: the coordinator role is disabled on this instance."
        elif pending_broker is not None:
            reason = "approval_pending"
            msg = "No Broker configured: connection is awaiting approval on the remote Broker."
        elif (url or approved_broker is not None) and not enabled:
            reason = "disconnected"
            msg = "No Broker configured: the Broker connection is disconnected."
        else:
            reason = "no_broker"
            msg = "No Broker configured. Connect to a Broker under Network → Connections."
        return {
            "state": "no_broker",
            "source": "none",
            "reason": reason,
            "can_activate_broker": can_activate,
            "message": msg,
            "index": empty_index,
        }

    def status(self):
        url, brk, net_name, _ = self._broker_endpoint()
        with self._lock:
            return {
                "configured": self.is_configured(),
                "broker_url": url,
                "network_name": net_name,
                "network_id": self.network_id,
                "registered": bool(self.network_id and self.registered_broker_url == url),
                "last_heartbeat": self.last_heartbeat,
                "last_error": self.last_error,
                "pending_leases": list(self.pending_leases.values()),
                "active_leases": list(self.active_leases.values()),
                "requested_runs": list(self.requested_runs.values()),
            }


def run_federation_loop(stop):
    """Periodic outbound heartbeat loop when Coordinator federation is enabled."""
    while not stop.is_set():
        if server_state.federation.is_configured():
            try:
                server_state.federation.heartbeat()
            except Exception as ex:
                server_state.event("Federation", f"Broker heartbeat error: {ex}", "WARN")
            with server_state.lock:
                interval = max(1, int(server_state.settings["broker"].get("heartbeat_interval_s", 15)))
            stop.wait(interval)
        else:
            stop.wait(2.0)


def federation_artifact_transfer(run_id, name):
    """Direct Coordinator-to-Coordinator artifact transfer authenticated by lease token (or local X-Token)."""
    if not server_training.valid_run_id(run_id) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", name) or ".." in name:
        return server_auth.json_response({"error": "Invalid run_id or artifact name"}, code=400)
    if not server_uploads.federation_authorized(run_id):
        return server_auth.json_response({"error": "Invalid or expired lease token"}, code=403)
    fed_dir = server_state.RUN / run_id / "federation"
    checkpoint = name.endswith((".pt", ".safetensors"))
    if request.method == "GET":
        candidates = [fed_dir / name, server_state.RUN / run_id / name]
        if name == "corpus.txt" and server_training.corpus_ready():
            candidates.append(server_training.corpus_path())
        target = next((p for p in candidates if p.is_file()), None)
        if target is None:
            return server_auth.json_response({"error": f"Artifact not found: {name}"}, code=404)
        if checkpoint:
            f = open(target, "rb")
            try:
                h = hashlib.sha256()
                size = 0
                while True:
                    chunk = f.read(server_uploads.CHUNK_SIZE)
                    if not chunk:
                        break
                    h.update(chunk)
                    size += len(chunk)
                f.seek(0)
            except BaseException:
                f.close()
                raise

            def chunks():
                try:
                    remaining = size
                    while remaining > 0:
                        chunk = f.read(min(server_uploads.CHUNK_SIZE, remaining))
                        if not chunk:
                            break
                        remaining -= len(chunk)
                        yield chunk
                finally:
                    f.close()

            response = Response(
                chunks(),
                status=200,
                content_type="application/octet-stream",
                headers={
                    "Cache-Control": "no-store",
                    "X-Content-Type-Options": "nosniff",
                    "X-Artifact-Sha256": h.hexdigest(),
                    "Content-Length": str(size),
                },
            )
            response.call_on_close(f.close)
            return response
        data = target.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        return Response(
            data,
            status=200,
            content_type="application/octet-stream",
            headers={
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
                "X-Artifact-Sha256": digest,
            },
        )
    limit = server_uploads.checkpoint_limit() if checkpoint else server_uploads.ORDINARY_REQUEST_LIMIT
    size = request.content_length or 0
    if size < 0:
        return server_auth.json_response({"error": "Invalid length"}, code=413)
    if size > limit:
        err = server_uploads.too_large(request.path, size, limit, checkpoint=checkpoint)
        if checkpoint:
            return server_auth.json_response(err.body(), code=413)
        return server_auth.json_response({"error": "Artifact too large (max 50 MB)"}, code=413)
    expected = (request.headers.get("X-Artifact-Sha256") or request.args.get("sha256") or "").strip().lower()
    try:
        with server_uploads.receive_to_temp(fed_dir, name, limit, checkpoint=checkpoint) as received:
            digest = received["sha256"]
            if expected and not secrets.compare_digest(digest, expected):
                return server_auth.json_response({"error": f"Artifact sha256 mismatch: expected {expected}, got {digest}"}, code=400)
            os.replace(received["path"], fed_dir / name)
    except server_uploads.UploadError as ex:
        if not checkpoint and ex.code == 413:
            return server_auth.json_response({"error": "Artifact too large (max 50 MB)"}, code=413)
        return server_auth.json_response(ex.body(), code=ex.code)
    return server_auth.json_response({"run_id": run_id, "name": name, "sha256": digest, "size_bytes": received["size"]}, code=200)


def register_routes(app):
    app.add_url_rule(
        "/api/federation/runs/<run_id>/artifacts/<name>",
        "federation_artifact_transfer",
        federation_artifact_transfer,
        methods=["GET", "PUT", "POST"],
    )
