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
import server_workers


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
    lease_tok = request.headers.get("X-Lease-Token", "")
    local_tok = request.headers.get("X-Token", "")
    authorized = (
        server_state.federation.authorize_lease_token(run_id, lease_tok)
        or secrets.compare_digest(local_tok.encode("utf-8"), server_state.TOKEN.encode("utf-8"))
        or server_state.radar_manager.verify_peer_request(
            request.headers.get("X-Peer-Id", ""),
            request.headers.get("X-Peer-Secret", ""),
        )
    )
    if not authorized:
        return server_auth.json_response({"error": "Invalid or expired lease token"}, code=403)
    fed_dir = server_state.RUN / run_id / "federation"
    if request.method == "GET":
        candidates = [fed_dir / name, server_state.RUN / run_id / name]
        if name == "corpus.txt" and server_training.corpus_ready():
            candidates.append(server_training.corpus_path())
        target = next((p for p in candidates if p.is_file()), None)
        if target is None:
            return server_auth.json_response({"error": f"Artifact not found: {name}"}, code=404)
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
    size = request.content_length or 0
    if size < 0 or size > 50_000_000:
        return server_auth.json_response({"error": "Artifact too large (max 50 MB)"}, code=413)
    raw = request.get_data(cache=False)
    if len(raw) > 50_000_000:
        return server_auth.json_response({"error": "Artifact too large (max 50 MB)"}, code=413)
    digest = hashlib.sha256(raw).hexdigest()
    expected = (request.headers.get("X-Artifact-Sha256") or request.args.get("sha256") or "").strip().lower()
    if expected and not secrets.compare_digest(digest, expected):
        return server_auth.json_response({"error": f"Artifact sha256 mismatch: expected {expected}, got {digest}"}, code=400)
    fed_dir.mkdir(parents=True, exist_ok=True)
    dst = fed_dir / name
    tmp = fed_dir / f".{name}.{secrets.token_hex(4)}.tmp"
    tmp.write_bytes(raw)
    os.replace(tmp, dst)
    return server_auth.json_response({"run_id": run_id, "name": name, "sha256": digest, "size_bytes": len(raw)}, code=200)


def register_routes(app):
    app.add_url_rule(
        "/api/federation/runs/<run_id>/artifacts/<name>",
        "federation_artifact_transfer",
        federation_artifact_transfer,
        methods=["GET", "PUT", "POST"],
    )
