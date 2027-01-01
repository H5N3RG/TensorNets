#!/usr/bin/env python3
"""TensorNets Federation Broker — Control Plane Only.

Manages registered Coordinator networks, aggregate capacity, quotas,
federated run requests, lease lifecycle, and metadata-only artifact descriptors.
Bulk model weights and corpora are NEVER proxied through the Broker.

Can be mounted into server.py (when roles.broker is enabled) or run standalone:
    python broker.py --host 127.0.0.1 --port 8710
"""
import argparse
import copy
import json
import os
import re
import secrets
import signal
import threading
import time
from urllib.parse import urlsplit

from flask import Flask, Response, request
from waitress import create_server

import config
if __name__ == "__main__":
    config.require_network_layout()

from tensornets.network.broker_board import BulletinBoard

ALLOWED_ARTIFACT_KINDS = ("corpus", "trunk", "expert", "baseline", "merged", "other")
FORBIDDEN_PAYLOAD_KEYS = frozenset({
    "data", "bytes", "content", "weights", "payload", "file", "blob",
    "code", "script", "python", "exec", "eval", "command",
})
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_MAX_METADATA_BYTES = 262_144  # 256 KB max for control-plane JSON


def _json_response(body, code=200):
    return Response(
        json.dumps(body, ensure_ascii=False).encode("utf-8"),
        status=code,
        content_type="application/json",
        headers={
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )


def _validate_http_url(url, field_name="url"):
    if not isinstance(url, str) or not url.strip() or len(url) > 1024 or any(c.isspace() for c in url):
        raise ValueError(f"{field_name} must be a valid HTTP(S) URL.")
    p = urlsplit(url)
    if p.scheme not in ("http", "https") or not p.hostname or p.username or p.password:
        raise ValueError(f"{field_name} must be an HTTP(S) URL without embedded credentials.")
    _ = p.port
    return url.rstrip("/")


def _clean_network_capabilities(raw):
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("capabilities must be a JSON object.")
    worker_count = raw.get("worker_count", 0)
    online_workers = raw.get("online_workers", worker_count)
    if type(worker_count) is not int or worker_count < 0 or worker_count > 100_000:
        raise ValueError("capabilities.worker_count must be a non-negative integer.")
    if type(online_workers) is not int or online_workers < 0 or online_workers > 100_000:
        raise ValueError("capabilities.online_workers must be a non-negative integer.")
    backends = raw.get("backends", [])
    if not isinstance(backends, list):
        raise ValueError("capabilities.backends must be a list of strings.")
    clean_backends = sorted({str(b).strip().lower() for b in backends if isinstance(b, str) and b.strip()})[:16]
    precisions = raw.get("precisions", [])
    if not isinstance(precisions, list):
        raise ValueError("capabilities.precisions must be a list of strings.")
    clean_precisions = sorted({str(p).strip().lower() for p in precisions if isinstance(p, str) and p.strip()})[:8]
    vram = raw.get("total_vram_gb", 0.0)
    ram = raw.get("total_ram_gb", 0.0)
    if not isinstance(vram, (int, float)) or isinstance(vram, bool) or vram < 0:
        raise ValueError("capabilities.total_vram_gb must be a non-negative number.")
    if not isinstance(ram, (int, float)) or isinstance(ram, bool) or ram < 0:
        raise ValueError("capabilities.total_ram_gb must be a non-negative number.")
    protocol = raw.get("protocol", 3)
    if type(protocol) is not int or protocol < 1 or protocol > 100:
        raise ValueError("capabilities.protocol must be a positive integer.")
    return {
        "worker_count": worker_count,
        "online_workers": online_workers,
        "backends": clean_backends,
        "precisions": clean_precisions,
        "total_vram_gb": round(float(vram), 2),
        "total_ram_gb": round(float(ram), 2),
        "protocol": protocol,
    }


def _clean_inference_models(raw):
    """Validate optional advertised inference models from a Coordinator."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("inference_models must be a list.")
    if len(raw) > 128:
        raise ValueError("At most 128 inference_models may be advertised per network.")
    out = []
    seen = set()
    for i, item in enumerate(raw):
        if isinstance(item, str):
            mid = item.strip()
            entry = {"id": mid}
        elif isinstance(item, dict):
            mid = str(item.get("id", "")).strip()
            entry = {"id": mid}
            for k in ("variant", "run_id", "arch_hash"):
                v = item.get(k)
                if isinstance(v, str) and v.strip():
                    entry[k] = v.strip()[:128]
        else:
            raise ValueError(f"inference_models[{i}] must be a model ID string or object.")
        if not mid or len(mid) > 128 or any(ord(c) < 32 or ord(c) == 127 for c in mid):
            raise ValueError(f"inference_models[{i}].id must be 1..128 printable characters.")
        if mid in seen:
            continue
        seen.add(mid)
        out.append(entry)
    return out


def _validate_artifact_descriptor(raw, default_source=None):
    if not isinstance(raw, dict):
        raise ValueError("Artifact descriptor must be a JSON object.")
    bad_keys = FORBIDDEN_PAYLOAD_KEYS.intersection(raw.keys())
    if bad_keys:
        raise ValueError(
            f"Broker only accepts artifact metadata descriptors, never bulk payloads or code ({', '.join(sorted(bad_keys))})."
        )
    kind = str(raw.get("kind", "")).strip().lower()
    if kind not in ALLOWED_ARTIFACT_KINDS:
        raise ValueError(f"Artifact kind must be one of: {', '.join(ALLOWED_ARTIFACT_KINDS)}.")
    name = str(raw.get("name", "")).strip()
    if not _NAME_RE.fullmatch(name) or ".." in name:
        raise ValueError("Artifact name must be 1..128 safe filename characters.")
    url = _validate_http_url(raw.get("url", ""), "artifact.url")
    sha256 = str(raw.get("sha256", "")).strip().lower()
    if not _SHA256_RE.fullmatch(sha256):
        raise ValueError("Artifact sha256 must be a 64-character hex digest.")
    size_bytes = raw.get("size_bytes")
    if type(size_bytes) is not int or size_bytes < 0:
        raise ValueError("Artifact size_bytes must be a non-negative integer.")
    source = raw.get("source_network_id", default_source)
    if source is not None:
        source = str(source).strip()
        if len(source) > 64:
            raise ValueError("source_network_id is too long.")
    return {
        "kind": kind,
        "name": name,
        "url": url,
        "sha256": sha256,
        "size_bytes": size_bytes,
        "source_network_id": source or "",
    }


def _clean_metrics(raw):
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("metrics must be a JSON object.")
    out = {}
    for k, v in list(raw.items())[:32]:
        key = str(k).strip()[:64]
        if not key:
            continue
        if isinstance(v, (int, float, bool)):
            out[key] = v
        elif isinstance(v, str):
            out[key] = v[:256]
    return out


# ---------------------------------------------------------------------------
# Broker Index (tracker-style, read-only view for authenticated coordinators)
# ---------------------------------------------------------------------------

INDEX_NETWORK_FIELDS = (
    "network_id", "network_name", "status", "online", "last_seen",
    "worker_count", "online_workers", "hardware", "runs",
)
INDEX_HARDWARE_FIELDS = ("backends", "precisions", "total_vram_gb", "total_ram_gb")
INDEX_RUN_FIELDS = (
    "run_id", "label", "kind", "status", "model_parameters", "model_size",
    "slots_total", "slots_occupied", "slots_free",
)
INDEX_TOP_FIELDS = ("generated_at", "offline_timeout_s", "networks", "summary")
INDEX_SUMMARY_FIELDS = ("total_networks", "online_networks", "offline_networks", "total_workers")

_INDEX_RUN_STATUSES = ("open", "running")
_INDEX_RUN_KINDS = ("local", "federated")
_INDEX_BACKENDS = frozenset({"cuda", "rocm", "xpu", "mps", "cpu", "directml", "vulkan"})
_INDEX_PRECISIONS = frozenset({"fp32", "fp16", "bf16", "fp8", "int8", "int4", "tf32"})
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_IPV4_RE = re.compile(r"(?:\d{1,3}\.){3}\d{1,3}")
_IPV6_RE = re.compile(r"(?:[0-9a-fA-F]{0,4}:){2,}[0-9a-fA-F:.]{0,}")
_MAX_INDEX_RUNS = 64


def _contains_address_or_path(text):
    """True if text looks like it embeds an IP address, URL, or filesystem path."""
    if _IPV4_RE.search(text) or "://" in text or "/" in text or "\\" in text:
        return True
    m = _IPV6_RE.search(text)
    return bool(m and ":" in m.group(0))


def safe_network_name(name):
    """Return a display-safe network name (redacts IP addresses, URLs, and paths)."""
    text = "".join(c for c in str(name or "") if ord(c) >= 32 and ord(c) != 127).strip()[:64]
    if not text:
        return "unnamed-network"
    if _contains_address_or_path(text):
        return "redacted-network"
    return text


def format_model_size(params):
    n = int(params or 0)
    if n <= 0:
        return "unknown"
    if n >= 1_000_000_000:
        return f"{n / 1_000_000_000:.2f}B params"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M params"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K params"
    return f"{n} params"


def _nonneg_int(value, maximum=10_000_000_000_000_000):
    if type(value) is bool:
        return 0
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if type(value) is not int or value < 0:
        return 0
    return min(value, maximum)


def _nonneg_float(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    v = float(value)
    if v != v or v < 0 or v == float("inf"):
        return 0.0
    return round(v, 2)


def clean_index_runs(raw):
    """Sanitize coordinator-advertised run summaries; returns None if not a list."""
    if not isinstance(raw, list):
        return None
    out = []
    for item in raw[:_MAX_INDEX_RUNS]:
        if not isinstance(item, dict):
            continue
        run_id = str(item.get("run_id", "") or "").strip()
        if not _SAFE_ID_RE.match(run_id) or ".." in run_id or _contains_address_or_path(run_id):
            continue
        status = str(item.get("status", "") or "").strip().lower()
        if status not in _INDEX_RUN_STATUSES:
            continue
        total = _nonneg_int(item.get("slots_total"), 10_000)
        occupied = min(_nonneg_int(item.get("slots_occupied"), 10_000), total)
        out.append({
            "run_id": run_id,
            "kind": "local",
            "status": status,
            "model_parameters": _nonneg_int(item.get("model_parameters")),
            "slots_total": total,
            "slots_occupied": occupied,
            "slots_free": total - occupied,
        })
    return out


def _index_run_view(run):
    kind = run.get("kind") if run.get("kind") in _INDEX_RUN_KINDS else "local"
    status = run.get("status") if run.get("status") in _INDEX_RUN_STATUSES else "open"
    params = _nonneg_int(run.get("model_parameters"))
    total = _nonneg_int(run.get("slots_total"), 10_000)
    occupied = min(_nonneg_int(run.get("slots_occupied"), 10_000), total)
    run_id = str(run.get("run_id", ""))
    if not _SAFE_ID_RE.match(run_id) or _contains_address_or_path(run_id):
        run_id = "run"
    return {
        "run_id": run_id,
        "label": "Federated run" if kind == "federated" else "Local run",
        "kind": kind,
        "status": status,
        "model_parameters": params,
        "model_size": format_model_size(params),
        "slots_total": total,
        "slots_occupied": occupied,
        "slots_free": total - occupied,
    }


def _index_hardware_view(caps):
    caps = caps if isinstance(caps, dict) else {}
    backends = caps.get("backends") if isinstance(caps.get("backends"), list) else []
    precisions = caps.get("precisions") if isinstance(caps.get("precisions"), list) else []
    return {
        "backends": sorted({b for b in backends if isinstance(b, str) and b in _INDEX_BACKENDS}),
        "precisions": sorted({p for p in precisions if isinstance(p, str) and p in _INDEX_PRECISIONS}),
        "total_vram_gb": _nonneg_float(caps.get("total_vram_gb")),
        "total_ram_gb": _nonneg_float(caps.get("total_ram_gb")),
    }


def sanitize_index(raw):
    """Rebuild a broker index response from the strict field allowlist.

    Used by Coordinators before handing a (possibly untrusted or older) Broker
    response to the UI, so unknown keys and unsafe strings never reach the panel.
    """
    raw = raw if isinstance(raw, dict) else {}
    networks = []
    for net in raw.get("networks") if isinstance(raw.get("networks"), list) else []:
        if not isinstance(net, dict):
            continue
        nid = str(net.get("network_id", "") or "")
        if not _SAFE_ID_RE.match(nid) or _contains_address_or_path(nid):
            nid = ""
        online = bool(net.get("online")) and net.get("status") != "offline"
        runs = []
        for run in net.get("runs") if isinstance(net.get("runs"), list) else []:
            if isinstance(run, dict):
                runs.append(_index_run_view(run))
        hw = net.get("hardware") if isinstance(net.get("hardware"), dict) else {}
        networks.append({
            "network_id": nid,
            "network_name": safe_network_name(net.get("network_name", net.get("name", ""))),
            "status": "online" if online else "offline",
            "online": online,
            "last_seen": _nonneg_float(net.get("last_seen")),
            "worker_count": _nonneg_int(net.get("worker_count"), 100_000),
            "online_workers": _nonneg_int(net.get("online_workers"), 100_000),
            "hardware": _index_hardware_view(hw),
            "runs": runs[:_MAX_INDEX_RUNS],
        })
    online_cnt = sum(1 for n in networks if n["online"])
    return {
        "generated_at": _nonneg_float(raw.get("generated_at")),
        "offline_timeout_s": _nonneg_int(raw.get("offline_timeout_s"), 1_000_000),
        "networks": networks,
        "summary": {
            "total_networks": len(networks),
            "online_networks": online_cnt,
            "offline_networks": len(networks) - online_cnt,
            "total_workers": sum(n["online_workers"] for n in networks if n["online"]),
        },
    }


class BrokerService:
    """Thread-safe in-memory Federation Broker control plane."""

    def __init__(
        self,
        *,
        token=None,
        heartbeat_interval_s=15,
        lease_ttl_s=300,
        offline_timeout_s=60,
        clock=None,
        on_event=None,
    ):
        self._lock = threading.RLock()
        self._token = token if token is not None else config.broker_token()
        self.heartbeat_interval_s = int(heartbeat_interval_s)
        self.lease_ttl_s = int(lease_ttl_s)
        self.offline_timeout_s = int(offline_timeout_s)
        self._clock = clock or time.time
        self._on_event = on_event or (lambda _msg, _lvl="INFO": None)
        self.networks = {}
        self.runs = {}
        self.leases = {}
        self.board = BulletinBoard(clock=self._clock, timeout=lambda:self.offline_timeout_s)

    @property
    def token(self):
        return self._token

    def configure(self, *, heartbeat_interval_s=None, lease_ttl_s=None, offline_timeout_s=None):
        with self._lock:
            if heartbeat_interval_s is not None:
                self.heartbeat_interval_s = int(heartbeat_interval_s)
            if lease_ttl_s is not None:
                self.lease_ttl_s = int(lease_ttl_s)
            if offline_timeout_s is not None:
                self.offline_timeout_s = int(offline_timeout_s)

    def authenticate(self, provided_token):
        if not isinstance(provided_token, str) or not provided_token:
            return False
        return secrets.compare_digest(provided_token.encode("utf-8"), self._token.encode("utf-8"))

    def _now(self):
        return float(self._clock())

    def _is_online(self, net, now):
        return (now - net["last_heartbeat"]) <= self.offline_timeout_s

    def _expire_leases(self, now):
        touched_runs = set()
        for lease in self.leases.values():
            if lease["status"] in ("pending", "accepted", "running") and lease["expires_at"] <= now:
                lease["status"] = "expired"
                lease["updated_at"] = now
                touched_runs.add(lease["run_id"])
        for rid in touched_runs:
            if rid in self.runs:
                self._recompute_run_status(self.runs[rid], now)

    def _active_lease_count(self, network_id):
        return sum(
            1
            for l in self.leases.values()
            if l["network_id"] == network_id and l["status"] in ("pending", "accepted", "running")
        )

    def _recompute_run_status(self, run, now):
        run_leases = [self.leases[lid] for lid in run["lease_ids"] if lid in self.leases]
        requested = run["requested_slots"]
        done_slots = {l["slot"] for l in run_leases if l["status"] == "done"}
        if requested and done_slots.issuperset(requested):
            run["status"] = "done"
        elif any(l["status"] in ("running", "accepted") for l in run_leases):
            run["status"] = "running"
        elif any(l["status"] == "pending" for l in run_leases):
            run["status"] = "matched"
        elif any(l["status"] == "failed" for l in run_leases):
            run["status"] = "failed"
        else:
            run["status"] = "queued"
        run["updated_at"] = now

    def _meets_requirements(self, net, reqs):
        if not reqs:
            return True
        caps = net.get("capabilities", {})
        min_vram = reqs.get("min_vram_gb")
        if min_vram is not None and caps.get("total_vram_gb", 0.0) < float(min_vram):
            return False
        min_ram = reqs.get("min_ram_gb")
        if min_ram is not None and caps.get("total_ram_gb", 0.0) < float(min_ram):
            return False
        min_workers = reqs.get("min_workers")
        if min_workers is not None and caps.get("online_workers", 0) < int(min_workers):
            return False
        backend = reqs.get("backend")
        if backend:
            want = str(backend).strip().lower()
            if want not in caps.get("backends", []):
                return False
        return True

    def _select_network_for_slot(self, now, *, requester_id, reqs, exclude_ids=None, include_requester=False):
        exclude = set(exclude_ids or ())
        candidates = []
        for nid, net in self.networks.items():
            if nid in exclude:
                continue
            if not include_requester and requester_id and nid == requester_id:
                continue
            if not self._is_online(net, now):
                continue
            if not net.get("share_capacity", True):
                continue
            active_cnt = self._active_lease_count(nid)
            max_cnt = net.get("max_concurrent_leases", 2)
            if active_cnt >= max_cnt:
                continue
            if not self._meets_requirements(net, reqs):
                continue
            free_slots = max_cnt - active_cnt
            is_requester = 1 if (requester_id and nid == requester_id) else 0
            vram = net.get("capabilities", {}).get("total_vram_gb", 0.0)
            candidates.append((is_requester, -free_slots, -vram, nid))
        if not candidates:
            return None
        candidates.sort()
        return candidates[0][3]

    def _lease_view(self, lease, *, include_token=False, include_run_spec=False):
        out = {
            "lease_id": lease["lease_id"],
            "run_id": lease["run_id"],
            "network_id": lease["network_id"],
            "requester_network_id": lease["requester_network_id"],
            "slot": lease["slot"],
            "status": lease["status"],
            "metrics": copy.deepcopy(lease["metrics"]),
            "reason": lease.get("reason", ""),
            "created_at": lease["created_at"],
            "updated_at": lease["updated_at"],
            "expires_at": lease["expires_at"],
        }
        if include_token:
            out["lease_token"] = lease["lease_token"]
        if include_run_spec and lease["run_id"] in self.runs:
            run = self.runs[lease["run_id"]]
            out["training"] = copy.deepcopy(run["training"])
            out["arch_hash"] = run["arch_hash"]
            out["artifacts"] = copy.deepcopy(run["artifacts"])
            req_net = self.networks.get(run["requester_network_id"])
            out["requester_url"] = req_net["advertise_url"] if req_net else ""
        return out

    def _run_view(self, run, *, include_tokens=False):
        leases = [
            self._lease_view(self.leases[lid], include_token=include_tokens)
            for lid in run["lease_ids"]
            if lid in self.leases
        ]
        return {
            "run_id": run["run_id"],
            "requester_network_id": run["requester_network_id"],
            "training": copy.deepcopy(run["training"]),
            "arch_hash": run["arch_hash"],
            "requested_slots": list(run["requested_slots"]),
            "resource_requirements": copy.deepcopy(run["resource_requirements"]),
            "status": run["status"],
            "leases": leases,
            "artifacts": copy.deepcopy(run["artifacts"]),
            "created_at": run["created_at"],
            "updated_at": run["updated_at"],
        }

    # -- Control-plane operations --

    def register_network(self, body):
        if not isinstance(body, dict):
            raise ValueError("Registration payload must be a JSON object.")
        name = str(body.get("name", "")).strip()
        if not name or len(name) > 64 or any(ord(c) < 32 or ord(c) == 127 for c in name):
            raise ValueError("Network name must be 1..64 printable characters.")
        nid = body.get("network_id")
        if nid is not None:
            nid = str(nid).strip()
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", nid):
                raise ValueError("Invalid network_id.")
        else:
            nid = f"net-{secrets.token_hex(6)}"
        advertise_url = body.get("advertise_url", "")
        if advertise_url:
            advertise_url = _validate_http_url(advertise_url, "advertise_url")
        else:
            advertise_url = ""
        caps = _clean_network_capabilities(body.get("capabilities"))
        share_capacity = body.get("share_capacity", True)
        if type(share_capacity) is not bool:
            raise ValueError("share_capacity must be a boolean.")
        max_leases = body.get("max_concurrent_leases", 2)
        if type(max_leases) is not int or not 0 <= max_leases <= 1000:
            raise ValueError("max_concurrent_leases must be an integer between 0 and 1000.")
        quotas = body.get("quotas") or {}
        if not isinstance(quotas, dict):
            raise ValueError("quotas must be a JSON object.")
        inf_models = _clean_inference_models(body.get("inference_models"))
        inf_base_url = body.get("inference_base_url", "")
        if inf_base_url:
            inf_base_url = _validate_http_url(inf_base_url, "inference_base_url")
        elif advertise_url:
            inf_base_url = f"{advertise_url}/v1"
        else:
            inf_base_url = ""

        now = self._now()
        with self._lock:
            existing = self.networks.get(nid)
            net = {
                "network_id": nid,
                "name": name,
                "advertise_url": advertise_url,
                "inference_base_url": inf_base_url,
                "inference_models": inf_models,
                "capabilities": caps,
                "share_capacity": share_capacity,
                "max_concurrent_leases": max_leases,
                "quotas": copy.deepcopy(quotas),
                "registered_at": existing["registered_at"] if existing else now,
                "last_heartbeat": now,
            }
            index_runs = clean_index_runs(body.get("runs")) if "runs" in body else None
            if index_runs is None:
                index_runs = list(existing.get("index_runs", [])) if existing else []
            net["index_runs"] = index_runs
            self.networks[nid] = net
        self._on_event(f"Network registered: {name} ({nid})")
        return {
            "network_id": nid,
            "name": name,
            "advertise_url": advertise_url,
            "status": "online",
            "share_capacity": share_capacity,
            "max_concurrent_leases": max_leases,
            "heartbeat_interval_s": self.heartbeat_interval_s,
            "lease_ttl_s": self.lease_ttl_s,
            "offline_timeout_s": self.offline_timeout_s,
        }

    def heartbeat(self, network_id, body):
        if body is None:
            body = {}
        if not isinstance(body, dict):
            raise ValueError("Heartbeat payload must be a JSON object.")
        now = self._now()
        with self._lock:
            net = self.networks.get(network_id)
            if net is None:
                return None
            if "capabilities" in body and body["capabilities"] is not None:
                net["capabilities"] = _clean_network_capabilities(body["capabilities"])
            if "share_capacity" in body:
                if type(body["share_capacity"]) is not bool:
                    raise ValueError("share_capacity must be a boolean.")
                net["share_capacity"] = body["share_capacity"]
            if "max_concurrent_leases" in body:
                ml = body["max_concurrent_leases"]
                if type(ml) is not int or not 0 <= ml <= 1000:
                    raise ValueError("max_concurrent_leases must be an integer between 0 and 1000.")
                net["max_concurrent_leases"] = ml
            if "advertise_url" in body and body["advertise_url"]:
                net["advertise_url"] = _validate_http_url(body["advertise_url"], "advertise_url")
                if not net.get("inference_base_url"):
                    net["inference_base_url"] = f"{net['advertise_url']}/v1"
            if "inference_base_url" in body and body["inference_base_url"]:
                net["inference_base_url"] = _validate_http_url(body["inference_base_url"], "inference_base_url")
            if "inference_models" in body and body["inference_models"] is not None:
                net["inference_models"] = _clean_inference_models(body["inference_models"])
            if "runs" in body and body["runs"] is not None:
                index_runs = clean_index_runs(body["runs"])
                if index_runs is not None:
                    net["index_runs"] = index_runs
            net["last_heartbeat"] = now
            self._expire_leases(now)
            pending = [
                self._lease_view(l, include_token=True, include_run_spec=True)
                for l in self.leases.values()
                if l["network_id"] == network_id and l["status"] == "pending"
            ]
            active = [
                self._lease_view(l, include_token=True, include_run_spec=True)
                for l in self.leases.values()
                if l["network_id"] == network_id and l["status"] in ("accepted", "running")
            ]
            return {
                "network_id": network_id,
                "status": "online",
                "server_time": now,
                "heartbeat_interval_s": self.heartbeat_interval_s,
                "pending_leases": pending,
                "active_leases": active,
            }

    def list_networks(self):
        now = self._now()
        with self._lock:
            self._expire_leases(now)
            items = []
            online_cnt = 0
            total_workers = 0
            online_workers = 0
            total_vram = 0.0
            total_ram = 0.0
            backends = set()
            for nid, net in sorted(self.networks.items(), key=lambda kv: kv[1]["name"].lower()):
                online = self._is_online(net, now)
                caps = net["capabilities"]
                if online:
                    online_cnt += 1
                    total_workers += caps["worker_count"]
                    online_workers += caps["online_workers"]
                    total_vram += caps["total_vram_gb"]
                    total_ram += caps["total_ram_gb"]
                    backends.update(caps["backends"])
                items.append({
                    "network_id": nid,
                    "name": net["name"],
                    "advertise_url": net["advertise_url"],
                    "inference_base_url": net.get("inference_base_url", ""),
                    "inference_models": copy.deepcopy(net.get("inference_models", [])),
                    "online": online,
                    "status": "online" if online else "offline",
                    "capabilities": copy.deepcopy(caps),
                    "share_capacity": net["share_capacity"],
                    "max_concurrent_leases": net["max_concurrent_leases"],
                    "active_leases": self._active_lease_count(nid),
                    "quotas": copy.deepcopy(net["quotas"]),
                    "registered_at": net["registered_at"],
                    "last_heartbeat": net["last_heartbeat"],
                })
            return {
                "networks": items,
                "aggregate": {
                    "total_networks": len(items),
                    "online_networks": online_cnt,
                    "offline_networks": len(items) - online_cnt,
                    "total_workers": total_workers,
                    "online_workers": online_workers,
                    "total_vram_gb": round(total_vram, 2),
                    "total_ram_gb": round(total_ram, 2),
                    "backends": sorted(backends),
                },
            }

    def _federated_index_runs(self, network_id):
        """Open/running federated runs requested by this network, summarized safely."""
        out = []
        for run in self.runs.values():
            if run.get("requester_network_id") != network_id:
                continue
            status = run.get("status")
            if status in ("queued", "matched"):
                view_status = "open"
            elif status == "running":
                view_status = "running"
            else:
                continue
            requested = list(run.get("requested_slots") or [])
            occupied_slots = {
                self.leases[lid]["slot"]
                for lid in run.get("lease_ids", [])
                if lid in self.leases and self.leases[lid]["status"] in ("pending", "accepted", "running", "done")
            }
            total = len(requested)
            occupied = len([s for s in requested if s in occupied_slots])
            params = 0
            try:
                import core  # lazy: keeps the standalone Broker free of a hard torch dependency at import
                params = int(core.count_parameters(run["training"])["total"])
            except Exception:
                params = 0
            out.append({
                "run_id": run["run_id"],
                "kind": "federated",
                "status": view_status,
                "model_parameters": params,
                "slots_total": total,
                "slots_occupied": occupied,
                "slots_free": max(0, total - occupied),
            })
        return out

    def index(self):
        """Tracker-style index of participating networks, built only from allowlisted fields.

        Never includes tokens, URLs, IP addresses, filesystem paths, or corpus data.
        """
        now = self._now()
        with self._lock:
            self._expire_leases(now)
            networks = []
            for nid, net in sorted(self.networks.items(), key=lambda kv: str(kv[1].get("name", "")).lower()):
                online = self._is_online(net, now)
                caps = net.get("capabilities") or {}
                runs = []
                seen_ids = set()
                for r in list(net.get("index_runs") or []) + self._federated_index_runs(nid):
                    view = _index_run_view(r)
                    if view["run_id"] in seen_ids:
                        continue
                    seen_ids.add(view["run_id"])
                    runs.append(view)
                networks.append({
                    "network_id": nid if _SAFE_ID_RE.match(str(nid)) else "",
                    "network_name": safe_network_name(net.get("name", "")),
                    "status": "online" if online else "offline",
                    "online": bool(online),
                    "last_seen": round(float(net.get("last_heartbeat", 0.0) or 0.0), 2),
                    "worker_count": _nonneg_int(caps.get("worker_count"), 100_000),
                    "online_workers": _nonneg_int(caps.get("online_workers"), 100_000),
                    "hardware": _index_hardware_view(caps),
                    "runs": runs[:_MAX_INDEX_RUNS],
                })
            online_cnt = sum(1 for n in networks if n["online"])
            return {
                "generated_at": round(now, 2),
                "offline_timeout_s": int(self.offline_timeout_s),
                "networks": networks,
                "summary": {
                    "total_networks": len(networks),
                    "online_networks": online_cnt,
                    "offline_networks": len(networks) - online_cnt,
                    "total_workers": sum(n["online_workers"] for n in networks if n["online"]),
                },
            }

    def list_inference_models(self):
        """Return advertised inference models across all currently online networks.

        Control Plane only: clients call each network's direct base_url (/v1)
        for completions/chat completions without routing payloads through the Broker.
        """
        now = self._now()
        with self._lock:
            self._expire_leases(now)
            networks = []
            total_models = 0
            for nid, net in sorted(self.networks.items(), key=lambda kv: kv[1]["name"].lower()):
                if not self._is_online(net, now):
                    continue
                models = copy.deepcopy(net.get("inference_models") or [])
                if not models:
                    continue
                base_url = net.get("inference_base_url") or (f"{net['advertise_url']}/v1" if net.get("advertise_url") else "")
                if not base_url:
                    continue
                networks.append({
                    "network_id": nid,
                    "network_name": net["name"],
                    "base_url": base_url,
                    "models": models,
                })
                total_models += len(models)
            return {
                "networks": networks,
                "total_networks": len(networks),
                "total_models": total_models,
            }

    def request_run(self, body):
        if not isinstance(body, dict):
            raise ValueError("Run request payload must be a JSON object.")
        bad_keys = FORBIDDEN_PAYLOAD_KEYS.intersection(body.keys())
        if bad_keys:
            raise ValueError(
                f"Run requests must be declarative specs only (forbidden fields: {', '.join(sorted(bad_keys))})."
            )
        raw_training = body.get("training")
        if not isinstance(raw_training, dict):
            raise ValueError("training specification object is required.")
        training = config.validate_training(raw_training)
        ahash = config.arch_hash(training)
        provided_hash = body.get("arch_hash")
        if provided_hash is not None and str(provided_hash).strip() != ahash:
            raise ValueError(f"arch_hash mismatch: expected {ahash}, got {provided_hash}.")

        requester_id = str(body.get("requester_network_id", "") or "").strip()
        n_experts = len(training["experts"])
        if n_experts == 0:
            raise ValueError("Native dense currently trains on one worker; federated expert leases require trunk-expert architecture.")
        raw_slots = body.get("requested_slots")
        if raw_slots is None:
            slots = list(range(n_experts))
        elif type(raw_slots) is int:
            if not 1 <= raw_slots <= n_experts:
                raise ValueError(f"requested_slots must be between 1 and {n_experts}.")
            slots = list(range(raw_slots))
        elif isinstance(raw_slots, list) and raw_slots and all(type(s) is int for s in raw_slots):
            if any(not 0 <= s < n_experts for s in raw_slots) or len(set(raw_slots)) != len(raw_slots):
                raise ValueError(f"requested_slots must be unique expert indices in 0..{n_experts - 1}.")
            slots = list(raw_slots)
        else:
            raise ValueError("requested_slots must be a positive integer or list of expert indices.")

        reqs = body.get("resource_requirements") or {}
        if not isinstance(reqs, dict):
            raise ValueError("resource_requirements must be a JSON object.")
        include_requester = bool(body.get("include_requester", False))

        raw_artifacts = body.get("artifacts") or []
        if not isinstance(raw_artifacts, list) or len(raw_artifacts) > 64:
            raise ValueError("artifacts must be a list of at most 64 descriptors.")
        now = self._now()
        artifacts = []
        for item in raw_artifacts:
            desc = _validate_artifact_descriptor(item, default_source=requester_id)
            desc["created_at"] = now
            artifacts.append(desc)

        run_id = body.get("run_id")
        if run_id is not None:
            run_id = str(run_id).strip()
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", run_id):
                raise ValueError("Invalid run_id.")
        else:
            stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(now))
            run_id = f"fed-{stamp}-{ahash[:8]}-{secrets.token_hex(3)}"

        with self._lock:
            if run_id in self.runs:
                raise ValueError(f"Run {run_id} already exists.")
            self._expire_leases(now)
            run = {
                "run_id": run_id,
                "requester_network_id": requester_id,
                "training": training,
                "arch_hash": ahash,
                "requested_slots": slots,
                "resource_requirements": copy.deepcopy(reqs),
                "include_requester": include_requester,
                "status": "queued",
                "lease_ids": [],
                "artifacts": artifacts,
                "created_at": now,
                "updated_at": now,
            }
            self.runs[run_id] = run

            for slot in slots:
                nid = self._select_network_for_slot(
                    now,
                    requester_id=requester_id,
                    reqs=reqs,
                    include_requester=include_requester,
                )
                if nid is None:
                    continue
                lid = f"lease-{secrets.token_hex(6)}"
                lease = {
                    "lease_id": lid,
                    "run_id": run_id,
                    "network_id": nid,
                    "requester_network_id": requester_id,
                    "slot": slot,
                    "lease_token": secrets.token_urlsafe(32),
                    "status": "pending",
                    "metrics": {},
                    "reason": "",
                    "created_at": now,
                    "updated_at": now,
                    "expires_at": now + self.lease_ttl_s,
                }
                self.leases[lid] = lease
                run["lease_ids"].append(lid)

            self._recompute_run_status(run, now)
            self._on_event(
                f"Federated run {run_id}: {len(run['lease_ids'])}/{len(slots)} slot(s) matched (status={run['status']})"
            )
            return self._run_view(run, include_tokens=True)

    def list_runs(self):
        now = self._now()
        with self._lock:
            self._expire_leases(now)
            items = [
                self._run_view(r, include_tokens=False)
                for r in sorted(self.runs.values(), key=lambda x: x["created_at"], reverse=True)
            ]
            return {"runs": items}

    def get_run(self, run_id):
        now = self._now()
        with self._lock:
            self._expire_leases(now)
            run = self.runs.get(run_id)
            if run is None:
                return None
            return self._run_view(run, include_tokens=False)

    def accept_lease(self, lease_id):
        now = self._now()
        with self._lock:
            self._expire_leases(now)
            lease = self.leases.get(lease_id)
            if lease is None:
                return None, None
            if lease["status"] != "pending":
                return "conflict", f"Lease {lease_id} cannot be accepted from state '{lease['status']}'."
            lease["status"] = "accepted"
            lease["updated_at"] = now
            lease["expires_at"] = now + self.lease_ttl_s
            run = self.runs[lease["run_id"]]
            self._recompute_run_status(run, now)
            self._on_event(f"Lease {lease_id} accepted by {lease['network_id']}")
            return {
                "lease": self._lease_view(lease, include_token=True, include_run_spec=True),
                "run_status": run["status"],
            }, None

    def decline_lease(self, lease_id, reason=""):
        now = self._now()
        with self._lock:
            self._expire_leases(now)
            lease = self.leases.get(lease_id)
            if lease is None:
                return None, None
            if lease["status"] not in ("pending", "accepted"):
                return "conflict", f"Lease {lease_id} cannot be declined from state '{lease['status']}'."
            lease["status"] = "declined"
            lease["reason"] = str(reason or "")[:256]
            lease["updated_at"] = now
            run = self.runs[lease["run_id"]]

            # Attempt to re-match this slot to another eligible network
            slot = lease["slot"]
            tried = {
                self.leases[lid]["network_id"]
                for lid in run["lease_ids"]
                if lid in self.leases and self.leases[lid]["slot"] == slot
            }
            new_nid = self._select_network_for_slot(
                now,
                requester_id=run["requester_network_id"],
                reqs=run["resource_requirements"],
                exclude_ids=tried,
                include_requester=run.get("include_requester", False),
            )
            reassigned = None
            if new_nid is not None:
                new_lid = f"lease-{secrets.token_hex(6)}"
                new_lease = {
                    "lease_id": new_lid,
                    "run_id": run["run_id"],
                    "network_id": new_nid,
                    "requester_network_id": run["requester_network_id"],
                    "slot": slot,
                    "lease_token": secrets.token_urlsafe(32),
                    "status": "pending",
                    "metrics": {},
                    "reason": "",
                    "created_at": now,
                    "updated_at": now,
                    "expires_at": now + self.lease_ttl_s,
                }
                self.leases[new_lid] = new_lease
                run["lease_ids"].append(new_lid)
                reassigned = self._lease_view(new_lease, include_token=True)

            self._recompute_run_status(run, now)
            self._on_event(f"Lease {lease_id} declined by {lease['network_id']}")
            return {
                "lease": self._lease_view(lease),
                "reassigned_lease": reassigned,
                "run_status": run["status"],
            }, None

    def update_lease_status(self, lease_id, body):
        if not isinstance(body, dict):
            raise ValueError("Lease status payload must be a JSON object.")
        status = str(body.get("status", "")).strip().lower()
        if status not in ("accepted", "running", "done", "failed"):
            raise ValueError("Lease status must be one of: accepted, running, done, failed.")
        metrics = _clean_metrics(body.get("metrics"))
        now = self._now()
        with self._lock:
            self._expire_leases(now)
            lease = self.leases.get(lease_id)
            if lease is None:
                return None, None
            if lease["status"] in ("declined", "expired", "done", "failed"):
                return "conflict", f"Lease {lease_id} is already in terminal state '{lease['status']}'."
            lease["status"] = status
            if metrics:
                lease["metrics"].update(metrics)
            lease["updated_at"] = now
            if status in ("accepted", "running"):
                lease["expires_at"] = now + self.lease_ttl_s
            run = self.runs[lease["run_id"]]
            self._recompute_run_status(run, now)
            return {
                "lease": self._lease_view(lease),
                "run_status": run["status"],
            }, None

    def register_artifact(self, run_id, body):
        now = self._now()
        with self._lock:
            run = self.runs.get(run_id)
            if run is None:
                return None
            desc = _validate_artifact_descriptor(body)
            desc["created_at"] = now
            # Replace existing descriptor with same (kind, name, source_network_id) if re-uploaded
            run["artifacts"] = [
                a for a in run["artifacts"]
                if not (a["kind"] == desc["kind"] and a["name"] == desc["name"] and a["source_network_id"] == desc["source_network_id"])
            ]
            run["artifacts"].append(desc)
            run["updated_at"] = now
            return {"run_id": run_id, "artifact": copy.deepcopy(desc)}

    def list_artifacts(self, run_id):
        with self._lock:
            run = self.runs.get(run_id)
            if run is None:
                return None
            return {"run_id": run_id, "artifacts": copy.deepcopy(run["artifacts"])}


def _extract_broker_token(req):
    tok = req.headers.get("X-Broker-Token") or req.headers.get("X-Token") or ""
    if not tok:
        auth = req.headers.get("Authorization", "")
        if auth.lower().startswith("bearer "):
            tok = auth[7:].strip()
    return tok


def _read_json_body(req, max_bytes=_MAX_METADATA_BYTES):
    ct = (req.content_type or "").split(";")[0].strip().lower()
    if ct and ct != "application/json":
        return None, _json_response(
            {"error": "Broker endpoints only accept application/json metadata, never bulk binary uploads."},
            code=415,
        )
    cl = req.content_length or 0
    if cl > max_bytes:
        return None, _json_response(
            {"error": "Broker control-plane payload too large (bulk artifacts must transfer directly between Coordinators)."},
            code=413,
        )
    raw = req.get_data(cache=False)
    if len(raw) > max_bytes:
        return None, _json_response(
            {"error": "Broker control-plane payload too large (bulk artifacts must transfer directly between Coordinators)."},
            code=413,
        )
    if not raw.strip():
        return {}, None
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None, _json_response({"error": "Invalid JSON body."}, code=400)
    if not isinstance(data, dict):
        return None, _json_response({"error": "JSON body must be an object."}, code=400)
    return data, None


def register_broker_routes(app, service, enabled_fn=None, peer_auth_fn=None):
    """Mount /api/broker/v1/* endpoints onto a Flask app."""

    def _guard():
        if enabled_fn is not None and not enabled_fn():
            return _json_response({"error": "This instance's broker role is disabled."}, code=409)
        if service.authenticate(_extract_broker_token(request)):
            return None
        if peer_auth_fn is not None:
            pid = request.headers.get("X-Peer-Id", "")
            psec = request.headers.get("X-Peer-Secret", "")
            if pid and psec and peer_auth_fn(pid, psec):
                return None
        return _json_response({"error": "Invalid broker token or peer credentials."}, code=403)

    @app.route("/api/broker/v1/board/join", methods=["POST"])
    def board_join():
        err=_guard()
        if err:return err
        body,err=_read_json_body(request)
        if err:return err
        try:return _json_response(service.board.join(body),201)
        except (ValueError,TypeError,KeyError) as ex:return _json_response({"error":str(ex)},400)

    @app.route("/api/broker/v1/board", methods=["POST"])
    def board_operate():
        if enabled_fn is not None and not enabled_fn():
            return _json_response({"error":"Broker role disabled"},409)
        body,err=_read_json_body(request)
        if err:return err
        try:
            return _json_response(service.board.operate(request.headers.get("X-Board-Member",""),request.headers.get("X-Board-Key",""),body))
        except PermissionError as ex:return _json_response({"error":str(ex)},403)
        except (ValueError,TypeError,KeyError) as ex:return _json_response({"error":str(ex)},400)

    @app.route("/api/broker/v1/networks/register", methods=["POST"])
    def broker_register_network():
        err = _guard()
        if err:
            return err
        body, perr = _read_json_body(request)
        if perr:
            return perr
        try:
            return _json_response(service.register_network(body), code=200)
        except (ValueError, KeyError, TypeError) as ex:
            return _json_response({"error": str(ex)}, code=400)

    @app.route("/api/broker/v1/networks/<network_id>/heartbeat", methods=["POST"])
    def broker_network_heartbeat(network_id):
        err = _guard()
        if err:
            return err
        body, perr = _read_json_body(request)
        if perr:
            return perr
        try:
            res = service.heartbeat(network_id, body)
        except (ValueError, KeyError, TypeError) as ex:
            return _json_response({"error": str(ex)}, code=400)
        if res is None:
            return _json_response({"error": f"Unknown network: {network_id}"}, code=404)
        return _json_response(res, code=200)

    @app.route("/api/broker/v1/networks", methods=["GET"])
    def broker_list_networks():
        err = _guard()
        if err:
            return err
        return _json_response(service.list_networks(), code=200)

    @app.route("/api/broker/v1/index", methods=["GET"])
    def broker_index():
        err = _guard()
        if err:
            return err
        return _json_response(service.index(), code=200)

    @app.route("/api/broker/v1/inference/models", methods=["GET"])
    def broker_list_inference_models():
        err = _guard()
        if err:
            return err
        return _json_response(service.list_inference_models(), code=200)

    @app.route("/api/broker/v1/runs/request", methods=["POST"])
    def broker_request_run():
        err = _guard()
        if err:
            return err
        body, perr = _read_json_body(request)
        if perr:
            return perr
        try:
            res = service.request_run(body)
            return _json_response(res, code=201)
        except (ValueError, KeyError, TypeError) as ex:
            return _json_response({"error": str(ex)}, code=400)

    @app.route("/api/broker/v1/runs", methods=["GET"])
    def broker_list_runs():
        err = _guard()
        if err:
            return err
        return _json_response(service.list_runs(), code=200)

    @app.route("/api/broker/v1/runs/<run_id>", methods=["GET"])
    def broker_get_run(run_id):
        err = _guard()
        if err:
            return err
        res = service.get_run(run_id)
        if res is None:
            return _json_response({"error": f"Unknown run: {run_id}"}, code=404)
        return _json_response(res, code=200)

    @app.route("/api/broker/v1/leases/<lease_id>/accept", methods=["POST"])
    def broker_accept_lease(lease_id):
        err = _guard()
        if err:
            return err
        res, conflict = service.accept_lease(lease_id)
        if res is None:
            return _json_response({"error": f"Unknown lease: {lease_id}"}, code=404)
        if res == "conflict":
            return _json_response({"error": conflict}, code=409)
        return _json_response(res, code=200)

    @app.route("/api/broker/v1/leases/<lease_id>/decline", methods=["POST"])
    def broker_decline_lease(lease_id):
        err = _guard()
        if err:
            return err
        body, perr = _read_json_body(request)
        if perr:
            return perr
        res, conflict = service.decline_lease(lease_id, reason=body.get("reason", ""))
        if res is None:
            return _json_response({"error": f"Unknown lease: {lease_id}"}, code=404)
        if res == "conflict":
            return _json_response({"error": conflict}, code=409)
        return _json_response(res, code=200)

    @app.route("/api/broker/v1/leases/<lease_id>/status", methods=["POST"])
    def broker_lease_status(lease_id):
        err = _guard()
        if err:
            return err
        body, perr = _read_json_body(request)
        if perr:
            return perr
        try:
            res, conflict = service.update_lease_status(lease_id, body)
        except (ValueError, KeyError, TypeError) as ex:
            return _json_response({"error": str(ex)}, code=400)
        if res is None:
            return _json_response({"error": f"Unknown lease: {lease_id}"}, code=404)
        if res == "conflict":
            return _json_response({"error": conflict}, code=409)
        return _json_response(res, code=200)

    @app.route("/api/broker/v1/runs/<run_id>/artifacts", methods=["POST", "GET"])
    def broker_run_artifacts(run_id):
        err = _guard()
        if err:
            return err
        if request.method == "GET":
            res = service.list_artifacts(run_id)
            if res is None:
                return _json_response({"error": f"Unknown run: {run_id}"}, code=404)
            return _json_response(res, code=200)
        body, perr = _read_json_body(request, max_bytes=65_536)
        if perr:
            return perr
        try:
            res = service.register_artifact(run_id, body)
        except (ValueError, KeyError, TypeError) as ex:
            return _json_response({"error": str(ex)}, code=400)
        if res is None:
            return _json_response({"error": f"Unknown run: {run_id}"}, code=404)
        return _json_response(res, code=201)


def create_standalone_app(service=None, **kwargs):
    """Create a standalone Flask app exposing only the Broker control-plane API."""
    app = Flask("tensornets-broker")
    svc = service or BrokerService(**kwargs)
    register_broker_routes(app, svc)
    app.broker_service = svc
    return app


def main(argv=None):
    cfg = config.load()
    brk = cfg["broker"]
    ap = argparse.ArgumentParser(description="TensorNets standalone Federation Broker (control plane only).")
    ap.add_argument("--host", default=cfg["network"]["bind_host"], help="Bind host (default from config.json)")
    ap.add_argument("--port", type=int, default=brk.get("listen_port", 8710), help="Listen port (default 8710)")
    ap.add_argument("--token", default=os.environ.get("TN_BROKER_TOKEN"), help="Broker authentication token")
    ap.add_argument("--print-token", action="store_true", help="Print the broker authentication token on startup")
    args = ap.parse_args(argv)

    svc = BrokerService(
        token=args.token or config.broker_token(),
        heartbeat_interval_s=brk.get("heartbeat_interval_s", 15),
        lease_ttl_s=brk.get("lease_ttl_s", 300),
        offline_timeout_s=brk.get("offline_timeout_s", 60),
    )
    app = create_standalone_app(svc)
    print(f"TensorNets Broker listening on http://{args.host}:{args.port}", flush=True)
    if args.print_token:
        print(f"Broker Token: {svc.token}", flush=True)

    srv = create_server(app, host=args.host, port=args.port, threads=8, max_request_body_size=_MAX_METADATA_BYTES)

    def terminate(_sig, _frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, terminate)
    try:
        srv.run()
    finally:
        srv.close()


if __name__ == "__main__":
    main()
