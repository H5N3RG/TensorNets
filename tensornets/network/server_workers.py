"""Worker capabilities, local worker lifecycle, Radar-to-worker sync, and role status."""
import os
import json
import re
import socket
import subprocess
import sys
import threading
import time

import config
import core
from tensornets.network import pairing
from tensornets.network import radar
import server_state
import server_training


class WorkerAssignmentError(RuntimeError):
    def __init__(self, message, code):
        super().__init__(message)
        self.code = code


def _resolve_worker_id(worker_id):
    """Resolve an agent-supplied worker id ('local', exact name, case-insensitive name)."""
    wid = str(worker_id or "").strip()
    if not wid:
        raise ValueError("worker_id is required (use 'local' for the local worker or a registered worker name).")
    with server_state.lock:
        names = list(server_state.settings["workers"].keys())
    if wid in names:
        return wid
    if wid.lower() in ("local", "localhost", "local worker"):
        if server_state.local_worker_name in names:
            return server_state.local_worker_name
        local_nodes = [n for n in names if n.endswith("(lokal)")]
        if len(local_nodes) == 1:
            return local_nodes[0]
        raise ValueError(f"No local worker is registered. Registered workers: {names or 'none'}")
    for n in names:
        if n.lower() == wid.lower():
            return n
    raise ValueError(f"Unknown worker '{wid}'. Registered workers: {names or 'none'}")


def _parse_slot_request(slots, n_exp, *, flex=False):
    """Translate agent slot names into one expert slot index.

    Returns (mode, slot) where mode is 'keep', 'auto' or 'set'.
    A worker holds exactly one expert slot; trunk and baseline jobs run on any
    enabled worker that has a slot, so 'trunk'/'baseline' only require a slot.
    """
    if slots is None:
        return "keep", None
    if isinstance(slots, str):
        items = [slots]
    elif isinstance(slots, (list, tuple)):
        items = list(slots)
    elif isinstance(slots, int) and not isinstance(slots, bool):
        items = [slots]
    else:
        raise ValueError("slots must be a list of slot names, a slot name, or 'all'.")
    valid = ", ".join((["trunk"] if flex else ["trunk", "baseline"]) + [f"expert{i}" for i in range(n_exp)]) if n_exp else "dense"
    expert_idx = []
    saw_all = False
    saw_pipeline = False
    for item in items:
        if isinstance(item, bool):
            raise ValueError(f"Invalid slot {item!r}. Valid slots: {valid}")
        if isinstance(item, int):
            idx = item
        else:
            name = str(item).strip().lower().replace(" ", "").replace("_", "").replace("-", "")
            if name == "all":
                saw_all = True
                continue
            if name in (("trunk","stamm") if flex else ("trunk", "baseline", "stamm") if n_exp else ("dense","trunk")):
                saw_pipeline = True
                continue
            m = re.fullmatch(r"(?:expert|slot)?(\d+)", name)
            if not m:
                raise ValueError(f"Unknown slot '{item}'. Valid slots: {valid}, or 'all'.")
            idx = int(m.group(1))
        if not 0 <= idx < n_exp:
            raise ValueError(f"Expert slot {idx} is out of range for {n_exp} expert(s). Valid slots: {valid}")
        if idx not in expert_idx:
            expert_idx.append(idx)
    if len(expert_idx) > 1:
        raise ValueError(
            "A worker can be assigned only one expert slot (it is used for that worker's expert job). "
            f"Got expert slots {expert_idx}; assign different experts to different workers."
        )
    if expert_idx:
        return "set", expert_idx[0]
    if saw_all:
        return "auto", None
    if saw_pipeline:
        return "auto", None
    return "keep", None


def update_worker_assignment(args, *, exact=False):
    a = args or {}
    name = server_training.valid_name(a["name"]) if exact else _resolve_worker_id(a.get("worker_id", a.get("worker", a.get("name"))))
    enabled = a.get("enabled")
    if not exact and isinstance(enabled, str):
        low = enabled.strip().lower()
        if low in ("true", "yes", "1", "on", "enable", "enabled"):
            enabled = True
        elif low in ("false", "no", "0", "off", "disable", "disabled"):
            enabled = False
    if enabled is not None and type(enabled) is not bool:
        raise ValueError("enabled must be a boolean.")
    slots = a.get("slots", a.get("slot"))
    with server_state.lock:
        if not server_state.settings["roles"]["coordinator"]:
            raise WorkerAssignmentError("This instance's coordinator role is disabled", 409)
        n_exp = len(server_state.settings["training"]["experts"])
        flex=server_state.settings["training"]["model"]["arch_type"]=="flexolmo"
        if name not in server_state.settings["workers"]:
            raise WorkerAssignmentError(f"Worker not registered: {name}", 404)
        import server_corpus
        if name in server_state.active or server_corpus.worker_busy(name):
            raise WorkerAssignmentError("Worker is training or preparing a corpus", 409)
        pref = dict(server_state.settings["workers"][name])
        if enabled is None:
            enabled = True
        if exact:
            if type(a.get("enabled")) is not bool or (slots is not None and (type(slots) is not int or not 0 <= slots < n_exp)):
                raise ValueError(f"Invalid worker selection (slot must be 0..{n_exp-1})")
            if enabled and slots is None and n_exp:
                raise ValueError("Enabled workers require a slot")
            mode, slot = "set", slots
        else:
            mode, slot = _parse_slot_request(slots, n_exp, flex=flex)
        current = pref.get("slot")
        if current is not None and not (isinstance(current, int) and 0 <= current < n_exp):
            current = None
        note = ""
        if n_exp == 0:
            new_slot = None
        elif mode == "set":
            new_slot = slot
        else:
            new_slot = current
            if new_slot is None and (enabled or mode == "auto"):
                taken = {
                    p.get("slot") for n, p in server_state.settings["workers"].items()
                    if n != name and p.get("slot") is not None
                }
                free = [i for i in range(n_exp) if i not in taken]
                new_slot = free[0] if free else 0
                note = f"Worker had no slot; auto-assigned expert slot {new_slot}."
        if enabled and new_slot is None and n_exp:
            raise ValueError("Enabled workers require a slot.")
        workers = {**server_state.settings["workers"], name: {**pref, "slot": new_slot, "enabled": enabled}}
        config.save({**server_state.settings, "workers": workers})
        server_state.settings["workers"] = workers
        cancelled = server_state.jobs.pop(name, None)
    server_training.cancel_queued_job(cancelled, "Worker assignment changed")
    if cancelled:
        server_training.advance_pipeline(completed_job=cancelled, error="Worker assignment changed", worker_name=name)
    server_state.event(name, f"Slot {new_slot if new_slot is not None else '-'} | {'enabled' if enabled else 'disabled'}")
    if n_exp == 0:
        assigned = ["dense"] if enabled else []
    elif new_slot is None:
        assigned = []
    elif enabled:
        assigned = ["trunk", f"expert{new_slot}"] if flex else ["trunk", "baseline", f"expert{new_slot}"]
    else:
        assigned = []
    others = []
    with server_state.lock:
        for n, p in server_state.settings["workers"].items():
            if p.get("enabled") and isinstance(p.get("slot"), int):
                others.append(p["slot"])
    unassigned_experts = [f"expert{i}" for i in range(n_exp) if i not in others]
    return {
        "worker_id": name,
        "enabled": enabled,
        "slot": new_slot,
        "slot_name": f"expert{new_slot}" if new_slot is not None else None,
        "assigned_slots": assigned,
        "unassigned_expert_slots": unassigned_experts,
        "note": note,
        "message": (
            f"Worker '{name}' is now {'enabled' if enabled else 'disabled'}"
            + (f" with expert slot {new_slot}." if new_slot is not None else " without a slot.")
        ),
    }


def clean_capabilities(raw):
    """Sanitize a worker capability report; return None if absent or invalid."""
    if not isinstance(raw, dict):
        return None
    out = {}
    backend = raw.get("backend")
    if isinstance(backend, str) and backend.lower() in server_state._CAP_BACKENDS:
        out["backend"] = backend.lower()
    for k in ("device", "device_name", "torch_version", "transformers_version", "peft_version", "device_error", "device_preference"):
        v = raw.get(k)
        if isinstance(v, str):
            out[k] = v[:120]
    for k in ("vram_gb", "ram_gb"):
        v = raw.get(k)
        if v is None:
            out[k] = None
        elif isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v < 1_000_000:
            out[k] = round(float(v), 2)
    for k in ("cpu_count", "device_count", "protocol"):
        v = raw.get(k)
        if type(v) is int and 0 <= v <= 1_000_000:
            out[k] = v
    prec = raw.get("precision_supported", raw.get("precision"))
    if isinstance(prec, list):
        out["precision_supported"] = [p for p in prec if p in ("fp32", "bf16", "fp16")][:3]
    avail = raw.get("available_backends")
    if isinstance(avail, list):
        out["available_backends"] = [b for b in avail if isinstance(b, str) and b in server_state._CAP_BACKENDS][:6]
    return out or None


def store_capabilities(name, d):
    """Attach sanitized capabilities from a worker message to nodes[name] (caller holds lock)."""
    caps = clean_capabilities(d.get("capabilities")) if isinstance(d, dict) else None
    if caps is not None and name in server_state.nodes:
        server_state.nodes[name]["capabilities"] = caps
    return caps


def own_capabilities(*, refresh=False):
    preference = server_state.settings["hardware"].get("device", "auto")
    cached = server_state.coordinator_capabilities
    if refresh or cached is None or cached.get("device_preference") != preference:
        try:
            cached = core.collect_capabilities(preference)
            if cached.get("device_error"):
                # The diagnostic fallback is not the selected worker device.
                for field in ("backend", "device", "device_name", "device_count", "vram_gb", "precision_supported", "precision"):
                    cached.pop(field, None)
        except Exception as ex:
            cached = {"device_preference": preference, "device_error": str(ex)}
        server_state.coordinator_capabilities = cached
    return cached


def _on_radar_outbound_approved(link):
    """Automatically wire an approved Broker or Coordinator outbound link without manual tokens."""
    target_url = link.get("target_address", "")
    resolved = link.get("resolved_role", "")
    if not target_url:
        return
    if resolved == "broker":
        with server_state.lock:
            brk = dict(server_state.settings["broker"])
            urls = list(brk.get("urls") or [])
            if target_url not in urls:
                urls.append(target_url)
            brk["urls"] = urls
            brk["active_index"] = urls.index(target_url)
            brk["enabled"] = True
            updated = {**server_state.settings, "broker": config.validate_broker(brk)}
            config.save(updated)
            server_state.settings["broker"] = updated["broker"]
        if server_state.federation.registered_broker_url != target_url:
            server_state.federation.reset_registration()
        server_state.event("Radar", f"Linked Broker {target_url} via peer credentials (no manual token required)")
    elif resolved == "coordinator":
        addr = target_url.removeprefix("http://").removeprefix("https://")
        with server_state.lock:
            roles = dict(server_state.settings["roles"])
            if roles.get("worker") and (not roles.get("coordinator") or link.get("target_role") == "coordinator"):
                roles["worker_target"] = "remote"
            updated = {**server_state.settings, "remote_address": addr, "roles": roles}
            config.save(updated)
            server_state.settings["remote_address"] = addr
            server_state.settings["roles"] = roles
        server_state.event("Radar", f"Linked remote Coordinator {addr} via peer credentials (no manual token required)")


def _norm_conn_url(raw):
    text = str(raw or "").strip()
    if not text:
        return ""
    try:
        return radar.normalize_target_address(text)
    except ValueError:
        return ""


def list_outbound_connections():
    """Return a unified, secret-free list of all outbound Broker and Coordinator connections."""
    radar_out = server_state.radar_manager.public_state().get("outbound") or []
    with server_state.lock:
        roles = dict(server_state.settings["roles"])
        brk = dict(server_state.settings["broker"])
        brk_enabled = bool(brk.get("enabled"))
        brk_urls = list(brk.get("urls") or [])
        brk_tok = bool(brk.get("token", ""))
        active_brk_url = config.active_broker_url(server_state.settings) if brk_enabled else ""
        rem_addr = configured_remote()
        w_runtime = dict(server_state.worker_runtime)
    fed_st = server_state.federation.status()
    paired = pairing.load_worker()
    paired_url = _norm_conn_url((paired or {}).get("server", ""))
    rem_url = _norm_conn_url(rem_addr)

    by_url = {}
    order = []

    def _ensure(url):
        if url not in by_url:
            by_url[url] = {
                "url": url,
                "name": url.removeprefix("http://").removeprefix("https://"),
                "role": "peer",
                "source": "config",
                "radar_status": None,
                "target_roles": {},
                "knock_id": "",
                "last_error": "",
                "updated_at": 0,
                "has_radar_auth": False,
                "in_broker_urls": False,
                "is_remote_coord": False,
            }
            order.append(url)
        return by_url[url]

    for link in radar_out:
        url = _norm_conn_url(link.get("target_address"))
        if not url:
            continue
        rec = _ensure(url)
        rec["name"] = link.get("target_name") or rec["name"]
        rec["role"] = link.get("resolved_role") or "peer"
        rec["source"] = "radar"
        rec["radar_status"] = link.get("status")
        rec["target_roles"] = dict(link.get("target_roles") or {})
        rec["knock_id"] = link.get("knock_id") or ""
        rec["last_error"] = link.get("last_error") or ""
        rec["updated_at"] = link.get("updated_at") or 0
        rec["has_radar_auth"] = server_state.radar_manager.get_outbound_auth(url) is not None

    for raw_u in brk_urls:
        url = _norm_conn_url(raw_u)
        if not url:
            continue
        rec = _ensure(url)
        rec["in_broker_urls"] = True
        if rec["source"] != "radar":
            rec["role"] = "broker"
            rec["source"] = "token" if brk_tok else "config"

    if rem_url:
        rec = _ensure(rem_url)
        rec["is_remote_coord"] = True
        if rec["source"] != "radar":
            rec["role"] = "coordinator"
            rec["source"] = "paired" if (paired_url == rem_url and bool((paired or {}).get("token"))) else "config"

    out = []
    for url in order:
        rec = by_url[url]
        role = rec["role"]
        rst = rec["radar_status"]
        active = False
        if role == "broker":
            active = bool(brk_enabled and active_brk_url == url)
        elif role == "coordinator":
            active = bool(roles.get("worker") and roles.get("worker_target") == "remote" and rem_url == url)

        has_creds = bool(
            rec["has_radar_auth"]
            or (role == "broker" and brk_tok)
            or (role == "coordinator" and paired_url == url and bool((paired or {}).get("token")))
        )

        state = "disconnected"
        detail = ""
        if rst == "pending":
            state = "pending"
            detail = "Awaiting approval on remote instance"
        elif rst in ("rejected", "revoked", "banned", "error"):
            state = "failing"
            detail = rec["last_error"] or f"Remote status: {rst}"
        elif role == "broker":
            if active:
                if not roles.get("coordinator"):
                    state = "failing"
                    detail = "Coordinator role is disabled on this instance"
                elif not has_creds:
                    state = "failing"
                    detail = "Missing Broker credentials"
                elif fed_st.get("last_error") and fed_st.get("broker_url") == url:
                    state = "failing"
                    detail = str(fed_st["last_error"])
                else:
                    state = "connected"
                    detail = f"Registered ({fed_st['network_id']})" if fed_st.get("registered") and fed_st.get("broker_url") == url else "Active Broker"
            else:
                state = "disconnected"
                detail = "Approved, inactive" if rec["has_radar_auth"] else "Disconnected"
        elif role == "coordinator":
            if active:
                if not roles.get("worker"):
                    state = "failing"
                    detail = "Worker role is disabled on this instance"
                elif not has_creds:
                    state = "failing"
                    detail = "Not authenticated with remote Coordinator"
                elif w_runtime.get("phase") == "error":
                    state = "failing"
                    detail = "Worker startup error"
                else:
                    state = "connected"
                    detail = f"Worker {w_runtime.get('phase', 'ready')}"
            else:
                state = "disconnected"
                detail = "Approved, inactive" if rec["has_radar_auth"] else "Disconnected"
        else:
            state = "disconnected"
            detail = "Role unresolved — choose Broker or Coordinator"

        out.append({
            "url": url,
            "name": rec["name"],
            "role": role,
            "source": rec["source"],
            "radar_status": rst,
            "active": active,
            "state": state,
            "state_detail": detail,
            "has_credentials": has_creds,
            "can_activate": bool(not active and rst != "pending" and rst not in ("rejected", "revoked", "banned")),
            "can_switch_role": True,
            "can_disconnect": bool(active or rst == "pending"),
            "can_remove": bool(not active),
            "target_roles": rec["target_roles"],
            "knock_id": rec["knock_id"],
            "updated_at": rec["updated_at"],
        })
    return out


def activate_connection(raw_url, role=None):
    """Activate an outbound Broker or remote Coordinator connection."""
    url = radar.normalize_target_address(raw_url)
    link = server_state.radar_manager.get_outbound_link(url)
    chosen = str(role or "").strip().lower()
    if chosen not in ("broker", "coordinator"):
        if link and link.get("resolved_role") in ("broker", "coordinator"):
            chosen = link["resolved_role"]
        else:
            with server_state.lock:
                in_brk = url in (server_state.settings["broker"].get("urls") or [])
            chosen = "broker" if in_brk else "coordinator"

    if chosen == "broker":
        with server_state.lock:
            brk = dict(server_state.settings["broker"])
            urls = list(brk.get("urls") or [])
            if url not in urls:
                urls.append(url)
            brk["urls"] = urls
            brk["active_index"] = urls.index(url)
            brk["enabled"] = True
            updated = {**server_state.settings, "broker": config.validate_broker(brk)}
            config.save(updated)
            server_state.settings["broker"] = updated["broker"]
        if server_state.federation.registered_broker_url != url:
            server_state.federation.reset_registration()
        server_state.event("Network", f"Activated Broker connection {url}")
    else:
        addr = url.removeprefix("http://").removeprefix("https://")
        with server_state.lock:
            roles = dict(server_state.settings["roles"])
            if roles.get("worker"):
                roles["worker_target"] = "remote"
            updated = {**server_state.settings, "remote_address": addr, "roles": roles}
            config.save(updated)
            server_state.settings["remote_address"] = addr
            server_state.settings["roles"] = roles
        server_state.event("Network", f"Activated remote Coordinator connection {addr}")
    return list_outbound_connections()


def switch_connection_role(raw_url, new_role):
    """Switch an outbound connection between Broker and Coordinator roles."""
    url = radar.normalize_target_address(raw_url)
    target = str(new_role or "").strip().lower()
    if target not in ("broker", "coordinator"):
        raise ValueError("role must be 'broker' or 'coordinator'.")

    link = server_state.radar_manager.get_outbound_link(url)
    if link is not None:
        link = server_state.radar_manager.set_outbound_role(url, target)

    with server_state.lock:
        was_active_broker = bool(
            server_state.settings["broker"].get("enabled")
            and config.active_broker_url(server_state.settings) == url
        )
        was_active_remote = bool(_norm_conn_url(configured_remote()) == url)

    is_approved = bool(link and link.get("status") == "approved")

    if target == "coordinator":
        if was_active_broker:
            with server_state.lock:
                brk = dict(server_state.settings["broker"])
                brk["enabled"] = False
                brk["active_index"] = None
                updated = {**server_state.settings, "broker": config.validate_broker(brk)}
                config.save(updated)
                server_state.settings["broker"] = updated["broker"]
            server_state.federation.reset_registration()
        if is_approved or was_active_broker:
            activate_connection(url, role="coordinator")
    else:
        if was_active_remote:
            with server_state.lock:
                new_roles = dict(server_state.settings["roles"])
                if new_roles.get("coordinator") and new_roles.get("worker"):
                    new_roles["worker_target"] = "local"
                updated = {**server_state.settings, "remote_address": "", "roles": new_roles}
                config.save(updated)
                server_state.settings["remote_address"] = ""
                server_state.settings["roles"] = new_roles
        if is_approved or was_active_remote:
            activate_connection(url, role="broker")

    server_state.event("Network", f"Switched connection {url} role to {target}")
    return list_outbound_connections()


def disconnect_connection(raw_url, remove=False):
    """Disconnect an outbound Broker or remote Coordinator connection (and optionally remove it)."""
    url = radar.normalize_target_address(raw_url)
    with server_state.lock:
        brk = dict(server_state.settings["broker"])
        urls = list(brk.get("urls") or [])
        cur_active = config.active_broker_url(server_state.settings)
        brk_changed = False
        if cur_active == url and brk.get("enabled"):
            brk["enabled"] = False
            brk["active_index"] = None
            brk_changed = True
        if remove and url in urls:
            old_active = cur_active
            urls = [u for u in urls if u != url]
            brk["urls"] = urls
            if old_active == url or not urls:
                brk["enabled"] = False
                brk["active_index"] = None
            elif old_active in urls:
                brk["active_index"] = urls.index(old_active)
            else:
                brk["active_index"] = None
            brk_changed = True

        roles = dict(server_state.settings["roles"])
        rem_changed = False
        if _norm_conn_url(server_state.settings.get("remote_address", "")) == url:
            if roles.get("coordinator") and roles.get("worker"):
                roles["worker_target"] = "local"
            rem_changed = True

        if brk_changed or rem_changed:
            updated = dict(server_state.settings)
            if brk_changed:
                updated["broker"] = config.validate_broker(brk)
            if rem_changed:
                updated["remote_address"] = ""
                updated["roles"] = roles
            config.save(updated)
            if brk_changed:
                server_state.settings["broker"] = updated["broker"]
            if rem_changed:
                server_state.settings["remote_address"] = ""
                server_state.settings["roles"] = roles

    if brk_changed:
        server_state.federation.reset_registration()

    paired = pairing.load_worker()
    if paired and _norm_conn_url(paired.get("server", "")) == url:
        try:
            pairing.PAIR_FILE.unlink(missing_ok=True)
        except OSError:
            pass

    link = server_state.radar_manager.get_outbound_link(url)
    if link is not None:
        server_state.radar_manager._stop_poll_thread(url)
        if remove or link.get("status") != "approved":
            server_state.radar_manager.remove_outbound_link(url)

    server_state.event("Network", f"{'Removed' if remove else 'Disconnected'} outbound connection {url}")
    return list_outbound_connections()


def ensure_local_worker_registered():
    """Ensure the local machine appears in the worker roster whenever local worker mode is active."""
    caps = own_capabilities()
    with server_state.lock:
        roles = server_state.settings.get("roles") or {}
        if not (roles.get("coordinator") and roles.get("worker") and roles.get("worker_target") == "local"):
            return False
        changed = False
        if server_state.local_worker_name not in server_state.settings["workers"]:
            workers = {**server_state.settings["workers"], server_state.local_worker_name: {"slot": None, "enabled": False}}
            config.save({**server_state.settings, "workers": workers})
            server_state.settings["workers"] = workers
            changed = True
        existing = server_state.nodes.get(server_state.local_worker_name)
        if existing is None:
            server_state.nodes[server_state.local_worker_name] = {
                "device": caps.get("device") if not caps.get("device_error") else None,
                "seen": 0,
                "protocol": 3,
                "local_worker": True,
                "capabilities": caps,
            }
        else:
            existing.setdefault("device", server_state.settings["hardware"]["device"])
            existing.setdefault("protocol", 3)
            existing["local_worker"] = True
            # New/idle local process: old capabilities are not a live report.
            if time.time() - existing.get("seen", 0) >= 15:
                existing["device"] = caps.get("device") if not caps.get("device_error") else None
                existing["capabilities"] = caps
        return changed


def _peer_is_worker(peer):
    if not isinstance(peer, dict):
        return False
    if peer.get("requested_role") == "worker":
        return True
    roles = peer.get("roles") or {}
    return bool(roles.get("worker"))


def _clean_peer_worker_name(peer):
    raw = str(peer.get("name") or peer.get("instance_id") or "worker").strip()
    raw = "".join(ch if (32 <= ord(ch) < 127) else " " for ch in raw).strip()
    return (raw[:64] or str(peer.get("instance_id") or "worker")[:64])


def _sync_radar_peer_worker(peer):
    """Sync an inbound Radar peer's approval state into the Coordinator's worker roster."""
    if not isinstance(peer, dict):
        return
    inst_id = str(peer.get("instance_id") or "").strip()
    if not inst_id:
        return
    status = str(peer.get("status") or "")
    cancelled = None
    with server_state.lock:
        workers = dict(server_state.settings["workers"])
        existing_name = next((n for n, pref in workers.items() if pref.get("peer_id") == inst_id), None)

        if status == "approved" and _peer_is_worker(peer):
            addr = str(peer.get("address") or "").strip()
            endpoint = addr.removeprefix("http://").removeprefix("https://").rstrip("/")
            if not endpoint and peer.get("remote_ip"):
                endpoint = str(peer["remote_ip"])
            wname = existing_name
            if wname is None:
                base = _clean_peer_worker_name(peer)
                if base == server_state.local_worker_name or (base in workers and workers[base].get("peer_id") not in (None, inst_id)):
                    suffix = f" ({inst_id[-6:]})"
                    wname = f"{base[:64 - len(suffix)]}{suffix}"
                else:
                    wname = base
            prev = dict(workers.get(wname) or {"slot": None, "enabled": False})
            new_pref = {
                **prev,
                "slot": prev.get("slot"),
                "enabled": bool(prev.get("enabled", False)),
                "peer_id": inst_id,
                "radar_approved": True,
            }
            if endpoint:
                new_pref["endpoint"] = endpoint
            if workers.get(wname) != new_pref:
                workers[wname] = new_pref
                config.save({**server_state.settings, "workers": workers})
                server_state.settings["workers"] = workers
            caps = clean_capabilities(peer.get("capabilities"))
            existing_node = server_state.nodes.get(wname)
            cur_node = dict(existing_node or {})
            if not cur_node.get("device"):
                dev = (caps or {}).get("device_name") or (caps or {}).get("backend") or "auto"
                cur_node["device"] = str(dev)[:80]
            cur_node.setdefault("seen", 0)
            cur_node.setdefault("protocol", 3)
            cur_node["peer_id"] = inst_id
            if caps and not cur_node.get("capabilities"):
                cur_node["capabilities"] = caps
            if existing_node != cur_node:
                server_state.nodes[wname] = cur_node
        elif status in ("revoked", "banned", "rejected") and existing_name is not None:
            if existing_name in server_state.active:
                prev = dict(workers[existing_name])
                prev["enabled"] = False
                prev["radar_approved"] = False
                workers[existing_name] = prev
                config.save({**server_state.settings, "workers": workers})
                server_state.settings["workers"] = workers
                cancelled = server_state.jobs.pop(existing_name, None)
            else:
                workers.pop(existing_name, None)
                config.save({**server_state.settings, "workers": workers})
                server_state.settings["workers"] = workers
                server_state.nodes.pop(existing_name, None)
                cancelled = server_state.jobs.pop(existing_name, None)

    if cancelled:
        server_training.cancel_queued_job(cancelled, "Worker authorization revoked")
        server_training.advance_pipeline(completed_job=cancelled, error="Worker authorization revoked", worker_name=existing_name)


def _sync_all_approved_radar_workers():
    for peer in server_state.radar_manager.list_approved_inbound_peers():
        _sync_radar_peer_worker(peer)


def _lan_beacon_payload():
    with server_state.lock:
        inst = dict(server_state.settings.get("instance") or config.default_instance())
        roles = dict(server_state.settings["roles"])
        port = int(server_state.active_address.get("port") or server_state.settings["network"]["port"])
    caps = own_capabilities()
    return {
        "instance_id": inst["id"],
        "name": inst["name"],
        "port": port,
        "roles": {
            "coordinator": bool(roles.get("coordinator")),
            "worker": bool(roles.get("worker")),
            "broker": bool(roles.get("broker")),
        },
        "capabilities": {
            "backend": caps.get("backend", ""),
            "device_name": caps.get("device_name", ""),
            "vram_gb": caps.get("vram_gb", 0),
            "ram_gb": caps.get("ram_gb", 0),
        },
    }


def aggregate_worker_capabilities():
    """Summarize aggregate capabilities of online workers known to this Coordinator."""
    now = time.time()
    with server_state.lock:
        total = len(server_state.settings["workers"])
        online_cnt = 0
        backends = set()
        precisions = set()
        total_vram = 0.0
        total_ram = 0.0
        for name in server_state.settings["workers"]:
            v = server_state.nodes.get(name, {})
            if now - v.get("seen", 0) < 15:
                online_cnt += 1
                caps = v.get("capabilities") or {}
                b = caps.get("backend")
                if b:
                    backends.add(str(b).lower())
                for p in caps.get("precision") or []:
                    precisions.add(str(p).lower())
                if caps.get("vram_gb"):
                    total_vram += float(caps["vram_gb"])
                if caps.get("ram_gb"):
                    total_ram += float(caps["ram_gb"])
    return {
        "worker_count": total,
        "online_workers": online_cnt,
        "backends": sorted(backends),
        "precisions": sorted(precisions),
        "total_vram_gb": round(total_vram, 2),
        "total_ram_gb": round(total_ram, 2),
        "protocol": 3,
    }


def configured_remote():
    """Use explicit address or migrate previously trusted pairing automatically."""
    address = server_state.settings.get("remote_address", "")
    if address:
        return address
    paired = pairing.load_worker()
    return (paired or {}).get("server", "").removeprefix("http://")


def role_status():
    with server_state.lock:
        roles = config.roles_compat_view(server_state.settings)
        address = configured_remote()
    paired = pairing.load_worker()
    remote = (paired or {}).get("server")
    return {
        "roles": roles,
        "worker_runtime": dict(server_state.worker_runtime),
        "remote_address": address,
        "remote_server": remote if remote == "http://" + address else None,
        "worker_name": (paired or {}).get("name") or socket.gethostname(),
        "hardware": dict(server_state.settings["hardware"]),
        "capabilities": own_capabilities(),
        "instance": dict(server_state.settings.get("instance", {})),
        "setup_completed": bool(server_state.settings.get("setup_completed", False)),
    }


def run_local_worker(stop, host, port, name, device):
    """Reconcile runtime roles with one supervised child. Drain on role changes."""
    address = "127.0.0.1" if host in ("0.0.0.0", "", "::") else host
    stopfile = config.STATE / f"worker-stop-{os.getpid()}"
    proc = None
    current = None
    retry = 0

    def desired():
        with server_state.lock:
            roles = dict(server_state.settings["roles"])
            hw_dev = server_state.settings["hardware"]["device"]
        if not roles["worker"]:
            return None
        if roles["worker_target"] == "local" and roles["coordinator"]:
            return (f"http://{address}:{port}", name, hw_dev, server_state.TOKEN, None, True)
        if roles["worker_target"] == "remote":
            rem = configured_remote()
            if rem:
                p = pairing.load_worker()
                if p and p["server"] == "http://" + rem:
                    return (p["server"], p.get("name") or socket.gethostname(), hw_dev, p["token"], None, False)
                peer_auth = server_state.radar_manager.get_outbound_auth(rem)
                if peer_auth is not None:
                    norm_rem = radar.normalize_target_address(rem)
                    inst_name = (server_state.settings.get("instance") or {}).get("name") or socket.gethostname()
                    return (norm_rem, inst_name, hw_dev, None, peer_auth, False)
        return None

    try:
        while not stop.is_set():
            want = desired()
            if proc is not None and proc.poll() is not None:
                if current is not None and current[5]:
                    with server_state.lock:
                        if current[1] in server_state.nodes:
                            server_state.nodes[current[1]]["seen"] = 0
                server_state.event(current[1] if current else "Worker", "Worker process exited")
                proc = None
                current = None
                retry = time.monotonic() + 0.5
            if proc is not None and want != current:
                stopfile.touch()
                server_state.worker_runtime.update({"phase": "draining", "target": current[0]})
            elif proc is not None and stopfile.exists():
                server_state.worker_runtime.update({"phase": "draining", "target": current[0]})
            elif proc is None and want is not None and time.monotonic() >= retry:
                stopfile.unlink(missing_ok=True)
                url, worker_name, dev, tok, peer_auth, local = want
                command = [sys.executable, "-u", str(server_state.ROOT / "node.py"), url, "--name", worker_name, "--device", dev, "--stop-file", str(stopfile)]
                if local:
                    ensure_local_worker_registered()
                    command.append("--local-worker")
                child_env = dict(os.environ)
                child_env.pop("TN_TOKEN", None)
                child_env.pop("TN_PEER_ID", None)
                child_env.pop("TN_PEER_SECRET", None)
                secret_to_redact = ""
                if peer_auth is not None:
                    child_env["TN_PEER_ID"] = peer_auth[0]
                    child_env["TN_PEER_SECRET"] = peer_auth[1]
                    secret_to_redact = peer_auth[1]
                else:
                    child_env["TN_TOKEN"] = tok
                    secret_to_redact = tok
                try:
                    proc = subprocess.Popen(command, cwd=server_state.ROOT, env=child_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
                    current = want
                    server_state.event(worker_name, f"Worker process started · Target {url}")

                    def collect(child, worker_name, local, secret):
                        for line in child.stdout:
                            line = line.strip().replace(secret, "[redacted]")
                            if not line or (local and line.startswith("TRAIN ")):
                                continue
                            if line.startswith("DIAG "):
                                try:
                                    entry = json.loads(line[5:])
                                    if local:
                                        with server_state.lock:
                                            server_state.ingest_worker_diagnostics(worker_name, server_state.active.get(worker_name),
                                                {"job_id":entry.get("job_id"),"events":[entry]}, peer_secret=secret)
                                    else:
                                        server_state.event(worker_name, entry.get("message",""), entry.get("level","INFO"),
                                            category=entry.get("category","worker"), code=entry.get("code",""),
                                            details=entry.get("details"), extra_secrets=(secret,))
                                    continue
                                except (ValueError,TypeError):
                                    pass
                            server_state.event(worker_name, line, "TRAIN" if line.startswith("TRAIN ") else "ERROR" if any(word in line for word in ("Error:", "Training failed:", "Fehler", "fehlgeschlagen")) else "INFO")
                        child.stdout.close()

                    threading.Thread(target=collect, args=(proc, worker_name, local, secret_to_redact), daemon=True).start()
                    server_state.worker_runtime.update({"phase": "running", "target": url, "device": dev, "name": worker_name})
                except OSError as ex:
                    server_state.event(worker_name, f"Worker failed to start: {ex}", "ERROR")
                    retry = time.monotonic() + 3
                    server_state.worker_runtime.update({"phase": "error", "target": url})
            elif proc is None and want is None:
                with server_state.lock:
                    role = dict(server_state.settings["roles"])
                    hw_dev = server_state.settings["hardware"]["device"]
                server_state.worker_runtime.update({"phase": "waiting_pair" if role["worker"] else "disabled", "target": None, "device": hw_dev, "name": None})
            stop.wait(0.25)
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        stopfile.unlink(missing_ok=True)

