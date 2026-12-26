"""Worker capabilities, local worker lifecycle, Radar-to-worker sync, and role status."""
import os
import re
import socket
import subprocess
import sys
import threading
import time

import config
import core
import pairing
import radar
import server_state
import server_training


def clean_capabilities(raw):
    """Sanitize a worker capability report; return None if absent or invalid."""
    if not isinstance(raw, dict):
        return None
    out = {}
    backend = raw.get("backend")
    if isinstance(backend, str) and backend.lower() in server_state._CAP_BACKENDS:
        out["backend"] = backend.lower()
    for k in ("device", "device_name", "torch_version", "device_error"):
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
        out["available_backends"] = [b for b in avail if isinstance(b, str) and b in server_state._CAP_BACKENDS][:5]
    return out or None


def store_capabilities(name, d):
    """Attach sanitized capabilities from a worker message to nodes[name] (caller holds lock)."""
    caps = clean_capabilities(d.get("capabilities")) if isinstance(d, dict) else None
    if caps is not None and name in server_state.nodes:
        server_state.nodes[name]["capabilities"] = caps
    return caps


def own_capabilities():
    if server_state.coordinator_capabilities is None:
        try:
            server_state.coordinator_capabilities = core.collect_capabilities(server_state.settings["hardware"].get("device", "auto"))
        except Exception as ex:
            server_state.coordinator_capabilities = {"backend": "cpu", "device": "cpu", "device_error": str(ex)}
    return server_state.coordinator_capabilities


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
                "device": server_state.settings["hardware"]["device"],
                "seen": 0,
                "protocol": 3,
                "local_worker": True,
                "capabilities": caps,
            }
        else:
            existing.setdefault("device", server_state.settings["hardware"]["device"])
            existing.setdefault("protocol", 3)
            existing["local_worker"] = True
            if not existing.get("capabilities"):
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
                server_state.jobs.pop(existing_name, None)
            else:
                workers.pop(existing_name, None)
                config.save({**server_state.settings, "workers": workers})
                server_state.settings["workers"] = workers
                server_state.nodes.pop(existing_name, None)
                server_state.jobs.pop(existing_name, None)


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

