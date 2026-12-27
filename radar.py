"""Instance Radar, Firewall Admission Policy, and Direct-IP Peer Credential Engine.

Eliminates manual cluster/broker token copy-pasting while keeping strong per-peer security:
- Any TensorNets instance can knock on a Broker or Coordinator using just IP:port.
- Each instance enforces its own Firewall policy (manual, auto_lan, auto_all, closed),
  total & per-role peer quotas, and IP/CIDR/instance-ID allowlist & denylist.
- Upon approval, a per-peer secret is exchanged via a one-time authenticated claim flow
  (X-Knock-Secret) and stored with 0600 permissions in .tensornets/peers.json.
- Revoking or banning a peer immediately invalidates its X-Peer-Id / X-Peer-Secret.
"""
import copy
import hmac
import ipaddress
import json
import os
import re
import secrets
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

import config

_INSTANCE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{2,63}$")
_VALID_ROLES = ("worker", "coordinator", "broker", "peer")
_MAX_PENDING_QUEUE = 100
_RATE_WINDOW_S = 60.0
_RATE_MAX_KNOCKS = 30
_LAN_BEACON_PROTO = "tns-radar-v1"
_LAN_BEACON_INTERVAL_S = 10.0
_LAN_PEER_TTL_S = 35.0
_TAILNET_NET = ipaddress.IPv4Network("100.64.0.0/10")
_IPV6_ULA_NET = ipaddress.IPv6Network("fc00::/7")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())


def normalize_target_address(raw, default_port=8700):
    """Normalize an IP, IP:port, hostname:port, or http(s):// URL into http(s)://host:port."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("Target address is required (e.g. 192.168.1.50:8700).")
    text = raw.strip()
    if len(text) > 512 or any(c.isspace() for c in text):
        raise ValueError("Target address must not contain whitespace.")
    if "://" not in text:
        text = "http://" + text
    parsed = urlsplit(text)
    if parsed.scheme not in ("http", "https"):
        raise ValueError("Target address must use http or https.")
    if not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("Target address must be a clean host:port or http(s)://host:port URL.")
    if parsed.path not in ("", "/"):
        raise ValueError("Target address must not include a URL path.")
    try:
        port = parsed.port
    except ValueError as ex:
        raise ValueError(f"Invalid port in target address: {ex}")
    if port is None:
        port = 443 if parsed.scheme == "https" else int(default_port)
    if not 1 <= port <= 65535:
        raise ValueError("Port must be between 1 and 65535.")
    host = parsed.hostname
    if ":" in host and not host.startswith("["):
        host_fmt = f"[{host}]"
    else:
        host_fmt = host
    return f"{parsed.scheme}://{host_fmt}:{port}"


def _parse_ip(ip_str):
    if not ip_str or not isinstance(ip_str, str):
        return None
    s = ip_str.strip()
    if s.startswith("[") and s.endswith("]"):
        s = s[1:-1]
    try:
        addr = ipaddress.ip_address(s)
    except ValueError:
        return None
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return addr.ipv4_mapped
    return addr


def is_lan_or_tailnet_ip(ip_str):
    """Return True for loopback, RFC1918 private, link-local, Tailscale CGNAT, or IPv6 ULA."""
    addr = _parse_ip(ip_str)
    if addr is None:
        return False
    if addr.is_loopback or addr.is_private or addr.is_link_local:
        return True
    if isinstance(addr, ipaddress.IPv4Address) and addr in _TAILNET_NET:
        return True
    if isinstance(addr, ipaddress.IPv6Address) and addr in _IPV6_ULA_NET:
        return True
    return False


def matches_rule_list(rules, remote_ip="", instance_id=""):
    """Match an instance_id or remote_ip against a list of IP / CIDR / instance_id entries."""
    if not rules:
        return False
    addr = _parse_ip(remote_ip)
    for entry in rules:
        if not isinstance(entry, str):
            continue
        val = entry.strip()
        if not val:
            continue
        if instance_id and val == instance_id:
            return True
        if addr is not None:
            try:
                net = ipaddress.ip_network(val, strict=False)
                if addr.version == net.version and addr in net:
                    return True
            except ValueError:
                pass
    return False


def _default_http_json(method, url, payload=None, headers=None, timeout=10):
    req_headers = {"Accept": "application/json"}
    if headers:
        req_headers.update(headers)
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        req_headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with _OPENER.open(req, timeout=timeout) as resp:
            raw = resp.read()
            body = json.loads(raw.decode("utf-8")) if raw.strip() else {}
            return resp.status, body
    except urllib.error.HTTPError as ex:
        raw = ex.read()
        try:
            body = json.loads(raw.decode("utf-8")) if raw.strip() else {"error": ex.reason}
        except ValueError:
            body = {"error": raw.decode("utf-8", errors="replace") or str(ex)}
        return ex.code, body
    except (urllib.error.URLError, OSError, TimeoutError) as ex:
        raise RuntimeError(f"Could not reach {url}: {ex}")


def _clean_text(value, max_len=64, default=""):
    if not isinstance(value, str):
        return default
    text = value.strip()
    if not text:
        return default
    text = "".join(c for c in text if ord(c) >= 32 and ord(c) != 127)
    return text[:max_len] or default


def _clean_roles(roles):
    if not isinstance(roles, dict):
        return {"coordinator": False, "worker": False, "broker": False}
    return {
        "coordinator": bool(roles.get("coordinator", False)),
        "worker": bool(roles.get("worker", False)),
        "broker": bool(roles.get("broker", False)),
    }


def _clean_capabilities(caps):
    if not isinstance(caps, dict):
        return {}
    out = {}
    for k in ("backend", "device_name", "vram_gb", "ram_gb", "cpu_count", "os"):
        if k in caps:
            v = caps[k]
            if isinstance(v, (int, float, bool)):
                out[k] = v
            elif isinstance(v, str):
                out[k] = _clean_text(v, max_len=96)
    return out


def _discover_broadcast_targets():
    """Return deduplicated IPv4 broadcast targets (subnet broadcasts + 255.255.255.255)."""
    targets = []
    try:
        out = subprocess.check_output(
            ["ip", "-4", "-o", "addr", "show", "up"],
            text=True,
            timeout=1.5,
            stderr=subprocess.DEVNULL,
        )
        for line in out.splitlines():
            parts = line.split()
            if "brd" in parts:
                idx = parts.index("brd")
                if idx + 1 < len(parts):
                    brd = parts[idx + 1]
                    try:
                        ip = ipaddress.IPv4Address(brd)
                        if not ip.is_loopback and str(ip) not in targets:
                            targets.append(str(ip))
                    except ValueError:
                        pass
    except (OSError, subprocess.SubprocessError):
        pass
    if "255.255.255.255" not in targets:
        targets.append("255.255.255.255")
    return targets


class LanRadar:
    """Optional fail-soft UDP beacon for local-network TensorNets peer discovery."""

    def __init__(self, get_beacon_payload, port=8709, on_event=None, clock=None):
        self._get_payload = get_beacon_payload
        self._port = int(port)
        self._on_event = on_event or (lambda _msg, _lvl="INFO": None)
        self._clock = clock or time.time
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._threads = []
        self._sock = None
        self._peers = {}  # instance_id -> {instance_id, name, address, ip, port, roles, capabilities, last_seen}
        self._running = False
        self._last_error = ""
        self._tx_count = 0
        self._rx_count = 0

    def start(self, port=None):
        with self._lock:
            if self._running:
                return True
            if port is not None:
                self._port = int(port)
            self._stop.clear()
            try:
                sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                if hasattr(socket, "SO_REUSEPORT"):
                    try:
                        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
                    except OSError:
                        pass
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
                sock.bind(("", self._port))
                sock.settimeout(1.0)
                self._sock = sock
            except OSError as ex:
                self._last_error = f"UDP bind on port {self._port} failed: {ex}"
                self._on_event(f"LAN radar UDP bind on port {self._port} skipped: {ex}", "INFO")
                self._sock = None
                return False
            self._last_error = ""
            self._running = True
            t_rx = threading.Thread(target=self._rx_loop, name="tns-lan-radar-rx", daemon=True)
            t_tx = threading.Thread(target=self._tx_loop, name="tns-lan-radar-tx", daemon=True)
            self._threads = [t_rx, t_tx]
            t_rx.start()
            t_tx.start()
            return True

    def stop(self):
        with self._lock:
            self._stop.set()
            self._running = False
            sock = self._sock
            self._sock = None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        for t in list(self._threads):
            t.join(timeout=1.5)
        self._threads = []

    def is_running(self):
        with self._lock:
            return self._running

    def _rx_loop(self):
        while not self._stop.is_set():
            sock = self._sock
            if sock is None:
                break
            try:
                raw, addr = sock.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            self._handle_packet(raw, addr[0])

    def _handle_packet(self, raw, sender_ip):
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return
        if not isinstance(data, dict) or data.get("proto") != _LAN_BEACON_PROTO:
            return
        inst_id = str(data.get("instance_id", "")).strip()
        if not _INSTANCE_ID_RE.fullmatch(inst_id):
            return
        own = self._get_payload() or {}
        if inst_id == own.get("instance_id"):
            return
        port = data.get("port", 8700)
        if type(port) is not int or not 1 <= port <= 65535:
            return
        now = float(self._clock())
        entry = {
            "instance_id": inst_id,
            "name": _clean_text(data.get("name"), 64, default=inst_id),
            "ip": sender_ip,
            "port": port,
            "address": f"http://{sender_ip}:{port}",
            "roles": _clean_roles(data.get("roles")),
            "capabilities": _clean_capabilities(data.get("capabilities")),
            "last_seen": now,
        }
        with self._lock:
            self._rx_count += 1
            if len(self._peers) < 256 or inst_id in self._peers:
                self._peers[inst_id] = entry

    def _send_beacon(self):
        sock = self._sock
        if sock is None:
            return False
        payload = dict(self._get_payload() or {})
        payload["proto"] = _LAN_BEACON_PROTO
        encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        if len(encoded) > 2048:
            return False
        sent_any = False
        last_err = ""
        for target in _discover_broadcast_targets():
            try:
                sock.sendto(encoded, (target, self._port))
                sent_any = True
            except OSError as ex:
                last_err = str(ex)
        with self._lock:
            if sent_any:
                self._tx_count += 1
                self._last_error = ""
            elif last_err:
                self._last_error = f"Broadcast error: {last_err}"
        return sent_any

    def broadcast_now(self):
        """Immediately emit a LAN discovery beacon if running."""
        if not self.is_running():
            return False
        return self._send_beacon()

    def status(self):
        with self._lock:
            return {
                "running": self._running,
                "port": self._port,
                "error": self._last_error,
                "tx_count": self._tx_count,
                "rx_count": self._rx_count,
            }

    def _tx_loop(self):
        while not self._stop.is_set():
            if self._sock is None:
                break
            self._send_beacon()
            self._stop.wait(_LAN_BEACON_INTERVAL_S)

    def discovered_peers(self):
        now = float(self._clock())
        with self._lock:
            expired = [k for k, v in self._peers.items() if (now - v["last_seen"]) > _LAN_PEER_TTL_S]
            for k in expired:
                del self._peers[k]
            return sorted(
                [copy.deepcopy(v) for v in self._peers.values()],
                key=lambda item: (item["name"].lower(), item["instance_id"]),
            )


class RadarManager:
    """Manages instance firewall policy, inbound peer knocks/approvals, and outbound links."""

    def __init__(
        self,
        *,
        peers_file=None,
        get_config=None,
        save_config=None,
        on_event=None,
        on_outbound_approved=None,
        on_inbound_changed=None,
        http_fn=None,
        clock=None,
        rate_limit_enabled=True,
    ):
        self._peers_file = Path(peers_file) if peers_file is not None else config.PEERS_FILE
        self._get_config = get_config or config.load
        self._save_config = save_config or config.save
        self._on_event = on_event or (lambda _msg, _lvl="INFO": None)
        self._on_outbound_approved = on_outbound_approved
        self._on_inbound_changed = on_inbound_changed
        self._http = http_fn or _default_http_json
        self._clock = clock or time.time
        self._rate_limit_enabled = bool(rate_limit_enabled)
        self._lock = threading.RLock()
        self._rate_hits = {}  # remote_ip -> [timestamps]
        self._last_seen_flush = {}  # peer_id -> timestamp
        self._poll_threads = {}  # key -> threading.Event (stop)
        self._data = {"inbound_peers": {}, "outbound_links": {}}
        self._load_store()

    @property
    def peers_file(self):
        return self._peers_file

    def _now(self):
        return float(self._clock())

    def _load_store(self):
        with self._lock:
            if not self._peers_file.exists():
                self._data = {"inbound_peers": {}, "outbound_links": {}}
                return
            try:
                raw = json.loads(self._peers_file.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    self._data = {
                        "inbound_peers": dict(raw.get("inbound_peers") or {}),
                        "outbound_links": dict(raw.get("outbound_links") or {}),
                    }
                    return
            except (OSError, ValueError):
                pass
            self._data = {"inbound_peers": {}, "outbound_links": {}}

    def _save_store(self):
        with self._lock:
            parent = self._peers_file.parent
            parent.mkdir(mode=0o700, exist_ok=True)
            try:
                os.chmod(parent, 0o700)
            except OSError:
                pass
            fd, tmp = tempfile.mkstemp(prefix="peers-", dir=str(parent))
            try:
                os.chmod(tmp, 0o600)
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    f.write(json.dumps(self._data, indent=2, ensure_ascii=False) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, self._peers_file)
                os.chmod(self._peers_file, 0o600)
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)

    def _cfg_snapshot(self):
        cfg = self._get_config()
        inst = config.validate_instance(cfg.get("instance"))
        fw = config.validate_firewall(cfg.get("firewall"))
        return cfg, inst, fw

    def _check_rate_limit(self, remote_ip):
        if not self._rate_limit_enabled:
            return True
        now = self._now()
        key = str(remote_ip or "unknown")
        with self._lock:
            hits = [t for t in self._rate_hits.get(key, []) if (now - t) < _RATE_WINDOW_S]
            if len(hits) >= _RATE_MAX_KNOCKS:
                self._rate_hits[key] = hits
                return False
            hits.append(now)
            self._rate_hits[key] = hits
            return True

    def _check_quota(self, fw, requested_role, exclude_instance_id=None):
        approved = [
            p
            for pid, p in self._data["inbound_peers"].items()
            if p.get("status") == "approved" and pid != exclude_instance_id
        ]
        if len(approved) >= fw["max_peers"]:
            return False, f"Total peer limit reached ({fw['max_peers']})."
        role_limits = {
            "worker": ("max_workers", fw["max_workers"]),
            "coordinator": ("max_coordinators", fw["max_coordinators"]),
            "broker": ("max_brokers", fw["max_brokers"]),
        }
        if requested_role in role_limits:
            field_name, limit = role_limits[requested_role]
            role_count = sum(1 for p in approved if p.get("requested_role") == requested_role)
            if role_count >= limit:
                return False, f"Role quota {field_name} reached ({limit})."
        return True, ""

    def evaluate_knock(self, payload, remote_ip, local_roles=None, local_capabilities=None):
        """Evaluate an incoming peer knock against the firewall policy.

        Returns (http_status_code, response_dict).
        """
        if not self._check_rate_limit(remote_ip):
            return 429, {"status": "rejected", "reason": "rate_limited", "error": "Too many knock requests from this IP."}
        if not isinstance(payload, dict):
            return 400, {"error": "Knock payload must be a JSON object."}

        inst_id = str(payload.get("instance_id", "")).strip()
        if not _INSTANCE_ID_RE.fullmatch(inst_id):
            return 400, {"error": "Invalid or missing instance_id."}

        cfg, local_inst, fw = self._cfg_snapshot()
        if inst_id == local_inst["id"]:
            return 400, {"error": "An instance cannot knock on itself."}

        name = _clean_text(payload.get("name"), 64, default=inst_id)
        raw_addr = payload.get("address", "")
        address = ""
        if isinstance(raw_addr, str) and raw_addr.strip():
            try:
                address = normalize_target_address(raw_addr)
            except ValueError:
                address = ""
        roles = _clean_roles(payload.get("roles"))
        req_role = str(payload.get("requested_role") or "").strip().lower()
        if req_role not in _VALID_ROLES:
            if roles["broker"]:
                req_role = "broker"
            elif roles["coordinator"] and not roles["worker"]:
                req_role = "coordinator"
            else:
                req_role = "worker"
        caps = _clean_capabilities(payload.get("capabilities"))
        lroles = _clean_roles(local_roles if local_roles is not None else cfg.get("roles"))
        now = self._now()

        with self._lock:
            existing = self._data["inbound_peers"].get(inst_id)

            # 1. Denylist or banned peer
            if existing and existing.get("status") == "banned":
                return 403, {"status": "denied", "reason": "banned", "error": "This instance is banned by the firewall."}
            if matches_rule_list(fw["denylist"], remote_ip=remote_ip, instance_id=inst_id):
                return 403, {"status": "denied", "reason": "denylisted", "error": "Blocked by firewall denylist."}

            # 2. Firewall closed
            if fw["mode"] == "closed":
                return 403, {"status": "denied", "reason": "firewall_closed", "error": "Firewall is closed to new peers."}

            # 3. Already approved — refresh metadata but NEVER leak peer_secret to unauthenticated re-knock
            if existing and existing.get("status") == "approved":
                existing["name"] = name
                if address:
                    existing["address"] = address
                existing["remote_ip"] = str(remote_ip or "")
                existing["roles"] = roles
                existing["capabilities"] = caps
                existing["last_seen"] = now
                self._save_store()
                return 200, {
                    "status": "approved",
                    "already_approved": True,
                    "instance": local_inst,
                    "roles": lroles,
                }

            # 4. Quota check
            ok_quota, quota_msg = self._check_quota(fw, req_role, exclude_instance_id=inst_id)
            if not ok_quota:
                return 429, {"status": "rejected", "reason": "quota_exceeded", "error": quota_msg}

            # 5. Auto-approve check (allowlist, auto_all, or auto_lan on LAN/Tailscale IP)
            allow_match = matches_rule_list(fw["allowlist"], remote_ip=remote_ip, instance_id=inst_id)
            auto_approve = (
                allow_match
                or fw["mode"] == "auto_all"
                or (fw["mode"] == "auto_lan" and is_lan_or_tailnet_ip(remote_ip))
            )

            first_seen = existing.get("first_seen", now) if existing else now
            if auto_approve:
                peer_secret = secrets.token_urlsafe(32)
                self._data["inbound_peers"][inst_id] = {
                    "instance_id": inst_id,
                    "name": name,
                    "address": address,
                    "remote_ip": str(remote_ip or ""),
                    "roles": roles,
                    "requested_role": req_role,
                    "capabilities": caps,
                    "status": "approved",
                    "peer_secret": peer_secret,
                    "knock_id": "",
                    "knock_poll_secret": "",
                    "secret_claimed": True,
                    "first_seen": first_seen,
                    "last_seen": now,
                    "approved_at": now,
                }
                self._save_store()
                pub_peer = self._public_peer(self._data["inbound_peers"][inst_id])
                reason = "allowlist" if allow_match else fw["mode"]
                self._on_event(f"Auto-approved peer {name} ({inst_id}) from {remote_ip} via {reason}")
                self._notify_inbound_changed(pub_peer)
                return 200, {
                    "status": "approved",
                    "peer_secret": peer_secret,
                    "instance": local_inst,
                    "roles": lroles,
                }

            # 6. Manual approval pending queue (bounded)
            pending_count = sum(
                1
                for pid, p in self._data["inbound_peers"].items()
                if p.get("status") == "pending" and pid != inst_id
            )
            if pending_count >= _MAX_PENDING_QUEUE:
                return 429, {
                    "status": "rejected",
                    "reason": "pending_queue_full",
                    "error": "Pending approval queue is full.",
                }

            knock_id = f"knk-{secrets.token_hex(8)}"
            poll_secret = secrets.token_urlsafe(24)
            self._data["inbound_peers"][inst_id] = {
                "instance_id": inst_id,
                "name": name,
                "address": address,
                "remote_ip": str(remote_ip or ""),
                "roles": roles,
                "requested_role": req_role,
                "capabilities": caps,
                "status": "pending",
                "peer_secret": "",
                "knock_id": knock_id,
                "knock_poll_secret": poll_secret,
                "secret_claimed": False,
                "first_seen": first_seen,
                "last_seen": now,
                "approved_at": None,
            }
            self._save_store()
            self._on_event(f"Incoming knock from {name} ({inst_id}, {remote_ip}) awaiting approval")
            return 202, {
                "status": "pending",
                "knock_id": knock_id,
                "poll_secret": poll_secret,
                "instance": local_inst,
                "roles": lroles,
            }

    def poll_knock(self, knock_id, poll_secret, local_roles=None):
        """Authenticated one-time secret claim for a pending/approved knock."""
        if not knock_id or not isinstance(knock_id, str):
            return 400, {"error": "Invalid knock_id."}
        if not poll_secret or not isinstance(poll_secret, str):
            return 403, {"error": "Missing X-Knock-Secret header."}

        cfg, local_inst, _ = self._cfg_snapshot()
        lroles = _clean_roles(local_roles if local_roles is not None else cfg.get("roles"))

        with self._lock:
            target = None
            for peer in self._data["inbound_peers"].values():
                if peer.get("knock_id") == knock_id:
                    target = peer
                    break
            if target is None:
                return 404, {"error": f"Unknown knock_id: {knock_id}"}
            stored_poll = target.get("knock_poll_secret") or ""
            if not stored_poll or not hmac.compare_digest(stored_poll.encode("utf-8"), poll_secret.encode("utf-8")):
                return 403, {"error": "Invalid knock secret."}

            status = target.get("status")
            if status == "pending":
                return 200, {"status": "pending", "knock_id": knock_id}
            if status == "approved":
                if target.get("secret_claimed"):
                    return 410, {"status": "claimed", "error": "Peer secret has already been claimed."}
                secret_val = target.get("peer_secret") or ""
                if not secret_val:
                    return 500, {"error": "Peer secret unavailable."}
                target["secret_claimed"] = True
                target["knock_poll_secret"] = ""
                self._save_store()
                return 200, {
                    "status": "approved",
                    "peer_secret": secret_val,
                    "instance": local_inst,
                    "roles": lroles,
                }
            return 200, {"status": status}

    def approve_peer(self, instance_id):
        with self._lock:
            peer = self._data["inbound_peers"].get(instance_id)
            if peer is None:
                raise KeyError(f"Unknown peer: {instance_id}")
            _, _, fw = self._cfg_snapshot()
            if peer.get("status") != "approved":
                ok_quota, quota_msg = self._check_quota(
                    fw,
                    peer.get("requested_role", "worker"),
                    exclude_instance_id=instance_id,
                )
                if not ok_quota:
                    raise ValueError(quota_msg)
            peer["status"] = "approved"
            peer["peer_secret"] = secrets.token_urlsafe(32)
            peer["secret_claimed"] = False
            peer["approved_at"] = self._now()
            peer["last_seen"] = self._now()
            self._save_store()
            pub = self._public_peer(peer)
            self._on_event(f"Approved peer {peer['name']} ({instance_id})")
        self._notify_inbound_changed(pub)
        return pub

    def reject_peer(self, instance_id):
        with self._lock:
            peer = self._data["inbound_peers"].get(instance_id)
            if peer is None:
                raise KeyError(f"Unknown peer: {instance_id}")
            peer["status"] = "rejected"
            peer["peer_secret"] = ""
            peer["secret_claimed"] = False
            self._save_store()
            pub = self._public_peer(peer)
            self._on_event(f"Rejected peer {peer['name']} ({instance_id})")
        self._notify_inbound_changed(pub)
        return pub

    def revoke_peer(self, instance_id):
        with self._lock:
            peer = self._data["inbound_peers"].get(instance_id)
            if peer is None:
                raise KeyError(f"Unknown peer: {instance_id}")
            peer["status"] = "revoked"
            peer["peer_secret"] = ""
            peer["knock_poll_secret"] = ""
            peer["secret_claimed"] = False
            self._save_store()
            pub = self._public_peer(peer)
            self._on_event(f"Revoked peer {peer['name']} ({instance_id})")
        self._notify_inbound_changed(pub)
        return pub

    def ban_peer(self, instance_id):
        with self._lock:
            peer = self._data["inbound_peers"].get(instance_id)
            if peer is None:
                raise KeyError(f"Unknown peer: {instance_id}")
            peer["status"] = "banned"
            peer["peer_secret"] = ""
            peer["knock_poll_secret"] = ""
            peer["secret_claimed"] = False
            self._save_store()
            pub = self._public_peer(peer)
            self._on_event(f"Banned peer {peer['name']} ({instance_id})", "WARN")
        self._notify_inbound_changed(pub)
        return pub

    def unban_peer(self, instance_id):
        with self._lock:
            peer = self._data["inbound_peers"].get(instance_id)
            if peer is None:
                raise KeyError(f"Unknown peer: {instance_id}")
            peer["status"] = "revoked"
            peer["peer_secret"] = ""
            peer["knock_poll_secret"] = ""
            peer["secret_claimed"] = False
            self._save_store()
            pub = self._public_peer(peer)
            self._on_event(f"Unbanned peer {peer['name']} ({instance_id})")
        self._notify_inbound_changed(pub)
        return pub

    def _notify_inbound_changed(self, pub_peer):
        if callable(self._on_inbound_changed):
            try:
                self._on_inbound_changed(copy.deepcopy(pub_peer))
            except Exception as ex:
                self._on_event(f"Inbound peer sync hook failed for {pub_peer.get('instance_id')}: {ex}", "ERROR")

    def list_approved_inbound_peers(self):
        with self._lock:
            return [
                self._public_peer(p)
                for p in self._data["inbound_peers"].values()
                if p.get("status") == "approved"
            ]

    def verify_peer_request(self, peer_id, peer_secret, required_role=None):
        """Constant-time verification of X-Peer-Id + X-Peer-Secret for approved inbound peers."""
        if not isinstance(peer_id, str) or not isinstance(peer_secret, str):
            return False
        pid = peer_id.strip()
        psec = peer_secret.strip()
        if not pid or not psec:
            return False
        now = self._now()
        with self._lock:
            peer = self._data["inbound_peers"].get(pid)
            if not peer or peer.get("status") != "approved":
                return False
            stored = peer.get("peer_secret") or ""
            if not stored or not hmac.compare_digest(stored.encode("utf-8"), psec.encode("utf-8")):
                return False
            if required_role and peer.get("requested_role") not in (required_role, "peer"):
                # Allow if peer advertised the capability role in roles dict too
                if not (peer.get("roles") or {}).get(required_role):
                    return False
            peer["last_seen"] = now
            last_flush = self._last_seen_flush.get(pid, 0.0)
            if (now - last_flush) >= 15.0:
                self._last_seen_flush[pid] = now
                try:
                    self._save_store()
                except OSError:
                    pass
            return True

    def _resolve_target_role(self, target_role, remote_roles, local_roles=None):
        if target_role in ("broker", "coordinator"):
            return target_role
        rr = _clean_roles(remote_roles)
        if local_roles is None:
            cfg, _, _ = self._cfg_snapshot()
            lr = _clean_roles(cfg.get("roles"))
        else:
            lr = _clean_roles(local_roles)
        if rr.get("broker") and rr.get("coordinator"):
            return "broker" if lr.get("coordinator") else "coordinator"
        if rr.get("broker") and not rr.get("coordinator"):
            return "broker"
        if rr.get("coordinator"):
            return "coordinator"
        if rr.get("broker"):
            return "broker"
        return "peer"

    def _notify_outbound_approved(self, link):
        if callable(self._on_outbound_approved):
            try:
                self._on_outbound_approved(copy.deepcopy(link))
            except Exception as ex:
                self._on_event(f"Post-approval link hook failed for {link['target_address']}: {ex}", "ERROR")

    def connect_to_peer(
        self,
        target_address,
        *,
        target_role="auto",
        local_address="",
        local_roles=None,
        local_capabilities=None,
        start_background_poll=True,
    ):
        """Knock on a remote Broker or Coordinator by direct IP:port."""
        norm_url = normalize_target_address(target_address)
        trole = str(target_role or "auto").strip().lower()
        if trole not in ("auto", "broker", "coordinator"):
            raise ValueError("target_role must be 'auto', 'broker', or 'coordinator'.")

        cfg, local_inst, _ = self._cfg_snapshot()
        lroles = _clean_roles(local_roles if local_roles is not None else cfg.get("roles"))
        if trole == "broker":
            req_role = "coordinator"
        elif trole == "coordinator":
            req_role = "worker"
        else:
            req_role = "coordinator" if lroles["coordinator"] else "worker"

        payload = {
            "instance_id": local_inst["id"],
            "name": local_inst["name"],
            "address": local_address,
            "roles": lroles,
            "requested_role": req_role,
            "capabilities": _clean_capabilities(local_capabilities),
        }

        code, data = self._http("POST", f"{norm_url}/api/radar/knock", payload=payload)
        if not isinstance(data, dict):
            data = {}
        now = self._now()

        if code >= 400:
            err = data.get("error") or f"Remote firewall returned HTTP {code}"
            with self._lock:
                link = {
                    "key": norm_url,
                    "target_address": norm_url,
                    "target_instance_id": "",
                    "target_name": "",
                    "target_role": trole,
                    "resolved_role": trole if trole != "auto" else "peer",
                    "target_roles": {},
                    "status": "rejected" if code in (403, 429) else "error",
                    "peer_secret": "",
                    "knock_id": "",
                    "knock_poll_secret": "",
                    "last_error": err,
                    "updated_at": now,
                }
                self._data["outbound_links"][norm_url] = link
                self._save_store()
            raise RuntimeError(err)

        remote_inst = data.get("instance") or {}
        remote_roles = _clean_roles(data.get("roles"))
        resolved = self._resolve_target_role(trole, remote_roles, local_roles=lroles)
        status = data.get("status", "pending")

        with self._lock:
            existing = self._data["outbound_links"].get(norm_url) or {}
            peer_secret = data.get("peer_secret") or ""
            if status == "approved" and not peer_secret and existing.get("peer_secret"):
                peer_secret = existing["peer_secret"]
            link = {
                "key": norm_url,
                "target_address": norm_url,
                "target_instance_id": str(remote_inst.get("id") or existing.get("target_instance_id") or ""),
                "target_name": _clean_text(remote_inst.get("name"), 64, default=existing.get("target_name", "")),
                "target_role": trole,
                "resolved_role": resolved,
                "target_roles": remote_roles,
                "status": "approved" if status == "approved" else "pending",
                "peer_secret": peer_secret,
                "knock_id": str(data.get("knock_id") or ""),
                "knock_poll_secret": str(data.get("poll_secret") or ""),
                "last_error": "",
                "updated_at": now,
            }
            self._data["outbound_links"][norm_url] = link
            self._save_store()

        if link["status"] == "approved":
            self._on_event(f"Connected to peer {link['target_name'] or norm_url} ({resolved})")
            self._notify_outbound_approved(link)
        elif link["status"] == "pending":
            self._on_event(f"Knock sent to {norm_url}; awaiting manual approval on remote instance")
            if start_background_poll and link["knock_id"] and link["knock_poll_secret"]:
                self._start_poll_thread(norm_url)

        return self._public_outbound(link)

    def poll_outbound_link(self, key_or_address):
        """Poll a pending outbound knock and claim peer_secret once approved."""
        with self._lock:
            link = self._data["outbound_links"].get(key_or_address)
            if link is None:
                try:
                    norm = normalize_target_address(key_or_address)
                    link = self._data["outbound_links"].get(norm)
                except ValueError:
                    link = None
            if link is None:
                raise KeyError(f"Unknown outbound link: {key_or_address}")
            if link["status"] == "approved":
                return self._public_outbound(link)
            knock_id = link.get("knock_id") or ""
            poll_secret = link.get("knock_poll_secret") or ""
            target_url = link["target_address"]
            trole = link.get("target_role", "auto")
        if not knock_id or not poll_secret:
            raise ValueError("Outbound link has no active knock to poll.")

        code, data = self._http(
            "GET",
            f"{target_url}/api/radar/knock/{knock_id}",
            headers={"X-Knock-Secret": poll_secret},
        )
        if not isinstance(data, dict):
            data = {}
        now = self._now()

        if code >= 400:
            err = data.get("error") or f"Poll failed with HTTP {code}"
            with self._lock:
                cur = self._data["outbound_links"].get(target_url)
                if cur:
                    cur["last_error"] = err
                    if code in (403, 404, 410):
                        cur["status"] = "error"
                    cur["updated_at"] = now
                    self._save_store()
                    return self._public_outbound(cur)
            raise RuntimeError(err)

        status = data.get("status", "pending")
        approved_now = False
        with self._lock:
            cur = self._data["outbound_links"].get(target_url)
            if cur is None:
                raise KeyError(f"Outbound link disappeared: {target_url}")
            cur["updated_at"] = now
            cur["last_error"] = ""
            if status == "approved":
                remote_inst = data.get("instance") or {}
                remote_roles = _clean_roles(data.get("roles"))
                cur["status"] = "approved"
                if data.get("peer_secret"):
                    cur["peer_secret"] = data["peer_secret"]
                cur["knock_poll_secret"] = ""
                if remote_inst.get("id"):
                    cur["target_instance_id"] = str(remote_inst["id"])
                if remote_inst.get("name"):
                    cur["target_name"] = _clean_text(remote_inst["name"], 64)
                if any(remote_roles.values()):
                    cur["target_roles"] = remote_roles
                    cfg_now, _, _ = self._cfg_snapshot()
                    cur["resolved_role"] = self._resolve_target_role(trole, remote_roles, local_roles=cfg_now.get("roles"))
                approved_now = True
            elif status in ("rejected", "revoked", "banned"):
                cur["status"] = status
                cur["knock_poll_secret"] = ""
            self._save_store()
            link_copy = copy.deepcopy(cur)

        if approved_now:
            self._stop_poll_thread(target_url)
            self._on_event(f"Remote peer {link_copy['target_name'] or target_url} approved our connection")
            self._notify_outbound_approved(link_copy)
        return self._public_outbound(link_copy)

    def _start_poll_thread(self, target_url):
        with self._lock:
            prev = self._poll_threads.get(target_url)
            if prev is not None:
                prev.set()
            stop_ev = threading.Event()
            self._poll_threads[target_url] = stop_ev

        def _worker():
            delay = 2.0
            deadline = time.monotonic() + 600.0
            while not stop_ev.is_set() and time.monotonic() < deadline:
                if stop_ev.wait(delay):
                    break
                try:
                    res = self.poll_outbound_link(target_url)
                    if res.get("status") != "pending":
                        break
                except Exception:
                    pass
                delay = min(delay * 1.5, 15.0)
            with self._lock:
                if self._poll_threads.get(target_url) is stop_ev:
                    del self._poll_threads[target_url]

        threading.Thread(target=_worker, name="tns-radar-poll", daemon=True).start()

    def _stop_poll_thread(self, target_url):
        with self._lock:
            ev = self._poll_threads.pop(target_url, None)
        if ev is not None:
            ev.set()

    def stop_all_pollers(self):
        with self._lock:
            events = list(self._poll_threads.values())
            self._poll_threads.clear()
        for ev in events:
            ev.set()

    def get_outbound_link(self, key_or_address):
        """Return the public view of an outbound link by key or address, or None."""
        try:
            norm = normalize_target_address(key_or_address)
        except ValueError:
            norm = key_or_address
        with self._lock:
            link = self._data["outbound_links"].get(key_or_address) or self._data["outbound_links"].get(norm)
            return self._public_outbound(link) if link else None

    def set_outbound_role(self, key_or_address, new_role):
        """Switch an outbound link's target/resolved role between 'broker' and 'coordinator'."""
        role = str(new_role or "").strip().lower()
        if role not in ("broker", "coordinator"):
            raise ValueError("role must be 'broker' or 'coordinator'.")
        try:
            norm = normalize_target_address(key_or_address)
        except ValueError:
            norm = key_or_address
        with self._lock:
            link = self._data["outbound_links"].get(key_or_address) or self._data["outbound_links"].get(norm)
            if link is None:
                raise KeyError(f"Unknown outbound link: {key_or_address}")
            link["target_role"] = role
            link["resolved_role"] = role
            link["updated_at"] = self._now()
            self._save_store()
            return self._public_outbound(link)

    def remove_outbound_link(self, key_or_address):
        """Stop polling and delete an outbound link entry if present."""
        try:
            norm = normalize_target_address(key_or_address)
        except ValueError:
            norm = key_or_address
        self._stop_poll_thread(norm)
        if key_or_address != norm:
            self._stop_poll_thread(key_or_address)
        with self._lock:
            removed = self._data["outbound_links"].pop(norm, None)
            if removed is None and key_or_address != norm:
                removed = self._data["outbound_links"].pop(key_or_address, None)
            if removed is not None:
                self._save_store()
                return True
            return False

    def get_outbound_auth(self, target_url):
        """Return (local_instance_id, peer_secret) if we hold an approved outbound link to target_url."""
        try:
            norm = normalize_target_address(target_url)
        except ValueError:
            return None
        _, local_inst, _ = self._cfg_snapshot()
        with self._lock:
            link = self._data["outbound_links"].get(norm)
            if link and link.get("status") == "approved" and link.get("peer_secret"):
                return local_inst["id"], link["peer_secret"]
        return None

    @staticmethod
    def _public_peer(peer):
        return {
            "instance_id": peer.get("instance_id", ""),
            "name": peer.get("name", ""),
            "address": peer.get("address", ""),
            "remote_ip": peer.get("remote_ip", ""),
            "roles": copy.deepcopy(peer.get("roles") or {}),
            "requested_role": peer.get("requested_role", "worker"),
            "capabilities": copy.deepcopy(peer.get("capabilities") or {}),
            "status": peer.get("status", "pending"),
            "knock_id": peer.get("knock_id", ""),
            "first_seen": peer.get("first_seen"),
            "last_seen": peer.get("last_seen"),
            "approved_at": peer.get("approved_at"),
        }

    @staticmethod
    def _public_outbound(link):
        return {
            "key": link.get("key", link.get("target_address", "")),
            "target_address": link.get("target_address", ""),
            "target_instance_id": link.get("target_instance_id", ""),
            "target_name": link.get("target_name", ""),
            "target_role": link.get("target_role", "auto"),
            "resolved_role": link.get("resolved_role", "peer"),
            "target_roles": copy.deepcopy(link.get("target_roles") or {}),
            "status": link.get("status", "pending"),
            "knock_id": link.get("knock_id", ""),
            "last_error": link.get("last_error", ""),
            "updated_at": link.get("updated_at"),
        }

    def public_state(self, discovered=None):
        """Return a completely secret-free snapshot of instance identity, firewall, and peers."""
        _, inst, fw = self._cfg_snapshot()
        with self._lock:
            pending = []
            approved = []
            rejected_or_banned = []
            for peer in self._data["inbound_peers"].values():
                pub = self._public_peer(peer)
                st = pub["status"]
                if st == "pending":
                    pending.append(pub)
                elif st == "approved":
                    approved.append(pub)
                else:
                    rejected_or_banned.append(pub)
            pending.sort(key=lambda p: -(p.get("last_seen") or 0))
            approved.sort(key=lambda p: (p["name"].lower(), p["instance_id"]))
            rejected_or_banned.sort(key=lambda p: -(p.get("last_seen") or 0))
            outbound = sorted(
                [self._public_outbound(l) for l in self._data["outbound_links"].values()],
                key=lambda l: -(l.get("updated_at") or 0),
            )
        disc = list(discovered or [])
        return {
            "instance": inst,
            "firewall": fw,
            "discovered": disc,
            "pending": pending,
            "approved": approved,
            "rejected_or_banned": rejected_or_banned,
            "outbound": outbound,
            "counts": {
                "pending": len(pending),
                "approved": len(approved),
                "rejected_or_banned": len(rejected_or_banned),
                "outbound": len(outbound),
                "discovered": len(disc),
            },
        }
