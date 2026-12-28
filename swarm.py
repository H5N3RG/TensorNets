"""Opt-in, trackerless private BitTorrent transport for trusted IPv4 networks.

The authenticated coordinator is the rendezvous; no public discovery or WAN
port mapping. SHA-256 is authoritative; BitTorrent v1 piece hashes are only
transport checks. No token, OAuth secret, or URL is placed in torrent metadata.
"""
import base64
import hashlib
import eventlog
import ipaddress
import math
import os
from pathlib import Path
import shutil
import socket
import tempfile
import time

PIECE = 1024 * 1024
MAX_BYTES = 64_000_000_000
NETWORKS = tuple(ipaddress.ip_network(n) for n in
                 ("127.0.0.0/8", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "100.64.0.0/10"))


def shareable_tile(tile):
    # Raw tiles are shared, not just the filtered records used for training.
    # Unknown/mixed/restricted labels stay on the original authorized path.
    if tile.get("format")=="token-artifact":
        return tile.get("license")=="tns-open-derived" and str(tile.get("url","")).startswith("tns://prepared-token/")
    return str(tile.get("license", "")).strip().lower() in {
        "cc0", "cc0-1.0", "public-domain", "public-domain-original",
        "pdm-1.0", "cc-by-4.0", "cc-by-sa-4.0", "cc-by-sa-3.0", "odc-by-1.0", "mit", "apache-2.0",
    }


def trusted_ip(value):
    try:
        addr = ipaddress.IPv4Address(value)
        return any(addr in net for net in NETWORKS)
    except (ValueError, TypeError):
        return False


def route_ip(host, port):
    ip = socket.gethostbyname(host)
    if not trusted_ip(ip):
        raise ValueError("Swarm requires a trusted private IPv4 coordinator")
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect((ip, port))
        local = s.getsockname()[0]
    if not trusted_ip(local):
        raise ValueError("No private IPv4 route")
    return local


def file_hash(path):
    h = hashlib.sha256()
    size = 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(PIECE), b""):
            size += len(chunk)
            h.update(chunk)
    return h.hexdigest(), size


def torrent_name(run_id, digest):
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Invalid artifact hash")
    return hashlib.sha256(f"{run_id}:{digest}".encode()).hexdigest() + ".blob"


def valid_size(size):
    return type(size) is int and 0 < size <= MAX_BYTES


def metadata(path, run_id, digest, size):
    import libtorrent as lt
    pieces = []
    sha = hashlib.sha256()
    count = 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(PIECE), b""):
            sha.update(chunk)
            count += len(chunk)
            pieces.append(hashlib.sha1(chunk).digest())
    if not valid_size(size) or count != size or sha.hexdigest() != digest:
        raise ValueError("Artifact bytes differ from declared SHA-256/size")
    return base64.b64encode(lt.bencode({b"info": {
        b"name": torrent_name(run_id, digest).encode(), b"private": 1,
        b"piece length": PIECE, b"length": size, b"pieces": b"".join(pieces),
    }})).decode("ascii")


def validate_metadata(encoded, run_id, digest, size):
    import libtorrent as lt
    if not valid_size(size) or not isinstance(encoded, str) or len(encoded) > 2_000_000:
        raise ValueError("Invalid torrent size or metadata")
    raw = base64.b64decode(encoded, validate=True)
    obj = lt.bdecode(raw)
    if not isinstance(obj, dict) or set(obj) != {b"info"}:
        raise ValueError("Only trackerless single-file metadata is accepted")
    info = obj[b"info"]
    if (not isinstance(info, dict) or set(info) != {b"name", b"private", b"piece length", b"length", b"pieces"}
            or info[b"name"] != torrent_name(run_id, digest).encode()
            or info[b"private"] != 1 or info[b"piece length"] != PIECE
            or info[b"length"] != size or not isinstance(info[b"pieces"], bytes)
            or len(info[b"pieces"]) != 20 * math.ceil(size / PIECE)
            or lt.bencode(obj) != raw):
        raise ValueError("Invalid private artifact torrent")
    return lt.torrent_info(raw)


class Session:
    def __init__(self, bind_ip, cache_dir):
        import libtorrent as lt
        if not trusted_ip(bind_ip):
            raise ValueError("Swarm must bind to a private IPv4 interface")
        self.bind_ip = bind_ip
        self.temp = tempfile.TemporaryDirectory(prefix="tn-swarm-", dir=cache_dir)
        self.root = Path(self.temp.name)
        self.session = lt.session({"listen_interfaces": f"{bind_ip}:0",
                                   "outgoing_interfaces": bind_ip,
                                   "enable_dht": False, "enable_lsd": False, "enable_ip_notifier": False,
                                   "allow_multiple_connections_per_ip": True,
                                   "enable_upnp": False, "enable_natpmp": False,
                                   "enable_outgoing_utp": False, "enable_incoming_utp": False,
                                   "announce_to_all_trackers": False})
        # Reject public IPv4 and all IPv6 peers, even if a participant leaks metadata.
        filt = lt.ip_filter()
        filt.add_rule("0.0.0.0", "255.255.255.255", 1)
        filt.add_rule("::", "ffff:ffff:ffff:ffff:ffff:ffff:ffff:ffff", 1)
        for net in NETWORKS:
            filt.add_rule(str(net.network_address), str(net.broadcast_address), 0)
        self.session.set_ip_filter(filt)
        self.handles = {}
        deadline = time.monotonic() + 3
        while not self.session.is_listening() and time.monotonic() < deadline:
            time.sleep(.05)
        if not self.session.is_listening():
            self.close()
            raise OSError("Swarm listener unavailable")
        self.port = self.session.listen_port()

    def close(self):
        if getattr(self, "session", None) is not None:
            self.session.pause()
            self.handles.clear()
            self.session = None
        self.temp.cleanup()

    def _add(self, encoded, run_id, digest, size, seed=False):
        import libtorrent as lt
        ti = validate_metadata(encoded, run_id, digest, size)
        name = torrent_name(run_id, digest)
        if name in self.handles:
            return self.handles[name]
        flags = lt.torrent_flags.default_flags & ~lt.torrent_flags.auto_managed & ~lt.torrent_flags.paused
        if seed:
            flags |= lt.torrent_flags.seed_mode
        flags |= lt.torrent_flags.disable_dht | lt.torrent_flags.disable_lsd | lt.torrent_flags.disable_pex
        params = lt.add_torrent_params()
        params.ti, params.save_path, params.flags = ti, str(self.root), flags
        handle = self.session.add_torrent(params)
        self.handles[name] = handle
        return handle

    def seed(self, path, run_id, digest, size, immutable=False):
        name = torrent_name(run_id, digest)
        target = self.root / name
        if name in self.handles and target.is_file() and self.handles[name].status().is_seeding:
            return metadata(target, run_id, digest, size)
        if name in self.handles:
            self.session.remove_torrent(self.handles.pop(name))
        if not target.is_file():
            if immutable:
                try:
                    os.link(path, target)
                except OSError:
                    shutil.copyfile(path, target)
            else:
                shutil.copyfile(path, target)
        try:
            encoded = metadata(target, run_id, digest, size)
            self._add(encoded, run_id, digest, size, seed=True)
            return encoded
        except Exception:
            target.unlink(missing_ok=True)
            raise

    def download(self, report, run_id, digest, size, *, timeout=None):
        name = torrent_name(run_id, digest)
        encoded = report["torrent"]
        if not report.get('peers'):
            raise ValueError('No available seed peers')
        started = time.monotonic()
        handle = self._add(encoded, run_id, digest, size)
        initial = handle.status().total_payload_download
        eventlog.emit("swarm", "peer_download_start", "Looking up pinned artifact on private peers", sha256=digest[:12], bytes_total=size, peer_candidates=len(report["peers"]))
        last = started
        target = self.root / name
        deadline = time.monotonic() + (timeout if timeout is not None else min(600, 12 + size / 1_000_000))
        next_connect = 0
        try:
            while time.monotonic() < deadline:
                status = handle.status()
                now = time.monotonic()
                if now-last >= 5 and not status.is_seeding:
                    eventlog.emit("swarm", "peer_progress", "Peer transfer progress", sha256=digest[:12], peers=status.num_peers,
                                  **eventlog.transfer_fields(max(0, status.total_payload_download-initial), size, started))
                    last = now
                if status.is_seeding:
                    if file_hash(target) != (digest, size):
                        raise ValueError("Swarm artifact SHA-256 mismatch")
                    wire = max(0, status.total_payload_download-initial)
                    eventlog.emit("swarm", "peer_verified" if wire else "swarm_cache_hit",
                                  "Peer artifact SHA-256 verified" if wire else "Existing swarm artifact SHA-256 verified",
                                  sha256=digest[:12], peer_bytes=wire, peers=status.num_peers,
                                  **eventlog.transfer_fields(wire, size, started))
                    return target
                if time.monotonic() >= next_connect:
                    for peer in report.get("peers", [])[:128]:
                        ip, port = peer
                        if trusted_ip(ip) and type(port) is int and 1 <= port <= 65535:
                            try:
                                handle.connect_peer((ip, port))
                            except RuntimeError:
                                pass
                    next_connect = time.monotonic() + 1
                time.sleep(.15)
            raise TimeoutError("Swarm exhausted its transfer deadline")
        except Exception as ex:
            eventlog.emit("swarm", "peer_failed", "Peer transfer failed", "WARN", sha256=digest[:12], error_type=type(ex).__name__, elapsed_s=round(time.monotonic()-started,2))
            self.session.remove_torrent(self.handles.pop(name))
            target.unlink(missing_ok=True)
            raise


def install_verified(source, target, digest, size):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=target.parent)
    os.close(fd)
    tmp = Path(name)
    try:
        shutil.copyfile(source, tmp)
        if file_hash(tmp) != (digest, size):
            raise ValueError("Swarm cache copy failed integrity check")
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


class WorkerCache:
    """One local session per active run; verified tiles can be reseeded across jobs."""
    def __init__(self, server, name, run_id, cache_dir, call):
        from urllib.parse import urlparse
        parsed = urlparse(server)
        bind = route_ip(parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80))
        self.name, self.run_id, self.call = name, run_id, call
        self.session = Session(bind, cache_dir)

    def close(self):
        self.session.close()

    def exchange(self, artifact, action="lookup", **fields):
        import json
        from urllib.parse import quote
        data = {"action": action, "name": self.name, "artifact": artifact,
                "port": self.session.port, **fields}
        return json.loads(self.call(f"/api/runs/{quote(self.run_id, safe='')}/swarm", data))["artifact"]

    def artifact(self, name, http_path):
        report = None
        try:
            report = self.exchange(name)
            digest, size = report["sha256"], report["size_bytes"]
            path = self.session.download(report, self.run_id, digest, size)
            try:
                self.exchange(name, "announce", torrent=report["torrent"])
                eventlog.emit("swarm", "seed_announced", "Verified artifact announced for reseeding", artifact=name, sha256=digest[:12], bytes_total=size)
            except Exception as ex:
                eventlog.emit("swarm", "seed_failed", "Artifact reseed announcement failed", "WARN", artifact=name, error_type=type(ex).__name__)
            print(f"Swarm: verified {name} ({size:,} bytes)", flush=True)
            return path.read_bytes()
        except Exception as ex:
            print(f"Swarm: {name} unavailable, using coordinator HTTP ({type(ex).__name__})", flush=True)
            eventlog.emit("swarm", "http_fallback", "Swarm unavailable; falling back to coordinator HTTP", "WARN", artifact=name, error_type=type(ex).__name__, reason=str(ex))
            raw = self.call(http_path)
            if report and (len(raw) != report['size_bytes'] or hashlib.sha256(raw).hexdigest() != report['sha256']):
                raise ValueError('HTTP fallback differs from run artifact hash')
            return raw

    def bulk(self, tile, cache_dir, fetch):
        """Cache -> swarm -> original source -> verify -> seed in the same swarm."""
        if not shareable_tile(tile):
            return fetch(tile, cache_dir)
        digest, size = tile["sha256"], tile["size_bytes"]
        target = Path(cache_dir) / digest
        if not target.is_file() or file_hash(target) != (digest, size):
            try:
                report = self.exchange("bulk", sha256=digest)
                if not report:
                    eventlog.emit("swarm", "no_seed", "No known seed for tile; using origin", sha256=digest[:12])
                if report:
                    if report["sha256"] != digest or report["size_bytes"] != size:
                        raise ValueError("Rendezvous metadata differs from pinned manifest")
                    path = self.session.download(report, self.run_id, digest, size)
                    install_verified(path, target, digest, size)
                    print(f"Swarm: verified dataset tile {digest[:12]}", flush=True)
            except Exception as ex:
                print(f"Swarm: dataset tile unavailable, using original source ({type(ex).__name__})", flush=True)
                eventlog.emit("swarm", "origin_fallback", "Swarm unavailable; using original dataset source", "WARN", sha256=digest[:12], error_type=type(ex).__name__)
        path = fetch(tile, cache_dir)
        try:
            encoded = self.session.seed(path, self.run_id, digest, size, immutable=True)
            self.exchange("bulk", "announce", sha256=digest, torrent=encoded)
            eventlog.emit("swarm", "seed_announced", "Verified dataset tile announced for reseeding", sha256=digest[:12], bytes_total=size)
        except Exception as ex:
            print(f"Swarm: tile seed unavailable ({type(ex).__name__}); verified local cache retained", flush=True)
        return path
