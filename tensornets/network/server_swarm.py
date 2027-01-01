"""Authenticated, run-scoped rendezvous; no public tracker or peer discovery."""
import json
from pathlib import Path
import threading
import time

import config
import server_state
import server_training
from tensornets.network import swarm

_lock = threading.RLock()
_run = None
_seed = None
_records = {}
_file_hashes = {}
_seeded = set()


def reset():
    global _seed, _run
    with _lock:
        if _seed is not None:
            _seed.close()
        _seed = None
        _run = None
        _records.clear()
        _file_hashes.clear()
        _seeded.clear()


def close_run(run_id):
    with _lock:
        if _run==run_id:reset()


def _record(run_id, digest, size, encoded):
    key = (run_id, digest)
    item = _records.get(key)
    if item is None:
        swarm.validate_metadata(encoded, run_id, digest, size)
        item = {"sha256": digest, "size_bytes": size, "torrent": encoded, "peers": {}}
        _records[key] = item
    elif item["torrent"] != encoded or item["size_bytes"] != size:
        raise ValueError("Torrent metadata differs from existing run artifact")
    return item


def _report(item):
    if item is None:
        return None
    now = time.monotonic()
    item["peers"] = {p: ts for p, ts in item["peers"].items() if now - ts < 3600}
    return {**{k: v for k, v in item.items() if k != "peers"}, "peers": list(item["peers"])[:128]}


def _tile(run_id, digest):
    path = server_training.run_dir_for(run_id) / "dataset-manifest.json"
    if not path.is_file():
        raise ValueError("No pinned bulk manifest for this run")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for tile in manifest.get("tiles", []):
        if tile["sha256"] == digest:
            import corpus_store
            return corpus_store.validate_tile(tile)
    raise ValueError("Tile not in this run's pinned dataset manifest")


def _artifact_path(run_id, job, artifact):
    rdir = server_training.run_dir_for(run_id)
    artifacts = job.get("artifacts", {})
    if artifact == "trunk" and job["type"] == "expert":
        return rdir / "trunk.pt"
    if artifact == "corpus" and "corpus" in artifacts:
        return server_training.corpus_path(job["training"])
    if artifact == "tokenizer" and "tokenizer" in artifacts:
        return rdir / "tokenizer.json"
    if artifact == "resume" and "resume" in artifacts:
        if job.get("graph_recipe",{}).get("resume"):
            return rdir/"resume-source.pt"
        label = f'expert{job["slot"]}' if job["type"] == "expert" else job["type"]
        return rdir / (label + ".pt")
    raise ValueError("Artifact not assigned to this job")


def exchange(run_id, body, remote_ip, peer_id=""):
    global _run, _seed
    if not server_state.settings["network"].get("private_swarm", False):
        return {"error": "Private swarm disabled"}, 409
    if not swarm.trusted_ip(remote_ip):
        return {"error": "Swarm only accepts private IPv4 peers"}, 403
    name = server_training.valid_name(body["name"])
    with server_state.lock:
        job = server_state.active.get(name)
        pref = server_state.settings["workers"].get(name, {})
        if not job or job.get("run_id") != run_id or not pref.get("enabled"):
            return {"error": "No active authorized job for this run"}, 403
        if peer_id and pref.get("peer_id") != peer_id:
            return {"error": "Peer identity mismatch"}, 403
    artifact = body.get("artifact")
    action = body.get("action", "lookup")
    port = body.get("port")
    if action not in ("lookup", "announce") or type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("Invalid swarm action or port")
    with _lock:
        if _run != run_id:
            reset()
            _run = run_id
        if artifact == "bulk":
            digest = body.get("sha256", "")
            tile = _tile(run_id, digest)
            size = tile["size_bytes"]
            if not swarm.valid_size(size):
                return {"error":"Original file exceeds private torrent transport limit; use HTTP"},409
            item = _records.get((run_id, digest))
            if item is None and str(tile.get("url","")).startswith("tns://prepared/") and action=="lookup":
                # Builder-produced tiles already exist in the coordinator CAS.
                # Seed lazily; workers can also obtain the same verified tile via HTTP.
                path = Path(server_state.ROOT)/".tensornets"/"dataset_cache"/digest
                if path.is_file():
                    if _seed is None:
                        bind=server_state.active_address["bind_host"]
                        if bind=="0.0.0.0":bind=config.lan_ip()
                        _seed=swarm.Session(bind,server_training.run_dir_for(run_id))
                    encoded=_seed.seed(path,run_id,digest,size,immutable=True)
                    item=_record(run_id,digest,size,encoded)
                    _seeded.add(digest)
            if action == "announce":
                item = _record(run_id, digest, size, body["torrent"])
        else:
            path = _artifact_path(run_id, job, artifact)
            if not path.is_file():
                return {"error": "Artifact unavailable"}, 409
            st = path.stat()
            signature = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
            cached = _file_hashes.get(path)
            if cached is None or cached[0] != signature:
                cached = (signature, swarm.file_hash(path))
                _file_hashes[path] = cached
            digest, size = cached[1]
            if not swarm.valid_size(size):
                return {"error": "Artifact exceeds swarm size limit"}, 409
            item = _records.get((run_id, digest))
            if item is None:
                if _seed is None:
                    bind = server_state.active_address["bind_host"]
                    if bind == "0.0.0.0":
                        bind = config.lan_ip()
                    _seed = swarm.Session(bind, server_training.run_dir_for(run_id))
                encoded = _seed.seed(path, run_id, digest, size)
                item = _record(run_id, digest, size, encoded)
                _seeded.add(digest)
            if _seed is not None and digest in _seeded:
                item["peers"][(_seed.bind_ip, _seed.port)] = time.monotonic()
            if action == "announce":
                _record(run_id, digest, size, body["torrent"])
        if item is not None and _seed is not None and digest in _seeded:
            item['peers'][(_seed.bind_ip, _seed.port)] = time.monotonic()
        if item is not None and action == "announce":
            if len(item["peers"]) >= 128 and (remote_ip, port) not in item["peers"]:
                item["peers"].pop(min(item["peers"], key=item["peers"].get))
            item["peers"][(remote_ip, port)] = time.monotonic()
        return {"artifact": _report(item)}, 200


def coordinator_bulk_fetch(run_dir, tile, cache_dir, fetch):
    """Reuse the same cache and swarm in coordinator BPE preparation and merge."""
    global _run, _seed
    if not server_state.settings["network"].get("private_swarm", False) or not swarm.shareable_tile(tile):
        return fetch(tile, cache_dir)
    run_id = Path(run_dir).name
    digest, size = tile["sha256"], tile["size_bytes"]
    target = Path(cache_dir) / digest
    with _lock:
        try:
            if _run != run_id:
                reset()
                _run = run_id
            if _seed is None:
                bind = server_state.active_address["bind_host"]
                if bind == "0.0.0.0":
                    bind = config.lan_ip()
                _seed = swarm.Session(bind, run_dir)
            item = _records.get((run_id, digest))
            if item and (not target.is_file() or swarm.file_hash(target) != (digest, size)):
                path = _seed.download(_report(item), run_id, digest, size)
                swarm.install_verified(path, target, digest, size)
                server_state.event("Swarm", f"Coordinator verified peer dataset tile {digest[:12]}")
        except Exception as ex:
            server_state.event("Swarm", f"Using original source/cache ({type(ex).__name__})", "WARN")
        path = fetch(tile, cache_dir)
        if _seed is not None:
            try:
                encoded = _seed.seed(path, run_id, digest, size, immutable=True)
                item = _record(run_id, digest, size, encoded)
                _seeded.add(digest)
                item["peers"][(_seed.bind_ip, _seed.port)] = time.monotonic()
            except Exception as ex:
                server_state.event("Swarm", f"Coordinator tile seed unavailable ({type(ex).__name__})", "WARN")
        return path
