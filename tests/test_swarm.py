"""Private swarm contract, real local peer transfers, and fallback."""
import base64
import hashlib
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
import server
import server_state
from tensornets.network import server_swarm
from tensornets.network import swarm


def test_private_metadata_and_integrity(tmp_path):
    lt = pytest.importorskip("libtorrent")
    p = tmp_path / "source"
    p.write_bytes(b"abc" * 400000)
    digest, size = swarm.file_hash(p)
    raw = swarm.metadata(p, "run-a", digest, size)
    ti = swarm.validate_metadata(raw, "run-a", digest, size)
    assert ti.priv() and ti.num_files() == 1
    assert raw != swarm.metadata(p, "run-b", digest, size)
    with pytest.raises(ValueError):
        swarm.validate_metadata(raw, "run-b", digest, size)
    with pytest.raises(ValueError):
        swarm.metadata(p, "run-a", "0" * 64, size)
    obj = lt.bdecode(base64.b64decode(raw))
    obj[b"announce"] = b"https://public.example"
    encoded = base64.b64encode(lt.bencode(obj)).decode()
    with pytest.raises(ValueError):
        swarm.validate_metadata(encoded, "run-a", digest, size)
    assert not swarm.trusted_ip("8.8.8.8")
    assert not swarm.trusted_ip("169.254.169.254")
    assert swarm.trusted_ip("100.64.1.1")
    assert config.defaults()["network"]["private_swarm"] is False


@pytest.fixture(params=["jsonl.gz","original-v1"])
def rendezvous(tmp_path, monkeypatch, request):
    cfg = config.defaults()
    cfg["network"]["private_swarm"] = True
    cfg["roles"]["coordinator"] = True
    run = "run-test"
    workers = {name: {"enabled": True, "slot": 0} for name in ("A", "B", "C")}
    cfg["workers"] = workers
    active = {name: {"run_id": run, "type": "expert", "slot": 0, "artifacts": {"trunk": "/api/trunk"}} for name in workers}
    monkeypatch.setattr(server_state, "settings", cfg)
    monkeypatch.setattr(server_state, "active", active)
    monkeypatch.setattr(server_state, "RUN", tmp_path)
    monkeypatch.setattr(server_state, "active_address", {"bind_host": "127.0.0.1", "port": 8700})
    run_dir = tmp_path / run
    run_dir.mkdir()
    raw = bytes(range(256)) * 9000
    digest = hashlib.sha256(raw).hexdigest()
    tile = {"sha256": digest, "size_bytes": len(raw), "url": "tns://prepared/"+digest, "format": request.param}
    if request.param=="original-v1":tile["origin_url"]="https://example.org/source.jsonl.gz"
    (run_dir / "dataset-manifest.json").write_text(json.dumps({"schema":1,"tiles": [tile]}))
    (run_dir / "trunk.pt").write_bytes(raw[::-1])
    api = server.app.test_client()
    def call(path, body=None):
        response = api.post(path, data=json.dumps(body), headers={"X-Token": server_state.TOKEN})
        if response.status_code != 200:
            raise RuntimeError(f"HTTP {response.status_code}")
        return response.data
    server_swarm.reset()
    yield run, raw, tile, api, call
    server_swarm.reset()


def test_source_to_swarm_to_peer_reseed(tmp_path, rendezvous):
    pytest.importorskip("libtorrent")
    run, raw, tile, api, call = rendezvous
    workers = []
    calls = []
    for name in ("A", "B", "C"):
        try:
            workers.append(swarm.WorkerCache("http://127.0.0.1:8700", name, run, tmp_path, call))
        except OSError:
            for worker in workers:
                worker.close()
            pytest.skip("Environment does not permit the private torrent listener")
    def origin(t, cache):
        cache = Path(cache)
        cache.mkdir(exist_ok=True)
        path = cache / t["sha256"]
        if not path.exists():
            calls.append(str(cache))
            path.write_bytes(raw)
        assert swarm.file_hash(path) == (t["sha256"], t["size_bytes"])
        return path
    try:
        assert workers[0].bulk(tile, tmp_path / "cacheA", origin).read_bytes() == raw
        assert workers[1].bulk(tile, tmp_path / "cacheB", origin).read_bytes() == raw
        workers[0].close()
        assert workers[2].bulk(tile, tmp_path / "cacheC", origin).read_bytes() == raw
        assert len(calls) == 1, "Only the first worker may fetch the original source"
        assert server_swarm.coordinator_bulk_fetch(tmp_path / run, tile, tmp_path / "coord-cache", origin).read_bytes() == raw
        assert len(calls) == 1, "Coordinator merge/BPE path must also reuse verified peers"
        # The coordinator's trunk snapshot is also delivered by real torrent.
        assert workers[2].artifact("trunk", "/must-not-use-http") == raw[::-1]
        assert not (tmp_path / run / tile["sha256"]).exists()
    finally:
        for worker in workers:
            worker.close()


def test_rendezvous_denies_unknown_disabled_or_foreign_jobs(rendezvous):
    run, _, tile, api, _ = rendezvous
    path = f"/api/runs/{run}/swarm"
    body = {"name": "A", "artifact": "bulk", "sha256": tile["sha256"], "port": 9999}
    token = {"X-Token": server_state.TOKEN}
    assert api.post(path, json=body).status_code == 403
    assert api.post(path, json={**body, "name": "unknown"}, headers=token).status_code == 403
    assert api.post(path, json={**body, "sha256": "0"*64}, headers=token).status_code == 400
    assert api.post(path, json=body, headers=token, environ_overrides={"REMOTE_ADDR": "8.8.8.8"}).status_code == 403
    server_state.settings["network"]["private_swarm"] = False
    assert api.post(path, json=body, headers=token).status_code == 409


def test_fallback_preserves_pinned_data(tmp_path):
    raw = b"original tile"
    digest = hashlib.sha256(raw).hexdigest()
    tile = {"sha256": digest, "size_bytes": len(raw), "url": "tns://prepared/"+digest, "format": "jsonl.gz"}
    worker = object.__new__(swarm.WorkerCache)
    worker.run_id = "run"
    def unavailable(*a, **k):
        raise TimeoutError("offline")
    worker.exchange = unavailable
    worker.call = lambda _: raw
    assert worker.artifact("trunk", "/trunk") == raw
    def origin(t, cache):
        p = cache / t["sha256"]
        p.write_bytes(raw)
        return p
    assert worker.bulk(tile, tmp_path, origin).read_bytes() == raw
    def mismatch(*a, **k):
        return {"sha256": "0"*64, "size_bytes": len(raw), "license": "cc0"}
    worker.exchange = mismatch
    with pytest.raises(ValueError, match="HTTP fallback differs"):
        worker.artifact("trunk", "/trunk")


def test_real_worker_training_with_swarm(tmp_path, monkeypatch, capsys):
    pytest.importorskip("libtorrent")
    import time
    from types import SimpleNamespace
    import node
    import server_training
    import core

    cfg = config.defaults()
    cfg["network"]["private_swarm"] = True
    cfg["roles"]["coordinator"] = True
    cfg["workers"] = {"A": {"slot": 0, "enabled": True}, "B": {"slot": 1, "enabled": True}}
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("A synthetic training example. Learning with a peer.\n" * 1500)
    cfg["training"]["corpus"]["path"] = str(corpus)
    cfg["training"]["model"].update(d_model=32, n_layers=1, n_heads=2, ctx_len=16)
    cfg["training"]["experts"] = [{"name": "expert0", "width": 32}, {"name": "expert1", "width": 32}]
    cfg["training"]["hyperparameters"]["batch_size"].update(trunk=2, expert=2)
    cfg["training"] = config.validate_training(cfg["training"])
    (tmp_path / "run").mkdir()
    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.setattr(config, "load", lambda: cfg)
    monkeypatch.setattr(server_state, "RUN", tmp_path / "run")
    monkeypatch.setattr(server_state, "settings", cfg)
    monkeypatch.setattr(server_state, "active_address", {"bind_host": "127.0.0.1", "port": 8700})
    monkeypatch.setattr(server_state, "active", {})
    monkeypatch.setattr(server_state, "jobs", {})
    monkeypatch.setattr(server_state, "nodes", {name: {"seen": time.time(), "device": "cpu", "protocol": 3} for name in cfg["workers"]})
    monkeypatch.setattr(server_state, "active_run_id", None)
    monkeypatch.setattr(server_state, "merge_running", False)
    monkeypatch.setattr(node, "_swarm_cache", None)
    monkeypatch.setattr(node, "_swarm_key", None)
    monkeypatch.setattr(node, "dev", "cpu")
    client = server.app.test_client()
    headers = {"X-Token": server_state.TOKEN}
    fallback = []
    def call(path, body=None):
        if body is None:
            fallback.append(path)
            response = client.get(path, headers=headers)
        else:
            response = client.post(path, data=json.dumps(body).encode() if isinstance(body, dict) else body, headers=headers)
        assert response.status_code == 200, response.data
        return response.data
    monkeypatch.setattr(node, "call", call)
    server_swarm.reset()
    try:
        for name, kind in (("A", "trunk"), ("B", "expert")):
            monkeypatch.setattr(node, "a", SimpleNamespace(server="http://127.0.0.1:8700", name=name, precision="fp32"))
            result, code = server_training.enqueue_training_job({"type": kind, "node": name, "steps": 2})
            assert code == 200, result
            job = json.loads(call("/api/poll", {"name": name, "protocol": 3, "device": "cpu"}))["job"]
            assert job["private_swarm"] is True
            node.run(job)
            call("/api/job-done", {"name": name})
        rdir = server_state.RUN / result["run_id"]
        assert (rdir / "trunk.pt").is_file() and (rdir / "expert1.pt").is_file()
        meta, _ = core.inspect_checkpoint((rdir / "expert1.pt").read_bytes())
        core.verify_checkpoint_arch(meta, cfg["training"])
        output = capsys.readouterr().out
        assert "Swarm: verified trunk" in output and "Swarm: verified corpus" in output, output
        assert fallback == [], output
    finally:
        if node._swarm_cache is not None:
            node._swarm_cache.close()
        server_swarm.reset()
