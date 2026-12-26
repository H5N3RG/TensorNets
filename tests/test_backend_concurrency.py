"""Backend lock contention, /api/state caching, atomic uploads, and Waitress thread pool tests."""

import json
import os
import time
from unittest import mock

import pytest

import config
import core
import server
import server_state
import server_training


@pytest.fixture
def isolated_run(tmp_path, monkeypatch):
    monkeypatch.setattr(server_state, "RUN", tmp_path)
    monkeypatch.setattr(server_state, "active_run_id", None)
    monkeypatch.setattr(server_state, "curves", {})
    monkeypatch.setattr(server_state, "curves_cache", {})
    monkeypatch.setattr(server_state, "jobs", {})
    monkeypatch.setattr(server_state, "active", {})
    monkeypatch.setattr(server_state, "nodes", {})
    monkeypatch.setattr(server_state, "worker_errors", {})
    monkeypatch.setattr(server_state, "result", {"status": "Not merged yet."})
    monkeypatch.setattr(server_state, "merge_running", False)
    monkeypatch.setattr(server_state, "_last_fsync_at", {})
    return tmp_path


def _auth_headers():
    return {"X-Token": server_state.TOKEN}


def test_waitress_default_threads_is_16():
    assert server.DEFAULT_THREADS == 16
    src = (server_state.ROOT / "server.py").read_text(encoding="utf-8")
    assert "threads=DEFAULT_THREADS" in src


def test_api_state_fallback_curves_cache_hits_and_invalidates(isolated_run, monkeypatch):
    rid = "run-cache-test"
    rdir = isolated_run / rid
    rdir.mkdir(parents=True)
    training = config.default_training()
    (rdir / "run.json").write_text(
        json.dumps({"run_id": rid, "created_at": "2026-12-26T20:00:00Z", "training": training}),
        encoding="utf-8",
    )
    metrics_path = rdir / server_state.METRICS_FILE
    metrics_path.write_text(
        json.dumps({"name": "trunk", "step": 1, "loss": 3.5}) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(server_state, "active_run_id", rid)

    real_load = server_state.load_run_metrics
    calls = {"n": 0}

    def counting_load(run_id):
        calls["n"] += 1
        return real_load(run_id)

    monkeypatch.setattr(server_state, "load_run_metrics", counting_load)

    client = server.app.test_client()
    r1 = client.get("/api/state", headers=_auth_headers())
    assert r1.status_code == 200
    d1 = r1.get_json()
    assert d1["curves"]["trunk"] == [[1, 3.5]]
    assert calls["n"] == 1

    # Second poll with unchanged metrics.jsonl must hit cache without re-parsing
    r2 = client.get("/api/state", headers=_auth_headers())
    assert r2.status_code == 200
    d2 = r2.get_json()
    assert d2["curves"]["trunk"] == [[1, 3.5]]
    assert calls["n"] == 1

    # Append a new metric line -> size/mtime changes -> cache must invalidate
    with open(metrics_path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"name": "trunk", "step": 2, "loss": 3.1}) + "\n")
        f.flush()
    r3 = client.get("/api/state", headers=_auth_headers())
    assert r3.status_code == 200
    d3 = r3.get_json()
    assert d3["curves"]["trunk"] == [[1, 3.5], [2, 3.1]]
    assert calls["n"] == 2


def test_api_state_releases_lock_before_list_runs(isolated_run, monkeypatch):
    rid = "run-lock-check"
    rdir = isolated_run / rid
    rdir.mkdir(parents=True)
    training = config.default_training()
    (rdir / "run.json").write_text(
        json.dumps({"run_id": rid, "created_at": "2026-12-26T20:00:00Z", "training": training}),
        encoding="utf-8",
    )
    monkeypatch.setattr(server_state, "active_run_id", rid)

    lock_held_in_list_runs = {"held": None}
    real_list_runs = server_training.list_runs

    def spy_list_runs():
        lock_held_in_list_runs["held"] = server_state.lock.locked()
        return real_list_runs()

    monkeypatch.setattr(server_training, "list_runs", spy_list_runs)

    client = server.app.test_client()
    resp = client.get("/api/state", headers=_auth_headers())
    assert resp.status_code == 200
    assert lock_held_in_list_runs["held"] is False


def test_checkpoint_upload_atomic_and_outside_lock(isolated_run, monkeypatch):
    rid = "run-upload-test"
    rdir = isolated_run / rid
    rdir.mkdir(parents=True)
    training = config.default_training()
    payload = b"dummy-checkpoint-bytes-1234567890"

    monkeypatch.setattr(core, "inspect_checkpoint", lambda raw: ({"run_id": rid}, None))
    monkeypatch.setattr(core, "verify_checkpoint_arch", lambda meta, t, label="": None)

    lock_during_write = {"held": None}
    real_write_bytes = type(rdir).write_bytes

    def spy_write_bytes(self, data):
        lock_during_write["held"] = server_state.lock.locked()
        return real_write_bytes(self, data)

    monkeypatch.setattr(type(rdir), "write_bytes", spy_write_bytes)

    body, status = server_training._handle_upload(rdir, rid, training, "trunk", payload)
    assert status == 200
    assert body == {}
    assert lock_during_write["held"] is False
    target = rdir / "trunk.pt"
    assert target.is_file()
    assert target.read_bytes() == payload
    # No leftover .tmp files
    assert list(rdir.glob("*.tmp")) == []


def test_append_jsonl_throttles_fsync(isolated_run, monkeypatch):
    path = isolated_run / "metrics.jsonl"
    fsync_calls = {"n": 0}

    def fake_fsync(fd):
        fsync_calls["n"] += 1

    monkeypatch.setattr(os, "fsync", fake_fsync)

    # 10 rapid appends within <2s should only trigger 1 fsync
    for i in range(10):
        server_state._append_jsonl(path, {"step": i, "loss": 2.0})
    assert fsync_calls["n"] == 1
    assert len(path.read_text(encoding="utf-8").splitlines()) == 10

    # force_fsync=True must fsync immediately
    server_state._append_jsonl(path, {"step": 10, "loss": 1.9}, force_fsync=True)
    assert fsync_calls["n"] == 2
