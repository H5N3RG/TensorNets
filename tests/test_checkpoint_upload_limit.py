"""Configurable checkpoint upload limits through Flask and a real Waitress server."""
import copy
import hashlib
import http.client
import io
import json
import socket
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from waitress import create_server

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cli
import config
import core
import node
import server
import server_agent
from tensornets.network import server_federation
import server_state
import server_training
import server_uploads

KEY = "checkpoint_upload_limit_bytes"


def checkpoint(run_id="run-up", extra_bytes=0, training=None):
    training = training or config.default_training()
    b = io.BytesIO()
    torch.save({
        "format": core.CHECKPOINT_FORMAT,
        "kind": "trunk",
        "slot": None,
        "run_id": run_id,
        "arch_hash": config.arch_hash(training),
        "training": config.arch_spec(training),
        "state_dict": {"w": torch.zeros(extra_bytes, dtype=torch.uint8)},
        "optimizer_state_dict": {"state": {}, "param_groups": []},
    }, b)
    return b.getvalue()


@pytest.fixture
def env(tmp_path, monkeypatch):
    state = tmp_path / ".tensornets"
    for attr, path in {
        "STATE": state,
        "CONFIG": state / "config.json",
        "CONFIG_V1_BAK": state / "config.json.v1.bak",
        "PRESETS_DIR": state / "presets",
        "TOKEN_FILE": state / "token",
        "BROKER_TOKEN_FILE": state / "broker_token",
    }.items():
        monkeypatch.setattr(config, attr, path)
    run = tmp_path / "run"
    rdir = run / "run-up"
    rdir.mkdir(parents=True)
    training = config.default_training()
    (rdir / "run.json").write_text(json.dumps({"run_id": "run-up", "created_at": "2026-12-27", "training": training}))
    cfg = config.defaults()
    cfg["training"] = training  # Existing pinned legacy run, not a new model.
    cfg["network"].update({"bind_host": "127.0.0.1", "advertise_host": "127.0.0.1", "port": 8700})
    config.save(cfg)
    monkeypatch.setattr(server_state, "RUN", run)
    monkeypatch.setattr(server_state, "ROOT", tmp_path)
    monkeypatch.setattr(server_state, "settings", copy.deepcopy(cfg))
    monkeypatch.setattr(server_state, "active_run_id", "run-up")
    monkeypatch.setattr(server_state, "TOKEN", "test-admin-token-123456")
    fed = server_federation.FederationClient()
    fed.register_lease_token("run-up", "lease-1", "lease-secret", None)
    monkeypatch.setattr(server_state, "federation", fed)
    monkeypatch.setattr(server_uploads, "_disk_watch", None)
    monkeypatch.setattr(config, "_checkpoint_limit_save_hook", None)
    events = []
    structured = []
    def record_event(source, message, level="INFO", **kwargs):
        events.append((source, message, level))
        structured.append({"source": source, "message": message, "level": level, **kwargs})
    monkeypatch.setattr(server_state, "event", record_event)
    return SimpleNamespace(
        client=server.app.test_client(),
        headers={"X-Token": "test-admin-token-123456"},
        rdir=rdir,
        events=events,
        structured=structured,
        tmp=tmp_path,
    )


@pytest.fixture
def live(env):
    srv = server_uploads.create_http_server(create_server, server.app, host="127.0.0.1", port=0, threads=4)
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    env.port = srv.effective_port
    try:
        yield env
    finally:
        srv.close()
        for item in list(srv._map.values()):
            try:
                item.close()
            except Exception:
                pass
        srv.task_dispatcher.shutdown()
        thread.join(timeout=3)


def http_send(port, method, path, data=b"", headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        conn.request(method, path, body=data, headers=headers or {}, encode_chunked=(headers or {}).get("Transfer-Encoding") == "chunked")
        res = conn.getresponse()
        return res.status, res.read()
    finally:
        conn.close()


def headers_only(port, method, path, length, headers=None):
    """Send only headers to verify that the server responds before receiving the body."""
    lines = [f"{method} {path} HTTP/1.1", f"Host: 127.0.0.1:{port}", f"Content-Length: {length}", "Connection: close"]
    for k, v in (headers or {}).items():
        lines.append(f"{k}: {v}")
    with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
        s.sendall(("\r\n".join(lines) + "\r\n\r\n").encode())
        res = http.client.HTTPResponse(s)
        res.begin()
        return res.status, res.read()


def set_limit(value):
    server_state.settings["network"][KEY] = value


def test_default_and_old_config_compatibility(env):
    assert config.defaults()["network"][KEY] == 8_000_000_000
    old = config.defaults()
    del old["network"][KEY]
    config.CONFIG.write_text(json.dumps(old))
    assert config.load()["network"][KEY] == 8_000_000_000

    config.CONFIG.write_text(json.dumps({"bind_host": "127.0.0.1", "port": 8700, "advertise_host": "127.0.0.1"}))
    assert config.load()["network"][KEY] == 8_000_000_000

    for value in (config.MIN_CHECKPOINT_UPLOAD_LIMIT, 12_000_000_000, config.MAX_CHECKPOINT_UPLOAD_LIMIT):
        cfg = config.set_value(config.defaults(), f"network.{KEY}", str(value))
        config.save(cfg)
        assert config.load()["network"][KEY] == value


@pytest.mark.parametrize("value", [0, -1, 999_999, 64_000_000_001, True, 1.5, "8000000000", None])
def test_invalid_limits_are_rejected(env, value):
    cfg = config.defaults()
    cfg["network"][KEY] = value
    with pytest.raises(ValueError):
        config.save(cfg)
    config.CONFIG.write_text(json.dumps(cfg))
    with pytest.raises(ValueError):
        config.load()
    r = env.client.post("/api/config", headers=env.headers, json={KEY: value})
    assert r.status_code == 400
    assert server_state.settings["network"][KEY] == 8_000_000_000


def test_api_and_cli_configuration(env, capsys):
    r = env.client.post("/api/config", headers=env.headers, json={KEY: 10_000_000_000})
    assert r.status_code == 200, r.get_data(as_text=True)
    assert r.get_json()["network"][KEY] == 10_000_000_000
    assert config.load()["network"][KEY] == 10_000_000_000

    # Saving addresses from an older client preserves the upload limit.
    r = env.client.post("/api/config", headers=env.headers, json={
        "bind_host": "127.0.0.1", "port": 8700, "advertise_host": "127.0.0.1", "wan_ip": "",
    })
    assert r.status_code == 200
    assert r.get_json()["network"][KEY] == 10_000_000_000

    assert env.client.post("/api/config", json={KEY: 2_000_000}).status_code == 403

    assert cli.main(["config", "set", f"network.{KEY}", "12000000000"]) == 0
    assert config.load()["network"][KEY] == 12_000_000_000
    assert cli.main(["config", "set", f"network.{KEY}", "5"]) == 1
    assert config.load()["network"][KEY] == 12_000_000_000


def test_live_agent_configuration(env):
    server_agent._tns_config_set({"updates": [[f"network.{KEY}", "9000000000"]]})
    assert server_state.settings["network"][KEY] == 9_000_000_000
    server_agent._tns_config_set({"json_patch": {"network": {KEY: 11_000_000_000}}})
    assert server_state.settings["network"][KEY] == 11_000_000_000


def test_waitress_accepts_checkpoint_above_50mb(live, monkeypatch):
    data = checkpoint(extra_bytes=51_000_000)
    assert len(data) > 50_000_000

    # The upload handler must stream rather than read the whole request body.
    real_get_data = server_uploads.UploadRequest.get_data

    def guarded(self, *args, **kwargs):
        if self.path.endswith("/upload"):
            raise AssertionError("checkpoint upload was buffered in memory")
        return real_get_data(self, *args, **kwargs)

    monkeypatch.setattr(server_uploads.UploadRequest, "get_data", guarded)

    status, body = http_send(live.port, "POST", "/api/runs/run-up/upload?name=trunk", data, live.headers)
    assert status == 200, body
    saved = live.rdir / "trunk.pt"
    assert saved.stat().st_size == len(data)
    assert hashlib.sha256(saved.read_bytes()).digest() == hashlib.sha256(data).digest()
    loaded = torch.load(saved, map_location="cpu", weights_only=True)
    assert "optimizer_state_dict" in loaded
    del loaded

    status, body = http_send(live.port, "POST", "/api/upload?name=baseline", data, live.headers)
    assert status == 200, body
    assert (live.rdir / "baseline.pt").stat().st_size == len(data)

    fed_path = "/api/federation/runs/run-up/artifacts/expert0.pt"
    digest = hashlib.sha256(data).hexdigest()
    status, body = http_send(live.port, "PUT", fed_path, data, {"X-Lease-Token": "lease-secret", "X-Artifact-Sha256": digest})
    assert status == 200, body
    status, body = http_send(live.port, "GET", fed_path, headers={"X-Lease-Token": "lease-secret"})
    assert status == 200
    assert hashlib.sha256(body).hexdigest() == digest
    assert not list(live.rdir.rglob("*.tmp"))


def test_waitress_rejects_above_configured_limit_and_applies_changes_live(live):
    data = checkpoint(extra_bytes=1_100_000)
    status, body = http_send(live.port, "POST", "/api/config", json.dumps({KEY: 1_000_000}), {
        **live.headers, "Content-Type": "application/json",
    })
    assert status == 200, body

    for method, path in [
        ("POST", "/api/runs/run-up/upload?name=trunk"),
        ("POST", "/api/upload?name=trunk"),
        ("PUT", "/api/federation/runs/run-up/artifacts/trunk.pt"),
    ]:
        live.events.clear()
        status, body = headers_only(live.port, method, path, len(data), live.headers)
        assert status == 413, body
        assert json.loads(body)["limit_bytes"] == 1_000_000
        assert any(
            level == "WARN" and f"{len(data):,}" in message and "1,000,000" in message
            for _, message, level in live.events
        ), live.events

    status, body = http_send(live.port, "POST", "/api/config", json.dumps({KEY: 2_000_000}), {
        **live.headers, "Content-Type": "application/json",
    })
    assert status == 200, body
    status, body = http_send(live.port, "POST", "/api/runs/run-up/upload?name=trunk", data, live.headers)
    assert status == 200, body

    # A local CLI edit is picked up by the running server as well.
    # The CLI normally runs in a separate process, without the server's save hook.
    hook = config._checkpoint_limit_save_hook
    config._checkpoint_limit_save_hook = None
    try:
        assert cli.main(["config", "set", f"network.{KEY}", "1000000"]) == 0
    finally:
        config._checkpoint_limit_save_hook = hook
    status, body = headers_only(live.port, "POST", "/api/upload?name=trunk", len(data), live.headers)
    assert status == 413, body


def test_ordinary_endpoints_remain_capped(live):
    for path in ("/api/corpus-upload", "/api/progress", "/api/config"):
        status, body = headers_only(live.port, "POST", path, 50_000_001, live.headers)
        assert status == 413, (path, body)
    status, body = headers_only(live.port, "PUT", "/api/federation/runs/run-up/artifacts/corpus.txt", 50_000_001, live.headers)
    assert status == 413, body

    # Flask itself retains the ordinary limit.
    r = live.client.post("/api/progress", headers=live.headers, environ_overrides={"CONTENT_LENGTH": "50000001"}, data=b"")
    assert r.status_code == 413
    assert server.app.config["MAX_CONTENT_LENGTH"] == 50_000_000


def test_waitress_checks_authentication_before_body(live, monkeypatch):
    for method, path in [
        ("POST", "/api/runs/run-up/upload?name=trunk"),
        ("POST", "/api/upload?name=trunk"),
        ("PUT", "/api/federation/runs/run-up/artifacts/trunk.pt"),
    ]:
        status, body = headers_only(live.port, method, path, 100_000_000, {"X-Token": "wrong", "Expect": "100-continue"})
        assert status == 403, body

    monkeypatch.setattr(
        server_state.radar_manager, "verify_peer_request",
        lambda pid, psec, **kw: pid == "peer" and psec == "secret",
    )
    data = checkpoint()
    status, body = http_send(live.port, "POST", "/api/runs/run-up/upload?name=trunk", data, {
        "X-Peer-Id": "peer", "X-Peer-Secret": "secret",
    })
    assert status == 200, body
    status, _ = http_send(live.port, "POST", "/api/config", b"{}", {"X-Peer-Id": "peer", "X-Peer-Secret": "secret"})
    assert status == 403


def test_chunked_upload_limit(live):
    set_limit(1_000_000)
    data = checkpoint(extra_bytes=100_000)
    status, body = http_send(live.port, "POST", "/api/runs/run-up/upload?name=trunk", iter([data[:100], data[100:]]), {
        **live.headers, "Transfer-Encoding": "chunked",
    })
    assert status == 200, body

    big = checkpoint(extra_bytes=1_100_000)
    live.events.clear()
    try:
        status, body = http_send(live.port, "POST", "/api/runs/run-up/upload?name=trunk", iter([big[:600_000], big[600_000:]]), {
            **live.headers, "Transfer-Encoding": "chunked",
        })
        assert status == 413, body
    except (ConnectionError, http.client.HTTPException):
        pass
    assert any("exceeds the checkpoint upload limit" in message for _, message, _ in live.events)
    assert (live.rdir / "trunk.pt").read_bytes() == data


def test_flask_limits_and_exact_boundary(env):
    data = checkpoint(extra_bytes=1_000_000)
    set_limit(len(data))
    r = env.client.post("/api/runs/run-up/upload?name=trunk", headers=env.headers, data=data)
    assert r.status_code == 200, r.get_data(as_text=True)

    set_limit(len(data) - 1)
    env.events.clear()
    r = env.client.post("/api/runs/run-up/upload?name=trunk", headers=env.headers, data=data)
    assert r.status_code == 413
    assert any("exceeds the checkpoint upload limit" in m for _, m, _ in env.events)

    env.events.clear()
    with server.app.test_request_context(
        "/api/upload?name=trunk", method="POST", headers=env.headers,
        input_stream=io.BytesIO(data),
        environ_overrides={"wsgi.input_terminated": True},
    ):
        from flask import request
        request.environ.pop("CONTENT_LENGTH", None)
        body, code = server_training._handle_upload_stream(env.rdir, "run-up", config.default_training(), "trunk")
    assert code == 413, body
    assert any("exceeds the checkpoint upload limit" in m for _, m, _ in env.events)
    assert (env.rdir / "trunk.pt").read_bytes() == data
    assert not list(env.rdir.rglob("*.tmp"))


def test_validation_and_temporary_file_cleanup(env, monkeypatch):
    original = checkpoint()
    path = "/api/runs/run-up/upload?name=trunk"
    assert env.client.post(path, headers=env.headers, data=original).status_code == 200

    r = env.client.post("/api/runs/run-up/upload?name=../bad", headers=env.headers, data=original)
    assert r.status_code == 400
    r = env.client.post(path, headers=env.headers, data=checkpoint(run_id="other-run"))
    assert r.status_code == 400
    assert "does not match" in r.get_json()["error"]

    other = config.validate_training({"model": {"d_model": 32, "n_layers": 1, "n_heads": 2}})
    r = env.client.post(path, headers=env.headers, data=checkpoint(training=other))
    assert r.status_code == 400

    r = env.client.post(path, headers=env.headers, data=b"not a checkpoint")
    assert r.status_code >= 400

    r = env.client.post(
        path, headers=env.headers, input_stream=io.BytesIO(original[:20]),
        environ_overrides={"CONTENT_LENGTH": str(len(original))},
    )
    assert r.status_code == 400

    real_load = torch.load
    seen = []

    def spy_load(*args, **kwargs):
        seen.append(kwargs.get("weights_only"))
        return real_load(*args, **kwargs)

    monkeypatch.setattr(core.torch, "load", spy_load)
    monkeypatch.setattr(server_training.os, "replace", lambda *a: (_ for _ in ()).throw(OSError("replace failed")))
    r = env.client.post(path, headers=env.headers, data=original)
    assert r.status_code == 500
    assert seen == [True]

    assert (env.rdir / "trunk.pt").read_bytes() == original
    assert not list(env.rdir.rglob("*.tmp"))

    r = env.client.put(
        "/api/federation/runs/run-up/artifacts/trunk.pt",
        headers={**env.headers, "X-Artifact-Sha256": "0" * 64},
        data=original,
    )
    assert r.status_code == 400
    assert not list(env.rdir.rglob("*.tmp"))


def test_worker_timeouts_and_errors(live, monkeypatch):
    monkeypatch.setattr(node, "a", SimpleNamespace(server=f"http://127.0.0.1:{live.port}"))
    monkeypatch.setenv("TN_TOKEN", "test-admin-token-123456")
    monkeypatch.delenv("TN_PEER_ID", raising=False)
    monkeypatch.delenv("TN_PEER_SECRET", raising=False)

    data = checkpoint(extra_bytes=1_100_000)
    set_limit(1_000_000)
    with pytest.raises(RuntimeError) as exc:
        node.call("/api/runs/run-up/upload?name=trunk", data)
    msg = str(exc.value)
    assert f"{len(data):,}" in msg
    assert "checkpoint upload limit" in msg

    set_limit(8_000_000_000)
    assert json.loads(node.call("/api/runs/run-up/upload?name=trunk", data)) == {}

    calls = []

    class FakeOpener:
        def open(self, req, timeout=None):
            calls.append((req.full_url, timeout))
            if req.data is not None and req.full_url.endswith("name=trunk"):
                raise ConnectionResetError(104, "Connection reset by peer")
            return io.BytesIO(b"ok")

    monkeypatch.setattr(node, "opener", FakeOpener())
    with pytest.raises(RuntimeError, match="Connection reset by peer") as exc:
        node.call("/api/upload?name=trunk", b"x" * 1000)
    assert "1,000 bytes" in str(exc.value)
    assert "network.checkpoint_upload_limit_bytes" in str(exc.value)

    node.call("/api/heartbeat", {"name": "w"})
    node.call("/api/runs/run-up/trunk")
    assert calls[-2][1] == 60
    assert calls[-1][1] > 60
    assert node.checkpoint_timeout(240_000_000) > node.checkpoint_timeout(1_000_000) > 60
    assert calls[0][1] == node.checkpoint_timeout(1000)


def test_wire_progress_is_observable_before_flask_checkpoint_validation(live, monkeypatch):
    import time
    import eventlog
    monkeypatch.setattr(server_uploads, "TRANSFER_LOG_INTERVAL", 0)
    eid="evt-"+"1"*32
    monkeypatch.setattr(server_state,"active",{"wire-worker":{"job_id":"wire-job","event_id":eid,"run_id":"run-up","type":"trunk"}})
    data = checkpoint(extra_bytes=2_000_000)
    first = len(data) // 2
    with socket.create_connection(("127.0.0.1", live.port), timeout=5) as conn:
        header = (f"POST /api/runs/run-up/upload?name=trunk HTTP/1.1\r\nHost: localhost\r\n"
                  f"X-Token: {live.headers['X-Token']}\r\nX-TNS-Worker: wire-worker\r\nX-TNS-Event-Id: {eid}\r\nContent-Length: {len(data)}\r\nConnection: close\r\n\r\n")
        conn.sendall(header.encode() + data[:first])
        deadline = time.monotonic()+3
        while not any(e.get("code")=="wire_receive_progress" for e in live.structured) and time.monotonic()<deadline:
            time.sleep(.02)
        assert any(e.get("code")=="wire_receive_progress" and 0<e["details"]["bytes_done"]<len(data) for e in live.structured)
        assert not any(e.get("code")=="validate_start" for e in live.structured)
        conn.sendall(data[first:])
        res = http.client.HTTPResponse(conn)
        res.begin()
        assert res.status == 200, res.read()
    stages = [e.get("code") for e in live.structured]
    assert stages.index("wire_receive_start") < stages.index("wire_receive_progress") < stages.index("wire_receive_done") < stages.index("disk_stage_start") < stages.index("validate_start") < stages.index("commit_done")
    assert (live.rdir/"trunk.pt").read_bytes() == data
    assert all(e.get("job_id")=="wire-job" for e in live.structured if e.get("code") in
               {"wire_receive_start","wire_receive_progress","wire_receive_done","disk_stage_start","validate_start","commit_done"})


def test_worker_upload_telemetry_matches_real_byte_count(live, monkeypatch):
    import eventlog
    monkeypatch.setattr(node, "a", SimpleNamespace(server=f"http://127.0.0.1:{live.port}", name="worker-test"))
    monkeypatch.setenv("TN_TOKEN",live.headers["X-Token"])
    monkeypatch.delenv("TN_PEER_ID", raising=False)
    monkeypatch.delenv("TN_PEER_SECRET", raising=False)
    b = eventlog.WorkerBuffer("j-test")
    data = checkpoint(extra_bytes=2_200_000)
    with eventlog.capture(b.emit):
        assert json.loads(node.call("/api/runs/run-up/upload?name=trunk",data)) == {}
    events = b.snapshot()["events"]
    assert [e["code"] for e in events] == ["upload_start","upload_sent","upload_ack"]
    assert events[1]["details"]["bytes_done"] == len(data)
    assert events[-1]["details"]["bytes_total"] == len(data)
