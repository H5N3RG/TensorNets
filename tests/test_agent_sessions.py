"""Persistent agent session storage: file-backed sessions, restart recovery, deletion, pruning."""
import json
import os
import stat
import time
from pathlib import Path

import pytest

import agent
import config
import server
import server_agent
import server_state


def _settings():
    return config.defaults()


def _harness(sessions_dir):
    return agent.AgentHarness(get_settings=_settings, tool_handlers={}, sessions_dir=sessions_dir)


def _wait_not_running(h, sid, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        sess = h.get_session(sid)
        if sess["status"] != "running":
            return sess
        time.sleep(0.02)
    raise TimeoutError(sid)


def test_session_saved_and_reloaded_by_fresh_harness(tmp_path):
    sdir = tmp_path / "agent_sessions"
    h = _harness(sdir)
    sid = h.create_session()["id"]
    with h._lock:
        sess = h._sessions[sid]
        sess["messages"].append({
            "id": "m-1",
            "role": "user",
            "content": "Recommend a training preset for my laptop with 8 GB RAM please",
            "created_at": time.time(),
            "tool_calls": [],
        })
        sess["messages"].append({
            "id": "m-2",
            "role": "assistant",
            "content": "Use modern-tiny.",
            "created_at": time.time(),
            "tool_calls": [{
                "call_id": "c1",
                "name": "tns",
                "command": "tns presets",
                "mode": "read",
                "status": "done",
                "result": {"presets": ["modern-tiny"]},
            }],
        })
        sess["llm_messages"].append({"role": "user", "content": "Recommend a training preset for my laptop with 8 GB RAM please"})
        h._auto_title(sess)
        h._persist_locked(sess)

    path = sdir / f"{sid}.json"
    assert path.is_file()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(sdir.stat().st_mode) == 0o700

    fresh = _harness(sdir)
    loaded = fresh.get_session(sid)
    assert loaded["status"] == "idle"
    assert loaded["title"].startswith("Recommend a training preset")
    assert len(loaded["title"]) <= 48
    assert [m["role"] for m in loaded["messages"]] == ["user", "assistant"]
    assert loaded["messages"][1]["tool_calls"][0]["command"] == "tns presets"
    listed = fresh.list_sessions()
    assert listed[0]["id"] == sid
    assert listed[0]["title"] == loaded["title"]


def test_title_is_derived_from_first_user_message(tmp_path):
    sdir = tmp_path / "agent_sessions"
    h = _harness(sdir)
    sid = h.create_session()["id"]
    assert h.get_session(sid)["title"] == "New chat"
    with h._lock:
        sess = h._sessions[sid]
        sess["messages"].append({"id": "m-1", "role": "user", "content": "  What   is\nthe current status?  ", "created_at": 1.0, "tool_calls": []})
        h._auto_title(sess)
        h._persist_locked(sess)
    assert h.get_session(sid)["title"] == "What is the current status?"
    stored = json.loads((sdir / f"{sid}.json").read_text(encoding="utf-8"))
    assert stored["title"] == "What is the current status?"
    long_title = agent.make_session_title("x" * 80)
    assert len(long_title) <= 48


@pytest.mark.parametrize("status", ["running", "awaiting_approval", "pending_approval"])
def test_interrupted_sessions_reload_as_idle(tmp_path, status):
    sdir = tmp_path / "agent_sessions"
    sdir.mkdir()
    sid = "ag-restart01"
    payload = {
        "schema_version": 1,
        "id": sid,
        "title": "Start training",
        "created_at": 1.0,
        "updated_at": 2.0,
        "provider": "",
        "autonomy_mode": "ask",
        "status": status,
        "error": None,
        "messages": [{
            "id": "m-1",
            "role": "assistant",
            "content": "",
            "tool_calls": [{"call_id": "c1", "name": "tns", "status": "awaiting_approval"}],
        }],
        "llm_messages": [
            {"role": "user", "content": "Start training"},
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": "c1", "type": "function", "function": {"name": "tns", "arguments": "{}"},
            }]},
        ],
        "pending_approval": {"approval_id": "apr-1", "call_id": "c1", "tool": "tns"},
    }
    (sdir / f"{sid}.json").write_text(json.dumps(payload), encoding="utf-8")
    h = _harness(sdir)
    sess = h.get_session(sid)
    assert sess["status"] == "idle"
    assert sess["pending_approval"] is None
    assert sess["messages"][0]["tool_calls"][0]["status"] == "error"
    stored = json.loads((sdir / f"{sid}.json").read_text(encoding="utf-8"))
    assert stored["status"] == "idle"
    assert stored["pending_approval"] is None
    llm = h._sessions[sid]["llm_messages"]
    assert llm[-1]["role"] == "tool" and llm[-1]["tool_call_id"] == "c1"


def test_corrupted_session_files_do_not_crash_startup(tmp_path):
    sdir = tmp_path / "agent_sessions"
    good = _harness(sdir)
    sid = good.create_session()["id"]
    (sdir / "ag-broken.json").write_text("{not json", encoding="utf-8")
    (sdir / "ag-list.json").write_text("[1, 2]", encoding="utf-8")
    (sdir / "ag-mismatch.json").write_text(json.dumps({"id": "ag-other"}), encoding="utf-8")
    (sdir / "..%2Fevil.json").write_text("{}", encoding="utf-8")
    h = _harness(sdir)
    ids = [s["id"] for s in h.list_sessions()]
    assert ids == [sid]


def test_max_sessions_prunes_oldest_files(tmp_path, monkeypatch):
    monkeypatch.setattr(agent, "MAX_SESSIONS", 3)
    sdir = tmp_path / "agent_sessions"
    h = _harness(sdir)
    ids = []
    for i in range(3):
        sid = h.create_session()["id"]
        with h._lock:
            h._sessions[sid]["updated_at"] = 100.0 + i
            h._persist_locked(h._sessions[sid])
        ids.append(sid)
    newest = h.create_session()["id"]
    assert ids[0] not in h._sessions
    assert not (sdir / f"{ids[0]}.json").exists()
    assert (sdir / f"{newest}.json").exists()
    assert len(list(sdir.glob("*.json"))) == 3

    # Loading a directory that holds more sessions than the limit prunes on startup too.
    for i in range(3):
        extra = f"ag-extra{i}"
        (sdir / f"{extra}.json").write_text(json.dumps({
            "id": extra, "updated_at": 1.0 + i, "created_at": 1.0, "messages": [], "status": "idle",
        }), encoding="utf-8")
    fresh = _harness(sdir)
    assert len(fresh.list_sessions()) == 3
    assert len(list(sdir.glob("*.json"))) == 3


def test_secrets_are_never_written_to_session_files(tmp_path):
    sdir = tmp_path / "agent_sessions"
    h = _harness(sdir)
    sid = h.create_session()["id"]
    secret = "hf_abcdefghijklmnopqrstuvwxyz"
    with h._lock:
        sess = h._sessions[sid]
        sess["messages"].append({
            "id": "m-1", "role": "user", "content": f"my token is {secret}", "created_at": 1.0,
            "tool_calls": [{"call_id": "c", "name": "tns", "result": {"api_key": "super-secret-value"}}],
        })
        sess["llm_messages"].append({"role": "tool", "tool_call_id": "c", "content": json.dumps({"token": "tok-123456"})})
        h._persist_locked(sess)
    raw = (sdir / f"{sid}.json").read_text(encoding="utf-8")
    assert secret not in raw
    assert "super-secret-value" not in raw
    assert "tok-123456" not in raw
    assert "[REDACTED]" in raw


def test_delete_session_rejects_path_traversal(tmp_path):
    sdir = tmp_path / "agent_sessions"
    h = _harness(sdir)
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    assert h.delete_session("../outside") is False
    assert h.delete_session("..") is False
    assert outside.exists()


@pytest.fixture
def isolated_server(tmp_path, monkeypatch):
    monkeypatch.setattr(server_state, "RUN", tmp_path / "run")
    (tmp_path / "run").mkdir()
    return server.app.test_client(), {"X-Token": server_state.TOKEN}


def test_delete_endpoint_removes_memory_and_disk(isolated_server, tmp_path):
    client, headers = isolated_server
    r = client.post("/api/agent/sessions", headers=headers, json={})
    assert r.status_code == 200
    sid = r.get_json()["session"]["id"]
    path = tmp_path / "run" / "agent_sessions" / f"{sid}.json"
    assert path.is_file()

    listed = client.get("/api/agent/sessions", headers=headers).get_json()["sessions"]
    assert any(s["id"] == sid and "title" in s for s in listed)

    d = client.delete(f"/api/agent/sessions/{sid}", headers=headers)
    assert d.status_code == 200
    assert d.get_json() == {"ok": True, "deleted": sid}
    assert not path.exists()
    assert client.get(f"/api/agent/sessions/{sid}", headers=headers).status_code == 404
    assert sid not in server_agent.agent_harness._sessions

    again = client.delete(f"/api/agent/sessions/{sid}", headers=headers)
    assert again.status_code == 404

    unauth = client.delete(f"/api/agent/sessions/{sid}")
    assert unauth.status_code in (401, 403)


def test_delete_endpoint_rejects_traversal_like_ids(isolated_server):
    client, headers = isolated_server
    r = client.delete("/api/agent/sessions/bad..id", headers=headers)
    assert r.status_code == 404
