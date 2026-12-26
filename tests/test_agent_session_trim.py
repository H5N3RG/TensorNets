"""Persisted agent sessions keep llm_messages trimmed without breaking tool-call pairs."""
import json
import time

import agent


def _harness(sessions_dir):
    return agent.AgentHarness(get_settings=lambda: {}, tool_handlers={}, sessions_dir=sessions_dir)


def _history(rounds=100):
    msgs = []
    for i in range(rounds):
        msgs.append({"role": "user", "content": f"request {i} " + "x" * 200})
        msgs.append({
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "tns", "arguments": "{\"command\": \"tns status\"}"}}],
        })
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "name": "tns", "content": json.dumps({"i": i, "blob": "y" * 1500})})
        msgs.append({"role": "assistant", "content": f"done {i}"})
    return msgs


def _assert_pairs_valid(msgs):
    open_ids = set()
    for m in msgs:
        if m.get("role") == "assistant" and m.get("tool_calls"):
            assert not open_ids
            open_ids = {tc["id"] for tc in m["tool_calls"]}
        elif m.get("role") == "tool":
            assert m["tool_call_id"] in open_ids
            open_ids.discard(m["tool_call_id"])
        else:
            assert not open_ids
    assert not open_ids


def test_persist_trims_large_llm_history(tmp_path):
    sdir = tmp_path / "agent_sessions"
    h = _harness(sdir)
    sid = h.create_session()["id"]
    with h._lock:
        sess = h._sessions[sid]
        sess["llm_messages"] = _history()
        sess["messages"] = [{"id": "m-1", "role": "user", "content": "visible", "tool_calls": []}]
        sess["status"] = "idle"
        h._persist_locked(sess)
    saved = json.loads((sdir / f"{sid}.json").read_text(encoding="utf-8"))
    assert len(saved["llm_messages"]) <= agent.DEFAULT_LLM_MAX_MESSAGES
    assert len(saved["llm_messages"]) < 400
    assert saved["llm_messages"][-1]["content"] == "done 99"
    assert saved["messages"][0]["content"] == "visible"
    _assert_pairs_valid(saved["llm_messages"])


def test_running_turn_is_not_trimmed_mid_flight(tmp_path):
    sdir = tmp_path / "agent_sessions"
    h = _harness(sdir)
    sid = h.create_session()["id"]
    with h._lock:
        sess = h._sessions[sid]
        sess["llm_messages"] = _history()
        sess["status"] = "running"
        h._persist_locked(sess)
    saved = json.loads((sdir / f"{sid}.json").read_text(encoding="utf-8"))
    assert len(saved["llm_messages"]) == 400


def test_oversized_saved_session_trims_on_next_save(tmp_path):
    sdir = tmp_path / "agent_sessions"
    sdir.mkdir()
    sid = "a" * 16
    history = _history()
    history.insert(0, {"role": "system", "content": "system prompt"})
    (sdir / f"{sid}.json").write_text(json.dumps({
        "schema_version": 1,
        "id": sid,
        "title": "big",
        "created_at": time.time(),
        "updated_at": time.time(),
        "status": "idle",
        "messages": [{"id": "m-1", "role": "user", "content": "hello", "tool_calls": []}],
        "llm_messages": history,
    }), encoding="utf-8")
    h = _harness(sdir)
    loaded = h.get_session(sid)
    assert loaded["status"] == "idle"
    with h._lock:
        h._persist_locked(h._sessions[sid])
    saved = json.loads((sdir / f"{sid}.json").read_text(encoding="utf-8"))
    assert len(saved["llm_messages"]) <= agent.DEFAULT_LLM_MAX_MESSAGES + 1
    assert saved["llm_messages"][0] == {"role": "system", "content": "system prompt"}
    assert saved["llm_messages"][-1]["content"] == "done 99"
    _assert_pairs_valid([m for m in saved["llm_messages"] if m.get("role") != "system"])
    assert len(saved["messages"]) == 1
