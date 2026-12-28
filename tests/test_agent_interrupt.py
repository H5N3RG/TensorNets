"""Cancellation keeps a valid Responses API transcript, even if a callback returns late."""
import copy
import io
import json
import threading
import time

import pytest

import agent
import config
import server
import server_agent
import server_state


def _call(cid, cmd):
    return {"type": "function_call", "call_id": cid, "name": "tns", "arguments": json.dumps({"command": cmd})}


def _sse(*items, text=""):
    events = [{"type": "response.output_item.done", "item": i} for i in items]
    if text:
        events.append({"type": "response.output_text.delta", "delta": text})
    events.append({"type": "response.completed", "response": {"model": "mock-model"}})
    return io.BytesIO("".join(f"data: {json.dumps(e)}\n\n" for e in events).encode())


def _assert_responses_valid(items):
    pending = set()
    seen = set()
    have_output = False
    for item in items:
        if item.get("type") == "function_call":
            assert not have_output, "Assistant began another call block before closing existing outputs"
            cid = item["call_id"]
            assert cid not in seen
            seen.add(cid)
            pending.add(cid)
        elif item.get("type") == "function_call_output":
            assert item["call_id"] in pending, f"Unexpected tool output {item['call_id']}"
            pending.remove(item["call_id"])
            have_output = bool(pending)
        else:
            assert not pending, f"No tool output found for function call {pending}"
            have_output = False
    assert not pending


class MockResponses:
    def __init__(self, respond):
        self.respond = respond
        self.payloads = []

    def __call__(self, req, timeout):
        assert req.full_url.endswith("/responses")
        payload = json.loads(req.data)
        self.payloads.append(payload)
        _assert_responses_valid(payload["input"])
        user = next(i for i in reversed(payload["input"]) if i.get("role") == "user")
        latest = user["content"][0]["text"]
        return self.respond(latest)


def _settings():
    s = config.defaults()
    s["providers"] = [{"name": "chatgpt", "type": "chatgpt_oauth", "model": "mock-model",
                       "base_url": "https://example.invalid/v1", "enabled": True}]
    return s


def _setup(tmp_path, monkeypatch, respond, handler):
    h = agent.AgentHarness(get_settings=_settings, tool_handlers={"tns": handler}, sessions_dir=tmp_path)
    monkeypatch.setattr(server_agent, "agent_harness", h)
    mock = MockResponses(respond)
    monkeypatch.setattr(agent.urllib.request, "urlopen", mock)
    monkeypatch.setattr(agent.agent_auth, "resolve_credentials", lambda _: ("mock-secret", "oauth"))
    client = server.app.test_client()
    headers = {"X-Token": server_state.TOKEN}
    return h, mock, client, headers


def _post(client, headers, path, body=None):
    r = client.post(path, headers=headers, json=body or {})
    assert r.status_code == 200, r.get_json()
    return r.get_json()["session"]


def _wait(client, headers, sid, status):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        s = client.get(f"/api/agent/sessions/{sid}", headers=headers).get_json()["session"]
        if s["status"] == status:
            return s
        assert s["status"] != "error", s["error"]
        time.sleep(0.01)
    raise AssertionError(f"Expected {status}, got {s}")


def test_stop_pending_multi_call_approval_closes_every_sibling(tmp_path, monkeypatch):
    commands = []
    def handler(args):
        commands.append(args["command"])
        return {"actual": "status"}

    def respond(latest):
        if latest == "first":
            return _sse(_call("call_read", "tns status"),
                        _call("call_write", "tns config set n_layers=6"),
                        _call("call_sibling", "tns status"))
        return _sse(text="Continued.")

    h, mock, client, hdr = _setup(tmp_path, monkeypatch, respond, handler)
    sid = _post(client, hdr, "/api/agent/sessions", {"provider": "chatgpt", "autonomy_mode": "ask"})["id"]
    path = f"/api/agent/sessions/{sid}"
    _post(client, hdr, path + "/message", {"content": "first"})
    _wait(client, hdr, sid, "awaiting_approval")
    stopped = _post(client, hdr, path + "/stop")
    assert stopped["status"] == "stopped" and stopped["pending_approval"] is None
    assert [t["status"] for t in stopped["messages"][-1]["tool_calls"]] == ["done", "denied", "error"]
    _post(client, hdr, path + "/message", {"content": "continue"})
    assert _wait(client, hdr, sid, "idle")["messages"][-1]["content"] == "Continued."
    outputs = {i["call_id"]: json.loads(i["output"]) for i in mock.payloads[-1]["input"]
               if i.get("type") == "function_call_output"}
    assert outputs["call_read"] == {"actual": "status"}
    assert outputs["call_write"]["denied"]
    assert outputs["call_sibling"]["not_executed"]
    assert commands == ["tns status"]
    persisted = json.loads((tmp_path / f"{sid}.json").read_text())
    _, items = agent._responses_input(persisted["llm_messages"])
    _assert_responses_valid(items)


def test_stop_running_tool_preserves_unknown_result_and_never_runs_sibling(tmp_path, monkeypatch):
    entered = threading.Event()
    release = threading.Event()
    old_finished = threading.Event()
    commands = []
    def handler(args):
        commands.append(args["command"])
        entered.set()
        assert release.wait(5)
        return {"actual": "finished after stop"}

    def respond(latest):
        return (_sse(_call("call_active", "tns config set n_layers=6"), _call("call_next", "tns status"))
                if latest == "first" else _sse(text="Continued."))

    h, mock, client, hdr = _setup(tmp_path, monkeypatch, respond, handler)
    run = h._run_loop
    tokens = []
    def tracked(sid, provider, step, pending, stop_ev):
        tokens.append(stop_ev)
        try:
            run(sid, provider, step, pending, stop_ev)
        finally:
            if stop_ev is tokens[0]:
                old_finished.set()
    monkeypatch.setattr(h, "_run_loop", tracked)
    sid = _post(client, hdr, "/api/agent/sessions", {"provider": "chatgpt", "autonomy_mode": "auto"})["id"]
    path = f"/api/agent/sessions/{sid}"
    _post(client, hdr, path + "/message", {"content": "first"})
    try:
        assert entered.wait(5)
        _post(client, hdr, path + "/stop")
        _post(client, hdr, path + "/message", {"content": "continue"})
        s = _wait(client, hdr, sid, "idle")
        history = copy.deepcopy(h._sessions[sid]["llm_messages"])
        outputs = {i["call_id"]: json.loads(i["output"]) for i in mock.payloads[-1]["input"]
                   if i.get("type") == "function_call_output"}
        assert outputs["call_active"]["outcome_unknown"]
        assert outputs["call_next"]["not_executed"]
    finally:
        release.set()
    assert old_finished.wait(5)
    assert h.get_session(sid) == s
    assert h._sessions[sid]["llm_messages"] == history
    assert commands == ["tns config set n_layers=6"]


@pytest.mark.parametrize("old_fails", [False, True])
def test_stop_pending_model_request_discards_late_response_or_error(tmp_path, monkeypatch, old_fails):
    entered = threading.Event()
    release = threading.Event()
    old_finished = threading.Event()
    commands = []
    def respond(latest):
        if latest == "first":
            entered.set()
            assert release.wait(5)
            if old_fails:
                raise RuntimeError("Late provider failure")
            return _sse(_call("call_late", "tns config set n_layers=6"))
        return _sse(text="New response.")

    h, _, client, hdr = _setup(tmp_path, monkeypatch, respond, lambda a: commands.append(a))
    run = h._run_loop
    tokens = []
    def tracked(sid, provider, step, pending, stop_ev):
        tokens.append(stop_ev)
        try:
            run(sid, provider, step, pending, stop_ev)
        finally:
            if stop_ev is tokens[0]:
                old_finished.set()
    monkeypatch.setattr(h, "_run_loop", tracked)
    sid = _post(client, hdr, "/api/agent/sessions", {"provider": "chatgpt", "autonomy_mode": "auto"})["id"]
    path = f"/api/agent/sessions/{sid}"
    _post(client, hdr, path + "/message", {"content": "first"})
    try:
        assert entered.wait(5)
        _post(client, hdr, path + "/stop")
        _post(client, hdr, path + "/message", {"content": "continue"})
        s = _wait(client, hdr, sid, "idle")
        assert s["messages"][-1]["content"] == "New response."
    finally:
        release.set()
    assert old_finished.wait(5)
    assert h.get_session(sid) == s
    assert not commands


@pytest.mark.parametrize("status", ["stopped", "error", "idle"])
def test_reload_old_interrupted_session_repairs_missing_late_duplicate_and_orphan_results(tmp_path, monkeypatch, status):
    called = []
    h, mock, client, hdr = _setup(tmp_path, monkeypatch, lambda _: _sse(text="Recovered."), lambda a: called.append(a))
    sid = "ag-oldinterrupt"
    calls = [{"id": c, "type": "function", "function": {"name": "tns", "arguments": "{}"}}
             for c in ("call_finished", "call_late", "call_missing", "call_trace")]
    def result(c, body):
        return {"role": "tool", "name": "tns", "tool_call_id": c, "content": json.dumps(body)}
    history = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "", "tool_calls": calls},
        result("call_finished", {"finished": True}),
        result("call_finished", {"duplicate": True}),
        {"role": "user", "content": "old second turn"},
        result("call_late", {"late": True}),
        result("call_orphan", {"orphan": True}),
    ]
    doc = {"id": sid, "created_at": 1.0, "updated_at": 2.0, "status": status, "provider": "chatgpt",
           "error": "validation_error" if status == "error" else None,
           "messages": [{"role": "assistant", "content": "", "tool_calls": [
               {"call_id": "call_missing", "status": "running"},
               {"call_id": "call_trace", "status": "done", "result": {"confirmed": True}},
           ]}], "llm_messages": history}
    (tmp_path / f"{sid}.json").write_text(json.dumps(doc))
    path = f"/api/agent/sessions/{sid}"
    _post(client, hdr, path + "/message", {"content": "continue"})
    assert _wait(client, hdr, sid, "idle")["messages"][-1]["content"] == "Recovered."
    outputs = {i["call_id"]: json.loads(i["output"]) for i in mock.payloads[-1]["input"]
               if i.get("type") == "function_call_output"}
    assert outputs["call_finished"] == {"finished": True}
    assert outputs["call_late"] == {"late": True}
    assert outputs["call_missing"]["outcome_unknown"]
    assert outputs["call_trace"] == {"confirmed": True}
    assert set(outputs) == {c["id"] for c in calls}
    assert not called


def test_stop_after_approval_but_before_worker_dispatch_does_not_execute_tool(tmp_path, monkeypatch):
    entered = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    commands = []
    def respond(latest):
        return (_sse(_call("call_write", "tns config set n_layers=6")) if latest == "first"
                else _sse(text="Continued."))

    h, mock, client, hdr = _setup(tmp_path, monkeypatch, respond, lambda a: commands.append(a))
    resume = h._resume_after_approval
    def delayed(*args):
        entered.set()
        try:
            assert release.wait(5)
            resume(*args)
        finally:
            finished.set()
    monkeypatch.setattr(h, "_resume_after_approval", delayed)
    sid = _post(client, hdr, "/api/agent/sessions", {"provider": "chatgpt", "autonomy_mode": "ask"})["id"]
    path = f"/api/agent/sessions/{sid}"
    _post(client, hdr, path + "/message", {"content": "first"})
    awaiting = _wait(client, hdr, sid, "awaiting_approval")
    try:
        _post(client, hdr, path + "/approve", {"approve": True, "approval_id": awaiting["pending_approval"]["approval_id"]})
        assert entered.wait(5)
        _post(client, hdr, path + "/stop")
        _post(client, hdr, path + "/message", {"content": "continue"})
        s = _wait(client, hdr, sid, "idle")
        out = next(i for i in mock.payloads[-1]["input"] if i.get("type") == "function_call_output")
        assert json.loads(out["output"])["not_executed"]
    finally:
        release.set()
    assert finished.wait(5)
    assert h.get_session(sid) == s
    assert not commands


def test_legacy_pending_trace_may_have_executed_before_restart():
    # Earlier versions did not persist the running trace before dispatching.
    # A pending record alone does not establish that no write was attempted.
    llm = [{"role": "assistant", "tool_calls": [{"id": "c", "function": {"name": "tns", "arguments": "{}"}}]}]
    traces = [{"role": "assistant", "tool_calls": [{"call_id": "c", "status": "pending"}]}]
    repaired = agent._close_dangling_tool_calls(llm, traces)
    result = json.loads(repaired[-1]["content"])
    assert result["outcome_unknown"] and not result.get("not_executed")
