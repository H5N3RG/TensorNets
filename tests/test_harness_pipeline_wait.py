"""Tests for tns wait, multi-expert start, tns pipeline, max_steps, and llm_messages trimming."""
import json
import threading
import time

import pytest

import agent
import agent_tns
import config
import core
import server
import server_agent
import server_state
import server_training


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(server_state, "RUN", tmp_path / "run")
    server_state.RUN.mkdir()
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("tensornets distributed training corpus! " * 600, encoding="utf-8")
    orig_settings = json.loads(json.dumps(server_state.settings))
    orig_active = server_state.active_run_id
    orig_pipeline = server_state.pipeline
    orig_result = dict(server_state.result)
    fresh = config.defaults()
    fresh["training"] = config.default_training()  # Historical expert-run compatibility fixture.
    fresh["training"] = config.validate_training({
        **fresh["training"],
        "model": {**fresh["training"]["model"], "d_model": 32, "n_layers": 1, "n_heads": 2, "ctx_len": 16},
        "experts": [{"width": 48}, {"width": 48}],
        "hyperparameters": {
            **fresh["training"]["hyperparameters"],
            "steps": {"trunk": 2, "expert": 2, "router": 2},
            "batch_size": {"trunk": 4, "expert": 4, "router": 4},
        },
        "corpus": {**fresh["training"]["corpus"], "path": str(corpus), "min_bytes": 100},
    })
    with server_state.lock:
        server_state.settings.clear()
        server_state.settings.update(fresh)
        server_state.jobs.clear()
        server_state.active.clear()
        server_state.nodes.clear()
        server_state.worker_errors.clear()
        server_state.curves.clear()
        server_state.nodes["worker-a"] = {"device": "cpu", "seen": time.time() + 10_000, "protocol": 3}
        server_state.settings["workers"] = {"worker-a": {"slot": 0, "enabled": True}}
        server_state.settings["roles"]["coordinator"] = True
    server_state.active_run_id = None
    server_state.merge_running = False
    server_state.pipeline = None
    server_state.result.clear()
    yield server.app.test_client(), {"X-Token": server_state.TOKEN}
    with server_state.lock:
        server_state.settings.clear()
        server_state.settings.update(orig_settings)
        server_state.jobs.clear()
        server_state.active.clear()
        server_state.nodes.clear()
        server_state.worker_errors.clear()
        server_state.curves.clear()
    server_state.active_run_id = orig_active
    server_state.pipeline = orig_pipeline
    server_state.merge_running = False
    server_state.result.clear()
    server_state.result.update(orig_result)


def test_wait_completes_when_background_job_finishes_and_times_out_when_stuck(isolated):
    # Immediate return when idle.
    idle_res = server_agent._agent_tool_tns({"command": "tns wait --timeout 1 --poll 0.05"})
    assert idle_res["completed"] is True
    assert idle_res["timed_out"] is False

    # Wait blocks until active job finishes.
    with server_state.lock:
        server_state.active["worker-a"] = {"type": "trunk", "slot": 0}

    def finish_soon():
        time.sleep(0.12)
        with server_state.lock:
            server_state.active.pop("worker-a", None)

    t = threading.Thread(target=finish_soon, daemon=True)
    t.start()
    res = server_agent._agent_tool_tns({"command": "tns wait --timeout 5 --poll 0.05"})
    t.join(timeout=2)
    assert res["completed"] is True
    assert res["timed_out"] is False
    assert res["elapsed_s"] >= 0.08

    # Timeout when job never finishes.
    with server_state.lock:
        server_state.active["worker-a"] = {"type": "trunk", "slot": 0}
    res_to = server_agent._agent_tool_tns({"command": "tns wait --timeout 0.15 --poll 0.05"})
    assert res_to["completed"] is False
    assert res_to["timed_out"] is True
    assert len(res_to["active_jobs"]) == 1


def test_start_expert_slot_and_all_validation(isolated):
    # --slot / --all rejected for non-expert types and when combined.
    with pytest.raises(agent_tns.TnsParseError):
        agent_tns.parse_tns_command("tns start --type trunk --slot 0")
    with pytest.raises(agent_tns.TnsParseError):
        agent_tns.parse_tns_command("tns start --type expert --slot 0 --all")

    # Seed trunk.pt in active run so expert jobs can be queued.
    rid, rdir, training = server_training.ensure_active_run(fresh=True)
    (rdir / "trunk.pt").write_bytes(core.pack(core.Trunk(training), kind="trunk", run_id=rid, training=training))

    # --slot 1 queues expert slot 1 on worker-a even though worker-a's saved slot is 0.
    r1 = server_agent._agent_tool_tns({"command": "tns start --type expert --node worker-a --slot 1 --steps 2"})
    assert r1["slot"] == 1
    with server_state.lock:
        job = dict(server_state.jobs["worker-a"])
        server_state.jobs.clear()
    assert job["type"] == "expert"
    assert job["slot"] == 1

    # --all with 1 worker dispatches expert0 immediately and queues expert1 in pipeline state.
    r_all = server_agent._agent_tool_tns({"command": "tns start --type expert --all --steps 2"})
    assert r_all["pipeline"]["stage"] == "experts"
    assert r_all["pipeline"]["remaining_experts"] == [1]
    assert len(r_all["dispatched"]) == 1
    assert r_all["dispatched"][0]["slot"] == 0


def test_pipeline_end_to_end_single_worker_trunk_experts_merge(isolated):
    import job_events
    client, headers = isolated
    # Launch full pipeline: trunk -> expert0 -> expert1 -> merge on 1 worker.
    started = server_agent._agent_tool_tns({"command": "tns pipeline --steps 2"})
    rid = started["run_id"]
    pipeline_event = started["pipeline"]["event_id"]
    assert job_events.get(pipeline_event)["status"] == "pending"
    assert started["pipeline"]["stage"] == "trunk"
    assert started["pipeline"]["remaining_experts"] == [0, 1]

    training = config.validate_training(server_state.settings["training"])
    rdir = server_state.RUN / rid

    # Step 1: worker polls trunk job, uploads trunk.pt, calls /api/job-done.
    poll1 = client.post("/api/poll", headers=headers, json={"name": "worker-a", "device": "cpu", "protocol": 3}).get_json()
    assert poll1["job"]["type"] == "trunk"
    (rdir / "trunk.pt").write_bytes(core.pack(core.Trunk(training), kind="trunk", run_id=rid, training=training))
    assert client.post("/api/job-done", headers=headers, json={"name": "worker-a"}).status_code == 200

    # Pipeline should now be in experts stage with expert0 queued and expert1 remaining.
    snap = server_training.pipeline_snapshot()
    assert snap["stage"] == "experts"
    assert job_events.get(pipeline_event)["status"] == "pending"
    assert snap["completed_stages"] == ["trunk"]
    assert snap["remaining_experts"] == [1]

    # Step 2: worker polls expert0, uploads expert0.pt, calls /api/job-done.
    poll2 = client.post("/api/poll", headers=headers, json={"name": "worker-a", "device": "cpu", "protocol": 3}).get_json()
    assert poll2["job"]["type"] == "expert"
    assert poll2["job"]["slot"] == 0
    (rdir / "expert0.pt").write_bytes(core.pack(core.expert(0, training), kind="expert", slot=0, run_id=rid, training=training))
    assert client.post("/api/job-done", headers=headers, json={"name": "worker-a"}).status_code == 200

    # Step 3: worker polls expert1, uploads expert1.pt, calls /api/job-done -> triggers merge automatically!
    poll3 = client.post("/api/poll", headers=headers, json={"name": "worker-a", "device": "cpu", "protocol": 3}).get_json()
    assert poll3["job"]["type"] == "expert"
    assert poll3["job"]["slot"] == 1
    (rdir / "expert1.pt").write_bytes(core.pack(core.expert(1, training), kind="expert", slot=1, run_id=rid, training=training))
    assert client.post("/api/job-done", headers=headers, json={"name": "worker-a"}).status_code == 200

    # Step 4: tns wait blocks until merge finishes and pipeline completes.
    wait_res = server_agent._agent_tool_tns({"command": "tns wait --timeout 30 --poll 0.05"})
    assert wait_res["completed"] is True, wait_res
    assert wait_res["timed_out"] is False
    assert wait_res["pipeline"]["status"] == "completed"
    assert job_events.get(pipeline_event)["status"] == "completed"
    assert wait_res["pipeline"]["completed_stages"] == ["trunk", "expert0", "expert1", "merge"]
    assert "merged.safetensors" in wait_res["artifacts"]


def test_pipeline_failure_and_stop_cancellation(isolated):
    client, headers = isolated
    server_agent._agent_tool_tns({"command": "tns pipeline --steps 2 --no-merge"})
    poll1 = client.post("/api/poll", headers=headers, json={"name": "worker-a", "device": "cpu", "protocol": 3}).get_json()
    assert poll1["job"]["type"] == "trunk"

    # Worker reports an error -> pipeline marks itself failed.
    assert client.post("/api/job-done", headers=headers, json={"name": "worker-a", "error": "CUDA OOM"}).status_code == 200
    wait_res = server_agent._agent_tool_tns({"command": "tns wait --timeout 2 --poll 0.05"})
    assert wait_res["completed"] is False
    assert wait_res["pipeline"]["status"] == "failed"
    assert "CUDA OOM" in wait_res["pipeline"]["error"]
    assert "worker-a" in wait_res["worker_errors"]

    # Clear error and test clean cancellation via tns stop.
    with server_state.lock:
        server_state.worker_errors.clear()
        server_state.pipeline = None
    server_agent._agent_tool_tns({"command": "tns pipeline --steps 2 --no-merge"})
    stop_res = server_agent._agent_tool_tns({"command": "tns stop"})
    assert stop_res["pipeline_stopped"] is True
    assert server_training.pipeline_snapshot()["status"] == "stopped"


def test_agent_max_steps_default_range_and_prompt():
    defaults = config.default_agent()
    assert defaults["max_steps"] == 20
    assert config.validate_agent({"max_steps": 60})["max_steps"] == 60
    with pytest.raises(ValueError, match="between 1 and 60"):
        config.validate_agent({"max_steps": 61})
    prompt = config.DEFAULT_AGENT_SYSTEM_PROMPT
    for token in ("Python projects", "NodeTorch", "operator approve", "exact execution"):
        assert token in prompt


def test_trim_llm_messages_preserves_tool_call_pairs_and_system():
    msgs = [{"role": "system", "content": "SYS"}]
    for i in range(10):
        msgs.append({"role": "user", "content": f"user turn {i} " + ("x" * 200)})
        msgs.append({
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": f"tc_{i}_a", "type": "function", "function": {"name": "tns", "arguments": '{"command": "tns status"}'}},
                {"id": f"tc_{i}_b", "type": "function", "function": {"name": "tns", "arguments": '{"command": "tns workers"}'}},
            ],
        })
        msgs.append({"role": "tool", "tool_call_id": f"tc_{i}_a", "name": "tns", "content": "res_a " + ("y" * 200)})
        msgs.append({"role": "tool", "tool_call_id": f"tc_{i}_b", "name": "tns", "content": "res_b " + ("z" * 200)})
        msgs.append({"role": "assistant", "content": f"final answer {i}"})

    trimmed = agent.trim_llm_messages(msgs, max_chars=2000, max_messages=12)
    assert trimmed[0]["role"] == "system"
    assert len(trimmed) <= 13  # system + up to 12 body messages
    assert trimmed[-1]["content"] == "final answer 9"

    # Verify NO orphaned tool messages and EVERY assistant tool_calls has all its tool responses immediately after.
    for idx, m in enumerate(trimmed):
        if m["role"] == "tool":
            assert idx > 0
            # Walk back over consecutive tool messages to find the preceding assistant with tool_calls.
            j = idx - 1
            while j >= 0 and trimmed[j]["role"] == "tool":
                j -= 1
            assert j >= 0 and trimmed[j]["role"] == "assistant" and trimmed[j].get("tool_calls")
            tc_ids = {tc["id"] for tc in trimmed[j]["tool_calls"]}
            assert m["tool_call_id"] in tc_ids
        if m["role"] == "assistant" and m.get("tool_calls"):
            expected_ids = [tc["id"] for tc in m["tool_calls"]]
            actual_ids = [trimmed[idx + 1 + k]["tool_call_id"] for k in range(len(expected_ids))]
            assert actual_ids == expected_ids


def _event_chat(client, headers, monkeypatch, responses, *, mode="ask", wake=True):
    """Use actual agent HTTP routes with only provider inference stubbed."""
    # Ensure no live provider credentials/models are used.
    with server_state.lock:
        server_state.settings["providers"] = [{"name": "event-test", "enabled": True,
                                              "model": "fake", "type": "openai_compatible"}]
    calls = []

    def provider(provider_entry, messages, tools, **kwargs):
        calls.append(messages)
        if not responses:
            pytest.fail("Unexpected extra provider call")
        return responses.pop(0)
    monkeypatch.setattr(agent, "call_provider", provider)
    result = client.post("/api/agent/sessions", headers=headers,
                         json={"provider": "event-test", "autonomy_mode": mode})
    assert result.status_code == 200
    sid = result.get_json()["session"]["id"]
    if not wake:
        assert client.post(f"/api/agent/sessions/{sid}/job-wake", headers=headers,
                           json={"enabled": False}).status_code == 200
    return sid, calls


def _agent_status(client, headers, sid, expected):
    end = time.monotonic() + 6
    while time.monotonic() < end:
        snap = client.get(f"/api/agent/sessions/{sid}", headers=headers).get_json()["session"]
        if snap["status"] == expected:
            return snap
        if snap["status"] == "error":
            pytest.fail(str(snap["error"]))
        time.sleep(0.02)
    pytest.fail(f"Expected {expected}; got {snap['status']}")


def _tc(command, ident="c1"):
    return {"content": "Tool request.", "model": "fake", "tool_calls": [
        {"id": ident, "name": "tns", "arguments": {"command": command}}
    ]}


def test_job_wake_waits_for_verified_checkpoint_and_preserves_approval(isolated, monkeypatch):
    import job_events
    client, headers = isolated
    sid, calls = _event_chat(client, headers, monkeypatch, [
        _tc("tns start --type trunk --node worker-a --steps 2"),
        _tc("tns config set n_layers=2", "c_wake"),
        {"content": "Handled.", "model": "fake", "tool_calls": []},
    ])
    url = f"/api/agent/sessions/{sid}"
    client.post(url+"/message", headers=headers, json={"content": "Train then inspect."})
    pending = _agent_status(client, headers, sid, "awaiting_approval")
    client.post(url+"/approve", headers=headers, json={"approve": True, "approval_id": pending["pending_approval"]["approval_id"]})
    waiting = _agent_status(client, headers, sid, "waiting_for_jobs")
    watch = waiting["job_wake"]["pending"][0]
    assert watch["kind"] == "training" and watch["status"] == "pending"
    other_sid = client.post("/api/agent/sessions", headers=headers, json={"provider": "event-test"}).get_json()["session"]["id"]
    other = job_events.begin("training", run_id=watch["run_id"])
    job_events.finish(other, "completed")
    job = client.post("/api/poll", headers=headers, json={"name":"worker-a","device":"cpu","protocol":3}).get_json()["job"]
    client.post("/api/progress", headers=headers, json={"name":"worker-a","job":"trunk","step":2,"total":2,"loss":0.1})
    time.sleep(0.08)
    assert len(calls) == 1
    assert _agent_status(client, headers, sid, "waiting_for_jobs")["job_wake"]["pending"][0]["status"] == "pending"
    training = config.validate_training(server_state.settings["training"])
    raw = core.pack(core.Trunk(training), kind="trunk", run_id=job["run_id"], training=training)
    assert client.post(job["artifacts"]["upload"], headers={**headers, "X-TNS-Event-Id":"evt-"+"f"*32}, data=raw).status_code >= 400
    assert client.post(job["artifacts"]["upload"], headers={**headers, "X-TNS-Event-Id":job["event_id"]}, data=raw).status_code == 200
    # Even a committed checkpoint isn't job completion until the worker confirms.
    assert len(calls) == 1
    payload = {"name":"worker-a", "job_id":job["job_id"], "event_id":job["event_id"]}
    assert client.post("/api/job-done", headers=headers, json=payload).status_code == 200
    resumed = _agent_status(client, headers, sid, "awaiting_approval")
    assert len(calls) == 2
    assert len([m for m in resumed["messages"] if m["role"] == "event"]) == 1
    assert job_events.get(watch["event_id"])["status"] == "completed"
    assert job["event_id"] in calls[-1][-1]["content"]
    assert resumed["pending_approval"]["command"] == "tns config set n_layers=2"
    assert server_state.settings["training"]["model"]["n_layers"] == 1
    # Retry cannot wake this or another session.
    assert client.post("/api/job-done", headers=headers, json=payload).status_code == 200
    assert _agent_status(client, headers, other_sid, "idle")["messages"] == []
    client.post(url+"/approve", headers=headers, json={"approve":False})
    _agent_status(client, headers, sid, "idle")
    assert len(calls) == 3


def test_job_wake_stop_suspend_restart_and_manual_resume(isolated, monkeypatch):
    import job_events
    client, headers = isolated
    sid, calls = _event_chat(client, headers, monkeypatch, [
        _tc("tns start --type trunk --node worker-a --steps 2"),
        {"content":"Manually resumed.", "model":"fake", "tool_calls":[]},
    ], mode="auto")
    url=f"/api/agent/sessions/{sid}"
    client.post(url+"/message",headers=headers,json={"content":"Train then wait"})
    first=_agent_status(client,headers,sid,"waiting_for_jobs")
    eid=first["job_wake"]["pending"][0]["event_id"]
    stopped=client.post(url+"/stop",headers=headers,json={}).get_json()["session"]
    assert stopped["status"]=="stopped" and stopped["job_wake"]["suspended"]
    job=client.post("/api/poll",headers=headers,json={"name":"worker-a","protocol":3}).get_json()["job"]
    client.post("/api/job-done",headers=headers,json={"name":"worker-a","job_id":job["job_id"],"event_id":eid,"error":"OOM test"})
    time.sleep(.08)
    assert len(calls)==1
    assert job_events.get(eid)["status"]=="failed"
    # Force session-reload, equivalent to fresh process reading the snapshot.
    harness=server_agent.agent_harness
    with harness._lock:
        harness._loaded=False
        harness._sessions={}
    harness.notify_job_event()
    assert _agent_status(client,headers,sid,"stopped")["job_wake"]["suspended"]
    assert len(calls)==1
    client.post(url+"/message",headers=headers,json={"content":"Resume and report"})
    done=_agent_status(client,headers,sid,"idle")
    assert len(calls)==2
    assert not done["job_wake"]["suspended"]
    assert len([m for m in done["messages"] if m["role"]=="event"])==1
    assert "OOM test" in json.dumps(calls[-1])


def test_explicit_chat_wait_and_disabled_events(isolated, monkeypatch):
    import job_events
    client,headers=isolated
    # UI-launched job does not wake arbitrary sessions; explicit wait opts in.
    started=client.post("/api/start",headers=headers,json={"type":"trunk","node":"worker-a","steps":2}).get_json()
    sid,calls=_event_chat(client,headers,monkeypatch,[
        _tc("tns wait --timeout 3600 --poll 30"),
        {"content":"Ready.", "model":"fake","tool_calls":[]},
    ],mode="auto")
    url=f"/api/agent/sessions/{sid}"
    client.post(url+"/message",headers=headers,json={"content":"Wait for my UI training run"})
    waiting=_agent_status(client,headers,sid,"waiting_for_jobs")
    assert waiting["job_wake"]["pending"][0]["event_id"]==started["event_id"]
    assert len(calls)==1
    # Disabling cancels only subscription, not the queued training job.
    disabled=client.post(url+"/job-wake",headers=headers,json={"enabled":False}).get_json()["session"]
    assert disabled["status"]=="idle" and not disabled["job_wake"]["pending"]
    assert server_state.jobs["worker-a"]["event_id"]==started["event_id"]
    server_agent._stop_training_jobs()
    assert job_events.get(started["event_id"])["status"]=="cancelled"
    time.sleep(0.08)
    assert len(calls)==1
    # Even if opt-in later, discarded subscriptions stay discarded.
    client.post(url+"/job-wake",headers=headers,json={"enabled":True})
    assert _agent_status(client,headers,sid,"idle")["job_wake"]["pending"]==[]


def test_receipt_before_subscription_and_restart_interrupted_jobs(isolated, monkeypatch):
    import job_events
    client,headers=isolated

    def instant(_):
        eid=job_events.begin("corpus",corpus_id="corpus-fast")
        job_events.finish(eid,"underfilled",message="test")
        return {"event_id":eid,"id":"corpus-fast"}
    monkeypatch.setitem(server_agent._TNS_HANDLERS,"corpus build",instant)
    sid,calls=_event_chat(client,headers,monkeypatch,[
        _tc("tns corpus build --target-gb 0.001"),
        {"content":"Fast event handled.", "model":"fake", "tool_calls":[]},
        _tc("tns start --type trunk --node worker-a --steps 2","c2"),
        {"content":"Restart handled.", "model":"fake","tool_calls":[]},
    ],mode="auto")
    url=f"/api/agent/sessions/{sid}"
    client.post(url+"/message",headers=headers,json={"content":"Build corpus"})
    done=_agent_status(client,headers,sid,"idle")
    assert len(calls)==2 and len([m for m in done["messages"] if m["role"]=="event"])==1
    client.post(url+"/message",headers=headers,json={"content":"Train next"})
    _agent_status(client,headers,sid,"waiting_for_jobs")
    harness=server_agent.agent_harness
    with harness._lock:
        harness._loaded=False
        harness._sessions={}
    # A coordinator restart loses live memory-only jobs, but not receipts.
    server_agent.restore_job_wakes()
    done=_agent_status(client,headers,sid,"idle")
    assert len(calls)==4
    assert "interrupted" in json.dumps(calls[-1])
    assert len([m for m in done["messages"] if m["role"]=="event"])==2


def test_multi_job_wake_waits_for_every_exact_execution(isolated, monkeypatch):
    import job_events
    client, headers = isolated
    ids=[]
    def mock_start(_args):
        eid=job_events.begin("training",run_id="run-same",job_id="same-job-label")
        ids.append(eid)
        return {"event_id":eid,"run_id":"run-same"}
    monkeypatch.setitem(server_agent._TNS_HANDLERS,"start",mock_start)
    block=_tc("tns start --type trunk --node worker-a --steps 2")
    block["tool_calls"]+=_tc("tns start --type baseline --node worker-a --steps 2","c2")["tool_calls"]
    sid,calls=_event_chat(client,headers,monkeypatch,[
        block,{"content":"Both done.","model":"fake","tool_calls":[]}
    ],mode="auto")
    url=f"/api/agent/sessions/{sid}"
    client.post(url+"/message",headers=headers,json={"content":"Start both jobs"})
    waiting=_agent_status(client,headers,sid,"waiting_for_jobs")
    assert len(waiting["job_wake"]["pending"])==2 and len(set(ids))==2
    job_events.finish(ids[0],"completed")
    time.sleep(.08)
    assert len(calls)==1
    assert _agent_status(client,headers,sid,"waiting_for_jobs")["job_wake"]["pending"][0]["status"]=="completed"
    assert client.delete("/api/jobs/"+ids[0],headers=headers).status_code==200
    assert client.get("/api/jobs/"+ids[0],headers=headers).status_code==404
    assert client.delete("/api/jobs/"+ids[1],headers=headers).status_code==409
    assert job_events.get(ids[0])["status"]=="completed"
    job_events.finish(ids[1],"failed",message="test")
    done=_agent_status(client,headers,sid,"idle")
    assert len(calls)==2 and len([m for m in done["messages"] if m["role"]=="event"])==1
    assert not job_events.finish(ids[1],"completed") # First terminal outcome wins.
    assert job_events.get(ids[1])["status"]=="failed"


def test_current_worker_done_without_verified_upload_is_failure(isolated):
    import job_events
    client, headers = isolated
    started=client.post("/api/start",headers=headers,json={"type":"trunk","node":"worker-a","steps":2}).get_json()
    job=client.post("/api/poll",headers=headers,json={"name":"worker-a","device":"cpu","protocol":3}).get_json()["job"]
    assert client.post("/api/job-done",headers=headers,json={"name":"worker-a","job_id":job["job_id"],"event_id":job["event_id"]}).status_code==200
    receipt=job_events.get(started["event_id"])
    assert receipt["status"]=="failed" and "checkpoint" in receipt["message"]
    second=client.post("/api/start",headers=headers,json={"type":"trunk","node":"worker-a","steps":2}).get_json()
    new_job=client.post("/api/poll",headers=headers,json={"name":"worker-a","device":"cpu","protocol":3}).get_json()["job"]
    # Retry from prior job must not terminate current execution.
    assert client.post("/api/job-done",headers=headers,json={"name":"worker-a","job_id":job["job_id"],"event_id":job["event_id"]}).status_code==200
    assert job_events.get(second["event_id"])["status"]=="pending"
    assert server_state.active["worker-a"]["job_id"]==new_job["job_id"]


def test_receipt_private_storage_and_secret_redaction(isolated):
    import job_events
    import stat
    eid=job_events.begin("training")
    peer_secret="example-peer-secret-value"
    job_events.finish(eid,"failed",message=f"Failed {server_state.TOKEN} {peer_secret}",
                      extra_secrets=(peer_secret,))
    receipt=job_events.get(eid)
    assert server_state.TOKEN not in receipt["message"]
    assert peer_secret not in receipt["message"]
    assert stat.S_IMODE((server_state.RUN/"agent_job_events.sqlite3").stat().st_mode)==0o600
