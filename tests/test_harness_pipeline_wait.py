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
    client, headers = isolated
    # Launch full pipeline: trunk -> expert0 -> expert1 -> merge on 1 worker.
    started = server_agent._agent_tool_tns({"command": "tns pipeline --steps 2"})
    rid = started["run_id"]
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
    for token in ("tns pipeline", "tns wait", "tns eval", "tns compare"):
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
