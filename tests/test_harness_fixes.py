"""Regression tests for the 5 audited agent harness and training fixes."""
import json
import time

import pytest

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
    corpus.write_text("learn language models with tensornets. " * 2000, encoding="utf-8")
    orig_settings = json.loads(json.dumps(server_state.settings))
    orig_active = server_state.active_run_id
    orig_result = dict(server_state.result)
    fresh = config.defaults()
    fresh["training"] = config.default_training()  # Historical expert-run compatibility fixture.
    fresh["training"]["corpus"]["path"] = str(corpus)
    with server_state.lock:
        server_state.settings.clear()
        server_state.settings.update(fresh)
        server_state.jobs.clear()
        server_state.active.clear()
        server_state.nodes.clear()
        server_state.worker_errors.clear()
        server_state.nodes["worker-a"] = {"device": "cpu", "seen": time.time() + 10_000, "protocol": 3}
        server_state.settings["workers"] = {"worker-a": {"slot": 0, "enabled": True}}
        server_state.settings["roles"]["coordinator"] = True
    server_state.active_run_id = None
    server_state.merge_running = False
    server_state.result.clear()
    yield server.app.test_client(), {"X-Token": server_state.TOKEN}
    with server_state.lock:
        server_state.settings.clear()
        server_state.settings.update(orig_settings)
        server_state.jobs.clear()
        server_state.active.clear()
        server_state.nodes.clear()
        server_state.worker_errors.clear()
    server_state.active_run_id = orig_active
    server_state.result.clear()
    server_state.result.update(orig_result)


def test_resume_attaches_checkpoint_artifact_and_serves_bytes(isolated):
    client, headers = isolated
    r1 = client.post("/api/start", headers=headers, json={"type": "trunk", "node": "worker-a", "steps": 2})
    assert r1.status_code == 200, r1.get_data(as_text=True)
    rid = r1.get_json()["run_id"]
    with server_state.lock:
        server_state.jobs.clear()

    # Seed a real packed trunk checkpoint in the active run.
    training = config.validate_training(server_state.settings["training"])
    ckpt_bytes = core.pack(core.Trunk(training), kind="trunk", run_id=rid, training=training)
    (server_state.RUN / rid / "trunk.pt").write_bytes(ckpt_bytes)

    # Resume trunk: job must include artifacts["resume"] and resume=True.
    r2 = client.post("/api/start", headers=headers, json={"type": "trunk", "node": "worker-a", "steps": 3, "resume": True})
    assert r2.status_code == 200, r2.get_data(as_text=True)
    with server_state.lock:
        job = dict(server_state.jobs["worker-a"])
        server_state.jobs.clear()
    assert job["resume"] is True
    assert job["artifacts"]["resume"] == f"/api/runs/{rid}/checkpoint?name=trunk"

    # Downloading the resume artifact returns the exact checkpoint bytes.
    dl = client.get(job["artifacts"]["resume"], headers=headers)
    assert dl.status_code == 200
    assert dl.data == ckpt_bytes

    # Invalid checkpoint name is rejected.
    bad_dl = client.get(f"/api/runs/{rid}/checkpoint?name=../../etc/passwd", headers=headers)
    assert bad_dl.status_code == 400


def test_resume_without_checkpoint_starts_fresh_safely(isolated):
    client, headers = isolated
    r1 = client.post("/api/start", headers=headers, json={"type": "trunk", "node": "worker-a", "steps": 1})
    assert r1.status_code == 200
    rid = r1.get_json()["run_id"]
    with server_state.lock:
        server_state.jobs.clear()

    # No trunk.pt exists yet; resume=True should not crash and should not attach a broken resume URL.
    r2 = client.post("/api/start", headers=headers, json={"type": "trunk", "node": "worker-a", "steps": 1, "resume": True})
    assert r2.status_code == 200
    with server_state.lock:
        job = dict(server_state.jobs["worker-a"])
        server_state.jobs.clear()
    assert "resume" not in job["artifacts"]
    assert job["resume"] is False


def test_infer_respects_max_tokens_for_plain_model_and_preserves_max_bytes(isolated):
    client, headers = isolated
    # Pin the tiny architecture before creating the run. Updating run.json
    # after creation would violate the immutable architecture manifest.
    training=server_state.settings["training"]
    tiny=config.validate_training({
        **training,
        "model":{**training["model"],"d_model":32,"n_layers":1,"n_heads":2,"ctx_len":32},
        "experts":[{"width":64}],
    })
    server_state.settings["training"]=tiny
    rid,rdir,_=server_training.ensure_active_run(fresh=True)
    (rdir / "trunk.pt").write_bytes(core.pack(core.Trunk(tiny), kind="trunk", run_id=rid, training=tiny))

    # Plain model with max_tokens > 256 should succeed and generate exactly max_tokens tokens.
    res = client.post("/api/infer", headers=headers, json={"model": "trunk", "prompt": "Hello", "max_tokens": 300, "temperature": 0})
    assert res.status_code == 200, res.get_data(as_text=True)
    body = res.get_json()
    assert body["generated_tokens"] == 300

    # Via tns infer with plain model name and --max-tokens.
    out = server_agent._agent_tool_tns({"command": "tns infer Hello --model trunk --max-tokens 12 --temp 0"})
    assert out["generated_tokens"] == 12

    # Backwards compatibility: max_bytes still works.
    res_bytes = client.post("/api/infer", headers=headers, json={"model": "trunk", "prompt": "Hello", "max_bytes": 10, "temperature": 0})
    assert res_bytes.status_code == 200
    assert res_bytes.get_json()["generated_tokens"] == 10


def test_infer_colon_model_returns_actual_error_message(isolated):
    with pytest.raises(RuntimeError) as exc_info:
        server_agent._agent_tool_run_inference({"model": "nonexistent-run:merged", "prompt": "Hello", "max_tokens": 16})
    msg = str(exc_info.value)
    assert "available" in msg.lower() or "not found" in msg.lower()
    assert msg != "Inference failed for requested model"


def test_fresh_run_clears_stale_result(isolated):
    server_state.result.clear()
    server_state.result.update({"merged": 1.23, "trunk": 1.50})
    server_training.ensure_active_run(fresh=True)
    assert server_state.result == {}


def test_worker_slots_numeric_1_is_unambiguous_with_single_expert(isolated):
    with server_state.lock:
        server_state.settings["training"]["experts"] = [{"width": 128}]
    # Numeric slot 1 is out of range when n_experts == 1 (must NOT be rewritten to 'all').
    with pytest.raises(ValueError, match="out of range"):
        server_agent._agent_tool_tns({"command": "tns worker slots worker-a 1"})
    # Slot 0 and 'all' still work cleanly.
    r0 = server_agent._agent_tool_tns({"command": "tns worker slots worker-a 0"})
    assert r0["slot"] == 0
    r_all = server_agent._agent_tool_tns({"command": "tns worker slots worker-a all"})
    assert r_all["slot"] == 0
