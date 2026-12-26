"""Tests for persistent eval.json, tns eval, tns compare, and updated tns help topics."""
import json
import math
import time

import pytest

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
    corpus.write_text("TensorNets distributed neural training corpus. " * 600, encoding="utf-8")
    orig_settings = json.loads(json.dumps(server_state.settings))
    orig_active = server_state.active_run_id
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
            "eval_rounds": 2,
            "eval_batch_size": 4,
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
        server_state.settings["roles"]["coordinator"] = True
    server_state.active_run_id = None
    server_state.merge_running = False
    server_state.result.clear()
    yield corpus
    with server_state.lock:
        server_state.settings.clear()
        server_state.settings.update(orig_settings)
        server_state.jobs.clear()
        server_state.active.clear()
        server_state.nodes.clear()
        server_state.worker_errors.clear()
        server_state.curves.clear()
    server_state.active_run_id = orig_active
    server_state.merge_running = False
    server_state.result.clear()
    server_state.result.update(orig_result)


def _seed_tiny_run(training, *, with_expert=True, train_loss=2.5):
    with server_state.lock:
        server_state.settings["training"] = training
    rid, rdir, t = server_training.ensure_active_run(fresh=True)
    (rdir / "trunk.pt").write_bytes(core.pack(core.Trunk(t), kind="trunk", run_id=rid, training=t))
    if with_expert:
        for i in range(len(t["experts"])):
            (rdir / f"expert{i}.pt").write_bytes(
                core.pack(core.expert(i, t), kind="expert", slot=i, run_id=rid, training=t)
            )
    (rdir / server_state.METRICS_FILE).write_text(
        json.dumps({"time": "2026-12-26T00:00:00Z", "run_id": rid, "name": "trunk", "step": 2, "loss": train_loss}) + "\n",
        encoding="utf-8",
    )
    return rid, rdir, t


def test_merge_persists_eval_json_and_tns_eval_reads_and_runs_prompts(isolated):
    t = config.validate_training(server_state.settings["training"])
    rid, rdir, _ = _seed_tiny_run(t, with_expert=True)

    # Run real merge -> must persist run/<rid>/eval.json
    server_training.merge(rid)
    eval_path = rdir / "eval.json"
    assert eval_path.is_file()
    persisted = json.loads(eval_path.read_text(encoding="utf-8"))
    assert persisted["run_id"] == rid
    assert "trunk" in persisted["val_losses"]
    assert "merged" in persisted["val_losses"]
    assert persisted["perplexities"]["trunk"] == pytest.approx(
        round(math.exp(min(persisted["val_losses"]["trunk"], 50.0)), 4)
    )

    # tns eval reads persisted eval.json + runs multi-prompt suite
    res = server_agent._agent_tool_tns({
        "command": 'tns eval --prompts "Hello;TensorNets" --max-tokens 8'
    })
    assert res["run_id"] == rid
    assert "merged" in res["val_losses"]
    assert len(res["prompt_results"]) == 2
    assert res["prompt_results"][0]["prompt"] == "Hello"
    assert res["prompt_results"][1]["prompt"] == "TensorNets"
    assert res["prompt_results"][0]["generated_tokens"] == 8
    assert res["prompt_results"][0]["latency_ms"] >= 0.0

    # Default smoke prompt suite
    res_def = server_agent._agent_tool_tns({"command": "tns eval --model trunk --prompts default --max-tokens 4"})
    assert len(res_def["prompt_results"]) == 3
    assert all(p["model"] == "trunk" for p in res_def["prompt_results"])


def test_tns_eval_computes_live_val_loss_when_eval_json_absent(isolated):
    t = config.validate_training(server_state.settings["training"])
    rid, rdir, _ = _seed_tiny_run(t, with_expert=False)
    assert not (rdir / "eval.json").exists()

    res = server_agent._agent_tool_tns({"command": f"tns eval --run {rid} --val"})
    assert "trunk" in res["val_losses"]
    assert res["val_losses"]["trunk"] > 0
    assert res["perplexities"]["trunk"] > 1.0
    assert (rdir / "eval.json").is_file()


def test_tns_compare_two_runs_and_two_variants(isolated):
    t1 = config.validate_training(server_state.settings["training"])
    rid_a, rdir_a, _ = _seed_tiny_run(t1, with_expert=True, train_loss=3.1)
    server_training.save_run_eval(rid_a, {
        "run_id": rid_a,
        "timestamp": "2026-12-26T00:00:00Z",
        "arch_hash": config.arch_hash(t1),
        "val_losses": {"trunk": 3.4, "expert0": 3.1},
        "perplexities": {"trunk": round(math.exp(3.4), 4), "expert0": round(math.exp(3.1), 4)},
        "summary": "run A",
    })

    # Second run with a different layer count so config_diff is non-empty
    t2 = config.validate_training({
        **t1,
        "model": {**t1["model"], "n_layers": 2},
    })
    rid_b, rdir_b, _ = _seed_tiny_run(t2, with_expert=True, train_loss=2.2)
    server_training.save_run_eval(rid_b, {
        "run_id": rid_b,
        "timestamp": "2026-12-26T00:05:00Z",
        "arch_hash": config.arch_hash(t2),
        "val_losses": {"trunk": 2.6, "expert0": 2.3},
        "perplexities": {"trunk": round(math.exp(2.6), 4), "expert0": round(math.exp(2.3), 4)},
        "summary": "run B",
    })

    # Compare two runs side-by-side with prompts
    cmp_runs = server_agent._agent_tool_tns({
        "command": f'tns compare {rid_a} {rid_b} --model trunk --prompts "TensorNets" --max-tokens 6'
    })
    assert cmp_runs["mode"] == "runs"
    assert "n_layers" in cmp_runs["config_diff"]
    assert cmp_runs["config_diff"]["n_layers"] == {"a": 1, "b": 2}
    assert cmp_runs["final_train_loss_a"]["trunk"]["loss"] == 3.1
    assert cmp_runs["final_train_loss_b"]["trunk"]["loss"] == 2.2
    assert cmp_runs["comparison"]["winner"] == rid_b
    assert cmp_runs["comparison"]["delta_val_loss"] == pytest.approx(-0.8)
    assert len(cmp_runs["prompt_comparisons"]) == 1
    assert cmp_runs["prompt_comparisons"][0]["a"]["run_id"] == rid_a
    assert cmp_runs["prompt_comparisons"][0]["b"]["run_id"] == rid_b

    # Compare two variants in the active run (rid_b)
    cmp_vars = server_agent._agent_tool_tns({
        "command": 'tns compare trunk expert0 --prompts "Hello" --max-tokens 5'
    })
    assert cmp_vars["mode"] == "variants"
    assert cmp_vars["run_id"] == rid_b
    assert cmp_vars["comparison"]["winner"] == "expert0"
    assert cmp_vars["comparison"]["delta_val_loss"] == pytest.approx(-0.3)
    assert len(cmp_vars["prompt_comparisons"]) == 1


def test_help_and_modes_for_new_stage1_commands():
    assert agent_tns.classify_tns_command("tns wait")["mode"] == "read"
    assert agent_tns.classify_tns_command("tns eval")["mode"] == "read"
    assert agent_tns.classify_tns_command("tns compare runA runB")["mode"] == "read"
    assert agent_tns.classify_tns_command("tns pipeline")["mode"] == "write"

    for topic in ("eval", "compare", "wait", "pipeline"):
        manual = agent_tns.build_tns_manual(topic)
        assert topic in manual.lower()
