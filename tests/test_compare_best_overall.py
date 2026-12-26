"""tns compare: cross-variant best-vs-best comparison between runs."""
import json
import math

import pytest

import config
import core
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
    fresh = config.defaults()
    fresh["training"] = config.validate_training({
        **fresh["training"],
        "model": {**fresh["training"]["model"], "d_model": 32, "n_layers": 1, "n_heads": 2, "ctx_len": 16},
        "corpus": {**fresh["training"]["corpus"], "path": str(corpus), "min_bytes": 100},
    })
    with server_state.lock:
        server_state.settings.clear()
        server_state.settings.update(fresh)
    server_state.active_run_id = None
    yield
    with server_state.lock:
        server_state.settings.clear()
        server_state.settings.update(orig_settings)
    server_state.active_run_id = orig_active


def _run_with_eval(val_losses):
    t = config.validate_training(server_state.settings["training"])
    rid, rdir, t = server_training.ensure_active_run(fresh=True)
    (rdir / "trunk.pt").write_bytes(core.pack(core.Trunk(t), kind="trunk", run_id=rid, training=t))
    server_training.save_run_eval(rid, {
        "run_id": rid,
        "val_losses": val_losses,
        "perplexities": {k: round(math.exp(v), 4) for k, v in val_losses.items()},
    })
    return rid


def test_compare_baseline_run_vs_merged_run_reports_best_overall(isolated):
    rid_a = _run_with_eval({"baseline": 2.21})
    rid_b = _run_with_eval({"trunk": 2.53, "merged": 2.41})
    res = server_agent._agent_tool_tns({"command": f"tns compare {rid_a} {rid_b}"})
    assert res["mode"] == "runs"
    best = res["comparison"]["best_overall"]
    assert best["variant_a"] == "baseline"
    assert best["variant_b"] == "merged"
    assert best["val_loss_a"] == pytest.approx(2.21)
    assert best["val_loss_b"] == pytest.approx(2.41)
    assert best["val_loss_delta"] == pytest.approx(0.2)
    assert best["val_loss_pct"] == pytest.approx(round(0.2 / 2.21 * 100, 4))
    assert best["perplexity_a"] == pytest.approx(round(math.exp(2.21), 4))
    assert best["perplexity_b"] == pytest.approx(round(math.exp(2.41), 4))
    assert best["perplexity_delta"] == pytest.approx(round(math.exp(2.41), 4) - round(math.exp(2.21), 4), abs=1e-6)
    assert best["winner"] == "run_a"
    assert "variant" not in res["comparison"]


def test_compare_keeps_same_name_comparison_and_adds_best_overall(isolated):
    rid_a = _run_with_eval({"trunk": 3.0, "merged": 2.5})
    rid_b = _run_with_eval({"trunk": 2.8, "merged": 2.9})
    res = server_agent._agent_tool_tns({"command": f"tns compare {rid_a} {rid_b}"})
    cmp = res["comparison"]
    assert cmp["variant"] == "merged"
    assert cmp["winner"] == rid_a
    best = cmp["best_overall"]
    assert best["variant_a"] == "merged" and best["val_loss_a"] == pytest.approx(2.5)
    assert best["variant_b"] == "trunk" and best["val_loss_b"] == pytest.approx(2.8)
    assert best["winner"] == "run_a"


def test_best_variant_tie_break_prefers_primary_artifact():
    assert server_agent._pick_best_variant({"trunk": 2.0, "baseline": 2.0, "merged": 2.0}) == "merged"
    assert server_agent._pick_best_variant({}) is None
