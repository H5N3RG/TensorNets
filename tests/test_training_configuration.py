"""One configuration transaction for unified GUI and existing API callers."""
import copy
import json
import time

import pytest

import architecture
import config
import server
import server_state
import server_training


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    state = tmp_path / ".tensornets"
    state.mkdir()
    run = tmp_path / "run"
    run.mkdir()
    for k, v in {"ROOT": tmp_path, "STATE": state, "CONFIG": state / "config.json",
                 "CONFIG_V1_BAK": state / "config.json.v1.bak",
                 "PRESETS_DIR": state / "presets"}.items():
        monkeypatch.setattr(config, k, v)
    for k, v in {"ROOT": tmp_path, "RUN": run, "settings": config.defaults(),
                 "jobs": {}, "active": {}, "nodes": {}, "pipeline": None,
                 "merge_running": False, "curves": {"trunk": [[1, 0.9]]},
                 "result": {"status": "Existing result"}, "active_run_id": "original-run"}.items():
        monkeypatch.setattr(server_state, k, v)
    return server.app.test_client(), {"X-Token": server_state.TOKEN}


def arch_from_training(t):
    spec = architecture.from_training(t)
    spec["model"].pop("grad_checkpointing", None)
    spec["tokenizer"].pop("path", None)
    return spec


def post(fixture, body, path="/api/training", **kw):
    client, headers = fixture
    return client.post(path, headers=headers, json=body, **kw)


def state_copy():
    return copy.deepcopy(server_state.settings)


def test_same_architecture_recipe_and_preset_label_keep_run_and_data(isolated):
    # The editor's loaded draft and later data edits must compose atomically.
    initial = config.validate_training(config.resolve_training(preset="modern-tiny"))
    initial["tokenizer"]["path"] = "old.json"
    initial["corpus"]["path"] = "existing.txt"
    server_state.settings["training"] = initial
    spec = arch_from_training(initial)
    # A Data-tab-only patch saved after Architecture was loaded.
    data = post(isolated, {"training": {"tokenizer": {"path": "fresh.json"},
                                       "corpus": {"path": "fresh.txt", "token_budget": 4_000_000},
                                       "hyperparameters": {"train_val_split": 0.8}}})
    assert data.status_code == 200, data.get_json()
    assert server_state.active_run_id is None
    before = state_copy()
    rdir = server_state.RUN / "original-run"
    rdir.mkdir()
    (rdir / "run.json").write_text(json.dumps({"training": before["training"]}))
    (rdir / "trunk.pt").write_bytes(b"existing-checkpoint")
    server_state.active_run_id = "original-run"
    server_state.curves["trunk"] = [[1, 0.9]]
    server_state.result["status"] = "Existing result"
    existing_result = copy.deepcopy(server_state.result)
    existing_curves = copy.deepcopy(server_state.curves)
    # Simulate importing old JSON which has runtime-only fields.
    spec["tokenizer"]["path"] = "do-not-use.json"
    spec["model"]["grad_checkpointing"] = False
    r = post(isolated, {"architecture": spec, "training": {
        "preset": "laptop-cpu", "hyperparameters": {"steps": {"trunk": 123}, "train_val_split": 0.9},
        "model": {"grad_checkpointing": True}}})
    assert r.status_code == 200, r.get_json()
    body = r.get_json()
    updated = body["training"]
    assert updated["preset"] == "laptop-cpu"  # label only, not a full preset
    assert updated["model"]["d_model"] == before["training"]["model"]["d_model"]
    assert updated["model"]["grad_checkpointing"] is True
    assert updated["tokenizer"]["path"] == "fresh.json"
    assert updated["hyperparameters"]["steps"]["trunk"] == 123
    assert updated["hyperparameters"]["train_val_split"] == 0.8
    for k in ("corpus", "experts"):
        assert updated[k] == before["training"][k]
    assert server_state.settings["hardware"] == before["hardware"]
    assert body["active_run_id"] == "original-run"
    assert body["recipe_applies_to_next_run"] is True
    assert server_state.result == existing_result and server_state.curves == existing_curves
    expected = architecture.detail(spec)["manifest"]
    assert body["architecture_manifest"] == expected
    assert body["arch_hash"] == expected["architecture_hash"]
    assert json.loads(config.CONFIG.read_text())["training"] == updated


def test_new_shape_detaches_old_run_and_reconciles_slots(isolated):
    server_state.settings["workers"] = {"ok": {"slot": 0, "enabled": True},
                                        "out": {"slot": 2, "enabled": True}}
    old = state_copy()
    spec = arch_from_training(config.resolve_training(preset="laptop-cpu"))
    r = post(isolated, {"architecture": spec,
                        "training": {"hyperparameters": {"lr": {"expert": 0.003}}}})
    assert r.status_code == 200, r.get_json()
    assert server_state.active_run_id is None and not server_state.curves
    assert server_state.result == {"status": "Not merged yet."}
    assert server_state.settings["workers"]["ok"] == {"slot": None, "enabled": True}
    assert server_state.settings["workers"]["out"] == {"slot": None, "enabled": True}
    assert r.get_json()["training"]["corpus"] == old["training"]["corpus"]
    assert r.get_json()["arch_hash"] == config.arch_hash(config.resolve_training(preset="laptop-cpu"))


def test_tokenizer_compatibility_and_legacy_arch_use(isolated):
    t = config.resolve_training(preset="modern-tiny")
    assert t["tokenizer"]["type"] == "bpe"
    t["tokenizer"]["path"] = "previous.json"
    server_state.settings["training"] = t
    spec = arch_from_training(t)
    # Same spec via architecture CLI: no explicit runtime change.
    r = post(isolated, {"action": "use", "spec": spec}, "/api/arch")
    assert r.status_code == 200, r.get_json()
    assert server_state.settings["training"]["tokenizer"]["path"] == "previous.json"
    assert server_state.active_run_id == "original-run"
    # Changed type/vocabulary discards the incompatible data-owned tokenizer.
    spec = arch_from_training(config.default_training())
    r = post(isolated, {"architecture": spec})
    assert r.status_code == 200, r.get_json()
    assert r.get_json()["training"]["tokenizer"]["path"] == ""
    # Old API explicitly specifying a runtime setting continues to work.
    spec = architecture.from_training(t)
    spec["tokenizer"]["path"] = "explicit.json"
    r = post(isolated, {"action": "use", "spec": spec}, "/api/arch")
    assert r.status_code == 200, r.get_json()
    assert server_state.settings["training"]["tokenizer"]["path"] == "explicit.json"


def test_invalid_or_preview_spec_and_invalid_recipe_fail_atomically(isolated):
    before = state_copy()
    spec = arch_from_training(config.default_training())
    preview = {**spec, "topology": "layer-moe"}
    for body in (
        {"architecture": preview},
        {"architecture": spec, "training": {"hyperparameters": {"lr": {"expert": -1}}}},
        {"architecture": spec, "training": {"model": {"d_model": 128}}},
        {"architecture": spec, "training": {"data_provider": "huggingface"}},
        {"architecture": spec, "training": {"model": {"grad_checkpointing": "true"}}},
        {"architecture": spec, "training": None},
        {"architecture": spec, "preset": "laptop-cpu"},
    ):
        r = post(isolated, body)
        assert r.status_code == 400, r.get_json()
        assert server_state.settings == before
        assert server_state.active_run_id == "original-run"
        assert not config.CONFIG.exists()


@pytest.mark.parametrize("busy", ["jobs", "pipeline", "merge_running", "inference"])
def test_all_configuration_paths_busy_guard(isolated, busy, monkeypatch):
    if busy == "jobs":
        monkeypatch.setattr(server_state, "jobs", {"node": {"type": "trunk"}})
    elif busy == "pipeline":
        monkeypatch.setattr(server_state, "pipeline", {"status": "running"})
    elif busy == "merge_running":
        monkeypatch.setattr(server_state, "merge_running", True)
    elif busy == "inference":
        server_state.inference_lock.acquire()
    try:
        before = state_copy()
        spec = arch_from_training(config.default_training())
        for path, body in (
            ("/api/training", {"architecture": spec}),
            ("/api/training", {"training": {"hyperparameters": {"seed": 12}}}),
            ("/api/presets/apply", {"name": "laptop-cpu"}),
            ("/api/wizard/complete", {"preset": "laptop-cpu"}),
            ("/api/arch", {"action": "use", "spec": spec}),
        ):
            r = post(isolated, body, path)
            # /api/arch historically reports validation failures with 400.
            assert r.status_code == (400 if path == "/api/arch" else 409), r.get_json()
            assert server_state.settings == before
        assert not config.CONFIG.exists()
    finally:
        if busy == "inference":
            server_state.inference_lock.release()


def test_save_failure_never_commits_partial_configuration(isolated, monkeypatch):
    before = state_copy()
    monkeypatch.setattr(config, "save", lambda _: (_ for _ in ()).throw(OSError("disk full")))
    r = post(isolated, {"architecture": arch_from_training(config.resolve_training(preset="laptop-cpu"))})
    assert r.status_code == 500, r.get_json()
    assert server_state.settings == before
    assert server_state.active_run_id == "original-run"


def test_only_effective_data_identity_detaches_active_run(isolated):
    # An idle remembered HF dataset is not the selected local data source.
    r = post(isolated, {"training": {"corpus": {"token_budget": 4_000_000}}})
    assert r.status_code == 200 and r.get_json()["active_run_id"] == "original-run"
    r = post(isolated, {"training": {"corpus": {"min_bytes": 64}}})
    assert r.status_code == 200 and r.get_json()["active_run_id"] == "original-run"
    r = post(isolated, {"training": {"hyperparameters": {"train_val_split": 0.81}}})
    assert r.status_code == 200 and r.get_json()["active_run_id"] is None
    server_state.active_run_id = "remote-run"
    r = post(isolated, {"training": {"corpus": {"source":"prepared"}}})
    assert r.status_code == 200 and r.get_json()["active_run_id"] is None
    server_state.active_run_id = "remote-run"
    r = post(isolated, {"training": {"corpus": {"path": "unused-local.txt"}}})
    assert r.status_code == 200 and r.get_json()["active_run_id"] == "remote-run"
    r = post(isolated, {"training": {"corpus": {"token_budget": 5_000_000}}})
    assert r.status_code == 200 and r.get_json()["active_run_id"] is None


def test_new_recipe_detaches_empty_run_but_does_not_remove_files(isolated):
    rid, rdir, before = server_training.ensure_active_run(fresh=True)
    spec = arch_from_training(before)
    assert server_state.active_run_id == rid and not server_training.run_has_artifacts(rdir)
    r = post(isolated, {"architecture": spec, "training": {"hyperparameters": {"steps": {"trunk": 5}}}})
    assert r.status_code == 200, r.get_json()
    assert r.get_json()["active_run_id"] is None
    assert (rdir / "run.json").exists()
    assert server_training.load_run_meta(rid)["training"]["hyperparameters"] == before["hyperparameters"]
    new_id, _, current = server_training.ensure_active_run()
    assert new_id != rid and current["hyperparameters"]["steps"]["trunk"] == 5

def test_resume_keeps_pinned_steps_and_refuses_replaced_local_corpus(isolated):
    server_state.settings["training"] = config.default_training()
    server_state.settings["workers"] = {"worker-a": {"slot": 0, "enabled": True}}
    server_state.nodes["worker-a"] = {"seen": time.time(), "protocol": 4, "device": "cpu"}
    path = server_training.corpus_path()
    path.write_text("A moderately sized training corpus. " * 1200)
    t = server_state.settings["training"]
    t["hyperparameters"]["steps"]["expert"] = 3
    rid, rdir, _ = server_training.ensure_active_run(fresh=True)
    (rdir / "trunk.pt").write_bytes(b"existing-checkpoint")
    r = post(isolated, {"training": {"hyperparameters": {"steps": {"expert": 5}}}})
    assert r.get_json()["recipe_applies_to_next_run"] is True
    payload = {"type": "expert", "node": "worker-a"}
    r = post(isolated, payload, "/api/start")
    assert r.status_code == 200, r.get_json()
    assert server_state.jobs["worker-a"]["steps"] == 3
    server_state.jobs.clear()
    r = post(isolated, {**payload, "steps": 9}, "/api/start")
    assert r.status_code == 200 and server_state.jobs["worker-a"]["steps"] == 9
    server_state.jobs.clear()
    path.write_text("Different corpus; old weights would be invalidated. " * 1200)
    server_state.active_run_id = None
    r = post(isolated, {"type": "trunk", "node": "worker-a", "resume_run_id": rid}, "/api/start")
    assert r.status_code == 400 and "different pinned corpus" in r.get_json()["error"]
    assert not server_state.jobs and server_state.active_run_id is None


def test_local_byte_budget_changes_detach_only_when_effective(isolated,tmp_path):
    original=tmp_path/"raw.txt";original.write_bytes(b"A"*16000)
    assert post(isolated,{"training":{"corpus":{"source":"path","path":str(original),"token_budget":32000}}}).status_code==200
    server_state.active_run_id="direct-byte-run"
    r=post(isolated,{"training":{"corpus":{"token_budget":24000}}})
    assert r.get_json()["active_run_id"]=="direct-byte-run"
    r=post(isolated,{"training":{"corpus":{"token_budget":8000}}})
    assert r.get_json()["active_run_id"] is None
    assert server_training.requires_preparation(server_state.settings["training"])
    server_state.active_run_id="capped-byte-run"
    r=post(isolated,{"training":{"corpus":{"token_budget_mode":"exact"}}})
    assert r.get_json()["active_run_id"] is None
