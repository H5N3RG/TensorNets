"""Run isolation: a new training start must not silently overwrite checkpoints of an earlier run."""
import json
import time
from pathlib import Path

import pytest

import config
import server
import server_agent
import server_state
import server_training


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(server_state, "RUN", tmp_path / "run")
    server_state.RUN.mkdir()
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("learn language. " * 2000, encoding="utf-8")
    orig_settings = json.loads(json.dumps(server_state.settings))
    orig_active = server_state.active_run_id
    fresh = config.defaults()
    fresh["training"] = config.default_training()  # Historical expert-run compatibility fixture.
    fresh["training"]["corpus"]["path"] = str(corpus)
    with server_state.lock:
        server_state.settings.clear()
        server_state.settings.update(fresh)
        server_state.jobs.clear()
        server_state.active.clear()
        server_state.nodes.clear()
        server_state.nodes["worker-a"] = {"device": "cpu", "seen": time.time() + 10_000, "protocol": 3}
        server_state.settings["workers"] = {"worker-a": {"slot": 0, "enabled": True}}
        server_state.settings["roles"]["coordinator"] = True
    server_state.active_run_id = None
    server_state.merge_running = False
    yield server.app.test_client(), {"X-Token": server_state.TOKEN}
    with server_state.lock:
        server_state.settings.clear()
        server_state.settings.update(orig_settings)
        server_state.jobs.clear()
        server_state.active.clear()
        server_state.nodes.clear()
    server_state.active_run_id = orig_active


def _start(client, headers, **extra):
    body = {"type": "trunk", "node": "worker-a", "steps": 1}
    body.update(extra)
    r = client.post("/api/start", headers=headers, json=body)
    with server_state.lock:
        server_state.jobs.clear()
        server_state.active.clear()
    return r


def _seed_artifacts(run_dir: Path):
    (run_dir / "trunk.pt").write_bytes(b"trunk-checkpoint")
    (run_dir / "merged.safetensors").write_bytes(b"merged-weights")
    (run_dir / "metrics.jsonl").write_text('{"step": 1, "loss": 1.0}\n', encoding="utf-8")
    return {
        "trunk.pt": (run_dir / "trunk.pt").read_bytes(),
        "merged.safetensors": (run_dir / "merged.safetensors").read_bytes(),
        "metrics.jsonl": (run_dir / "metrics.jsonl").read_bytes(),
    }


def test_second_trunk_start_with_same_architecture_gets_new_run(isolated):
    client, headers = isolated
    first = _start(client, headers)
    assert first.status_code == 200, first.get_data(as_text=True)
    rid1 = first.get_json()["run_id"]
    rdir1 = server_state.RUN / rid1
    before = _seed_artifacts(rdir1)
    assert server_training.run_has_artifacts(rdir1)

    second = _start(client, headers)
    assert second.status_code == 200, second.get_data(as_text=True)
    data = second.get_json()
    assert data["run_id"] != rid1
    assert data["resumed"] is False
    assert server_state.active_run_id == data["run_id"]
    for name, content in before.items():
        assert (rdir1 / name).read_bytes() == content
    assert not (server_state.RUN / data["run_id"] / "trunk.pt").exists()


def test_new_run_flag_always_creates_fresh_run(isolated):
    client, headers = isolated
    first = _start(client, headers)
    rid1 = first.get_json()["run_id"]
    assert not server_training.run_has_artifacts(server_state.RUN / rid1)
    second = _start(client, headers, new_run=True)
    assert second.status_code == 200, second.get_data(as_text=True)
    assert second.get_json()["run_id"] != rid1
    assert (server_state.RUN / rid1 / "run.json").is_file()


def test_resume_reuses_existing_run_and_rejects_arch_mismatch(isolated):
    client, headers = isolated
    first = _start(client, headers)
    rid1 = first.get_json()["run_id"]
    _seed_artifacts(server_state.RUN / rid1)

    resumed = _start(client, headers, resume=True)
    assert resumed.status_code == 200, resumed.get_data(as_text=True)
    assert resumed.get_json()["run_id"] == rid1
    assert resumed.get_json()["resumed"] is True

    # Move away, then explicitly resume by id.
    fresh = _start(client, headers, new_run=True)
    rid2 = fresh.get_json()["run_id"]
    assert rid2 != rid1
    by_id = _start(client, headers, resume_run_id=rid1)
    assert by_id.status_code == 200, by_id.get_data(as_text=True)
    assert by_id.get_json()["run_id"] == rid1

    meta_path = server_state.RUN / rid1 / "run.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["training"]["model"]["n_layers"] = int(meta["training"]["model"]["n_layers"]) + 1
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    bad = _start(client, headers, resume_run_id=rid1)
    assert bad.status_code == 400
    assert "arch_hash" in bad.get_json()["error"]

    missing = _start(client, headers, resume_run_id="20990101T000000Z-deadbeef")
    assert missing.status_code == 400


def test_expert_start_stays_on_run_that_holds_the_trunk(isolated):
    client, headers = isolated
    first = _start(client, headers)
    rid1 = first.get_json()["run_id"]
    (server_state.RUN / rid1 / "trunk.pt").write_bytes(b"trunk")
    expert = client.post("/api/start", headers=headers, json={"type": "expert", "node": "worker-a", "steps": 1})
    assert expert.status_code == 200, expert.get_data(as_text=True)
    assert expert.get_json()["run_id"] == rid1
    with server_state.lock:
        server_state.jobs.clear()


def test_ensure_active_run_fresh_never_reuses_directory(isolated):
    rid1, rdir1, _ = server_training.ensure_active_run()
    (rdir1 / "trunk.pt").write_bytes(b"x")
    rid2, rdir2, _ = server_training.ensure_active_run(fresh=True)
    assert rid2 != rid1
    assert rdir2 != rdir1
    assert (rdir1 / "trunk.pt").read_bytes() == b"x"
    rid3, _, _ = server_training.ensure_active_run()
    assert rid3 == rid2


def test_tns_start_flags(isolated):
    client, headers = isolated
    first = server_agent._agent_tool_tns({"command": "tns start --node worker-a --steps 1"})
    assert "error" not in first or not first.get("error"), first
    rid1 = server_state.active_run_id
    with server_state.lock:
        server_state.jobs.clear()
    _seed_artifacts(server_state.RUN / rid1)

    server_agent._agent_tool_tns({"command": "tns start --node worker-a --steps 1"})
    rid2 = server_state.active_run_id
    assert rid2 != rid1
    with server_state.lock:
        server_state.jobs.clear()

    server_agent._agent_tool_tns({"command": "tns start --node worker-a --steps 1 --new-run"})
    rid3 = server_state.active_run_id
    assert rid3 != rid2
    with server_state.lock:
        server_state.jobs.clear()

    server_agent._agent_tool_tns({"command": f"tns start --node worker-a --steps 1 --resume {rid1}"})
    assert server_state.active_run_id == rid1
    with server_state.lock:
        server_state.jobs.clear()

    server_agent._agent_tool_tns({"command": "tns start --node worker-a --steps 1 --resume"})
    assert server_state.active_run_id == rid1
    assert (server_state.RUN / rid1 / "trunk.pt").read_bytes() == b"trunk-checkpoint"

    import agent_tns
    manual = agent_tns.build_tns_manual()
    assert "--new-run" in manual
    assert "--resume [<run_id>]" in manual
