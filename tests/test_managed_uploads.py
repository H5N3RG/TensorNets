"""Managed upload IDs for agent corpora (upload:<id> / sample:<id>)."""
import hashlib
import json
import stat

import pytest

import config
import server
import server_agent
import server_state
import server_training


CORPUS_A = ("Alice was beginning to get very tired of sitting by her sister. " * 600).encode("utf-8")
CORPUS_B = ("It is a truth universally acknowledged, that a single man in possession. " * 600).encode("utf-8")


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(server_state, "ROOT", tmp_path)
    monkeypatch.setattr(server_state, "RUN", tmp_path / "run")
    server_state.RUN.mkdir()
    monkeypatch.setattr(config, "save", lambda cfg: None)
    orig_settings = json.loads(json.dumps(server_state.settings))
    orig_active = server_state.active_run_id
    t = config.resolve_training(preset="laptop-cpu")
    t["corpus"] = {**t["corpus"], "path": str(tmp_path / "corpus.txt")}
    fresh = config.defaults()
    fresh["training"] = config.validate_training(t)
    with server_state.lock:
        server_state.settings.clear()
        server_state.settings.update(fresh)
        server_state.jobs.clear()
        server_state.active.clear()
        server_state.nodes.clear()
    server_state.active_run_id = None
    server_state.merge_running = False
    yield tmp_path
    with server_state.lock:
        server_state.settings.clear()
        server_state.settings.update(orig_settings)
        server_state.jobs.clear()
        server_state.active.clear()
        server_state.nodes.clear()
    server_state.active_run_id = orig_active
    server_state.merge_running = False


def _client():
    return server.app.test_client(), {"X-Token": server_state.TOKEN}


def _tns(command):
    return server_agent._agent_tool_tns({"command": command})


def _upload(client, headers, data, name="german corpus.txt"):
    return client.post("/api/corpus-upload", headers={**headers, "X-Filename": name.replace(" ", "%20")}, data=data)


def test_upload_registers_managed_entry(isolated):
    client, headers = _client()
    r = _upload(client, headers, CORPUS_A)
    assert r.status_code == 200, r.get_json()
    body = r.get_json()
    assert body["bytes"] == len(CORPUS_A)
    assert body["upload_id"].startswith("upload:up-")
    assert body["filename"] == "german corpus.txt"
    assert body["sha256"] == hashlib.sha256(CORPUS_A).hexdigest()
    udir = server_training.uploads_dir()
    idx = udir / "index.json"
    assert idx.is_file()
    assert stat.S_IMODE(idx.stat().st_mode) == 0o600
    assert stat.S_IMODE(udir.stat().st_mode) == 0o700
    items = json.loads(idx.read_text())["uploads"]
    assert len(items) == 1
    uid = body["upload_id"].split(":", 1)[1]
    assert items[0]["id"] == uid
    assert items[0]["ref"] == body["upload_id"]
    stored = udir / f"{uid}.txt"
    assert stored.read_bytes() == CORPUS_A
    assert stat.S_IMODE(stored.stat().st_mode) == 0o600

    listing = client.get("/api/uploads", headers=headers).get_json()
    assert [u["ref"] for u in listing["uploads"]] == [body["upload_id"]]
    assert client.get("/api/uploads").status_code == 403


def test_files_list_never_leaks_host_paths(isolated):
    client, headers = _client()
    up = _upload(client, headers, CORPUS_A).get_json()["upload_id"]
    for cmd in ("tns files list", "tns corpus list"):
        out = _tns(cmd)
        text = json.dumps(out)
        assert str(server_state.ROOT) not in text
        assert str(isolated) not in text
        assert "/home/" not in text
        refs = [f["ref"] for f in out["files"]]
        assert up in refs
        assert "sample:starter_corpus" in refs
        entry = next(f for f in out["uploads"] if f["ref"] == up)
        assert set(entry) == {"ref", "filename", "bytes", "sha256", "created_at", "active"}
        assert entry["active"] is True
        for f in out["files"]:
            assert "path" not in f and "file" not in f


def test_corpus_use_upload_activates_and_records_run(isolated):
    client, headers = _client()
    up = _upload(client, headers, CORPUS_A).get_json()["upload_id"]
    # Switch to another corpus via sample, then re-activate the upload by ID.
    assert _tns("tns corpus use bundled")["ref"] == "sample:starter_corpus"
    server_state.settings["training"]["corpus"]["source"] = "prepared"
    out = _tns(f"tns corpus use {up}")
    assert out["ok"] is True
    assert out["ref"] == up
    assert out["corpus_source"] == "upload"
    assert out["ready"] is True
    assert out["sha256"] == hashlib.sha256(CORPUS_A).hexdigest()
    assert (isolated / "corpus.txt").read_bytes() == CORPUS_A
    assert server_state.settings["training"]["corpus"]["source"] == "upload"

    pre = _tns("tns preflight")
    corpus = pre["corpus"]
    assert corpus["upload_id"] == up
    assert corpus["ref"] == up
    assert corpus["ready"] is True
    assert corpus["filename"] == "german corpus.txt"
    assert str(isolated) not in json.dumps(corpus)
    assert str(server_state.ROOT) not in json.dumps(corpus)

    rid, rdir, _ = server_training.ensure_active_run(fresh=True)
    server_training.record_run_corpus_ref(rdir)
    meta = json.loads((rdir / "run.json").read_text())
    assert meta["corpus_upload_id"] == up
    assert meta["corpus_sha256"] == hashlib.sha256(CORPUS_A).hexdigest()

    # Bare id works too.
    assert _tns(f"tns corpus use {up.split(':', 1)[1]}")["ref"] == up


def test_run_start_records_upload_id(isolated, monkeypatch):
    client, headers = _client()
    up = _upload(client, headers, CORPUS_B).get_json()["upload_id"]
    _tns(f"tns corpus use {up}")
    # Starting fails later (no worker), but the run directory is created by enqueue only after checks.
    # Exercise the same recording path used by enqueue_training_job.
    rid, rdir, _ = server_training.ensure_active_run()
    server_training.record_run_corpus_ref(rdir)
    assert "record_run_corpus_ref(rdir_active)" in open(server_training.__file__, encoding="utf-8").read()
    meta = json.loads((rdir / "run.json").read_text())
    assert meta["corpus_upload_id"] == up


@pytest.mark.parametrize("bad", [
    "/etc/passwd",
    "../secret.txt",
    "upload:../../etc/passwd",
    "upload:../x",
    "~/corpus.txt",
    "corpus.txt",
    "upload:a/b",
    "sample:../starter_corpus",
])
def test_corpus_use_rejects_paths(isolated, bad):
    with pytest.raises(Exception) as ei:
        _tns(f"tns corpus use '{bad}'")
    msg = str(ei.value)
    assert "tns files list" in msg or "not allowed" in msg or "metacharacter" in msg


def test_corpus_use_unknown_upload(isolated):
    with pytest.raises(ValueError, match="Unknown upload"):
        _tns("tns corpus use upload:up-000000000000")


def test_corpus_use_sample(isolated):
    out = _tns("tns corpus use sample:starter_corpus")
    assert out["ok"] is True and out["ready"] is True
    assert out["ref"] == "sample:starter_corpus"
    assert server_state.settings["training"]["corpus"]["source"] == "bundled"
    out2 = _tns("tns corpus use bundled")
    assert out2["ref"] == "sample:starter_corpus"
    listing = _tns("tns files list")
    assert next(s for s in listing["samples"] if s["ref"] == "sample:starter_corpus")["active"] is True
    pre = _tns("tns preflight")["corpus"]
    assert pre["ref"] == "sample:starter_corpus"
    assert "upload_id" not in pre


def test_files_delete(isolated):
    client, headers = _client()
    up = _upload(client, headers, CORPUS_A).get_json()["upload_id"]
    uid = up.split(":", 1)[1]
    with pytest.raises(ValueError):
        _tns("tns files delete sample:starter_corpus")
    with pytest.raises(ValueError):
        _tns("tns files delete 'upload:../index'")
    with pytest.raises(ValueError,match="selected"):
        _tns(f"tns files delete {up}")
    _tns("tns corpus use bundled")
    out = _tns(f"tns files delete {up}")
    assert out["ok"] is True and out["deleted"] == up
    assert not (server_training.uploads_dir() / f"{uid}.txt").exists()
    items = json.loads((server_training.uploads_dir() / "index.json").read_text())["uploads"]
    assert items == []
    assert all(f["ref"] != up for f in _tns("tns files list")["files"])

    up2 = _upload(client, {**headers}, CORPUS_B).get_json()
    # corpus exists, so replacement needs confirmation
    assert up2.get("error")
    r = client.post("/api/corpus-upload?replace=yes", headers=headers, data=CORPUS_B).get_json()
    uid2 = r["upload_id"].split(":", 1)[1]
    assert client.delete(f"/api/uploads/{uid2}", headers=headers).status_code==409
    _tns("tns corpus use bundled")
    d = client.delete(f"/api/uploads/{uid2}", headers=headers)
    assert d.status_code == 200, d.get_json()
    assert client.delete("/api/uploads/..%2Findex", headers=headers).status_code in (400, 404, 405)


def test_help_topics_and_modes():
    assert agent_mode("tns files list") == "read"
    assert agent_mode("tns corpus list") == "read"
    assert agent_mode("tns corpus use bundled") == "write"
    assert agent_mode("tns files delete upload:up-000000000000") == "write"
    import agent_tns
    assert "tns corpus use" in agent_tns.build_tns_manual("corpus")
    assert "tns files list" in agent_tns.build_tns_manual("files")
    assert "tns files list" in agent_tns.build_tns_manual("")
    assert "tns files list" in config.DEFAULT_AGENT_SYSTEM_PROMPT


def agent_mode(cmd):
    import agent_tns
    return agent_tns.classify_tns_command(cmd)["mode"]
