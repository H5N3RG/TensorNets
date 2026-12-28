"""Auto-trained BPE tokenizer from a Hugging Face stream sample (network-free)."""
import importlib
import json
import os
import sys
from unittest import mock

import pytest

import config
import data_providers
import server
import server_agent
import server_state
import server_training
import tokenizer


SOURCES = [{
    "repo_id": "HuggingFaceFW/fineweb-2",
    "config": "deu_Latn",
    "split": "train",
    "text_field": "text",
    "weight": 1.0,
    "revision": "main",
}]

WORDS = (
    "der die das und ist in den von zu mit sich auf fuer ist im dem nicht ein eine als auch es an werden aus er hat dass sie nach wird bei einer um am sind noch wie einem ueber einen so zum war haben nur oder aber vor zur bis mehr durch man sein wurde sei "
).split()


def _rows(n=400):
    rows = []
    for i in range(n):
        text = " ".join(WORDS[(i * 7 + k) % len(WORDS)] for k in range(40))
        rows.append({"text": f"Dokument {i}: {text}. Das Modell lernt deutsche Sprache aus vielen Beispielen."})
    return rows


def _fake_http(rows_by_repo, calls=None):
    def fake_http_get(url, timeout=15.0):
        from urllib.parse import parse_qs, urlsplit
        q = parse_qs(urlsplit(url).query)
        repo = q["dataset"][0]
        offset = int(q["offset"][0])
        length = int(q["length"][0])
        if calls is not None:
            calls.append(repo)
        rows = rows_by_repo.get(repo, [])[offset:offset + length]
        return {"rows": [{"row_idx": offset + i, "row": r} for i, r in enumerate(rows)]}
    return fake_http_get


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(server_state, "RUN", tmp_path / "run")
    server_state.RUN.mkdir()
    orig_settings = json.loads(json.dumps(server_state.settings))
    orig_active = server_state.active_run_id
    t = config.resolve_training(preset="laptop-cpu")
    t["data_provider"] = "huggingface"
    t["hf_dataset"] = {
        "mode": "distributed", "token_budget": 12_000, "seed": 42, "val_ratio": 0.05,
        "hf_token_env": "HF_TOKEN", "sources": SOURCES,
    }
    t["tokenizer"] = {"type": "bpe", "vocab_size": 300, "path": ""}
    t["model"]["vocab_size"] = 300
    t["model"].update({"d_model": 32, "n_layers": 1, "n_heads": 2, "ctx_len": 16})
    t["corpus"] = {**t["corpus"], "path": str(tmp_path / "missing-corpus.txt")}
    fresh = config.defaults()
    fresh["training"] = config.validate_training(t)
    fresh["workers"] = {"worker-a": {"slot": 0, "enabled": True}}
    with server_state.lock:
        server_state.settings.clear()
        server_state.settings.update(fresh)
        server_state.jobs.clear()
        server_state.active.clear()
        server_state.nodes.clear()
        server_state.worker_errors.clear()
        server_state.nodes["worker-a"] = {"device": "cpu", "seen": 9_999_999_999.0, "protocol": 3}
        server_state.settings["roles"]["coordinator"] = True
    server_state.active_run_id = None
    server_state.merge_running = False
    yield tmp_path
    with server_state.lock:
        server_state.settings.clear()
        server_state.settings.update(orig_settings)
        server_state.jobs.clear()
        server_state.active.clear()
        server_state.nodes.clear()
        server_state.worker_errors.clear()
    server_state.active_run_id = orig_active
    server_state.merge_running = False


@pytest.fixture
def offline_http(monkeypatch):
    calls = []
    fake = _fake_http({"HuggingFaceFW/fineweb-2": _rows()}, calls)
    real = data_providers.sample_hf_manifest_text

    def patched(manifest, *a, **kw):
        kw["backend"] = "http"
        kw["http_get"] = fake
        return real(manifest, *a, **kw)

    monkeypatch.setattr(data_providers, "sample_hf_manifest_text", patched)
    return calls


def test_sample_hf_manifest_text_is_bounded_and_deterministic():
    t = config.resolve_training(preset="laptop-cpu")
    t["data_provider"] = "huggingface"
    t["hf_dataset"] = {"mode":"distributed","sources": SOURCES, "seed": 3}
    manifest = data_providers.build_dataset_manifest(config.validate_training(t), "abc", shard_index=1, shard_count=2)
    fake = _fake_http({"HuggingFaceFW/fineweb-2": _rows(50)})
    a = data_providers.sample_hf_manifest_text(manifest, max_bytes=5000, max_rows=20, backend="http", http_get=fake)
    b = data_providers.sample_hf_manifest_text(manifest, max_bytes=5000, max_rows=20, backend="http", http_get=fake)
    assert a == b
    assert 0 < len(a) <= 20
    assert sum(len(x.encode("utf-8")) for x in a) <= 5000
    c = data_providers.sample_hf_manifest_text(manifest, max_rows=7, backend="http", http_get=fake)
    assert len(c) == 7


def test_preflight_allows_hf_bpe_without_tokenizer_file(isolated):
    pre = server_agent._agent_tool_training_preflight({})
    assert pre["ready"], pre["blockers"]
    assert pre["tokenizer_auto_train"] is True
    assert any("trained automatically" in w for w in pre["warnings"])
    assert not any("tokenizer.json path" in b for b in pre["blockers"])
    # Manifest preview builds without a tokenizer file.
    h = server_training.tokenizer_sha256_for_run(server_state.settings["training"])
    assert h == server_training.AUTO_BPE_PENDING_HASH
    m = data_providers.build_dataset_manifest(server_state.settings["training"], h)
    assert m["provider"] == "huggingface"


def test_preflight_rejects_explicit_missing_tokenizer_path(isolated, tmp_path):
    t = json.loads(json.dumps(server_state.settings["training"]))
    t["tokenizer"]["path"] = str(tmp_path / "does-not-exist.json")
    server_state.settings["training"] = config.validate_training(t)
    pre = server_agent._agent_tool_training_preflight({})
    assert not pre["ready"]
    assert any("tokenizer.path does not exist" in b for b in pre["blockers"])
    assert pre["tokenizer_auto_train"] is False


def test_start_trains_tokenizer_from_hf_sample_and_reuses_it(isolated, offline_http):
    client = server.app.test_client()
    headers = {"X-Token": server_state.TOKEN} if getattr(server_state, "TOKEN", "") else {}
    r = client.post("/api/start", headers=headers, json={"type": "trunk", "node": "worker-a", "steps": 2})
    assert r.status_code == 200, r.get_data(as_text=True)
    rid = server_state.active_run_id
    rdir = server_state.RUN / rid
    tok_path = rdir / "tokenizer.json"
    assert tok_path.is_file()
    tok = tokenizer.BPETokenizer.from_file(tok_path)
    assert tok.vocab_size <= 300
    assert offline_http, "HF sample should have been fetched"

    job = server_state.jobs["worker-a"]
    assert job["artifacts"]["tokenizer"] == f"/api/runs/{rid}/tokenizer"
    assert job["dataset_manifest"]["tokenizer_hash"] == tok.sha256()
    meta = json.loads((rdir / "run.json").read_text(encoding="utf-8"))
    assert meta["tokenizer_file"] == "tokenizer.json"
    assert meta["tokenizer_sha256"] == tok.sha256()

    resp = client.get(f"/api/runs/{rid}/tokenizer", headers=headers)
    assert resp.status_code == 200, resp.get_data(as_text=True)
    assert tokenizer.BPETokenizer.from_json(resp.get_data()).sha256() == tok.sha256()

    # Worker loads the downloaded tokenizer and it matches the manifest hash.
    with mock.patch.object(sys, "argv", ["node.py", "http://127.0.0.1:8700", "--name", "worker-a", "--device", "cpu"]):
        node_mod = importlib.import_module("node")
    loaded = tokenizer.BPETokenizer.from_json(resp.get_data())
    data_providers.verify_manifest_tokenizer(job["dataset_manifest"], loaded)
    assert hasattr(node_mod, "run")

    # Second job in the same run reuses the cached tokenizer without re-sampling.
    with server_state.lock:
        server_state.jobs.clear()
    (rdir / "trunk.pt").write_bytes(b"x")
    before = tok_path.read_bytes()
    n_calls = len(offline_http)
    with mock.patch.object(data_providers, "sample_hf_manifest_text", side_effect=AssertionError("must not re-sample")):
        r2 = client.post("/api/start", headers=headers, json={"type": "expert", "node": "worker-a", "steps": 2})
    assert r2.status_code == 200, r2.get_data(as_text=True)
    assert len(offline_http) == n_calls
    assert tok_path.read_bytes() == before
    job2 = server_state.jobs["worker-a"]
    assert job2["run_id"] == rid
    assert job2["artifacts"]["tokenizer"] == f"/api/runs/{rid}/tokenizer"
    assert job2["dataset_manifest"]["tokenizer_hash"] == tok.sha256()

    pre = server_agent._agent_tool_training_preflight({})
    assert pre["tokenizer_auto_train"] is False


def test_node_uses_run_tokenizer_for_hf_bpe_job(isolated, offline_http):
    client = server.app.test_client()
    headers = {"X-Token": server_state.TOKEN} if getattr(server_state, "TOKEN", "") else {}
    r = client.post("/api/start", headers=headers, json={"type": "trunk", "node": "worker-a", "steps": 1})
    assert r.status_code == 200, r.get_data(as_text=True)
    rid = server_state.active_run_id
    job = dict(server_state.jobs["worker-a"])
    tok_bytes = (server_state.RUN / rid / "tokenizer.json").read_bytes()

    with mock.patch.object(sys, "argv", ["node.py", "http://127.0.0.1:8700", "--name", "worker-a", "--device", "cpu"]):
        node_mod = importlib.import_module("node")

    fetched = []
    uploaded = {}
    fake_rows = _fake_http({"HuggingFaceFW/fineweb-2": _rows()})

    def fake_call(path, body=None):
        if path.endswith("/tokenizer"):
            fetched.append(path)
            return tok_bytes
        if path == "/api/progress":
            return b"{}"
        if "/upload" in path:
            uploaded["bytes"] = body
            return b"{}"
        if "/corpus" in path:
            raise AssertionError("no corpus download for HF jobs")
        return b"{}"

    orig = data_providers.HFManifestStreamer
    seen_vocab = []

    def patched(manifest, tok, **kw):
        seen_vocab.append(tok.vocab_size)
        kw["backend"] = "http"
        kw["http_get"] = fake_rows
        return orig(manifest, tok, **kw)

    fake_args = mock.MagicMock()
    fake_args.name = "worker-a"
    fake_args.device = "cpu"
    fake_args.precision = "fp32"
    with (
        mock.patch.object(config, "ROOT", isolated),
        mock.patch.object(node_mod, "call", side_effect=fake_call),
        mock.patch.object(node_mod, "a", fake_args, create=True),
        mock.patch.object(data_providers, "HFManifestStreamer", side_effect=patched),
    ):
        node_mod.run(job)
    assert fetched == [f"/api/runs/{rid}/tokenizer"]
    assert seen_vocab and seen_vocab[0] > 256
    assert uploaded.get("bytes")


def test_merge_and_eval_prepare_hf_bpe_tokenizer(isolated, offline_http):
    rid, rdir, t = server_training.ensure_active_run(fresh=True)
    assert not (rdir / "tokenizer.json").exists()
    tok = server_training.prepare_run_tokenizer(t, rdir)
    assert (rdir / "tokenizer.json").is_file()
    loaded = tokenizer.load_tokenizer(t, run_dir=rdir)
    assert loaded.sha256() == tok.sha256()
