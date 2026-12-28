"""Registry v2: verified acquisition, stable disjoint shards, filters, and training."""
import hashlib
import io
import json
import urllib.error
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

import config
import core
import data_providers as dp
import dataset_registry as reg
import tokenizer


def make_tile(index, rows=80):
    raw = "".join(json.dumps({"text": f"document {index}-{j}: " + "The quick brown fox. " * 8,
                              "license": "cc0" if j % 3 else "restricted", "language": "en"})
                  + "\n" for j in range(rows)).encode()
    return {"url": f"https://raw.githubusercontent.com/test/demo/main/tile-{index}.jsonl",
            "sha256": hashlib.sha256(raw).hexdigest(),
            "size_bytes": len(raw), "license": "mixed", "language": "en", "format": "jsonl",
            "document_id": f"tile-{index}"}, raw


class Opener:
    def __init__(self, content, retry=False):
        self.content = content
        self.retry = retry
        self.calls = []
    def open(self, request, timeout):
        self.calls.append(request.full_url)
        assert not request.has_header("Authorization")
        if self.retry:
            self.retry = False
            raise urllib.error.HTTPError(request.full_url, 429, "rate", {"Retry-After": "2"}, None)
        return io.BytesIO(self.content[request.full_url])


def setup_mix():
    pairs = [make_tile(i) for i in range(4)]
    source = {"provider": "bulk", "repo_id": "test/bulk", "weight": 1,
              "tiles": [tile for tile, _ in pairs], "filters": {"license": ["cc0"]}}
    t = config.default_training()
    t["data_provider"] = "huggingface"
    t["hf_dataset"] = {"sources": [source], "token_budget": 8000, "seed": 12, "val_ratio": 0.1}
    return config.validate_training(t), pairs


def test_bulk_download_verified_cache_retry_and_fail_closed(tmp_path):
    tile, raw = make_tile(0)
    opener = Opener({tile["url"]: raw}, retry=True)
    waits = []
    p = reg.fetch_tile(tile, tmp_path, opener=opener, sleep=waits.append)
    assert p.read_bytes() == raw
    assert waits == [2]
    assert reg.fetch_tile(tile, tmp_path, opener=opener) == p
    assert len(opener.calls) == 2
    p.write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        reg.fetch_tile(tile, tmp_path, opener=Opener({tile["url"]: b"x" * len(raw)}))
    assert p.read_bytes() == b"bad"
    with pytest.raises(ValueError):
        reg.fetch_tile({**tile, "url": "https://127.0.0.1/private"}, tmp_path, opener=opener)
    with pytest.raises(ValueError):
        reg.validate_tile({**tile,"url":"https://user:pass@raw.githubusercontent.com/test"})
    assert reg.retry_delay({"Retry-After": "300"}, 0) is None


def test_registry_manifest_filter_cache_provenance_and_train(tmp_path):
    t, pairs = setup_mix()
    tok = tokenizer.ByteTokenizer()
    content = {tile["url"]: raw for tile, raw in pairs}
    opener = Opener(content)
    raw_cache = tmp_path / "raw"
    token_cache = tmp_path / "tokens"
    reports = []
    for idx in range(2):
        m = dp.build_dataset_manifest(t, tok.sha256(), idx, 2)
        assert m["provider"] == "registry" and m["schema_version"] == 2
        if idx:
            assert m["manifest_id"] == previous["manifest_id"]
        previous = m
        streamer = dp.HFManifestStreamer(m, tok, backend="http", cache_dir=token_cache,
                                        bulk_cache_dir=raw_cache, bulk_opener=opener)
        tr, va = streamer.materialize_tokens(ctx_len=16)
        assert len(tr) == 3600 and len(va) == 400
        assert tr.dtype == np.uint32
        directory = next(token_cache.glob(f"*_s{idx}of2*"))
        rows = [json.loads(x) for x in (directory / "provenance.jsonl").read_text().splitlines()]
        assert {r["license"] for r in rows} == {"cc0"}
        assert {int(r["document_id"].split("-")[-1]) % 2 for r in rows} == {idx}
        assert sum(r["tokens"] for r in rows) == 4000
        assert {r["split"] for r in rows} == {"train", "val"}
        reports.append(rows)
        call_count = len(opener.calls)
        tr2, va2 = streamer.materialize_tokens(ctx_len=16)
        assert np.array_equal(tr, tr2) and np.array_equal(va, va2)
        assert len(opener.calls) == call_count
        # Exercise the real Torch training entry point on memory-mapped data.
        t["model"].update(d_model=32, n_layers=1, n_heads=2, ctx_len=16)
        model = core.Trunk(t)
        losses = []
        core.train(model.parameters(), lambda x: core.logits(model, x), tr, 2, "cpu",
                   lambda s,n,l: losses.append(l), size=2, ctx_len=16, seed=3)
        assert len(losses) and np.isfinite(losses[-1])
    assert {r["tile_sha256"] for r in reports[0]}.isdisjoint({r["tile_sha256"] for r in reports[1]})


def test_hf_v2_backend_consistent_license_filters_and_pinned_revision():
    t = config.default_training()
    t["hf_dataset"] = {"mode":"distributed","sources": [{"provider": "huggingface", "repo_id": "test/hf",
        "filters": {"license": ["cc0"], "language": ["en"]}}]}
    rows = [{"text": str(i), "license": "cc0" if i % 2 else "restricted", "language": "en"} for i in range(430)]
    def fake_http(url, timeout):
        from urllib.parse import parse_qs, urlsplit
        q = parse_qs(urlsplit(url).query)
        start, length = int(q["offset"][0]), int(q["length"][0])
        return {"rows": [{"row_idx": start+i, "row": r} for i,r in enumerate(rows[start:start+length])]}
    tok = tokenizer.ByteTokenizer()
    m = dp.build_dataset_manifest(t, tok.sha256(), 1, 2)
    a = dp.HFManifestStreamer(m, tok, backend="http", http_get=fake_http)
    b = dp.HFManifestStreamer(m, tok, backend="datasets", load_dataset_fn=lambda *a, **k: iter(rows))
    assert list(a.iter_samples()) == list(b.iter_samples())
    assert len(list(a.iter_samples())) == 100
    m["sources"][0]["revision"] = "abc123"
    with pytest.raises(dp.HFHubError, match="Pinned"):
        list(dp.HFManifestStreamer(m, tok, backend="http", http_get=fake_http).iter_samples())


def test_retry_after_hf_json_and_permanent_failure():
    req_url = "https://datasets-server.huggingface.co/rows?test=1"
    error = urllib.error.HTTPError(req_url, 429, "slow", {"Retry-After": "2"}, None)
    with patch("urllib.request.urlopen", side_effect=[error, io.BytesIO(b'{"rows":[]}')]) as call, patch("data_providers.time.sleep") as sleep:
        assert dp._http_get_json(req_url) == {"rows": []}
        assert call.call_count == 2
        sleep.assert_called_once_with(2)
    with patch("urllib.request.urlopen", side_effect=urllib.error.HTTPError(req_url, 403, "denied", {}, None)) as call:
        with pytest.raises(dp.HFHubError, match="403"):
            dp._http_get_json(req_url)
        assert call.call_count == 1
