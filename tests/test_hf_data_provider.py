"""Unit and integration tests for the modular Hugging Face Data Provider and independent worker streaming."""
import io
import json
import importlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import config
import core
import data_providers
import server
import server_agent
import server_state
import server_training
import tokenizer


def _sample_hf_training(sources=None, *, token_budget=20_000, mode="distributed", seed=42, val_ratio=0.05):
    t = config.resolve_training(preset="laptop-cpu")
    t["data_provider"] = "huggingface"
    t["hf_dataset"] = {
        "mode": mode,
        "token_budget": token_budget,
        "seed": seed,
        "val_ratio": val_ratio,
        "hf_token_env": "HF_TOKEN",
        "sources": sources if sources is not None else [
            {
                "repo_id": "HuggingFaceFW/fineweb-edu",
                "config": "sample-10BT",
                "split": "train",
                "text_field": "text",
                "weight": 3.0,
                "revision": "main",
            },
            {
                "repo_id": "HuggingFaceFW/fineweb-2",
                "config": "deu_Latn",
                "split": "train",
                "text_field": "text",
                "weight": 1.0,
                "revision": "main",
            },
        ],
    }
    return config.validate_training(t)


def _make_fake_http_rows(rows_by_repo):
    """Build a fake http_get callable simulating HF Datasets Server /rows."""
    def fake_http_get(url, timeout=15.0):
        from urllib.parse import parse_qs, urlsplit
        q = parse_qs(urlsplit(url).query)
        repo = q["dataset"][0]
        offset = int(q["offset"][0])
        length = int(q["length"][0])
        all_rows = rows_by_repo.get(repo, [])
        slice_rows = all_rows[offset:offset + length]
        return {
            "rows": [
                {"row_idx": offset + i, "row": r}
                for i, r in enumerate(slice_rows)
            ]
        }
    return fake_http_get


class TestHFManifestAndValidation(unittest.TestCase):
    def test_manifest_determinism_and_secret_safety(self):
        tok = tokenizer.ByteTokenizer()
        t = _sample_hf_training()
        with mock.patch.dict(os.environ, {"HF_TOKEN": "hf_super_secret_do_not_leak_123"}):
            m0 = data_providers.build_dataset_manifest(t, tok.sha256(), shard_index=0, shard_count=2)
            m1 = data_providers.build_dataset_manifest(t, tok.sha256(), shard_index=1, shard_count=2)
            m0_again = data_providers.build_dataset_manifest(t, tok.sha256(), shard_index=0, shard_count=2)

        self.assertEqual(m0["manifest_id"], m1["manifest_id"])
        self.assertEqual(m0, m0_again)
        self.assertEqual(m0["shard_index"], 0)
        self.assertEqual(m1["shard_index"], 1)
        self.assertAlmostEqual(sum(s["weight"] for s in m0["sources"]), 1.0, places=5)

        raw_json = json.dumps(m0)
        self.assertNotIn("hf_super_secret", raw_json)
        self.assertNotIn("hf_token_env", m0)
        self.assertNotIn("corpus", m0)
        self.assertEqual(
            set(m0.keys()),
            {
                "schema_version",
                "manifest_id",
                "provider",
                "mode",
                "seed",
                "token_budget",
                "val_ratio",
                "tokenizer_hash",
                "shard_index",
                "shard_count",
                "sources",
            },
        )

    def test_raw_hf_token_rejected_in_config(self):
        with self.assertRaises(ValueError):
            data_providers.validate_hf_dataset({"hf_token_env": "hf_abcdef123456"})

    def test_tokenizer_hash_mismatch_rejected(self):
        tok = tokenizer.ByteTokenizer()
        t = _sample_hf_training()
        manifest = data_providers.build_dataset_manifest(t, "0" * 64, shard_index=0, shard_count=1)
        with self.assertRaises(ValueError):
            data_providers.verify_manifest_tokenizer(manifest, tok)
        with self.assertRaises(ValueError):
            data_providers.HFManifestStreamer(manifest, tok, backend="http")

    def test_estimate_token_budget(self):
        rec = data_providers.estimate_token_budget(4_000_000, tokens_per_param=20)
        self.assertEqual(rec["recommended_tokens"], 80_000_000)
        self.assertEqual(rec["estimated_uint32_bytes"], 320_000_000)


class TestHFManifestStreamer(unittest.TestCase):
    def test_disjoint_deterministic_sharding_http_backend(self):
        tok = tokenizer.ByteTokenizer()
        rows_by_repo = {
            "HuggingFaceFW/fineweb-edu": [
                {"text": f"EDU_SAMPLE_{i:04d} " + ("alpha beta gamma " * 8)} for i in range(60)
            ],
        }
        t = _sample_hf_training(
            sources=[{
                "repo_id": "HuggingFaceFW/fineweb-edu",
                "config": "sample-10BT",
                "split": "train",
                "text_field": "text",
                "weight": 1.0,
                "revision": "main",
            }],
            token_budget=50_000,
        )
        m0 = data_providers.build_dataset_manifest(t, tok.sha256(), shard_index=0, shard_count=2)
        m1 = data_providers.build_dataset_manifest(t, tok.sha256(), shard_index=1, shard_count=2)
        fake_http = _make_fake_http_rows(rows_by_repo)

        s0_a = data_providers.HFManifestStreamer(m0, tok, page_size=5, backend="http", http_get=fake_http)
        s0_b = data_providers.HFManifestStreamer(m0, tok, page_size=5, backend="http", http_get=fake_http)
        s1 = data_providers.HFManifestStreamer(m1, tok, page_size=5, backend="http", http_get=fake_http)

        ids0_a = [(src, idx) for src, idx, _, _ in s0_a.iter_samples()]
        ids0_b = [(src, idx) for src, idx, _, _ in s0_b.iter_samples()]
        ids1 = [(src, idx) for src, idx, _, _ in s1.iter_samples()]

        self.assertEqual(ids0_a, ids0_b)
        self.assertTrue(len(ids0_a) > 0 and len(ids1) > 0)
        self.assertTrue(set(ids0_a).isdisjoint(set(ids1)))
        self.assertEqual(len(ids0_a) + len(ids1), 60)

    def test_disjoint_deterministic_sharding_datasets_backend(self):
        tok = tokenizer.ByteTokenizer()
        fake_rows = [{"text": f"DS_ROW_{i:04d} " + ("hello world " * 6)} for i in range(40)]

        def fake_load_dataset(repo_id, **kwargs):
            self.assertTrue(kwargs.get("streaming"))
            return iter(fake_rows)

        t = _sample_hf_training(
            sources=[{
                "repo_id": "HuggingFaceFW/fineweb-edu",
                "config": "sample-10BT",
                "split": "train",
                "text_field": "text",
                "weight": 1.0,
                "revision": "main",
            }],
        )
        m0 = data_providers.build_dataset_manifest(t, tok.sha256(), shard_index=0, shard_count=2)
        m1 = data_providers.build_dataset_manifest(t, tok.sha256(), shard_index=1, shard_count=2)

        s0 = data_providers.HFManifestStreamer(m0, tok, backend="datasets", load_dataset_fn=fake_load_dataset)
        s1 = data_providers.HFManifestStreamer(m1, tok, backend="datasets", load_dataset_fn=fake_load_dataset)

        rows0 = {idx for _, idx, _, _ in s0.iter_samples()}
        rows1 = {idx for _, idx, _, _ in s1.iter_samples()}
        self.assertEqual(rows0, set(range(0, 40, 2)))
        self.assertEqual(rows1, set(range(1, 40, 2)))
        self.assertTrue(rows0.isdisjoint(rows1))

    def test_weighted_mixer_token_budget_and_disjoint_train_val_and_cache(self):
        tok = tokenizer.ByteTokenizer()
        rows_by_repo = {
            "HuggingFaceFW/fineweb-edu": [
                {"text": f"EN_{i:04d} " + ("english educational text " * 5)} for i in range(200)
            ],
            "HuggingFaceFW/fineweb-2": [
                {"text": f"DE_{i:04d} " + ("deutscher lehrtext beispiel " * 5)} for i in range(200)
            ],
        }
        t = _sample_hf_training(
            sources=[
                {"repo_id": "HuggingFaceFW/fineweb-edu", "config": "sample-10BT", "split": "train", "text_field": "text", "weight": 8.0, "revision": "main"},
                {"repo_id": "HuggingFaceFW/fineweb-2", "config": "deu_Latn", "split": "train", "text_field": "text", "weight": 2.0, "revision": "main"},
            ],
            token_budget=16_000,
            val_ratio=0.1,
        )
        m = data_providers.build_dataset_manifest(t, tok.sha256(), shard_index=0, shard_count=2)
        fake_http = _make_fake_http_rows(rows_by_repo)

        # Verify proportions & disjoint train/val sample IDs
        s_check = data_providers.HFManifestStreamer(m, tok, page_size=20, backend="http", http_get=fake_http)
        counts = {0: 0, 1: 0}
        train_keys, val_keys = set(), set()
        for src_idx, row_idx, split_name, _ in s_check.iter_samples():
            counts[src_idx] += 1
            (val_keys if split_name == "val" else train_keys).add((src_idx, row_idx))
            if counts[0] + counts[1] >= 100:
                break
        self.assertGreater(counts[0], counts[1] * 2)  # 80/20 weighted mix
        self.assertTrue(train_keys.isdisjoint(val_keys))

        # Verify worker token budget cap & uint32 cache reuse
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "hf_cache"
            s_mat = data_providers.HFManifestStreamer(
                m, tok, cache_dir=cache_dir, page_size=20, backend="http", http_get=fake_http
            )
            tr, va = s_mat.materialize_tokens(ctx_len=32)
            # Worker budget is 16000 // 2 = 8000 tokens
            self.assertEqual(tr.size + va.size, 8000)
            self.assertGreater(tr.size, 33)
            self.assertGreater(va.size, 33)

            # Second streamer pointing to same cache_dir should NOT hit HTTP at all
            def fail_http(_url, timeout=15.0):
                raise AssertionError("Expected cache hit without HTTP call")

            s_cached = data_providers.HFManifestStreamer(
                m, tok, cache_dir=cache_dir, page_size=20, backend="http", http_get=fail_http
            )
            tr2, va2 = s_cached.materialize_tokens(ctx_len=32)
            self.assertTrue((tr == tr2).all())
            self.assertTrue((va == va2).all())


class TestHFRoutesAndZeroBottleneckDispatch(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_root = Path(self._tmp.name)
        self._orig_root = server_state.ROOT
        self._orig_run = server_state.RUN
        self._orig_cfg_root = config.ROOT
        self._orig_settings = json.loads(json.dumps(server_state.settings))
        self._orig_nodes = dict(server_state.nodes)
        self._orig_jobs = dict(server_state.jobs)
        self._orig_active = dict(server_state.active)
        self._orig_run_id = server_state.active_run_id
        self._orig_token = server_state.TOKEN

        server_state.ROOT = self.tmp_root
        server_state.RUN = self.tmp_root / "run"
        server_state.RUN.mkdir(parents=True, exist_ok=True)
        config.ROOT = self.tmp_root
        server_state.TOKEN = "test-secret-token"
        server_state.nodes.clear()
        server_state.jobs.clear()
        server_state.active.clear()
        server_state.active_run_id = None
        server_state.merge_running = False
        self.client = server.app.test_client()
        self.headers = {"X-Token": server_state.TOKEN}

    def tearDown(self):
        server_state.ROOT = self._orig_root
        server_state.RUN = self._orig_run
        config.ROOT = self._orig_cfg_root
        server_state.settings = self._orig_settings
        server_state.nodes.clear()
        server_state.nodes.update(self._orig_nodes)
        server_state.jobs.clear()
        server_state.jobs.update(self._orig_jobs)
        server_state.active.clear()
        server_state.active.update(self._orig_active)
        server_state.active_run_id = self._orig_run_id
        server_state.TOKEN = self._orig_token
        self._tmp.cleanup()

    def test_hf_routes_auth_presets_search_info_manifest_and_errors(self):
        # Unauthenticated rejected
        r0 = self.client.get("/api/data/hf/presets")
        self.assertEqual(r0.status_code, 403)

        # Presets + token budget recommendation
        r1 = self.client.get("/api/data/hf/presets", headers=self.headers)
        self.assertEqual(r1.status_code, 200)
        body1 = r1.get_json()
        self.assertGreaterEqual(len(body1["presets"]), 6)
        self.assertGreater(body1["token_budget_recommendation"]["recommended_tokens"], 0)

        # Search success (mocked)
        fake_search = [{"repo_id": "HuggingFaceFW/fineweb-edu", "downloads": 99999, "likes": 120, "license": "ODC-By", "gated": False, "tags": [], "description": "Edu text"}]
        with mock.patch.object(data_providers, "search_hf_datasets", return_value=fake_search):
            r2 = self.client.get("/api/data/hf/search?q=fineweb", headers=self.headers)
            self.assertEqual(r2.status_code, 200)
            self.assertTrue(r2.get_json()["reachable"])
            self.assertEqual(r2.get_json()["results"][0]["repo_id"], "HuggingFaceFW/fineweb-edu")

        # Search unreachable -> clean 502 JSON
        with mock.patch.object(data_providers, "search_hf_datasets", side_effect=data_providers.HFHubError("offline")):
            r3 = self.client.get("/api/data/hf/search?q=fineweb", headers=self.headers)
            self.assertEqual(r3.status_code, 502)
            self.assertFalse(r3.get_json()["reachable"])

        # Info success & bad repo_id
        fake_info = {"repo_id": "bigcode/the-stack-v2", "license": "Various", "gated": True, "downloads": 100, "likes": 5, "description": "Code", "configs": ["default"], "splits": [{"config": "default", "split": "train"}], "splits_error": None, "suggested_config": "default", "suggested_split": "train", "suggested_text_field": "content"}
        with mock.patch.object(data_providers, "inspect_hf_dataset", return_value=fake_info):
            r4 = self.client.get("/api/data/hf/info?repo_id=bigcode/the-stack-v2", headers=self.headers)
            self.assertEqual(r4.status_code, 200)
            self.assertTrue(r4.get_json()["gated"])

        # Manifest preview with gated warning when HF_TOKEN unset
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("HF_TOKEN", None)
            r5 = self.client.post(
                "/api/data/hf/manifest",
                headers=self.headers,
                json={
                    "hf_dataset": {
                        "mode": "distributed",
                        "token_budget": 10_000_000,
                        "seed": 7,
                        "val_ratio": 0.05,
                        "hf_token_env": "HF_TOKEN",
                        "sources": [{"repo_id": "bigcode/the-stack-v2", "config": "default", "split": "train", "text_field": "content", "weight": 1.0}],
                    }
                },
            )
            self.assertEqual(r5.status_code, 200)
            b5 = r5.get_json()
            self.assertIn("manifest_id", b5["manifest"])
            self.assertIn("HF_TOKEN", b5["gated_warning"])
            self.assertEqual(b5["estimated_uint32_bytes"], 40_000_000)

    def test_preflight_and_zero_bottleneck_dispatch_and_worker_train_step(self):
        # Configure HF provider without any local corpus.txt
        t = _sample_hf_training(
            sources=[{
                "repo_id": "HuggingFaceFW/fineweb-edu",
                "config": "sample-10BT",
                "split": "train",
                "text_field": "text",
                "weight": 1.0,
                "revision": "main",
            }],
            token_budget=12_000,
        )
        t["model"]["d_model"] = 32
        t["model"]["n_layers"] = 1
        t["model"]["n_heads"] = 2
        t["model"]["ctx_len"] = 16
        t["hyperparameters"]["batch_size"]["trunk"] = 2
        t["hyperparameters"]["steps"]["trunk"] = 2
        server_state.settings["training"] = config.validate_training(t)
        server_state.settings["workers"] = {"worker-a": {"slot": 0, "enabled": True}}
        server_state.nodes["worker-a"] = {"device": "cpu", "seen": 9_999_999_999.0, "protocol": 3}

        # Preflight reports ready even though no local corpus.txt exists
        self.assertFalse(server_training.corpus_path(t).exists())
        self.assertTrue(server_training.corpus_ready(t))
        pre = server_agent._agent_tool_training_preflight({})
        self.assertTrue(pre["ready"], msg=f"Unexpected blockers: {pre['blockers']}")
        self.assertEqual(pre["corpus"]["kind"], "huggingface")

        # Coordinator /api/start dispatches compact manifest with NO corpus artifact URL
        r_start = self.client.post(
            "/api/start",
            headers=self.headers,
            json={"type": "trunk", "node": "worker-a", "steps": 2},
        )
        self.assertEqual(r_start.status_code, 200, msg=r_start.get_data(as_text=True))
        job = server_state.jobs["worker-a"]
        self.assertIn("dataset_manifest", job)
        self.assertNotIn("corpus", job["artifacts"])
        self.assertEqual(job["dataset_manifest"]["provider"], "huggingface")
        self.assertEqual(job["dataset_manifest"]["shard_index"], 0)

        # Execute real worker training step in node.run(job) consuming mocked HF stream
        rows_by_repo = {
            "HuggingFaceFW/fineweb-edu": [
                {"text": f"TRAIN_DOC_{i:03d} " + ("the quick brown fox jumps over the lazy dog " * 6)}
                for i in range(60)
            ]
        }
        fake_http = _make_fake_http_rows(rows_by_repo)
        uploaded = {}
        progress_steps = []

        def fake_call(path, body=None):
            if "/corpus" in path:
                raise AssertionError("Worker must NOT request /api/corpus when using HF dataset_manifest!")
            if path == "/api/progress":
                progress_steps.append(body)
                return b"{}"
            if "/upload" in path:
                uploaded["path"] = path
                uploaded["bytes"] = body
                return b"{}"
            return b"{}"

        orig_streamer = data_providers.HFManifestStreamer

        def patched_streamer(manifest, tok, **kwargs):
            kwargs["backend"] = "http"
            kwargs["http_get"] = fake_http
            kwargs["page_size"] = 10
            return orig_streamer(manifest, tok, **kwargs)

        with mock.patch.object(sys, "argv", ["node.py", "http://127.0.0.1:8700", "--name", "worker-a", "--device", "cpu"]), mock.patch.dict(os.environ, {"TN_TOKEN": server_state.TOKEN}):
            node_mod = importlib.import_module("node")
        fake_args = mock.MagicMock()
        fake_args.name = "worker-a"
        fake_args.device = "cpu"
        fake_args.precision = "fp32"
        with (
            mock.patch.object(node_mod, "call", side_effect=fake_call),
            mock.patch.object(node_mod, "a", fake_args, create=True),
            mock.patch.object(data_providers, "HFManifestStreamer", side_effect=patched_streamer),
        ):
            node_mod.run(job)

        self.assertGreaterEqual(len(progress_steps), 1)
        self.assertIn("bytes", uploaded)
        self.assertGreater(len(uploaded["bytes"]), 100)

    def test_ui_and_assets_load_cleanly(self):
        # Reset ROOT to real repo root for asset serving test
        server_state.ROOT = self._orig_root
        for path in ("/", "/assets/app.js", "/assets/app.css"):
            resp = self.client.get(path)
            self.assertEqual(resp.status_code, 200, msg=f"Failed to load {path}")
        html = self.client.get("/").get_data(as_text=True)
        self.assertIn("data-panel-hf", html)
        self.assertIn("hf-mix-bar", html)


if __name__ == "__main__":
    unittest.main()
