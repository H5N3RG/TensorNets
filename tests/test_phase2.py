"""Phase 2 tests: /api/schema, /api/presets, starter corpus, cli.py, setup --preset/--sample-corpus, ui.html sanity."""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import config
import core
import server
import server_state
import server_training

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
BUILTINS = ["default", "laptop-cpu", "desktop-gpu", "datacenter-h200"]


class ApiTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.run_dir = self.root / "run"
        self.run_dir.mkdir()
        self.state_dir = self.root / ".tensornets"
        self.state_dir.mkdir()
        self.presets_dir = self.state_dir / "presets"
        self.headers = {"X-Token": server_state.TOKEN}
        self.patches = [
            mock.patch.object(config, "ROOT", self.root),
            mock.patch.object(config, "STATE", self.state_dir),
            mock.patch.object(config, "CONFIG", self.state_dir / "config.json"),
            mock.patch.object(config, "CONFIG_V1_BAK", self.state_dir / "config.json.v1.bak"),
            mock.patch.object(config, "PRESETS_DIR", self.presets_dir),
            mock.patch.object(server_state, "ROOT", self.root),
            mock.patch.object(server_state, "RUN", self.run_dir),
            mock.patch.object(server_state, "settings", config.defaults()),
            mock.patch.object(server_state, "nodes", {}),
            mock.patch.object(server_state, "jobs", {}),
            mock.patch.object(server_state, "active", {}),
            mock.patch.object(server_state, "curves", {}),
            mock.patch.object(server_state, "worker_errors", {}),
            mock.patch.object(server_state, "active_run_id", None),
            mock.patch.object(server_state, "merge_running", False),
        ]
        for p in self.patches:
            p.start()
        self.client = server.app.test_client()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()


class SchemaAndPresetsApiTest(ApiTestBase):
    def test_schema_describes_fields_bounds_and_groups(self):
        self.assertEqual(self.client.get("/api/schema").status_code, 403)
        r = self.client.get("/api/schema", headers=self.headers)
        self.assertEqual(r.status_code, 200)
        body = r.get_json()
        self.assertEqual(body["schema_version"], 2)
        self.assertEqual({g["id"] for g in body["groups"]}, {"beginner", "advanced"})
        fields = {f["key"]: f for f in body["fields"]}
        for key in (
            "training.preset", "training.model.d_model", "training.model.n_layers", "training.model.n_heads",
            "training.model.ctx_len", "training.experts", "training.hyperparameters.steps.trunk",
            "training.hyperparameters.lr.expert", "training.hyperparameters.batch_size.trunk",
            "training.hyperparameters.grad_clip", "training.hyperparameters.weight_decay",
            "training.hyperparameters.train_val_split", "training.hyperparameters.eval_rounds",
            "training.hyperparameters.seed", "broker.urls",
        ):
            self.assertIn(key, fields)
        for f in body["fields"]:
            for attr in ("key", "type", "label", "help", "group", "default"):
                self.assertIn(attr, f, f)
            self.assertIn(f["group"], ("beginner", "advanced"))
            if f["type"] == "integer" and not f.get("readonly"):
                self.assertIn("min", f)
                if f["key"]=="training.corpus.token_budget":
                    self.assertNotIn("max", f)
                else:
                    self.assertIn("max", f)
        self.assertEqual(fields["training.model.n_layers"]["default"], 4)
        self.assertEqual(fields["training.model.d_model"]["min"], 8)
        self.assertTrue(fields["training.hyperparameters.steps.baseline"]["nullable"])
        self.assertEqual(fields["training.experts"]["type"], "expert_list")
        self.assertEqual(set(BUILTINS) - set(body["presets"]), set())
        self.assertEqual(body["presets"]["laptop-cpu"]["training.model.n_layers"], 2)
        self.assertEqual(body["current"]["training.preset"], "default")
        self.assertEqual(body["arch_hash"], config.arch_hash(config.operator_default_training()))

    def test_presets_list_builtin_and_custom(self):
        self.presets_dir.mkdir()
        (self.presets_dir / "tiny-custom.json").write_text(json.dumps({
            "description": "Tiny custom preset.",
            "training": {"model": {"d_model": 64, "n_layers": 2, "n_heads": 4, "ctx_len": 64},
                          "experts": []},
        }), encoding="utf-8")
        legacy=self.presets_dir/"old-native.json"
        legacy.write_text(json.dumps({"training":config.default_training()}))
        (self.presets_dir / "broken.json").write_text(json.dumps({"training": {"model": {"vocab_size": 99}}}), encoding="utf-8")
        r = self.client.get("/api/presets", headers=self.headers)
        self.assertEqual(r.status_code, 200)
        body = r.get_json()
        by_name = {p["name"]: p for p in body["presets"]}
        self.assertEqual(body["active"], "default")
        for name in BUILTINS:
            self.assertTrue(by_name[name]["builtin"])
            self.assertTrue(by_name[name]["description"])
            self.assertTrue(by_name[name]["summary"]["text"])
        d = by_name["default"]["summary"]
        self.assertEqual((d["d_model"], d["n_layers"], d["experts"], d["expert_widths"]), (256, 4, 0, []))
        c = by_name["tiny-custom"]
        self.assertFalse(c["builtin"])
        self.assertEqual(c["description"], "Tiny custom preset.")
        self.assertEqual(c["summary"]["experts"], 0)
        self.assertNotIn("old-native",by_name)
        self.assertTrue(legacy.is_file())
        self.assertEqual(self.client.post("/api/presets/apply",headers=self.headers,json={"name":"old-native"}).status_code,400)
        self.assertEqual(c["training"]["model"]["d_model"], 64)
        self.assertFalse(by_name["broken"]["valid"])

    def test_apply_preset_updates_training_and_rejects_unknown(self):
        r = self.client.post("/api/presets/apply", headers=self.headers, json={"name": "laptop-cpu"})
        self.assertEqual(r.status_code, 200, r.get_json())
        body = r.get_json()
        self.assertEqual(body["training"]["preset"], "laptop-cpu")
        self.assertEqual(len(body["training"]["experts"]), 0)
        self.assertEqual(body["arch_hash"], config.arch_hash(config.resolve_training(preset="laptop-cpu")))
        self.assertEqual(body["hardware"]["precision"], "fp32")
        saved = json.loads((self.state_dir / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["training"]["preset"], "laptop-cpu")
        self.assertEqual(self.client.get("/api/presets", headers=self.headers).get_json()["active"], "laptop-cpu")

        r = self.client.post("/api/presets/apply", headers=self.headers, json={"preset": "datacenter-h200"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(len(r.get_json()["training"]["experts"]), 0)

        self.assertEqual(self.client.post("/api/presets/apply", headers=self.headers, json={"name": "nope"}).status_code, 400)
        self.assertEqual(self.client.post("/api/presets/apply", headers=self.headers, json={}).status_code, 400)
        self.assertEqual(self.client.get("/api/presets/apply", headers=self.headers).status_code, 405)

    def test_apply_preset_conflict_while_jobs_active(self):
        server_state.jobs["w"] = {"type": "trunk"}
        r = self.client.post("/api/presets/apply", headers=self.headers, json={"name": "laptop-cpu"})
        self.assertEqual(r.status_code, 409)


class StarterCorpusApiTest(ApiTestBase):
    def test_bundled_sample_listed_and_activated(self):
        sample = ROOT / "samples" / "starter_corpus.txt"
        self.assertTrue(sample.is_file())
        self.assertGreaterEqual(sample.stat().st_size, 20_000)
        self.assertLessEqual(sample.stat().st_size, 80_000)
        sample.read_text(encoding="utf-8")

        r = self.client.get("/api/samples", headers=self.headers)
        self.assertEqual(r.status_code, 200)
        body = r.get_json()
        self.assertFalse(body["corpus_ready"])
        ids = {s["id"]: s for s in body["samples"]}
        self.assertIn("starter_corpus", ids)
        self.assertGreaterEqual(ids["starter_corpus"]["bytes"], 20_001)
        self.assertTrue(ids["starter_corpus"]["usable"])

        r = self.client.post("/api/corpus/sample", headers=self.headers, json={})
        self.assertEqual(r.status_code, 200, r.get_json())
        self.assertEqual(r.get_json()["bytes"], sample.stat().st_size)
        self.assertTrue(r.get_json()["corpus_ready"])
        self.assertEqual((self.root / "corpus.txt").read_bytes(), sample.read_bytes())
        st = self.client.get("/api/state", headers=self.headers).get_json()
        self.assertTrue(st["corpus_ready"])
        self.assertEqual(st["training"]["corpus"]["source"], "bundled")

        # Training readiness: corpus splits into shards for the default and laptop architectures.
        for preset in ("default", "laptop-cpu"):
            t = config.resolve_training(preset=preset)
            parts = core.split(sample.read_bytes(), n=max(1,len(t["experts"])),
                               train_val_split=t["hyperparameters"]["train_val_split"], ctx_len=t["model"]["ctx_len"])
            self.assertEqual(len(parts), 1)

        # Existing corpus is protected unless replacement is confirmed.
        r = self.client.post("/api/corpus/sample", headers=self.headers, json={})
        self.assertEqual(r.status_code, 409)
        r = self.client.post("/api/corpus/sample?replace=yes", headers=self.headers, json={})
        self.assertEqual(r.status_code, 200)

        # Unknown or unsafe sample ids are rejected.
        self.assertEqual(self.client.post("/api/corpus/sample?replace=yes", headers=self.headers, json={"id": "../config"}).status_code, 400)
        self.assertEqual(self.client.post("/api/corpus/sample?replace=yes", headers=self.headers, json={"id": "missing"}).status_code, 400)

    def test_sample_activation_blocked_once_weights_exist(self):
        self.assertEqual(self.client.post("/api/corpus/sample", headers=self.headers, json={}).status_code, 200)
        rid, rdir, _ = server_training.ensure_active_run()
        (rdir / "trunk.pt").write_bytes(b"x")
        r = self.client.post("/api/corpus/sample?replace=yes", headers=self.headers, json={})
        self.assertEqual(r.status_code, 409)


class CliTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "checkout"
        self.root.mkdir()
        for name in ("cli.py", "config.py", "corpus_store.py"):
            shutil.copy2(ROOT / name, self.root / name)
        shutil.copytree(ROOT / "samples", self.root / "samples")

    def tearDown(self):
        self.tmp.cleanup()

    def cli(self, *args):
        return subprocess.run([PY, "cli.py", *args], cwd=self.root, capture_output=True, text=True, timeout=60)

    def cfg(self):
        return json.loads((self.root / ".tensornets" / "config.json").read_text(encoding="utf-8"))

    def test_show_set_preset_and_rejections(self):
        self.assertTrue(os.access(ROOT / "cli.py", os.X_OK))
        self.assertTrue((ROOT / "cli.py").read_text(encoding="utf-8").startswith("#!/usr/bin/env python3"))

        r = self.cli("config", "show")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("training.model.n_layers = 4", r.stdout)
        self.assertIn("broker.urls", r.stdout)
        r = self.cli("config", "show", "--json")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(r.stdout)["schema_version"], 2)

        for args, check in (
            (("training.model.n_layers", "6"), lambda c: c["training"]["model"]["n_layers"] == 6),
            (("training.experts", "128,384,896,1024"), lambda c: [e["width"] for e in c["training"]["experts"]] == [128, 384, 896, 1024]),
            (("training.seed", "42"), lambda c: c["training"]["hyperparameters"]["seed"] == 42),
            (("training.hyperparameters.lr.expert", "0.002"), lambda c: c["training"]["hyperparameters"]["lr"]["expert"] == 0.002),
            (("training.hyperparameters.steps.baseline", "null"), lambda c: c["training"]["hyperparameters"]["steps"]["baseline"] is None),
            (("broker.urls", "https://b1.example.org,https://b2.example.org"), lambda c: c["broker"]["urls"] == ["https://b1.example.org", "https://b2.example.org"]),
            (("hardware.device", "cpu"), lambda c: c["hardware"]["device"] == "cpu"),
        ):
            r = self.cli("config", "set", *args)
            self.assertEqual(r.returncode, 0, (args, r.stderr))
            self.assertTrue(check(self.cfg()), (args, self.cfg()))
        self.assertEqual([e["name"] for e in self.cfg()["training"]["experts"]],["expert0","expert1","expert2","expert3"])

        before = self.cfg()
        for args in (
            ("training.model.n_layers", "many"),
            ("training.model.n_layers", "0"),
            ("training.unknown", "1"),
            ("training.model.n_heads", "5"),
            ("training.experts", "128,abc"),
            ("training.experts", ""),
            ("broker.urls", "ftp://bad.example.org"),
            ("hardware.device", "tpu"),
            ("training.hyperparameters.train_val_split", "1.5"),
        ):
            r = self.cli("config", "set", *args)
            self.assertNotEqual(r.returncode, 0, args)
            self.assertIn("Error", r.stderr)
            self.assertEqual(self.cfg(), before, args)

        r = self.cli("config", "preset", "--list")
        self.assertEqual(r.returncode, 0, r.stderr)
        for name in BUILTINS:
            self.assertIn(name, r.stdout)
        r = self.cli("config", "preset", "desktop-gpu")
        self.assertEqual(r.returncode, 0, r.stderr)
        c = self.cfg()
        self.assertEqual(c["training"]["preset"], "desktop-gpu")
        self.assertEqual(c["training"]["model"]["d_model"], 384)
        r = self.cli("config", "set", "training.preset", "laptop-cpu")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.cfg()["training"]["model"]["d_model"], 128)
        r = self.cli("config", "preset", "does-not-exist")
        self.assertNotEqual(r.returncode, 0)
        self.assertEqual(self.cfg()["training"]["preset"], "laptop-cpu")


class SetupPresetTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "setup checkout"
        self.root.mkdir()
        for p in ROOT.iterdir():
            if p.is_file():
                shutil.copy2(p, self.root / p.name)
        shutil.copytree(ROOT / "tensornets", self.root / "tensornets", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copytree(ROOT / "samples", self.root / "samples")
        self.env = {**os.environ, "PYTHON": PY}
        self.env.pop("TN_TOKEN", None)

    def tearDown(self):
        self.tmp.cleanup()

    def run_setup(self, *args):
        return subprocess.run(["bash", "setup.sh", "--no-install", "--init-only", *args], cwd=self.root, env=self.env, capture_output=True, text=True, timeout=120)

    def cfg(self):
        return json.loads((self.root / ".tensornets" / "config.json").read_text(encoding="utf-8"))

    def test_setup_preset_and_sample_corpus(self):
        r = self.run_setup("--host", "127.0.0.1", "--preset", "laptop-cpu")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        c = self.cfg()
        self.assertEqual(c["training"]["preset"], "laptop-cpu")
        self.assertEqual(c["training"]["corpus"]["source"], "bundled")
        # laptop-cpu uses the bundled corpus, so setup installs the starter corpus automatically.
        self.assertEqual((self.root / "corpus.txt").read_bytes(), (ROOT / "samples" / "starter_corpus.txt").read_bytes())

        r = self.run_setup("--preset", "nope")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("Unknown preset", r.stdout + r.stderr)
        self.assertEqual(self.cfg()["training"]["preset"], "laptop-cpu")

        r = self.run_setup("--preset", "default", "--sample-corpus")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(self.cfg()["training"]["preset"], "default")
        self.assertIn("already exists", r.stdout)

    def test_setup_config_sample_corpus_and_existing_corpus_option(self):
        r = subprocess.run([PY, "setup_config.py", "--sample-corpus"], cwd=self.root, env=self.env, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertGreaterEqual((self.root / "corpus.txt").stat().st_size, 20_001)
        (self.root / "corpus.txt").unlink()
        custom = self.root / "mine.txt"
        custom.write_text("custom corpus text " * 2000, encoding="utf-8")
        r = subprocess.run([PY, "setup_config.py", "--corpus", str(custom), "--preset", "desktop-gpu"], cwd=self.root, env=self.env, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual((self.root / "corpus.txt").read_bytes(), custom.read_bytes())
        self.assertEqual(self.cfg()["training"]["preset"], "desktop-gpu")
        r = subprocess.run([PY, "setup_config.py", "--corpus", str(custom), "--sample-corpus"], cwd=self.root, env=self.env, capture_output=True, text=True, timeout=60)
        self.assertNotEqual(r.returncode, 0)


class UiSanityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = (ROOT / "ui.html").read_text(encoding="utf-8")
        cls.js = (ROOT / "assets" / "app.js").read_text(encoding="utf-8")
        cls.css = (ROOT / "assets" / "app.css").read_text(encoding="utf-8")
        cls.combined = cls.html + "\n" + cls.js

    def test_inline_js_syntax(self):
        self.assertIn('<script src="/assets/app.js"></script>', self.html)
        self.assertIn('<link rel="stylesheet" href="/assets/app.css">', self.html)
        node = shutil.which("node")
        if not node:
            self.skipTest("node not available")
        r = subprocess.run([node, "--check", str(ROOT / "assets" / "app.js")], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_phase2_ui_elements_and_no_three_expert_hardcoding(self):
        for needle in (
            'data-page="training"', 'id="page-training"', 'id="training-preset"', 'id="training-recipe"',
            'id="arch-studio-experts"', 'id="arch-add-expert"', 'id="training-saved-hash"', 'id="arch-use"',
            'id="steps-override"', 'id="data-library-list"', 'id="job-list"', 'id="job-detail-card"',
            "/api/schema", "/api/presets", "/api/training", "/api/arch", "/api/data/library", "/api/corpus-upload?store_only=yes",
            "Broker Index", "Stored datasets", "Acquisition jobs", "Preparation recipe", "dataset-workspace",
        ):
            self.assertIn(needle, self.combined, needle)
        for legacy in ('id="page-architecture"', 'id="data-preprocessing-card"', 'id="corpus-builder-card"', 'id="steps-override-workers"', 'id="training-experts"', "/api/presets/apply", "['Small','Medium','Large']", "['trunk','expert0','expert1','expert2']", "0/4 weights", "Slot 2 · Large", "Master servers"):
            self.assertNotIn(legacy, self.combined, legacy)
        markup = re.sub(r"<script[^>]*>.*?</script>", "", self.html, flags=re.S)
        ids = re.findall(r'\sid="([^"]+)"', markup)
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        self.assertEqual(dupes, [])

    def test_panel_served(self):
        client = server.app.test_client()
        r = client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn(b'id="page-training"', r.data)
        r_css = client.get("/assets/app.css")
        self.assertEqual(r_css.status_code, 200)
        self.assertIn("text/css", r_css.content_type)
        r_js = client.get("/assets/app.js")
        self.assertEqual(r_js.status_code, 200)
        self.assertIn("javascript", r_js.content_type)
        self.assertEqual(client.get("/assets/other.txt").status_code, 404)
        self.assertEqual(client.get("/assets/tensornets.svg").status_code, 404)


if __name__ == "__main__":
    unittest.main()
