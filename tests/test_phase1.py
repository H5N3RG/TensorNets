"""Phase 1 tests: config v2 migration, presets, arch_hash, N-expert round trips, mismatch rejection, run/<run_id>/ and Flask API."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.nn as nn
from safetensors.torch import save_file

import config
import core
import inference
import server
import server_state
import server_training


def tiny_training(n_experts=2, d_model=32, n_layers=2, n_heads=4, ctx_len=16, seed=7):
    return config.validate_training({
        "preset": "custom",
        "model": {
            "d_model": d_model,
            "n_layers": n_layers,
            "n_heads": n_heads,
            "ctx_len": ctx_len,
            "ffn_mult": 2,
            "vocab_size": 256,
        },
        "experts": [{"name": f"e{i}", "width": 16 * (i + 1)} for i in range(n_experts)],
        "hyperparameters": {
            "steps": {"trunk": 2, "expert": 2, "baseline": None, "router": 2},
            "lr": {"trunk": 1e-3, "expert": 1e-3, "baseline": 1e-3, "router": 3e-3},
            "batch_size": {"trunk": 2, "expert": 2, "baseline": 2, "router": 2},
            "grad_clip": 1.0,
            "weight_decay": 0.01,
            "train_val_split": 0.8,
            "eval_rounds": 2,
            "eval_batch_size": 2,
            "seed": seed,
        },
        "corpus": {"source": "upload", "path": "corpus.txt", "min_bytes": 1000, "max_bytes": 5_000_000},
    })


class ConfigV2Test(unittest.TestCase):
    def test_v1_migration_and_backup(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / ".tensornets"
            state.mkdir()
            cfg_path = state / "config.json"
            bak_path = state / "config.json.v1.bak"
            v1 = {
                "bind_host": "10.0.0.5",
                "port": 8799,
                "advertise_host": "node5.local",
                "wan_ip": "198.51.100.7",
                "masterservers": ["https://broker1.example.org", "https://broker2.example.org"],
                "masterserver_index": 1,
                "roles": {"coordinator": True, "worker": False, "target": "remote", "device": "cpu"},
                "remote_address": "10.0.0.1:8700",
                "workers": {"w1": {"slot": 2, "enabled": True}},
            }
            cfg_path.write_text(json.dumps(v1), encoding="utf-8")
            with mock.patch.object(config, "STATE", state), \
                 mock.patch.object(config, "CONFIG", cfg_path), \
                 mock.patch.object(config, "CONFIG_V1_BAK", bak_path):
                loaded = config.load()
                self.assertEqual(loaded["schema_version"], 2)
                self.assertEqual(loaded["network"]["bind_host"], "10.0.0.5")
                self.assertEqual(loaded["network"]["port"], 8799)
                self.assertEqual(loaded["network"]["advertise_host"], "node5.local")
                self.assertEqual(loaded["network"]["wan_ip"], "198.51.100.7")
                self.assertEqual(loaded["broker"]["urls"], v1["masterservers"])
                self.assertEqual(loaded["broker"]["active_index"], 1)
                self.assertEqual(loaded["roles"]["worker_target"], "remote")
                self.assertFalse(loaded["roles"]["broker"])
                self.assertEqual(loaded["hardware"]["device"], "cpu")
                self.assertEqual(loaded["workers"]["w1"]["slot"], 2)
                self.assertEqual(loaded["training"]["preset"], "default")
                self.assertEqual(loaded["training"]["model"]["d_model"], 256)
                self.assertEqual(len(loaded["training"]["experts"]), 3)

                config.save(loaded)
                self.assertTrue(bak_path.is_file())
                self.assertEqual(json.loads(bak_path.read_text(encoding="utf-8")), v1)
                on_disk = json.loads(cfg_path.read_text(encoding="utf-8"))
                self.assertEqual(on_disk["schema_version"], 2)

    def test_presets_resolution_and_validation(self):
        for name in ("default", "laptop-cpu", "desktop-gpu", "datacenter-h200"):
            t = config.resolve_training(preset=name)
            self.assertEqual(t["preset"], name)
            self.assertEqual(t["model"]["vocab_size"], 256)
            self.assertEqual(t["model"]["d_model"] % t["model"]["n_heads"], 0)

        # Resolution order: preset < cli < api
        t = config.resolve_training(
            preset="laptop-cpu",
            cli_overrides={"model": {"n_layers": 3}, "hyperparameters": {"seed": 11}},
            api_overrides={"hyperparameters": {"seed": 99}},
        )
        self.assertEqual(t["model"]["d_model"], 128)
        self.assertEqual(t["model"]["n_layers"], 3)
        self.assertEqual(t["hyperparameters"]["seed"], 99)

        # Custom preset from .tensornets/presets/
        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp) / "presets"
            pdir.mkdir()
            (pdir / "tiny-custom.json").write_text(
                json.dumps({"training": {"model": {"d_model": 64, "n_layers": 2, "n_heads": 4, "ctx_len": 64}}}),
                encoding="utf-8",
            )
            with mock.patch.object(config, "PRESETS_DIR", pdir):
                self.assertIn("tiny-custom", config.list_presets())
                ct = config.resolve_training(preset="tiny-custom")
                self.assertEqual(ct["model"]["d_model"], 64)

        # Invalid configs rejected
        with self.assertRaises(ValueError):
            config.validate_training({"model": {"d_model": 30, "n_heads": 4}})
        with self.assertRaises(ValueError):
            config.validate_training({"model": {"vocab_size": 512}})
        self.assertEqual(config.validate_training({"experts": []})["experts"], [])
        with self.assertRaises(ValueError):
            config.validate_training({"hyperparameters": {"train_val_split": 1.0}})
        with self.assertRaises(ValueError):
            config.validate_training({"corpus": {"min_bytes": 5000, "max_bytes": 1000}})

    def test_arch_hash_stability_and_change_detection(self):
        a = tiny_training(n_experts=3, d_model=32, seed=1)
        b = copy.deepcopy(a)
        b["hyperparameters"]["seed"] = 42
        b["hyperparameters"]["steps"]["trunk"] = 999
        b["hyperparameters"]["lr"]["expert"] = 0.005
        self.assertEqual(config.arch_hash(a), config.arch_hash(b))

        c = copy.deepcopy(a)
        c["model"]["n_layers"] = 3
        self.assertNotEqual(config.arch_hash(a), config.arch_hash(c))

        d = copy.deepcopy(a)
        d["experts"].append({"name": "extra", "width": 64})
        self.assertNotEqual(config.arch_hash(a), config.arch_hash(d))


class DynamicExpertsRoundTripTest(unittest.TestCase):
    def _run_roundtrip(self, n_experts):
        torch.set_num_threads(2)
        t = tiny_training(n_experts=n_experts, d_model=32, n_layers=2, n_heads=4, ctx_len=16, seed=13)
        corpus = (b"TensorNets trains distributed mixture-of-experts models cleanly. " * 60)
        sh = core.split(corpus, n=n_experts, train_val_split=t["hyperparameters"]["train_val_split"], ctx_len=t["model"]["ctx_len"])
        self.assertEqual(len(sh), n_experts)
        all_train = b"".join(x for x, _ in sh)

        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp) / "20261225T160000Z-testrun"
            rdir.mkdir()
            (rdir / "run.json").write_text(json.dumps({
                "run_id": rdir.name,
                "arch_hash": config.arch_hash(t),
                "training": t,
                "corpus_sha256": "deadbeef",
            }), encoding="utf-8")

            # Train trunk
            core.seed_all(t["hyperparameters"]["seed"])
            trunk = core.Trunk(t)
            core.train(
                trunk.parameters(), lambda x: core.logits(trunk, x), all_train, 2, "cpu",
                lambda *_: None, lr=1e-3, size=2, ctx_len=16, seed=13,
            )
            (rdir / "trunk.pt").write_bytes(core.pack(trunk, kind="trunk", run_id=rdir.name, training=t))

            # Train N experts
            experts = []
            for i in range(n_experts):
                core.seed_all(13 + i + 1)
                e = core.expert(i, t)
                core.train(
                    e.parameters(), lambda x, e=e: core.logits(trunk, x, [e]), sh[i][0], 2, "cpu",
                    lambda *_: None, lr=1e-3, size=2, ctx_len=16, seed=13 + i + 1,
                )
                (rdir / f"expert{i}.pt").write_bytes(core.pack(e, kind="expert", slot=i, run_id=rdir.name, training=t))
                experts.append(e.eval())

            # Train baseline
            core.seed_all(13)
            base = core.baseline_model(t)
            tr_m, exps, rtr = core.baseline_parts(base, n_experts)
            core.train(
                base.parameters(), lambda x: core.logits(tr_m, x, exps, rtr), all_train, 2, "cpu",
                lambda *_: None, lr=1e-3, size=2, ctx_len=16, seed=13,
            )
            (rdir / "baseline.pt").write_bytes(core.pack(base, kind="baseline", run_id=rdir.name, training=t))

            # Export merged (router only if n_experts > 1)
            router = nn.Linear(t["model"]["d_model"], n_experts).eval() if n_experts > 1 else None
            slots = list(range(n_experts))
            snap_info = inference.export_merged(
                rdir / "merged.safetensors", trunk.eval(), slots, experts, router,
                training=t, run_id=rdir.name, corpus_sha256="deadbeef",
            )
            self.assertEqual(snap_info["arch_hash"], config.arch_hash(t))

            # Verify exact logits & metadata reload
            lt, le, lr_mod, lslots, ltrain, lmeta = inference.load_merged_with_meta(rdir / "merged.safetensors", expected_training=t)
            self.assertEqual(lslots, slots)
            self.assertEqual(lmeta["run_id"], rdir.name)
            self.assertEqual(config.arch_hash(ltrain), config.arch_hash(t))
            x = torch.tensor([[65, 66, 67, 68]])
            torch.testing.assert_close(core.logits(lt, x, le, lr_mod), core.logits(trunk, x, experts, router), rtol=0, atol=0)

            # Verify dynamic available variants & inference generation
            avail_ids = [m["id"] for m in inference.available(rdir)]
            self.assertEqual(avail_ids, ["merged", "trunk", *(f"expert{i}" for i in range(n_experts)), "baseline"])
            for variant in ("merged", "trunk", f"expert{n_experts - 1}", "baseline"):
                out = inference.generate(rdir, variant, "Tensor", max_bytes=4, temperature=0)
                self.assertEqual(out["generated_bytes"], 4)
                self.assertEqual(out["context_bytes"], 16)

    def test_n1_n2_n4_roundtrips(self):
        for n in (1, 2, 4):
            with self.subTest(n_experts=n):
                self._run_roundtrip(n)

    def test_seeded_training_is_reproducible(self):
        t = tiny_training(n_experts=2, d_model=16, n_layers=1, n_heads=2, ctx_len=16, seed=123)
        data = b"reproducible bytes for deterministic training! " * 30
        losses = []
        for _ in range(2):
            core.seed_all(123)
            m = core.Trunk(t)
            run_losses = []
            core.train(m.parameters(), lambda x: core.logits(m, x), data, 3, "cpu", lambda s, n, l: run_losses.append(l), lr=1e-3, size=2, ctx_len=16, seed=123)
            losses.append(run_losses)
        self.assertEqual(losses[0], losses[1])


class MismatchAndLegacyTest(unittest.TestCase):
    def test_checkpoint_and_safetensors_mismatch_rejection(self):
        cfg_a = tiny_training(n_experts=2, d_model=32, n_layers=2, n_heads=4, ctx_len=16)
        cfg_b = tiny_training(n_experts=4, d_model=64, n_layers=3, n_heads=4, ctx_len=16)

        trunk_a = core.Trunk(cfg_a)
        raw_a = core.pack(trunk_a, kind="trunk", run_id="run-a", training=cfg_a)
        with self.assertRaises(ValueError) as ctx:
            core.unpack(core.Trunk(cfg_b), raw_a, expected_training=cfg_b, label="trunk.pt")
        msg = str(ctx.exception)
        self.assertIn("d_model=32", msg)
        self.assertIn("d_model=64", msg)
        self.assertIn(config.arch_hash(cfg_a)[:12], msg)
        self.assertIn(config.arch_hash(cfg_b)[:12], msg)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "merged.safetensors"
            inference.export_merged(p, trunk_a.eval(), [0], [core.expert(0, cfg_a).eval()], None, training=cfg_a, run_id="run-a")
            with self.assertRaises(ValueError) as sctx:
                inference.load_merged(p, expected_training=cfg_b)
            smsg = str(sctx.exception)
            self.assertIn("d_model=32", smsg)
            self.assertIn("d_model=64", smsg)

    def test_legacy_flat_pt_and_v1_safetensors(self):
        default_t = config.default_training()
        other_t = tiny_training(n_experts=2, d_model=32)
        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp)
            trunk = core.Trunk().eval()
            exp0 = core.expert(0).eval()
            # Legacy raw state dict (no envelope)
            (rdir / "trunk.pt").write_bytes(core.pack(trunk))
            (rdir / "expert0.pt").write_bytes(core.pack(exp0))

            # Legacy tensornets-nursery-v1 safetensors
            tensors = {f"trunk.{k}": v.detach().cpu().contiguous() for k, v in trunk.state_dict().items()}
            tensors.update({f"experts.0.{k}": v.detach().cpu().contiguous() for k, v in exp0.state_dict().items()})
            save_file(tensors, str(rdir / "merged.safetensors"), metadata={
                "format": inference.LEGACY_FORMAT,
                "architecture": json.dumps(inference.ARCH, sort_keys=True),
                "expert_slots": json.dumps([0]),
                "router": json.dumps(False),
                "created_unix": "0",
            })

            self.assertEqual([m["id"] for m in inference.available(rdir)], ["merged", "trunk", "expert0"])
            out = inference.generate(rdir, "merged", "Hello", max_bytes=3, temperature=0)
            self.assertEqual(out["generated_bytes"], 3)
            self.assertEqual(out["context_bytes"], 256)

            # Reject legacy checkpoint when active run uses non-default architecture
            with self.assertRaises(ValueError) as ctx:
                core.unpack(core.Trunk(other_t), (rdir / "trunk.pt").read_bytes(), expected_training=other_t, label="trunk.pt")
            self.assertIn("legacy checkpoint", str(ctx.exception))
            self.assertIn("d_model=256", str(ctx.exception))
            self.assertIn("d_model=32", str(ctx.exception))


class CoordinatorApiSmokeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.run_dir = self.root / "run"
        self.run_dir.mkdir()
        self.state_dir = self.root / ".tensornets"
        self.state_dir.mkdir()
        self.headers = {"X-Token": server_state.TOKEN}

        self.patches = [
            mock.patch.object(config, "ROOT", self.root),
            mock.patch.object(config, "STATE", self.state_dir),
            mock.patch.object(config, "CONFIG", self.state_dir / "config.json"),
            mock.patch.object(config, "CONFIG_V1_BAK", self.state_dir / "config.json.v1.bak"),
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

    def test_training_api_dynamic_slots_runs_and_upload_validation(self):
        # 1. GET /api/training
        r = self.client.get("/api/training", headers=self.headers)
        self.assertEqual(r.status_code, 200)
        body = r.get_json()
        self.assertEqual(body["training"]["preset"], "default")
        self.assertIn("laptop-cpu", body["presets"])

        # 2. Invalid training update -> 400
        r = self.client.post("/api/training", headers=self.headers, json={"model": {"d_model": 30, "n_heads": 4}})
        self.assertEqual(r.status_code, 400)

        # 3. Update to 4-expert tiny config
        t4 = tiny_training(n_experts=4, d_model=32, n_layers=2, n_heads=4, ctx_len=16)
        r = self.client.post("/api/training", headers=self.headers, json={"training": t4})
        self.assertEqual(r.status_code, 200, r.get_json())
        self.assertEqual(r.get_json()["arch_hash"], config.arch_hash(t4))

        # 4. Upload corpus and register protocol-3 worker
        corpus = b"distributed training test corpus! " * 200
        r = self.client.post("/api/corpus-upload", headers=self.headers, data=corpus)
        self.assertEqual(r.status_code, 200, r.get_json())

        r = self.client.post("/api/poll", headers=self.headers, json={"name": "w-p3", "device": "cpu", "protocol": 3})
        self.assertEqual(r.status_code, 200)
        # Dynamic slot 3 accepted for 4 experts, slot 4 rejected
        self.assertEqual(self.client.post("/api/worker", headers=self.headers, json={"name": "w-p3", "slot": 3, "enabled": True}).status_code, 200)
        self.assertEqual(self.client.post("/api/worker", headers=self.headers, json={"name": "w-p3", "slot": 4, "enabled": True}).status_code, 400)

        # Protocol-2 worker rejected on non-default architecture
        self.client.post("/api/poll", headers=self.headers, json={"name": "w-p2", "slot": 0, "device": "cpu", "protocol": 2})
        r = self.client.post("/api/start", headers=self.headers, json={"type": "trunk", "node": "w-p2", "steps": 1})
        self.assertEqual(r.status_code, 409)

        # 5. Start trunk on w-p3 -> creates run/<run_id>/run.json and delivers full spec in /api/poll
        r = self.client.post("/api/start", headers=self.headers, json={"type": "trunk", "node": "w-p3", "steps": 2})
        self.assertEqual(r.status_code, 200, r.get_json())
        poll = self.client.post("/api/poll", headers=self.headers, json={"name": "w-p3", "device": "cpu", "protocol": 3}).get_json()
        job = poll["job"]
        self.assertIsNotNone(job)
        rid = job["run_id"]
        self.assertEqual(job["arch_hash"], config.arch_hash(t4))
        self.assertEqual(len(job["training"]["experts"]), 4)
        self.assertTrue((self.run_dir / rid / "run.json").is_file())
        self.assertEqual(job["artifacts"]["upload"], f"/api/runs/{rid}/upload?name=trunk")

        # 6. Upload mismatched checkpoint -> 400; matching checkpoint -> 200
        wrong_t = tiny_training(n_experts=2, d_model=16, n_layers=1, n_heads=2, ctx_len=16)
        bad_raw = core.pack(core.Trunk(wrong_t), kind="trunk", run_id=rid, training=wrong_t)
        r = self.client.post(job["artifacts"]["upload"], headers=self.headers, data=bad_raw)
        self.assertEqual(r.status_code, 400)
        self.assertIn("d_model=16", r.get_json()["error"])

        good_raw = core.pack(core.Trunk(t4), kind="trunk", run_id=rid, training=t4)
        r = self.client.post(job["artifacts"]["upload"], headers=self.headers, data=good_raw)
        self.assertEqual(r.status_code, 200, r.get_json())
        self.assertTrue((self.run_dir / rid / "trunk.pt").is_file())

        # Complete trunk job, then upload expert3 via run-scoped endpoint
        self.client.post("/api/job-done", headers=self.headers, json={"name": "w-p3"})
        exp3_raw = core.pack(core.expert(3, t4), kind="expert", slot=3, run_id=rid, training=t4)
        r = self.client.post(f"/api/runs/{rid}/upload?name=expert3", headers=self.headers, data=exp3_raw)
        self.assertEqual(r.status_code, 200, r.get_json())
        self.assertTrue((self.run_dir / rid / "expert3.pt").is_file())

        # 7. Switching to the new dense preset clears the slot, but the
        # enabled worker remains available and old checkpoints stay intact.
        r = self.client.post("/api/training", headers=self.headers, json={"preset": "laptop-cpu"})
        self.assertEqual(r.status_code, 200, r.get_json())
        self.assertIsNone(r.get_json()["active_run_id"])
        st = self.client.get("/api/state", headers=self.headers).get_json()
        self.assertIsNone(st["nodes"]["w-p3"]["slot"])
        self.assertTrue(st["nodes"]["w-p3"]["enabled"])
        self.assertEqual(st["training"]["experts"], [])
        self.assertTrue((self.run_dir / rid / "expert3.pt").is_file())

    def test_legacy_run_detection(self):
        # Put a legacy flat trunk.pt in run/
        (self.run_dir / "trunk.pt").write_bytes(core.pack(core.Trunk()))
        assert server_training.detect_initial_run() is None
        # A saved legacy configuration still detects the old flat run.
        server_state.settings["training"]=config.default_training()
        server_training.detect_initial_run()
        st = self.client.get("/api/state", headers=self.headers).get_json()
        self.assertEqual(st["run_id"], "legacy")
        self.assertIn("trunk", st["files"])
        self.assertTrue(any(r["run_id"] == "legacy" and r["legacy"] for r in st["runs"]))


if __name__ == "__main__":
    unittest.main()
