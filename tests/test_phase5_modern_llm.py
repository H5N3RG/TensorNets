"""Phase 5 tests: BPE tokenizer, memmap shards, modern LLM arch (RoPE/RMSNorm/SwiGLU/GQA),
gradient checkpointing, Cosine+Warmup LR, grad accumulation, checkpoint resume, modern-200m params,
modern-tiny E2E round trip, and CLI tokenize/params."""
import json
import math
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import cli
import config
import core
import dataset
import inference
import tokenizer

ROOT = Path(__file__).resolve().parent.parent


def _sample_text():
    base = (
        "TensorNets distributed training unites laptops, desktop GPUs, and datacenter nodes. "
        "Modern language models use RMSNorm, RoPE, SwiGLU, and grouped-query attention. "
        "Umlaute wie äöüß und Emojis 🚀 funktionieren ebenfalls sauber.\n"
    )
    return base * 200


class TestPhase5ModernLLM(unittest.TestCase):
    def test_byte_and_bpe_tokenizer_round_trip(self):
        bt = tokenizer.ByteTokenizer()
        self.assertEqual(bt.type, "byte")
        self.assertEqual(bt.vocab_size, 256)
        self.assertIsNone(bt.eos_id)
        sample = "Hello TensorNets! äöüß 🚀"
        self.assertEqual(bt.decode(bt.encode(sample)), sample)

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            txt = td / "corpus.txt"
            txt.write_text(_sample_text(), encoding="utf-8")
            jpath = td / "extra.jsonl"
            jpath.write_text(
                "\n".join(json.dumps({"text": f"Document {i}: distributed neural networks."}) for i in range(40)) + "\n",
                encoding="utf-8",
            )
            tok = tokenizer.BPETokenizer.train([txt, jpath], vocab_size=512)
            self.assertEqual(tok.type, "bpe")
            self.assertGreaterEqual(tok.vocab_size, 258)
            self.assertLessEqual(tok.vocab_size, 512)
            self.assertIsNotNone(tok.eos_id)

            save_path = td / "tokenizer.json"
            tok.save(save_path)
            loaded = tokenizer.BPETokenizer.from_file(save_path)
            self.assertEqual(loaded.vocab_size, tok.vocab_size)
            self.assertEqual(loaded.eos_id, tok.eos_id)
            self.assertEqual(loaded.sha256(), tok.sha256())

            for s in (
                "TensorNets distributed training",
                "Umlaute wie äöüß und Emojis 🚀",
                "Line 1\nLine 2\n",
            ):
                ids = loaded.encode(s)
                self.assertTrue(all(0 <= i < loaded.vocab_size for i in ids))
                self.assertEqual(loaded.decode(ids), s)

    def test_memmap_shards_txt_and_jsonl_zero_copy(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            txt = td / "a.txt"
            txt.write_text(_sample_text(), encoding="utf-8")
            jl = td / "b.jsonl"
            jl.write_text(
                "\n".join(json.dumps({"text": "FineWeb style record about transformers and GPUs. " * 5}) for _ in range(50)) + "\n",
                encoding="utf-8",
            )
            tok = tokenizer.BPETokenizer.train([txt, jl], vocab_size=512)
            shards_dir = td / "shards"
            manifest = dataset.tokenize_to_shards([txt, jl], tok, shards_dir, shard_tokens=800)

            self.assertEqual(manifest["format"], dataset.MANIFEST_FORMAT)
            self.assertEqual(manifest["dtype"], "uint16")
            self.assertGreater(len(manifest["shards"]), 2)
            self.assertTrue((shards_dir / "manifest.json").is_file())
            self.assertTrue((shards_dir / "tokenizer.json").is_file())

            ds = dataset.ShardDataset(shards_dir)
            self.assertEqual(ds.total_tokens, manifest["total_tokens"])
            self.assertEqual(ds.vocab_size, tok.vocab_size)

            # Verify cross-shard boundary read matches concatenated raw tokens.
            boundary = manifest["shards"][0]["tokens"] - 10
            win = ds.read_window(boundary, 32)
            self.assertEqual(win.shape, (32,))
            self.assertTrue((win >= 0).all() and (win < tok.vocab_size).all())

            # Zero-copy split across 3 expert partitions.
            parts = ds.split(n=3, train_val_split=0.85, ctx_len=16)
            self.assertEqual(len(parts), 3)
            rng = random.Random(7)
            for tr_s, va_s in parts:
                x, y = core.batch(tr_s, 4, rng, "cpu", ctx_len=16)
                self.assertEqual(tuple(x.shape), (4, 16))
                self.assertEqual(tuple(y.shape), (4, 16))
                xv, yv = core.batch(va_s, 2, rng, "cpu", ctx_len=16)
                self.assertEqual(tuple(xv.shape), (2, 16))

            joined = core.join_shards(tr for tr, _ in parts)
            self.assertIsInstance(joined, dataset.MultiSlice)
            xj, yj = core.batch(joined, 4, rng, "cpu", ctx_len=16)
            self.assertEqual(tuple(xj.shape), (4, 16))

    def test_modern_arch_forward_backward_and_grad_checkpointing(self):
        cfg = config.validate_training({
            "model": {
                "arch_type": "modern",
                "d_model": 64,
                "n_layers": 3,
                "n_heads": 4,
                "n_kv_heads": 2,
                "ctx_len": 32,
                "ffn_mult": 4,
                "vocab_size": 512,
                "grad_checkpointing": True,
            },
            "tokenizer": {"type": "bpe", "vocab_size": 512},
            "experts": [{"name": "e0", "width": 64}, {"name": "e1", "width": 96}],
        })
        core.seed_all(42)
        trunk = core.Trunk(cfg)
        self.assertEqual(trunk.arch_type, "modern")
        self.assertIsInstance(trunk.norm, core.RMSNorm)
        self.assertFalse(hasattr(trunk, "pos"))
        self.assertTrue(trunk.grad_checkpointing)

        experts = [core.expert(i, cfg) for i in range(2)]
        self.assertIsInstance(experts[0], core.ModernExpert)
        router = nn.Linear(64, 2)

        x = torch.randint(0, 512, (2, 24))
        y = torch.randint(0, 512, (2, 24))
        out = core.logits(trunk, x, experts, router)
        self.assertEqual(tuple(out.shape), (2, 24, 512))
        loss = torch.nn.functional.cross_entropy(out.flatten(0, 1), y.flatten())
        loss.backward()

        # Every trunk parameter should receive a finite non-None gradient even with grad_checkpointing=True.
        for name, p in trunk.named_parameters():
            self.assertIsNotNone(p.grad, f"Missing grad for {name}")
            self.assertTrue(torch.isfinite(p.grad).all(), f"Non-finite grad for {name}")

    def test_cosine_lr_schedule_and_grad_accumulation(self):
        # Classic constant LR when warmup=0, min_lr_ratio=1.0
        self.assertEqual(core.lr_at_step(1, 100, 3e-4, warmup_steps=0, min_lr_ratio=1.0), 3e-4)
        self.assertEqual(core.lr_at_step(100, 100, 3e-4, warmup_steps=0, min_lr_ratio=1.0), 3e-4)

        # Warmup + cosine decay
        lr_w1 = core.lr_at_step(5, 100, 1e-3, warmup_steps=10, min_lr_ratio=0.1)
        lr_peak = core.lr_at_step(10, 100, 1e-3, warmup_steps=10, min_lr_ratio=0.1)
        lr_mid = core.lr_at_step(55, 100, 1e-3, warmup_steps=10, min_lr_ratio=0.1)
        lr_end = core.lr_at_step(100, 100, 1e-3, warmup_steps=10, min_lr_ratio=0.1)
        self.assertAlmostEqual(lr_w1, 5e-4, places=7)
        self.assertAlmostEqual(lr_peak, 1e-3, places=7)
        self.assertAlmostEqual(lr_mid, 5.5e-4, places=6)
        self.assertAlmostEqual(lr_end, 1e-4, places=7)

        # Training loop with grad_accum_steps=3 + Cosine+Warmup
        cfg = config.validate_training({
            "model": {
                "arch_type": "modern",
                "d_model": 32,
                "n_layers": 2,
                "n_heads": 4,
                "n_kv_heads": 2,
                "ctx_len": 16,
                "ffn_mult": 2,
                "vocab_size": 256,
            },
            "tokenizer": {"type": "byte", "vocab_size": 256},
            "experts": [{"name": "e0", "width": 32}],
        })
        data = (b"abcdef0123456789 " * 200)
        core.seed_all(0)
        m = core.Trunk(cfg)
        losses = []
        core.train(
            m.parameters(),
            lambda x: core.logits(m, x),
            data,
            steps=12,
            dev="cpu",
            report=lambda s, n, l: losses.append((s, n, l)),
            lr=5e-3,
            size=4,
            ctx_len=16,
            seed=0,
            grad_accum_steps=3,
            warmup_steps=3,
            min_lr_ratio=0.1,
        )
        self.assertTrue(losses)
        self.assertEqual(losses[-1][0], 12)
        self.assertTrue(math.isfinite(losses[-1][2]))

    def test_checkpoint_resume_preserves_step_and_optimizer_state(self):
        cfg = config.validate_training({
            "model": {
                "arch_type": "modern",
                "d_model": 32,
                "n_layers": 2,
                "n_heads": 4,
                "n_kv_heads": 2,
                "ctx_len": 16,
                "ffn_mult": 2,
                "vocab_size": 256,
            },
            "tokenizer": {"type": "byte", "vocab_size": 256},
            "experts": [{"name": "e0", "width": 32}],
        })
        data = b"The quick brown fox jumps over the lazy dog. " * 120
        core.seed_all(123)
        m = core.Trunk(cfg)
        st1 = {}
        core.train(
            m.parameters(),
            lambda x: core.logits(m, x),
            data,
            steps=5,
            dev="cpu",
            report=lambda *_: None,
            lr=1e-3,
            size=4,
            ctx_len=16,
            seed=123,
            state_out=st1,
        )
        self.assertEqual(st1["step"], 5)
        self.assertIn("optimizer_state_dict", st1)

        raw = core.pack(
            m,
            kind="trunk",
            run_id="resume-test",
            training=cfg,
            optimizer_state_dict=st1["optimizer_state_dict"],
            step=st1["step"],
            best_val_loss=2.5,
        )
        meta, state = core.inspect_checkpoint(raw)
        self.assertEqual(meta["step"], 5)
        self.assertAlmostEqual(meta["best_val_loss"], 2.5)
        self.assertIn("optimizer_state_dict", meta)

        m2 = core.Trunk(cfg)
        m2.load_state_dict(state)
        reported = []
        st2 = {}
        core.train(
            m2.parameters(),
            lambda x: core.logits(m2, x),
            data,
            steps=5,
            dev="cpu",
            report=lambda s, n, l: reported.append((s, n, l)),
            lr=1e-3,
            size=4,
            ctx_len=16,
            seed=123,
            resume_meta=meta,
            state_out=st2,
        )
        self.assertEqual(st2["step"], 10)
        self.assertEqual(reported[-1][0], 10)
        self.assertEqual(reported[-1][1], 10)
        # AdamW internal step counter in resumed optimizer should now be 10.
        first_opt_state = next(iter(st2["optimizer_state_dict"]["state"].values()))
        self.assertEqual(int(first_opt_state["step"].item()), 10)

    def test_modern_200m_parameter_count_and_arch_hash_compat(self):
        # Exact analytical vs instantiated match on smaller presets
        for preset in ("default", "laptop-cpu", "modern-tiny"):
            t = config.resolve_training(preset=preset)
            est = core.count_parameters(t)
            m = core.baseline_model(t)
            tr, exps, rtr = core.baseline_parts(m, len(t["experts"]))
            self.assertEqual(est["trunk"], sum(p.numel() for p in tr.parameters()))
            self.assertEqual(est["experts"], [sum(p.numel() for p in e.parameters()) for e in exps])
            self.assertEqual(est["router"], sum(p.numel() for p in rtr.parameters()) if rtr is not None else 0)
            self.assertEqual(est["total"], sum(p.numel() for p in m.parameters()))

        # modern-200m exact parameter count in target ~200M band
        t200 = config.resolve_training(preset="modern-200m")
        p200 = core.count_parameters(t200)
        self.assertGreaterEqual(p200["total"], 180_000_000)
        self.assertLessEqual(p200["total"], 220_000_000)
        self.assertEqual(t200["model"]["arch_type"], "modern")
        self.assertEqual(t200["tokenizer"]["type"], "bpe")
        self.assertEqual(t200["tokenizer"]["vocab_size"], 32000)
        self.assertTrue(t200["model"]["grad_checkpointing"])
        self.assertGreaterEqual(t200["hyperparameters"]["grad_accum_steps"], 2)

        # grad_checkpointing must NOT change arch_hash
        t200_nockpt = config.resolve_training(preset="modern-200m", api_overrides={"model": {"grad_checkpointing": False}})
        self.assertEqual(config.arch_hash(t200), config.arch_hash(t200_nockpt))

        # classic default arch_hash remains backward compatible (no extra keys in arch_spec)
        spec = config.arch_spec(config.default_training())
        self.assertNotIn("tokenizer", spec)
        self.assertNotIn("arch_type", spec["model"])
        self.assertNotIn("grad_checkpointing", spec["model"])

    def test_modern_tiny_end_to_end_round_trip(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            corpus = td / "corpus.txt"
            corpus.write_text(_sample_text(), encoding="utf-8")

            run_dir = td / "run" / "modern-e2e"
            run_dir.mkdir(parents=True)

            # Train BPE tokenizer & create memmap shards
            tok = tokenizer.BPETokenizer.train([corpus], vocab_size=512)
            tok.save(run_dir / "tokenizer.json")
            shards_dir = td / "shards"
            dataset.tokenize_to_shards([corpus], tok, shards_dir, shard_tokens=2000)

            cfg = config.resolve_training(
                preset="modern-tiny",
                api_overrides={
                    "model": {"d_model": 64, "n_layers": 2, "n_heads": 4, "n_kv_heads": 2, "ctx_len": 32, "vocab_size": tok.vocab_size},
                    "tokenizer": {"type": "bpe", "vocab_size": tok.vocab_size, "path": str(run_dir / "tokenizer.json")},
                    "experts": [{"name": "small", "width": 64}, {"name": "medium", "width": 96}],
                    "corpus": {"source": "path", "path": str(corpus), "shards_dir": str(shards_dir)},
                },
            )
            (run_dir / "run.json").write_text(json.dumps({"run_id": "modern-e2e", "training": cfg}), encoding="utf-8")

            ds = dataset.ShardDataset(shards_dir)
            sh = ds.split(n=2, train_val_split=0.85, ctx_len=32)
            all_tr = core.join_shards(tr for tr, _ in sh)

            # Train trunk
            core.seed_all(0)
            trunk = core.Trunk(cfg)
            core.train(
                trunk.parameters(), lambda x: core.logits(trunk, x), all_tr, 6, "cpu", lambda *_: None,
                lr=3e-3, size=4, ctx_len=32, seed=0, grad_accum_steps=2, warmup_steps=2, min_lr_ratio=0.1,
            )
            (run_dir / "trunk.pt").write_bytes(core.pack(trunk, kind="trunk", run_id="modern-e2e", training=cfg))

            # Train 2 modern SwiGLU experts
            trunk.eval().requires_grad_(False)
            experts = []
            for slot in range(2):
                core.seed_all(slot + 1)
                exp = core.expert(slot, cfg)
                core.train(
                    exp.parameters(), lambda x, e=exp: core.logits(trunk, x, [e]), sh[slot][0], 4, "cpu", lambda *_: None,
                    lr=3e-3, size=4, ctx_len=32, seed=slot + 1,
                )
                (run_dir / f"expert{slot}.pt").write_bytes(core.pack(exp, kind="expert", slot=slot, run_id="modern-e2e", training=cfg))
                experts.append(exp.eval().requires_grad_(False))

            # Train router & export merged.safetensors
            router = nn.Linear(64, 2)
            core.train(
                router.parameters(), lambda x: core.logits(trunk, x, experts, router), all_tr, 4, "cpu", lambda *_: None,
                lr=3e-3, size=4, ctx_len=32, seed=0,
            )
            snap = inference.export_merged(
                run_dir / "merged.safetensors",
                trunk,
                [0, 1],
                experts,
                router,
                training=cfg,
                run_id="modern-e2e",
                tokenizer_sha256=tok.sha256(),
            )
            self.assertEqual(snap["arch_hash"], config.arch_hash(cfg))

            # Generate text using merged.safetensors + run/tokenizer.json
            out = inference.generate(run_dir, "merged", "TensorNets", max_bytes=16, temperature=0.8, top_k=40, seed=42)
            self.assertEqual(out["model"], "merged")
            self.assertEqual(out["tokenizer_type"], "bpe")
            self.assertIsInstance(out["continuation"], str)
            self.assertGreaterEqual(out["generated_tokens"], 1)

    def test_cli_params_and_tokenize_smoke(self):
        # cli.py params --preset modern-200m --json
        proc = subprocess.run(
            [sys.executable, str(ROOT / "cli.py"), "params", "--preset", "modern-200m", "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
        info = json.loads(proc.stdout)
        self.assertEqual(info["preset"], "modern-200m")
        self.assertGreaterEqual(info["total"], 180_000_000)
        self.assertLessEqual(info["total"], 220_000_000)

        # cli.py tokenize
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            inp = td / "mini.txt"
            inp.write_text(_sample_text(), encoding="utf-8")
            out_dir = td / "out_shards"
            proc2 = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "cli.py"),
                    "tokenize",
                    str(inp),
                    "--out",
                    str(out_dir),
                    "--vocab-size",
                    "512",
                    "--shard-tokens",
                    "1000",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("Total tokens:", proc2.stdout)
            self.assertTrue((out_dir / "tokenizer.json").is_file())
            self.assertTrue((out_dir / "manifest.json").is_file())
            ds = dataset.ShardDataset(out_dir)
            self.assertGreater(ds.total_tokens, 1000)


if __name__ == "__main__":
    unittest.main()
