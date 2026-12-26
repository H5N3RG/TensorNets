"""Run lifecycle, corpus/shards, merge, loss curves, and upload handling for TensorNets server."""
import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import config
import core
import data_providers
import dataset
import inference
import server_state
import tokenizer


def corpus_path(training=None):
    t = training or server_state.settings["training"]
    rel = t["corpus"]["path"]
    p = Path(rel)
    return p if p.is_absolute() else server_state.ROOT / p


def shards_dir_path(training=None):
    t = training or server_state.settings["training"]
    rel = (t.get("corpus") or {}).get("shards_dir") or ""
    if not rel:
        return None
    p = Path(rel)
    return p if p.is_absolute() else server_state.ROOT / p


def is_hf_provider(training=None):
    t = training or server_state.settings["training"]
    return (t.get("data_provider") or "local") == "huggingface"


def tokenizer_sha256_for_run(training=None, *, run_dir=None):
    t = training or server_state.settings["training"]
    tok_type = (t.get("tokenizer") or {}).get("type", "byte")
    if tok_type == "bpe":
        rdir = run_dir or active_run_dir()
        if rdir is not None and (rdir / tokenizer.TOKENIZER_FILENAME).is_file():
            return tokenizer.BPETokenizer.from_file(rdir / tokenizer.TOKENIZER_FILENAME).sha256()
        found = tokenizer.resolve_tokenizer_path(t)
        if found is not None:
            return tokenizer.BPETokenizer.from_file(found).sha256()
        cp = corpus_path(t)
        if rdir is not None and cp.is_file():
            return tokenizer.ensure_run_tokenizer(t, rdir, corpus_path=cp).sha256()
        raise FileNotFoundError(
            "BPE tokenizer requires a tokenizer.json path when using Hugging Face data without a local corpus."
        )
    return tokenizer.ByteTokenizer().sha256()


def corpus_sha256(training=None):
    t = training or server_state.settings["training"]
    if is_hf_provider(t):
        hf = t.get("hf_dataset") or {}
        if not hf.get("sources"):
            return ""
        try:
            tok_hash = tokenizer_sha256_for_run(t)
        except Exception:
            tok_hash = tokenizer.ByteTokenizer().sha256()
        manifest = data_providers.build_dataset_manifest(t, tok_hash, shard_index=0, shard_count=max(1, len(t["experts"])))
        return manifest["manifest_id"]
    sdir = shards_dir_path(t)
    if sdir is not None and (sdir / dataset.MANIFEST_NAME).is_file():
        return hashlib.sha256((sdir / dataset.MANIFEST_NAME).read_bytes()).hexdigest()
    p = corpus_path(t)
    if not p.is_file():
        return ""
    return hashlib.sha256(p.read_bytes()).hexdigest()


def corpus_ready(training=None):
    t = training or server_state.settings["training"]
    if is_hf_provider(t):
        hf = t.get("hf_dataset") or {}
        return bool(hf.get("sources"))
    sdir = shards_dir_path(t)
    if sdir is not None and (sdir / dataset.MANIFEST_NAME).is_file():
        return True
    p = corpus_path(t)
    min_b = t["corpus"]["min_bytes"]
    return p.is_file() and p.stat().st_size >= min_b


def has_legacy_files():
    return any(server_state.RUN.glob("*.pt")) or (server_state.RUN / "merged.safetensors").is_file()


def valid_run_id(value):
    if not isinstance(value, str) or value in (".", "..") or not server_state._RUN_ID_RE.match(value):
        raise ValueError("Invalid run_id")
    return value


def run_dir_for(run_id):
    if run_id == "legacy":
        return server_state.RUN
    valid_run_id(run_id)
    return server_state.RUN / run_id


def load_run_meta(run_id):
    if run_id == "legacy":
        t = config.default_training()
        return {
            "run_id": "legacy",
            "arch_hash": server_state.DEFAULT_ARCH_HASH,
            "training": t,
            "corpus_sha256": "",
            "created_at": "",
        }
    rdir = run_dir_for(run_id)
    meta_file = rdir / "run.json"
    if not meta_file.is_file():
        raise ValueError(f"Unknown run: {run_id}")
    data = json.loads(meta_file.read_text(encoding="utf-8"))
    data["training"] = config.validate_training(data["training"])
    data["arch_hash"] = config.arch_hash(data["training"])
    return data


def list_runs():
    runs = []
    if server_state.RUN.is_dir():
        for d in sorted(server_state.RUN.iterdir(), key=lambda p: p.name, reverse=True):
            if d.is_dir() and (d / "run.json").is_file():
                try:
                    meta = load_run_meta(d.name)
                    runs.append({
                        "run_id": d.name,
                        "arch_hash": meta["arch_hash"],
                        "created_at": meta.get("created_at", ""),
                        "legacy": False,
                    })
                except Exception:
                    pass
    if has_legacy_files():
        runs.append({
            "run_id": "legacy",
            "arch_hash": server_state.DEFAULT_ARCH_HASH,
            "created_at": "",
            "legacy": True,
        })
    return runs


def detect_initial_run():
    want_hash = config.arch_hash(server_state.settings["training"])
    for r in list_runs():
        if r["arch_hash"] == want_hash:
            server_state.active_run_id = r["run_id"]
            return server_state.active_run_id
    server_state.active_run_id = None
    return None


def active_run_dir():
    if server_state.active_run_id is None:
        return None
    return run_dir_for(server_state.active_run_id)


def run_has_artifacts(run_dir) -> bool:
    """True if run_dir already holds training output (checkpoints, merged model, or metrics)."""
    if run_dir is None:
        return False
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        return False
    try:
        if any(run_dir.glob("*.pt")):
            return True
        if (run_dir / "merged.safetensors").is_file():
            return True
        metrics = run_dir / server_state.METRICS_FILE
        if metrics.is_file() and metrics.stat().st_size > 0:
            return True
    except OSError:
        return False
    return False


def _create_fresh_run(training, ah):
    ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    base_id = f"{ts}-{ah[:8]}"
    run_id = base_id
    suffix = 2
    while (server_state.RUN / run_id).exists():
        run_id = f"{base_id}-{suffix}"
        suffix += 1
    rdir = server_state.RUN / run_id
    rdir.mkdir(parents=True, exist_ok=False)
    meta = {
        "run_id": run_id,
        "arch_hash": ah,
        "training": training,
        "corpus_sha256": corpus_sha256(),
        "created_at": ts,
    }
    (rdir / "run.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    server_state.active_run_id = run_id
    server_state.result.clear()
    server_state.event("Coordinator", f"Created run {run_id} ({config.arch_summary(training)})")
    return run_id, rdir, training


def ensure_active_run(*, fresh=False, resume_run_id=None):
    """Return (run_id, run_dir, training) for the active config, creating run/<run_id>/ if needed.

    fresh=True always creates a brand-new run directory.
    resume_run_id explicitly reactivates an existing run whose arch_hash matches the current config.
    """
    training = config.validate_training(server_state.settings["training"])
    ah = config.arch_hash(training)
    if resume_run_id is not None and str(resume_run_id).strip():
        rid = str(resume_run_id).strip()
        valid_run_id(rid)
        try:
            meta = load_run_meta(rid)
        except ValueError:
            raise ValueError(f"Cannot resume unknown run: {rid}")
        except Exception:
            raise ValueError(f"Cannot resume run {rid}: unreadable run metadata")
        if meta["arch_hash"] != ah:
            raise ValueError(
                f"Cannot resume run {rid}: arch_hash {meta['arch_hash'][:12]} does not match the current architecture {ah[:12]}"
            )
        rdir = run_dir_for(rid)
        if rid != "legacy":
            rdir.mkdir(parents=True, exist_ok=True)
        server_state.active_run_id = rid
        return rid, rdir, meta["training"]
    if fresh:
        return _create_fresh_run(training, ah)
    if server_state.active_run_id is not None:
        try:
            meta = load_run_meta(server_state.active_run_id)
            if meta["arch_hash"] == ah:
                rdir = run_dir_for(server_state.active_run_id)
                rdir.mkdir(parents=True, exist_ok=True)
                return server_state.active_run_id, rdir, meta["training"]
        except ValueError:
            pass
    return _create_fresh_run(training, ah)


def allowed_upload_names(training):
    n_experts = len(training["experts"])
    return {"trunk", "baseline", *(f"expert{i}" for i in range(n_experts))}


def num_experts():
    return len(server_state.settings["training"]["experts"])


def shards(training=None, *, run_dir=None):
    t = training or server_state.settings["training"]
    n = len(t["experts"])
    hp = t["hyperparameters"]
    if is_hf_provider(t):
        rdir = run_dir or active_run_dir()
        tok = tokenizer.load_tokenizer(t, run_dir=rdir)
        tok_hash = tok.sha256()
        cache_dir = (rdir / "hf_cache") if rdir is not None else None
        out = []
        for idx in range(n):
            manifest = data_providers.build_dataset_manifest(t, tok_hash, shard_index=idx, shard_count=n)
            streamer = data_providers.HFManifestStreamer(
                manifest,
                tok,
                cache_dir=cache_dir,
                hf_token_env=(t.get("hf_dataset") or {}).get("hf_token_env", "HF_TOKEN"),
            )
            out.append(streamer.materialize_tokens(ctx_len=t["model"]["ctx_len"]))
        return out
    sdir = shards_dir_path(t)
    if sdir is not None and (sdir / dataset.MANIFEST_NAME).is_file():
        ds = dataset.ShardDataset(sdir)
        return ds.split(n=n, train_val_split=hp["train_val_split"], ctx_len=t["model"]["ctx_len"])
    raw = corpus_path(t).read_bytes()
    if (t.get("tokenizer") or {}).get("type", "byte") == "bpe":
        rdir = run_dir or active_run_dir()
        if rdir is not None:
            tok = tokenizer.ensure_run_tokenizer(t, rdir, corpus_path=corpus_path(t))
        else:
            found = tokenizer.resolve_tokenizer_path(t)
            tok = tokenizer.BPETokenizer.from_file(found) if found else tokenizer.BPETokenizer.train([corpus_path(t)], vocab_size=t["tokenizer"]["vocab_size"])
        data = np.asarray(tok.encode(raw), dtype=np.int64)
    else:
        data = raw
    return core.split(
        data,
        n=n,
        train_val_split=hp["train_val_split"],
        ctx_len=t["model"]["ctx_len"],
    )


def merge_device():
    """Resolve hardware.merge_device for merge/evaluation, falling back to cpu with a log note."""
    with server_state.lock:
        want = (server_state.settings.get("hardware") or {}).get("merge_device", "auto")
        precision = (server_state.settings.get("hardware") or {}).get("precision", "auto")
    dev = core.resolve_device_or_cpu(want, log=lambda m: server_state.event("Merge", m, "WARN"), purpose=f"Merge device {want!r}")
    return dev, precision


def merge(run_id):
    try:
        server_state.result.clear()
        mdev, mprec = merge_device()
        mprec_resolved, mnote = core.resolve_precision(mprec, mdev)
        server_state.event("Merge", f"Merge and evaluation on {mdev} ({core.backend_of(mdev)}), precision {mprec_resolved}" + (f" ({mnote})" if mnote else ""))
        server_state.result["device"] = mdev
        server_state.result["status"] = "Evaluating experts …"
        server_state.event("Merge", "Evaluating experts against the trunk")
        meta = load_run_meta(run_id)
        training = meta["training"]
        rdir = run_dir_for(run_id)
        n_experts = len(training["experts"])
        d_model = training["model"]["d_model"]
        ctx_len = training["model"]["ctx_len"]
        hp = training["hyperparameters"]
        eval_rounds = hp["eval_rounds"]
        eval_bs = hp["eval_batch_size"]
        seed = hp["seed"]

        sh = shards(training, run_dir=rdir)
        run_tok = tokenizer.ensure_run_tokenizer(training, rdir, corpus_path=corpus_path(training) if corpus_path(training).is_file() else None)
        trunk = core.unpack(
            core.Trunk(training),
            (rdir / "trunk.pt").read_bytes(),
            expected_training=training,
            label="trunk.pt",
        ).eval().to(mdev)
        trunk.requires_grad_(False)

        good, good_slots, gate = [], [], []
        for i in range(n_experts):
            f = rdir / f"expert{i}.pt"
            if not f.exists():
                continue
            e = core.unpack(
                core.expert(i, training),
                f.read_bytes(),
                expected_training=training,
                label=f"expert{i}.pt",
            ).eval().requires_grad_(False).to(mdev)
            a = core.evaluate(lambda x: core.logits(trunk, x), sh[i][1], mdev, n=eval_rounds, batch_size=eval_bs, ctx_len=ctx_len, seed=seed)
            b = core.evaluate(lambda x: core.logits(trunk, x, [e]), sh[i][1], mdev, n=eval_rounds, batch_size=eval_bs, ctx_len=ctx_len, seed=seed)
            # Keep legacy response keys for compatibility with existing panels.
            gate.append({"slot": i, "ohne": a, "mit": b, "ok": b < a})
            server_state.event("Merge", f"Expert {i}: Loss {a:.4f} → {b:.4f}; {'accepted' if b < a else 'rejected'}")
            if b < a:
                good.append(e)
                good_slots.append(i)
        server_state.result["gate"] = gate
        val = core.join_shards(v for _, v in sh)
        tr = core.join_shards(t for t, _ in sh)
        router = None
        if len(good) > 1:
            server_state.result["status"] = "Training router …"
            server_state.event("Merge", "Training router for accepted experts")
            core.seed_all(seed)
            router = nn.Linear(d_model, len(good)).to(mdev)
            core.train(
                router.parameters(),
                lambda x: core.logits(trunk, x, good, router),
                tr,
                hp["steps"]["router"],
                mdev,
                lambda s, n, l: curve("router", s, l),
                lr=hp["lr"]["router"],
                size=hp["batch_size"]["router"],
                ctx_len=ctx_len,
                grad_clip=hp["grad_clip"],
                weight_decay=hp["weight_decay"],
                seed=seed,
                precision=mprec_resolved,
                grad_accum_steps=hp.get("grad_accum_steps", 1),
                warmup_steps=hp.get("warmup_steps", 0),
                min_lr_ratio=hp.get("min_lr_ratio", 1.0),
            )
        server_state.result["stamm"] = core.evaluate(lambda x: core.logits(trunk, x), val, mdev, n=eval_rounds, batch_size=eval_bs, ctx_len=ctx_len, seed=seed)
        server_state.result["merged"] = core.evaluate(lambda x: core.logits(trunk, x, good, router), val, mdev, n=eval_rounds, batch_size=eval_bs, ctx_len=ctx_len, seed=seed)
        base = rdir / "baseline.pt"
        if base.exists():
            m = core.unpack(
                core.baseline_model(training),
                base.read_bytes(),
                expected_training=training,
                label="baseline.pt",
            ).eval().to(mdev)
            tr_m, exps, rtr = core.baseline_parts(m, n_experts)
            server_state.result["baseline"] = core.evaluate(lambda x: core.logits(tr_m, x, exps, rtr), val, mdev, n=eval_rounds, batch_size=eval_bs, ctx_len=ctx_len, seed=seed)
        server_state.result["snapshot"] = inference.export_merged(
            rdir / "merged.safetensors",
            trunk,
            good_slots,
            good,
            router,
            training=training,
            run_id=run_id,
            corpus_sha256=meta.get("corpus_sha256") or corpus_sha256(training),
            tokenizer_sha256=run_tok.sha256(),
        )
        server_state.result["status"] = f"Done: {len(good)} experts accepted; Safetensors saved."
        server_state.event("Merge", server_state.result["status"])
    except Exception as ex:
        server_state.result["status"] = f"Error: {ex}"
        server_state.event("Merge", str(ex), "ERROR")


def curve(name, step, loss, run_id=None):
    with server_state.lock:
        c = server_state.curves.setdefault(name, [])
        if c and step <= c[-1][0]:
            c.clear()
        c.append([step, round(loss, 4)])
        rid = run_id or server_state.active_run_id
    try:
        rdir = server_state._persist_dir_for(rid)
        if rdir is not None:
            rdir.mkdir(parents=True, exist_ok=True)
            server_state._append_jsonl(rdir / server_state.METRICS_FILE, {
                "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "run_id": rid,
                "name": str(name),
                "step": int(step),
                "loss": round(float(loss), 6),
            })
    except Exception:
        pass


def valid_name(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 80 or any(ord(c) < 32 for c in value):
        raise ValueError("Invalid worker name")
    return value.strip()


def merge_job(run_id):
    try:
        merge(run_id)
    finally:
        with server_state.lock:
            server_state.merge_running = False


def _handle_upload(rdir, run_id, training, name, raw):
    if name not in allowed_upload_names(training):
        return {"error": f"Invalid upload artifact name: {name}"}, 400
    meta, _ = core.inspect_checkpoint(raw)
    core.verify_checkpoint_arch(meta, training, label=f"{name}.pt")
    if meta is not None and run_id != "legacy" and meta.get("run_id") and meta["run_id"] != run_id:
        raise ValueError(f"Checkpoint run_id ({meta['run_id']}) does not match target run ({run_id}).")
    with server_state.lock:
        rdir.mkdir(parents=True, exist_ok=True)
        path = rdir / f"{name}.pt"
        tmp = rdir / f".{name}.tmp"
        tmp.write_bytes(raw)
        os.replace(tmp, path)
    server_state.event("Coordinator", f"Weights uploaded: {name} ({len(raw):,} Bytes)")
    return {}, 200



def _run_metrics_payload(run_id):
    records, run_curves = server_state.load_run_metrics(run_id)
    summary = {}
    for name, pts in run_curves.items():
        if pts:
            summary[name] = {
                "points": len(pts),
                "first_step": pts[0][0],
                "last_step": pts[-1][0],
                "first_loss": pts[0][1],
                "last_loss": pts[-1][1],
                "min_loss": min(p[1] for p in pts),
            }
    return {
        "run_id": run_id,
        "curves": run_curves,
        "records": records[-5000:],
        "summary": summary,
        "persisted": bool(records),
    }

