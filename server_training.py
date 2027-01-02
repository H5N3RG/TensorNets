"""Run lifecycle, corpus/shards, merge, loss curves, and upload handling for TensorNets server."""
import copy
import hashlib
import json
import math
import os
import re
import secrets
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import config
import core
import nodetorch_ops
import architecture
import corpus_tokens
import dataset
import inference
import job_events
import eventlog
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


def is_prepared_corpus(training=None):
    t = training or server_state.settings["training"]
    return t["corpus"]["source"]=="prepared"


def requires_preparation(t):
    if is_prepared_corpus(t):return True
    sd=shards_dir_path(t)
    if sd and (sd/dataset.MANIFEST_NAME).is_file():return False
    path=corpus_path(t);c=t["corpus"]
    # A byte-identity local input may bypass preparation only when the file
    # already fits an upper-limit budget. Exact or capped local inputs must
    # be explicitly prepared like acquired text.
    return (t["tokenizer"]["type"]=="bpe" or path.suffix.lower()==".jsonl"
            or c.get("token_budget_mode","up_to")=="exact"
            or (path.is_file() and path.stat().st_size>c["token_budget"]))


def token_preparation(t,run_dir=None,*,required=True):
    import server_preprocessing
    if run_dir is not None:
        p=Path(run_dir)/"token-preparation.json"
        if p.is_file():
            import preprocessing,server_corpus,corpus_store
            raw=p.read_bytes()
            meta_path=Path(run_dir)/"run.json"
            if meta_path.is_file():
                expected=json.loads(meta_path.read_text()).get("token_preparation_sha256")
                if expected and hashlib.sha256(raw).hexdigest()!=expected:raise ValueError("Pinned token preparation manifest changed")
            product=json.loads(raw)
            if not all(server_corpus.tile_ready(corpus_store.validate_tile(x)) for x in preprocessing.descriptors(product)):
                raise ValueError("Pinned token artifacts are unavailable; reconnect their owner or restore the verified cache")
            return product
        if t["tokenizer"]["type"]=="bpe" and (Path(run_dir)/"tokenizer.json").is_file():
            t=copy.deepcopy(t)
            t["tokenizer"]["path"]=str(Path(run_dir)/"tokenizer.json")
    if not requires_preparation(t):
        return None
    return server_preprocessing.lookup(t,require=required)


def pin_token_preparation(t,rdir,*,product=None):
    product=token_preparation(t,rdir) if product is None else product
    if product is None:return None
    from corpus_builder import atomic_json
    p=Path(rdir)/"token-preparation.json"
    if t["tokenizer"]["type"]=="bpe":
        dst=Path(rdir)/"tokenizer.json"
        if dst.is_file():
            tok=tokenizer.BPETokenizer.from_file(dst)
        else:
            tok=tokenizer.BPETokenizer.from_json(product["tokenizer_json"])
            tok.save(dst)
        if tok.sha256()!=product["tokenizer_hash"]:
            raise ValueError("Preparation tokenizer differs from the saved run; select its original tokenizer")
        _record_run_tokenizer(rdir,tok,"explicit-data-preparation")
    # Keep one run-local tokenizer.json, and a separately pinned token manifest.
    manifest={k:v for k,v in product.items() if k!="tokenizer_json"}
    if p.is_file():
        if json.loads(p.read_text())!=manifest:raise ValueError("Pinned token preparation differs from the selected exact artifact")
    else:atomic_json(p,manifest)
    meta_path=Path(rdir)/"run.json"
    if meta_path.is_file():
        meta=json.loads(meta_path.read_text())
        meta.update(token_preparation_id=manifest["recipe_id"],token_preparation_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                    data_curation=manifest["curation"])
        atomic_json(meta_path,meta)
    return manifest


def tokenizer_sha256_for_run(training=None, *, run_dir=None):
    t=training or server_state.settings["training"]
    return tokenizer.load_tokenizer(t,run_dir=run_dir or active_run_dir()).sha256()


def _record_run_tokenizer(rdir, tok, source):
    """Record the run-local tokenizer.json in run.json (metadata only; arch_hash unaffected)."""
    meta_file = Path(rdir) / "run.json"
    if not meta_file.is_file():
        return
    try:
        data = json.loads(meta_file.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return
        sha = tok.sha256()
        if data.get("tokenizer_file") == "tokenizer.json" and data.get("tokenizer_sha256") == sha:
            return
        data["tokenizer_file"] = "tokenizer.json"
        data["tokenizer_sha256"] = sha
        if source:
            data["tokenizer_source"] = source
        tmp = meta_file.with_name(".run.json.tok.tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, meta_file)
    except Exception as ex:
        server_state.event("Coordinator", f"Could not record tokenizer in run.json: {ex}", "WARN")


def prepare_run_tokenizer(training, run_dir):
    """Load/copy an existing tokenizer; never train one in a model job."""
    t=training or server_state.settings["training"]
    if t["tokenizer"]["type"]=="byte":return tokenizer.ByteTokenizer()
    rdir=Path(run_dir);dst=rdir/"tokenizer.json"
    if dst.is_file():return tokenizer.BPETokenizer.from_file(dst)
    if requires_preparation(t):
        pin_token_preparation(t,rdir)
        return tokenizer.BPETokenizer.from_file(dst)
    found=tokenizer.resolve_tokenizer_path(t)
    if found is None:raise ValueError("Selected token shards require their existing tokenizer.json")
    tok=tokenizer.BPETokenizer.from_file(found);tok.save(dst)
    _record_run_tokenizer(rdir,tok,"existing-tokenizer")
    return tok


def corpus_sha256(training=None):
    t = training or server_state.settings["training"]
    if is_prepared_corpus(t):
        if not t["corpus"]["tiles"]:return ""
        return hashlib.sha256(json.dumps(t["corpus"]["tiles"],sort_keys=True,separators=(",",":")).encode()).hexdigest()
    sdir = shards_dir_path(t)
    if sdir is not None and (sdir / dataset.MANIFEST_NAME).is_file():
        return hashlib.sha256((sdir / dataset.MANIFEST_NAME).read_bytes()).hexdigest()
    p = corpus_path(t)
    if not p.is_file():
        return ""
    from corpus_store import hash_file
    return hash_file(p)[0]


def corpus_worker_protocol(training):
    from corpus_store import required_protocol
    return 12 if requires_preparation(training) else 1


def corpus_ready(training=None):
    t = training or server_state.settings["training"]
    if is_prepared_corpus(t):
        import server_corpus
        tiles=t["corpus"]["tiles"]
        from corpus_store import ORIGINAL_FORMAT
        return bool(tiles) and (len(tiles)>=len(t["experts"]) or all(tile["format"]==ORIGINAL_FORMAT for tile in tiles)) and all(server_corpus.tile_ready(tile) for tile in tiles)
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
    data["obsolete_remote_corpus"] = data["training"].get("data_provider") == "huggingface"
    data["training"] = config.validate_training(data["training"])
    data["arch_hash"] = config.arch_hash(data["training"])
    path=rdir/"architecture-manifest.json"
    if path.is_file():
        pinned=architecture.verify_manifest(data["training"],json.loads(path.read_text(encoding="utf-8")))
        if data.get("architecture_manifest_sha256") and pinned["manifest_sha256"]!=data["architecture_manifest_sha256"]:
            raise ValueError("Run architecture manifest hash mismatch")
    elif data.get("architecture_manifest_sha256"):
        raise ValueError("Pinned architecture manifest is missing")
    else:
        pinned=architecture.manifest_for_training(data["training"])
    data["architecture_manifest"]=pinned
    return data


def list_runs():
    runs = []
    if server_state.RUN.is_dir():
        for d in sorted(server_state.RUN.iterdir(), key=lambda p: p.name, reverse=True):
            if not d.name.startswith(".") and d.is_dir() and (d / "run.json").is_file():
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
            if not r.get("legacy"):
                from server_training_config import _data_identity
                try:
                    pinned=load_run_meta(r["run_id"])
                    if (pinned.get("posttraining") or pinned.get("imported") or pinned.get("graph_run")) or _data_identity(pinned["training"])!=_data_identity(server_state.settings["training"]):
                        continue
                    if not run_has_artifacts(run_dir_for(r["run_id"])):
                        continue
                except (ValueError,KeyError,OSError):
                    continue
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
    pinned=architecture.manifest_for_training(training)
    from corpus_builder import atomic_json
    atomic_json(rdir/"architecture-manifest.json",pinned)
    meta = {
        "run_id": run_id,
        "arch_hash": ah,
        "architecture_manifest_sha256":pinned["manifest_sha256"],
        "training": training,
        "corpus_sha256": corpus_sha256(training),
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
        except ValueError as ex:
            if rid=="legacy" or (run_dir_for(rid)/"run.json").is_file():
                raise ValueError(f"Cannot resume run {rid}: arch_hash/manifest validation failed ({ex})") from ex
            raise ValueError(f"Cannot resume unknown run: {rid}") from ex
        except Exception:
            raise ValueError(f"Cannot resume run {rid}: unreadable run metadata")
        if meta.get("graph_run"):raise ValueError("Graph runs use a pinned optimizer/scheduler and cannot resume through classic training")
        if meta.get("posttraining") or meta.get("imported"):raise ValueError("Use Posttraining Configuration to continue this model; pretraining resume requires a pretraining checkpoint")
        if meta["arch_hash"] != ah:
            raise ValueError(
                f"Cannot resume run {rid}: arch_hash {meta['arch_hash'][:12]} does not match the current architecture {ah[:12]}"
            )
        if meta.get("obsolete_remote_corpus"):raise ValueError("Old remote corpus run is preserved; resume with its original TensorNets version or create a new run.")
        _assert_run_corpus_unchanged(rid, meta["training"])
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
            if meta["arch_hash"] == ah and not meta.get("obsolete_remote_corpus") and not meta.get("posttraining") and not meta.get("imported") and not meta.get("graph_run"):
                rdir = run_dir_for(server_state.active_run_id)
                rdir.mkdir(parents=True, exist_ok=True)
                return server_state.active_run_id, rdir, meta["training"]
        except ValueError:
            pass
    return _create_fresh_run(training, ah)


def _pin_run_architecture(run_id,training):
    pinned=architecture.manifest_for_training(training)
    if run_id=="legacy":return pinned
    meta=load_run_meta(run_id)
    if meta["architecture_manifest"]!=pinned:raise ValueError("Run architecture manifest differs from selected training")
    path=run_dir_for(run_id)/"architecture-manifest.json"
    if not path.is_file() or not meta.get("architecture_manifest_sha256"):
        from corpus_builder import atomic_json
        with server_state.lock:
            if not path.is_file():atomic_json(path,pinned)
            raw_path=run_dir_for(run_id)/"run.json"
            raw=json.loads(raw_path.read_text(encoding="utf-8"))
            raw["architecture_manifest_sha256"]=pinned["manifest_sha256"]
            atomic_json(raw_path,raw)
    return pinned


def allowed_upload_names(training):
    return {stage["artifact"] for stage in architecture.manifest_for_training(training)["plan"]["stages"] if stage["type"]!="merge"}


def num_experts():
    return len(server_state.settings["training"]["experts"])


def shards(training=None, *, run_dir=None):
    t = training or server_state.settings["training"]
    n = architecture.data_shard_count(t)
    hp = t["hyperparameters"]
    rdir=active_run_dir() if run_dir is None else run_dir
    if rdir and (Path(rdir)/"token-preparation.json").is_file():
        import preprocessing,server_corpus,corpus_store
        pinned=token_preparation(t,rdir)
        def acquire(tile,cache):
            return corpus_store.fetch_tile(tile,cache,prepared_fetch=server_corpus.fetch_prepared)
        return preprocessing.read_shards(pinned,server_corpus.cache_dir(),acquire)
    if requires_preparation(t):
        if rdir is None:raise ValueError("No pinned token preparation; prepare the dataset before training or evaluation")
        pin_token_preparation(t,rdir)
        return shards(t,run_dir=rdir)
    sdir = shards_dir_path(t)
    if sdir is not None and (sdir / dataset.MANIFEST_NAME).is_file():
        ds = dataset.ShardDataset(sdir)
        return ds.split(n=n, train_val_split=hp["train_val_split"], ctx_len=t["model"]["ctx_len"])
    raw = corpus_path(t).read_bytes()
    data=raw # Byte tokenizer is the identity mapping; no corpus transformation.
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
    def report(message, level="INFO", *, code="", details=None):
        server_state.event("Merge", message, level, category="merge", code=code,
                           details=details, run_id=run_id, job_id=server_state.merge_event_id)
    try:
        server_state.result.clear()
        mdev, mprec = merge_device()
        mprec_resolved, mnote = core.resolve_precision(mprec, mdev)
        report(f"Merge and evaluation on {mdev} ({core.backend_of(mdev)}), precision {mprec_resolved}" + (f" ({mnote})" if mnote else ""))
        server_state.result["device"] = mdev
        meta = load_run_meta(run_id)
        training = meta["training"]
        dense = not training["experts"]
        flex=training["model"]["arch_type"]=="flexolmo"
        if training["model"]["arch_type"] in ("qwen3","flexolmo") and str(mdev).startswith("vulkan"):
            report("Reference model export uses CPU because Vulkan is not verified", "WARN")
            mdev="cpu";mprec_resolved="fp32";server_state.result["device"]=mdev
        server_state.result["status"] = "Evaluating dense model …" if dense else "Evaluating experts …"
        report("Evaluating and exporting dense weights" if dense else "Evaluating experts against the trunk", code="evaluation_start")
        factory=core.ModelFactory(training,meta.get("architecture_manifest"))
        rdir = run_dir_for(run_id)
        n_experts = len(training["experts"])
        d_model = training["model"]["d_model"]
        ctx_len = training["model"]["ctx_len"]
        hp = training["hyperparameters"]
        eval_rounds = hp["eval_rounds"]
        eval_bs = hp["eval_batch_size"]
        seed = hp["seed"]

        run_tok = prepare_run_tokenizer(training, rdir)
        sh = shards(training, run_dir=rdir)
        trunk = core.unpack(
            factory.create("trunk"),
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
                factory.create("expert",i),
                f.read_bytes(),
                expected_training=training,
                label=f"expert{i}.pt",
            ).eval().requires_grad_(False).to(mdev)
            a = core.evaluate(lambda x: factory.forward(trunk, x), sh[architecture.specialist_shard(training,i)][1], mdev, n=eval_rounds, batch_size=eval_bs, ctx_len=ctx_len, seed=seed)
            b = core.evaluate(lambda x: factory.forward(trunk, x, [e]), sh[architecture.specialist_shard(training,i)][1], mdev, n=eval_rounds, batch_size=eval_bs, ctx_len=ctx_len, seed=seed)
            # Keep legacy response keys for compatibility with existing panels.
            gate.append({"slot": i, "ohne": a, "mit": b, "ok": b < a})
            report(f"Expert {i}: Loss {a:.4f} → {b:.4f}; {'accepted' if b < a else 'rejected'}", code="expert_gate", details={"slot":i,"without":a,"with":b,"accepted":b<a})
            if b < a:
                good.append(e)
                good_slots.append(i)
        server_state.result["gate"] = gate
        val = core.join_shards(v for _, v in sh)
        tr = core.join_shards(t for t, _ in sh) if not flex else None
        router = None
        if len(good) > 1 and not flex:
            server_state.result["status"] = "Training router …"
            report("Training router for accepted experts", code="router_start")
            core.seed_all(seed)
            router = factory.create("router",accepted=len(good)).to(mdev)
            core.train(
                router.parameters(),
                lambda x: factory.forward(trunk, x, good, router),
                tr,
                hp["steps"]["router"],
                mdev,
                lambda s, n, l: (curve("router", s, l, run_id=run_id, job_id=server_state.merge_event_id, progress={"total":n}), report(f"Router step {s}/{n}", code="step", details={"step":s,"total":n,"loss":l})),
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
        if flex:report("Assembling independent FFNs and router rows without additional training",code="assembly")
        server_state.result["status"] = "Validating model variants …"
        report("Validating model variants", code="validation_start")
        server_state.result["stamm"] = core.evaluate(lambda x: factory.forward(trunk, x), val, mdev, n=eval_rounds, batch_size=eval_bs, ctx_len=ctx_len, seed=seed)
        server_state.result["merged"] = core.evaluate(lambda x: factory.forward(trunk, x, good, router), val, mdev, n=eval_rounds, batch_size=eval_bs, ctx_len=ctx_len, seed=seed) if n_experts else server_state.result["stamm"]
        base = rdir / "baseline.pt"
        if n_experts and not flex and base.exists():
            m = core.unpack(
                factory.create("baseline"),
                base.read_bytes(),
                expected_training=training,
                label="baseline.pt",
            ).eval().to(mdev)
            tr_m, exps, rtr = factory.parts(m)
            server_state.result["baseline"] = core.evaluate(lambda x: factory.forward(tr_m, x, exps, rtr), val, mdev, n=eval_rounds, batch_size=eval_bs, ctx_len=ctx_len, seed=seed)
        if flex and server_state.result["merged"]>server_state.result["stamm"]:
            report("Merged FlexOlmo has worse held-out loss than its public anchor; experimental snapshot only", "WARN",code="merge_regression")
        server_state.result["status"] = "Exporting Safetensors …"
        report("Exporting Safetensors", code="export_start")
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
        server_state.result["status"] = f"Done: {len(good)} experts accepted; Safetensors saved." if n_experts else "Done: Dense model evaluated; Safetensors saved."
        val_losses = {
            "trunk": round(float(server_state.result["stamm"]), 6),
            "merged": round(float(server_state.result["merged"]), 6),
        }
        if "baseline" in server_state.result:
            val_losses["baseline"] = round(float(server_state.result["baseline"]), 6)
        save_run_eval(run_id, {
            "run_id": run_id,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "arch_hash": meta.get("arch_hash") or config.arch_hash(training),
            "val_losses": val_losses,
            "perplexities": {k: _perplexity(v) for k, v in val_losses.items()},
            "gate": gate,
            "accepted_experts": good_slots,
            "summary": server_state.result["status"],
        })
        report(server_state.result["status"], code="export_done")
    except Exception as ex:
        server_state.result["status"] = f"Error: {ex}"
        report(str(ex), "ERROR", code="merge_failed")


def curve(name, step, loss, run_id=None, *, job_id=None, progress=None):
    with server_state.lock:
        rid = run_id or server_state.active_run_id
        if run_id is None or rid==server_state.active_run_id:
            c = server_state.curves.setdefault(name, [])
            if c and step <= c[-1][0]:
                c.clear()
            c.append([step, round(loss, 4)])
    try:
        rdir = server_state._persist_dir_for(rid)
        if rdir is not None and rdir.is_dir():
            server_state._append_jsonl(rdir / server_state.METRICS_FILE, {
                "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "run_id": rid,
                "name": str(name),
                "step": int(step),
                "loss": round(float(loss), 6),
                **({"job_id": job_id} if job_id else {}),
                **eventlog.safe_details({k:v for k,v in (progress or {}).items() if k in ("total","tokens_s","elapsed_s","eta_s","vram_allocated_bytes","tokens_processed","steps_processed","stage_parameters")}),
            })
    except Exception:
        pass


def valid_name(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 80 or any(ord(c) < 32 for c in value):
        raise ValueError("Invalid worker name")
    return value.strip()


def merge_job(run_id, event_id=None, pipeline_id=None):
    merge_err = None
    status_str = ""
    try:
        merge(run_id)
        status_str = str(server_state.result.get("status") or "")
        if status_str.startswith("Error"):
            merge_err = status_str
    except Exception as ex:
        merge_err = str(ex)
    finally:
        with server_state.lock:
            results = {key + "_loss": server_state.result[src] for key, src in
                       (("trunk", "stamm"), ("merged", "merged"), ("baseline", "baseline"))
                       if src in server_state.result and not merge_err}
            if not merge_err:
                results["accepted_experts"] = sum(bool(g.get("ok")) for g in server_state.result.get("gate", []))
                results["evaluated_experts"] = len(server_state.result.get("gate", []))
            server_state.merge_running = False
            server_state.merge_event_id = None
            job_events.finish(event_id, "failed" if merge_err else "completed", run_id=run_id,
                              message=merge_err or status_str, **results)
    advance_pipeline(completed_job={"type": "merge", "run_id": run_id, "pipeline_id": pipeline_id}, error=merge_err)


def _verify_upload_checkpoint(meta, run_id, training, name):
    core.verify_checkpoint_arch(meta, training, label=f"{name}.pt")
    if meta is not None and run_id != "legacy" and meta.get("run_id") and meta["run_id"] != run_id:
        raise ValueError(f"Checkpoint run_id ({meta['run_id']}) does not match target run ({run_id}).")



def _verify_resume_result(meta,job):
    recipe=(job or {}).get("graph_recipe") or {}
    resume=recipe.get("resume")
    if not resume:return
    g=core.graph_checkpoint_state(meta,recipe)
    if meta["step"]!=resume["step"]+job["steps"] or g["data_identity"]!=recipe["data_identity"]:
        raise ValueError("Continued checkpoint does not contain the expected cumulative step and dataset state")
    if any(g[k]!=resume[k] for k in ("device_type","precision","torch_version")):
        raise ValueError("Continued checkpoint runtime differs from its pinned parent")

def _matching_job_checkpoint_locked(run_id, name, event_id=None):
    """Mark a matching active job only after its verified checkpoint is committed."""
    for job in server_state.active.values():
        label = f"expert{job.get('slot')}" if job.get("type") == "expert" else job.get("type")
        if job.get("run_id") == run_id and label == name:
            if not event_id or event_id == job.get("event_id"):
                return job
    return None


def _mark_job_checkpoint_locked(run_id, name):
    job = _matching_job_checkpoint_locked(run_id, name)
    if job is not None:
        job["checkpoint_committed"] = True


def cancel_queued_job(job, reason):
    if not job:
        return
    job_events.finish(job.get("event_id"), "cancelled", message=reason)
    if job.get("type")=="posttrain":(run_dir_for(job["run_id"])/"posttrain-base.safetensors").unlink(missing_ok=True)
    if job.get("graph_recipe",{}).get("resume"):
        try:(run_dir_for(job["run_id"])/"resume-source.pt").unlink(missing_ok=True)
        except OSError:pass


def _handle_upload_stream(rdir, run_id, training, name):
    import server_uploads
    from flask import request

    if name not in allowed_upload_names(training):
        return {"error": f"Invalid upload artifact name: {name}"}, 400
    reported_event = request.headers.get("X-TNS-Event-Id")
    graph_flex=bool(load_run_meta(run_id).get("graph_run",{}).get("assignment")) if training["model"]["arch_type"]=="flexolmo" else False
    with server_state.lock:
        matched = _matching_job_checkpoint_locked(run_id, name, reported_event)
        if graph_flex and (not reported_event or not matched or not matched.get("graph_recipe",{}).get("flexolmo")):
            return {"error":"A FlexOlmo graph checkpoint may be committed only by its exact active graph job"},409
        upload_job_id = matched.get("job_id") if matched and reported_event else None
    limit = server_uploads.checkpoint_limit()
    started = time.monotonic()
    server_state.event("Coordinator", f"Copying buffered checkpoint {name} to temporary file", category="checkpoint", code="disk_stage_start", run_id=run_id, job_id=upload_job_id)
    try:
        with server_uploads.receive_to_temp(rdir, name, limit) as received:
            tmp = received["path"]
            server_state.event("Coordinator", f"Checkpoint {name} staged; checking envelope and architecture", category="checkpoint", code="validate_start", run_id=run_id, job_id=upload_job_id,
                               details={"bytes_total": received["size"], "elapsed_s": round(time.monotonic()-started,2), "sha256": received["sha256"]})
            validation_started = time.monotonic()
            meta, _ = core.inspect_checkpoint_file(tmp)
            _verify_upload_checkpoint(meta, run_id, training, name)
            _verify_resume_result(meta,matched)
            if graph_flex:
                recipe=matched["graph_recipe"]
                expected_slot=matched["slot"] if matched["type"]=="expert" else None
                if (not meta or meta.get("run_id")!=run_id or meta.get("kind")!=matched["type"]
                        or meta.get("slot")!=expected_slot or meta.get("step")!=matched["steps"]
                        or meta.get("graph_state",{}).get("data_identity")!=recipe["data_identity"]
                        or meta.get("graph_state",{}).get("recipe")!={k:recipe[k] for k in ("optimizer","scheduler")}):
                    raise ValueError("FlexOlmo checkpoint does not match the exact pinned stage and graph recipe")
            del meta
            server_state.event("Coordinator", f"Checkpoint {name} validation passed; committing to run", category="checkpoint", code="validate_done", run_id=run_id, job_id=upload_job_id,
                               details={"elapsed_s": round(time.monotonic()-validation_started,2)})
            with server_state.lock:
                matching = _matching_job_checkpoint_locked(run_id, name, reported_event)
                if reported_event and matching is None:
                    raise ValueError("Checkpoint upload belongs to a stale or unknown execution")
                if graph_flex and matching.get("checkpoint_sha256") not in (None,received["sha256"]):
                    raise ValueError("A committed FlexOlmo checkpoint is sealed")
                os.replace(tmp, rdir / f"{name}.pt")
                if matching is not None:
                    matching["checkpoint_committed"] = True
                    if graph_flex:matching["checkpoint_sha256"]=received["sha256"]
                    if matching.get("graph_recipe",{}).get("resume"):
                        try:(rdir/"resume-source.pt").unlink(missing_ok=True)
                        except OSError as ex:
                            server_state.event("Coordinator",f"Committed continuation; could not remove temporary parent snapshot: {ex}","WARN",run_id=run_id)
            size = received["size"]
    except server_uploads.UploadError as ex:
        server_state.event("Coordinator", f"Checkpoint {name} upload failed: {ex}", "ERROR", category="checkpoint", code="commit_failed", run_id=run_id, job_id=upload_job_id)
        return ex.body(), ex.code
    except Exception as ex:
        server_state.event("Coordinator", f"Checkpoint {name} validation or commit failed: {ex}", "ERROR", category="checkpoint", code="commit_failed", run_id=run_id, job_id=upload_job_id)
        raise
    server_state.event("Coordinator", f"Weights uploaded: {name} ({size:,} Bytes); atomically saved", category="checkpoint", code="commit_done", run_id=run_id, job_id=upload_job_id,
                       details={"bytes_total": size, "elapsed_s": round(time.monotonic()-started,2)})
    return {}, 200


def _handle_upload(rdir, run_id, training, name, raw):
    if name not in allowed_upload_names(training):
        return {"error": f"Invalid upload artifact name: {name}"}, 400
    meta, _ = core.inspect_checkpoint(raw)
    _verify_upload_checkpoint(meta, run_id, training, name)
    with server_state.lock:
        _verify_resume_result(meta,_matching_job_checkpoint_locked(run_id,name))
    rdir.mkdir(parents=True, exist_ok=True)
    path = rdir / f"{name}.pt"
    tmp = rdir / f".{name}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        tmp.write_bytes(raw)
        with server_state.lock:
            os.replace(tmp, path)
            _mark_job_checkpoint_locked(run_id, name)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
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


# ---------------------------------------------------------------------------
# Unified job queueing & end-to-end training pipeline controller
# ---------------------------------------------------------------------------

def _assert_run_corpus_unchanged(run_id, training):
    """Refuse to mix checkpoints with a replaced local corpus.

    The explicit resume path uses the run's pinned training settings, not the
    newly selected data provider. Legacy runs have no pinned corpus digest.
    Prepared runs pin their immutable file manifest separately.
    """
    if run_id == "legacy" or is_prepared_corpus(training):
        return
    original = load_run_meta(run_id).get("corpus_sha256")
    if original and corpus_sha256(training) != original:
        raise ValueError(f"Run {run_id} has a different pinned corpus. Restore the original data or start a new run.")


def _corpus_status(training):
    if is_prepared_corpus(training):
        c=training["corpus"]
        return {"ready":corpus_ready(training),"path":"prepared corpus","kind":"prepared","tiles":len(c["tiles"]),"build_id":c["build_id"],"token_budget":c["token_budget"]}
    sdir = shards_dir_path(training)
    if sdir is not None and (sdir / dataset.MANIFEST_NAME).is_file():
        size = sum(f.stat().st_size for f in sdir.glob("*") if f.is_file())
        return {"ready": True, "path": str(sdir), "bytes": size, "kind": "shards"}
    managed = active_managed_corpus(training)
    if managed:
        p = corpus_path(training)
        size = p.stat().st_size if p.is_file() else 0
        out = {
            "ready": corpus_ready(training),
            "ref": managed["ref"],
            "path": managed["ref"],
            "filename": managed.get("filename", ""),
            "bytes": size,
            "sha256": managed.get("sha256", ""),
            "min_bytes": training["corpus"]["min_bytes"],
            "kind": "upload" if managed["ref"].startswith("upload:") else "sample",
            "exists": p.is_file(),
        }
        if managed["ref"].startswith("upload:"):
            out["upload_id"] = managed["ref"]
        return out
    p = corpus_path(training)
    size = p.stat().st_size if p.is_file() else 0
    return {
        "ready": corpus_ready(training),
        "path": str(p),
        "bytes": size,
        "min_bytes": training["corpus"]["min_bytes"],
        "kind": "file",
        "exists": p.is_file(),
    }


def training_preflight():
    with server_state.lock:
        training = server_state.settings["training"]
        workers_cfg = {n: dict(p) for n, p in server_state.settings["workers"].items()}
        node_state = {n: dict(v) for n, v in server_state.nodes.items()}
        roles = dict(server_state.settings["roles"])
        hardware = dict(server_state.settings["hardware"])
        import server_corpus
        busy = {n: bool(server_state.active.get(n) or n in server_state.jobs or server_corpus.worker_busy(n)) for n in workers_cfg}
        eligible = _available_enabled_workers_locked()
        rid = server_state.active_run_id
    n_exp = len(training["experts"])
    flex=training["model"]["arch_type"]=="flexolmo"
    required = (["trunk"] if flex else ["trunk","baseline"]) + [f"expert{i}" for i in range(n_exp)] if n_exp else ["dense"]
    now = time.time()
    enabled_workers, disabled_workers, worker_infos = [], [], []
    slot_owner = {}
    blockers, warnings = [], []
    if training["model"]["arch_type"] in ("qwen3","flexolmo") and core.model_backends.transformers_version()!=architecture.TRANSFORMERS_VERSION:
        blockers.append(f"Coordinator needs transformers=={architecture.TRANSFORMERS_VERSION}")
    for n, pref in workers_cfg.items():
        v = node_state.get(n, {})
        online = now - v.get("seen", 0) < 15
        slot = pref.get("slot")
        info = {
            "worker_id": n,
            "enabled": bool(pref.get("enabled")),
            "slot": slot,
            "slot_name": f"expert{slot}" if slot is not None else None,
            "online": online,
            "busy": busy.get(n, False),
            "device": v.get("device"),
        }
        caps = v.get("capabilities") or {}
        if caps.get("device_error"):
            info["device_error"] = caps["device_error"]
        worker_infos.append(info)
        if pref.get("enabled"):
            enabled_workers.append(n)
            reference_error=core.model_backends.worker_error(training,v)
            if reference_error: blockers.append(f"Worker {n}: {reference_error}")
            if n_exp==0:
                if not reference_error and v.get("protocol",1)<7: blockers.append(f"Worker '{n}' needs updated protocol 7 for native dense")
            elif slot is None:
                blockers.append(f"Worker '{n}' is enabled but has no expert slot assigned")
            elif not 0 <= slot < n_exp:
                blockers.append(f"Worker '{n}' has slot {slot}, which is out of range for {n_exp} expert(s)")
            else:
                slot_owner.setdefault(slot, []).append(n)
            if not online:
                blockers.append(f"Enabled worker '{n}' is offline")
            if n == server_state.local_worker_name and (not roles.get("worker") or roles.get("worker_target") != "local"):
                blockers.append(f"Local worker '{n}' is disabled in instance roles")
            if v.get("protocol",1)<corpus_worker_protocol(training):
                blockers.append(f"Worker '{n}' needs updated protocol {corpus_worker_protocol(training)} for the selected corpus")
            if caps.get("device_error"):
                warnings.append(f"Worker '{n}' reported a device error: {caps['device_error']}")
        else:
            disabled_workers.append(n)
    if not workers_cfg:
        blockers.append("No workers are registered")
    elif not enabled_workers:
        blockers.append("No worker is enabled; enable a worker and assign it a slot (tns worker set)")
    assigned = []
    missing = []
    pipeline_ok = any(
        pref.get("enabled") and (not n_exp or (pref.get("slot") is not None and 0 <= pref.get("slot") < n_exp))
        for pref in workers_cfg.values()
    )
    for part in (("trunk",) if flex else ("trunk", "baseline") if n_exp else ("dense",)):
        (assigned if pipeline_ok else missing).append(part)
    for i in range(n_exp):
        if slot_owner.get(i):
            assigned.append(f"expert{i}")
            if len(slot_owner[i]) > 1:
                warnings.append(f"Expert slot expert{i} is assigned to several enabled workers: {slot_owner[i]}")
        else:
            missing.append(f"expert{i}")
            warnings.append(f"Slot 'expert{i}' has no enabled worker assigned")
    if not pipeline_ok and workers_cfg:
        blockers.append("No enabled worker with a slot is available to train the reference/trunk" if n_exp else "No enabled worker is available to train dense")
    corpus = _corpus_status(training)
    tokenizer_auto_train = False
    if requires_preparation(training):
        try:
            prepared=token_preparation(training,required=True)
            corpus["token_prepared"]=True
            corpus["ready"]=True
            corpus["preparation_id"]=prepared["recipe_id"]
        except Exception as ex:
            corpus["token_prepared"]=False
            blockers.append(str(ex))
    elif not corpus["ready"]:
        blockers.append(f"Corpus is missing or too small: {corpus['path']}")
    else:
        try:
            shards(training)
        except Exception as ex:
            blockers.append(f"Corpus cannot be split for the configured architecture: {ex}")
    if not roles.get("coordinator", True):
        blockers.append("Coordinator role is disabled on this instance")
    device_pref = hardware.get("device", "auto")
    if enabled_workers and not eligible:
        blockers.append("No online, enabled, compatible and idle worker available")
    plan=architecture.manifest_for_training(training)["plan"]
    return {
        "ready": not blockers,
        "run_id": rid,
        "preset": training.get("preset"),
        "strategy": plan["strategy"],
        "stages": plan["stages"],
        "eligible_workers": eligible,
        "required_slots": required,
        "assigned_slots": assigned,
        "missing_slots": missing,
        "enabled_workers": enabled_workers,
        "disabled_workers": disabled_workers,
        "workers": worker_infos,
        "corpus": corpus,
        "tokenizer_auto_train": tokenizer_auto_train,
        "device": {"preference": device_pref, "precision": hardware.get("precision", "auto")},
        "blockers": blockers,
        "warnings": warnings,
    }


def stop_training_jobs(node_filter: str = ""):
    target = str(node_filter or "").strip()
    if not server_state.settings["roles"]["coordinator"]:
        raise RuntimeError("This instance's coordinator role is disabled")
    if target:
        from tensornets.network import server_workers
        target = server_workers._resolve_worker_id(target)
    # Freeze pipeline dispatch before removing queued jobs. Workers already
    # dispatched are deliberately not marked terminal until their receipts arrive.
    graph_stopped = False
    if not target:
        import server_graph_runtime
        graph_stopped=server_graph_runtime.request_stop()
    pipeline_stopped = stop_pipeline("Stopped by user") if not target else False
    cancelled_queued = []
    active_list = []
    cancelled_jobs = []
    with server_state.lock:
        if not server_state.settings["roles"]["coordinator"]:
            raise RuntimeError("This instance's coordinator role is disabled")
        if target:
            if target in server_state.jobs:
                cancelled_jobs.append(server_state.jobs.pop(target, None))
                cancelled_queued.append(target)
            if target in server_state.active:
                active_list.append(target)
        else:
            cancelled_queued = list(server_state.jobs.keys())
            cancelled_jobs = list(server_state.jobs.values())
            server_state.jobs.clear()
            active_list = list(server_state.active.keys())
        mr = bool(server_state.merge_running)
    for job in cancelled_jobs:
        cancel_queued_job(job, "Cancelled before worker dispatch")
        if target and job:
            advance_pipeline(completed_job=job, error="Queued worker job cancelled", worker_name=target)
    if cancelled_queued or active_list or pipeline_stopped or graph_stopped:
        server_state.event("Coordinator", f"Stop requested (cancelled queued: {cancelled_queued}, active: {active_list}, pipeline_stopped={pipeline_stopped})")
    return {
        "cancelled_queued": cancelled_queued,
        "active_jobs_running": active_list,
        "merge_running": mr,
        "pipeline_stopped": pipeline_stopped,
        "graph_stopped": graph_stopped,
        "message": (
            f"Cancelled {len(cancelled_queued)} queued job(s)."
            + (" Pipeline stopped." if pipeline_stopped else "")
            + (" Graph stop requested; any current model operation finishes without launching successors." if graph_stopped else "")
            + (f" {len(active_list)} active worker job(s) remain running until completion; active cancellation is not supported." if active_list else "")
        ),
    }


def enqueue_training_job(d, *, pipeline_id=None, on_queued=None, training_override=None, graph_context=None, workflow=None):
    """Validate and queue a trunk, expert, baseline, or merge job.

    Returns (response_dict, http_status_code). Raises ValueError on invalid input.
    """
    if not server_state.settings["roles"]["coordinator"]:
        return {"error": "This instance's coordinator role is disabled"}, 409
    requested = d["type"]
    if not isinstance(requested,str):raise ValueError("Unknown job type")
    typ = {"dense":"trunk","export":"merge"}.get(requested,requested)
    selected_training=training_override if training_override is not None else server_state.settings["training"]
    graph_resume=(graph_context or {}).get("resume")
    graph_flex=bool((graph_context or {}).get("assignment"))
    graph_specialist=graph_flex and typ=="expert"
    min_graph_protocol=(nodetorch_ops.GRAPH_FLEXOLMO_PROTOCOL if graph_flex else
                        nodetorch_ops.GRAPH_RESUME_PROTOCOL if graph_resume else nodetorch_ops.GRAPH_PROTOCOL)
    if selected_training["model"]["arch_type"] in ("qwen3","flexolmo") and core.model_backends.transformers_version()!=architecture.TRANSFORMERS_VERSION:
        return {"error":f"Coordinator needs transformers=={architecture.TRANSFORMERS_VERSION}; update dependencies"},409
    current_plan=architecture.manifest_for_training(selected_training)["plan"]
    dense=not any(st["type"]=="expert" for st in current_plan["stages"])
    if requested in ("dense","export") and not dense:
        raise ValueError("Select a dense architecture first")
    if not any(st["type"]==typ for st in current_plan["stages"]):
        raise ValueError("Requested training stage is incompatible with active architecture")
    if d.get("slot") is not None and typ != "expert":
        raise ValueError("An explicit slot is valid only for expert training")
    if typ not in {"trunk", "expert", "baseline", "merge"}:
        raise ValueError("Unknown job type")
    exact_prepared=(graph_context or {}).get("prepared_data")
    exact_product=None
    if exact_prepared and not graph_specialist:
        try:
            import graph_data_jobs
            exact_product=graph_data_jobs.product_for_artifact(exact_prepared)
            if len(exact_product["shards"])!=architecture.data_shard_count(selected_training):
                raise ValueError("Prepared shard count differs from the selected architecture")
            selected_node=server_state.nodes.get(d.get("node"),{})
            if selected_node and selected_node.get("protocol",1)<12:
                raise ValueError("Explicit data preparation requires worker protocol 12")
        except (ValueError,OSError) as ex:return {"error":str(ex)},409
    elif requires_preparation(selected_training) or exact_prepared:
        try:
            selected_node=server_state.nodes.get(d.get("node"),{})
            if selected_node and selected_node.get("protocol",1)<12:
                return {"error":"Explicit data preparation requires worker protocol 12"},409
            pinned_dir=run_dir_for(graph_resume["artifact"]["run_id"]) if graph_resume else run_dir_for(d["resume_run_id"]) if d.get("resume_run_id") else active_run_dir() if d.get("resume") or typ in ("expert","merge") else None
            candidate=load_run_meta(d["resume_run_id"])["training"] if d.get("resume_run_id") else selected_training
            product=token_preparation(candidate,pinned_dir)
            if exact_prepared and (not product or product.get("recipe_id")!=exact_prepared["preparation_id"] or product.get("tokenizer_hash")!=exact_prepared["tokenizer_hash"]):
                raise ValueError("Pinned specialist preparation differs from its graph recipe")
        except (ValueError,OSError) as ex:return {"error":str(ex)},409
    else:
        if not corpus_ready(selected_training):return {"error":"Upload a corpus in the panel first"},409
        shards(selected_training,run_dir=False if training_override is not None else None)
    if typ == "merge":
        with server_state.lock:
            if not server_state.settings["roles"]["coordinator"]:
                return {"error": "This instance's coordinator role is disabled"}, 409
            if pipeline_id and ((server_state.pipeline or {}).get("id") != pipeline_id or (server_state.pipeline or {}).get("status") != "running"):
                return {"error": "Pipeline is no longer running"}, 409
            rdir = active_run_dir()
            if pipeline_id and (server_state.pipeline or {}).get("graph_context") and server_state.active_run_id!=(server_state.pipeline or {}).get("run_id"):
                return {"error":"Graph run identity changed"},409
            if rdir is None or not (rdir / "trunk.pt").exists():
                return {"error": "Train the trunk first"}, 409
            if server_state.merge_running or server_state.active or server_state.jobs or server_state.inference_lock.locked():
                return {"error": "Wait for running jobs to finish"}, 409
            rid = server_state.active_run_id
            _assert_run_corpus_unchanged(rid, load_run_meta(rid)["training"])
            event_id = job_events.begin("merge", run_id=rid, type="merge", dense=dense, pipeline_id=pipeline_id)
            server_state.merge_running = True
            server_state.merge_event_id = event_id
        server_state.event("Coordinator", "Dense evaluation/export started" if dense else "Merge started")
        threading.Thread(target=merge_job, args=(rid, event_id, pipeline_id), daemon=True).start()
        return {"run_id": rid, "event_id": event_id, "type": "merge", "strategy":current_plan["strategy"], "requested_type":requested}, 200
    with server_state.lock:
        if not server_state.settings["roles"]["coordinator"]:
            return {"error": "This instance's coordinator role is disabled"}, 409
        if graph_specialist:
            pipe=server_state.pipeline or {}
            if (pipe.get("id")!=pipeline_id or pipe.get("status")!="running" or pipe.get("stage")!="experts"
                    or pipe.get("run_id")!=server_state.active_run_id or pipe.get("graph_context")!=graph_context):
                return {"error":"FlexOlmo pipeline or pinned run identity changed"},409
            planned=graph_context["assignment"]["experts"]
            index=d.get("slot")
            if type(index) is not int or not 0<=index<len(planned) or d.get("node")!=planned[index]:
                return {"error":"Expert assignment differs from pinned graph"},409
        elif graph_context and (server_state.preparing_jobs or server_state.jobs or server_state.active or server_state.merge_running
                              or (server_state.pipeline or {}).get("status")=="running" or server_state.inference_lock.locked()):
            return {"error":"Another job started before the graph could be queued"},409
        if typ == "expert":
            rdir = active_run_dir()
            if rdir is None or not (rdir / "trunk.pt").exists():
                return {"error": "Train the trunk first"}, 409
        if d.get("node"):
            # Exact worker IDs take precedence over local aliases.
            name = valid_name(d["node"])
            if name not in server_state.settings["workers"] and name.lower() in ("local","localhost","local worker"):
                name = server_state.local_worker_name
        else:
            available = _available_enabled_workers_locked(selected_training,min_protocol=min_graph_protocol if graph_context else 1,require_slot=not graph_flex)
            if not available:
                return {"error": "No online, enabled, compatible and idle worker available"}, 409
            name = available[0]
        pref = server_state.settings["workers"].get(name)
        if not pref or not pref["enabled"] or (not dense and not graph_flex and pref["slot"] is None and not (typ == "expert" and d.get("slot") is not None)):
            return {"error": "Enable the worker first" if dense else "Enable the worker and assign a slot first"}, 409
        if name not in server_state.nodes or time.time() - server_state.nodes[name]["seen"] >= 15:
            return {"error": "Worker offline"}, 409
        role = server_state.settings["roles"]
        if name == server_state.local_worker_name and server_state.inference_lock.locked():
            return {"error": "Local coordinator is running inference"}, 409
        if name == server_state.local_worker_name and (not role["worker"] or role["worker_target"] != "local"):
            return {"error": "Local worker is disabled or changing roles"}, 409
        import server_corpus
        if name in server_state.active or name in server_state.jobs or server_state.merge_running or server_corpus.worker_busy(name):
            return {"error": "Worker or merge is busy"}, 409
        classic_before=server_state.settings["training"]
        t = selected_training if training_override is not None else classic_before
        if graph_context and server_state.nodes[name].get("protocol",1)<min_graph_protocol:
            return {"error":f"Graph training requires worker protocol {min_graph_protocol}"},409
        if dense != (not t["experts"]):
            return {"error":"Architecture changed during job preparation; retry"},409
        ah = config.arch_hash(t)
        reference_error=core.model_backends.worker_error(t,server_state.nodes[name])
        if reference_error:return {"error":reference_error},409
        if dense and server_state.nodes[name].get("protocol",1)<7:
            return {"error":"Native dense training requires updated worker protocol 7"},409
        if server_state.nodes[name].get("protocol",1)<corpus_worker_protocol(t):
            return {"error":f"Selected corpus requires updated worker protocol {corpus_worker_protocol(t)}"},409
        if t["model"]["arch_type"]=="custom" and server_state.nodes[name].get("protocol",1)<4:
            return {"error":"Custom architecture requires updated worker protocol 4"},409
        if server_state.nodes[name].get("protocol", 1) < 3 and ah != server_state.DEFAULT_ARCH_HASH:
            return {"error": "Worker uses protocol 2 which only supports the default architecture"}, 409
        n_exp = len(t["experts"])
        explicit_slot = d.get("slot")
        if typ == "expert" and explicit_slot is not None:
            if type(explicit_slot) is bool or not isinstance(explicit_slot, int):
                raise ValueError("Expert slot must be an integer")
            slot = explicit_slot
        else:
            slot = pref["slot"]
        if dense:
            if explicit_slot is not None:raise ValueError("Dense training has no expert slot")
            slot=None
        elif graph_flex and typ=="trunk":
            slot=None
            if name!=graph_context["assignment"]["reference"]:
                return {"error":"Reference worker differs from pinned graph"},409
        elif slot is None or not 0 <= slot < n_exp:
            return {"error": f"Worker slot {slot} is out of range for {n_exp} experts"}, 409
        label = f"expert{slot}" if typ == "expert" else typ
        if t["model"]["arch_type"]=="flexolmo" and any(j["type"]!=typ and j["type"] in ("trunk","expert") for j in [*server_state.jobs.values(),*server_state.active.values()]):
            return {"error":"Finish the public reference before training specialists, or finish specialists before replacing the reference"},409
        if any((f"expert{j['slot']}" if j["type"] == "expert" else j["type"]) == label for j in [*server_state.jobs.values(), *server_state.active.values()]):
            return {"error": "This part of the model is already training"}, 409
        explicit_steps = d.get("steps")
        if "steps" in d and (type(explicit_steps) is not int or not 1 <= explicit_steps <= 500_000):
            raise ValueError("Steps: 1–500000")
        resume_flag = d.get("resume", False)
        resume_run_id = d.get("resume_run_id")
        new_run_flag = d.get("new_run", False)
        if resume_flag is None:
            resume_flag = False
        if new_run_flag is None:
            new_run_flag = False
        if type(resume_flag) is not bool or type(new_run_flag) is not bool:
            raise ValueError("'resume' and 'new_run' must be booleans")
        if resume_run_id is not None and not isinstance(resume_run_id, str):
            raise ValueError("'resume_run_id' must be a string")
        resume_run_id = (resume_run_id or "").strip() or None
        if new_run_flag and (resume_flag or resume_run_id):
            raise ValueError("Use either 'new_run' or 'resume'/'resume_run_id', not both")
        resumed = False
        if graph_specialist:
            rid=server_state.active_run_id
            rdir_active=run_dir_for(rid)
            pinned_meta=load_run_meta(rid)
            run_training=pinned_meta["training"]
            if run_training!=t or pinned_meta.get("graph_run")!=graph_context or not pinned_meta.get("graph_anchor_sha256"):
                raise ValueError("Expert must use its graph's sealed reference and pinned training configuration")
            _assert_run_corpus_unchanged(rid,run_training)
        elif graph_context:
            if typ!="trunk" or (not dense and not graph_flex) or not new_run_flag or resume_flag or resume_run_id:
                raise ValueError("Graph training must start a fresh supported run")
            rid,rdir_active,run_training=_create_fresh_run(t,ah)
            from corpus_builder import atomic_json
            raw=json.loads((rdir_active/"run.json").read_text())
            raw["graph_run"]=graph_context
            raw["corpus_ref"]=graph_context["dataset_ref"]
            if graph_context["dataset_ref"].startswith("upload:"):raw["corpus_upload_id"]=graph_context["dataset_ref"]
            atomic_json(rdir_active/"run.json",raw)
            atomic_json(rdir_active/"graph-workflow.json",workflow)
            resumed=bool(graph_resume)
        elif resume_run_id:
            rid, rdir_active, run_training = ensure_active_run(resume_run_id=resume_run_id)
            resumed = True
            server_state.event("Coordinator", f"Resumed existing run {rid}")
        elif resume_flag:
            rid, rdir_active, run_training = ensure_active_run()
            resumed = True
            server_state.event("Coordinator", f"Resumed active run {rid}")
        else:
            active_dir = active_run_dir()
            starts_experiment = typ in ("trunk", "baseline")
            isolate = new_run_flag or (
                starts_experiment and run_has_artifacts(active_dir)
            )
            if isolate:
                previous = server_state.active_run_id
                rid, rdir_active, run_training = ensure_active_run(fresh=True)
                server_state.event(
                    "Coordinator",
                    f"Created fresh run {rid}" + (f" (previous run {previous} left untouched)" if previous and previous != rid else ""),
                )
            else:
                rid, rdir_active, run_training = ensure_active_run()
                resumed = run_has_artifacts(rdir_active)
        if (resumed or resume_flag) and not resume_run_id and not graph_resume:
            _assert_run_corpus_unchanged(rid, run_training)
        default_steps = {
            "trunk": run_training["hyperparameters"]["steps"]["trunk"],
            "expert": run_training["hyperparameters"]["steps"]["expert"],
            "baseline": config.baseline_steps(run_training),
        }[typ]
        steps = explicit_steps if "steps" in d else default_steps
        if type(steps) is not int or not 1 <= steps <= 500_000:
            raise ValueError("Steps: 1–500000")
        start_run_info = {"run_id": rid, "resumed": bool(resumed), "node": name, "type": typ, "slot": slot, "strategy":current_plan["strategy"], "requested_type":requested}
        if not graph_context:record_run_corpus_ref(rdir_active)
        run_training_copy = copy.deepcopy(run_training)
        precision_val = graph_resume["precision"] if graph_resume else server_state.settings["hardware"].get("precision", "auto")
        prep_key=secrets.token_hex(12)
        server_state.preparing_jobs[prep_key]={"node":name,"run_id":rid,"training":run_training_copy,"type":typ}
    try:
        # Prepare BPE tokenizer and dataset manifest outside server_state.lock so /api/state stays responsive.
        if server_state.nodes.get(name,{}).get("protocol",1)<corpus_worker_protocol(run_training_copy):
            return {"error":f"Pinned corpus requires worker protocol {corpus_worker_protocol(run_training_copy)}"},409
        if graph_resume:
            import graph_resume as continuation
            continuation.stage_source(graph_resume,rdir_active)
        token_product=pin_token_preparation(run_training_copy,rdir_active,product=exact_product)
        if token_product is None and (run_training_copy.get("tokenizer") or {}).get("type", "byte") == "bpe":
            prepare_run_tokenizer(run_training_copy, rdir_active)
        run_ah = config.arch_hash(run_training_copy)
        pinned=_pin_run_architecture(rid,run_training_copy)
        label_expected=f"expert{slot}" if typ=="expert" else typ
        if not any(st["id"]==label_expected and st["type"]==typ for st in pinned["plan"]["stages"]):
            raise ValueError("Requested training stage is incompatible with pinned architecture")
        job_id = f"j-{next(server_state._job_seq):06d}-{secrets.token_hex(6)}"
        job_artifacts = {
            "trunk": f"/api/runs/{rid}/trunk",
            "upload": f"/api/runs/{rid}/upload?name={label}",
        }
        if (run_training_copy.get("tokenizer") or {}).get("type", "byte") == "bpe":
            job_artifacts["tokenizer"] = f"/api/runs/{rid}/tokenizer"
        dataset_manifest = None
        if is_prepared_corpus(run_training_copy):
            tok_hash = tokenizer_sha256_for_run(run_training_copy, run_dir=rdir_active)
            dataset_manifest = corpus_tokens.build_manifest(
                run_training_copy,
                tok_hash,
                shard_index=architecture.specialist_shard(run_training_copy,slot) if typ=="expert" else 0 if dense or run_training_copy["model"]["arch_type"]=="flexolmo" else slot,
                shard_count=architecture.data_shard_count(run_training_copy),
            )
            canonical = {k: v for k, v in dataset_manifest.items() if k != "shard_index"}
            raw = json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
            with server_state.lock:
                path = rdir_active / "dataset-manifest.json"
                if path.exists() and path.read_bytes() != raw:
                    raise ValueError("This run already has a different dataset manifest. Start a new run.")
                if not path.exists():
                    tmp = path.with_suffix(".tmp")
                    tmp.write_bytes(raw)
                    os.replace(tmp, path)
                meta_file = rdir_active / "run.json"
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                meta["dataset_manifest_id"] = dataset_manifest["manifest_id"]
                meta["dataset_manifest_sha256"] = hashlib.sha256(raw).hexdigest()
                meta["corpus_sha256"] = meta["dataset_manifest_sha256"]
                tmp = meta_file.with_name(".run.json.manifest.tmp")
                tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                os.replace(tmp, meta_file)
        else:
            job_artifacts["corpus"] = f"/api/runs/{rid}/corpus"
        resume_requested = bool(resume_flag or resume_run_id)
        if typ=="trunk" and run_training_copy["model"]["arch_type"]=="flexolmo" and any(rdir_active.glob("expert*.pt")):
            raise ValueError("FlexOlmo public anchor is sealed by existing specialists; start a new run to train it further.")
        missing_resume = False
        if graph_resume:
            job_artifacts["resume"]=f"/api/runs/{rid}/resume-source"
        elif resume_requested:
            ckpt_path = rdir_active / f"{label}.pt"
            if ckpt_path.is_file():
                job_artifacts["resume"] = f"/api/runs/{rid}/checkpoint?name={label}"
            else:
                missing_resume = True
        job_payload = {
            "job_id": job_id,
            "run_id": rid,
            "type": typ,
            "slot": slot,
            "steps": steps,
            "resume": bool("resume" in job_artifacts),
            "arch_hash": run_ah,
            "architecture_manifest":pinned,
            "partition_stage":next(st for st in pinned["plan"]["stages"] if st["id"]==label_expected),
            "training": run_training_copy,
            "precision": precision_val,
            "shard": {"index": architecture.specialist_shard(run_training_copy,slot), "count": architecture.data_shard_count(run_training_copy)} if typ == "expert" else None,
            "artifacts": job_artifacts,
            "private_swarm": bool(server_state.settings["network"].get("private_swarm", False)),
        }
        if graph_context:
            import graph_resume as continuation
            identity=continuation.data_identity(load_run_meta(rid),rdir_active,run_training_copy,
                tokenizer_sha256_for_run(run_training_copy,run_dir=rdir_active))
            if graph_resume and identity!=graph_resume["data_identity"]:
                raise ValueError("Child run dataset/tokenizer differs from parent checkpoint")
            job_payload["graph_recipe"]={k:copy.deepcopy(graph_context[k]) for k in ("optimizer","scheduler")}
            job_payload["graph_recipe"]["data_identity"]=identity
            if graph_flex:
                job_payload["graph_recipe"]["flexolmo"]=True
                if graph_specialist:
                    job_payload["graph_recipe"]["anchor_sha256"]=load_run_meta(rid)["graph_anchor_sha256"]
            if graph_resume:
                job_payload["graph_recipe"]["resume"]={k:graph_resume[k] for k in ("sha256","step","device_type","precision","torch_version")}
                job_payload["graph_recipe"]["resume"]["run_id"]=graph_resume["artifact"]["run_id"]
                job_payload["graph_recipe"]["resume"]["revision"]=graph_resume["artifact"]["revision"]
        if dataset_manifest is not None:
            job_payload["dataset_manifest"] = dataset_manifest
        if token_product is not None:job_payload["token_preparation"]=token_product
        with server_state.lock:
            if not server_state.settings["roles"]["coordinator"]:
                return {"error": "This instance's coordinator role is disabled"}, 409
            if pipeline_id and on_queued is None and ((server_state.pipeline or {}).get("id") != pipeline_id or (server_state.pipeline or {}).get("status") != "running"):
                return {"error": "Pipeline is no longer running"}, 409
            if server_state.active_run_id != rid or server_state.settings["training"] != classic_before:
                return {"error": "Configuration changed during job preparation; review and start again"}, 409
            if graph_context and server_state.nodes.get(name,{}).get("protocol",1)<min_graph_protocol:
                return {"error":f"Graph training requires worker protocol {min_graph_protocol}"},409
            if server_state.settings["workers"].get(name) != pref:
                return {"error": "Worker assignment changed during job preparation; retry"}, 409
            import server_corpus
            if name in server_state.active or name in server_state.jobs or server_state.merge_running or server_corpus.worker_busy(name):
                return {"error": "Worker or merge is busy"}, 409
            if any((f"expert{j['slot']}" if j["type"] == "expert" else j["type"]) == label for j in [*server_state.jobs.values(), *server_state.active.values()]):
                return {"error": "This part of the model is already training"}, 409
            event_id = job_events.begin("training", job_id=job_id, run_id=rid, node=name, type=typ, slot=slot,
                                        steps=steps, dense=dense, pipeline_id=pipeline_id, resume=job_payload["resume"])
            job_payload["event_id"] = event_id
            if pipeline_id:
                job_payload["pipeline_id"] = pipeline_id
            start_run_info.update(job_id=job_id, event_id=event_id)
            server_state.jobs[name] = job_payload
            if on_queued:
                on_queued(start_run_info)
        if missing_resume:
            server_state.event(
                name,
                f"Resume requested for {label}, but {label}.pt does not exist in {rid}; starting fresh",
                "WARN",
            )
            server_state.worker_errors.pop(name, None)
            server_state.event(name, f"Job queued: {typ}, Slot {slot}, {steps} steps", category="worker", code="job_queued", run_id=rid, job_id=job_id)
        return start_run_info, 200
    finally:
        with server_state.lock:
            server_state.preparing_jobs.pop(prep_key,None)


def _available_enabled_workers_locked(training=None, *, min_protocol=1, require_slot=True):
    """Return enabled, online, idle worker names (caller holds server_state.lock)."""
    now = time.time()
    t=training if training is not None else server_state.settings["training"]
    out = []
    for wn, pref in server_state.settings.get("workers", {}).items():
        if not pref.get("enabled"):
            continue
        roles = server_state.settings["roles"]
        if wn == server_state.local_worker_name and (not roles["worker"] or roles["worker_target"] != "local" or server_state.inference_lock.locked()):
            continue
        experts = t["experts"]
        if require_slot and experts and (type(pref.get("slot")) is not int or not 0 <= pref["slot"] < len(experts)):
            continue
        node_info = server_state.nodes.get(wn)
        if not node_info or now - node_info.get("seen", 0) >= 15:
            continue
        import server_corpus
        if wn in server_state.active or wn in server_state.jobs or server_corpus.worker_busy(wn):
            continue
        if node_info.get("protocol",1)<min_protocol:continue
        if core.model_backends.worker_error(t,node_info):continue
        if not t["experts"] and node_info.get("protocol",1)<7:
            continue
        if node_info.get("protocol",1)<corpus_worker_protocol(t):
            continue
        if t["model"]["arch_type"]=="custom" and node_info.get("protocol",1)<4:
            continue
        if node_info.get("protocol",1)<3 and config.arch_hash(t)!=server_state.DEFAULT_ARCH_HASH:
            continue
        out.append(wn)
    return out


def pipeline_snapshot():
    with server_state.lock:
        if not isinstance(server_state.pipeline, dict):
            return None
        return copy.deepcopy(server_state.pipeline)


def _pipeline_terminal(pipe):
    job_events.finish(pipe.get("event_id"), pipe["status"], run_id=pipe.get("run_id"), job_id=pipe.get("id"), message=pipe.get("error") or pipe.get("stage"), completed_stages=len(pipe.get("completed_stages", [])))


def stop_pipeline(reason="Stopped by user"):
    stopped = False
    with server_state.lock:
        pipe = server_state.pipeline
        if isinstance(pipe, dict) and pipe.get("status") == "running":
            pipe["status"] = "stopped"
            pipe["stage"] = "stopped"
            pipe["error"] = str(reason)
            pipe["remaining_experts"] = []
            pipe["dispatched_experts"] = {}
            pipe["finished_at"] = time.time()
            _pipeline_terminal(pipe)
            stopped = True
    if stopped:
        server_state.event("Coordinator", f"Pipeline stopped: {reason}")
    return stopped


def _cancel_failed_graph_specialists_locked(pipe):
    """Cancel only unclaimed stages of this failed graph; active jobs finish normally."""
    if not (pipe.get("graph_context") or {}).get("assignment"):return
    for worker,job in list(server_state.jobs.items()):
        if job.get("pipeline_id")==pipe["id"]:
            server_state.jobs.pop(worker)
            cancel_queued_job(job,"FlexOlmo graph failed before dispatch")


def _dispatch_pipeline_experts():
    """Dispatch queued pipeline expert slots across all currently free enabled workers."""
    to_queue = []
    with server_state.lock:
        pipe = server_state.pipeline
        if not isinstance(pipe, dict) or pipe.get("status") != "running" or pipe.get("stage") != "experts":
            return []
        graph_context=pipe.get("graph_context")
        assignment=(graph_context or {}).get("assignment")
        selected=load_run_meta(pipe["run_id"])["training"] if graph_context else server_state.settings["training"]
        current=architecture.manifest_for_training(selected)
        if pipe.get("partition_manifest_sha256") and current["manifest_sha256"]!=pipe["partition_manifest_sha256"]:
            pipe.update(status="failed",stage="failed",error="Selected architecture differs from pinned pipeline",finished_at=time.time())
            _cancel_failed_graph_specialists_locked(pipe)
            _pipeline_terminal(pipe)
            return []
        if assignment:
            if pipe["run_id"]!=server_state.active_run_id:
                pipe.update(status="failed",stage="failed",error="FlexOlmo pinned run changed",finished_at=time.time())
                _cancel_failed_graph_specialists_locked(pipe)
                _pipeline_terminal(pipe)
                return []
            free_workers=_available_enabled_workers_locked(selected,min_protocol=nodetorch_ops.GRAPH_FLEXOLMO_PROTOCOL,require_slot=False)
            for slot in pipe["remaining_experts"][:]:
                worker=assignment["experts"][slot]
                if worker in pipe["dispatched_experts"]:
                    # Same physical worker may receive multiple slots sequentially.
                    continue
                if worker not in free_workers:
                    pipe.update(status="failed",stage="failed",error=f"Assigned specialist worker {worker} is unavailable; no substitution",finished_at=time.time())
                    _cancel_failed_graph_specialists_locked(pipe)
                    _pipeline_terminal(pipe)
                    return []
                pipe["remaining_experts"].remove(slot)
                pipe["dispatched_experts"][worker]=slot
                to_queue.append((worker,slot,pipe.get("steps")))
                free_workers.remove(worker)
        else:
            free_workers = _available_enabled_workers_locked()
            while free_workers and pipe["remaining_experts"]:
                worker = free_workers.pop(0)
                slot = pipe["remaining_experts"].pop(0)
                pipe["dispatched_experts"][worker] = slot
                to_queue.append((worker, slot, pipe.get("steps")))
    dispatched = []
    for worker, slot, steps in to_queue:
        payload = {"type": "expert", "node": worker, "slot": slot}
        if steps is not None:
            payload["steps"] = int(steps)
        try:
            body, code = enqueue_training_job(payload,pipeline_id=pipe["id"],
                training_override=selected if assignment else None,graph_context=graph_context if assignment else None)
        except (ValueError,OSError,RuntimeError) as ex:
            body,code={"error":str(ex)},409
        if code >= 400:
            err = body.get("error", f"Failed to queue expert{slot} on {worker}")
            with server_state.lock:
                if server_state.pipeline is pipe and pipe.get("status") == "running":
                    pipe["status"] = "failed"
                    pipe["stage"] = "failed"
                    pipe["error"] = err
                    pipe["dispatched_experts"].pop(worker, None)
                    pipe["finished_at"] = time.time()
                    _cancel_failed_graph_specialists_locked(pipe)
                    _pipeline_terminal(pipe)
            server_state.event("Coordinator", f"Pipeline failed queueing expert{slot}: {err}", "ERROR")
            return dispatched
        dispatched.append({"worker": worker, "slot": slot, "run_id": body.get("run_id")})
    return dispatched


def start_pipeline(*, steps=None, new_run=False, resume=False, resume_run_id=None, no_merge=False, experts_only=False, training_override=None, graph_context=None, workflow=None, worker=None):
    """Start an automated training pipeline (trunk -> all experts -> merge, or experts_only)."""
    with server_state.lock:
        if not server_state.settings["roles"]["coordinator"]:
            raise RuntimeError("This instance's coordinator role is disabled")
        existing = server_state.pipeline
        if isinstance(existing, dict) and existing.get("status") == "running":
            raise RuntimeError("A training pipeline is already running. Wait for it or run 'tns stop' first.")
        if server_state.merge_running or server_state.active or server_state.jobs:
            raise RuntimeError("Jobs or merge are currently running. Wait or run 'tns stop' before starting a pipeline.")
        selected=training_override if training_override is not None else server_state.settings["training"]
        if graph_context and (server_state.preparing_jobs or server_state.inference_lock.locked()):raise RuntimeError("Wait for active jobs or inference")
        graph_resume=(graph_context or {}).get("resume")
        assignment=(graph_context or {}).get("assignment")
        min_proto=(nodetorch_ops.GRAPH_FLEXOLMO_PROTOCOL if assignment else nodetorch_ops.GRAPH_RESUME_PROTOCOL if graph_resume else nodetorch_ops.GRAPH_PROTOCOL) if graph_context else 1
        free_workers = _available_enabled_workers_locked(selected,min_protocol=min_proto,require_slot=not bool(assignment))
        if worker:free_workers=[n for n in free_workers if n==worker]
        if not free_workers:
            raise ValueError("No online enabled worker available. Run 'tns preflight' or 'tns worker enable local --slots all' first.")
        partition=architecture.manifest_for_training(selected)["plan"]
        slots=[st["slot"] for st in partition["stages"] if st["type"]=="expert"]
        n_exp=len(slots)
        if experts_only and not slots:raise ValueError("Native dense has no expert stages")
        first_stage=next((st for st in partition["stages"] if not st["depends_on"] and not st.get("optional")),None)
        if not first_stage:raise ValueError("No executable initial training stage")
        pid = f"p-{next(server_state._job_seq):06d}-{secrets.token_hex(6)}"

    if experts_only:
        rdir = active_run_dir()
        if rdir is None or not (rdir / "trunk.pt").exists():
            raise RuntimeError("Train the trunk first before starting experts.")
        with server_state.lock:
            if not server_state.settings["roles"]["coordinator"]:
                raise RuntimeError("This instance's coordinator role is disabled")
            server_state.pipeline = {
                "id": pid,
                "event_id": job_events.begin("pipeline", job_id=pid, run_id=server_state.active_run_id, total_stages=n_exp, experts=n_exp, experts_only=True, no_merge=True),
                "status": "running",
                "stage": "experts",
                "run_id": server_state.active_run_id,
                "completed_stages": [],
                "remaining_experts":list(slots),
                "partition_strategy":partition["strategy"],
                "partition_manifest_sha256":architecture.manifest_for_training(selected)["manifest_sha256"],
                "dispatched_experts": {},
                "no_merge": True,
                "steps": int(steps) if steps is not None else None,
                "new_run": False,
                "resume": bool(resume),
                "resume_run_id": resume_run_id,
                "started_at": time.time(),
                "finished_at": None,
                "error": None,
            }
        dispatched = _dispatch_pipeline_experts()
        snap = pipeline_snapshot()
        if snap and snap.get("status") == "failed":
            raise RuntimeError(snap.get("error") or "Failed to dispatch experts")
        server_state.event("Coordinator", f"Expert batch {pid} started for {n_exp} expert(s)")
        return {"pipeline": snap, "dispatched": dispatched}

    trunk_payload = {"type": first_stage["type"], "node": free_workers[0]}
    if steps is not None:
        trunk_payload["steps"] = int(steps)
    if new_run:
        trunk_payload["new_run"] = True
    if resume:
        trunk_payload["resume"] = True
    if resume_run_id:
        trunk_payload["resume_run_id"] = str(resume_run_id)
        trunk_payload["resume"] = True

    def _install_pipeline(body):
        server_state.pipeline = {
            "id": pid,
            "event_id": job_events.begin("pipeline", job_id=pid, run_id=body.get("run_id"), total_stages=1+n_exp+int(not no_merge and any(st["type"]=="merge" for st in partition["stages"])), experts=n_exp, dense=not n_exp, no_merge=bool(no_merge or not any(st["type"]=="merge" for st in partition["stages"]))),
            "status": "running",
            "stage": "trunk",
            "run_id": body.get("run_id"),
            "completed_stages": [],
            "remaining_experts":list(slots),
            "partition_strategy":partition["strategy"],
            "partition_manifest_sha256":architecture.manifest_for_training(selected)["manifest_sha256"],
            "dispatched_experts": {},
            "no_merge": bool(no_merge or not any(st["type"]=="merge" for st in partition["stages"])),
            "steps": int(steps) if steps is not None else None,
            "new_run": bool(new_run),
            "resume": bool(resume or resume_run_id or graph_resume),
            "resume_run_id": graph_resume["artifact"]["run_id"] if graph_resume else resume_run_id,
            "started_at": time.time(),
            "finished_at": None,
            "error": None,
        }

        if graph_context:
            server_state.pipeline["graph_context"]=graph_context

    body, code = enqueue_training_job(trunk_payload, pipeline_id=pid, on_queued=_install_pipeline,
        training_override=training_override,graph_context=graph_context,workflow=workflow)
    if code >= 400:
        raise RuntimeError(body.get("error", f"Failed to start trunk ({code})"))
    rid = body.get("run_id")
    server_state.event("Coordinator", f"Pipeline {pid} started (run={rid}, experts={n_exp}, merge={not no_merge})")
    return {"pipeline": pipeline_snapshot(), "run_id": rid, "trunk": body}


def advance_pipeline(completed_job=None, error=None, worker_name=None):
    """Advance the active pipeline state machine after a worker job or merge finishes."""
    trigger_merge = False
    dispatch_experts = False
    with server_state.lock:
        pipe = server_state.pipeline
        if not isinstance(pipe, dict) or pipe.get("status") != "running":
            return
        if not completed_job or completed_job.get("pipeline_id") != pipe.get("id"):
            return
        if error:
            pipe["status"] = "failed"
            pipe["stage"] = "failed"
            pipe["error"] = str(error)[:500]
            pipe["remaining_experts"] = []
            pipe["dispatched_experts"] = {}
            pipe["finished_at"] = time.time()
            _cancel_failed_graph_specialists_locked(pipe)
            _pipeline_terminal(pipe)
            server_state.event("Coordinator", f"Pipeline {pipe['id']} failed: {pipe['error']}", "ERROR")
            return

        job_type = (completed_job or {}).get("type")
        stage = pipe.get("stage")

        if stage == "trunk" and job_type == "trunk":
            if "trunk" not in pipe["completed_stages"]:
                pipe["completed_stages"].append("trunk")
            if pipe["remaining_experts"]:
                pipe["stage"] = "experts"
                dispatch_experts = True
            elif pipe.get("no_merge"):
                pipe["status"] = "completed"
                pipe["stage"] = "done"
                pipe["finished_at"] = time.time()
                _pipeline_terminal(pipe)
                server_state.event("Coordinator", f"Pipeline {pipe['id']} completed")
            else:
                pipe["stage"] = "merge"
                trigger_merge = True
        elif stage == "experts" and job_type == "expert":
            slot = (completed_job or {}).get("slot")
            if worker_name:
                pipe["dispatched_experts"].pop(worker_name, None)
            if slot is not None:
                label = f"expert{slot}"
                if label not in pipe["completed_stages"]:
                    pipe["completed_stages"].append(label)
            if pipe["remaining_experts"]:
                dispatch_experts = True
            elif not pipe["dispatched_experts"]:
                if pipe.get("no_merge"):
                    pipe["status"] = "completed"
                    pipe["stage"] = "done"
                    pipe["finished_at"] = time.time()
                    _pipeline_terminal(pipe)
                    server_state.event("Coordinator", f"Pipeline {pipe['id']} completed")
                else:
                    pipe["stage"] = "merge"
                    trigger_merge = True
        elif stage == "merge" and job_type == "merge":
            if "merge" not in pipe["completed_stages"]:
                pipe["completed_stages"].append("merge")
            pipe["status"] = "completed"
            pipe["stage"] = "done"
            pipe["finished_at"] = time.time()
            _pipeline_terminal(pipe)
            server_state.event("Coordinator", f"Pipeline {pipe['id']} completed (merged)")

    if dispatch_experts:
        if stage=="trunk" and (pipe.get("graph_context") or {}).get("assignment"):
            try:
                from corpus_store import hash_file
                from corpus_builder import atomic_json
                folder=run_dir_for(pipe["run_id"])
                digest=hash_file(folder/"trunk.pt")[0]
                if completed_job.get("checkpoint_sha256")!=digest:
                    raise ValueError("Reference bytes differ from the committed worker receipt")
                with server_state.lock:
                    if server_state.pipeline is not pipe or pipe.get("status")!="running":return
                    raw=json.loads((folder/"run.json").read_text())
                    raw["graph_anchor_sha256"]=digest
                    atomic_json(folder/"run.json",raw)
            except (OSError,ValueError,RuntimeError) as ex:
                with server_state.lock:
                    if server_state.pipeline is pipe and pipe.get("status")=="running":
                        pipe.update(status="failed",stage="failed",error=f"Could not pin sealed reference: {ex}",finished_at=time.time())
                        _pipeline_terminal(pipe)
                return
        _dispatch_pipeline_experts()
    elif trigger_merge:
        pinned_training=load_run_meta(pipe["run_id"])["training"] if pipe.get("graph_context") else None
        body, code = enqueue_training_job({"type": "merge"}, pipeline_id=pipe["id"],training_override=pinned_training)
        if code >= 400:
            err = body.get("error", f"Failed to start merge ({code})")
            with server_state.lock:
                pipe = server_state.pipeline
                if isinstance(pipe, dict) and pipe.get("status") == "running":
                    pipe["status"] = "failed"
                    pipe["stage"] = "failed"
                    pipe["error"] = err
                    pipe["finished_at"] = time.time()
                    _pipeline_terminal(pipe)
            server_state.event("Coordinator", f"Pipeline failed starting merge: {err}", "ERROR")


# ---------------------------------------------------------------------------
# Persistent per-run evaluation (run/<run_id>/eval.json) & live eval helpers
# ---------------------------------------------------------------------------

EVAL_FILE = "eval.json"


def _perplexity(loss):
    return round(math.exp(min(float(loss), 50.0)), 4)


def load_run_eval(run_id):
    """Load persisted run/<run_id>/eval.json, or return None if absent/unreadable."""
    try:
        rdir = run_dir_for(run_id)
    except ValueError:
        return None
    path = rdir / EVAL_FILE
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def save_run_eval(run_id, payload):
    """Atomically persist evaluation metrics into run/<run_id>/eval.json."""
    rdir = run_dir_for(run_id)
    if not rdir.is_dir():raise ValueError("Run no longer exists")
    path = rdir / EVAL_FILE
    tmp = rdir / f".{EVAL_FILE}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def evaluate_run_variants(run_id, *, variants=None, save=True):
    """Pin validation data and run for the whole evaluation, not only GPU forward."""
    with server_state.lock:
        meta=load_run_meta(run_id)
        if meta.get("imported"):
            return {"run_id":run_id,"warnings":["Imported model has no pinned training validation dataset"],"val_losses":{},"available_models":inference.available(run_dir_for(run_id),training=meta["training"])}
        if meta.get("posttraining"):
            saved=load_run_eval(run_id) or {}
            return {**saved,"run_id":run_id,"warnings":["Posttraining reports matched held-out evaluation from the original job"],"available_models":inference.available(run_dir_for(run_id),training=meta["training"])}
        key=secrets.token_hex(12)
        server_state.evaluating_runs[key]={"run_id":run_id,"training":meta["training"]}
    try:
        return _evaluate_run_variants(run_id,variants=variants,save=save)
    finally:
        with server_state.lock:
            server_state.evaluating_runs.pop(key,None)


def _evaluate_run_variants(run_id, *, variants=None, save=True):
    meta = load_run_meta(run_id)
    training = meta["training"]
    rdir = run_dir_for(run_id)
    avail = [m["id"] for m in inference.available(rdir, training=training)]
    warnings = []
    if variants is None:
        targets = list(avail)
    elif isinstance(variants, str):
        targets = [variants]
    else:
        targets = [str(v).strip() for v in variants if str(v).strip()]

    missing = [v for v in targets if v not in avail]
    for mv in missing:
        warnings.append(f"Variant '{mv}' is not available in run {run_id} (available: {', '.join(avail) or 'none'}).")
    targets = [v for v in targets if v in avail]

    existing = load_run_eval(run_id) or {}
    val_losses = dict(existing.get("val_losses") or {})
    perplexities = dict(existing.get("perplexities") or {})

    if not targets:
        if not avail:
            warnings.append(f"No trained checkpoints found in run {run_id}.")
        return {
            "run_id": run_id,
            "timestamp": existing.get("timestamp") or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "arch_hash": meta.get("arch_hash") or config.arch_hash(training),
            "val_losses": val_losses,
            "perplexities": perplexities,
            "gate": existing.get("gate"),
            "accepted_experts": existing.get("accepted_experts"),
            "summary": existing.get("summary") or "",
            "available_models": avail,
            "warnings": warnings,
        }

    try:
        if (training.get("tokenizer") or {}).get("type", "byte") == "bpe":
            prepare_run_tokenizer(training, rdir)
        sh = shards(training, run_dir=rdir)
        val = core.join_shards(v for _, v in sh)
    except Exception as ex:
        warnings.append(f"Could not load validation corpus for run {run_id}: {ex}")
        return {
            "run_id": run_id,
            "timestamp": existing.get("timestamp") or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "arch_hash": meta.get("arch_hash") or config.arch_hash(training),
            "val_losses": val_losses,
            "perplexities": perplexities,
            "gate": existing.get("gate"),
            "accepted_experts": existing.get("accepted_experts"),
            "summary": existing.get("summary") or "",
            "available_models": avail,
            "warnings": warnings,
        }

    mdev, _ = merge_device()
    if training["model"]["arch_type"] in ("qwen3","flexolmo") and str(mdev).startswith("vulkan"):
        warnings.append("Reference model evaluation uses CPU because Vulkan is not verified")
        mdev="cpu"
    hp = training["hyperparameters"]
    ctx_len = training["model"]["ctx_len"]
    eval_rounds = hp["eval_rounds"]
    eval_bs = hp["eval_batch_size"]
    seed = hp["seed"]

    with server_state.inference_lock:
        for v in targets:
            trunk, experts, router, _ = inference.load_variant(rdir, v, training=training)
            trunk = trunk.eval().to(mdev)
            experts = [e.eval().to(mdev) for e in experts]
            router = router.eval().to(mdev) if router is not None else None
            loss = core.evaluate(
                lambda x, _t=trunk, _e=experts, _r=router: core.logits(_t, x, _e, _r),
                val,
                mdev,
                n=eval_rounds,
                batch_size=eval_bs,
                ctx_len=ctx_len,
                seed=seed,
            )
            val_losses[v] = round(float(loss), 6)
            perplexities[v] = _perplexity(loss)

    doc = {
        "run_id": run_id,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "arch_hash": meta.get("arch_hash") or config.arch_hash(training),
        "val_losses": val_losses,
        "perplexities": perplexities,
        "gate": existing.get("gate"),
        "accepted_experts": existing.get("accepted_experts"),
        "summary": existing.get("summary") or f"Evaluated {len(targets)} variant(s): {', '.join(targets)}",
    }
    if save and val_losses:
        save_run_eval(run_id, doc)
    return {**doc, "available_models": avail, "warnings": warnings}


# ---------------------------------------------------------------------------
# Managed corpus uploads (training_data / "uploads"; legacy RUN / "uploads")
#
# Uploaded corpora are registered under stable IDs so the agent can refer to
# them as "upload:<id>" instead of raw host filesystem paths.
# ---------------------------------------------------------------------------

UPLOADS_DIRNAME = "uploads"
UPLOADS_INDEX_NAME = "index.json"
UPLOADS_ACTIVE_NAME = "active.json"
_UPLOAD_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_SAMPLE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
CORPUS_REF_HINT = "Use 'upload:<id>' or 'sample:<id>' from 'tns files list' (or 'bundled'); raw filesystem paths are not accepted."


def uploads_dir():
    return config.training_data_dir(server_state.RUN.parent) / UPLOADS_DIRNAME


def legacy_uploads_dir():
    return server_state.RUN / UPLOADS_DIRNAME


def _upload_dirs():
    # Keep old files in place: older frozen run paths may still refer to them.
    return (uploads_dir(), legacy_uploads_dir())


def _ensure_uploads_dir():
    d = uploads_dir()
    d.mkdir(parents=True, exist_ok=True)
    if d.is_symlink():
        raise ValueError("Managed uploads directory may not be a symlink")
    try:
        os.chmod(d, 0o700)
    except OSError:
        pass
    return d


def _write_private_bytes(path, data):
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{secrets_token()}.tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
    except Exception:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    os.replace(tmp, path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def secrets_token():
    import secrets as _secrets
    return _secrets.token_hex(4)


def sanitize_upload_filename(name):
    """Return a safe basename for an uploaded corpus (never directory components)."""
    raw = str(name or "").replace("\\", "/")
    base = raw.rsplit("/", 1)[-1].strip()
    base = "".join(ch for ch in base if ch.isprintable() and ch not in '<>:"|?*')
    base = base.strip().strip(".")
    if not base:
        base = "corpus.txt"
    return base[:180]


def valid_upload_id(upload_id):
    return (
        isinstance(upload_id, str)
        and ".." not in upload_id
        and bool(_UPLOAD_ID_RE.match(upload_id))
    )


def _load_uploads_index(directory=None):
    if directory is None:
        items = {}
        for folder in reversed(_upload_dirs()):
            items.update({it["id"]: it for it in _load_uploads_index(folder)})
        return list(items.values())
    if directory.is_symlink():
        raise ValueError("Managed uploads directory may not be a symlink")
    idx = directory / UPLOADS_INDEX_NAME
    if not idx.is_file():
        return []
    try:
        data = json.loads(idx.read_text(encoding="utf-8"))
    except Exception:
        return []
    items = data.get("uploads") if isinstance(data, dict) else data
    if not isinstance(items, list):
        return []
    out = []
    for it in items:
        if isinstance(it, dict) and valid_upload_id(it.get("id")):
            out.append(it)
    return out


def _save_uploads_index(items, directory=None):
    d = _ensure_uploads_dir() if directory is None else directory
    payload = {"uploads": list(items)}
    _write_private_bytes(d / UPLOADS_INDEX_NAME, (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))


def upload_file_path(upload_id):
    if not valid_upload_id(upload_id):
        raise ValueError(f"Invalid upload id. {CORPUS_REF_HINT}")
    for folder in _upload_dirs():
        path = folder / f"{upload_id}.txt"
        if path.is_file() and not path.is_symlink() and not folder.is_symlink():
            return path
        path=folder/f"{upload_id}.jsonl"
        if path.is_file() and not path.is_symlink() and not folder.is_symlink():return path
    return uploads_dir() / f"{upload_id}.txt"


def get_upload(upload_id):
    if not valid_upload_id(upload_id):
        return None
    for it in _load_uploads_index():
        if it.get("id") == upload_id:
            return dict(it)
    return None


def register_upload(raw, filename=""):
    """Store raw corpus bytes as a managed upload and return its public metadata."""
    import secrets as _secrets
    if not isinstance(raw, (bytes, bytearray)):
        raise ValueError("Upload content must be bytes")
    raw = bytes(raw)
    d = _ensure_uploads_dir()
    items = _load_uploads_index(d)
    known = {it["id"] for it in _load_uploads_index()}
    while True:
        uid = "up-" + _secrets.token_hex(6)
        if uid not in known and not (d / f"{uid}.txt").exists():
            break
    sha = hashlib.sha256(raw).hexdigest()
    entry = {
        "id": uid,
        "ref": f"upload:{uid}",
        "filename": sanitize_upload_filename(filename),
        "bytes": len(raw),
        "sha256": sha,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    suffix=".jsonl" if entry["filename"].lower().endswith(".jsonl") else ".txt"
    _write_private_bytes(d / (uid+suffix), raw)
    items.append(entry)
    _save_uploads_index(items)
    return dict(entry)


def delete_upload(upload_id,*,force=False):
    if not valid_upload_id(upload_id):
        raise ValueError(f"Invalid upload id. {CORPUS_REF_HINT}")
    if get_upload(upload_id) is None:
        raise ValueError(f"Unknown upload: upload:{upload_id}")
    fp = upload_file_path(upload_id)
    import server_data
    server_data.guard_removal("upload:"+upload_id,fp,kind="upload",force=force)
    for folder in _upload_dirs():
        items = _load_uploads_index(folder)
        keep = [it for it in items if it.get("id") != upload_id]
        if len(keep) == len(items):
            continue
        (folder / f"{upload_id}.txt").unlink(missing_ok=True)
        (folder / f"{upload_id}.jsonl").unlink(missing_ok=True)
        _save_uploads_index(keep, folder)
    active = _load_active_corpus_ref()
    if active and active.get("ref") == f"upload:{upload_id}":
        _clear_active_corpus_ref()
    return True


def _load_active_corpus_ref():
    p = next((folder / UPLOADS_ACTIVE_NAME for folder in _upload_dirs()
              if (folder / UPLOADS_ACTIVE_NAME).is_file() and not folder.is_symlink()), None)
    if p is None:
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None
    return data if isinstance(data, dict) and isinstance(data.get("ref"), str) else None


def _save_active_corpus_ref(record):
    d = _ensure_uploads_dir()
    _write_private_bytes(d / UPLOADS_ACTIVE_NAME, (json.dumps(record, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))


def _clear_active_corpus_ref():
    for folder in _upload_dirs():
        if not folder.is_symlink():
            (folder / UPLOADS_ACTIVE_NAME).unlink(missing_ok=True)


def set_active_corpus_ref(ref, *, filename, sha256, size):
    _save_active_corpus_ref({
        "ref": ref,
        "filename": filename,
        "sha256": sha256,
        "bytes": int(size),
        "activated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })


def active_managed_corpus(training=None):
    """Return metadata of the managed upload/sample currently used as local corpus, or None.

    The record only counts while the local corpus file still matches the recorded sha256,
    the local data provider is selected, and no shard directory overrides the corpus.
    """
    t = training or server_state.settings["training"]
    rec = _load_active_corpus_ref()
    if not rec:
        return None
    if is_prepared_corpus(t):
        return None
    sdir = shards_dir_path(t)
    if sdir is not None and (sdir / dataset.MANIFEST_NAME).is_file():
        return None
    ref = rec.get("ref", "")
    if ref.startswith("upload:"):
        uid = ref.split(":", 1)[1]
        if not valid_upload_id(uid) or get_upload(uid) is None:
            return None
        selected=upload_file_path(uid)
    elif ref.startswith("sample:"):
        try:selected=config.sample_path(ref.split(":",1)[1])
        except (ValueError,KeyError):return None
    else:
        return None
    try:
        actual=corpus_path(t).resolve()
        if selected.resolve()!=actual:
            # The legacy upload endpoint deliberately copies into a standalone
            # corpus path. Keep its explicit receipt, but never confuse two
            # different managed paths merely because the contents match.
            import server_data
            if server_data.is_library_path(actual):return None
        current = corpus_sha256(t)
    except Exception:
        return None
    if not current or current != rec.get("sha256"):
        return None
    return dict(rec)


def list_managed_files():
    """List managed uploads and bundled samples without exposing host filesystem paths."""
    t = server_state.settings["training"]
    active = active_managed_corpus(t)
    active_ref = active.get("ref") if active else ""
    uploads = []
    for it in _load_uploads_index():
        uid = it["id"]
        fp = upload_file_path(uid)
        if not fp.is_file():
            continue
        ref = f"upload:{uid}"
        uploads.append({
            "ref": ref,
            "filename": sanitize_upload_filename(it.get("filename")),
            "bytes": int(it.get("bytes") or fp.stat().st_size),
            "sha256": str(it.get("sha256") or ""),
            "created_at": str(it.get("created_at") or ""),
            "active": ref == active_ref,
        })
    samples = []
    for smp in config.list_samples():
        ref = f"sample:{smp['id']}"
        samples.append({
            "ref": ref,
            "name": smp["id"],
            "filename": f"{smp['id']}.txt",
            "description": smp.get("description", ""),
            "bytes": smp.get("bytes", 0),
            "active": ref == active_ref,
        })
    return {
        "uploads": uploads,
        "samples": samples,
        "files": uploads + samples,
        "active_ref": active_ref or None,
        "corpus_source": t["corpus"]["source"],
    }


def parse_corpus_ref(ref):
    """Parse 'upload:<id>', bare 'up-<hex>', 'sample:<id>' or 'bundled'. Rejects paths."""
    text = str(ref or "").strip()
    if not text:
        raise ValueError(f"Missing corpus reference. {CORPUS_REF_HINT}")
    if text == "bundled" or text == "sample:bundled":
        return "sample", config.STARTER_SAMPLE
    if text.startswith("sample:"):
        sid = text[len("sample:"):]
        if ".." in sid or not _SAMPLE_ID_RE.match(sid):
            raise ValueError(f"Invalid sample reference '{text}'. {CORPUS_REF_HINT}")
        return "sample", sid
    if text.startswith("upload:"):
        uid = text[len("upload:"):]
    elif text.startswith("up-"):
        uid = text
    else:
        raise ValueError(f"Unsupported corpus reference '{text}'. {CORPUS_REF_HINT}")
    if not valid_upload_id(uid):
        raise ValueError(f"Invalid upload reference '{text}'. {CORPUS_REF_HINT}")
    return "upload", uid


def activate_corpus_ref(ref):
    """Activate a managed upload or bundled sample as the local training corpus."""
    kind, ident = parse_corpus_ref(ref)
    out_ref = f"{kind}:{ident}"
    source = "upload" if kind == "upload" else "bundled"
    import server_data
    with server_state.lock:
        bound = server_data.bind_locked(out_ref, {})
    result = {**bound, "corpus_source": source}
    if kind == "upload":
        result["upload_id"] = out_ref
    else:
        result["sample"] = ident
    return result


def record_run_corpus_ref(rdir):
    """Record corpus_upload_id / corpus_ref in run.json when a managed corpus is active."""
    if rdir is None:
        return
    meta_file = Path(rdir) / "run.json"
    if not meta_file.is_file():
        return
    try:
        active = active_managed_corpus()
        data = json.loads(meta_file.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return
        # Never overwrite the provenance of a frozen run on explicit resume
        # merely because a different corpus is selected in the editor now.
        if not active or (data.get("corpus_sha256") and active.get("sha256") != data["corpus_sha256"]):
            return
        before = json.dumps(data, sort_keys=True)
        ref = active.get("ref") if active else ""
        if ref.startswith("upload:"):
            data["corpus_upload_id"] = ref
            data["corpus_ref"] = ref
            data["corpus_filename"] = active.get("filename", "")
            data["corpus_sha256"] = active.get("sha256") or data.get("corpus_sha256", "")
        elif ref.startswith("sample:"):
            data.pop("corpus_upload_id", None)
            data["corpus_ref"] = ref
        else:
            data.pop("corpus_upload_id", None)
            if str(data.get("corpus_ref", "")).startswith(("upload:", "sample:")):
                data.pop("corpus_ref", None)
        if json.dumps(data, sort_keys=True) == before:
            return
        tmp = meta_file.with_name(".run.json.corpus.tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, meta_file)
    except Exception as ex:
        server_state.event("Coordinator", f"Could not record corpus reference in run.json: {ex}", "WARN")
