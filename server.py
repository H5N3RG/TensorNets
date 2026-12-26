"""Coordinator and control panel:  python server.py --host <Tailscale-IP>"""
import argparse
import hashlib
import itertools
import copy
import json
import os
import re
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
import urllib.error
import urllib.request
from urllib.parse import urlparse
from flask import Flask, Response, request, send_file
from waitress import create_server
import torch
import torch.nn as nn
import numpy as np
import agent
import agent_auth
import broker
import config
import core
import dataset
import eventlog
import inference
import pairing
import radar
import tokenizer

ROOT = Path(__file__).parent
RUN = ROOT / "run"
RUN.mkdir(exist_ok=True)
TOKEN = os.environ.get("TN_TOKEN") or config.token()
logs = eventlog.EventLog(secret=TOKEN)
DEFAULT_ARCH_HASH = config.arch_hash(config.default_training())
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,80}$")
_job_seq = itertools.count(1)


# ---------------------------------------------------------------------------
# Per-run persistence: run/<run_id>/metrics.jsonl and run/<run_id>/logs.jsonl
# ---------------------------------------------------------------------------

_persist_lock = threading.Lock()
_persist_state = {"log_run_id": None, "hydrated": False}
METRICS_FILE = "metrics.jsonl"
LOGS_FILE = "logs.jsonl"
_JSONL_MAX_BYTES = 8_000_000
_JSONL_KEEP_LINES = 20_000


def _persist_dir_for(run_id):
    """Directory that holds per-run metrics/logs (legacy flat runs live directly in run/)."""
    if not run_id:
        return None
    try:
        return run_dir_for(run_id)
    except ValueError:
        return None


def _append_jsonl(path, record):
    """Append one JSON object as a line, flushing to disk; cap the file when it grows huge."""
    line = json.dumps(record, ensure_ascii=False) + chr(10)
    with _persist_lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        try:
            if path.stat().st_size > _JSONL_MAX_BYTES:
                lines = path.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
                tmp = path.with_name(path.name + ".tmp")
                tmp.write_text("".join(lines[-_JSONL_KEEP_LINES:]), encoding="utf-8")
                os.replace(tmp, path)
        except OSError:
            pass


def read_jsonl(path):
    out = []
    try:
        if not path.is_file():
            return out
        with _persist_lock:
            raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return out
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict):
            out.append(obj)
    return out


def _run_exists(run_id):
    if run_id == "legacy":
        return has_legacy_files() or (RUN / METRICS_FILE).is_file() or (RUN / LOGS_FILE).is_file()
    try:
        valid_run_id(run_id)
    except ValueError:
        return False
    return (RUN / run_id / "run.json").is_file()


def latest_persisted_run_id(filename):
    """Most recent run (by creation time, then name) that has the given persisted file."""
    best = None
    for r in list_runs():
        rdir = _persist_dir_for(r["run_id"])
        if rdir is None or not (rdir / filename).is_file():
            continue
        key = (str(r.get("created_at") or ""), r["run_id"])
        if best is None or key > best[0]:
            best = (key, r["run_id"])
    return best[1] if best else None


def _log_target_run_id():
    """Run that new log entries are persisted to: the active run, else the most recent run."""
    if active_run_id is not None:
        return active_run_id
    if _persist_state["log_run_id"] and _run_exists(_persist_state["log_run_id"]):
        return _persist_state["log_run_id"]
    runs = list_runs()
    if not runs:
        return None
    best = max(runs, key=lambda r: (str(r.get("created_at") or ""), r["run_id"]))
    return best["run_id"]


def event(source, message, level="INFO"):
    entry = logs.add(level, source, message)
    try:
        rid = _log_target_run_id()
        rdir = _persist_dir_for(rid)
        if rdir is not None and rdir.is_dir():
            _persist_state["log_run_id"] = rid
            _append_jsonl(rdir / LOGS_FILE, {**entry, "run_id": rid})
    except Exception:
        pass
    return entry


def read_run_logs(run_id):
    rdir = _persist_dir_for(run_id)
    if rdir is None:
        return []
    return read_jsonl(rdir / LOGS_FILE)


def curves_from_metrics(records):
    """Replay persisted metric records into the {name: [[step, loss], ...]} curve shape.

    Mirrors curve(): a step that does not advance the series starts a new segment.
    """
    out = {}
    for rec in records:
        try:
            name = str(rec["name"])
            step = int(rec["step"])
            loss = round(float(rec["loss"]), 4)
        except (KeyError, TypeError, ValueError):
            continue
        c = out.setdefault(name, [])
        if c and step <= c[-1][0]:
            c.clear()
        c.append([step, loss])
    return out


def load_run_metrics(run_id):
    rdir = _persist_dir_for(run_id)
    records = read_jsonl(rdir / METRICS_FILE) if rdir is not None else []
    return records, curves_from_metrics(records)


def restore_persisted_history():
    """On startup, restore loss curves and recent logs of the active/most recent run."""
    restored = {"metrics_run_id": None, "logs_run_id": None}
    try:
        rid = active_run_id if active_run_id is not None else None
        if rid is None or not ((_persist_dir_for(rid) or RUN) / METRICS_FILE).is_file():
            rid = latest_persisted_run_id(METRICS_FILE) or rid
        if rid is not None:
            _, loaded = load_run_metrics(rid)
            if loaded:
                with lock:
                    if not curves:
                        curves.update(loaded)
                        restored["metrics_run_id"] = rid
        lrid = active_run_id if active_run_id is not None else None
        if lrid is None or not ((_persist_dir_for(lrid) or RUN) / LOGS_FILE).is_file():
            lrid = latest_persisted_run_id(LOGS_FILE) or lrid
        if lrid is not None:
            entries = read_run_logs(lrid)
            if entries and not logs.read(0)["events"]:
                for e in entries[-1000:]:
                    logs.add(e.get("level", "INFO"), e.get("source", ""), e.get("message", ""))
                restored["logs_run_id"] = lrid
            _persist_state["log_run_id"] = lrid
    except Exception:
        pass
    _persist_state["hydrated"] = True
    return restored


settings = config.load()
active_address = {"bind_host": settings["network"]["bind_host"], "port": settings["network"]["port"]}
active = {}
worker_errors = {}
merge_running = False
worker_runtime = {"phase": "starting", "target": None}
# Preserve the legacy local worker identifier so saved assignments still match.
local_worker_name = f"{socket.gethostname()} (lokal)"
pair_window = {}
pair_lock = threading.Lock()
inference_lock = threading.Lock()
lock = threading.Lock()
nodes, jobs, curves, result = {}, {}, {}, {"status": "Not merged yet."}
active_run_id = None


# Phase 3: worker capability reports
_CAP_BACKENDS = {"cuda", "rocm", "xpu", "mps", "cpu"}
coordinator_capabilities = None


def clean_capabilities(raw):
    """Sanitize a worker capability report; return None if absent or invalid."""
    if not isinstance(raw, dict):
        return None
    out = {}
    backend = raw.get("backend")
    if isinstance(backend, str) and backend.lower() in _CAP_BACKENDS:
        out["backend"] = backend.lower()
    for k in ("device", "device_name", "torch_version", "device_error"):
        v = raw.get(k)
        if isinstance(v, str):
            out[k] = v[:120]
    for k in ("vram_gb", "ram_gb"):
        v = raw.get(k)
        if v is None:
            out[k] = None
        elif isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v < 1_000_000:
            out[k] = round(float(v), 2)
    for k in ("cpu_count", "device_count", "protocol"):
        v = raw.get(k)
        if type(v) is int and 0 <= v <= 1_000_000:
            out[k] = v
    prec = raw.get("precision_supported", raw.get("precision"))
    if isinstance(prec, list):
        out["precision_supported"] = [p for p in prec if p in ("fp32", "bf16", "fp16")][:3]
    avail = raw.get("available_backends")
    if isinstance(avail, list):
        out["available_backends"] = [b for b in avail if isinstance(b, str) and b in _CAP_BACKENDS][:5]
    return out or None


def store_capabilities(name, d):
    """Attach sanitized capabilities from a worker message to nodes[name] (caller holds lock)."""
    caps = clean_capabilities(d.get("capabilities")) if isinstance(d, dict) else None
    if caps is not None and name in nodes:
        nodes[name]["capabilities"] = caps
    return caps


def own_capabilities():
    global coordinator_capabilities
    if coordinator_capabilities is None:
        try:
            coordinator_capabilities = core.collect_capabilities(settings["hardware"].get("device", "auto"))
        except Exception as ex:
            coordinator_capabilities = {"backend": "cpu", "device": "cpu", "device_error": str(ex)}
    return coordinator_capabilities


def corpus_path(training=None):
    t = training or settings["training"]
    rel = t["corpus"]["path"]
    p = Path(rel)
    return p if p.is_absolute() else ROOT / p


def shards_dir_path(training=None):
    t = training or settings["training"]
    rel = (t.get("corpus") or {}).get("shards_dir") or ""
    if not rel:
        return None
    p = Path(rel)
    return p if p.is_absolute() else ROOT / p


def corpus_sha256(training=None):
    sdir = shards_dir_path(training)
    if sdir is not None and (sdir / dataset.MANIFEST_NAME).is_file():
        return hashlib.sha256((sdir / dataset.MANIFEST_NAME).read_bytes()).hexdigest()
    p = corpus_path(training)
    if not p.is_file():
        return ""
    return hashlib.sha256(p.read_bytes()).hexdigest()


def corpus_ready(training=None):
    t = training or settings["training"]
    sdir = shards_dir_path(t)
    if sdir is not None and (sdir / dataset.MANIFEST_NAME).is_file():
        return True
    p = corpus_path(t)
    min_b = t["corpus"]["min_bytes"]
    return p.is_file() and p.stat().st_size >= min_b


def has_legacy_files():
    return any(RUN.glob("*.pt")) or (RUN / "merged.safetensors").is_file()


def valid_run_id(value):
    if not isinstance(value, str) or value in (".", "..") or not _RUN_ID_RE.match(value):
        raise ValueError("Invalid run_id")
    return value


def run_dir_for(run_id):
    if run_id == "legacy":
        return RUN
    valid_run_id(run_id)
    return RUN / run_id


def load_run_meta(run_id):
    if run_id == "legacy":
        t = config.default_training()
        return {
            "run_id": "legacy",
            "arch_hash": DEFAULT_ARCH_HASH,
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
    if RUN.is_dir():
        for d in sorted(RUN.iterdir(), key=lambda p: p.name, reverse=True):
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
            "arch_hash": DEFAULT_ARCH_HASH,
            "created_at": "",
            "legacy": True,
        })
    return runs


def detect_initial_run():
    global active_run_id
    want_hash = config.arch_hash(settings["training"])
    for r in list_runs():
        if r["arch_hash"] == want_hash:
            active_run_id = r["run_id"]
            return active_run_id
    active_run_id = None
    return None


def active_run_dir():
    if active_run_id is None:
        return None
    return run_dir_for(active_run_id)


def ensure_active_run():
    """Return (run_id, run_dir, training) for the active config, creating run/<run_id>/ if needed."""
    global active_run_id
    training = config.validate_training(settings["training"])
    ah = config.arch_hash(training)
    if active_run_id is not None:
        try:
            meta = load_run_meta(active_run_id)
            if meta["arch_hash"] == ah:
                rdir = run_dir_for(active_run_id)
                rdir.mkdir(parents=True, exist_ok=True)
                return active_run_id, rdir, meta["training"]
        except ValueError:
            pass
    ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    base_id = f"{ts}-{ah[:8]}"
    run_id = base_id
    suffix = 2
    while (RUN / run_id).exists():
        run_id = f"{base_id}-{suffix}"
        suffix += 1
    rdir = RUN / run_id
    rdir.mkdir(parents=True, exist_ok=False)
    meta = {
        "run_id": run_id,
        "arch_hash": ah,
        "training": training,
        "corpus_sha256": corpus_sha256(),
        "created_at": ts,
    }
    (rdir / "run.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    active_run_id = run_id
    event("Coordinator", f"Created run {run_id} ({config.arch_summary(training)})")
    return run_id, rdir, training


def allowed_upload_names(training):
    n_experts = len(training["experts"])
    return {"trunk", "baseline", *(f"expert{i}" for i in range(n_experts))}


def num_experts():
    return len(settings["training"]["experts"])


detect_initial_run()
restore_persisted_history()


def shards(training=None, *, run_dir=None):
    t = training or settings["training"]
    n = len(t["experts"])
    hp = t["hyperparameters"]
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
    with lock:
        want = (settings.get("hardware") or {}).get("merge_device", "auto")
        precision = (settings.get("hardware") or {}).get("precision", "auto")
    dev = core.resolve_device_or_cpu(want, log=lambda m: event("Merge", m, "WARN"), purpose=f"Merge device {want!r}")
    return dev, precision


def merge(run_id):
    try:
        result.clear()
        mdev, mprec = merge_device()
        mprec_resolved, mnote = core.resolve_precision(mprec, mdev)
        event("Merge", f"Merge and evaluation on {mdev} ({core.backend_of(mdev)}), precision {mprec_resolved}" + (f" ({mnote})" if mnote else ""))
        result["device"] = mdev
        result["status"] = "Evaluating experts …"
        event("Merge", "Evaluating experts against the trunk")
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
            event("Merge", f"Expert {i}: Loss {a:.4f} → {b:.4f}; {'accepted' if b < a else 'rejected'}")
            if b < a:
                good.append(e)
                good_slots.append(i)
        result["gate"] = gate
        val = core.join_shards(v for _, v in sh)
        tr = core.join_shards(t for t, _ in sh)
        router = None
        if len(good) > 1:
            result["status"] = "Training router …"
            event("Merge", "Training router for accepted experts")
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
        result["stamm"] = core.evaluate(lambda x: core.logits(trunk, x), val, mdev, n=eval_rounds, batch_size=eval_bs, ctx_len=ctx_len, seed=seed)
        result["merged"] = core.evaluate(lambda x: core.logits(trunk, x, good, router), val, mdev, n=eval_rounds, batch_size=eval_bs, ctx_len=ctx_len, seed=seed)
        base = rdir / "baseline.pt"
        if base.exists():
            m = core.unpack(
                core.baseline_model(training),
                base.read_bytes(),
                expected_training=training,
                label="baseline.pt",
            ).eval().to(mdev)
            tr_m, exps, rtr = core.baseline_parts(m, n_experts)
            result["baseline"] = core.evaluate(lambda x: core.logits(tr_m, x, exps, rtr), val, mdev, n=eval_rounds, batch_size=eval_bs, ctx_len=ctx_len, seed=seed)
        result["snapshot"] = inference.export_merged(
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
        result["status"] = f"Done: {len(good)} experts accepted; Safetensors saved."
        event("Merge", result["status"])
    except Exception as ex:
        result["status"] = f"Error: {ex}"
        event("Merge", str(ex), "ERROR")


def curve(name, step, loss, run_id=None):
    with lock:
        c = curves.setdefault(name, [])
        if c and step <= c[-1][0]:
            c.clear()
        c.append([step, round(loss, 4)])
        rid = run_id or active_run_id
    try:
        rdir = _persist_dir_for(rid)
        if rdir is not None:
            rdir.mkdir(parents=True, exist_ok=True)
            _append_jsonl(rdir / METRICS_FILE, {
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
    global merge_running
    try:
        merge(run_id)
    finally:
        with lock:
            merge_running = False


app = Flask(__name__, static_folder=None)

BROKER_TOKEN = os.environ.get("TN_BROKER_TOKEN") or config.broker_token()
broker_service = broker.BrokerService(
    token=BROKER_TOKEN,
    heartbeat_interval_s=settings["broker"].get("heartbeat_interval_s", 15),
    lease_ttl_s=settings["broker"].get("lease_ttl_s", 300),
    offline_timeout_s=settings["broker"].get("offline_timeout_s", 60),
    on_event=lambda msg, lvl="INFO": event("Broker", msg, lvl),
)
def _on_radar_outbound_approved(link):
    """Automatically wire an approved Broker or Coordinator outbound link without manual tokens."""
    target_url = link.get("target_address", "")
    resolved = link.get("resolved_role", "")
    if not target_url:
        return
    if resolved == "broker":
        with lock:
            brk = dict(settings["broker"])
            urls = list(brk.get("urls") or [])
            if target_url not in urls:
                urls.append(target_url)
            brk["urls"] = urls
            brk["active_index"] = urls.index(target_url)
            brk["enabled"] = True
            updated = {**settings, "broker": config.validate_broker(brk)}
            config.save(updated)
            settings["broker"] = updated["broker"]
        event("Radar", f"Linked Broker {target_url} via peer credentials (no manual token required)")
    elif resolved == "coordinator":
        addr = target_url.removeprefix("http://").removeprefix("https://")
        with lock:
            roles = dict(settings["roles"])
            if roles.get("worker") and (not roles.get("coordinator") or link.get("target_role") == "coordinator"):
                roles["worker_target"] = "remote"
            updated = {**settings, "remote_address": addr, "roles": roles}
            config.save(updated)
            settings["remote_address"] = addr
            settings["roles"] = roles
        event("Radar", f"Linked remote Coordinator {addr} via peer credentials (no manual token required)")


def ensure_local_worker_registered():
    """Ensure the local machine appears in the worker roster whenever local worker mode is active."""
    caps = own_capabilities()
    with lock:
        roles = settings.get("roles") or {}
        if not (roles.get("coordinator") and roles.get("worker") and roles.get("worker_target") == "local"):
            return False
        changed = False
        if local_worker_name not in settings["workers"]:
            workers = {**settings["workers"], local_worker_name: {"slot": None, "enabled": False}}
            config.save({**settings, "workers": workers})
            settings["workers"] = workers
            changed = True
        existing = nodes.get(local_worker_name)
        if existing is None:
            nodes[local_worker_name] = {
                "device": settings["hardware"]["device"],
                "seen": 0,
                "protocol": 3,
                "local_worker": True,
                "capabilities": caps,
            }
        else:
            existing.setdefault("device", settings["hardware"]["device"])
            existing.setdefault("protocol", 3)
            existing["local_worker"] = True
            if not existing.get("capabilities"):
                existing["capabilities"] = caps
        return changed


def _peer_is_worker(peer):
    if not isinstance(peer, dict):
        return False
    if peer.get("requested_role") == "worker":
        return True
    roles = peer.get("roles") or {}
    return bool(roles.get("worker"))


def _clean_peer_worker_name(peer):
    raw = str(peer.get("name") or peer.get("instance_id") or "worker").strip()
    raw = "".join(ch if (32 <= ord(ch) < 127) else " " for ch in raw).strip()
    return (raw[:64] or str(peer.get("instance_id") or "worker")[:64])


def _sync_radar_peer_worker(peer):
    """Sync an inbound Radar peer's approval state into the Coordinator's worker roster."""
    if not isinstance(peer, dict):
        return
    inst_id = str(peer.get("instance_id") or "").strip()
    if not inst_id:
        return
    status = str(peer.get("status") or "")
    with lock:
        workers = dict(settings["workers"])
        existing_name = next((n for n, pref in workers.items() if pref.get("peer_id") == inst_id), None)

        if status == "approved" and _peer_is_worker(peer):
            addr = str(peer.get("address") or "").strip()
            endpoint = addr.removeprefix("http://").removeprefix("https://").rstrip("/")
            if not endpoint and peer.get("remote_ip"):
                endpoint = str(peer["remote_ip"])
            wname = existing_name
            if wname is None:
                base = _clean_peer_worker_name(peer)
                if base == local_worker_name or (base in workers and workers[base].get("peer_id") not in (None, inst_id)):
                    suffix = f" ({inst_id[-6:]})"
                    wname = f"{base[:64 - len(suffix)]}{suffix}"
                else:
                    wname = base
            prev = dict(workers.get(wname) or {"slot": None, "enabled": False})
            new_pref = {
                **prev,
                "slot": prev.get("slot"),
                "enabled": bool(prev.get("enabled", False)),
                "peer_id": inst_id,
                "radar_approved": True,
            }
            if endpoint:
                new_pref["endpoint"] = endpoint
            if workers.get(wname) != new_pref:
                workers[wname] = new_pref
                config.save({**settings, "workers": workers})
                settings["workers"] = workers
            caps = clean_capabilities(peer.get("capabilities"))
            cur_node = dict(nodes.get(wname) or {})
            if not cur_node.get("device"):
                dev = (caps or {}).get("device_name") or (caps or {}).get("backend") or "auto"
                cur_node["device"] = str(dev)[:80]
            cur_node.setdefault("seen", 0)
            cur_node.setdefault("protocol", 3)
            cur_node["peer_id"] = inst_id
            if caps and not cur_node.get("capabilities"):
                cur_node["capabilities"] = caps
            nodes[wname] = cur_node
        elif status in ("revoked", "banned", "rejected") and existing_name is not None:
            if existing_name in active:
                prev = dict(workers[existing_name])
                prev["enabled"] = False
                prev["radar_approved"] = False
                workers[existing_name] = prev
                config.save({**settings, "workers": workers})
                settings["workers"] = workers
                jobs.pop(existing_name, None)
            else:
                workers.pop(existing_name, None)
                config.save({**settings, "workers": workers})
                settings["workers"] = workers
                nodes.pop(existing_name, None)
                jobs.pop(existing_name, None)


def _sync_all_approved_radar_workers():
    for peer in radar_manager.list_approved_inbound_peers():
        _sync_radar_peer_worker(peer)


radar_manager = radar.RadarManager(
    get_config=lambda: copy.deepcopy(settings),
    save_config=config.save,
    on_event=lambda msg, lvl="INFO": event("Radar", msg, lvl),
    on_outbound_approved=_on_radar_outbound_approved,
    on_inbound_changed=_sync_radar_peer_worker,
)
_sync_all_approved_radar_workers()


def _lan_beacon_payload():
    with lock:
        inst = dict(settings.get("instance") or config.default_instance())
        roles = dict(settings["roles"])
        port = int(active_address.get("port") or settings["network"]["port"])
    caps = own_capabilities()
    return {
        "instance_id": inst["id"],
        "name": inst["name"],
        "port": port,
        "roles": {
            "coordinator": bool(roles.get("coordinator")),
            "worker": bool(roles.get("worker")),
            "broker": bool(roles.get("broker")),
        },
        "capabilities": {
            "backend": caps.get("backend", ""),
            "device_name": caps.get("device_name", ""),
            "vram_gb": caps.get("vram_gb", 0),
            "ram_gb": caps.get("ram_gb", 0),
        },
    }


lan_radar = radar.LanRadar(
    _lan_beacon_payload,
    port=settings.get("firewall", {}).get("lan_discovery_port", 8709),
    on_event=lambda msg, lvl="INFO": event("Radar", msg, lvl),
)

broker.register_broker_routes(
    app,
    broker_service,
    enabled_fn=lambda: bool(settings["roles"].get("broker", False)),
    peer_auth_fn=lambda pid, psec: radar_manager.verify_peer_request(pid, psec),
)


def aggregate_worker_capabilities():
    """Summarize aggregate capabilities of online workers known to this Coordinator."""
    now = time.time()
    with lock:
        total = len(settings["workers"])
        online_cnt = 0
        backends = set()
        precisions = set()
        total_vram = 0.0
        total_ram = 0.0
        for name in settings["workers"]:
            v = nodes.get(name, {})
            if now - v.get("seen", 0) < 15:
                online_cnt += 1
                caps = v.get("capabilities") or {}
                b = caps.get("backend")
                if b:
                    backends.add(str(b).lower())
                for p in caps.get("precision") or []:
                    precisions.add(str(p).lower())
                if caps.get("vram_gb"):
                    total_vram += float(caps["vram_gb"])
                if caps.get("ram_gb"):
                    total_ram += float(caps["ram_gb"])
    return {
        "worker_count": total,
        "online_workers": online_cnt,
        "backends": sorted(backends),
        "precisions": sorted(precisions),
        "total_vram_gb": round(total_vram, 2),
        "total_ram_gb": round(total_ram, 2),
        "protocol": 3,
    }


def _default_http_json(method, url, payload=None, headers=None, timeout=10):
    hdrs = dict(headers or {})
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as ex:
        raw = ex.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw) if raw.strip() else {"error": str(ex)}
        except ValueError:
            body = {"error": raw or str(ex)}
        return ex.code, body


class FederationClient:
    """Outbound Coordinator -> Broker client and lease-token registry."""

    def __init__(self, http_fn=None):
        self._lock = threading.RLock()
        self._http = http_fn or _default_http_json
        self.network_id = None
        self.registered_broker_url = ""
        self.last_heartbeat = None
        self.last_error = ""
        self.pending_leases = {}
        self.active_leases = {}
        self.requested_runs = {}
        self.lease_tokens = {}  # token -> {run_id, lease_id, expires_at}

    def _broker_endpoint(self):
        with lock:
            brk = dict(settings["broker"])
            url = config.active_broker_url(settings)
            net_name = brk.get("network_name") or socket.gethostname()
            adv = f"http://{settings['network']['advertise_host']}:{active_address['port']}"
        return url, brk, net_name, adv

    def is_configured(self):
        with lock:
            if not settings["roles"].get("coordinator"):
                return False
            brk = settings["broker"]
            if not brk.get("enabled"):
                return False
            url = config.active_broker_url(settings)
            tok = brk.get("token", "")
        if not url:
            return False
        if tok:
            return True
        return radar_manager.get_outbound_auth(url) is not None

    def _call(self, method, path, payload=None):
        url, brk, _, _ = self._broker_endpoint()
        if not url:
            raise ValueError("No active Broker URL is configured.")
        tok = brk.get("token", "")
        peer_auth = radar_manager.get_outbound_auth(url)
        headers = {}
        if peer_auth is not None:
            headers["X-Peer-Id"] = peer_auth[0]
            headers["X-Peer-Secret"] = peer_auth[1]
        elif tok:
            headers["X-Broker-Token"] = tok
        else:
            raise ValueError("Broker is not authenticated: connect via Radar & Firewall or configure a broker token.")
        full_url = f"{url}{path}"
        code, data = self._http(method, full_url, payload=payload, headers=headers)
        if code >= 400:
            msg = data.get("error", f"Broker HTTP {code}") if isinstance(data, dict) else f"Broker HTTP {code}"
            raise RuntimeError(msg)
        return data

    def register_lease_token(self, run_id, lease_id, token, expires_at=None):
        if not token or not run_id:
            return
        with self._lock:
            self.lease_tokens[token] = {
                "run_id": run_id,
                "lease_id": lease_id,
                "expires_at": expires_at or (time.time() + 3600),
            }

    def authorize_lease_token(self, run_id, provided_token):
        if not isinstance(provided_token, str) or not provided_token:
            return False
        now = time.time()
        with self._lock:
            for tok, info in list(self.lease_tokens.items()):
                if info.get("expires_at", 0) < now:
                    del self.lease_tokens[tok]
                    continue
                if info["run_id"] == run_id and secrets.compare_digest(tok.encode("utf-8"), provided_token.encode("utf-8")):
                    return True
        return False

    def register(self):
        url, brk, net_name, adv = self._broker_endpoint()
        payload = {
            "name": net_name,
            "advertise_url": adv,
            "inference_base_url": f"{adv}/v1",
            "inference_models": advertised_inference_models(),
            "capabilities": aggregate_worker_capabilities(),
            "share_capacity": bool(brk.get("share_capacity", True)),
            "max_concurrent_leases": int(brk.get("max_concurrent_leases", 2)),
        }
        with self._lock:
            if self.network_id and self.registered_broker_url == url:
                payload["network_id"] = self.network_id
        try:
            res = self._call("POST", "/api/broker/v1/networks/register", payload)
            with self._lock:
                self.network_id = res["network_id"]
                self.registered_broker_url = url
                self.last_heartbeat = time.time()
                self.last_error = ""
            event("Federation", f"Registered network {net_name} ({self.network_id}) with {url}")
            return res
        except Exception as ex:
            with self._lock:
                self.last_error = str(ex)
            raise

    def heartbeat(self):
        url, brk, _, adv = self._broker_endpoint()
        with self._lock:
            nid = self.network_id
            reg_url = self.registered_broker_url
        if not nid or reg_url != url:
            self.register()
            with self._lock:
                nid = self.network_id
        payload = {
            "advertise_url": adv,
            "inference_base_url": f"{adv}/v1",
            "inference_models": advertised_inference_models(),
            "capabilities": aggregate_worker_capabilities(),
            "share_capacity": bool(brk.get("share_capacity", True)),
            "max_concurrent_leases": int(brk.get("max_concurrent_leases", 2)),
        }
        try:
            res = self._call("POST", f"/api/broker/v1/networks/{nid}/heartbeat", payload)
        except Exception as ex:
            with self._lock:
                self.last_error = str(ex)
            raise
        pending = res.get("pending_leases") or []
        active_list = res.get("active_leases") or []
        with self._lock:
            self.last_heartbeat = time.time()
            self.last_error = ""
            self.pending_leases = {l["lease_id"]: l for l in pending}
            self.active_leases = {l["lease_id"]: l for l in active_list}
            for l in pending + active_list:
                self.register_lease_token(l.get("run_id"), l.get("lease_id"), l.get("lease_token"), l.get("expires_at"))
        if brk.get("auto_accept_leases"):
            for l in pending:
                try:
                    self.accept_lease(l["lease_id"])
                except Exception as ex:
                    event("Federation", f"Auto-accept failed for {l['lease_id']}: {ex}", "WARN")
        return res

    def request_run(self, *, training=None, requested_slots=None, resource_requirements=None, artifacts=None, include_requester=False):
        with lock:
            t_spec = training if training is not None else settings["training"]
        t_spec = config.validate_training(t_spec)
        with self._lock:
            nid = self.network_id or ""
        payload = {
            "requester_network_id": nid,
            "training": t_spec,
            "arch_hash": config.arch_hash(t_spec),
            "include_requester": bool(include_requester),
        }
        if requested_slots is not None:
            payload["requested_slots"] = requested_slots
        if resource_requirements is not None:
            payload["resource_requirements"] = resource_requirements
        if artifacts is not None:
            payload["artifacts"] = artifacts
        res = self._call("POST", "/api/broker/v1/runs/request", payload)
        with self._lock:
            self.requested_runs[res["run_id"]] = res
            for l in res.get("leases") or []:
                self.register_lease_token(res["run_id"], l.get("lease_id"), l.get("lease_token"), l.get("expires_at"))
        event("Federation", f"Requested federated run {res['run_id']} ({res.get('status')})")
        return res

    def accept_lease(self, lease_id):
        res = self._call("POST", f"/api/broker/v1/leases/{lease_id}/accept", {})
        lease = res.get("lease")
        if lease:
            with self._lock:
                self.pending_leases.pop(lease_id, None)
                self.active_leases[lease_id] = lease
                self.register_lease_token(lease.get("run_id"), lease_id, lease.get("lease_token"), lease.get("expires_at"))
        event("Federation", f"Accepted lease {lease_id}")
        return res

    def decline_lease(self, lease_id, reason=""):
        res = self._call("POST", f"/api/broker/v1/leases/{lease_id}/decline", {"reason": reason})
        with self._lock:
            self.pending_leases.pop(lease_id, None)
            self.active_leases.pop(lease_id, None)
        event("Federation", f"Declined lease {lease_id}")
        return res

    def report_lease_status(self, lease_id, status, metrics=None):
        payload = {"status": status}
        if metrics is not None:
            payload["metrics"] = metrics
        res = self._call("POST", f"/api/broker/v1/leases/{lease_id}/status", payload)
        lease = res.get("lease")
        if lease:
            with self._lock:
                if status in ("done", "failed"):
                    self.active_leases.pop(lease_id, None)
                else:
                    self.active_leases[lease_id] = lease
        return res

    def register_artifact(self, run_id, descriptor):
        return self._call("POST", f"/api/broker/v1/runs/{run_id}/artifacts", descriptor)

    def fetch_broker_runs(self):
        return self._call("GET", "/api/broker/v1/runs")

    def discover_inference_models(self):
        return self._call("GET", "/api/broker/v1/inference/models")

    def status(self):
        url, brk, net_name, _ = self._broker_endpoint()
        with self._lock:
            return {
                "configured": self.is_configured(),
                "broker_url": url,
                "network_name": net_name,
                "network_id": self.network_id,
                "registered": bool(self.network_id and self.registered_broker_url == url),
                "last_heartbeat": self.last_heartbeat,
                "last_error": self.last_error,
                "pending_leases": list(self.pending_leases.values()),
                "active_leases": list(self.active_leases.values()),
                "requested_runs": list(self.requested_runs.values()),
            }


federation = FederationClient()


def run_federation_loop(stop):
    """Periodic outbound heartbeat loop when Coordinator federation is enabled."""
    while not stop.is_set():
        if federation.is_configured():
            try:
                federation.heartbeat()
            except Exception as ex:
                event("Federation", f"Broker heartbeat error: {ex}", "WARN")
            with lock:
                interval = max(1, int(settings["broker"].get("heartbeat_interval_s", 15)))
            stop.wait(interval)
        else:
            stop.wait(2.0)
app.config["MAX_CONTENT_LENGTH"] = 50_000_000


def _handle_upload(rdir, run_id, training, name, raw):
    if name not in allowed_upload_names(training):
        return {"error": f"Invalid upload artifact name: {name}"}, 400
    meta, _ = core.inspect_checkpoint(raw)
    core.verify_checkpoint_arch(meta, training, label=f"{name}.pt")
    if meta is not None and run_id != "legacy" and meta.get("run_id") and meta["run_id"] != run_id:
        raise ValueError(f"Checkpoint run_id ({meta['run_id']}) does not match target run ({run_id}).")
    with lock:
        rdir.mkdir(parents=True, exist_ok=True)
        path = rdir / f"{name}.pt"
        tmp = rdir / f".{name}.tmp"
        tmp.write_bytes(raw)
        os.replace(tmp, path)
    event("Coordinator", f"Weights uploaded: {name} ({len(raw):,} Bytes)")
    return {}, 200


class H:
    def send(s, body, kind="application/json", code=200):
        if kind == "application/json":
            body = json.dumps(body).encode()
        return Response(body, status=code, content_type=kind, headers={
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
        })

    def handle_any(s):
        global merge_running, active_run_id
        u = urlparse(request.full_path)
        q = request.args
        if u.path == "/" and request.method == "GET":
            return s.send((ROOT / "ui.html").read_bytes(), "text/html; charset=utf-8")
        has_admin_token = secrets.compare_digest(request.headers.get("X-Token", "").encode(), TOKEN.encode())
        if not has_admin_token:
            is_worker_path = (
                u.path in ("/api/poll", "/api/heartbeat", "/api/progress", "/api/job-done", "/api/corpus", "/api/trunk", "/api/upload")
                or bool(re.match(r"^/api/runs/[^/]+/(corpus|trunk|tokenizer|upload)$", u.path))
            )
            peer_ok = is_worker_path and radar_manager.verify_peer_request(
                request.headers.get("X-Peer-Id", ""),
                request.headers.get("X-Peer-Secret", ""),
            )
            if not peer_ok:
                return s.send({"error": "Invalid token"}, code=403)

        # Match federation lease accept/decline endpoints: /api/federation/leases/<lease_id>/(accept|decline)
        lease_match = re.match(r"^/api/federation/leases/([^/]+)/(accept|decline)$", u.path)
        if lease_match:
            lid, action = lease_match.group(1), lease_match.group(2)
            if request.method != "POST":
                return s.send({"error": "Method not allowed"}, code=405)
            if not settings["roles"]["coordinator"]:
                return s.send({"error": "This instance's coordinator role is disabled"}, code=409)
            try:
                raw_body = request.get_data(cache=False)
                d = json.loads(raw_body) if raw_body.strip() else {}
                if action == "accept":
                    return s.send(federation.accept_lease(lid))
                return s.send(federation.decline_lease(lid, reason=d.get("reason", "")))
            except Exception as ex:
                return s.send({"error": str(ex)}, code=400)

        # Match run-scoped artifact endpoints: /api/runs/<run_id>/(corpus|trunk|tokenizer|upload)
        run_match = re.match(r"^/api/runs/([^/]+)/(corpus|trunk|tokenizer|upload)$", u.path)
        if run_match:
            rid, action = run_match.group(1), run_match.group(2)
            try:
                if not settings["roles"]["coordinator"]:
                    return s.send({"error": "This instance's coordinator role is disabled"}, code=409)
                if action in ("corpus", "trunk", "tokenizer") and request.method != "GET":
                    return s.send({"error": "Method not allowed"}, code=405)
                if action == "upload" and request.method != "POST":
                    return s.send({"error": "Method not allowed"}, code=405)
                meta = load_run_meta(rid)
                rdir = run_dir_for(rid)
                if action == "corpus":
                    if not corpus_ready(meta["training"]):
                        return s.send({"error": "Corpus missing"}, code=409)
                    return s.send(corpus_path(meta["training"]).read_bytes(), "application/octet-stream")
                if action == "trunk":
                    tpath = rdir / "trunk.pt"
                    if not tpath.exists():
                        return s.send({"error": "Trunk missing"}, code=409)
                    return s.send(tpath.read_bytes(), "application/octet-stream")
                if action == "tokenizer":
                    tkpath = rdir / "tokenizer.json"
                    if not tkpath.is_file():
                        return s.send({"error": "Tokenizer missing"}, code=409)
                    return s.send(tkpath.read_bytes(), "application/json")
                if action == "upload":
                    size = request.content_length or 0
                    if size < 0:
                        raise ValueError("Invalid length")
                    if size > 2_500_000_000:
                        return s.send({"error": "Request too large"}, code=413)
                    raw = request.get_data(cache=False)
                    body, code = _handle_upload(rdir, rid, meta["training"], q.get("name", ""), raw)
                    return s.send(body, code=code)
            except (ValueError, KeyError, TypeError) as ex:
                return s.send({"error": str(ex)}, code=400)
            except Exception as ex:
                event("Coordinator", f"{u.path}: {ex}", "ERROR")
                return s.send({"error": str(ex)}, code=500)

        get_paths = {"/api/logs", "/api/state", "/api/config", "/api/training", "/api/model", "/api/roles", "/api/corpus", "/api/trunk", "/api/schema", "/api/presets", "/api/samples", "/api/hardware", "/api/federation/status", "/api/federation/inference/models"}
        post_paths = {"/api/config", "/api/training", "/api/infer", "/api/roles", "/api/hardware", "/api/remote", "/api/join", "/api/worker", "/api/pair", "/api/poll", "/api/progress", "/api/heartbeat", "/api/job-done", "/api/start", "/api/upload", "/api/corpus-upload", "/api/presets/apply", "/api/corpus/sample", "/api/federation/config", "/api/federation/register", "/api/federation/runs/request"}
        put_paths = {"/api/training"}
        all_paths = get_paths | post_paths | put_paths
        if u.path not in all_paths:
            return s.send({"error": "Unknown endpoint"}, code=404)
        allowed = get_paths if request.method == "GET" else (put_paths if request.method == "PUT" else post_paths)
        if u.path not in allowed:
            return s.send({"error": "Method not allowed"}, code=405)

        try:
            size = request.content_length or 0
            if size < 0:
                raise ValueError("Invalid length")
            if size > 50_000_000:
                return s.send({"error": "Request too large"}, code=413)
            raw = request.get_data(cache=False)
            if u.path == "/api/logs":
                run_q = (q.get("run_id") or "").strip()
                if run_q:
                    if not _run_exists(run_q):
                        return s.send({"error": f"Unknown run: {run_q}"}, code=404)
                    entries = read_run_logs(run_q)
                    limit_q = q.get("limit")
                    if limit_q:
                        entries = entries[-max(1, min(5000, int(limit_q))):]
                    return s.send({
                        "epoch": logs.epoch,
                        "events": entries,
                        "entries": entries,
                        "cursor": logs.seq,
                        "dropped": 0,
                        "reset": False,
                        "latest": logs.seq,
                        "run_id": run_q,
                        "persisted": True,
                    })
                after = int(q.get("after", 0))
                if q.get("epoch") and q.get("epoch") != logs.epoch:
                    after = 0
                data = logs.read(after)
                if not data["events"] and after == 0:
                    rid = _log_target_run_id()
                    persisted = read_run_logs(rid) if rid else []
                    if persisted:
                        data = {**data, "events": persisted[-1000:], "run_id": rid, "persisted": True}
                return s.send(data)
            if u.path == "/api/roles":
                if request.method == "POST":
                    d = json.loads(raw)
                    coordinator = d["coordinator"]
                    worker = d["worker"]
                    broker_role = d.get("broker", settings["roles"].get("broker", False))
                    target = d.get("worker_target", d.get("target"))
                    device = d.get("device", settings["hardware"]["device"])
                    if (
                        type(coordinator) is not bool
                        or type(worker) is not bool
                        or type(broker_role) is not bool
                        or target not in ("local", "remote")
                    ):
                        raise ValueError("Invalid instance roles")
                    device = config.validate_device_pref(device, "device")
                    hw_extra = {}
                    if "precision" in d:
                        hw_extra["precision"] = config.validate_precision(d["precision"])
                    if "merge_device" in d:
                        hw_extra["merge_device"] = config.validate_device_pref(d["merge_device"], "merge_device")
                    if isinstance(d.get("hardware"), dict):
                        hw_extra = {**d["hardware"], **hw_extra}
                    if worker and target == "local" and not coordinator:
                        raise ValueError("A local worker requires the coordinator role; alternatively, choose a remote coordinator.")
                    with lock:
                        old_roles = settings["roles"]
                        old_dev = settings["hardware"]["device"]
                        updated_roles = {
                            "coordinator": coordinator,
                            "worker": worker,
                            "broker": broker_role,
                            "worker_target": target,
                        }
                        if old_roles["coordinator"] and not coordinator and (active or jobs or merge_running):
                            return s.send({"error": "Coordinator still has running or queued jobs"}, code=409)
                        if (
                            old_roles["worker"]
                            and old_roles["worker_target"] == "local"
                            and (not worker or target != "local" or device != old_dev)
                            and (local_worker_name in active or local_worker_name in jobs)
                        ):
                            return s.send({"error": "Local worker still has a job"}, code=409)
                        updated_hw = config.validate_hardware({"device": device, **hw_extra}, base=settings["hardware"])
                        updated_instance = dict(settings.get("instance", {}))
                        if isinstance(d.get("instance_name"), str) and d["instance_name"].strip():
                            updated_instance = config.validate_instance({"name": d["instance_name"].strip()}, base=updated_instance)
                        config.save({**settings, "roles": updated_roles, "hardware": updated_hw, "instance": updated_instance})
                        settings["roles"] = updated_roles
                        settings["hardware"] = updated_hw
                        settings["instance"] = updated_instance
                        if old_roles != updated_roles or old_dev != device:
                            event("Instance", f"Roles: Coordinator={coordinator}, Worker={worker}, Target={target}, Device={device}")
                    if not worker or target != "remote":
                        with pair_lock:
                            pair_window.clear()
                    if coordinator and worker and target == "local":
                        ensure_local_worker_registered()
                return s.send(role_status())
            if u.path == "/api/remote":
                d = json.loads(raw)
                host, port = pairing.endpoint(d["address"])
                address = f"{host}:{port}"
                url = "http://" + address
                supplied = d.get("token", "")
                if not isinstance(supplied, str):
                    raise ValueError("Invalid token")
                paired = pairing.load_worker()
                name = (paired or {}).get("name") or socket.gethostname()
                with lock:
                    role = dict(settings["roles"])
                    hw_dev = settings["hardware"]["device"]
                    if not role["worker"] or role["worker_target"] != "remote":
                        return s.send({"error": "Enable the worker role with a remote target"}, code=409)
                tok = supplied or ((paired or {}).get("token") if (paired or {}).get("server") == url else None)
                if tok:
                    if not valid_token(tok):
                        raise ValueError("Invalid cluster token")
                    # Confirm membership without polling for a job or starting training.
                    result_join = pairing.request(
                        host, port, "/api/join",
                        {"name": name, "port": active_address["port"], "device": hw_dev},
                        active_address["bind_host"], tok,
                    )
                    if not result_join.get("registered"):
                        raise ValueError("Coordinator did not confirm registration")
                    config.write_atomic(pairing.PAIR_FILE, json.dumps({"server": url, "token": tok, "name": name}) + "\n")
                with lock:
                    config.save({**settings, "remote_address": address})
                    settings["remote_address"] = address
                with pair_lock:
                    pair_window.clear()
                event("Instance", f"Remote coordinator {address}: {'Registration confirmed' if tok else 'Target saved'}")
                return s.send(role_status())
            if u.path not in {"/api/state", "/api/config", "/api/logs", "/api/training", "/api/schema", "/api/presets", "/api/samples", "/api/federation/status", "/api/federation/config", "/api/federation/inference/models"} and not settings["roles"]["coordinator"]:
                return s.send({"error": "This instance's coordinator role is disabled"}, code=409)
            if u.path == "/api/federation/status":
                with lock:
                    brk_role = bool(settings["roles"].get("broker", False))
                    brk_cfg = dict(settings["broker"])
                out_status = {
                    "broker_role_enabled": brk_role,
                    "broker_config": brk_cfg,
                    "broker_token": broker_service.token if brk_role else "",
                    "client": federation.status(),
                    "broker_networks": broker_service.list_networks() if brk_role else None,
                    "broker_runs": broker_service.list_runs() if brk_role else None,
                }
                return s.send(out_status)
            if u.path == "/api/federation/inference/models":
                if federation.is_configured():
                    try:
                        return s.send(federation.discover_inference_models())
                    except Exception as ex:
                        return s.send({"error": str(ex)}, code=502)
                with lock:
                    brk_role = bool(settings["roles"].get("broker", False))
                if brk_role:
                    return s.send(broker_service.list_inference_models())
                return s.send({
                    "networks": [],
                    "total_networks": 0,
                    "total_models": 0,
                    "note": "Not connected to a Broker and local Broker role is disabled",
                })
            if u.path == "/api/federation/config":
                d = json.loads(raw) if raw.strip() else {}
                if not isinstance(d, dict):
                    raise ValueError("Federation config must be a JSON object")
                with lock:
                    updated_brk = config.validate_broker(d, base=settings["broker"])
                    config.save({**settings, "broker": updated_brk})
                    settings["broker"] = updated_brk
                    broker_service.configure(
                        heartbeat_interval_s=updated_brk["heartbeat_interval_s"],
                        lease_ttl_s=updated_brk["lease_ttl_s"],
                        offline_timeout_s=updated_brk["offline_timeout_s"],
                    )
                event("Federation", f"Broker settings updated (enabled={updated_brk['enabled']}, share_capacity={updated_brk['share_capacity']})")
                return s.send({"broker": updated_brk, "client": federation.status()})
            if u.path == "/api/federation/register":
                try:
                    res = federation.register()
                    return s.send({"registration": res, "client": federation.status()})
                except Exception as ex:
                    return s.send({"error": str(ex)}, code=400)
            if u.path == "/api/federation/runs/request":
                d = json.loads(raw) if raw.strip() else {}
                if not isinstance(d, dict):
                    raise ValueError("Run request must be a JSON object")
                try:
                    res = federation.request_run(
                        training=d.get("training"),
                        requested_slots=d.get("requested_slots"),
                        resource_requirements=d.get("resource_requirements"),
                        artifacts=d.get("artifacts"),
                        include_requester=bool(d.get("include_requester", False)),
                    )
                    return s.send(res, code=201)
                except Exception as ex:
                    return s.send({"error": str(ex)}, code=400)
            if u.path == "/api/hardware":
                if request.method == "POST":
                    d = json.loads(raw) if raw.strip() else {}
                    if not isinstance(d, dict):
                        raise ValueError("Hardware update must be a JSON object")
                    hw_in = d.get("hardware") if isinstance(d.get("hardware"), dict) else {k: v for k, v in d.items() if k != "hardware"}
                    with lock:
                        updated_hw = config.validate_hardware(hw_in, base=settings["hardware"])
                        if updated_hw != settings["hardware"]:
                            config.save({**settings, "hardware": updated_hw})
                            settings["hardware"] = updated_hw
                            event("Instance", f"Hardware: device={updated_hw['device']}, precision={updated_hw['precision']}, merge_device={updated_hw['merge_device']}")
                with lock:
                    caps = own_capabilities()
                    return s.send({
                        "hardware": dict(settings["hardware"]),
                        "capabilities": caps,
                        "available_backends": caps.get("available_backends", []),
                        "resolved_device": core.resolve_device_or_cpu(settings["hardware"].get("device", "auto"), log=lambda m: None),
                        "resolved_merge_device": core.resolve_device_or_cpu(settings["hardware"].get("merge_device", "auto"), log=lambda m: None),
                    })
            if u.path == "/api/schema":
                with lock:
                    desc = config.schema_descriptor(settings)
                    desc["arch_hash"] = config.arch_hash(settings["training"])
                    return s.send(desc)
            if u.path == "/api/presets":
                with lock:
                    return s.send({
                        "presets": config.presets_info(),
                        "active": settings["training"].get("preset"),
                    })
            if u.path == "/api/presets/apply":
                d = json.loads(raw) if raw.strip() else {}
                if not isinstance(d, dict):
                    raise ValueError("Preset request must be a JSON object")
                name = d.get("name", d.get("preset"))
                if not isinstance(name, str) or not name.strip():
                    raise ValueError("Preset name is required")
                with lock:
                    if active or jobs or merge_running:
                        return s.send({"error": "Cannot change training configuration while jobs or merge are active"}, code=409)
                    updated = {**settings, "hardware": dict(settings["hardware"]), "workers": dict(settings["workers"])}
                    old_hash = config.arch_hash(settings["training"])
                    config.apply_preset(updated, name.strip())
                    config.save(updated)
                    settings["training"] = updated["training"]
                    settings["hardware"] = updated["hardware"]
                    settings["workers"] = updated["workers"]
                    new_hash = config.arch_hash(settings["training"])
                    if new_hash != old_hash:
                        active_run_id = None
                        curves.clear()
                        result.clear()
                        result["status"] = "Not merged yet."
                    event("Coordinator", f"Preset applied: {name.strip()} ({config.arch_summary(settings['training'])})")
                    t = settings["training"]
                    return s.send({
                        "training": t,
                        "arch_hash": new_hash,
                        "hardware": settings["hardware"],
                        "presets": config.list_presets(),
                        "active_run_id": active_run_id,
                        "summary": config.preset_summary(t),
                    })
            if u.path == "/api/samples":
                with lock:
                    samples = config.list_samples()
                    min_b = settings["training"]["corpus"]["min_bytes"]
                    for smp in samples:
                        smp["usable"] = smp["bytes"] >= min_b
                    return s.send({
                        "samples": samples,
                        "corpus_ready": corpus_ready(),
                        "corpus_source": settings["training"]["corpus"]["source"],
                    })
            if u.path == "/api/corpus/sample":
                d = json.loads(raw) if raw.strip() else {}
                if not isinstance(d, dict):
                    raise ValueError("Sample request must be a JSON object")
                sample_id = d.get("id", d.get("sample", config.STARTER_SAMPLE))
                src = config.sample_path(sample_id)
                data = src.read_bytes()
                min_b = settings["training"]["corpus"]["min_bytes"]
                max_b = settings["training"]["corpus"]["max_bytes"]
                if len(data) < min_b:
                    raise ValueError(f"Sample corpus must be at least {min_b:,} bytes")
                if len(data) > max_b:
                    raise ValueError(f"Sample corpus exceeds maximum size of {max_b:,} bytes")
                data.decode("utf-8")
                replace = q.get("replace") == "yes" or d.get("replace") is True
                with lock:
                    if jobs or active or merge_running:
                        return s.send({"error": "A job is running"}, code=409)
                    if corpus_ready() and not replace:
                        return s.send({"error": "Corpus already exists; confirm replacement"}, code=409)
                    rdir = active_run_dir()
                    if corpus_ready() and rdir is not None and any(rdir.glob("*.pt")):
                        return s.send({"error": "Weights already exist: do not change the corpus during an experiment"}, code=409)
                    dst = corpus_path()
                    if dst.resolve() == src.resolve():
                        pass
                    else:
                        temp = dst.parent / ".corpus-upload.tmp"
                        temp.write_bytes(data)
                        os.replace(temp, dst)
                    training = {**settings["training"], "corpus": {**settings["training"]["corpus"], "source": "bundled"}}
                    config.save({**settings, "training": training})
                    settings["training"] = training
                event("Coordinator", f"Starter corpus loaded: {sample_id} ({len(data):,} Bytes)")
                return s.send({"bytes": len(data), "sample": sample_id, "corpus_ready": corpus_ready(), "sha256": corpus_sha256()})
            if u.path == "/api/training":
                if request.method in ("POST", "PUT"):
                    d = json.loads(raw)
                    if not isinstance(d, dict):
                        raise ValueError("Training update must be a JSON object")
                    with lock:
                        if active or jobs or merge_running:
                            return s.send({"error": "Cannot change training configuration while jobs or merge are active"}, code=409)
                        preset_name = d.get("preset")
                        overrides = d.get("training") if isinstance(d.get("training"), dict) else {k: v for k, v in d.items() if k != "preset"}
                        if preset_name is not None and preset_name != settings["training"].get("preset"):
                            new_training = config.resolve_training(preset=preset_name, api_overrides=overrides or None)
                        else:
                            new_training = config.resolve_training(base=settings["training"], api_overrides=overrides or None)
                        old_hash = config.arch_hash(settings["training"])
                        new_hash = config.arch_hash(new_training)
                        new_n = len(new_training["experts"])
                        updated_workers = {}
                        for wn, wpref in settings["workers"].items():
                            wp = dict(wpref)
                            if wp.get("slot") is not None and wp["slot"] >= new_n:
                                wp["slot"] = None
                                wp["enabled"] = False
                            updated_workers[wn] = wp
                        updated = {**settings, "training": new_training, "workers": updated_workers}
                        config.save(updated)
                        settings["training"] = new_training
                        settings["workers"] = updated_workers
                        if new_hash != old_hash:
                            active_run_id = None
                            curves.clear()
                            result.clear()
                            result["status"] = "Not merged yet."
                        event("Coordinator", f"Training config updated: {config.arch_summary(new_training)} (preset={new_training['preset']})")
                with lock:
                    t = settings["training"]
                    return s.send({
                        "training": t,
                        "arch_hash": config.arch_hash(t),
                        "presets": config.list_presets(),
                        "active_run_id": active_run_id,
                    })
            if u.path == "/api/state":
                _sync_all_approved_radar_workers()
                with lock:
                    roster = {}
                    for n, pref in settings["workers"].items():
                        v = nodes.get(n, {})
                        if v and time.time() - v.get("seen", 0) >= 15 and not v.get("offline_logged"):
                            v["offline_logged"] = True
                            event(n, "Worker is no longer responding", "WARN")
                        roster[n] = {
                            **v,
                            **pref,
                            "online": time.time() - v.get("seen", 0) < 15,
                            "busy": active.get(n),
                            "error": worker_errors.get(n, ""),
                        }
                    rdir = active_run_dir()
                    files = [f.stem for f in rdir.glob("*.pt")] if rdir is not None and rdir.is_dir() else []
                    inf_models = inference.available(rdir) if rdir is not None and rdir.is_dir() else []
                    state_curves = curves
                    curves_run_id = active_run_id if curves else None
                    if not curves:
                        fallback_rid = active_run_id if (active_run_id and (run_dir_for(active_run_id) / METRICS_FILE).is_file()) else latest_persisted_run_id(METRICS_FILE)
                        if fallback_rid:
                            _, loaded_curves = load_run_metrics(fallback_rid)
                            if loaded_curves:
                                state_curves = loaded_curves
                                curves_run_id = fallback_rid
                    return s.send({
                        "nodes": roster,
                        "curves": state_curves,
                        "curves_run_id": curves_run_id,
                        "result": result,
                        "queued": jobs,
                        "files": files,
                        "corpus_ready": corpus_ready(),
                        "merge_running": merge_running,
                        "roles": config.roles_compat_view(settings),
                        "inference_models": inf_models,
                        "run_id": active_run_id,
                        "arch_hash": config.arch_hash(settings["training"]),
                        "training": settings["training"],
                        "runs": list_runs(),
                        "hardware": dict(settings["hardware"]),
                        "capabilities": own_capabilities(),
                    })
            if u.path == "/api/config":
                if request.method == "POST":
                    payload = json.loads(raw)
                    if not isinstance(payload, dict):
                        raise ValueError("Configuration must be a JSON object")
                    with lock:
                        updated = {**settings}
                        hw_in = payload.get("hardware")
                        flat_hw = {k: payload[k] for k in ("precision", "merge_device") if k in payload}
                        brk_in = payload.get("broker")
                        network_keys = set(payload) - {"hardware", "precision", "merge_device", "broker"}
                        if network_keys or not (hw_in is not None or flat_hw or brk_in is not None):
                            config.apply_network(updated, payload)
                        if brk_in is not None:
                            if not isinstance(brk_in, dict):
                                raise ValueError("broker must be a JSON object")
                            updated["broker"] = config.validate_broker(brk_in, base=updated["broker"])
                            broker_service.configure(
                                heartbeat_interval_s=updated["broker"]["heartbeat_interval_s"],
                                lease_ttl_s=updated["broker"]["lease_ttl_s"],
                                offline_timeout_s=updated["broker"]["offline_timeout_s"],
                            )
                        if hw_in is not None or flat_hw:
                            if hw_in is not None and not isinstance(hw_in, dict):
                                raise ValueError("hardware must be a JSON object")
                            updated["hardware"] = config.validate_hardware({**(hw_in or {}), **flat_hw}, base=settings["hardware"])
                        config.save(updated)
                        settings["network"] = updated["network"]
                        settings["broker"] = updated["broker"]
                        if updated["hardware"] != settings["hardware"]:
                            event("Instance", f"Hardware: device={updated['hardware']['device']}, precision={updated['hardware']['precision']}, merge_device={updated['hardware']['merge_device']}")
                        settings["hardware"] = updated["hardware"]
                with lock:
                    return s.send({
                        "schema_version": config.SCHEMA_VERSION,
                        "network": config.network_compat_view(settings),
                        "broker": settings["broker"],
                        "hardware": settings["hardware"],
                        "active": active_address,
                        "local_ip": config.lan_ip(),
                        "tailnet_ip": config.tailnet_ip(),
                        "restart_required": any(settings["network"][k] != active_address[k] for k in active_address),
                    })
            if u.path == "/api/join":
                d = json.loads(raw)
                name = valid_name(d["name"])
                port = d["port"]
                if type(port) is not int or not 1 <= port <= 65535:
                    raise ValueError("Invalid worker port")
                peer = f"{pairing.private_ipv4(request.remote_addr)}:{port}"
                with lock:
                    old = settings["workers"].get(name, {"slot": None, "enabled": False})
                    if old.get("endpoint") not in (None, peer):
                        return s.send({"error": "Worker name is already registered for another address"}, code=409)
                    workers = {**settings["workers"], name: {**old, "endpoint": peer}}
                    config.save({**settings, "workers": workers})
                    settings["workers"] = workers
                    nodes[name] = {**nodes.get(name, {}), "device": str(d.get("device", "auto"))[:80], "seen": time.time(), "protocol": d.get("protocol", 2)}
                    store_capabilities(name, d)
                event(name, f"Registered · {peer}")
                return s.send({"registered": True, "name": name})
            if u.path == "/api/model":
                rdir = active_run_dir()
                path = (rdir / "merged.safetensors") if rdir is not None else (RUN / "merged.safetensors")
                if not path.is_file():
                    return s.send({"error": "Merge the model first"}, code=409)
                response = send_file(path, as_attachment=True, download_name="tensornets-merged.safetensors", mimetype="application/octet-stream", max_age=0)
                response.headers["Cache-Control"] = "no-store"
                return response
            if u.path == "/api/infer":
                with lock:
                    if merge_running or local_worker_name in active:
                        return s.send({"error": "Coordinator is busy; wait for training or merge to finish"}, code=409)
                    if not inference_lock.acquire(blocking=False):
                        return s.send({"error": "Inference is already running"}, code=409)
                    rdir = active_run_dir()
                try:
                    if rdir is None or not rdir.is_dir():
                        raise ValueError("This model variant has not been trained or saved yet")
                    d = json.loads(raw)
                    generated = inference.generate(rdir, d["model"], d["prompt"], d.get("max_bytes", 64), d.get("temperature", 0.8), d.get("top_k", 40), d.get("seed", 42))
                    event("Inference", f"{generated['model']}: {generated['generated_bytes']} Bytes in {generated['seconds']} s")
                    return s.send(generated)
                finally:
                    inference_lock.release()
            if u.path == "/api/pair":
                d = json.loads(raw)
                address = d["address"]
                host, port, info = pairing.inspect(address, active_address["bind_host"])
                name = valid_name(info["name"])
                peer = f"{host}:{port}"
                with lock:
                    old = settings["workers"].get(name, {})
                    if old.get("endpoint") not in (None, peer):
                        return s.send({"error": "Worker name is already registered for another address"}, code=409)
                ack = pairing.accept(host, port, info["nonce"], active_address["port"], TOKEN, active_address["bind_host"])
                if not ack.get("paired") or ack.get("name") != name:
                    raise ValueError("Pairing not confirmed")
                with lock:
                    old = settings["workers"].get(name, {"slot": None, "enabled": False})
                    workers = {**settings["workers"], name: {**old, "endpoint": peer}}
                    config.save({**settings, "workers": workers})
                    settings["workers"] = workers
                event(name, f"Address registered · {peer}")
                return s.send({"name": name, "endpoint": peer, "paired": True})
            if u.path == "/api/worker":
                d = json.loads(raw)
                name = valid_name(d["name"])
                slot = d.get("slot")
                enabled = d["enabled"]
                n_exp = num_experts()
                if type(enabled) is not bool or (slot is not None and (type(slot) is not int or not 0 <= slot < n_exp)):
                    raise ValueError(f"Invalid worker selection (slot must be 0..{n_exp - 1})")
                if enabled and slot is None:
                    raise ValueError("Enabled workers require a slot")
                with lock:
                    if name not in settings["workers"]:
                        return s.send({"error": "Worker not registered"}, code=404)
                    if name in active:
                        return s.send({"error": "Worker is still training"}, code=409)
                    workers = {**settings["workers"], name: {**settings["workers"][name], "slot": slot, "enabled": enabled}}
                    config.save({**settings, "workers": workers})
                    settings["workers"] = workers
                    jobs.pop(name, None)
                    event(name, f"Slot {slot if slot is not None else '–'} · {'enabled' if enabled else 'disabled'}")
                return s.send({})
            if u.path == "/api/poll":
                d = json.loads(raw)
                name = valid_name(d["name"])
                req_peer_id = request.headers.get("X-Peer-Id", "").strip()
                slot = d.get("slot")
                proto = d.get("protocol", 1)
                n_exp = num_experts()
                if slot is not None and (type(slot) is not int or not 0 <= slot < n_exp):
                    raise ValueError(f"Invalid slot (expected 0..{n_exp - 1})")
                with lock:
                    if req_peer_id and name not in settings["workers"]:
                        matched = next((wn for wn, wp in settings["workers"].items() if wp.get("peer_id") == req_peer_id), None)
                        if matched is not None:
                            name = matched
                    if name not in settings["workers"]:
                        # Legacy clients which deliberately set --slot are preselected;
                        # new clients without a slot wait for the operator's panel assignment.
                        workers = {**settings["workers"], name: {"slot": slot, "enabled": slot is not None}}
                        config.save({**settings, "workers": workers})
                        settings["workers"] = workers
                    pref = settings["workers"][name]
                    became_online = name not in nodes or time.time() - nodes[name].get("seen", 0) >= 15
                    if became_online:
                        event(name, f"Worker online · {d.get('device', '?')}")
                    previous_caps = nodes.get(name, {}).get("capabilities")
                    nodes[name] = {
                        "device": str(d.get("device", "?"))[:80],
                        "seen": time.time(),
                        "protocol": proto,
                        "local_worker": d.get("local_worker", False) is True,
                    }
                    caps = clean_capabilities(d.get("capabilities"))
                    if caps is None:
                        caps = previous_caps
                    if caps is not None:
                        nodes[name]["capabilities"] = caps
                    can_take = (
                        pref["enabled"]
                        and name not in active
                        and (name != local_worker_name or (settings["roles"]["worker"] and settings["roles"]["worker_target"] == "local"))
                    )
                    job = None
                    if can_take and name in jobs:
                        candidate = jobs[name]
                        if proto < 3 and candidate.get("arch_hash") != DEFAULT_ARCH_HASH:
                            event(name, "Worker protocol 2 cannot run non-default architecture", "WARN")
                        else:
                            job = jobs.pop(name)
                    if job:
                        event(name, f"Job started: {job['type']} · Slot {job['slot']} · {job['steps']} steps")
                        if proto >= 2:
                            active[name] = job
                    return s.send({"job": job, "assignment": pref, "hardware": dict(settings["hardware"])})
            if u.path == "/api/heartbeat":
                d = json.loads(raw)
                name = valid_name(d["name"])
                req_peer_id = request.headers.get("X-Peer-Id", "").strip()
                with lock:
                    if req_peer_id and name not in nodes:
                        matched = next((wn for wn, wp in settings["workers"].items() if wp.get("peer_id") == req_peer_id), None)
                        if matched is not None:
                            name = matched
                    if name in nodes:
                        nodes[name]["seen"] = time.time()
                        store_capabilities(name, d)
                return s.send({})
            if u.path == "/api/progress":
                d = json.loads(raw)
                progress_run = None
                with lock:
                    pj = active.get(d.get("name")) or jobs.get(d.get("name"))
                    if isinstance(pj, dict):
                        progress_run = pj.get("run_id")
                curve(d["job"], d["step"], d["loss"], run_id=progress_run)
                event(d["name"], f"{d['job']} · Step {d['step']}{'/' + str(d['total']) if d.get('total') else ''} · Loss {float(d['loss']):.5f}", "TRAIN")
                with lock:
                    if d["name"] in nodes:
                        nodes[d["name"]]["seen"] = time.time()
                return s.send({})
            if u.path == "/api/job-done":
                d = json.loads(raw)
                name = valid_name(d["name"])
                with lock:
                    completed_job = active.pop(name, None)
                    if d.get("error"):
                        worker_errors[name] = str(d["error"])[:500]
                    else:
                        worker_errors.pop(name, None)
                    if name in nodes:
                        nodes[name]["seen"] = time.time()
                    event(name, str(d["error"]) if d.get("error") else f"Job completed: {(completed_job or {}).get('type', 'Training')}", "ERROR" if d.get("error") else "INFO")
                return s.send({})
            if u.path == "/api/start":
                d = json.loads(raw)
                typ = d["type"]
                if typ not in {"trunk", "expert", "baseline", "merge"}:
                    raise ValueError("Unknown job type")
                if not corpus_ready():
                    return s.send({"error": "Upload a corpus in the panel first"}, code=409)
                # Validate that corpus can be split for the configured architecture.
                shards(settings["training"])
                if typ == "merge":
                    with lock:
                        rdir = active_run_dir()
                        if rdir is None or not (rdir / "trunk.pt").exists():
                            return s.send({"error": "Train the trunk first"}, code=409)
                        if merge_running or active or jobs or inference_lock.locked():
                            return s.send({"error": "Wait for running jobs to finish"}, code=409)
                        merge_running = True
                        rid = active_run_id
                    event("Coordinator", "Merge started")
                    threading.Thread(target=merge_job, args=(rid,), daemon=True).start()
                    return s.send({})
                with lock:
                    if typ == "expert":
                        rdir = active_run_dir()
                        if rdir is None or not (rdir / "trunk.pt").exists():
                            return s.send({"error": "Train the trunk first"}, code=409)
                    name = valid_name(d["node"])
                    pref = settings["workers"].get(name)
                    if not pref or not pref["enabled"] or pref["slot"] is None:
                        return s.send({"error": "Enable the worker and assign a slot first"}, code=409)
                    if name not in nodes or time.time() - nodes[name]["seen"] >= 15:
                        return s.send({"error": "Worker offline"}, code=409)
                    role = settings["roles"]
                    if name == local_worker_name and inference_lock.locked():
                        return s.send({"error": "Local coordinator is running inference"}, code=409)
                    if name == local_worker_name and (not role["worker"] or role["worker_target"] != "local"):
                        return s.send({"error": "Local worker is disabled or changing roles"}, code=409)
                    if name in active or name in jobs or merge_running:
                        return s.send({"error": "Worker or merge is busy"}, code=409)
                    t = settings["training"]
                    ah = config.arch_hash(t)
                    if nodes[name].get("protocol", 1) < 3 and ah != DEFAULT_ARCH_HASH:
                        return s.send({"error": "Worker uses protocol 2 which only supports the default architecture"}, code=409)
                    slot = pref["slot"]
                    n_exp = len(t["experts"])
                    if not 0 <= slot < n_exp:
                        return s.send({"error": f"Worker slot {slot} is out of range for {n_exp} experts"}, code=409)
                    label = f"expert{slot}" if typ == "expert" else typ
                    if any((f"expert{j['slot']}" if j["type"] == "expert" else j["type"]) == label for j in [*jobs.values(), *active.values()]):
                        return s.send({"error": "This part of the model is already training"}, code=409)
                    default_steps = {
                        "trunk": t["hyperparameters"]["steps"]["trunk"],
                        "expert": t["hyperparameters"]["steps"]["expert"],
                        "baseline": config.baseline_steps(t),
                    }[typ]
                    steps = int(d.get("steps") or default_steps)
                    if not 1 <= steps <= 1_000_000:
                        raise ValueError("Invalid step count")
                    rid, rdir_active, run_training = ensure_active_run()
                    if (run_training.get("tokenizer") or {}).get("type", "byte") == "bpe":
                        tokenizer.ensure_run_tokenizer(
                            run_training,
                            rdir_active,
                            corpus_path=corpus_path(run_training) if corpus_path(run_training).is_file() else None,
                        )
                    run_ah = config.arch_hash(run_training)
                    job_id = f"j-{next(_job_seq):06d}"
                    job_artifacts = {
                        "corpus": f"/api/runs/{rid}/corpus",
                        "trunk": f"/api/runs/{rid}/trunk",
                        "upload": f"/api/runs/{rid}/upload?name={label}",
                    }
                    if (run_training.get("tokenizer") or {}).get("type", "byte") == "bpe":
                        job_artifacts["tokenizer"] = f"/api/runs/{rid}/tokenizer"
                    jobs[name] = {
                        "job_id": job_id,
                        "run_id": rid,
                        "type": typ,
                        "slot": slot,
                        "steps": steps,
                        "resume": bool(d.get("resume", False)),
                        "arch_hash": run_ah,
                        "training": run_training,
                        "precision": settings["hardware"].get("precision", "auto"),
                        "shard": {"index": slot, "count": len(run_training["experts"])} if typ == "expert" else None,
                        "artifacts": job_artifacts,
                    }
                    worker_errors.pop(name, None)
                    event(name, f"Job queued: {typ}, Slot {slot}, {steps} steps")
                return s.send({})
            if u.path == "/api/corpus-upload":
                min_b = settings["training"]["corpus"]["min_bytes"]
                max_b = settings["training"]["corpus"]["max_bytes"]
                if len(raw) < min_b:
                    raise ValueError(f"Corpus must be at least {min_b:,} bytes")
                if len(raw) > max_b:
                    raise ValueError(f"Corpus exceeds maximum size of {max_b:,} bytes")
                raw.decode("utf-8")
                with lock:
                    if jobs or active or merge_running:
                        return s.send({"error": "A job is running"}, code=409)
                    if corpus_ready() and q.get("replace") != "yes":
                        return s.send({"error": "Corpus already exists; confirm replacement"}, code=409)
                    rdir = active_run_dir()
                    if corpus_ready() and rdir is not None and any(rdir.glob("*.pt")):
                        return s.send({"error": "Weights already exist: do not change the corpus during an experiment"}, code=409)
                    dst = corpus_path()
                    temp = dst.parent / ".corpus-upload.tmp"
                    temp.write_bytes(raw)
                    os.replace(temp, dst)
                event("Coordinator", f"Corpus saved ({len(raw):,} Bytes)")
                return s.send({"bytes": len(raw)})
            if u.path == "/api/corpus":
                if not corpus_ready():
                    return s.send({"error": "Corpus missing"}, code=409)
                return s.send(corpus_path().read_bytes(), "application/octet-stream")
            if u.path == "/api/trunk":
                rdir = active_run_dir()
                if rdir is None or not (rdir / "trunk.pt").exists():
                    return s.send({"error": "Trunk missing"}, code=409)
                return s.send((rdir / "trunk.pt").read_bytes(), "application/octet-stream")
            if u.path == "/api/upload":
                with lock:
                    rid, rdir, run_training = ensure_active_run()
                body, code = _handle_upload(rdir, rid, run_training, q.get("name", ""), raw)
                return s.send(body, code=code)
            return s.send({"error": "Unknown endpoint"}, code=404)
        except (ValueError, KeyError, TypeError) as ex:
            return s.send({"error": str(ex)}, code=400)
        except Exception as ex:
            event("Coordinator", f"{u.path}: {ex}", "ERROR")
            return s.send({"error": str(ex)}, code=500)


def valid_token(tok):
    return isinstance(tok, str) and 12 <= len(tok) <= 256 and tok.isascii() and all(32 < ord(c) < 127 for c in tok)


def configured_remote():
    """Use explicit address or migrate previously trusted pairing automatically."""
    address = settings.get("remote_address", "")
    if address:
        return address
    paired = pairing.load_worker()
    return (paired or {}).get("server", "").removeprefix("http://")


def role_status():
    with lock:
        roles = config.roles_compat_view(settings)
        address = configured_remote()
    paired = pairing.load_worker()
    remote = (paired or {}).get("server")
    return {
        "roles": roles,
        "worker_runtime": dict(worker_runtime),
        "remote_address": address,
        "remote_server": remote if remote == "http://" + address else None,
        "worker_name": (paired or {}).get("name") or socket.gethostname(),
        "hardware": dict(settings["hardware"]),
        "capabilities": own_capabilities(),
        "instance": dict(settings.get("instance", {})),
        "setup_completed": bool(settings.get("setup_completed", False)),
    }


@app.route("/pairing/info", methods=["GET"])
@app.route("/pairing/accept", methods=["POST"])
def panel_pairing():
    # No separate enable window: a remote-worker role and a specific trusted
    # coordinator address constitute consent to accept enrollment from that peer.
    h = H()
    try:
        peer = pairing.private_ipv4(request.remote_addr)
    except ValueError:
        return h.send({"error": "Only private peers are allowed"}, code=403)
    with lock:
        roles = dict(settings["roles"])
        address = configured_remote()
    if not roles["worker"] or roles["worker_target"] != "remote" or not address:
        return h.send({"error": "Enable the remote worker role and enter the coordinator address"}, code=403)
    try:
        host, wanted_port = pairing.endpoint(address)
    except ValueError:
        return h.send({"error": "Invalid coordinator address"}, code=403)
    if peer != host:
        return h.send({"error": "Coordinator IP is not authorized"}, code=403)
    with pair_lock:
        paired = pairing.load_worker()
        name = (paired or {}).get("name") or socket.gethostname()
        if request.method == "GET":
            pair_window.update({"deadline": time.monotonic() + 30, "nonce": secrets.token_urlsafe(24), "peer": peer})
            return h.send({"protocol": "tensornets-pair-v1", "name": name, "device": worker_runtime.get("device", "auto"), "nonce": pair_window["nonce"]})
        try:
            if not 0 < (request.content_length or 0) <= 4096:
                raise ValueError("Length")
            d = json.loads(request.get_data(cache=False))
            nonce = d["nonce"]
            tok = d["token"]
            port = d["port"]
            if time.monotonic() >= pair_window.get("deadline", 0) or pair_window.get("peer") != peer or not isinstance(nonce, str) or not secrets.compare_digest(nonce, pair_window.get("nonce", "")):
                raise ValueError("Nonce")
            if type(port) is not int or port != wanted_port:
                raise ValueError("Port")
            if not valid_token(tok):
                raise ValueError("Token")
            url = f"http://{peer}:{port}"
            if paired and paired.get("server") == url and not secrets.compare_digest(tok, paired["token"]):
                return h.send({"error": "Token changed: confirm the new token in the worker panel"}, code=403)
            config.write_atomic(pairing.PAIR_FILE, json.dumps({"server": url, "token": tok, "name": name}) + "\n")
            pair_window.clear()
            return h.send({"name": name, "device": worker_runtime.get("device", "auto"), "paired": True})
        except (ValueError, TypeError, KeyError):
            return h.send({"error": "Invalid pairing request"}, code=400)


@app.route("/api/federation/runs/<run_id>/artifacts/<name>", methods=["GET", "PUT", "POST"])
def federation_artifact_transfer(run_id, name):
    """Direct Coordinator-to-Coordinator artifact transfer authenticated by lease token (or local X-Token)."""
    h = H()
    if not valid_run_id(run_id) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", name) or ".." in name:
        return h.send({"error": "Invalid run_id or artifact name"}, code=400)
    lease_tok = request.headers.get("X-Lease-Token", "")
    local_tok = request.headers.get("X-Token", "")
    authorized = (
        federation.authorize_lease_token(run_id, lease_tok)
        or secrets.compare_digest(local_tok.encode("utf-8"), TOKEN.encode("utf-8"))
        or radar_manager.verify_peer_request(
            request.headers.get("X-Peer-Id", ""),
            request.headers.get("X-Peer-Secret", ""),
        )
    )
    if not authorized:
        return h.send({"error": "Invalid or expired lease token"}, code=403)
    fed_dir = RUN / run_id / "federation"
    if request.method == "GET":
        candidates = [fed_dir / name, RUN / run_id / name]
        if name == "corpus.txt" and corpus_ready():
            candidates.append(corpus_path())
        target = next((p for p in candidates if p.is_file()), None)
        if target is None:
            return h.send({"error": f"Artifact not found: {name}"}, code=404)
        data = target.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        return Response(
            data,
            status=200,
            content_type="application/octet-stream",
            headers={
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
                "X-Artifact-Sha256": digest,
            },
        )
    size = request.content_length or 0
    if size < 0 or size > 50_000_000:
        return h.send({"error": "Artifact too large (max 50 MB)"}, code=413)
    raw = request.get_data(cache=False)
    if len(raw) > 50_000_000:
        return h.send({"error": "Artifact too large (max 50 MB)"}, code=413)
    digest = hashlib.sha256(raw).hexdigest()
    expected = (request.headers.get("X-Artifact-Sha256") or request.args.get("sha256") or "").strip().lower()
    if expected and not secrets.compare_digest(digest, expected):
        return h.send({"error": f"Artifact sha256 mismatch: expected {expected}, got {digest}"}, code=400)
    fed_dir.mkdir(parents=True, exist_ok=True)
    dst = fed_dir / name
    tmp = fed_dir / f".{name}.{secrets.token_hex(4)}.tmp"
    tmp.write_bytes(raw)
    os.replace(tmp, dst)
    return h.send({"run_id": run_id, "name": name, "sha256": digest, "size_bytes": len(raw)}, code=200)


def _openai_error(message, *, code=400, err_type="invalid_request_error", err_code=None):
    payload = {
        "error": {
            "message": str(message),
            "type": err_type,
            "code": err_code,
        }
    }
    return H().send(payload, code=code)


def _extract_openai_token(req):
    auth = req.headers.get("Authorization", "")
    if isinstance(auth, str) and auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return req.headers.get("X-Token", "").strip()


def _authorize_openai(req):
    provided = _extract_openai_token(req)
    if not provided or not secrets.compare_digest(provided.encode("utf-8"), TOKEN.encode("utf-8")):
        return _openai_error(
            "Invalid API key or token. Pass 'Authorization: Bearer <token>' or 'X-Token: <token>'.",
            code=401,
            err_type="authentication_error",
            err_code="invalid_api_key",
        )
    return None


def _run_created_unix(rdir):
    try:
        return int(rdir.stat().st_mtime)
    except OSError:
        return int(time.time())


def list_openai_models():
    """List all locally available trained variants in OpenAI /v1/models format."""
    entries = []
    seen = set()
    with lock:
        act_id = active_run_id
    runs = list_runs()
    by_id = {r["run_id"]: r for r in runs}

    def add_run_variants(rid, prefix):
        rdir = run_dir_for(rid)
        if not rdir.is_dir():
            return
        try:
            meta = load_run_meta(rid)
            training = meta["training"]
            ah = meta["arch_hash"]
        except Exception:
            training = None
            ah = by_id.get(rid, {}).get("arch_hash", "")
        created = _run_created_unix(rdir)
        for m in inference.available(rdir, training=training):
            mid = f"{prefix}:{m['id']}"
            if mid in seen:
                continue
            seen.add(mid)
            entries.append({
                "id": mid,
                "object": "model",
                "created": created,
                "owned_by": "tensornets",
                "run_id": rid,
                "variant": m["id"],
                "arch_hash": ah,
            })

    if act_id and act_id in by_id:
        add_run_variants(act_id, "tensornets")
    elif runs:
        add_run_variants(runs[0]["run_id"], "tensornets")

    for r in runs:
        add_run_variants(r["run_id"], r["run_id"])
    return entries


def advertised_inference_models():
    """Compact model list advertised by this Coordinator to a Federation Broker."""
    return [
        {
            "id": m["id"],
            "run_id": m["run_id"],
            "variant": m["variant"],
            "arch_hash": m["arch_hash"],
        }
        for m in list_openai_models()
    ]


def resolve_openai_model(requested):
    """Resolve an OpenAI model string to (run_id, run_dir, variant, resolved_model_id)."""
    models = list_openai_models()
    if not models:
        raise KeyError("No trained models are available yet")
    name = str(requested or "").strip()
    if not name or name in ("default", "tensornets", "tensornets:default"):
        first = models[0]
        return first["run_id"], run_dir_for(first["run_id"]), first["variant"], first["id"]

    for m in models:
        if m["id"] == name:
            return m["run_id"], run_dir_for(m["run_id"]), m["variant"], m["id"]

    if ":" in name:
        prefix, variant = name.split(":", 1)
        if prefix == "tensornets":
            for m in models:
                if m["variant"] == variant:
                    return m["run_id"], run_dir_for(m["run_id"]), m["variant"], m["id"]
        else:
            for m in models:
                if m["run_id"] == prefix and m["variant"] == variant:
                    return m["run_id"], run_dir_for(m["run_id"]), m["variant"], m["id"]
    else:
        # Plain variant name like "merged", "trunk", "expert0", "baseline"
        for m in models:
            if m["variant"] == name:
                return m["run_id"], run_dir_for(m["run_id"]), m["variant"], m["id"]

    raise KeyError(f"Model '{name}' not found")


def _run_openai_generate(model_name, prompt, *, max_tokens=128, temperature=0.8, top_k=40, seed=42, stop=None):
    with lock:
        if not settings["roles"].get("coordinator"):
            return None, _openai_error("This instance's coordinator role is disabled", code=409, err_type="server_error")
        if merge_running or local_worker_name in active:
            return None, _openai_error("Coordinator is busy; wait for training or merge to finish", code=409, err_type="server_error")
        if not inference_lock.acquire(blocking=False):
            return None, _openai_error("Inference is already running", code=409, err_type="server_error")
    try:
        try:
            rid, rdir, variant, resolved_id = resolve_openai_model(model_name)
        except KeyError as ex:
            return None, _openai_error(str(ex), code=404, err_type="invalid_request_error", err_code="model_not_found")
        generated = inference.generate(
            rdir,
            variant,
            prompt,
            max_bytes=max_tokens,
            temperature=temperature,
            top_k=top_k,
            seed=seed,
            stop=stop,
            max_limit=2048,
        )
        generated["resolved_model"] = resolved_id
        generated["run_id"] = rid
        event("Inference", f"/v1 {resolved_id}: {generated['generated_tokens']} tokens in {generated['seconds']} s")
        return generated, None
    except ValueError as ex:
        return None, _openai_error(str(ex), code=400)
    except Exception as ex:
        event("Inference", f"/v1 error: {ex}", "ERROR")
        return None, _openai_error(str(ex), code=500, err_type="server_error")
    finally:
        inference_lock.release()


def _parse_openai_json():
    size = request.content_length or 0
    if size < 0 or size > 2_000_000:
        return None, _openai_error("Request body too large", code=413)
    raw = request.get_data(cache=False)
    if len(raw) > 2_000_000:
        return None, _openai_error("Request body too large", code=413)
    try:
        d = json.loads(raw) if raw.strip() else {}
    except Exception:
        return None, _openai_error("Invalid JSON body", code=400)
    if not isinstance(d, dict):
        return None, _openai_error("Request body must be a JSON object", code=400)
    if d.get("stream"):
        return None, _openai_error("Streaming (stream=true) is not supported yet; set stream=false.", code=400)
    return d, None


@app.route("/v1/models", methods=["GET"])
def openai_list_models():
    err = _authorize_openai(request)
    if err:
        return err
    return H().send({"object": "list", "data": list_openai_models()})


@app.route("/v1/completions", methods=["POST"])
def openai_completions():
    err = _authorize_openai(request)
    if err:
        return err
    d, perr = _parse_openai_json()
    if perr:
        return perr
    prompt = d.get("prompt")
    if isinstance(prompt, list):
        if len(prompt) != 1 or not isinstance(prompt[0], str):
            return _openai_error("prompt must be a string or single-element list of strings", code=400)
        prompt = prompt[0]
    if not isinstance(prompt, str) or not prompt.strip():
        return _openai_error("prompt is required and must be a non-empty string", code=400)
    max_tokens = d.get("max_tokens", 128)
    temperature = d.get("temperature", 0.8)
    top_k = d.get("top_k", 40)
    seed = d.get("seed", 42)
    stop = d.get("stop")
    generated, gerr = _run_openai_generate(
        d.get("model"),
        prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        top_k=top_k,
        seed=seed,
        stop=stop,
    )
    if gerr:
        return gerr
    pt = int(generated["prompt_tokens"])
    ct = int(generated["generated_tokens"])
    return H().send({
        "id": f"cmpl-{secrets.token_hex(12)}",
        "object": "text_completion",
        "created": int(time.time()),
        "model": generated["resolved_model"],
        "choices": [
            {
                "text": generated["continuation"],
                "index": 0,
                "logprobs": None,
                "finish_reason": generated["finish_reason"],
            }
        ],
        "usage": {
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "total_tokens": pt + ct,
        },
    })


@app.route("/v1/chat/completions", methods=["POST"])
def openai_chat_completions():
    err = _authorize_openai(request)
    if err:
        return err
    d, perr = _parse_openai_json()
    if perr:
        return perr
    try:
        prompt = inference.format_chat_messages(d.get("messages"))
    except ValueError as ex:
        return _openai_error(str(ex), code=400)
    max_tokens = d.get("max_tokens", 128)
    temperature = d.get("temperature", 0.8)
    top_k = d.get("top_k", 40)
    seed = d.get("seed", 42)
    stop = d.get("stop")
    generated, gerr = _run_openai_generate(
        d.get("model"),
        prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        top_k=top_k,
        seed=seed,
        stop=stop,
    )
    if gerr:
        return gerr
    pt = int(generated["prompt_tokens"])
    ct = int(generated["generated_tokens"])
    return H().send({
        "id": f"chatcmpl-{secrets.token_hex(12)}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": generated["resolved_model"],
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": generated["continuation"],
                },
                "finish_reason": generated["finish_reason"],
            }
        ],
        "usage": {
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "total_tokens": pt + ct,
        },
    })



# ---------------------------------------------------------------------------
# Phase 7: Built-in Agent Harness & Provider/Auth API (/api/agent/*)
# ---------------------------------------------------------------------------

def _require_api_token():
    if not secrets.compare_digest(request.headers.get("X-Token", "").encode(), TOKEN.encode()):
        return H().send({"error": "Invalid token"}, code=403)
    return None


def _parse_agent_json():
    size = request.content_length or 0
    if size < 0 or size > 2_000_000:
        return None, H().send({"error": "Request body too large"}, code=413)
    raw = request.get_data(cache=False)
    if len(raw) > 2_000_000:
        return None, H().send({"error": "Request body too large"}, code=413)
    if not raw.strip():
        return {}, None
    try:
        data = json.loads(raw)
    except Exception:
        return None, H().send({"error": "Invalid JSON body"}, code=400)
    if not isinstance(data, dict):
        return None, H().send({"error": "Request body must be a JSON object"}, code=400)
    return data, None


def _internal_api(method: str, path: str, payload=None):
    """Invoke our own coordinator Flask routes via WSGI test_client for 100% consistent behavior."""
    client = app.test_client()
    headers = {"X-Token": TOKEN}
    if method == "GET":
        resp = client.get(path, headers=headers)
    elif method == "PUT":
        resp = client.put(path, headers=headers, data=json.dumps(payload or {}), content_type="application/json")
    else:
        resp = client.post(path, headers=headers, data=json.dumps(payload or {}), content_type="application/json")
    try:
        data = json.loads(resp.get_data(as_text=True) or "{}")
    except Exception:
        data = {"raw": resp.get_data(as_text=True)[:500]}
    if resp.status_code >= 400:
        msg = data.get("error", f"HTTP {resp.status_code}") if isinstance(data, dict) else f"HTTP {resp.status_code}"
        if isinstance(msg, dict):
            msg = msg.get("message") or str(msg)
        raise RuntimeError(f"{method} {path} failed ({resp.status_code}): {msg}")
    return data


def _stop_training_jobs(node_filter: str = ""):
    target = str(node_filter or "").strip()
    cancelled_queued = []
    active_list = []
    with lock:
        if target:
            if target in jobs:
                jobs.pop(target, None)
                cancelled_queued.append(target)
            if target in active:
                active_list.append(target)
        else:
            cancelled_queued = list(jobs.keys())
            jobs.clear()
            active_list = list(active.keys())
        mr = bool(merge_running)
    if cancelled_queued or active_list:
        event("Coordinator", f"Stop requested (cancelled queued: {cancelled_queued}, active: {active_list})")
    return {
        "cancelled_queued": cancelled_queued,
        "active_jobs_running": active_list,
        "merge_running": mr,
        "message": (
            f"Cancelled {len(cancelled_queued)} queued job(s)."
            + (f" {len(active_list)} active worker job(s) will finish their current step." if active_list else "")
        ),
    }


def _agent_tool_get_status(args):
    st = _internal_api("GET", "/api/state")
    nodes_map = st.get("nodes") or {}
    online = [n for n, v in nodes_map.items() if v.get("online")]
    return {
        "run_id": st.get("run_id"),
        "corpus_ready": st.get("corpus_ready"),
        "merge_running": st.get("merge_running"),
        "workers_total": len(nodes_map),
        "workers_online": online,
        "queued_jobs": list((st.get("queued") or {}).keys()),
        "files": st.get("files") or [],
        "inference_models": st.get("inference_models") or [],
        "result": st.get("result") or {},
        "preset": (st.get("training") or {}).get("preset"),
        "arch_summary": config.arch_summary(st["training"]) if st.get("training") else "",
        "roles": st.get("roles"),
    }


def _agent_tool_get_logs(args):
    a = args or {}
    limit = max(1, min(200, int(a.get("limit") or 40)))
    level_f = str(a.get("level") or "").strip().upper()
    source_f = str(a.get("source") or "").strip().lower()
    run_q = str(a.get("run_id") or "").strip()
    source_kind = "memory"
    if run_q:
        if not _run_exists(run_q):
            raise ValueError(f"Unknown run: {run_q}")
        entries = read_run_logs(run_q)
        source_kind = "run"
    else:
        # EventLog.read returns the list under "events" (not "entries").
        entries = list(logs.read(0, limit=1000).get("events") or [])
        if not entries:
            rid = _log_target_run_id()
            if rid:
                entries = read_run_logs(rid)
                run_q = rid
                source_kind = "run"
    if level_f:
        entries = [e for e in entries if str(e.get("level", "")).upper() == level_f]
    if source_f:
        entries = [e for e in entries if source_f in str(e.get("source", "")).lower()]
    return {
        "entries": entries[-limit:],
        "total_matched": len(entries),
        "run_id": run_q or None,
        "source": source_kind,
    }


def _agent_tool_list_workers(args):
    st = _internal_api("GET", "/api/state")
    return {"workers": st.get("nodes") or {}, "queued": st.get("queued") or {}}


def _agent_tool_get_training_config(args):
    tr = _internal_api("GET", "/api/training")
    t = tr.get("training") or settings["training"]
    res = {
        "training": t,
        "hardware": dict(settings.get("hardware") or {}),
        "arch_summary": config.arch_summary(t),
    }
    try:
        res["params"] = core.count_parameters(t)
    except Exception as ex:
        res["params"] = None
        res["params_warning"] = str(ex)
    return res


def _agent_tool_list_presets(args):
    return _internal_api("GET", "/api/presets")


def _agent_tool_get_federation_status(args):
    return _internal_api("GET", "/api/federation/status")


def _agent_tool_list_federated_models(args):
    local_models = list_openai_models()
    fed = {}
    try:
        fed = _internal_api("GET", "/api/federation/inference/models")
    except Exception as ex:
        fed = {"error": str(ex)}
    return {"local_models": local_models, "federated": fed}


def _agent_tool_run_inference(args):
    prompt = str((args or {}).get("prompt") or "").strip()
    if not prompt:
        raise ValueError("prompt is required")
    model = str((args or {}).get("model") or "merged").strip()
    max_tokens = int((args or {}).get("max_tokens") or 80)
    temperature = float((args or {}).get("temperature") if (args or {}).get("temperature") is not None else 0.8)
    if ":" in model:
        generated, gerr = _run_openai_generate(model, prompt, max_tokens=max_tokens, temperature=temperature)
        if gerr is not None:
            raise RuntimeError("Inference failed for requested model")
        return generated
    return _internal_api("POST", "/api/infer", {
        "prompt": prompt,
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
    })


def _agent_tool_apply_preset(args):
    preset = str((args or {}).get("preset") or "").strip()
    if not preset:
        raise ValueError("preset is required")
    return _internal_api("POST", "/api/presets/apply", {"preset": preset})


def _agent_tool_update_training_config(args):
    a = args or {}
    if "key" in a:
        key = config.canonical_key(str(a["key"]))
        val = a.get("value")
        if key.startswith("training."):
            cur = _internal_api("GET", "/api/training")["training"]
            temp_cfg = {"training": cur}
            parsed = config.parse_cli_value(key, val) if isinstance(val, str) else val
            config._set_path(temp_cfg, key, parsed)
            return _internal_api("POST", "/api/training", {"training": temp_cfg["training"]})
        if key.startswith("hardware."):
            field = key.split(".", 1)[1]
            parsed = config.parse_cli_value(key, val) if isinstance(val, str) else val
            return _internal_api("POST", "/api/config", {"hardware": {field: parsed}})
        raise ValueError(f"Unsupported key for update_training_config: {key}")
    if isinstance(a.get("training"), dict):
        return _internal_api("POST", "/api/training", {"training": a["training"]})
    raise ValueError("Provide either 'key'+'value' or a 'training' object.")


def _agent_tool_start_training(args):
    a = args or {}
    payload = {"type": a.get("type")}
    if a.get("node"):
        payload["node"] = a["node"]
    if a.get("steps") is not None:
        payload["steps"] = int(a["steps"])
    if a.get("resume") is not None:
        payload["resume"] = bool(a["resume"])
    return _internal_api("POST", "/api/start", payload)


def _agent_tool_stop_training(args):
    return _stop_training_jobs(str((args or {}).get("node") or ""))


def _resolve_worker_id(worker_id):
    """Resolve an agent-supplied worker id ('local', exact name, case-insensitive name)."""
    wid = str(worker_id or "").strip()
    if not wid:
        raise ValueError("worker_id is required (use 'local' for the local worker or a registered worker name).")
    with lock:
        names = list(settings["workers"].keys())
    if wid in names:
        return wid
    if wid.lower() in ("local", "localhost", "local worker"):
        if local_worker_name in names:
            return local_worker_name
        local_nodes = [n for n in names if n.endswith("(lokal)")]
        if len(local_nodes) == 1:
            return local_nodes[0]
        raise ValueError(f"No local worker is registered. Registered workers: {names or 'none'}")
    for n in names:
        if n.lower() == wid.lower():
            return n
    raise ValueError(f"Unknown worker '{wid}'. Registered workers: {names or 'none'}")


def _parse_slot_request(slots, n_exp):
    """Translate agent slot names into one expert slot index.

    Returns (mode, slot) where mode is 'keep', 'auto' or 'set'.
    A worker holds exactly one expert slot; trunk and baseline jobs run on any
    enabled worker that has a slot, so 'trunk'/'baseline' only require a slot.
    """
    if slots is None:
        return "keep", None
    if isinstance(slots, str):
        items = [slots]
    elif isinstance(slots, (list, tuple)):
        items = list(slots)
    elif isinstance(slots, int) and not isinstance(slots, bool):
        items = [slots]
    else:
        raise ValueError("slots must be a list of slot names, a slot name, or 'all'.")
    valid = ", ".join(["trunk", "baseline"] + [f"expert{i}" for i in range(n_exp)])
    expert_idx = []
    saw_all = False
    saw_pipeline = False
    for item in items:
        if isinstance(item, bool):
            raise ValueError(f"Invalid slot {item!r}. Valid slots: {valid}")
        if isinstance(item, int):
            idx = item
        else:
            name = str(item).strip().lower().replace(" ", "").replace("_", "").replace("-", "")
            if name == "all":
                saw_all = True
                continue
            if name in ("trunk", "baseline", "stamm"):
                saw_pipeline = True
                continue
            m = re.fullmatch(r"(?:expert|slot)?(\d+)", name)
            if not m:
                raise ValueError(f"Unknown slot '{item}'. Valid slots: {valid}, or 'all'.")
            idx = int(m.group(1))
        if not 0 <= idx < n_exp:
            raise ValueError(f"Expert slot {idx} is out of range for {n_exp} expert(s). Valid slots: {valid}")
        if idx not in expert_idx:
            expert_idx.append(idx)
    if len(expert_idx) > 1:
        raise ValueError(
            "A worker can be assigned only one expert slot (it is used for that worker's expert job). "
            f"Got expert slots {expert_idx}; assign different experts to different workers."
        )
    if expert_idx:
        return "set", expert_idx[0]
    if saw_all:
        return "auto", None
    if saw_pipeline:
        return "auto", None
    return "keep", None


def _set_worker_enabled_impl(args, *, keep_enabled_if_omitted=False):
    a = args or {}
    name = _resolve_worker_id(a.get("worker_id", a.get("worker", a.get("name"))))
    enabled = a.get("enabled")
    if isinstance(enabled, str):
        low = enabled.strip().lower()
        if low in ("true", "yes", "1", "on", "enable", "enabled"):
            enabled = True
        elif low in ("false", "no", "0", "off", "disable", "disabled"):
            enabled = False
    if enabled is not None and type(enabled) is not bool:
        raise ValueError("enabled must be a boolean.")
    slots = a.get("slots", a.get("slot"))
    with lock:
        n_exp = len(settings["training"]["experts"])
        if name not in settings["workers"]:
            raise ValueError(f"Worker not registered: {name}")
        if name in active:
            raise RuntimeError(f"Worker '{name}' is still training; stop it before changing its assignment.")
        pref = dict(settings["workers"][name])
        if enabled is None:
            enabled = bool(pref.get("enabled")) if keep_enabled_if_omitted else True
            if keep_enabled_if_omitted and not enabled:
                # Assigning slots to a disabled worker enables it so the assignment takes effect.
                enabled = True
        mode, slot = _parse_slot_request(slots, n_exp)
        current = pref.get("slot")
        if current is not None and not (isinstance(current, int) and 0 <= current < n_exp):
            current = None
        note = ""
        if mode == "set":
            new_slot = slot
        else:
            new_slot = current
            if new_slot is None and (enabled or mode == "auto"):
                taken = {
                    p.get("slot") for n, p in settings["workers"].items()
                    if n != name and p.get("slot") is not None
                }
                free = [i for i in range(n_exp) if i not in taken]
                new_slot = free[0] if free else 0
                note = f"Worker had no slot; auto-assigned expert slot {new_slot}."
        if enabled and new_slot is None:
            raise ValueError("Enabled workers require a slot.")
        workers = {**settings["workers"], name: {**pref, "slot": new_slot, "enabled": enabled}}
        config.save({**settings, "workers": workers})
        settings["workers"] = workers
        jobs.pop(name, None)
    event(name, f"Slot {new_slot if new_slot is not None else '-'} | {'enabled' if enabled else 'disabled'} (agent)")
    if new_slot is None:
        assigned = []
    elif enabled:
        assigned = ["trunk", "baseline", f"expert{new_slot}"]
    else:
        assigned = []
    others = []
    with lock:
        for n, p in settings["workers"].items():
            if p.get("enabled") and isinstance(p.get("slot"), int):
                others.append(p["slot"])
    unassigned_experts = [f"expert{i}" for i in range(n_exp) if i not in others]
    return {
        "worker_id": name,
        "enabled": enabled,
        "slot": new_slot,
        "slot_name": f"expert{new_slot}" if new_slot is not None else None,
        "assigned_slots": assigned,
        "unassigned_expert_slots": unassigned_experts,
        "note": note,
        "message": (
            f"Worker '{name}' is now {'enabled' if enabled else 'disabled'}"
            + (f" with expert slot {new_slot}." if new_slot is not None else " without a slot.")
        ),
    }


def _agent_tool_set_worker_enabled(args):
    return _set_worker_enabled_impl(args)


def _agent_tool_assign_worker_slots(args):
    a = dict(args or {})
    if "slots" not in a and "slot" not in a:
        raise ValueError("slots is required (list of slot names such as ['trunk', 'baseline', 'expert0'], or 'all').")
    return _set_worker_enabled_impl(a, keep_enabled_if_omitted=True)


def _corpus_status(training):
    sdir = shards_dir_path(training)
    if sdir is not None and (sdir / dataset.MANIFEST_NAME).is_file():
        size = sum(f.stat().st_size for f in sdir.glob("*") if f.is_file())
        return {"ready": True, "path": str(sdir), "bytes": size, "kind": "shards"}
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


def _agent_tool_training_preflight(args):
    with lock:
        training = settings["training"]
        workers_cfg = {n: dict(p) for n, p in settings["workers"].items()}
        node_state = {n: dict(v) for n, v in nodes.items()}
        roles = dict(settings["roles"])
        hardware = dict(settings["hardware"])
        busy = {n: bool(active.get(n) or n in jobs) for n in workers_cfg}
        rid = active_run_id
    n_exp = len(training["experts"])
    required = ["trunk", "baseline"] + [f"expert{i}" for i in range(n_exp)]
    now = time.time()
    enabled_workers, disabled_workers, worker_infos = [], [], []
    slot_owner = {}
    blockers, warnings = [], []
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
            if slot is None:
                blockers.append(f"Worker '{n}' is enabled but has no expert slot assigned")
            elif not 0 <= slot < n_exp:
                blockers.append(f"Worker '{n}' has slot {slot}, which is out of range for {n_exp} expert(s)")
            else:
                slot_owner.setdefault(slot, []).append(n)
            if not online:
                blockers.append(f"Enabled worker '{n}' is offline")
            if n == local_worker_name and (not roles.get("worker") or roles.get("worker_target") != "local"):
                blockers.append(f"Local worker '{n}' is disabled in instance roles")
            if caps.get("device_error"):
                warnings.append(f"Worker '{n}' reported a device error: {caps['device_error']}")
        else:
            disabled_workers.append(n)
    if not workers_cfg:
        blockers.append("No workers are registered")
    elif not enabled_workers:
        blockers.append("No worker is enabled; enable a worker and assign it a slot (set_worker_enabled)")
    assigned = []
    missing = []
    pipeline_ok = any(
        pref.get("enabled") and pref.get("slot") is not None and 0 <= pref.get("slot") < n_exp
        for pref in workers_cfg.values()
    )
    for part in ("trunk", "baseline"):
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
        blockers.append("No enabled worker with a slot is available to train trunk/baseline")
    corpus = _corpus_status(training)
    if not corpus["ready"]:
        blockers.append(f"Corpus is missing or too small: {corpus['path']}")
    else:
        try:
            shards(training)
        except Exception as ex:
            blockers.append(f"Corpus cannot be split for the configured architecture: {ex}")
    if not roles.get("coordinator", True):
        blockers.append("Coordinator role is disabled on this instance")
    device_pref = hardware.get("device", "auto")
    return {
        "ready": not blockers,
        "run_id": rid,
        "preset": training.get("preset"),
        "required_slots": required,
        "assigned_slots": assigned,
        "missing_slots": missing,
        "enabled_workers": enabled_workers,
        "disabled_workers": disabled_workers,
        "workers": worker_infos,
        "corpus": corpus,
        "device": {"preference": device_pref, "precision": hardware.get("precision", "auto")},
        "blockers": blockers,
        "warnings": warnings,
    }


def _agent_tool_list_runs(args):
    runs = []
    for r in list_runs():
        rdir = _persist_dir_for(r["run_id"])
        runs.append({
            **r,
            "has_metrics": bool(rdir and (rdir / METRICS_FILE).is_file()),
            "has_logs": bool(rdir and (rdir / LOGS_FILE).is_file()),
        })
    return {"runs": runs, "active_run_id": active_run_id}


def _agent_tool_get_run_metrics(args):
    a = args or {}
    rid = str(a.get("run_id") or "").strip()
    if not rid:
        rid = active_run_id or latest_persisted_run_id(METRICS_FILE) or ""
        if not rid:
            runs = list_runs()
            rid = runs[0]["run_id"] if runs else ""
    if not rid:
        return {"run_id": None, "curves": {}, "summary": {}, "records": [], "persisted": False, "message": "No runs found."}
    if not _run_exists(rid):
        raise ValueError(f"Unknown run: {rid}")
    payload = _run_metrics_payload(rid)
    if not payload["curves"] and rid == active_run_id:
        with lock:
            payload["curves"] = {k: list(v) for k, v in curves.items()}
        payload["source"] = "memory"
    return payload



def _get_agent_settings_snapshot():
    with lock:
        return {
            "agent": dict(settings.get("agent") or config.default_agent()),
            "providers": list(settings.get("providers") or []),
        }


agent_harness = agent.AgentHarness(
    get_settings=_get_agent_settings_snapshot,
    tool_handlers={
        "get_status": _agent_tool_get_status,
        "get_logs": _agent_tool_get_logs,
        "list_workers": _agent_tool_list_workers,
        "get_training_config": _agent_tool_get_training_config,
        "list_presets": _agent_tool_list_presets,
        "get_federation_status": _agent_tool_get_federation_status,
        "list_federated_models": _agent_tool_list_federated_models,
        "run_inference": _agent_tool_run_inference,
        "apply_preset": _agent_tool_apply_preset,
        "update_training_config": _agent_tool_update_training_config,
        "start_training": _agent_tool_start_training,
        "stop_training": _agent_tool_stop_training,
        "set_worker_enabled": _agent_tool_set_worker_enabled,
        "assign_worker_slots": _agent_tool_assign_worker_slots,
        "training_preflight": _agent_tool_training_preflight,
        "list_runs": _agent_tool_list_runs,
        "get_run_metrics": _agent_tool_get_run_metrics,
    },
    on_event=event,
)


def _serialize_providers_with_auth(providers_list):
    out = []
    for p in providers_list:
        item = dict(p)
        item["auth"] = agent_auth.public_status(p["name"], p)
        out.append(item)
    return out


def _find_provider(pid: str):
    target = str(pid or "").strip().lower()
    with lock:
        for p in (settings.get("providers") or []):
            if p["name"].lower() == target:
                return dict(p)
    return None


@app.route("/api/agent/config", methods=["GET", "POST"])
def api_agent_config():
    err = _require_api_token()
    if err:
        return err
    if request.method == "GET":
        with lock:
            return H().send({
                "agent": dict(settings.get("agent") or config.default_agent()),
                "providers": _serialize_providers_with_auth(settings.get("providers") or []),
                "mcp_command": {
                    "command": sys.executable,
                    "args": [str(ROOT / "mcp_server.py")],
                },
            })
    d, perr = _parse_agent_json()
    if perr:
        return perr
    try:
        with lock:
            cur = dict(settings.get("agent") or config.default_agent())
            merged = {**cur, **d}
            validated = config.validate_agent(merged)
            updated = {**settings, "agent": validated}
            config.save(updated)
            settings["agent"] = validated
        event("Agent", f"Agent config updated (mode={validated['autonomy_mode']}, default_provider={validated['default_provider'] or 'auto'})")
        return H().send({"agent": validated})
    except (ValueError, KeyError, TypeError) as ex:
        return H().send({"error": str(ex)}, code=400)


@app.route("/api/agent/providers", methods=["GET", "POST"])
def api_agent_providers():
    err = _require_api_token()
    if err:
        return err
    if request.method == "GET":
        with lock:
            return H().send({"providers": _serialize_providers_with_auth(settings.get("providers") or [])})
    d, perr = _parse_agent_json()
    if perr:
        return perr
    try:
        with lock:
            updated = config.add_provider(settings, d)
            config.save(updated)
            settings["providers"] = updated["providers"]
            saved = next(p for p in settings["providers"] if p["name"].lower() == str(d.get("name", "")).strip().lower())
            item = dict(saved)
            item["auth"] = agent_auth.public_status(saved["name"], saved)
        event("Agent", f"Provider saved: {saved['name']} ({saved['type']})")
        return H().send({"provider": item, "providers": _serialize_providers_with_auth(settings["providers"])})
    except (ValueError, KeyError, TypeError) as ex:
        return H().send({"error": str(ex)}, code=400)


@app.route("/api/agent/providers/<pid>", methods=["DELETE"])
def api_agent_provider_delete(pid):
    err = _require_api_token()
    if err:
        return err
    with lock:
        updated, removed = config.remove_provider(settings, pid)
        if not removed:
            return H().send({"error": f"Provider '{pid}' not found"}, code=404)
        # Clear default_provider if it pointed to the deleted provider
        ag = dict(settings.get("agent") or config.default_agent())
        if ag.get("default_provider", "").lower() == pid.strip().lower():
            ag["default_provider"] = ""
            updated["agent"] = ag
        config.save(updated)
        settings["providers"] = updated["providers"]
        settings["agent"] = updated.get("agent", settings.get("agent"))
    agent_auth.delete_token(pid)
    event("Agent", f"Provider removed: {pid}")
    return H().send({"removed": pid, "providers": _serialize_providers_with_auth(settings["providers"])})


@app.route("/api/agent/providers/<pid>/test", methods=["POST"])
def api_agent_provider_test(pid):
    err = _require_api_token()
    if err:
        return err
    prov = _find_provider(pid)
    if prov is None:
        return H().send({"error": f"Provider '{pid}' not found"}, code=404)
    res = agent.test_provider(prov)
    return H().send(res)


@app.route("/api/agent/providers/<pid>/models", methods=["GET"])
def api_agent_provider_models(pid):
    err = _require_api_token()
    if err:
        return err
    prov = _find_provider(pid)
    if prov is None:
        return H().send({"error": f"Provider '{pid}' not found"}, code=404)
    res = agent.list_provider_models(prov)
    return H().send(res)


@app.route("/api/agent/auth/<pid>/status", methods=["GET"])
def api_agent_auth_status(pid):
    err = _require_api_token()
    if err:
        return err
    prov = _find_provider(pid)
    if prov is None:
        return H().send({"error": f"Provider '{pid}' not found"}, code=404)
    return H().send({"provider": prov["name"], "auth": agent_auth.auth_status(prov["name"], prov)})


@app.route("/api/agent/auth/<pid>/start", methods=["POST"])
def api_agent_auth_start(pid):
    err = _require_api_token()
    if err:
        return err
    prov = _find_provider(pid)
    if prov is None:
        return H().send({"error": f"Provider '{pid}' not found"}, code=404)
    d, perr = _parse_agent_json()
    if perr:
        return perr
    try:
        res = agent_auth.start_oauth(
            prov["name"],
            prov["type"],
            redirect_uri=str(d.get("redirect_uri") or ""),
            provider_entry=prov,
        )
        return H().send(res)
    except (ValueError, RuntimeError) as ex:
        return H().send({"error": str(ex)}, code=400)


@app.route("/api/agent/auth/<pid>/complete", methods=["POST"])
def api_agent_auth_complete(pid):
    err = _require_api_token()
    if err:
        return err
    prov = _find_provider(pid)
    if prov is None:
        return H().send({"error": f"Provider '{pid}' not found"}, code=404)
    d, perr = _parse_agent_json()
    if perr:
        return perr
    try:
        status = agent_auth.complete_oauth(
            prov["name"],
            prov["type"],
            code=str(d.get("code") or ""),
            callback_url=str(d.get("callback_url") or ""),
            token=str(d.get("token") or ""),
            state=str(d.get("state") or ""),
            account_label=str(d.get("account_label") or ""),
        )
        event("Agent", f"Authentication completed for provider: {prov['name']}")
        return H().send({"provider": prov["name"], "auth": status})
    except (ValueError, RuntimeError) as ex:
        return H().send({"error": str(ex)}, code=400)


@app.route("/api/agent/auth/<pid>", methods=["DELETE"])
def api_agent_auth_delete(pid):
    err = _require_api_token()
    if err:
        return err
    prov = _find_provider(pid)
    if prov is None:
        return H().send({"error": f"Provider '{pid}' not found"}, code=404)
    agent_auth.sign_out(prov["name"])
    event("Agent", f"Signed out provider: {prov['name']}")
    return H().send({"provider": prov["name"], "auth": agent_auth.public_status(prov["name"], prov)})


@app.route("/api/agent/tools", methods=["GET"])
def api_agent_tools():
    err = _require_api_token()
    if err:
        return err
    return H().send({"tools": agent_harness.list_tools()})


@app.route("/api/agent/sessions", methods=["GET", "POST"])
def api_agent_sessions():
    err = _require_api_token()
    if err:
        return err
    if request.method == "GET":
        return H().send({"sessions": agent_harness.list_sessions()})
    d, perr = _parse_agent_json()
    if perr:
        return perr
    try:
        sess = agent_harness.create_session(
            provider=str(d.get("provider") or ""),
            autonomy_mode=str(d.get("autonomy_mode") or ""),
        )
        return H().send({"session": sess})
    except (ValueError, RuntimeError) as ex:
        return H().send({"error": str(ex)}, code=400)


@app.route("/api/agent/sessions/<sid>", methods=["GET"])
def api_agent_session_get(sid):
    err = _require_api_token()
    if err:
        return err
    try:
        return H().send({"session": agent_harness.get_session(sid)})
    except KeyError as ex:
        return H().send({"error": str(ex)}, code=404)


@app.route("/api/agent/sessions/<sid>/message", methods=["POST"])
def api_agent_session_message(sid):
    err = _require_api_token()
    if err:
        return err
    d, perr = _parse_agent_json()
    if perr:
        return perr
    try:
        sess = agent_harness.send_message(
            sid,
            str(d.get("content") or d.get("message") or ""),
            provider=str(d.get("provider") or ""),
            autonomy_mode=str(d.get("autonomy_mode") or ""),
        )
        return H().send({"session": sess})
    except KeyError as ex:
        return H().send({"error": str(ex)}, code=404)
    except (ValueError, RuntimeError) as ex:
        return H().send({"error": str(ex)}, code=400)


@app.route("/api/agent/sessions/<sid>/approve", methods=["POST"])
def api_agent_session_approve(sid):
    err = _require_api_token()
    if err:
        return err
    d, perr = _parse_agent_json()
    if perr:
        return perr
    if "approve" not in d or type(d["approve"]) is not bool:
        return H().send({"error": "'approve' boolean is required"}, code=400)
    try:
        sess = agent_harness.approve_tool(
            sid,
            d["approve"],
            approval_id=str(d.get("approval_id") or ""),
        )
        return H().send({"session": sess})
    except KeyError as ex:
        return H().send({"error": str(ex)}, code=404)
    except (ValueError, RuntimeError) as ex:
        return H().send({"error": str(ex)}, code=400)


@app.route("/api/agent/sessions/<sid>/stop", methods=["POST"])
def api_agent_session_stop(sid):
    err = _require_api_token()
    if err:
        return err
    try:
        return H().send({"session": agent_harness.stop_session(sid)})
    except KeyError as ex:
        return H().send({"error": str(ex)}, code=404)


# ---------------------------------------------------------------------------
# Phase 8: Direct IP Peer Networking, Instance Radar & Firewall Endpoints
# ---------------------------------------------------------------------------

def _parse_radar_json():
    raw = request.get_data(cache=False)
    if not raw.strip():
        return {}, None
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None, H().send({"error": "Invalid JSON body"}, code=400)
    if not isinstance(data, dict):
        return None, H().send({"error": "JSON body must be an object"}, code=400)
    return data, None


@app.route("/api/radar/knock", methods=["POST"])
def api_radar_knock():
    """Public peer knock endpoint evaluated by this instance's Firewall policy."""
    d, perr = _parse_radar_json()
    if perr:
        return perr
    remote_ip = request.remote_addr or ""
    with lock:
        local_roles = dict(settings["roles"])
    code, body = radar_manager.evaluate_knock(
        d,
        remote_ip=remote_ip,
        local_roles=local_roles,
        local_capabilities=own_capabilities(),
    )
    return H().send(body, code=code)


@app.route("/api/radar/knock/<knock_id>", methods=["GET"])
def api_radar_knock_poll(knock_id):
    """Public one-time secret claim endpoint authenticated by X-Knock-Secret."""
    poll_secret = request.headers.get("X-Knock-Secret", "")
    with lock:
        local_roles = dict(settings["roles"])
    code, body = radar_manager.poll_knock(knock_id, poll_secret, local_roles=local_roles)
    return H().send(body, code=code)


def _radar_public_state(scan=False):
    if scan and lan_radar.is_running():
        lan_radar.broadcast_now()
    st = radar_manager.public_state(discovered=lan_radar.discovered_peers())
    with lock:
        bhost = str(active_address.get("bind_host") or settings["network"]["bind_host"] or "")
    st["lan_radar"] = lan_radar.status()
    st["bind_host"] = bhost
    st["loopback_only"] = bhost in ("127.0.0.1", "localhost", "::1")
    return st


@app.route("/api/radar/state", methods=["GET"])
def api_radar_state():
    err = _require_api_token()
    if err:
        return err
    scan = str(request.args.get("scan", "")).strip().lower() in ("1", "true", "yes")
    return H().send(_radar_public_state(scan=scan))


@app.route("/api/radar/firewall", methods=["POST"])
def api_radar_firewall():
    err = _require_api_token()
    if err:
        return err
    d, perr = _parse_radar_json()
    if perr:
        return perr
    try:
        with lock:
            new_fw = config.validate_firewall(d, base=settings.get("firewall"))
            updated = {**settings, "firewall": new_fw}
            if isinstance(d.get("instance"), dict):
                updated["instance"] = config.validate_instance(d["instance"], base=settings.get("instance"))
            config.save(updated)
            settings["firewall"] = updated["firewall"]
            if "instance" in updated:
                settings["instance"] = updated["instance"]
        if os.environ.get("TN_NO_LAN_RADAR") != "1":
            if new_fw["lan_discovery"] and not lan_radar.is_running() and active_address.get("port"):
                lan_radar.start(port=new_fw["lan_discovery_port"])
            elif not new_fw["lan_discovery"] and lan_radar.is_running():
                lan_radar.stop()
        event("Radar", f"Firewall updated: mode={new_fw['mode']}, max_peers={new_fw['max_peers']}")
        return H().send(_radar_public_state())
    except (ValueError, KeyError, TypeError) as ex:
        return H().send({"error": str(ex)}, code=400)


@app.route("/api/radar/connect", methods=["POST"])
def api_radar_connect():
    err = _require_api_token()
    if err:
        return err
    d, perr = _parse_radar_json()
    if perr:
        return perr
    target = str(d.get("address") or d.get("target") or "").strip()
    target_role = str(d.get("role") or d.get("target_role") or "auto").strip().lower()
    with lock:
        local_roles = dict(settings["roles"])
        adv_host = settings["network"]["advertise_host"]
        port = int(active_address.get("port") or settings["network"]["port"])
    local_addr = f"http://{adv_host}:{port}"
    try:
        link = radar_manager.connect_to_peer(
            target,
            target_role=target_role,
            local_address=local_addr,
            local_roles=local_roles,
            local_capabilities=own_capabilities(),
        )
        return H().send({"link": link, "state": _radar_public_state()})
    except (ValueError, RuntimeError) as ex:
        return H().send({"error": str(ex)}, code=400)


@app.route("/api/radar/outbound/<path:key>/poll", methods=["POST"])
def api_radar_outbound_poll(key):
    err = _require_api_token()
    if err:
        return err
    fixed_key = re.sub(r"^(https?):/([^/])", r"\1://\2", key)
    try:
        link = radar_manager.poll_outbound_link(fixed_key)
        return H().send({"link": link, "state": _radar_public_state()})
    except KeyError as ex:
        return H().send({"error": str(ex)}, code=404)
    except (ValueError, RuntimeError) as ex:
        return H().send({"error": str(ex)}, code=400)


@app.route("/api/radar/peers/<instance_id>/<action>", methods=["POST"])
def api_radar_peer_action(instance_id, action):
    err = _require_api_token()
    if err:
        return err
    actions = {
        "approve": radar_manager.approve_peer,
        "reject": radar_manager.reject_peer,
        "revoke": radar_manager.revoke_peer,
        "ban": radar_manager.ban_peer,
        "unban": radar_manager.unban_peer,
    }
    fn = actions.get(action)
    if fn is None:
        return H().send({"error": f"Unknown radar peer action: {action}"}, code=404)
    try:
        peer = fn(instance_id)
        return H().send({"peer": peer, "state": _radar_public_state()})
    except KeyError as ex:
        return H().send({"error": str(ex)}, code=404)
    except ValueError as ex:
        return H().send({"error": str(ex)}, code=400)


def _run_metrics_payload(run_id):
    records, run_curves = load_run_metrics(run_id)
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


@app.route("/api/runs", methods=["GET"])
def api_runs_list():
    err = _require_api_token()
    if err:
        return err
    runs = []
    for r in list_runs():
        rdir = _persist_dir_for(r["run_id"])
        runs.append({
            **r,
            "has_metrics": bool(rdir and (rdir / METRICS_FILE).is_file()),
            "has_logs": bool(rdir and (rdir / LOGS_FILE).is_file()),
        })
    return H().send({"runs": runs, "active_run_id": active_run_id})


@app.route("/api/runs/<run_id>/metrics", methods=["GET"])
def api_run_metrics(run_id):
    err = _require_api_token()
    if err:
        return err
    if not _run_exists(run_id):
        return H().send({"error": f"Unknown run: {run_id}"}, code=404)
    return H().send(_run_metrics_payload(run_id))


@app.route("/api/runs/<run_id>/logs", methods=["GET"])
def api_run_logs(run_id):
    err = _require_api_token()
    if err:
        return err
    if not _run_exists(run_id):
        return H().send({"error": f"Unknown run: {run_id}"}, code=404)
    entries = read_run_logs(run_id)
    return H().send({"run_id": run_id, "events": entries, "entries": entries, "total": len(entries)})



@app.route("/api/hardware/audit", methods=["GET"])
def api_hardware_audit():
    err = _require_api_token()
    if err:
        return err
    import hardware
    report = hardware.audit_hardware(prefix=str(config.ROOT))
    return H().send(report)


@app.route("/api/wizard", methods=["GET"])
def api_wizard_state():
    err = _require_api_token()
    if err:
        return err
    import hardware
    with lock:
        cfg_snap = {
            "setup_completed": bool(settings.get("setup_completed", False)),
            "instance": dict(settings.get("instance", {})),
            "roles": dict(settings.get("roles", {})),
            "hardware": dict(settings.get("hardware", {})),
            "preset": settings["training"].get("preset", "default"),
            "firewall": dict(settings.get("firewall", {})),
            "agent": {
                "default_provider": settings.get("agent", {}).get("default_provider", ""),
                "autonomy_mode": settings.get("agent", {}).get("autonomy_mode", "ask"),
                "providers": [p.get("name") for p in settings.get("providers", [])],
            },
        }
    return H().send({
        **cfg_snap,
        "presets": config.presets_info(),
        "hardware_audit": hardware.audit_hardware(prefix=str(config.ROOT)),
    })


@app.route("/api/wizard/complete", methods=["POST"])
def api_wizard_complete():
    global active_run_id
    err = _require_api_token()
    if err:
        return err
    try:
        raw = request.get_data() or b"{}"
        d = json.loads(raw)
        if not isinstance(d, dict):
            raise ValueError("Wizard payload must be a JSON object")
        with lock:
            updated = copy.deepcopy(settings)
            if not d.get("skip"):
                # 1. Instance name
                if isinstance(d.get("instance_name"), str) and d["instance_name"].strip():
                    updated["instance"] = config.validate_instance(
                        {"name": d["instance_name"].strip()},
                        base=updated.get("instance"),
                    )
                # 2. Role
                if isinstance(d.get("roles"), dict):
                    r = d["roles"]
                    updated["roles"] = {
                        "coordinator": bool(r.get("coordinator", True)),
                        "worker": bool(r.get("worker", True)),
                        "broker": bool(r.get("broker", False)),
                        "worker_target": r.get("worker_target", "local") if r.get("worker_target") in ("local", "remote") else "local",
                    }
                elif isinstance(d.get("role"), str) and d["role"].strip():
                    role = d["role"].strip().lower()
                    if role == "coordinator":
                        updated["roles"] = {"coordinator": True, "worker": True, "broker": False, "worker_target": "local"}
                    elif role == "worker":
                        updated["roles"] = {"coordinator": False, "worker": True, "broker": False, "worker_target": "remote"}
                    elif role == "broker":
                        updated["roles"] = {"coordinator": False, "worker": False, "broker": True, "worker_target": "local"}
                    else:
                        raise ValueError("role must be one of: coordinator, worker, broker")
                # 3. Preset
                old_hash = config.arch_hash(settings["training"])
                if isinstance(d.get("preset"), str) and d["preset"].strip():
                    if active or jobs or merge_running:
                        return H().send({"error": "Cannot change preset while training or merge is active"}, code=409)
                    config.apply_preset(updated, d["preset"].strip())
                # 4. Hardware
                hw_patch = {}
                for k in ("device", "precision", "merge_device"):
                    if k in d and d[k] is not None:
                        hw_patch[k] = d[k]
                if hw_patch:
                    updated["hardware"] = config.validate_hardware(hw_patch, base=updated.get("hardware"))
                # 5. Firewall
                if isinstance(d.get("firewall"), dict):
                    updated["firewall"] = config.validate_firewall(d["firewall"], base=updated.get("firewall"))
                # 6. Optional Agent provider
                ag_in = d.get("agent")
                if isinstance(ag_in, dict) and not ag_in.get("skip"):
                    pname = str(ag_in.get("provider_name") or "").strip()
                    pmodel = str(ag_in.get("model") or "").strip()
                    ptype = str(ag_in.get("provider_type") or "openai_compatible").strip()
                    if pname and pmodel:
                        entry = {
                            "name": pname,
                            "type": ptype,
                            "base_url": str(ag_in.get("base_url") or "").strip(),
                            "model": pmodel,
                            "api_key_env": str(ag_in.get("api_key_env") or "").strip(),
                            "enabled": True,
                        }
                        if ag_in.get("auth_mode"):
                            entry["auth_mode"] = str(ag_in["auth_mode"]).strip()
                        updated = config.add_provider(updated, entry)
                        updated["agent"]["default_provider"] = pname
                    if ag_in.get("autonomy_mode") in config.AGENT_AUTONOMY_MODES:
                        updated["agent"]["autonomy_mode"] = ag_in["autonomy_mode"]

            updated["setup_completed"] = True
            config.save(updated)
            settings.clear()
            settings.update(updated)
            new_hash = config.arch_hash(settings["training"])
            if not d.get("skip") and new_hash != old_hash:
                active_run_id = None
                curves.clear()
                result.clear()
                result["status"] = "Not merged yet."
            event("Wizard", "First-run setup skipped" if d.get("skip") else f"First-run setup completed (instance={settings['instance']['name']}, preset={settings['training']['preset']})")
            resp_payload = {
                "ok": True,
                "setup_completed": True,
                "instance": dict(settings["instance"]),
                "roles": dict(settings["roles"]),
                "hardware": dict(settings["hardware"]),
                "preset": settings["training"]["preset"],
                "firewall": dict(settings["firewall"]),
                "agent": dict(settings["agent"]),
            }
        if settings["roles"].get("coordinator") and settings["roles"].get("worker") and settings["roles"].get("worker_target") == "local":
            ensure_local_worker_registered()
        return H().send(resp_payload)
    except (ValueError, KeyError, TypeError) as ex:
        return H().send({"error": str(ex)}, code=400)


@app.route("/", methods=["GET"])
@app.route("/api/<path:unused>", methods=["GET", "POST", "PUT"])
def dispatch(unused=None):
    return H().handle_any()


@app.errorhandler(413)
def too_large(_):
    return H().send({"error": "Request too large"}, code=413)


def run_local_worker(stop, host, port, name, device):
    """Reconcile runtime roles with one supervised child. Drain on role changes."""
    address = "127.0.0.1" if host in ("0.0.0.0", "", "::") else host
    stopfile = config.STATE / f"worker-stop-{os.getpid()}"
    proc = None
    current = None
    retry = 0

    def desired():
        with lock:
            roles = dict(settings["roles"])
            hw_dev = settings["hardware"]["device"]
        if not roles["worker"]:
            return None
        if roles["worker_target"] == "local" and roles["coordinator"]:
            return (f"http://{address}:{port}", name, hw_dev, TOKEN, None, True)
        if roles["worker_target"] == "remote":
            rem = configured_remote()
            if rem:
                p = pairing.load_worker()
                if p and p["server"] == "http://" + rem:
                    return (p["server"], p.get("name") or socket.gethostname(), hw_dev, p["token"], None, False)
                peer_auth = radar_manager.get_outbound_auth(rem)
                if peer_auth is not None:
                    norm_rem = radar.normalize_target_address(rem)
                    inst_name = (settings.get("instance") or {}).get("name") or socket.gethostname()
                    return (norm_rem, inst_name, hw_dev, None, peer_auth, False)
        return None

    try:
        while not stop.is_set():
            want = desired()
            if proc is not None and proc.poll() is not None:
                if current is not None and current[5]:
                    with lock:
                        if current[1] in nodes:
                            nodes[current[1]]["seen"] = 0
                event(current[1] if current else "Worker", "Worker process exited")
                proc = None
                current = None
                retry = time.monotonic() + 0.5
            if proc is not None and want != current:
                stopfile.touch()
                worker_runtime.update({"phase": "draining", "target": current[0]})
            elif proc is not None and stopfile.exists():
                worker_runtime.update({"phase": "draining", "target": current[0]})
            elif proc is None and want is not None and time.monotonic() >= retry:
                stopfile.unlink(missing_ok=True)
                url, worker_name, dev, tok, peer_auth, local = want
                command = [sys.executable, "-u", str(ROOT / "node.py"), url, "--name", worker_name, "--device", dev, "--stop-file", str(stopfile)]
                if local:
                    ensure_local_worker_registered()
                    command.append("--local-worker")
                child_env = dict(os.environ)
                child_env.pop("TN_TOKEN", None)
                child_env.pop("TN_PEER_ID", None)
                child_env.pop("TN_PEER_SECRET", None)
                secret_to_redact = ""
                if peer_auth is not None:
                    child_env["TN_PEER_ID"] = peer_auth[0]
                    child_env["TN_PEER_SECRET"] = peer_auth[1]
                    secret_to_redact = peer_auth[1]
                else:
                    child_env["TN_TOKEN"] = tok
                    secret_to_redact = tok
                try:
                    proc = subprocess.Popen(command, cwd=ROOT, env=child_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
                    current = want
                    event(worker_name, f"Worker process started · Target {url}")

                    def collect(child, worker_name, local, secret):
                        for line in child.stdout:
                            line = line.strip().replace(secret, "[redacted]")
                            if not line or (local and line.startswith("TRAIN ")):
                                continue
                            event(worker_name, line, "TRAIN" if line.startswith("TRAIN ") else "ERROR" if any(word in line for word in ("Error:", "Training failed:", "Fehler", "fehlgeschlagen")) else "INFO")
                        child.stdout.close()

                    threading.Thread(target=collect, args=(proc, worker_name, local, secret_to_redact), daemon=True).start()
                    worker_runtime.update({"phase": "running", "target": url, "device": dev, "name": worker_name})
                except OSError as ex:
                    event(worker_name, f"Worker failed to start: {ex}", "ERROR")
                    retry = time.monotonic() + 3
                    worker_runtime.update({"phase": "error", "target": url})
            elif proc is None and want is None:
                with lock:
                    role = dict(settings["roles"])
                    hw_dev = settings["hardware"]["device"]
                worker_runtime.update({"phase": "waiting_pair" if role["worker"] else "disabled", "target": None, "device": hw_dev, "name": None})
            stop.wait(0.25)
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        stopfile.unlink(missing_ok=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--print-token", action="store_true", help="Explicitly display the token in the terminal")
    ap.add_argument("--no-local-worker", action="store_true", help="Run as coordinator only")
    ap.add_argument("--local-worker-name", default=f"{socket.gethostname()} (lokal)")
    ap.add_argument("--local-worker-device", type=str, default="auto", help="auto, cpu, cuda, cuda:<index>, xpu, xpu:<index> or mps")
    a = ap.parse_args()
    local_worker_name = valid_name(a.local_worker_name)
    if a.no_local_worker:
        settings["roles"]["worker"] = False
    try:
        a.local_worker_device = config.validate_device_pref(a.local_worker_device, "--local-worker-device")
    except ValueError as ex:
        ap.error(str(ex))
    if a.local_worker_device != "auto":
        settings["hardware"]["device"] = a.local_worker_device
    cfg = config.load()
    config.ensure_instance_identity(cfg)
    settings["instance"] = cfg["instance"]
    settings["firewall"] = cfg["firewall"]
    host = a.host if a.host is not None else cfg["network"]["bind_host"]
    port = a.port if a.port is not None else cfg["network"]["port"]
    active_address.update({"bind_host": host, "port": port})
    print(f"Panel: http://{cfg['network']['advertise_host']}:{port} (Bind: {host}:{port})", flush=True)
    if a.print_token:
        print(f"Token: {TOKEN}", flush=True)
    if not corpus_ready():
        print("No corpus found; upload one in the panel.", flush=True)
    # Bind first; do not spawn a local worker if the service port is unusable.
    server = create_server(app, host=host, port=port, threads=8, max_request_body_size=50_000_000)
    event("Instance", f"TensorNets started · {host}:{port}")
    stop = threading.Event()
    thread = None

    def terminate(_signal, _frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, terminate)
    fed_thread = None
    try:
        thread = threading.Thread(target=run_local_worker, args=(stop, host, port, local_worker_name, a.local_worker_device), daemon=True)
        thread.start()
        fed_thread = threading.Thread(target=run_federation_loop, args=(stop,), daemon=True)
        fed_thread.start()
        if settings["firewall"].get("lan_discovery", True) and os.environ.get("TN_NO_LAN_RADAR") != "1":
            lan_radar.start(port=settings["firewall"].get("lan_discovery_port", 8709))
        server.run()
    finally:
        stop.set()
        lan_radar.stop()
        radar_manager.stop_all_pollers()
        if thread is not None:
            thread.join(timeout=6)
        if fed_thread is not None:
            fed_thread.join(timeout=3)
        server.close()
