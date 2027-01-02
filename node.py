"""Compute node:  TN_TOKEN=... python node.py http://<server>:8700 --name hal --slot 2"""
import argparse
from contextvars import ContextVar
import http.client
import hashlib
import json
import math
import os
import re
import socket
import threading
import time
import urllib.error
import urllib.request
import eventlog
import traceback
from urllib.parse import urlparse, quote
from pathlib import Path
import numpy as np
import config
if __name__ == "__main__":
    config.require_network_layout()

import core
import architecture
import dataset
from tensornets.network import pairing
import tokenizer
from tensornets.network import swarm
import prepared_peer
import corpus_worker
from corpus_builder import SourceDeferred

PROTOCOL = 18
_swarm_cache = None
_swarm_key = None
_prepared_peer = None

def worker_swarm(job):
    global _swarm_cache, _swarm_key
    try:
        enabled = config.load()['network'].get('private_swarm', False)
        rid = job.get('run_id') if enabled else None
        key = (a.server, a.name, rid) if rid else None
        if key != _swarm_key:
            if _swarm_cache is not None:
                _swarm_cache.close()
            _swarm_cache = None
            _swarm_key = None
            if key:
                if not isinstance(rid, str) or not re.fullmatch(r'[A-Za-z0-9._-]{1,80}', rid) or rid in ('.', '..'):
                    raise ValueError('Invalid swarm run ID')
                cache_dir = config.ROOT / 'run' / rid
                cache_dir.mkdir(parents=True, exist_ok=True)
                _swarm_cache = swarm.WorkerCache(a.server, a.name, rid, cache_dir, call)
                _swarm_key = key
        return _swarm_cache
    except Exception as ex:
        print(f'Swarm unavailable; using existing HTTP/source transport ({type(ex).__name__})', flush=True)
        eventlog.emit('swarm', 'swarm_unavailable', 'Swarm listener unavailable; using HTTP/source transport', 'WARN', error_type=type(ex).__name__, reason=str(ex))
        return None



def _device_pref(value):
    try:
        core.parse_device_pref(value)
    except ValueError as ex:
        raise argparse.ArgumentTypeError(str(ex))
    return value.strip().lower()


def _non_negative_int(value):
    val = int(value)
    if val < 0:
        raise argparse.ArgumentTypeError("slot must be >= 0")
    return val


ap = argparse.ArgumentParser()
ap.add_argument("server", nargs="?")
ap.add_argument("--name", default=None)
ap.add_argument("--slot", type=_non_negative_int, default=None, help="Optional initial slot assignment; otherwise select it in the panel")
ap.add_argument("--device", default="auto", type=_device_pref, help="Compute device: auto, cpu, cuda, cuda:<index>, xpu, xpu:<index>, mps or vulkan:<index> (default: auto)")
ap.add_argument("--precision", default=None, type=str, choices=list(core.PRECISIONS), help="Training precision override: auto, fp32, bf16 or fp16 (default: job or local hardware.precision)")
ap.add_argument("--once", action="store_true", help="Poll once (diagnostics)")
ap.add_argument("--local-worker", action="store_true", help=argparse.SUPPRESS)
ap.add_argument("--stop-file", help=argparse.SUPPRESS)
ap.add_argument("--listen", nargs="?", const="", default=None, metavar="IP:PORT", help="One-time pairing window (default LAN IP:8700)")
ap.add_argument("--pair-timeout", type=int, default=300)
ap.add_argument("--allow-coordinator", help="Optionally allow pairing only from this coordinator IP")
ap.add_argument("--re-pair", action="store_true", help="Explicitly replace existing pairing")
a = None
dev = "cpu"
caps = {"protocol": PROTOCOL, "backend": "cpu", "device_name": "cpu"}


def local_precision():
    if a is not None and a.precision:
        return a.precision
    try:
        return config.load()["hardware"].get("precision", "auto")
    except Exception:
        return "auto"


def _init_cli():
    global a, dev, caps
    a = ap.parse_args()
    try:
        dev = core.device(a.device)
    except ValueError as ex:
        ap.error(str(ex))
    caps = core.collect_capabilities(a.device, resolved_device=dev)
    caps["protocol"] = PROTOCOL
    try:
        from importlib.metadata import version
        caps["peft_version"]=version("peft")
    except Exception:pass
    if not a.name:
        stored = pairing.load_worker() if a.server is None else None
        a.name = (stored or {}).get("name") or socket.gethostname()
    if a.server and a.listen is not None:
        ap.error("Specify either a server URL or --listen, not both")
    if a.re_pair and a.listen is None:
        ap.error("--re-pair requires --listen")
    if a.listen is not None:
        if not 1 <= a.pair_timeout <= 900:
            ap.error("Pairing timeout must be 1–900 seconds")
        try:
            paired = pairing.listen(a.listen or f"{config.lan_ip()}:8700", a.name, dev, a.pair_timeout, a.allow_coordinator, a.re_pair)
        except (OSError, ValueError, TimeoutError) as ex:
            ap.error(str(ex))
        a.server = paired["server"]
        os.environ["TN_TOKEN"] = paired["token"]
    elif a.server is None:
        paired = pairing.load_worker()
        if not paired:
            ap.error("Specify a server URL or pair using --listen")
        a.server = paired["server"]
        os.environ["TN_TOKEN"] = paired["token"]
    a.server = a.server.rstrip("/")
    if not os.environ.get("TN_TOKEN") and not (os.environ.get("TN_PEER_ID") and os.environ.get("TN_PEER_SECRET")):
        ap.error("Set TN_TOKEN or TN_PEER_ID + TN_PEER_SECRET (via Radar & Firewall)")


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())


def _auth_headers():
    if os.environ.get("TN_PEER_ID") and os.environ.get("TN_PEER_SECRET"):
        return {
            "X-Peer-Id": os.environ["TN_PEER_ID"],
            "X-Peer-Secret": os.environ["TN_PEER_SECRET"],
        }
    return {"X-Token": os.environ["TN_TOKEN"]}


def checkpoint_timeout(size):
    """Allow more time for larger checkpoint transfers (assumes at least 1 MB/s)."""
    return 120 + math.ceil(max(0, size) / 1_000_000)


def _is_checkpoint_upload(path):
    p = urlparse(path).path
    parts = p.split("/")
    return p == "/api/upload" or (len(parts) == 5 and parts[1:3] == ["api", "runs"] and bool(parts[3]) and parts[4] == "upload")


def _is_checkpoint_download(path):
    p = urlparse(path).path
    parts = p.split("/")
    return p == "/api/trunk" or (
        len(parts) == 5 and parts[1:3] == ["api", "runs"] and bool(parts[3]) and parts[4] in ("trunk", "checkpoint", "resume-source")
    )


def _upload_error(size, detail, hint=True):
    msg = f"Checkpoint upload of {size:,} bytes ({size / 1_000_000:.1f} MB) failed: {detail}."
    if hint:
        msg += (
            " The checkpoint may exceed the Coordinator's checkpoint upload limit "
            "(network.checkpoint_upload_limit_bytes); check the Coordinator log or increase the limit "
            "in Network > Address & ports."
        )
    return RuntimeError(msg)


_upload_event = ContextVar("checkpoint_event", default=None)

def call(path, body=None):
    if isinstance(body, dict):
        body = json.dumps(body).encode()
    upload = body is not None and _is_checkpoint_upload(path)
    if not upload:
        r = urllib.request.Request(a.server + path, data=body, headers=_auth_headers())
        timeout = 600 if body is None and _is_checkpoint_download(path) else 60
        # The worker's main telemetry channel is never instrumented recursively.
        is_artifact = body is None and (path.startswith("/api/runs/") or path in ("/api/corpus", "/api/trunk"))
        started = time.monotonic()
        if is_artifact:
            eventlog.emit("transfer", "http_download_start", "HTTP artifact download started", artifact=urlparse(path).path.rsplit("/", 1)[-1])
        try:
            with opener.open(r, timeout=timeout) as res:
                raw = res.read()
            if is_artifact:
                eventlog.emit("transfer", "http_download_done", "HTTP artifact downloaded", **eventlog.transfer_fields(len(raw), len(raw), started))
            return raw
        except Exception as ex:
            if is_artifact:
                eventlog.emit("transfer", "http_download_failed", "HTTP artifact download failed", "ERROR", error_type=type(ex).__name__, reason=str(ex))
            raise

    size = len(body)
    timeout = checkpoint_timeout(size)
    started = time.monotonic()
    artifact = urlparse(path).path.rsplit("/", 1)[-1]
    eventlog.emit("transfer", "upload_start", "HTTP checkpoint upload started", artifact=artifact, bytes_total=size, timeout_s=timeout)
    def chunks():
        done = 0
        last = started
        view = memoryview(body)
        for offset in range(0, size, 1024 * 1024):
            chunk = view[offset:offset+1024*1024]
            yield chunk
            # This means bytes handed to the socket, not verified by the coordinator.
            done += len(chunk)
            now = time.monotonic()
            if now-last >= 5 or done == size:
                eventlog.emit("transfer", "upload_sent", "Checkpoint bytes sent to socket" if done < size else "All checkpoint bytes sent; awaiting coordinator validation",
                              **eventlog.transfer_fields(done, size, started))
                last = now
    headers = {**_auth_headers(), "Content-Length": str(size), "X-TNS-Worker": quote(getattr(a, "name", ""), safe="")}
    if _upload_event.get():
        headers["X-TNS-Event-Id"] = _upload_event.get()
    r = urllib.request.Request(a.server + path, data=chunks(), headers=headers)
    try:
        with opener.open(r, timeout=timeout) as res:
            response = res.read()
        eventlog.emit("checkpoint", "upload_ack", "Coordinator accepted checkpoint", **eventlog.transfer_fields(size, size, started))
        return response
    except urllib.error.HTTPError as ex:
        try:
            raw = ex.read(8192)
        except Exception:
            raw = b""
        finally:
            ex.close()
        detail = raw.decode("utf-8", errors="replace").strip()
        try:
            parsed = json.loads(detail)
            if isinstance(parsed, dict) and parsed.get("error"):
                detail = str(parsed["error"])
        except ValueError:
            pass
        detail = " ".join(detail.split())[:1000].rstrip(".")
        reason = f"HTTP {ex.code} {ex.reason}"
        if detail:
            reason += f" - {detail}"
        eventlog.emit("transfer", "upload_failed", "Coordinator rejected checkpoint upload", "ERROR", status=ex.code, reason=reason)
        raise _upload_error(size, reason, hint=ex.code in (408, 413, 500, 502, 503, 504)) from ex
    except (urllib.error.URLError, OSError, http.client.HTTPException) as ex:
        reason = getattr(ex, "reason", None) or ex
        if isinstance(reason, TimeoutError) or isinstance(ex, TimeoutError):
            detail = f"timed out after {timeout} seconds"
        else:
            detail = f"connection failed or was reset ({reason})"
        eventlog.emit("transfer", "upload_failed", "Checkpoint upload connection failed", "ERROR", reason=detail, error_type=type(ex).__name__)
        raise _upload_error(size, detail) from ex


def run(job):
    if job["type"]=="posttrain":
        import posttraining_worker
        def download(path,out,size):
            req=urllib.request.Request(a.server+path,headers=_auth_headers())
            done=0
            with opener.open(req,timeout=600) as response:
                for chunk in iter(lambda:response.read(1024*1024),b""):
                    done+=len(chunk)
                    if done>size:raise ValueError("Posttraining artifact exceeds pinned size")
                    out.write(chunk)
            if done!=size:raise ValueError("Incomplete posttraining artifact")
        def upload(path,file):
            # Reuse the same checkpoint uploader and event identity. mmap
            # exposes bytes without loading a second full model into RAM.
            import mmap
            token=_upload_event.set(job["event_id"])
            try:
                with file.open("rb") as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as mm:
                    return call(path,mm)
            finally:_upload_event.reset(token)
        return posttraining_worker.run(job,_prepared_peer,call,download,dev,a.name,
            a.precision or job.get("precision") or local_precision(),upload)
    t = job["type"]
    slot = job.get("slot")
    label = f"expert{slot}" if t == "expert" else t
    training = config.validate_training(job["training"]) if job.get("training") else config.default_training()
    run_id = job.get("run_id")
    pinned=job.get("architecture_manifest")
    if (training["model"]["arch_type"] in ("custom","flexolmo") or not training["experts"]) and pinned is None:
        raise ValueError("Custom or dense architecture requires a pinned architecture manifest")
    if training["model"]["arch_type"] in ("qwen3","flexolmo") and str(dev).startswith("vulkan"):
        raise ValueError("Reference model has no verified Vulkan path; use CPU or standard Torch accelerator")
    factory=core.ModelFactory(training,manifest=pinned)
    stage_id=f"expert{slot}" if t=="expert" else t
    stage=next((x for x in factory.plan["stages"] if x["id"]==stage_id and x["type"]==t),None)
    if stage is None or t=="merge" or (job.get("partition_stage") is not None and job["partition_stage"]!=stage):
        raise ValueError("Worker job does not match the architecture partition plan")
    expected_hash = job.get("arch_hash")
    if expected_hash and expected_hash != config.arch_hash(training):
        raise ValueError(f"Job arch_hash mismatch: job declared {expected_hash[:12]}, spec hashed to {config.arch_hash(training)[:12]}")

    artifacts = job.get("artifacts") or {}
    corpus_path = artifacts.get("corpus") or "/api/corpus"
    trunk_path = artifacts.get("trunk") or "/api/trunk"
    tokenizer_path = artifacts.get("tokenizer")
    resume_path = artifacts.get("resume")
    upload_path = artifacts.get("upload") or f"/api/upload?name={label}"

    cache = worker_swarm(job if job.get('private_swarm') else {})
    def fetch_artifact(name, path):
        return cache.artifact(name, path) if cache else call(path)

    mcfg = training["model"]
    ctx_len = mcfg["ctx_len"]
    n_experts = len(training["experts"])
    hp = training["hyperparameters"]
    seed = hp["seed"]
    precision = a.precision or job.get("precision") or local_precision()
    resolved, note = core.resolve_precision(precision, dev)
    print(f"{label}: device {dev} ({caps['backend']}), precision {resolved}" + (f" ({note})" if note else ""), flush=True)
    eventlog.emit("worker", "job_config", f"{label}: selected training device and architecture",
                  device=str(dev), backend=caps["backend"], precision=resolved, arch_hash=expected_hash or config.arch_hash(training),
                  d_model=mcfg["d_model"], layers=mcfg["n_layers"], heads=mcfg["n_heads"],
                  context=ctx_len, experts=n_experts, steps=job["steps"], swarm=bool(cache))
    grad_clip = hp["grad_clip"]
    weight_decay = hp["weight_decay"]
    tv_split = hp["train_val_split"]
    grad_accum = hp.get("grad_accum_steps", 1)
    warmup = hp.get("warmup_steps", 0)
    min_lr_ratio = hp.get("min_lr_ratio", 1.0)

    import flexolmo_backend
    flex=mcfg["arch_type"]=="flexolmo"
    betas=(.9,.95) if flex else (.9,.999)
    shard = job.get("shard")
    shard_count = shard["count"] if isinstance(shard, dict) and shard.get("count") else architecture.data_shard_count(training)
    dataset_manifest = job.get("dataset_manifest")
    token_preparation=job.get("token_preparation")
    graph_recipe=job.get("graph_recipe")
    identity=(graph_recipe or {}).get("data_identity")
    if (graph_recipe or {}).get("resume") and not job.get("resume"):
        raise ValueError("Resume requested without a pinned checkpoint")
    if dataset_manifest and not token_preparation:
        raise ValueError("Update the coordinator and explicitly prepare the dataset; model workers no longer tokenize source data")
    if token_preparation:
        if (training.get("tokenizer") or {}).get("type", "byte") == "bpe":
            if tokenizer_path:
                tok = tokenizer.BPETokenizer.from_json(fetch_artifact('tokenizer', tokenizer_path))
            else:
                tok = tokenizer.load_tokenizer(training)
        else:
            tok = tokenizer.ByteTokenizer()
        if identity:
            digest=hashlib.sha256(json.dumps(token_preparation,ensure_ascii=False,indent=2).encode()).hexdigest()
            if identity.get("kind")!="prepared-tokens" or identity.get("token_preparation_sha256")!=digest or identity.get("tokenizer_sha256")!=tok.sha256():
                raise ValueError("Worker token preparation differs from the graph data identity")
        print("Loading verified prepared token shards",flush=True)
        def fetch_prepared(tile,out):
            digest=tile["sha256"]
            path=f"/api/runs/{run_id}/prepared/{digest}"
            # Origin owner serves directly first; the existing run swarm will
            # announce the verified copy. The coordinator is HTTP fallback.
            try:
                owner_locations=json.loads(call(path+"/locations"))["locations"]
            except Exception:
                owner_locations=[]
            for loc in owner_locations:
                try:
                    prepared_peer.fetch(tile,out,loc,use_swarm=config.load()["network"].get("private_swarm",False),
                                        directory=Path(config.ROOT)/".tensornets"/"dataset_cache")
                    return
                except Exception:
                    out.seek(0);out.truncate()
            # Each prepared tile is bounded; stream from coordinator without
            # downloading the whole corpus or exposing the origin credentials.
            req=urllib.request.Request(a.server+path,headers=_auth_headers())
            started=time.monotonic();done=0
            with opener.open(req,timeout=600) as response:
                for chunk in iter(lambda:response.read(1024*1024),b""):
                    done+=len(chunk)
                    if done>tile["size_bytes"]:raise ValueError("Prepared tile exceeded manifest size")
                    out.write(chunk)
            eventlog.emit("transfer","prepared_http","Prepared tile downloaded over HTTP",sha256=digest[:12],**eventlog.transfer_fields(done,tile["size_bytes"],started))
        def acquire_bulk(tile,cache_dir,fetch):
            path=cache.bulk(tile,cache_dir,fetch) if cache else fetch(tile,cache_dir)
            if _prepared_peer and run_id and tile["url"].startswith("tns://prepared/"):
                try:
                    _prepared_peer.publish(tile)
                    call(f"/api/runs/{run_id}/prepared/{tile['sha256']}/replica",{"name":a.name})
                except Exception as ex:
                    eventlog.emit("dataset","prepared_replica_failed","Verified local copy retained; replica announcement failed","WARN",error_type=type(ex).__name__)
            return path
        def materialize(index):
            import preprocessing,corpus_store
            if tok.sha256()!=token_preparation["tokenizer_hash"]:raise ValueError("Prepared tokenizer mismatch")
            def fetch_tokens(tile,cache_dir):
                return acquire_bulk(tile,cache_dir,lambda t,c:corpus_store.fetch_tile(t,c,prepared_fetch=fetch_prepared))
            return preprocessing.read_shards(token_preparation,Path(config.ROOT)/".tensornets"/"dataset_cache",fetch_tokens,[index])[0]
        if t in ("trunk", "baseline") and not flex:
            sh = [materialize(i) for i in range(len(token_preparation["shards"]))]
            all_train = core.join_shards(x for x, _ in sh)
        else:
            prepared_train, prepared_val = materialize(int(job["shard"]["index"]) if isinstance(job.get("shard"),dict) else 0)
            sh = [(prepared_train, prepared_val) for _ in range(shard_count)]
            all_train = prepared_train
    else:
        shards_dir = (training.get("corpus") or {}).get("shards_dir") or ""
        sdir_path = Path(shards_dir) if shards_dir else None
        if sdir_path is not None and not sdir_path.is_absolute():
            sdir_path = config.ROOT / sdir_path

        if sdir_path is not None and (sdir_path / dataset.MANIFEST_NAME).is_file():
            corpus_data = dataset.ShardDataset(sdir_path)
        else:
            if (training.get("tokenizer") or {}).get("type","byte")!="byte":
                raise ValueError("BPE input requires explicit token preparation or local token shards")
            corpus_data = fetch_artifact('corpus', corpus_path)
            if identity and (identity["kind"]!="raw-byte" or identity["corpus_sha256"]!=hashlib.sha256(corpus_data).hexdigest()
                             or identity["tokenizer_sha256"]!=tokenizer.ByteTokenizer().sha256()):
                raise ValueError("Worker raw corpus/tokenizer differs from the graph data identity")

        sh = core.split(corpus_data, n=shard_count, train_val_split=tv_split, ctx_len=ctx_len)
        all_train = sh[0 if t=="trunk" else architecture.specialist_shard(training,slot)][0] if flex else core.join_shards(x for x, _ in sh)

    training_started = time.monotonic()
    batch_size = hp["batch_size"][t]
    eventlog.emit("training", "train_start", "Training loop starting", batch_size=batch_size, grad_accum=grad_accum, train_tokens=len(all_train), context=ctx_len, learning_rate=hp["lr"][t])
    first_step = None
    stage_parameters = None
    def report(s, n, l):
        nonlocal first_step, stage_parameters
        if first_step is None:
            first_step = n - job["steps"]
        if stage_parameters is None:
            stage_parameters = sum(p.numel() for p in m.parameters())
        elapsed = max(.001, time.monotonic() - training_started)
        rate = max(0, s-first_step) / elapsed
        print(f"TRAIN {label} · Step {s}/{n} · Loss {l:.5f}", flush=True)
        return call("/api/progress", {"name": a.name, "job": label, "job_id": job.get("job_id"), "event_id": job.get("event_id"), "step": s, "total": n, "loss": l,
                                      "steps_processed": max(0, s-first_step), "tokens_processed": max(0, s-first_step)*batch_size*ctx_len*grad_accum,
                                      "stage_parameters": stage_parameters, "elapsed_s": round(elapsed, 2), "tokens_s": round(rate*batch_size*ctx_len*grad_accum, 1),
                                      "eta_s": round((n-s)/rate, 1) if rate else None, **core.training_memory_allocated(dev)})

    resume_meta = None
    train_state = {}

    if t == "trunk":
        core.seed_all(seed)
        m = factory.create("trunk").to(dev)
        if job.get("resume") and resume_path:
            raw_ckpt = fetch_artifact('resume', resume_path)
            expected=(graph_recipe or {}).get("resume")
            if expected and hashlib.sha256(raw_ckpt).hexdigest()!=expected["sha256"]:
                raise ValueError("Resume checkpoint bytes differ from the pinned parent")
            resume_meta, state = core.inspect_checkpoint(raw_ckpt)
            core.verify_checkpoint_arch(resume_meta, training, label=f"{label}.pt")
            if expected and (resume_meta.get("run_id")!=expected["run_id"] or resume_meta.get("step")!=expected["step"]):
                raise ValueError("Resume checkpoint parent or step differs from the pinned request")
            m.load_state_dict(state)
            if flex:m.verify_identity()
        core.train(
            m.parameters(), lambda x: factory.forward(m,x), all_train, job["steps"], dev, report,
            lr=hp["lr"]["trunk"], size=hp["batch_size"]["trunk"], ctx_len=ctx_len,
            grad_clip=grad_clip, weight_decay=weight_decay, seed=seed, precision=resolved,
            grad_accum_steps=grad_accum, warmup_steps=warmup, min_lr_ratio=min_lr_ratio,
            resume_meta=resume_meta, state_out=train_state, betas=betas, graph_recipe=job.get("graph_recipe"),
        )
        if flex:m.seal(flexolmo_backend.calibration_batches(all_train,ctx_len,dev,seed))
    elif t == "expert":
        trunk_raw = fetch_artifact('trunk', trunk_path)
        if (graph_recipe or {}).get("flexolmo"):
            if not flex or hashlib.sha256(trunk_raw).hexdigest()!=graph_recipe.get("anchor_sha256"):
                raise ValueError("Specialist received a reference different from its pinned sealed graph anchor")
        trunk = core.unpack(factory.create("trunk"), trunk_raw, expected_training=training, label="trunk.pt").to(dev).eval().requires_grad_(False)
        shard_index = shard["index"] if isinstance(shard, dict) and shard.get("index") is not None else architecture.specialist_shard(training,slot)
        core.seed_all(seed + slot + 1)
        m = factory.create("expert",slot).to(dev)
        if flex:
            m.initialize(trunk,flexolmo_backend.calibration_batches(sh[shard_index][0],ctx_len,dev,seed+slot+1))
        if job.get("resume") and resume_path:
            raw_ckpt = fetch_artifact('resume', resume_path)
            resume_meta, state = core.inspect_checkpoint(raw_ckpt)
            core.verify_checkpoint_arch(resume_meta, training, label=f"{label}.pt")
            m.load_state_dict(state)
        if flex:trunk.verify_specialist(m)
        core.train(
            m.parameters(), (lambda x: trunk(x,[m],train_pair=True)) if flex else (lambda x: factory.forward(trunk,x,[m])), sh[shard_index][0], job["steps"], dev, report,
            lr=hp["lr"]["expert"], size=hp["batch_size"]["expert"], ctx_len=ctx_len,
            grad_clip=grad_clip, weight_decay=weight_decay, seed=seed + slot + 1, precision=resolved,
            grad_accum_steps=grad_accum, warmup_steps=warmup, min_lr_ratio=min_lr_ratio,
            resume_meta=resume_meta, state_out=train_state, betas=betas,graph_recipe=graph_recipe,
        )
    else:
        core.seed_all(seed)
        m = factory.create("baseline").to(dev)
        if job.get("resume") and resume_path:
            raw_ckpt = fetch_artifact('resume', resume_path)
            resume_meta, state = core.inspect_checkpoint(raw_ckpt)
            core.verify_checkpoint_arch(resume_meta, training, label=f"{label}.pt")
            m.load_state_dict(state)
        tr_m, exps, rtr = factory.parts(m)
        core.train(
            m.parameters(), lambda x: factory.forward(tr_m,x,exps,rtr), all_train, job["steps"], dev, report,
            lr=hp["lr"]["baseline"], size=hp["batch_size"]["baseline"], ctx_len=ctx_len,
            grad_clip=grad_clip, weight_decay=weight_decay, seed=seed, precision=resolved,
            grad_accum_steps=grad_accum, warmup_steps=warmup, min_lr_ratio=min_lr_ratio,
            resume_meta=resume_meta, state_out=train_state,
        )
    payload = core.pack(
        m,
        kind=t,
        slot=slot if t == "expert" else None,
        run_id=run_id,
        training=training,
        optimizer_state_dict=train_state.get("optimizer_state_dict"),
        step=train_state.get("step"),
        graph_state=train_state.get("graph_state"),
        best_val_loss=train_state.get("best_val_loss"),
    )
    upload_event_token = _upload_event.set(job.get("event_id"))
    try:
        call(upload_path, payload)
    finally:
        _upload_event.reset(upload_event_token)


def heartbeat(stop, diagnostics=None):
    while not stop.wait(3):
        try:
            payload = diagnostics.snapshot() if diagnostics else None
            body = {"name": a.name, "device": dev, "capabilities": caps}
            if payload:
                body["diagnostics"] = payload
            call("/api/heartbeat", body)
            if diagnostics and payload:
                diagnostics.ack(payload)
        except Exception:
            pass  # training/progress can recover a temporary connection loss


def main():
    global _prepared_peer
    _init_cli()
    try:
        _prepared_peer=prepared_peer.Peer(a.server,config.ROOT/".tensornets",private_swarm=config.load()["network"].get("private_swarm",False))
        print(f"Prepared corpus peer: {_prepared_peer.ip}:{_prepared_peer.http.server_port} (private, authenticated)",flush=True)
    except Exception as ex:
        print(f"Prepared corpus peer unavailable: {type(ex).__name__}; training still supported",flush=True)
    print(f"{a.name} running on {dev} · {caps['backend']} · {caps['device_name']}", flush=True)
    last_assignment = None
    pending_done = None
    while True:
        try:
            if _prepared_peer is not None:_prepared_peer.set_swarm_enabled(config.load()["network"].get("private_swarm",False))
            if _swarm_cache is not None and not config.load()['network'].get('private_swarm', False):
                worker_swarm({})
            if pending_done is not None:
                call("/api/job-done", pending_done)
                pending_done = None
            if a.stop_file and Path(a.stop_file).exists():
                break
            data = json.loads(call("/api/poll", {"name": a.name, "slot": a.slot, "device": dev, "protocol": PROTOCOL, "local_worker": a.local_worker, "capabilities": caps, "corpus_peer":_prepared_peer.advertise() if _prepared_peer else None}))
            assignment = data.get("assignment")
            if assignment != last_assignment:
                print("Panel assignment:", assignment, flush=True)
                last_assignment = assignment
            if data.get("preprocessing_job"):
                import preprocessing_worker
                def download_preparation(path,out,size):
                    req=urllib.request.Request(a.server+path,headers=_auth_headers())
                    done=0
                    with opener.open(req,timeout=600) as response:
                        for chunk in iter(lambda:response.read(1024*1024),b""):
                            done+=len(chunk)
                            if done>size:raise ValueError("Preparation file exceeded pinned size")
                            out.write(chunk)
                try:preprocessing_worker.run(data["preprocessing_job"],_prepared_peer,call,download_preparation,stop_file=a.stop_file)
                except Exception as ex:print("Data preparation failed:",eventlog.clean_text(ex,500),flush=True)
            if data.get("corpus_job"):
                try:
                    corpus_worker.run(data["corpus_job"],_prepared_peer,call,stop_file=a.stop_file)
                except SourceDeferred as ex:
                    print("Corpus preparation deferred; coordinator schedules retry:",eventlog.clean_text(ex,500),flush=True)
                except Exception as ex:
                    print("Corpus preparation stopped:",eventlog.clean_text(ex,500),flush=True)
            if data["job"]:
                job = data["job"]
                pending_done = {"name": a.name, "job_id": job.get("job_id"), "event_id": job.get("event_id")}
                diagnostics = eventlog.WorkerBuffer(job.get("job_id"))
                stop = threading.Event()
                thread = threading.Thread(target=heartbeat, args=(stop, diagnostics), daemon=True)
                thread.start()
                try:
                    with eventlog.capture(diagnostics.emit):
                        run(job)
                except Exception as ex:
                    pending_done["error"] = eventlog.clean_text(ex, 1000, diagnostics.extra_secrets)
                    frames = traceback.extract_tb(ex.__traceback__)[-5:]
                    diagnostic_trace = " > ".join(f"{Path(f.filename).name}:{f.lineno} {f.name}" for f in frames)
                    diagnostics.emit("worker", "job_exception", pending_done["error"], "ERROR", {"error_type": type(ex).__name__, "trace": diagnostic_trace})
                    print("Training failed:", pending_done["error"], flush=True)
                finally:
                    stop.set()
                    thread.join(timeout=2)
                pending_done["diagnostics"] = diagnostics.snapshot()
                call("/api/job-done", pending_done)
                pending_done = None
        except Exception as ex:
            print("Error:", ex, flush=True)
            if a.once:
                raise
        if a.once or (pending_done is None and a.stop_file and Path(a.stop_file).exists()):
            break
        time.sleep(3)
    if _prepared_peer is not None:
        _prepared_peer.close();_prepared_peer=None


if __name__ == "__main__":
    main()
