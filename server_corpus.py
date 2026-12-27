"""Coordinator-owned corpus build jobs and authenticated prepared tile delivery."""
import copy
import json
import re
import secrets
import threading
import time
from pathlib import Path
from datetime import datetime, timezone

import config
import corpus_builder as builder
import dataset_registry as registry
import eventlog
import server_state
import server_training

_lock=threading.RLock()
_active={}


def _root():
    return Path(server_state.ROOT)/".tensornets"/"corpus_builder"


def cache_dir():
    return Path(server_state.ROOT)/".tensornets"/"dataset_cache"


def job_dir(job_id):
    if not isinstance(job_id,str) or not re.fullmatch(r"corpus-[a-f0-9]{16}",job_id):
        raise ValueError("Invalid corpus build ID")
    return _root()/"jobs"/job_id


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def status(job_id=None):
    with _lock:
        if job_id:
            path=job_dir(job_id)/"status.json"
            if not path.is_file():raise ValueError("Unknown corpus build")
            out=_read(path)
            if out["status"]=="running" and job_id not in _active:
                out={**out,"status":"interrupted","message":"Coordinator restarted; resume to reuse downloaded raw files"}
            return out
        root=_root()/"jobs"
        rows=[]
        if root.is_dir():
            for child in root.iterdir():
                if re.fullmatch(r"corpus-[a-f0-9]{16}",child.name) and (child/"status.json").is_file():
                    rows.append(status(child.name))
        rows.sort(key=lambda r:r.get("created_at",""),reverse=True)
        return {"builds":rows[:50]}


def _launch(job_id,spec):
    directory=job_dir(job_id)
    directory.mkdir(parents=True,exist_ok=True)
    stop=threading.Event()
    _active[job_id]=stop
    state={"id":job_id,"status":"running","phase":"queued","target_bytes":spec["target_bytes"],"clean_bytes":0,
           "documents":0,"tiles":0,"created_at":datetime.now(timezone.utc).isoformat(),"language":spec["language"]}
    builder.atomic_json(directory/"spec.json",spec)
    builder.atomic_json(directory/"status.json",state)
    def run():
        last=0
        def progress(**fields):
            nonlocal last
            # Status is for operator UI; avoid logging query credentials.
            if "url" in fields:fields["url"]=eventlog.clean_text(fields["url"],400)
            if "source" in fields:fields["source"]=eventlog.clean_text(fields["source"],400)
            with _lock:
                prior=state.get("phase")
                state.update(fields,updated_at=datetime.now(timezone.utc).isoformat())
                now=time.monotonic()
                if now-last>=1 or prior!=state.get("phase"):
                    builder.atomic_json(directory/"status.json",state);last=now
        try:
            server_state.event("Corpus Builder",f"Corpus build {job_id} started",category="dataset",code="corpus_build_start",details={"target_bytes":spec["target_bytes"]})
            result=builder.build(spec,directory,cache_dir(),progress=progress,cancelled=stop.is_set)
            with _lock:
                state.update(status="complete" if result["complete"] else "underfilled",phase="ready",clean_bytes=result["clean_bytes"],
                             documents=result["documents"],duplicates=result["duplicates"],tiles=result["tiles"],
                             message="Ready to activate" if result["complete"] else "Sources exhausted before target; explicit partial activation required")
            server_state.event("Corpus Builder",f"Corpus {job_id} prepared: {result['clean_bytes']:,} clean bytes",category="dataset",code="corpus_build_done",
                               details={"clean_bytes":result["clean_bytes"],"target_bytes":result["target_bytes"],"tiles":result["tiles"]})
        except InterruptedError:
            state.update(status="cancelled",phase="cancelled",message="Cancelled; resumable raw downloads retained")
        except Exception as ex:
            state.update(status="failed",phase="failed",message=eventlog.clean_text(ex,1000))
            server_state.event("Corpus Builder",f"Corpus build {job_id} failed: {state['message']}","ERROR",category="dataset",code="corpus_build_failed")
        finally:
            with _lock:
                state["updated_at"]=datetime.now(timezone.utc).isoformat()
                builder.atomic_json(directory/"status.json",state)
                _active.pop(job_id,None)
    threading.Thread(target=run,name=job_id,daemon=True).start()
    return dict(state)


def start(raw):
    spec=builder.validate_spec(raw)
    with _lock:
        if _active:raise ValueError("A corpus build is already running")
        return _launch("corpus-"+secrets.token_hex(8),spec)


def resume(job_id):
    with _lock:
        if _active:raise ValueError("A corpus build is already running")
        old=status(job_id)
        if old["status"] not in ("failed","interrupted","cancelled","underfilled"):
            raise ValueError("Only a stopped/partial build can be resumed")
        return _launch(job_id,_read(job_dir(job_id)/"spec.json"))


def cancel(job_id):
    with _lock:
        stop=_active.get(job_id)
        if stop is None:raise ValueError("Corpus build is not running")
        stop.set()
        return {"id":job_id,"status":"cancelling"}


def result(job_id):
    directory=job_dir(job_id)
    path=directory/"result.json"
    if not path.is_file():raise ValueError("Build has no completed manifest")
    return _read(path)


def activate(job_id,budget=None,allow_partial=False):
    st=status(job_id)
    if st["status"] not in ("complete","underfilled"):
        raise ValueError("Wait for the corpus builder to finish")
    report=result(job_id)
    if not report["complete"] and allow_partial is not True:
        raise ValueError("Corpus target not reached; explicit partial activation required")
    source=registry.validate_source(report["source"])
    for tile in source["tiles"]:
        path=cache_dir()/tile["sha256"]
        if not registry._verify_file(path,tile):
            raise ValueError("Prepared corpus tile missing or corrupt; rebuild corpus")
    with server_state.lock:
        if server_state.active or server_state.jobs or server_state.merge_running:
            raise ValueError("Cannot activate a corpus while training or merge is active")
        training=copy.deepcopy(server_state.settings["training"])
        if len(source["tiles"])<len(training["experts"]):
            raise ValueError("Prepared corpus has fewer tiles than expert slots; use a larger corpus or smaller tiles")
        training["data_provider"]="huggingface"
        training["hf_dataset"]={**training["hf_dataset"],"sources":[source],"mode":"distributed"}
        if budget is not None:training["hf_dataset"]["token_budget"]=budget
        training=config.validate_training(training)
        config.save({**server_state.settings,"training":training})
        server_state.settings["training"]=training
        # A new data selection must never silently attach experts to an old run.
        server_state.active_run_id=None
        server_state.curves.clear()
        server_state.result.clear()
        server_state.result["status"]="Not merged yet."
    server_state.event("Corpus Builder",f"Prepared corpus {job_id} activated; start a fresh training run",category="dataset",code="corpus_activated")
    return {"id":job_id,"clean_bytes":report["clean_bytes"],"tiles":report["tiles"],"token_budget":training["hf_dataset"]["token_budget"]}


def tile_for_run(run_id,digest):
    server_training.valid_run_id(run_id)
    if not re.fullmatch(r"[a-f0-9]{64}",digest):
        raise ValueError("Invalid tile digest")
    path=server_training.run_dir_for(run_id)/"dataset-manifest.json"
    if not path.is_file():raise ValueError("Run has no pinned dataset")
    manifest=_read(path)
    tile=next((t for src in manifest.get("sources",[]) for t in src.get("tiles",[])
               if t.get("sha256")==digest and t.get("url")=="tns://prepared/"+digest),None)
    if tile is None:raise ValueError("Tile not in this run's prepared manifest")
    tile=registry.validate_tile(tile)
    file=cache_dir()/digest
    if not file.is_file() or file.stat().st_size!=tile["size_bytes"]:raise ValueError("Prepared tile missing")
    return file
