"""Saved-run inventory and explicit, revision-checked removal.

Run directories are managed artifacts, independent of stored datasets,
other runs and durable agent wake receipts.
"""
import hashlib
import json
import secrets
import shutil
import sqlite3
from pathlib import Path

import job_events
import server_state as state
import server_training as training


class RunInUse(ValueError):
    pass


def _directory(run_id):
    training.valid_run_id(run_id)
    if run_id=="legacy" or run_id.startswith(".") or run_id=="uploads":
        raise ValueError("Flat legacy runs and reserved directories are not removable here")
    directory=state.RUN/run_id
    if (directory.is_symlink() or not directory.is_dir() or
            not (directory/"run.json").is_file() or (directory/"run.json").is_symlink()):
        raise ValueError("Unknown or non-local saved run")
    return directory


def _revision(directory):
    """Fingerprint directory identity and movable model artifacts, not live logs."""
    files=[directory,directory/"run.json",*sorted(directory.glob("*.pt")),*sorted(directory.glob("*.safetensors")),*([directory/"adapter.zip"] if (directory/"adapter.zip").is_file() else [])]
    signatures=[]
    for path in files:
        st=path.lstat()
        signatures.append([path.name,st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns])
    # Directory metadata may change due to log rotation; its inode identifies
    # replacement while files identify model revisions.
    signatures[0]=signatures[0][:3]
    return hashlib.sha256(json.dumps(signatures,separators=(",",":")).encode()).hexdigest()


def _blocker(run_id):
    if any(j.get("run_id")==run_id for j in [*state.jobs.values(),*state.active.values(),*state.preparing_jobs.values()]):
        return "Run has preparing, queued or running training jobs."
    if any(j.get("run_id")==run_id for j in state.evaluating_runs.values()):
        return "Run is being evaluated."
    pipe=state.pipeline or {}
    if pipe.get("status")=="running" and (pipe.get("run_id")==run_id or state.active_run_id==run_id):
        return "Run has an active pipeline."
    if state.merge_running and state.active_run_id==run_id:
        return "Run is being merged."
    if state.inference_lock.locked():
        return "Wait for inference or evaluation to finish."
    return None


def _lease_conflicts(fed):
    import time
    leases=list(fed.active_leases.values())+list(fed.pending_leases.values())
    return {entry.get("run_id") for entry in leases} | {
        entry.get("run_id") for entry in fed.lease_tokens.values() if entry.get("expires_at",0)>time.time()}


def _federation_snapshot():
    fed=getattr(state,"federation",None)
    lock=getattr(fed,"_lock",None)
    if lock is None:return set(),False
    if not lock.acquire(blocking=False):return set(),True
    try:return _lease_conflicts(fed),False
    finally:lock.release()


def inventory():
    with state.lock:
        runs=[]
        known={r["run_id"]:r for r in training.list_runs()}
        leased,federation_busy=_federation_snapshot()
        # Even unreadable or empty managed runs should be discoverable, not
        # invisible because Model Manager has no valid checkpoint for them.
        for directory in sorted(state.RUN.iterdir(),reverse=True) if state.RUN.is_dir() else []:
            try:directory=_directory(directory.name)
            except ValueError:continue
            rid=directory.name
            row=known.pop(rid,{"run_id":rid,"created_at":"","arch_hash":"","legacy":False,"unreadable":True})
            try:
                revision=_revision(directory)
                files=[p.name for p in directory.iterdir() if (p.suffix in (".pt",".safetensors") or p.name=="adapter.zip") and p.is_file()]
            except OSError:
                continue
            runs.append({**row,"has_metrics":(directory/state.METRICS_FILE).is_file(),
                         "has_logs":(directory/state.LOGS_FILE).is_file(),"checkpoints":sorted(files),
                         "delete_revision":revision,"delete_blocker":_blocker(rid) or
                         ("Federation is busy; retry when idle." if federation_busy else
                          "A federated lease references this run." if rid in leased else None)})
        # Legacy flat artifacts are listed but never recursively erased.
        if "legacy" in known:
            runs.append({**known["legacy"],"has_metrics":(state.RUN/state.METRICS_FILE).is_file(),
                         "has_logs":(state.RUN/state.LOGS_FILE).is_file(),
                         "delete_blocker":"Flat legacy run; remove individual models in Inference."})
        return {"runs":runs,"active_run_id":state.active_run_id}


def delete(run_id,revision):
    if not isinstance(revision,str) or len(revision)!=64:
        raise ValueError("Select the exact run and its current revision")
    with state.lock:
        if not state.settings["roles"].get("coordinator"):
            raise RunInUse("Coordinator disabled")
        blocker=_blocker(run_id)
        if blocker:raise RunInUse(blocker)
        if not state.inference_lock.acquire(blocking=False):
            raise RunInUse("Wait for inference or evaluation to finish")
        fed=getattr(state,"federation",None)
        fed_lock=getattr(fed,"_lock",None)
        fed_acquired=False
        try:
            if fed_lock is not None:
                fed_acquired=fed_lock.acquire(blocking=False)
                if not fed_acquired:raise RunInUse("Federation is busy; retry when idle")
                if run_id in _lease_conflicts(fed):
                    raise RunInUse("A federated lease references this run")
            directory=_directory(run_id)
            if revision!=_revision(directory):
                raise RunInUse("Run changed since selection; refresh before deleting")
            # Move only this managed run to an internal same-filesystem staging
            # directory before recursion. Shared corpus caches are elsewhere.
            trash=state.RUN/".removed-runs"
            if trash.is_symlink():raise ValueError("Invalid run deletion staging")
            trash.mkdir(mode=0o700,exist_ok=True)
            staged=trash/(run_id+"-"+secrets.token_hex(6))
            from tensornets.network import server_swarm
            server_swarm.close_run(run_id)
            with state._persist_lock:
                directory.rename(staged)
                if state._persist_state.get("log_run_id")==run_id:
                    state._persist_state["log_run_id"]=None
                if state.active_run_id==run_id:
                    state.active_run_id=None
                    state.curves.clear()
                    state.result.clear()
                    state.result["status"]="Not merged yet."
            with state._curves_cache_lock:
                state.curves_cache.pop(run_id,None)
        finally:
            if fed_acquired:fed_lock.release()
            state.inference_lock.release()
    result={"deleted":run_id}
    try:
        shutil.rmtree(staged)
    except OSError:
        result["cleanup_warning"]="Run removed from the library; some files remain in deletion staging."
    try:
        result["history_hidden"]=job_events.remove_run_overview(run_id)
    except (OSError,ValueError,sqlite3.Error):
        result["cleanup_warning"]="Run deleted; some finished job history may remain visible."
    state.event("Coordinator","Saved run deleted: "+run_id)
    return result
