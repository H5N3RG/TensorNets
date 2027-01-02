"""Read-only projection of durable job receipts and current scheduler state.

Each detail belongs to an execution ID, never merely a run/part name: resumed
or repeated jobs must not inherit another job's curves or evaluation results.
"""
from functools import lru_cache
import math
import json
import time

import job_events
import server_state


def _pick(data, names):
    return {k: data[k] for k in names if k in data}


_PROGRESS = ("step", "total", "loss", "tokens_s", "elapsed_s", "eta_s", "vram_allocated_bytes", "tokens_processed", "steps_processed", "stage_parameters")
_CORPUS = ("stored_bytes", "text_mode", "clean_bytes", "target_bytes", "raw_bytes", "documents", "tiles", "files_done", "files_total")
_RESULTS = ("before_loss","after_loss","trunk_loss", "merged_loss", "baseline_loss", "accepted_experts", "evaluated_experts")
_FIELDS = ("event_id", "job_id", "type", "kind", "status", "created_at", "finished_at", "run_id",
           "node", "slot", "steps", "dense", "resume", "pipeline_id", "corpus_id", "message",
           "workflow_id", "revision", "exit_code", "total_stages", "completed_stages", "experts", "experts_only", "no_merge",
           "checkpoint_committed", "preparation_id", "objective","update", *_PROGRESS, *_CORPUS, *_RESULTS)


def _live():
    with server_state.lock:
        live = {}
        for status, jobs in (("queued", server_state.jobs), ("running", server_state.active)):
            for name, j in jobs.items():
                if j.get("event_id"):
                    live[j["event_id"]] = {
                        **_pick(j, ("steps", "phase", "phase_details", "progress", "checkpoint_committed")),
                        "status": status, "node": name,
                        "online": time.time() - server_state.nodes.get(name, {}).get("seen", 0) < 15,
                    }
        pipe = server_state.pipeline or {}
        if pipe.get("event_id") and pipe.get("status") == "running":
            live[pipe["event_id"]] = {"status": "running", "phase": pipe.get("stage"),
                                     "completed_stages": len(pipe.get("completed_stages", [])),
                                     "completed_parts": list(pipe.get("completed_stages", [])),
                                     "remaining_experts": list(pipe.get("remaining_experts", [])),
                                     "dispatched_experts": dict(pipe.get("dispatched_experts", {}))}
        if server_state.merge_running and server_state.merge_event_id:
            live[server_state.merge_event_id] = {"status": "running", "phase": server_state.result.get("status")}
        import server_workflows
    live.update(server_workflows.live_receipts())
    return live


def _corpus(receipt):
    # A resumed corpus reuses its corpus ID, but not its event ID.
    import server_corpus
    try:
        s = server_corpus.status(receipt["corpus_id"])
    except (ValueError, KeyError, OSError):
        return {}
    if s.get("event_id") != receipt["event_id"]:
        return {}
    return {**_pick(s, _CORPUS + ("phase", "message", "retry_at")),
            "tasks": [_pick(t, ("id", "worker", "status", "phase", "downloaded_bytes",
                                "download_total", "download_rate", "stored_bytes", "clean_bytes", "target_bytes"))
                      for t in s.get("tasks", [])]}


@lru_cache(maxsize=128)
def _run_dense(path, fingerprint):
    try:
        training = json.loads(path.read_text(encoding="utf-8"))["training"]
        if isinstance(training.get("experts"), list):
            return not training["experts"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def project(receipt, live):
    out = _pick(receipt, _FIELDS)
    if "dense" not in out and receipt["kind"] in ("training","merge"):
        rdir = server_state._persist_dir_for(receipt.get("run_id"))
        if rdir is not None:
            path = rdir / "run.json"
            try:
                st = path.stat()
                dense = _run_dense(path, (st.st_mtime_ns, st.st_size))
                if dense is not None:
                    out["dense"] = dense
            except OSError:
                pass
    if receipt["status"] == "pending":
        out.update(live.get(receipt["event_id"], {}))
        if receipt["kind"] == "preprocessing":
            import server_preprocessing
            try:
                current=json.loads((server_preprocessing.directory(receipt["preparation_id"])/"status.json").read_text())
                if current.get("event_id")==receipt["event_id"]:out.update({k:v for k,v in current.items() if k in ("status","phase","worker","shards_done","shards_total","message")})
            except (OSError,ValueError,KeyError):pass
        if receipt["kind"] == "corpus":
            current = _corpus(receipt)
            if current:
                out.update(current)
                out["status"] = "queued" if current.get("phase") == "waiting_workers" else "running"
    return out


def listing(limit=25, before=None):
    pending, finished, next_cursor = job_events.list_receipts(limit=limit, before=before)
    live = _live()
    return {"active": [project(r, live) for r in pending],
            "finished": [project(r, live) for r in finished],
            "next_cursor": next_cursor}


def _sample(points, limit=500):
    """Preserve first/last and local extrema for long curves."""
    if len(points) <= limit:
        return points
    out = [points[0]]
    n = len(points) - 2
    buckets = (limit - 2) // 2
    for i in range(buckets):
        start, end = 1 + n*i//buckets, 1 + n*(i+1)//buckets
        extrema = {min(range(start, end), key=lambda j:points[j][1]),
                   max(range(start, end), key=lambda j:points[j][1])}
        out.extend(points[j] for j in sorted(extrema))
    return out + [points[-1]]


def _finite(v):
    return type(v) in (float, int) and math.isfinite(v)


@lru_cache(maxsize=24)
def _history(path, fingerprint, job_id):
    # The existing journal is bounded by server_state; read only on a changed
    # fingerprint and only for the selected execution, not for every list row.
    events = [e for e in server_state.read_jsonl(path) if e.get("job_id") == job_id]
    return _summarize(events)


def _summarize(events):
    loss, speed, memory, validation, gate, codes = [], [], [], [], [], []
    progress = {}
    latest = None
    transfer = None
    for e in events:
        code = e.get("code")
        d = e.get("details") or {}
        if code and code not in codes:
            codes.append(code)
        if code == "step" and _finite(d.get("step")) and _finite(d.get("loss")):
            loss.append([d["step"], d["loss"]])
            if _finite(d.get("tokens_s")):
                speed.append([d["step"], d["tokens_s"]])
            if _finite(d.get("vram_allocated_bytes")) and d["vram_allocated_bytes"] >= 0:
                memory.append([d["step"], d["vram_allocated_bytes"]])
            progress = _pick(d, _PROGRESS)
        if code == "train_start" and _finite(d.get("base_validation_loss")):
            validation.append([0, d["base_validation_loss"]])
        if code == "post_export" and loss and _finite(d.get("after_loss")):
            validation.append([loss[-1][0], d["after_loss"]])
        if code == "expert_gate" and _finite(d.get("without")) and _finite(d.get("with")):
            gate.append(_pick(d, ("slot","without","with","accepted")))
        if code and code not in ("job_queued", "heartbeat_expired"):
            latest = code
        if _finite(d.get("bytes_total")) and d["bytes_total"] > 0 and _finite(d.get("bytes_done")):
            transfer = {"phase":code, **_pick(d, ("bytes_done", "bytes_total", "bytes_s", "eta_s", "artifact"))}
    return {"loss": _sample(loss), "speed": _sample(speed), "memory": _sample(memory), "validation": _sample(validation), "progress": progress,
            "observed": codes, "latest_phase": latest, "transfer": transfer, "gate": gate,
            "loss_points": len(loss), "recent": [_pick(e, ("time","code","message","level")) for e in events[-8:]]}


@lru_cache(maxsize=24)
def _metrics(path, fingerprint, job_id):
    points = []
    for r in server_state.read_jsonl(path):
        if r.get("job_id") == job_id and _finite(r.get("step")) and _finite(r.get("loss")):
            points.append({"code":"step","details":_pick(r, _PROGRESS)})
    return _summarize(points)


def detail(event_id, *, include_hidden=False):
    receipt = job_events.get(event_id, overview=not include_hidden)
    if not receipt:
        return None
    out = project(receipt, _live())
    # For older completed corpus receipts, use a matching immutable status
    # snapshot only. Do not display a newer resumed attempt's progress.
    if receipt["kind"] == "corpus" and receipt["status"] != "pending":
        snapshot = _corpus(receipt)
        out = {**snapshot, **out}
    identity = receipt["event_id"] if receipt["kind"] == "merge" else receipt.get("job_id")
    history = _summarize([])
    path = server_state._persist_dir_for(receipt.get("run_id"))
    if identity and path is not None:
        log = path / server_state.LOGS_FILE
        try:
            st = log.stat()
            history = _history(log, (st.st_mtime_ns, st.st_size), identity)
        except OSError:
            pass
    if identity and not history["recent"]:
        history = _summarize([e for e in server_state.logs.tail(5000)["events"] if e.get("job_id") == identity])
    if identity and path is not None:
        metrics = path / server_state.METRICS_FILE
        try:
            st = metrics.stat()
            records = _metrics(metrics, (st.st_mtime_ns, st.st_size), identity)
            if records["loss_points"] >= history["loss_points"] and records["loss_points"]:
                history = {**history, **_pick(records, ("loss","speed","memory","loss_points","progress"))}
        except OSError:
            pass
    progress = {**history["progress"], **_pick(receipt, _PROGRESS), **out.get("progress", {})}
    out["progress"] = progress
    # A posttraining receipt contains measured held-out baseline and final losses,
    # never interpolate a synthetic validation trace between training steps.
    if receipt.get("type") == "posttrain":
        validation = dict(history["validation"])
        if _finite(receipt.get("before_loss")):
            validation[0] = receipt["before_loss"]
        if _finite(receipt.get("after_loss")) and _finite(progress.get("step")):
            validation[progress["step"]] = receipt["after_loss"]
        history["validation"] = sorted([step, value] for step, value in validation.items())
    return {"job": out, **{k:v for k,v in history.items() if k != "progress"}}
