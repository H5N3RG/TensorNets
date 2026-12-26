"""Shared runtime state, locks, and per-run JSONL persistence for TensorNets server."""
import itertools
import json
import os
import re
import socket
import threading
import time
from pathlib import Path

import broker
import config
import eventlog

ROOT = Path(__file__).parent
RUN = ROOT / "run"
RUN.mkdir(exist_ok=True)

TOKEN = os.environ.get("TN_TOKEN") or config.token()
BROKER_TOKEN = os.environ.get("TN_BROKER_TOKEN") or config.broker_token()
logs = eventlog.EventLog(secret=TOKEN)
DEFAULT_ARCH_HASH = config.arch_hash(config.default_training())
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,80}$")
_job_seq = itertools.count(1)


# ---------------------------------------------------------------------------
# Per-run persistence: run/<run_id>/metrics.jsonl and run/<run_id>/logs.jsonl
# ---------------------------------------------------------------------------

_persist_lock = threading.Lock()
_persist_state = {"log_run_id": None, "hydrated": False}
_last_fsync_at = {}
_FSYNC_INTERVAL_S = 2.0
_curves_cache_lock = threading.Lock()
curves_cache = {}
METRICS_FILE = "metrics.jsonl"
LOGS_FILE = "logs.jsonl"
_JSONL_MAX_BYTES = 8_000_000
_JSONL_KEEP_LINES = 20_000


def _persist_dir_for(run_id):
    """Directory that holds per-run metrics/logs (legacy flat runs live directly in run/)."""
    if not run_id:
        return None
    import server_training
    try:
        return server_training.run_dir_for(run_id)
    except ValueError:
        return None


def _append_jsonl(path, record, *, force_fsync=False):
    """Append one JSON object as a line, flushing to disk; throttle fsyncs and cap huge files."""
    line = json.dumps(record, ensure_ascii=False) + chr(10)
    path_key = str(path)
    with _persist_lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            now = time.monotonic()
            if force_fsync or (now - _last_fsync_at.get(path_key, 0.0)) >= _FSYNC_INTERVAL_S:
                try:
                    os.fsync(f.fileno())
                    _last_fsync_at[path_key] = now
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
    import server_training
    if run_id == "legacy":
        return server_training.has_legacy_files() or (RUN / METRICS_FILE).is_file() or (RUN / LOGS_FILE).is_file()
    try:
        server_training.valid_run_id(run_id)
    except ValueError:
        return False
    return (RUN / run_id / "run.json").is_file()


def latest_persisted_run_id(filename):
    """Most recent run (by creation time, then name) that has the given persisted file."""
    import server_training
    best = None
    for r in server_training.list_runs():
        rdir = _persist_dir_for(r["run_id"])
        if rdir is None or not (rdir / filename).is_file():
            continue
        key = (str(r.get("created_at") or ""), r["run_id"])
        if best is None or key > best[0]:
            best = (key, r["run_id"])
    return best[1] if best else None


def _log_target_run_id():
    """Run that new log entries are persisted to: the active run, else the most recent run."""
    import server_training
    if active_run_id is not None:
        return active_run_id
    if _persist_state["log_run_id"] and _run_exists(_persist_state["log_run_id"]):
        return _persist_state["log_run_id"]
    runs = server_training.list_runs()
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
            _append_jsonl(rdir / LOGS_FILE, {**entry, "run_id": rid}, force_fsync=str(level).upper() in ("ERROR", "WARN"))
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


def load_cached_run_curves(run_id):
    """Return curves for run_id from metrics.jsonl, cached by (path, mtime_ns, size)."""
    if not run_id:
        return {}
    rdir = _persist_dir_for(run_id)
    if rdir is None:
        return {}
    path = rdir / METRICS_FILE
    try:
        st = path.stat()
    except OSError:
        with _curves_cache_lock:
            curves_cache.pop(run_id, None)
        return {}
    cache_key = (str(path), st.st_mtime_ns, st.st_size)
    with _curves_cache_lock:
        entry = curves_cache.get(run_id)
        if entry is not None and entry["key"] == cache_key:
            return entry["curves"]
    _, loaded = load_run_metrics(run_id)
    with _curves_cache_lock:
        curves_cache[run_id] = {"key": cache_key, "curves": loaded}
    return loaded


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
pipeline = None

# Phase 3: worker capability reports
_CAP_BACKENDS = {"cuda", "rocm", "xpu", "mps", "cpu"}
coordinator_capabilities = None

broker_service = broker.BrokerService(
    token=BROKER_TOKEN,
    heartbeat_interval_s=settings["broker"].get("heartbeat_interval_s", 15),
    lease_ttl_s=settings["broker"].get("lease_ttl_s", 300),
    offline_timeout_s=settings["broker"].get("offline_timeout_s", 60),
    on_event=lambda msg, lvl="INFO": event("Broker", msg, lvl),
)

radar_manager = None
lan_radar = None
federation = None
