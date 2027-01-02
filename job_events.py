"""Durable job lifecycle receipts, separate from logs and browser polling.

An unguessable event_id identifies one execution (not a reusable run or corpus
ID). Producers publish only after terminal state changes. A lightweight queue
notifies the agent outside producer locks; subscribers may independently look
up receipts, including events that finished before registration.
"""
import json
import os
import queue
import secrets
import sqlite3
import threading
import time
from pathlib import Path

import eventlog

_TERMINALS = {"completed", "failed", "cancelled", "stopped", "interrupted", "underfilled"}
_queue = queue.Queue()
_listener = None
_root_getter = None
_thread = None
_lock = threading.Lock()


def configure(root_getter, listener):
    global _root_getter, _listener, _thread
    with _lock:
        _root_getter, _listener = root_getter, listener
        if _thread is None:
            _thread = threading.Thread(target=_deliver, name="agent-job-events", daemon=True)
            _thread.start()


def _deliver():
    while True:
        root, event_id = _queue.get()
        try:
            if _listener and root == _root():
                _listener(event_id)
        except Exception:
            pass
        finally:
            _queue.task_done()


def _root():
    if _root_getter is not None:
        return Path(_root_getter())
    import server_state
    return Path(server_state.RUN)


def _connect(root):
    root.mkdir(parents=True, exist_ok=True)
    path = root / "agent_job_events.sqlite3"
    fd = os.open(path, os.O_CREAT | os.O_WRONLY, 0o600)
    os.close(fd)
    os.chmod(path, 0o600)
    conn = sqlite3.connect(path, timeout=10)
    conn.execute("CREATE TABLE IF NOT EXISTS receipts (id TEXT PRIMARY KEY, payload TEXT NOT NULL, status TEXT NOT NULL)")
    # The job board is a presentation of durable wake receipts. Removing an
    # entry must not strand an agent that is about to consume its terminal event.
    conn.execute("CREATE TABLE IF NOT EXISTS overview_hidden (id TEXT PRIMARY KEY)")
    # Graph-specific node progress is stored alongside, not inside, the
    # compact lifecycle receipt. This avoids rereading full graphs in the
    # global job board and preserves an exact execution history.
    conn.execute("CREATE TABLE IF NOT EXISTS graph_snapshots (id TEXT PRIMARY KEY, workflow_id TEXT NOT NULL, payload TEXT NOT NULL)")
    conn.execute("CREATE INDEX IF NOT EXISTS graph_snapshots_workflow ON graph_snapshots(workflow_id)")

    return conn


def _safe_details(fields, extra_secrets=()):
    import server_state
    return eventlog.safe_details(fields, extra_secrets=(*extra_secrets, server_state.TOKEN, server_state.BROKER_TOKEN))


def begin(kind, **fields):
    eid = "evt-" + secrets.token_hex(16)
    root = _root()
    data = {"event_id": eid, "kind": kind, "status": "pending", "created_at": time.time(),
            **_safe_details(fields)}
    # Job activation and receipt creation are coupled: no accepted async
    # operation should lack its durable execution identity.
    conn = _connect(root)
    try:
        with conn:
            conn.execute("INSERT INTO receipts VALUES (?, ?, ?)", (eid, json.dumps(data), "pending"))
    finally:
        conn.close()
    return eid


def get(event_id, *, overview=False):
    if not isinstance(event_id, str) or not event_id.startswith("evt-") or len(event_id) != 36:
        return None
    root = _root()
    if not (root / "agent_job_events.sqlite3").is_file():
        return None
    conn = _connect(root)
    try:
        sql = "SELECT payload FROM receipts WHERE id=?"
        if overview:
            sql += " AND id NOT IN (SELECT id FROM overview_hidden)"
        row = conn.execute(sql, (event_id,)).fetchone()
        return json.loads(row[0]) if row else None
    finally:
        conn.close()


def finish(event_id, status, *, extra_secrets=(), **fields):
    if not event_id:
        return False  # legacy job
    if status not in _TERMINALS:
        raise ValueError("Invalid job terminal state")
    root = _root()
    conn = _connect(root)
    try:
        with conn:
            # Write lock covers the SELECT, deduplicating retries.
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT payload FROM receipts WHERE id=? AND status='pending'", (event_id,)).fetchone()
            if not row:
                return False
            data = {**json.loads(row[0]), **_safe_details(fields, extra_secrets), "status": status, "finished_at": time.time()}
            conn.execute("UPDATE receipts SET payload=?, status=? WHERE id=?", (json.dumps(data), status, event_id))
    finally:
        conn.close()
    _queue.put((root, event_id))
    return True


def finish_pending_on_restart():
    """Memory-only work queues/leases cannot survive a coordinator process restart."""
    root = _root()
    if not (root / "agent_job_events.sqlite3").is_file():
        return
    conn = _connect(root)
    try:
        ids = [row[0] for row in conn.execute("SELECT id FROM receipts WHERE status='pending'")]
    finally:
        conn.close()
    for eid in ids:
        finish(eid, "interrupted", message="Coordinator restarted; verify saved checkpoints/corpus before resuming.")


def list_receipts(*, limit=25, before=None):
    """Pending executions plus a bounded page of terminal receipts.

    rowid is an insertion cursor, not a lifecycle identity. The same receipt
    appears only once, and pending operations are never paginated away.
    """
    path = _root() / "agent_job_events.sqlite3"
    if not path.is_file():
        return [], [], None
    conn = _connect(path.parent)
    try:
        # A single read transaction prevents a pending -> terminal transition
        # from appearing in both collections (or disappearing between reads).
        with conn:
            conn.execute("BEGIN")
            pending = conn.execute("SELECT payload FROM receipts WHERE status='pending' ORDER BY rowid DESC").fetchall()
            sql = "SELECT rowid, payload FROM receipts WHERE status!='pending' AND id NOT IN (SELECT id FROM overview_hidden)"
            args = []
            if before is not None:
                sql += " AND rowid < ?"
                args.append(before)
            rows = conn.execute(sql + " ORDER BY rowid DESC LIMIT ?", (*args, limit + 1)).fetchall()
        next_cursor = rows[limit - 1][0] if len(rows) > limit else None
        return [json.loads(row[0]) for row in pending], [json.loads(row[1]) for row in rows[:limit]], next_cursor
    finally:
        conn.close()


def remove_overview(event_id=None):
    """Hide one terminal execution, or all currently terminal executions.

    Receipts remain available to job-wake subscriptions and restart recovery.
    Neither run artifacts nor execution log files are modified.
    """
    if event_id is not None and (not isinstance(event_id, str)
                                or not event_id.startswith("evt-") or len(event_id) != 36):
        raise KeyError("Unknown job execution")
    root = _root()
    if not (root / "agent_job_events.sqlite3").is_file():
        if event_id is not None:
            raise KeyError("Unknown job execution")
        return 0
    conn = _connect(root)
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            if event_id is not None:
                row = conn.execute("SELECT status FROM receipts WHERE id=?", (event_id,)).fetchone()
                if not row:
                    raise KeyError("Unknown job execution")
                if row[0] not in _TERMINALS:
                    raise ValueError("Only finished jobs can be removed from Overview")
                return conn.execute("INSERT OR IGNORE INTO overview_hidden VALUES (?)", (event_id,)).rowcount
            return conn.execute("INSERT OR IGNORE INTO overview_hidden SELECT id FROM receipts WHERE status!='pending'").rowcount
    finally:
        conn.close()


def remove_run_overview(run_id):
    """Hide finished receipts for one deleted run; never erase wake receipts."""
    root=_root()
    if not (root/"agent_job_events.sqlite3").is_file():return 0
    conn=_connect(root)
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            ids=[(row[0],) for row in conn.execute("SELECT id,payload FROM receipts WHERE status!='pending'")
                 if json.loads(row[1]).get("run_id")==run_id]
            return conn.executemany("INSERT OR IGNORE INTO overview_hidden VALUES (?)",ids).rowcount
    finally:
        conn.close()


def record_graph_snapshot(row, *, migrate=False):
    """Update a single graph execution, preserving previous executions."""
    eid,wid=row.get("event_id"),row.get("workflow_id")
    if not isinstance(eid,str) or not eid.startswith("evt-") or len(eid)!=36 or not isinstance(wid,str):
        raise ValueError("Invalid graph execution identity")
    conn=_connect(_root())
    try:
        with conn:
            sql=("INSERT OR IGNORE INTO graph_snapshots VALUES (?,?,?)" if migrate else
                 "INSERT INTO graph_snapshots VALUES (?,?,?) ON CONFLICT(id) DO UPDATE SET payload=excluded.payload WHERE graph_snapshots.workflow_id=excluded.workflow_id")
            conn.execute(sql,(eid,wid,json.dumps(row,ensure_ascii=False,allow_nan=False)))
    finally:conn.close()


# Archive-only import. Old workflow definitions are never loaded; their job
# receipts are user data, so keep the old journal intact and import missing
# snapshots into the same durable history store. No current graph write uses it.
_archive_imports=set()
_archive_lock=threading.Lock()


def import_graph_history(path):
    p=Path(path)
    if not p.is_file():return
    st=p.stat();fingerprint=(str(p),st.st_mtime_ns,st.st_size)
    with _archive_lock:
        if fingerprint in _archive_imports:return
        rows=json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(rows,dict):return
        for wid,row in rows.items():
            if isinstance(row,dict) and row.get("event_id"):
                record_graph_snapshot({"workflow_id":wid,**row},migrate=True)
        _archive_imports.add(fingerprint)


def graph_snapshot(workflow_id,event_id=None):
    """Exact historical row, or most recently started execution for a workflow."""
    if not (_root()/"agent_job_events.sqlite3").is_file():return None
    conn=_connect(_root())
    try:
        q="SELECT g.payload FROM graph_snapshots g LEFT JOIN receipts r ON r.id=g.id WHERE g.workflow_id=?"
        args=[workflow_id]
        if event_id is not None:q+=" AND g.id=?";args.append(event_id)
        row=conn.execute(q+" ORDER BY COALESCE(r.rowid,g.rowid) DESC LIMIT 1",args).fetchone()
        return json.loads(row[0]) if row else None
    finally:conn.close()


def graph_history(workflow_id,*,limit=20,before=None):
    """Bounded page of immutable execution summaries from the existing journal."""
    if not 1<=limit<=100 or (before is not None and (type(before) is not int or before<1)):
        raise ValueError("Invalid graph history page")
    if not (_root()/"agent_job_events.sqlite3").is_file():return [],None
    conn=_connect(_root())
    try:
        q="SELECT g.rowid,g.payload,r.payload FROM graph_snapshots g LEFT JOIN receipts r ON r.id=g.id WHERE g.workflow_id=?"
        args=[workflow_id]
        if before is not None:q+=" AND g.rowid<?";args.append(before)
        rows=conn.execute(q+" ORDER BY g.rowid DESC LIMIT ?",(*args,limit+1)).fetchall()
        results=[]
        for cursor,payload,receipt in rows[:limit]:
            d=json.loads(payload);r=json.loads(receipt) if receipt else {}
            nodes=d.get("node_results",{})
            results.append({"event_id":d["event_id"],"revision":d.get("revision"),"run_id":d.get("run_id"),
                "workflow_id":d["workflow_id"],"status":r.get("status","unknown"),
                "created_at":r.get("created_at"),"finished_at":r.get("finished_at"),"message":r.get("message",d.get("message","")),
                "worker":d.get("worker"),"total_stages":len(nodes),"completed_stages":sum(v.get("status")=="completed" for v in nodes.values())})
        return results,rows[limit-1][0] if len(rows)>limit else None
    finally:conn.close()


def receipts_for_pipeline(run_id,pipeline_id):
    """Exact durable training and evaluation receipts for this pipeline."""
    if not run_id or not pipeline_id or not (_root()/"agent_job_events.sqlite3").is_file():return []
    conn=_connect(_root())
    try:
        rows=conn.execute("SELECT payload FROM receipts WHERE json_extract(payload,'$.kind') IN ('training','merge') AND json_extract(payload,'$.run_id')=? AND json_extract(payload,'$.pipeline_id')=? ORDER BY json_extract(payload,'$.created_at')",
                          (run_id,pipeline_id)).fetchall()
        return [json.loads(row[0]) for row in rows]
    finally:conn.close()


def training_receipts_for_pipeline(run_id,pipeline_id):
    """Exact durable training receipts for every stage of this pipeline."""
    return [r for r in receipts_for_pipeline(run_id,pipeline_id) if r.get("kind")=="training"]


def training_receipt_for_pipeline(run_id,pipeline_id):
    """Recover a unique legacy child receipt; never borrow another run's metrics."""
    rows=training_receipts_for_pipeline(run_id,pipeline_id)
    return rows[0] if len(rows)==1 else None
