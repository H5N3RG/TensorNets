"""Execute a pinned corpus task on a worker; no model training is involved."""
import json
import threading
import time
from pathlib import Path

import corpus_builder as cb
import eventlog

PATH="/api/data/builder/worker"


def run(task, peer, call, *, stop_file=None, fetcher_factory=None):
    if peer is None:raise ValueError("Worker has no private prepared-tile listener")
    jid,tid=task["build_id"],task["task_id"]
    import re
    if not re.fullmatch(r"corpus-[a-f0-9]{16}",jid) or not re.fullmatch(r"part-[0-9]{3}",tid):
        raise ValueError("Invalid corpus task identifiers")
    for source in task["spec"]["sources"]:
        if source.get("download_auth") and not str(source.get("auth_env","")).startswith("TNS_CORPUS_"):
            raise ValueError("Worker download credentials require a local TNS_CORPUS_* environment variable")
    base={"build_id":jid,"task_id":tid,"lease":task["lease"],"name":task["worker"]}
    stop=threading.Event()
    lost=threading.Event()
    def request(action,**kw):
        # Claims are idempotent while the lease is current, including a lost ACK.
        for attempt in range(3):
            try:
                reply=json.loads(call(PATH,{**base,"action":action,**kw}))
                if not reply.get("accepted"):
                    lost.set();raise InterruptedError("Corpus lease ended")
                return reply
            except InterruptedError:raise
            except Exception:
                if attempt==2:raise
                time.sleep(1+attempt)
    def heart():
        while not stop.wait(3):
            try:request("heartbeat")
            except InterruptedError:break
            except Exception:pass
    def cancelled():
        return lost.is_set() or bool(stop_file and Path(stop_file).exists())
    def progress(**fields):
        if cancelled():raise InterruptedError("Corpus task cancelled")
        request("progress",progress=fields)
        if fields.get("phase") in ("discover","download_verified","tile_ready"):
            eventlog.emit("dataset","corpus_worker_progress","Corpus preparation",**{k:v for k,v in fields.items() if k!="url"})
    def claim(rows):
        if cancelled():raise InterruptedError("Corpus task cancelled")
        return request("claim",documents=rows)["documents"]
    # Reuse worker-local raw downloads across retries. The result is immutable;
    # every task gets a new dedup ledger on each attempt.
    d=peer.root/"corpus_builder"/"jobs"/jid/tid
    thread=threading.Thread(target=heart,daemon=True);thread.start()
    try:
        extra={"fetcher_factory":fetcher_factory} if fetcher_factory else {}
        report=cb.build(task["spec"],d,peer.cache,planned_items=[task["items"]],claim=claim,
                        progress=progress,cancelled=cancelled,**extra)
        if cancelled():raise InterruptedError("Corpus task cancelled")
        for tile in report["source"]["tiles"]:peer.publish(tile)
        request("finish",report=report)
        return report
    except InterruptedError:
        # Coordinator already invalidated the lease, or the worker was stopped.
        # Release it promptly when the latter happened.
        if not lost.is_set():
            try:request("finish",error="Worker preparation cancelled")
            except Exception:pass
        raise
    except cb.SourceDeferred as ex:
        try:request("finish",error=eventlog.clean_text(ex,500),retry_after_s=ex.delay,http_status=ex.status,source_host=ex.host)
        except Exception:pass
        raise
    except Exception as ex:
        # Configured origin secrets must not be forwarded in exceptions.
        import os
        secrets=[os.environ.get(s.get("auth_env",""),"") for s in task["spec"]["sources"] if s.get("auth_env")]
        try:request("finish",error=eventlog.clean_text(ex,500,secrets))
        except Exception:pass
        raise
    finally:
        stop.set();thread.join(timeout=2)
