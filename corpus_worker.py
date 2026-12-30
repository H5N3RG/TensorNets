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
    base={"build_id":jid,"task_id":tid,"lease":task["lease"],"name":task["worker"]}
    stop=threading.Event()
    lost=threading.Event()
    def request(action,**kw):
        # Heartbeats and progress are safe to retry while the lease is current.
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
    def before_download(item):
        # Check the cluster's persisted origin cooldown before opening a new
        # HTTP request. In-flight downloads can finish; no retry storm.
        reply=request("heartbeat")
        remaining=reply.get("retry_at",0)-time.time()
        if remaining>0:
            raise cb.SourceDeferred(item["url"],"Cluster origin cooldown",remaining)
    def cancelled():
        return lost.is_set() or bool(stop_file and Path(stop_file).exists())
    def progress(**fields):
        if cancelled():raise InterruptedError("Corpus task cancelled")
        request("progress",progress=fields)
        if fields.get("phase") in ("discover","download_verified","file_saved","raw_cache"):
            eventlog.emit("dataset","corpus_worker_progress","Original corpus acquisition",**{k:v for k,v in fields.items() if k!="url"})
    # Reuse worker-local raw downloads and persisted file receipts across retries.
    d=peer.root/"corpus"/"jobs"/jid/tid
    thread=threading.Thread(target=heart,daemon=True);thread.start()
    try:
        extra={"fetcher_factory":fetcher_factory} if fetcher_factory else {}
        report=cb.build(task["spec"],d,peer.cache,items=task["items"],
                        progress=progress,cancelled=cancelled,before_download=before_download,**extra)
        if cancelled():raise InterruptedError("Corpus task cancelled")
        for tile in report["tiles"]:peer.publish(tile)
        # Report descriptors in bounded pages rather than one HTTP POST whose
        # size would impose an aggregate corpus ceiling.
        counts={}
        for kind in ("tiles","origins"):
            entries=report[kind]
            counts[kind]=(len(entries)+999)//1000
            for index in range(counts[kind]):
                request("report_page",kind=kind,index=index,entries=entries[index*1000:(index+1)*1000])
        request("finish",report={k:v for k,v in report.items() if k not in counts},pages=counts)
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
        try:request("finish",error=eventlog.clean_text(ex,500))
        except Exception:pass
        raise
    finally:
        stop.set();thread.join(timeout=2)
