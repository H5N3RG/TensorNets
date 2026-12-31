"""Worker-side preparation. Scheduling and leases are independent of training."""
import json
import threading
from pathlib import Path
import preprocessing
import prepared_peer
import eventlog

def run(task,peer,call,download,stop_file=None):
    if peer is None:raise ValueError("Preparation needs the private data peer")
    base={"id":task["id"],"lease":task["lease"]}
    endpoint="/api/data/preprocessing/worker"
    stop=threading.Event()
    def request(action,**fields):
        reply=json.loads(call(endpoint,{**base,"action":action,**fields}))
        if not reply.get("accepted"):raise InterruptedError("Preparation lease ended")
    def heart():
        while not stop.wait(3):
            try:request("heartbeat")
            except Exception:pass
    def progress(**fields):
        if stop_file and Path(stop_file).exists():raise InterruptedError("Worker is stopping")
        request("progress",progress=fields)
    def fetch(tile,out):
        path=f"/api/data/preprocessing/{task['id']}/source/{tile['sha256']}"
        query="?lease="+task["lease"]
        locs=json.loads(call(path+"/locations"+query))["locations"]
        for loc in locs:
            try:prepared_peer.fetch(tile,out,loc,use_swarm=peer.private_swarm,directory=peer.cache);return
            except Exception:out.seek(0);out.truncate()
        download(path+query,out,tile["size_bytes"])
    thread=threading.Thread(target=heart,daemon=True);thread.start()
    try:
        result=preprocessing.prepare(task["spec"],task["training"],peer,fetch,tokenizer_json=task.get("tokenizer_json"),
                                     deduplicate=task["deduplicate"],progress=progress)
        request("finish",result=result)
    except Exception as ex:
        try:request("finish",error=eventlog.clean_text(ex,500))
        except Exception:pass
        raise
    finally:
        stop.set();thread.join(timeout=2)
