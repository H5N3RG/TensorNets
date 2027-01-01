"""Original file-list acquisition and private content-addressed rendezvous."""
import copy
import hashlib
import json
import secrets
import shutil
import re
import threading
import time
from pathlib import Path
from datetime import datetime, timezone

import config
import corpus_builder as builder
import corpus_store as store
import eventlog
import job_events
import prepared_peer
import server_state
import server_training
from tensornets.network import swarm
from tensornets.network.worker_pool import configured_names

_lock=threading.RLock()
_active={}
_peers={}
LEASE_SECONDS=90
MAX_RETRIES=12

def _root():return Path(server_state.ROOT)/".tensornets"/"corpus"
def cache_dir():return Path(server_state.ROOT)/".tensornets"/"dataset_cache"
def job_dir(jid):
    if not isinstance(jid,str) or not re.fullmatch(r"corpus-[a-f0-9]{16}",jid):raise ValueError("Invalid corpus ID")
    return _root()/"jobs"/jid
def _read(path):return json.loads(Path(path).read_text(encoding="utf-8"))

def _save(jid,job):
    builder.atomic_json(job_dir(jid)/"plan.json",{"manifest_sha256":job["state"].get("manifest_sha256"),"tasks":job["tasks"]})
    builder.atomic_json(job_dir(jid)/"status.json",_status(jid,job))

def _status(jid,job):
    out=dict(job["state"])
    reports=[t.get("report",{}) if t["state"]=="complete" else t.get("progress",{}) for t in job["tasks"]]
    original=job["spec"].get("text_mode")==builder.ORIGINAL_MODE
    completed=bool(job["tasks"]) and all(t["state"]=="complete" for t in job["tasks"])
    distinct={tile["sha256"]:tile for r in reports for tile in r.get("tiles",[])} if completed else {}
    if original:
        out["stored_bytes"]=sum(t["size_bytes"] for t in distinct.values()) if completed else sum(r.get("stored_bytes",0) for r in reports)
    else:
        out["clean_bytes"]=sum(r.get("clean_bytes",0) for r in reports)
    out["files_done"]=sum(r.get("files_done",len(r.get("origins",[]))) for r in reports)
    out["files_total"]=sum(len(t["items"]) for t in job["tasks"])
    out["raw_bytes"]=sum(r.get("raw_bytes",r.get("downloaded_bytes",0)) for r in reports)
    if not original:out["documents"]=sum(r.get("documents",0) for r in reports)
    out["tiles"]=len(distinct) if completed else sum(len(r.get("tiles",[])) if isinstance(r.get("tiles"),list) else r.get("tiles",0) for r in reports)
    out["tasks"]=[{"id":t["id"],"worker":t.get("worker"),"status":"retry_wait" if t.get("retry_at",0)>time.time() else t["state"],
                   "target_bytes":t["spec"]["target_bytes"],"retry_at":t.get("retry_at"),"message":t.get("message",""),**t.get("progress",{}),
                   "files_total":len(t["items"]),"files_done":r.get("files_done",len(r.get("origins",[])))}
                  for t,r in zip(job["tasks"],reports)]
    out["workers"]=_selected_workers(job["spec"])
    out["text_mode"]=job["spec"].get("text_mode","legacy-normalized");out["execution"]="distributed";return out

def _terminal(jid,job):
    _save(jid,job);_active.pop(jid,None)
    s=_status(jid,job)
    job_events.finish(s.get("event_id"),"completed" if s["status"]=="complete" else s["status"],
                      message=s.get("message"),corpus_id=jid,
                      **{k:s.get(k) for k in ("stored_bytes","clean_bytes","target_bytes","raw_bytes","documents","tiles","files_done","files_total","text_mode")})

def _finish(jid,job):
    tasks=job["tasks"]
    if not tasks or any(t["state"] not in ("complete","failed") for t in tasks):return
    if any(t["state"]=="failed" for t in tasks):
        job["state"].update(status="failed",phase="failed",message="File group failed; completed groups retained.")
    else:
        reports=[t["report"] for t in tasks]
        tiles=list({x["sha256"]:x for r in reports for x in r["tiles"]}.values())
        total=sum(t["size_bytes"] for t in tiles)
        target=job["spec"]["target_bytes"]
        report={"schema":1,"id":jid,"text_mode":job["spec"].get("text_mode","legacy-normalized"),"manifest_url":job["spec"]["manifest_url"],"manifest_sha256":job["state"]["manifest_sha256"],
                "tiles":store.validate_tiles(tiles),"origins":[x for r in reports for x in r["origins"]],
                "stored_bytes":total,"target_bytes":job["spec"]["target_bytes"],
                "downloaded_bytes":sum(r["downloaded_bytes"] for r in reports),"complete":bool(tiles) and (all(r["complete"] for r in reports) if target is None else total>=target)}
        builder.atomic_json(job_dir(jid)/"result.json",report)
        job["state"].update(status="complete" if report["complete"] else "underfilled",phase="ready",message="Ready to activate" if report["complete"] else "Original-file target underfilled; adjust the acquisition budget or explicitly use available files")
    _terminal(jid,job)

def _expire(jid,job):
    changed=False
    for t in job["tasks"]:
        if t["state"]=="leased" and time.monotonic()>t["deadline"]:
            t.pop("lease",None)
            t.update(state="pending" if t["attempts"]<MAX_RETRIES else "failed",retry_at=time.time()+60,message="Worker lease expired",progress={})
            changed=True
    if changed:_save(jid,job);_finish(jid,job)

def status(jid=None):
    with _lock:
        if jid:
            if jid in _active:
                job=_active[jid];_expire(jid,job);return _status(jid,job)
            p=job_dir(jid)/"status.json"
            if not p.is_file():raise ValueError("Unknown corpus build")
            out=_read(p)
            if "workers" not in out:
                spec_path=job_dir(jid)/"spec.json"
                if spec_path.is_file():out["workers"]=_selected_workers(_read(spec_path))
            if out["status"]=="running":out={**out,"status":"interrupted","message":"Resume saved file plan"}
            return out
        root=_root()/"jobs"
        rows=[status(p.name) for p in root.iterdir() if (p/"status.json").exists()] if root.exists() else []
        return {"builds":sorted(rows,key=lambda r:r.get("created_at",""),reverse=True)[:50]}

def library():
    """All completed manifests, not the bounded recent acquisition-job list."""
    jobs = _root()/"jobs"
    if not jobs.is_dir():
        return []
    entries = []
    with _lock:
        for folder in sorted(jobs.iterdir()):
            if not re.fullmatch(r"corpus-[a-f0-9]{16}",folder.name):
                continue
            try:
                r = result(folder.name)
                if not r.get("tiles"):
                    continue
                try:
                    spec=_read(folder/"spec.json")
                    contains=spec.get("contains","")
                except (OSError,ValueError,TypeError):
                    contains=""
                entries.append({"ref":"prepared:"+folder.name,"filename":folder.name,
                                "kind":"prepared","bytes":r.get("stored_bytes",r.get("clean_bytes")),"filter":contains,
                                "complete":bool(r["complete"]),"tiles":len(r["tiles"]),
                                "documents":r.get("documents"),"source":r["manifest_url"],"text_mode":r.get("text_mode","legacy-normalized")})
            except (OSError, ValueError, KeyError, TypeError):
                continue
    return entries


def remove(jid):
    """Remove the acquisition plan/manifest; shared tile caches are retained.

    Caller owns server_state.lock and has checked pinned corpus references.
    """
    from server_data import DatasetInUse
    with _lock:
        d=job_dir(jid)
        if jid in _active:
            raise DatasetInUse("Cancel the acquisition before removing its dataset.")
        if not d.is_dir() or d.is_symlink() or not (d/"result.json").is_file():
            raise ValueError("Unknown prepared dataset")
        # Atomically leave the visible job/library namespace before cleanup.
        trash=_root()/".removed"
        trash.mkdir(mode=0o700,parents=True,exist_ok=True)
        if trash.is_symlink():
            raise ValueError("Invalid deletion staging directory")
        target=trash/(jid+"-"+secrets.token_hex(4))
        d.rename(target)
        result={"removed":"prepared:"+jid,"cache_retained":True}
        try:
            shutil.rmtree(target)
        except OSError:
            result["cleanup_warning"]="Prepared dataset unlisted; acquisition metadata remains in deletion staging."
    return result


def _selected_workers(spec):
    """Exact persisted coordinator-side placement; empty means automatic."""
    return list(spec.get("workers") or ([spec["worker"]] if spec.get("worker") else []))


def discover_plan(spec,*,fetcher_factory=builder.Fetcher):
    if spec.get("direct_file"):
        raw=(spec["manifest_url"]+"\n").encode()
    else:
        f=fetcher_factory(builder.allowed_hosts(spec));raw=f.index(spec["manifest_url"])
    items=builder.decode_list(raw,spec)
    # Large file groups go to different workers. All source URLs are pinned
    # once; no worker repeats live metadata discovery.
    n=min(len(items),16,max(1,spec["max_download_bytes"]//(2*1024**3)) if spec["max_download_bytes"] is not None else 16,max(1,spec["target_bytes"]//(512*1024**2)) if spec["target_bytes"] is not None else 16)
    selected=_selected_workers(spec)
    if len(selected)==1:n=1
    elif selected:
        # Explicit pools also partition smaller acquisitions whenever whole
        # files and per-part minimum budgets permit parallelism.
        n=min(len(items),max(n,len(selected)),
              max(1,spec["max_download_bytes"]//builder.CHUNK) if spec["max_download_bytes"] is not None else len(items),
              max(1,spec["target_bytes"]//1024) if spec["target_bytes"] is not None else len(items))
    tasks=[]
    # Coordinator-only placement must not alter the original worker protocol.
    worker_spec={k:v for k,v in spec.items() if k not in ("direct_file","workers")}
    for i in range(n):
        target=None if spec["target_bytes"] is None else spec["target_bytes"]*(i+1)//n-spec["target_bytes"]*i//n
        budget=None if spec["max_download_bytes"] is None else spec["max_download_bytes"]*(i+1)//n-spec["max_download_bytes"]*i//n
        tasks.append({"id":f"part-{i:03d}","items":items[i::n],"spec":{**worker_spec,"target_bytes":target,"max_download_bytes":budget},"state":"pending","attempts":0})
    return hashlib.sha256(raw).hexdigest(),tasks

def _launch(jid,spec,old=None):
    d=job_dir(jid);d.mkdir(parents=True,exist_ok=True)
    job={"spec":spec,"tasks":[],"stop":threading.Event(),"state":{"id":jid,"status":"running","phase":"planning","target_bytes":spec["target_bytes"],"manifest_url":spec["manifest_url"],"created_at":(old or {}).get("created_at",datetime.now(timezone.utc).isoformat())}}
    if old and old.get("manifest_sha256"):job["state"]["manifest_sha256"]=old["manifest_sha256"]
    if old and old.get("retry_at",0)>time.time():job["state"]["retry_at"]=old["retry_at"]
    builder.atomic_json(d/"spec.json",spec)
    if (d/"plan.json").exists():
        pinned=_read(d/"plan.json");job["tasks"]=pinned["tasks"]
        if job["tasks"]:job["state"]["manifest_sha256"]=pinned["manifest_sha256"]
        for t in job["tasks"]:
            if t["state"]!="complete":
                t.pop("lease",None);t.update(state="pending",attempts=0,progress={})
        if job["tasks"]:job["state"].update(phase="waiting_workers",message="Waiting for enabled updated workers")
    if old and old["status"]=="underfilled" and all(t["state"]=="complete" for t in job["tasks"]):
        raise ValueError("Pinned file plan exhausted; acquire a new/larger corpus")
    job["state"]["event_id"]=job_events.begin("corpus",corpus_id=jid,job_id=jid)
    _active[jid]=job;_save(jid,job)
    if job["tasks"]:
        _finish(jid,job)
        return _status(jid,job)
    def plan():
        if job["stop"].wait(max(0,job["state"].get("retry_at",0)-time.time())):return
        for attempt in range(MAX_RETRIES):
            try:sha,tasks=discover_plan(spec)
            except builder.SourceDeferred as ex:
                delay=max(ex.delay,min(3600,60*2**attempt))
                with _lock:
                    if _active.get(jid) is not job:return
                    if attempt+1==MAX_RETRIES:
                        job["state"].update(status="failed",phase="failed",message=str(ex));_terminal(jid,job);return
                    job["state"].update(phase="retry_wait",retry_at=time.time()+delay,message=str(ex));_save(jid,job)
                if job["stop"].wait(delay):return
            except Exception as ex:
                with _lock:
                    if _active.get(jid) is not job:return
                    job["state"].update(status="failed",phase="failed",message=eventlog.clean_text(ex,500));_terminal(jid,job)
                return
            else:
                with _lock:
                    if _active.get(jid) is not job:return
                    job["tasks"]=tasks;job["state"].pop("retry_at",None)
                    job["state"].update(manifest_sha256=sha,phase="waiting_workers",message="File list pinned; waiting for updated workers");_save(jid,job)
                return
    threading.Thread(target=plan,daemon=True,name=jid).start()
    return _status(jid,job)

def start(raw):
    if not isinstance(raw,dict):raise ValueError("Corpus request must be an object")
    # New acquisition always pins untouched publisher bytes.
    spec=builder.validate_spec({**raw,"text_mode":builder.ORIGINAL_MODE})
    if not server_state.settings["roles"]["coordinator"]:raise ValueError("Coordinator disabled")
    if spec.get("workers"):
        spec["workers"]=configured_names(spec["workers"],local_name=server_state.local_worker_name)
    for name in _selected_workers(spec):
        if not server_state.settings["workers"].get(name,{}).get("enabled"):
            raise ValueError(f"Select an enabled worker: {name}")
        node=server_state.nodes.get(name,{})
        if node and time.time()-node.get("seen",0)<15 and node.get("protocol",0)<store.ORIGINAL_PROTOCOL:
            raise ValueError(f"Update selected worker {name}: original-file acquisition requires protocol 11")
    with _lock:
        if _active:raise ValueError("A corpus build is already running")
        return _launch("corpus-"+secrets.token_hex(8),spec)

def resume(jid):
    with _lock:
        if _active:raise ValueError("A corpus build is already running")
        old=status(jid)
        if old["status"] not in ("failed","interrupted","cancelled","underfilled"):raise ValueError("Only stopped builds can resume")
        spec=_read(job_dir(jid)/"spec.json")
        if spec.get("text_mode")!=builder.ORIGINAL_MODE:
            raise ValueError("This old plan used repacking. Start a new acquisition; verified publisher-pinned raw downloads will be reused on the same worker.")
        return _launch(jid,spec,old)

def cancel(jid):
    with _lock:
        job=_active.get(jid)
        if not job:raise ValueError("Build is not running")
        job["stop"].set();job["state"].update(status="cancelled",phase="cancelled",message="Cancelled; caches and completed groups retained")
        _terminal(jid,job);return {"id":jid,"status":"cancelled"}

def register_peer(name,ip,advertisement,peer_id=""):
    """Register only an observed private address, never an arbitrary URL."""
    with _lock:
        if not isinstance(advertisement,dict) or not swarm.trusted_ip(ip):return
        port,key=advertisement.get("port"),advertisement.get("key")
        if type(port) is not int or not 1<=port<=65535 or not isinstance(key,str) or not prepared_peer.DIGEST.fullmatch(key):return
        _peers[name]={"ip":ip,"port":port,"key":key,"seen":time.monotonic(),"peer_id":peer_id}


def touch_peer(name,ip,peer_id):
    with _lock:
        peer=_peers.get(name)
        if peer and peer["ip"]==ip and peer["peer_id"]==peer_id:
            peer["seen"]=time.monotonic()


def remember_replica(tile,name,peer_id,ip):
    with _lock:
        peer=_peers.get(name)
        if not peer or peer["peer_id"]!=peer_id or peer["ip"]!=ip:
            raise ValueError("Replica worker is not registered")
        _remember(tile,name,peer_id)
        peer["seen"]=time.monotonic()



def worker_status(name):
    import server_preprocessing
    prepared=server_preprocessing.worker_status(name)
    if prepared:return prepared
    with _lock:
        for jid,job in list(_active.items()):
            _expire(jid,job)
            for t in job["tasks"]:
                if t["state"]=="leased" and t.get("worker")==name:return {"build_id":jid,"task_id":t["id"],**t.get("progress",{})}
    return None

def worker_busy(name):return worker_status(name) is not None

def poll(name,peer_id=""):
    with _lock:
        if (name not in _peers or _peers[name].get("peer_id")!=peer_id
                or not server_state.settings["workers"].get(name,{}).get("enabled")):return None
        for jid,job in list(_active.items()):
            _expire(jid,job)
            selected=_selected_workers(job["spec"])
            if jid not in _active or (selected and name not in selected) or job["state"].get("retry_at",0)>time.time():continue
            if job["spec"].get("text_mode")==builder.ORIGINAL_MODE and server_state.nodes.get(name,{}).get("protocol",0)<store.ORIGINAL_PROTOCOL:
                continue
            if any(t["state"]=="leased" and t.get("worker")==name for t in job["tasks"]):return None
            def available(t):
                if t["state"]!="pending" or t.get("retry_at",0)>time.time():return False
                prior=t.get("worker")
                if not prior or prior==name or (selected and prior not in selected):return True
                # Prefer the original worker's persistent progress while it
                # remains online. Fail over only after it becomes unavailable.
                peer=_peers.get(prior)
                return not peer or time.monotonic()-peer["seen"]>LEASE_SECONDS or not server_state.settings["workers"].get(prior,{}).get("enabled")
            pending=[t for t in job["tasks"] if available(t)]
            if not pending:continue
            t=next((x for x in pending if x.get("worker")==name),pending[0])
            t.update(state="leased",worker=name,peer_id=peer_id,lease=secrets.token_hex(16),deadline=time.monotonic()+LEASE_SECONDS,attempts=t["attempts"]+1,progress={})
            t.pop("retry_at",None);job["state"].pop("retry_at",None)
            job["state"].update(phase="acquiring",message="Workers downloading pinned file list");_save(jid,job)
            return {"build_id":jid,"task_id":t["id"],"lease":t["lease"],"worker":name,"spec":t["spec"],"items":t["items"]}
    return None

def _location_file(digest):
    if not prepared_peer.DIGEST.fullmatch(digest):raise ValueError("Invalid prepared digest")
    return _root()/"locations"/(digest+".json")


def _remember(tile,name,peer_id):
    path=_location_file(tile["sha256"])
    old=_read(path) if path.is_file() else {"tile":tile,"owners":[]}
    owner={"name":name,"peer_id":peer_id}
    if owner not in old["owners"]:old["owners"].append(owner)
    builder.atomic_json(path,old)


def locations(tile):
    with _lock:
        path=_location_file(tile["sha256"])
        if not path.is_file():return []
        old=_read(path)
        if old["tile"]["size_bytes"]!=tile["size_bytes"]:return []
        out=[]
        for owner in old["owners"]:
            peer=_peers.get(owner["name"])
            if not peer or peer["peer_id"]!=owner["peer_id"] or time.monotonic()-peer["seen"]>LEASE_SECONDS:continue
            out.append({"ip":peer["ip"],"port":peer["port"],"token":prepared_peer.token(peer["key"],tile["sha256"]),
                        "swarm":bool(server_state.settings["network"].get("private_swarm"))})
        return out



def worker_action(body,peer_id="",ip=""):
    jid,tid=body.get("build_id"),body.get("task_id")
    with _lock:
        job=_active.get(jid)
        if job:_expire(jid,job)
        if jid not in _active:return {"accepted":False}
        t=next((t for t in job["tasks"] if t["id"]==tid),None) if job else None
        if not t or t["state"]!="leased" or t.get("lease")!=body.get("lease") or t.get("peer_id")!=peer_id or t.get("worker")!=body.get("name"):
            return {"accepted":False}
        t["deadline"]=time.monotonic()+LEASE_SECONDS
        touch_peer(t["worker"],ip,peer_id)
        action=body.get("action")
        if action=="heartbeat":return {"accepted":True,"retry_at":job["state"].get("retry_at",0)}
        if action=="progress":
            fields=body.get("progress") or {}
            t["progress"]={**t.get("progress",{}),**{k:v for k,v in fields.items() if k in ("stored_bytes","tiles","downloaded_bytes","download_total","download_rate","raw_bytes","files_done","files_total") and type(v) is int and 0<=v},**{k:eventlog.clean_text(v,500) for k,v in fields.items() if k in ("phase","url","message")}}
            builder.atomic_json(job_dir(jid)/"status.json",_status(jid,job));return {"accepted":True}
        page_root=job_dir(jid)/"reports"/tid/t["lease"]
        if action=="report_page":
            kind,index,entries=body.get("kind"),body.get("index"),body.get("entries")
            if kind not in ("tiles","origins") or type(index) is not int or index<0 or not isinstance(entries,list) or not 1<=len(entries)<=1000:
                raise ValueError("Invalid acquisition report page")
            if kind=="tiles":entries=store.validate_tiles(entries)
            path=page_root/f"{kind}-{index}.json"
            if path.exists() and _read(path)!=entries:raise ValueError("Report page changed within lease")
            if not path.exists():builder.atomic_json(path,entries)
            return {"accepted":True}
        if action!="finish":raise ValueError("Unknown corpus worker action")
        if body.get("error"):
            msg=eventlog.clean_text(body["error"],500);delay=body.get("retry_after_s")
            if type(delay) is int and 60<=delay<=7*86400 and t["attempts"]<MAX_RETRIES:
                when=max(job["state"].get("retry_at",0),time.time()+max(delay,min(3600,60*2**min(6,t["attempts"]-1))))
                t.update(state="pending",retry_at=when,message=msg);job["state"].update(phase="retry_wait",retry_at=when,message=msg)
            else:t.update(state="failed",message=msg,progress={})
        else:
            report=dict(body["report"])
            if t["spec"].get("text_mode")!=report.get("text_mode"):
                raise ValueError("Worker report does not match pinned original-file contract")
            pages=body.get("pages")
            if not isinstance(pages,dict) or set(pages)!={"tiles","origins"}:raise ValueError("Missing acquisition report pages")
            for kind,n in pages.items():
                if type(n) is not int or n<0:raise ValueError("Invalid report page count")
                paths=list(page_root.glob(kind+"-*.json"))
                if len(paths)!=n:raise ValueError("Incomplete report pages")
                report[kind]=[entry for index in range(n) for entry in _read(page_root/f"{kind}-{index}.json")]
            tiles=store.validate_tiles(report["tiles"])
            if any(type(report.get(k)) is not int or report[k]<0 for k in ("stored_bytes","downloaded_bytes")) or (t["spec"]["max_download_bytes"] is not None and report["downloaded_bytes"]>t["spec"]["max_download_bytes"]):raise ValueError("Invalid acquisition counters")
            planned={i["url"]:i for i in t["items"]}
            if tiles and not report.get("origins"):raise ValueError("Missing origin receipts")
            seen=set()
            for o in report.get("origins",[]):
                item=planned.get(o.get("url"))
                if o.get("url") in seen:raise ValueError("Duplicate origin receipt")
                seen.add(o.get("url"))
                if not item or type(o.get("size_bytes")) is not int or o["size_bytes"]<1 or not store.SHA.fullmatch(o.get("sha256","")) or (item["sha256"] and item["sha256"]!=o["sha256"]) or (item["size_bytes"] is not None and item["size_bytes"]!=o["size_bytes"]):raise ValueError("Origin differs from pinned plan")
                o["publisher_verified"]=bool(item["sha256"])
            # A worker may only register original bytes matching an origin
            # receipt, never arbitrary content or a fabricated processed tile.
            origin_by_url={o["url"]:o for o in report.get("origins",[])}
            for tile in tiles:
                o=origin_by_url.get(tile.get("origin_url"))
                if tile["format"]!=store.ORIGINAL_FORMAT or not o or (tile["sha256"],tile["size_bytes"])!=(o["sha256"],o["size_bytes"]):
                    raise ValueError("Corpus artifact differs from original receipt")
            if {tile["sha256"] for tile in tiles}!={o["sha256"] for o in origin_by_url.values()}:
                raise ValueError("Original receipts and artifacts do not match")
            if report["stored_bytes"]!=sum(tile["size_bytes"] for tile in tiles) or report["downloaded_bytes"]<sum(o["size_bytes"] for o in origin_by_url.values()):
                raise ValueError("Invalid stored original byte count")
            if report.get("complete") and t["spec"]["target_bytes"] is None and seen!=set(planned):
                raise ValueError("Full acquisition requires a receipt for every selected file")
            for tile in tiles:_remember(tile,t["worker"],peer_id)
            t.update(state="complete",report={**report,"tiles":tiles},progress={})
        t.pop("lease",None);_save(jid,job);_finish(jid,job);return {"accepted":True}

def tile_ready(tile):
    path=cache_dir()/tile["sha256"]
    return (path.is_file() and path.stat().st_size==tile["size_bytes"]) or bool(locations(tile))


def fetch_prepared(tile,out):
    cache_dir().mkdir(parents=True,exist_ok=True)
    for loc in locations(tile):
        try:
            prepared_peer.fetch(tile,out,loc,use_swarm=server_state.settings["network"].get("private_swarm",False),directory=cache_dir())
            return
        except Exception as ex:
            out.seek(0);out.truncate()
            server_state.event("Corpus Builder",f"Prepared peer {tile['sha256'][:12]} unavailable ({type(ex).__name__})","WARN",category="dataset")
    raise ValueError("Prepared tile has no reachable owner; reconnect the worker that built it")



def result(jid):
    return _read(job_dir(jid)/"result.json")

def activate(jid,budget=None,allow_partial=False,*,val_ratio=None,seed=None,tokenizer_path=None,token_budget_mode=None):
    import server_training_config
    with server_state.lock, _lock:
        server_training_config.guard_locked()
        report=result(jid)
        if not report["tiles"] or (not report["complete"] and not allow_partial):raise ValueError("Prepare a complete corpus or explicitly select partial activation")
        if not all(tile_ready(tile) for tile in report["tiles"]):raise ValueError("A prepared tile owner is offline")
        t=copy.deepcopy(server_state.settings["training"])
        c=t["corpus"]
        c.update(source="prepared",build_id=jid,tiles=report["tiles"],token_budget=budget if budget is not None else c["token_budget"])
        if token_budget_mode is not None:c["token_budget_mode"]=token_budget_mode
        if val_ratio is not None:t["hyperparameters"]["train_val_split"]=1-float(val_ratio)
        if seed is not None:t["hyperparameters"]["seed"]=seed
        if tokenizer_path is not None:t["tokenizer"]["path"]=tokenizer_path
        server_training_config.commit_locked({**server_state.settings,"training":t},reset_run=True)
    return {"id":jid,**({"stored_bytes":report["stored_bytes"]} if "stored_bytes" in report else {"clean_bytes":report["clean_bytes"]}),"tiles":len(report["tiles"]),"token_budget":c["token_budget"]}

def manifest_tile(rid,digest):
    server_training.valid_run_id(rid)
    path=server_training.run_dir_for(rid)/"dataset-manifest.json"
    tile=next((t for t in _read(path).get("tiles",[]) if t.get("sha256")==digest),None) if path.is_file() else None
    prepared=server_training.run_dir_for(rid)/"token-preparation.json"
    if tile is None and prepared.is_file():
        import preprocessing
        tile=next((x for x in preprocessing.descriptors(_read(prepared)) if x["sha256"]==digest),None)
    if tile is None:raise ValueError("Tile not in this run")
    return store.validate_tile(tile)

def tile_for_run(rid,digest):
    tile=manifest_tile(rid,digest)
    return store.fetch_tile(tile,cache_dir(),prepared_fetch=fetch_prepared)
