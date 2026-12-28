"""Coordinator-side planning, leases, hash-only deduplication and tile rendezvous.

Raw/clean payloads are prepared and retained by explicitly enabled workers.
Only source descriptors, document hashes and finished tile manifests are stored
during planning/building. Old coordinator-built corpora remain readable.
"""
import copy
from contextlib import closing
import json
import re
import secrets
import sqlite3
import threading
import time
import urllib.error
import socket
import http.client
from pathlib import Path
from datetime import datetime, timezone

import config
import corpus_builder as builder
import dataset_registry as registry
import eventlog
import job_events
import prepared_peer
import server_state
import server_training
import swarm

_lock=threading.RLock()
_active={}
_peers={}
LEASE_SECONDS=90
MAX_ITEMS=8192
MAX_PLAN_BYTES=32*1024**2
MAX_TASKS=64
MAX_ORIGIN_RETRIES=12
MAX_RETRY_SECONDS=7*24*3600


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


def _db(job_id):
    db=sqlite3.connect(job_dir(job_id)/"claims.sqlite")
    db.execute("CREATE TABLE IF NOT EXISTS claims (sha TEXT PRIMARY KEY, task TEXT NOT NULL, bytes INTEGER NOT NULL)")
    db.execute("CREATE INDEX IF NOT EXISTS claims_task ON claims(task)")
    return db


def _release(job_id,task):
    with closing(_db(job_id)) as db, db:
        db.execute("DELETE FROM claims WHERE task=?",(task["id"],))


def discover_plan(spec, *, cancelled=lambda:False, fetcher_factory=None):
    """Pin eligible source items, then partition non-overlapping origin groups."""
    fetcher_factory=fetcher_factory or builder.Fetcher
    tasks=[];seen=set();count=0;encoded=0
    weight=sum(src["weight"] for src in spec["sources"])
    cumulative=0.0;previous=0
    for mix_index,src in enumerate(spec["sources"]):
        cumulative+=src["weight"]
        upto=min(spec["target_bytes"],int(spec["target_bytes"]*cumulative/weight))
        quota=upto-previous;previous=upto
        if quota<1024:continue
        fetcher=fetcher_factory(builder.source_hosts(src))
        items=[]
        iterator=builder.discover_source(src,fetcher)
        for item in iterator:
            if cancelled():raise InterruptedError("Build cancelled")
            if spec["language"] and item["language"] and item["language"]!=spec["language"]:continue
            identity=("inline",item["document_id"],item["index_sha256"]) if item["format"]=="inline" else ("url",item["url"],item.get("sha256"))
            if identity in seen:continue
            seen.add(identity);count+=1;encoded+=len(json.dumps(item,ensure_ascii=False).encode())
            if count>MAX_ITEMS or encoded>MAX_PLAN_BYTES:
                raise ValueError("Catalog plan exceeds 8192 items / 32 MiB; use a narrower index or paginated bulk files")
            items.append(item)
        if not items:
            if spec.get("preserve_mix"):raise ValueError(f"No eligible files for source {mix_index+1}")
            continue
        # A file is assigned to exactly one task. Large shard sets can train
        # concurrently; tiny corpora avoid dozens of redundant full downloads.
        n=min(len(items),max(1,quota//spec["tile_bytes"]), max(1,MAX_TASKS//len(spec["sources"])),16)
        if src["kind"]=="german-commons":
            # Whole-file verification needs a meaningful budget per lease.
            # Small jobs use one worker; large jobs fan out at most four times.
            budget=spec.get("max_download_bytes",min(builder.MAX_RAW,max(512*builder.CHUNK,quota*8)))
            n=min(n,max(1,budget//(512*builder.CHUNK)),4)
        buckets=[items[i::n] for i in range(n)]
        for idx,bucket in enumerate(buckets):
            target=quota*(idx+1)//n-quota*idx//n
            worker_src={**src}
            if worker_src.get("download_auth") and not str(worker_src.get("auth_env","")).startswith("TNS_CORPUS_"):
                raise ValueError("Worker download credentials require a locally set TNS_CORPUS_* environment variable")
            part_spec={**spec,"target_bytes":target,"sources":[worker_src]}
            if "max_download_bytes" in spec:
                lim=spec["max_download_bytes"]
                part_limit=lim*(previous-quota+quota*(idx+1)//n)//spec["target_bytes"]-lim*(previous-quota+quota*idx//n)//spec["target_bytes"]
                if part_limit<builder.CHUNK:raise ValueError("Increase download budget or reduce the number of tasks")
                part_spec["max_download_bytes"]=part_limit
            tasks.append({"id":f"part-{len(tasks):03d}","mix_index":mix_index,"spec":part_spec,
                          "items":bucket,"state":"pending","attempts":0})
    if not tasks:raise ValueError("No eligible source files in catalog")
    return tasks


def _save_plan(jid,job):
    builder.atomic_json(job_dir(jid)/"plan.json",job["tasks"])


def _status(jid,job):
    tasks=job["tasks"]
    out=dict(job["state"])
    reports=[t.get("report",{}) if t["state"]=="complete" else t.get("progress",{}) if t["state"] in ("leased","failed","pending") else {} for t in tasks]
    for k in ("clean_bytes","documents","tiles","duplicates"):
        out[k]=sum(r.get(k,0) for r in reports)
    out["tasks"]=[{"id":t["id"],"worker":t.get("worker"),"status":"retry_wait" if t["state"]=="pending" and t.get("retry_at",0)>time.time() else t["state"],"target_bytes":t["spec"]["target_bytes"],
                   **{k:t[k] for k in ("retry_at","retry_count","http_status","source_host") if k in t},
                   **{k:v for k,v in r.items() if k in ("phase","clean_bytes","documents","tiles","downloaded_bytes","download_total","download_rate","url","message")}}
                  for t,r in zip(tasks,reports)]
    out["execution"]="distributed"
    out["updated_at"]=datetime.now(timezone.utc).isoformat()
    return out


def _write_status(jid,job):
    # Atomic summary is small; detailed catalog/payload references are private.
    builder.atomic_json(job_dir(jid)/"status.json",_status(jid,job))


def _publish_terminal(jid,job):
    state = job["state"]
    job_events.finish(state.get("event_id"), "completed" if state["status"] == "complete" else state["status"],
                      message=state.get("message"), corpus_id=jid)


def _finish(jid,job):
    tasks=job["tasks"]
    if not tasks or any(t["state"] not in ("complete","failed") for t in tasks):return
    if any(t["state"]=="failed" for t in tasks):
        job["state"].update(status="failed",phase="worker_failed",message="One or more worker tasks failed; resume to retry remaining tasks")
    else:
        reports=[t["report"] for t in tasks]
        tiles=[tile for r in reports for tile in r["source"]["tiles"]]
        total=sum(r["clean_bytes"] for r in reports)
        deficit=job["spec"]["target_bytes"]-total
        # A small source can exhaust before its assigned share. Let source
        # groups that hit quota continue scanning their verified local input.
        # Claims from completed tasks stay reserved, so refill cannot duplicate
        # previously committed text. It may underfill after all input exhausts.
        candidates=[t for t in tasks if t["report"].get("complete") and not t.get("refilled")]
        available=MAX_TASKS-len(tasks)
        if deficit>=1024 and available>0 and candidates and len(tiles)<900 and not job["spec"].get("preserve_mix") and "max_download_bytes" not in job["spec"]:
            n=min(len(candidates),available,max(1,deficit//1024))
            for idx,t in enumerate(candidates[:n]):
                quota=deficit*(idx+1)//n-deficit*idx//n
                t["refilled"]=True
                tasks.append({"id":f"part-{len(tasks):03d}","spec":{**t["spec"],"target_bytes":quota},
                              "items":t["items"],"state":"pending","attempts":0,"worker":t["worker"]})
            job["state"].update(phase="waiting_workers",message="Reallocating unused clean-byte quota to source groups with more content")
            _save_plan(jid,job);_write_status(jid,job)
            return
        if not tiles or len(tiles)>1024:
            job["state"].update(status="failed",phase="failed",message="No eligible text or too many tiles; adjust source selection/tile size")
        else:
            report={"clean_bytes":total,"target_bytes":job["spec"]["target_bytes"],
                    "documents":sum(r["documents"] for r in reports),"duplicates":sum(r["duplicates"] for r in reports),
                    "tiles":len(tiles),"complete":total>=job["spec"]["target_bytes"],
                    "origins":[x for r in reports for x in r.get("origins",[])],
                    "sources":[x for r in reports for x in r.get("sources",[])],
                    "execution":"distributed",
                    "source":{"provider":"bulk","repo_id":"tns/prepared-"+jid,"config":"clean-v1","split":"train","text_field":"text",
                              "revision":jid,"weight":1.0,"tiles":tiles}}
            if job["spec"].get("preserve_mix"):
                mix=[]
                for idx,src in enumerate(job["spec"]["sources"]):
                    group=[t for t in tasks if t.get("mix_index")==idx]
                    group_tiles=[tile for t in group for tile in t["report"]["source"]["tiles"]]
                    if not group_tiles or any(not t["report"].get("complete") for t in group):report["complete"]=False
                    if group_tiles:
                        mix.append({**report["source"],"config":f"mix-{idx}","weight":src["weight"],
                                    "partition":"document","tiles":group_tiles,
                                    "origin_repo":(src.get("repo_id") or src.get("wiki") or src.get("index_url") or "")[:160],
                                    "origin_config":src.get("config") or src.get("domain") or ""})
                report["prepared_mix"]=mix
                report["source_spec"]=job["spec"]["sources"]
                report["source_language"]=job["spec"]["language"]
                job["state"]["source_mix"]=[{k:v for k,v in src.items() if k in ("kind","repo_id","config","weight","language","wiki","date","domain","revision","manifest_sha256")} for src in report["source_spec"]]
                report["downloaded_bytes"]=sum(r.get("downloaded_bytes",0) for r in reports)
            try:
                registry.validate_source(report["source"])
                for src in report.get("prepared_mix",[]):registry.validate_source(src)
            except ValueError as ex:
                job["state"].update(status="failed",phase="failed",message=eventlog.clean_text(ex,500))
                _write_status(jid,job);_active.pop(jid,None)
                _publish_terminal(jid,job)
                return
            builder.atomic_json(job_dir(jid)/"result.json",report)
            job["state"].update(status="complete" if report["complete"] else "underfilled",phase="ready",
                message="Ready to activate; tiles retained on workers" if report["complete"] else "Sources/worker quotas exhausted below target; partial activation requires confirmation")
            server_state.event("Corpus Builder",f"{jid}: {total:,} clean bytes on workers",category="dataset",code="corpus_build_done")
    _write_status(jid,job)
    _active.pop(jid,None)
    _publish_terminal(jid,job)


def _expire(jid,job):
    changed=False
    for task in job["tasks"]:
        if task["state"]=="leased" and time.monotonic()>task["deadline"]:
            _release(jid,task)
            task["state"]="pending" if task["attempts"]<3 else "failed"
            task.pop("lease",None);task["progress"]={"message":"Worker lease expired"}
            changed=True
    if changed:
        _save_plan(jid,job);_write_status(jid,job)
        _finish(jid,job)


def status(job_id=None):
    with _lock:
        if job_id:
            path=job_dir(job_id)/"status.json"
            if not path.is_file():raise ValueError("Unknown corpus build")
            job=_active.get(job_id)
            if job:
                _expire(job_id,job)
                return _status(job_id,job)
            out=_read(path)
            if out["status"]=="running":
                out={**out,"status":"interrupted","message":"Coordinator restarted; resume pinned manifest and unfinished worker tasks"}
            return out
        root=_root()/"jobs"
        rows=[status(p.name) for p in root.iterdir() if re.fullmatch(r"corpus-[a-f0-9]{16}",p.name) and (p/"status.json").is_file()] if root.is_dir() else []
        return {"builds":sorted(rows,key=lambda r:r.get("created_at",""),reverse=True)[:50]}


def _launch(jid,spec,old=None):
    d=job_dir(jid);d.mkdir(parents=True,exist_ok=True)
    job={"spec":spec,"tasks":[],"stop":threading.Event(),"state":{"id":jid,"status":"running","phase":"discover",
         "target_bytes":spec["target_bytes"],"max_download_bytes":spec.get("max_download_bytes"),"created_at":(old or {}).get("created_at",datetime.now(timezone.utc).isoformat()),"language":spec["language"]}}
    if (old or {}).get("origin_retry_at",0)>time.time():job["state"]["origin_retry_at"]=old["origin_retry_at"]
    builder.atomic_json(d/"spec.json",spec)
    if (d/"plan.json").is_file():
        job["tasks"]=_read(d/"plan.json")
        for task in job["tasks"]:
            if task["state"]!="complete":
                _release(jid,task);task.update(state="pending",attempts=0);task.pop("lease",None)
                if task.get("retry_at",0)<=time.time():
                    task.pop("retry_at",None);task["progress"]={}
                task["retry_count"]=0
        # An underfilled, already finished pinned plan cannot yield more data by
        # rerunning the same quotas. Start a larger/new build instead.
        if all(t["state"]=="complete" for t in job["tasks"]) and old and old.get("status")=="underfilled":
            raise ValueError("Pinned plan exhausted; start a new build with more sources or activate partial corpus")
        job["state"].update(phase="waiting_workers",message="Waiting for enabled updated workers")
        _save_plan(jid,job)
    job["state"]["event_id"] = job_events.begin("corpus", corpus_id=jid, job_id=jid)
    _active[jid]=job;_write_status(jid,job)
    if job["tasks"] and all(t["state"]=="complete" for t in job["tasks"]):
        _finish(jid,job)
    if not job["tasks"]:
        def plan():
            if job["stop"].wait(max(0,job["state"].get("origin_retry_at",0)-time.time())):return
            for retry in range(MAX_ORIGIN_RETRIES+1):
                try:
                    tasks=discover_plan(spec,cancelled=job["stop"].is_set)
                    with _lock:
                        if _active.get(jid) is not job:return
                        job["tasks"]=tasks
                        _save_plan(jid,job)
                        job["state"].pop("origin_retry_at",None)
                        job["state"].update(phase="waiting_workers",message="Manifest pinned; waiting for enabled updated workers")
                        _write_status(jid,job)
                    server_state.event("Corpus Builder",f"{jid}: pinned {len(tasks)} worker preparation tasks",category="dataset",code="corpus_plan_ready")
                    return
                except Exception as ex:
                    delay=None
                    if isinstance(ex,builder.SourceDeferred):delay=ex.delay
                    elif isinstance(ex,urllib.error.HTTPError) and ex.code in (408,429,500,502,503,504):
                        delay=registry.retry_delay(ex.headers,1,max_wait=MAX_RETRY_SECONDS)
                    elif isinstance(ex,(urllib.error.URLError,TimeoutError,ConnectionError,socket.gaierror,http.client.HTTPException)):delay=60
                    with _lock:
                        if _active.get(jid) is not job:return
                        if delay is not None and retry<MAX_ORIGIN_RETRIES:
                            delay=max(60,int(delay+0.999),min(3600,60*2**min(6,retry)))
                            job["state"].update(phase="retry_wait",origin_retry_at=time.time()+delay,
                                message=f"Source discovery unavailable; next attempt in {delay}s")
                            _write_status(jid,job)
                        else:
                            job["state"].update(status="failed",phase="failed",message=eventlog.clean_text(ex,1000))
                            _write_status(jid,job);_active.pop(jid,None)
                            _publish_terminal(jid,job)
                            return
                    if job["stop"].wait(delay):return
        threading.Thread(target=plan,name=jid,daemon=True).start()
    return _status(jid,job)


def start(raw):
    spec=builder.validate_spec(raw)
    if not server_state.settings["roles"]["coordinator"]:raise ValueError("Coordinator role is disabled")
    if spec.get("worker") and not server_state.settings["workers"].get(spec["worker"],{}).get("enabled"):
        raise ValueError("Select an enabled acquisition worker")
    with _lock:
        if _active:raise ValueError("A corpus build is already running")
        return _launch("corpus-"+secrets.token_hex(8),spec)


def prepare_configured(target_bytes=None, max_download_bytes=None, worker=None):
    """Prepare the saved source mix as an independent leased corpus job."""
    with server_state.lock:
        t=copy.deepcopy(server_state.settings["training"])
    if t["data_provider"]!="huggingface":raise ValueError("Select and save a remote dataset mix first")
    hf=t["hf_dataset"]
    srcs=[];languages=set()
    for src in hf["sources"]:
        if str(src.get("repo_id","")).startswith("tns/prepared-corpus-") and src.get("partition")=="document":
            jid=src["repo_id"].split("tns/prepared-",1)[1]
            saved=result(jid);raw=saved.get("source_spec",[])
            languages.add(saved.get("source_language",""))
            match=re.fullmatch(r"mix-(\d+)",src.get("config",""))
            if not match or int(match.group(1))>=len(raw):raise ValueError("Prepared source definition missing")
            srcs.append({**raw[int(match.group(1))],"weight":src["weight"]})
        elif src.get("provider","huggingface")=="huggingface":
            srcs.append({**src,"kind":"huggingface"});languages.add("")
        else:raise ValueError("Imported bulk tiles are already prepared; no new origin acquisition is needed")
    if not srcs:raise ValueError("Select a source mix or prepare a public catalogue first")
    if len(languages)>1:raise ValueError("Saved source mixes have different language filters; inspect and build a new mix")
    # Generous sampling headroom, separately configurable. Actual token quotas
    # are enforced after BPE; clean bytes are not presented as token counts.
    target=target_bytes if target_bytes is not None else min(64_000_000_000,max(4_000_000,hf["token_budget"]*8))
    limit=max_download_bytes if max_download_bytes is not None else min(builder.MAX_RAW,max(512*builder.CHUNK,target*8))
    return start({"language":next(iter(languages),""),"target_bytes":target,"max_download_bytes":limit,"preserve_mix":True,
                  "sources":srcs,"worker":worker})


def resume(jid):
    with _lock:
        if _active:raise ValueError("A corpus build is already running")
        old=status(jid)
        if old["status"] not in ("failed","interrupted","cancelled","underfilled"):
            raise ValueError("Only a stopped/partial build can be resumed")
        return _launch(jid,_read(job_dir(jid)/"spec.json"),old)


def cancel(jid):
    with _lock:
        job=_active.pop(jid,None)
        if job is None:raise ValueError("Corpus build is not running")
        job["stop"].set()
        job["state"].update(status="cancelled",phase="cancelled",message="Cancelled; worker raw caches and completed tasks retained")
        _write_status(jid,job)
        _publish_terminal(jid,job)
        return {"id":jid,"status":"cancelled"}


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
    with _lock:
        for jid,job in list(_active.items()):
            _expire(jid,job)
            for task in job["tasks"]:
                if task["state"]=="leased" and task.get("worker")==name:
                    return {"build_id":jid,"task_id":task["id"],"target_bytes":task["spec"]["target_bytes"],**task.get("progress",{})}
        return None


def worker_busy(name):
    return worker_status(name) is not None


def poll(name,peer_id="",protocol=1):
    with _lock:
        if name not in _peers or _peers[name].get("peer_id")!=peer_id:return None
        for jid,job in list(_active.items()):
            _expire(jid,job)
            if jid not in _active:continue
            if job["spec"].get("worker") not in (None,name):continue
            if job["state"].get("origin_retry_at",0)>time.time():continue
            if any(t["state"]=="leased" and t.get("worker")==name for t in job["tasks"]):return None
            pending=[t for t in job["tasks"] if t["state"]=="pending" and t.get("retry_at",0)<=time.time()
                     and (protocol>=4 or not any(src["kind"]=="german-commons" for src in t["spec"]["sources"]))
                     and (protocol>=3 or not any(src["kind"]=="open" for src in t["spec"]["sources"]))
                     and (protocol>=2 or not (t["spec"].get("preserve_mix") or
                          any(src["kind"]=="huggingface" for src in t["spec"]["sources"]) or
                          "max_download_bytes" in t["spec"]))]
            if not pending:continue
            if not job["spec"].get("worker"):
                viable={n for n,p in _peers.items() if n!=name and time.monotonic()-p["seen"]<LEASE_SECONDS
                        and server_state.settings["workers"].get(n,{}).get("enabled")}
                pending=[t for t in pending if name not in t.get("failed_workers",[]) or not (viable-set(t.get("failed_workers",[])))]
                pending=[t for t in pending if not (t.get("retry_count",0)>0 and t.get("worker") in viable)]
                if not pending:continue
            # Reuse the same worker's raw cache when appropriate; after a
            # source error let a different reachable node acquire that task.
            t=next((x for x in pending if x.get("worker")==name),pending[0])
            _release(jid,t)
            t.pop("retry_at",None)
            job["state"].pop("origin_retry_at",None)
            t.update(state="leased",worker=name,peer_id=peer_id,lease=secrets.token_hex(16),
                     deadline=time.monotonic()+LEASE_SECONDS,attempts=t["attempts"]+1,progress={},claimed_bytes=0)
            job["state"].update(phase="worker_build",message="Workers downloading and preparing assigned source groups")
            _save_plan(jid,job);_write_status(jid,job)
            server_state.event(name,f"{jid} / {t['id']}: corpus preparation assigned",category="dataset",code="corpus_worker_start")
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
    job_dir(jid)
    with _lock:
        job=_active.get(jid)
        if job:_expire(jid,job)
        job=_active.get(jid)
        task=next((t for t in job["tasks"] if t["id"]==tid),None) if job else None
        action=body.get("action")
        if not task or task["state"]!="leased" or task.get("lease")!=body.get("lease") or task.get("peer_id")!=peer_id or task.get("worker")!=body.get("name"):
            return {"accepted":False,"cancelled":True}
        task["deadline"]=time.monotonic()+LEASE_SECONDS
        peer=_peers.get(task["worker"])
        if peer and peer["peer_id"]==peer_id and peer["ip"]==ip:peer["seen"]=time.monotonic()
        if action=="heartbeat":return {"accepted":True}
        if action=="progress":
            fields=body.get("progress") or {}
            clean={k:v for k,v in fields.items() if k in ("clean_bytes","documents","tiles","duplicates","downloaded_bytes","download_total","download_rate") and type(v) is int and 0<=v<=builder.MAX_RAW}
            clean.update({k:eventlog.clean_text(v,400) for k,v in fields.items() if k in ("phase","url","message")})
            task["progress"]={**task.get("progress",{}),**clean}
            _write_status(jid,job);return {"accepted":True}
        if action=="claim":
            rows=body.get("documents")
            if not isinstance(rows,list) or not 1<=len(rows)<=256:raise ValueError("Invalid document hash batch")
            accepted=[]
            with closing(_db(jid)) as db, db:
                current=task.get("claimed_bytes",0)
                for sha,n in rows:
                    if not isinstance(sha,str) or not prepared_peer.DIGEST.fullmatch(sha) or type(n) is not int or not 100<=n<=4*builder.MAX_RECORD:
                        raise ValueError("Invalid document hash/size")
                    owner=db.execute("SELECT task,bytes FROM claims WHERE sha=?",(sha,)).fetchone()
                    if owner is None:
                        if current+n>task["spec"]["target_bytes"]+4*builder.MAX_RECORD:
                            raise ValueError("Worker exceeded clean byte quota")
                        current+=n
                        db.execute("INSERT INTO claims VALUES (?,?,?)",(sha,tid,n));accepted.append(True)
                    else:accepted.append(owner==(tid,n))
            task["claimed_bytes"]=current
            return {"accepted":True,"documents":accepted}
        if action=="finish":
            if body.get("error"):
                _release(jid,task)
                message=eventlog.clean_text(body["error"],500)
                defer=body.get("retry_after_s")
                strict=any(src["kind"]=="german-commons" for src in task["spec"]["sources"])
                if type(defer) is int and 60<=defer<=MAX_RETRY_SECONDS:
                    count=task.get("retry_count",0)+1
                    task["retry_count"]=count
                    if count<=MAX_ORIGIN_RETRIES:
                        # Requested cooldown is a minimum, with capped exponential
                        # backoff and stable jitter-free deterministic tests.
                        delay=max(defer,min(3600,60*2**min(6,count-1)))
                        retry_at=time.time()+delay
                        task.update(state="pending",retry_at=retry_at,progress={"message":message},
                                    http_status=body.get("http_status") if type(body.get("http_status")) is int else None,
                                    source_host=eventlog.clean_text(body.get("source_host",""),120))
                        # Correlated workers commonly share the same public IP.
                        if strict:job["state"]["origin_retry_at"]=max(retry_at,job["state"].get("origin_retry_at",0))
                        job["state"].update(phase="retry_wait",message=f"Origin deferred; next retry in {delay}s")
                        server_state.event(task["worker"],f"{jid} / {tid}: origin deferred for {delay}s ({message})","WARN",category="dataset",code="corpus_worker_retry")
                    else:
                        task.update(state="failed",progress={"message":"Retry window exhausted: "+message})
                else:
                    # Immutable source contract violations are permanent. Do
                    # not waste further requests trying the same bad bytes.
                    task["failed_workers"]=list(dict.fromkeys([*task.get("failed_workers",[]),task["worker"]]))
                    task.update(state="failed" if strict or task["attempts"]>=3 else "pending",
                                progress={"message":message})
                    server_state.event(task["worker"],f"{jid} / {tid}: {message}","WARN",category="dataset",code="corpus_worker_failed")

            else:
                report=body["report"]
                tiles=[registry.validate_tile(t) for t in report["source"]["tiles"]]
                if len({t["sha256"] for t in tiles})!=len(tiles):raise ValueError("Duplicate tile digests")
                # Each task's payload allowance is bounded; retries may have
                # already fetched ranges but never count them as clean bytes.
                if "max_download_bytes" in task["spec"] and (type(report.get("downloaded_bytes")) is not int or not 0<=report["downloaded_bytes"]<=task["spec"]["max_download_bytes"]):
                    raise ValueError("Worker exceeded download allowance")
                if any(type(report.get(k)) is not int or report[k]<0 for k in ("clean_bytes","documents","tiles","duplicates")):
                    raise ValueError("Invalid worker report counters")
                planned={(i["url"],i.get("sha256") or i.get("index_sha256") or "") for i in task["items"]}
                strict_items={i["url"]:i for i in task["items"] if i.get("strict_document_license")}
                if strict_items and tiles and not report.get("origins"):
                    raise ValueError("German Commons tiles require verified origin receipts")
                for origin in report.get("origins",[]):
                    url,sha=origin.get("url"),origin.get("sha256")
                    if not isinstance(sha,str) or not prepared_peer.DIGEST.fullmatch(sha) or ((url,sha) not in planned and (url,"") not in planned):
                        raise ValueError("Worker provenance differs from pinned plan")
                    if strict_items:
                        pinned=strict_items.get(url)
                        if not pinned or origin.get("publisher_verified") is not True or origin.get("size_bytes")!=pinned["size_bytes"] or origin.get("snapshot")!=pinned["snapshot"]:
                            raise ValueError("German Commons requires complete publisher-hashed files and exact revision receipts")
                if len(tiles)>1024 or any(not t["url"].startswith("tns://prepared/") or t["license"] not in builder.OPEN_LICENSES for t in tiles):
                    raise ValueError("Invalid prepared worker tiles")
                with closing(_db(jid)) as db, db:
                    count,total=db.execute("SELECT COUNT(*),COALESCE(SUM(bytes),0) FROM claims WHERE task=?",(tid,)).fetchone()
                if count!=report["documents"] or total!=report["clean_bytes"] or len(tiles)!=report["tiles"] or bool(tiles)!=bool(count):
                    raise ValueError("Worker result differs from deduplication ledger")
                if total>task["spec"]["target_bytes"]+4*builder.MAX_RECORD:
                    raise ValueError("Worker exceeded clean byte quota")
                for tile in tiles:_remember(tile,task["worker"],peer_id)
                task.update(state="complete",report={**report,"source":{**report["source"],"tiles":tiles}})
                server_state.event(task["worker"],f"{jid} / {tid}: {total:,} clean bytes, {len(tiles)} verified tiles published",
                                   category="dataset",code="corpus_worker_done")
            task.pop("lease",None);_save_plan(jid,job);_write_status(jid,job);_finish(jid,job)
            return {"accepted":True}
        raise ValueError("Unknown corpus worker action")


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


def result(job_id):
    path=job_dir(job_id)/"result.json"
    if not path.is_file():raise ValueError("Build has no completed manifest")
    return _read(path)
def activate(job_id,budget=None,allow_partial=False, *, val_ratio=None, seed=None, tokenizer_path=None):
    st=status(job_id)
    if st["status"] not in ("complete","underfilled"):
        raise ValueError("Wait for the corpus builder to finish")
    report=result(job_id)
    if not report["complete"] and allow_partial is not True:
        raise ValueError("Corpus target not reached; explicit partial activation required")
    sources=[registry.validate_source(s) for s in report.get("prepared_mix",[report["source"]])]
    if not sources:raise ValueError("No prepared source tiles")
    if report.get("prepared_mix") is not None and len(sources)!=len(report["source_spec"]):
        raise ValueError("A required source produced no tiles; do not silently change the requested mix")
    for tile in [t for source in sources for t in source["tiles"]]:
        path=cache_dir()/tile["sha256"]
        if not registry._verify_file(path,tile) and not locations(tile):
            raise ValueError("Prepared corpus tile unavailable; reconnect its owner worker")
    with server_state.lock:
        import server_training_config
        server_training_config.guard_locked()
        training=copy.deepcopy(server_state.settings["training"])
        if any(len(s["tiles"])<len(training["experts"]) and s.get("partition")!="document" for s in sources):
            raise ValueError("Prepared corpus has fewer tiles than expert slots; use a larger corpus or smaller tiles")
        training["data_provider"]="huggingface"
        training["hf_dataset"]={**training["hf_dataset"],"sources":sources,"mode":"prepared" if report.get("prepared_mix") else "distributed"}
        if budget is not None:training["hf_dataset"]["token_budget"]=budget
        if val_ratio is not None:training["hf_dataset"]["val_ratio"]=val_ratio
        if seed is not None:training["hf_dataset"]["seed"]=seed
        if tokenizer_path is not None:training["tokenizer"]["path"]=tokenizer_path
        training=config.validate_training(training)
        # A new data selection must never silently attach experts to an old run.
        server_training_config.commit_locked({**server_state.settings,"training":training},reset_run=True)
    server_state.event("Corpus Builder",f"Prepared corpus {job_id} activated; start a fresh training run",category="dataset",code="corpus_activated")
    return {"id":job_id,"clean_bytes":report["clean_bytes"],"tiles":report["tiles"],"token_budget":training["hf_dataset"]["token_budget"]}


def manifest_tile(run_id,digest):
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
    return tile


def tile_for_run(run_id,digest):
    tile=manifest_tile(run_id,digest)
    return registry.fetch_tile(tile,cache_dir(),prepared_fetch=fetch_prepared)

def token_exchange(rid,index,name,peer_id,body=None):
    """Return/announce a token artifact set bound to a dispatched training job."""
    import token_shards
    with server_state.lock:
        job=server_state.active.get(name)
        if not job or job.get("run_id")!=rid:
            raise ValueError("No matching active worker job")
        if peer_id and server_state.settings["workers"].get(name,{}).get("peer_id")!=peer_id:
            raise ValueError("Worker identity mismatch")
        manifest=copy.deepcopy(job.get("dataset_manifest"))
        if not manifest or manifest.get("mode")!="prepared" or not all(s.get("partition")=="document" for s in manifest["sources"]):
            raise ValueError("Job does not use a shareable prepared dataset")
        if not 0<=index<manifest["shard_count"] or (job.get("type")=="expert" and index!=manifest["shard_index"]):
            raise ValueError("Shard is not assigned to this job")
        manifest["shard_index"]=index
        key=token_shards.identity(manifest,job["training"]["model"]["ctx_len"])
    path=_root()/"token_shards"/(key+".json")
    with _lock:
        if body is not None:
            peer=_peers.get(name)
            if not peer or peer["peer_id"]!=peer_id:raise ValueError("Worker has no registered peer listener")
            files=token_shards.validate_files(body.get("files"))
            if path.exists() and _read(path)["files"]!=files:
                raise ValueError("A different token shard is already pinned for this manifest")
            builder.atomic_json(path,{"key":key,"files":files})
            for tile in files.values():_remember(tile,name,peer_id)
            return {"ok":True,"key":key}
        if not path.is_file():return {"key":key,"files":{}}
        files=token_shards.validate_files(_read(path)["files"])
        locs={n:locations(t) for n,t in files.items()}
        if not all(locs.values()):return {"key":key,"files":{}}
        return {"key":key,"files":files,"locations":locs}
