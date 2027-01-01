"""Coordinator for explicit, independently scheduled token preparation."""
import copy
import json
import re
import secrets
import threading
from functools import lru_cache
import time
from pathlib import Path

import config
import corpus_builder
import corpus_store
import eventlog
import job_events
import preprocessing as prep
import server_state as state
import tokenizer
from tensornets.network import worker_pool

_lock=threading.RLock()
_active={}

def root():
    return Path(state.ROOT)/".tensornets"/"preprocessing"

def directory(pid):
    if not isinstance(pid,str) or not re.fullmatch(r"[a-f0-9]{64}",pid):raise ValueError("Invalid preparation ID")
    return root()/pid

@lru_cache(maxsize=32)
def _file_identity(path,signature):
    return corpus_store.hash_file(path)

def snapshot(training,post_objective=None,sequence_length=None,*,deduplicate=False):
    import server_training as st
    if st.is_prepared_corpus(training):
        source={"kind":"prepared","tiles":training["corpus"]["tiles"]}
        local=None
    else:
        sd=st.shards_dir_path(training)
        if sd and (sd/"manifest.json").is_file():raise ValueError("Dataset already contains token shards")
        local=st.corpus_path(training)
        if not local.is_file():raise ValueError("Select an acquired or local dataset first")
        stat=local.stat()
        sha,n=_file_identity(str(local),(stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns))
        if not n:raise ValueError("Empty corpus")
        source={"kind":"local","tile":{"sha256":sha,"size_bytes":n,"url":"tns://prepared/"+sha,"format":"original-v1","origin_url":"https://local.invalid/corpus."+("jsonl" if post_objective=="sft" or local.suffix.lower()==".jsonl" else "txt")}}
    p=tokenizer.resolve_tokenizer_path(training) if training["tokenizer"]["type"]=="bpe" else None
    if training["tokenizer"]["type"]=="bpe" and tokenizer.configured_tokenizer_path(training) and p is None:raise ValueError("Configured tokenizer is missing")
    tok=tokenizer.BPETokenizer.from_file(p) if p else None
    spec=prep.recipe(training,source,tok.sha256() if tok else "",deduplicate=deduplicate)
    if post_objective:
        if post_objective not in ("continued","sft"):raise ValueError("Invalid posttraining objective")
        if training["tokenizer"]["type"]=="bpe" and tok is None:raise ValueError("Base tokenizer missing")
        spec["post_objective"]=post_objective
        if post_objective=="sft":
            if spec["token_budget_mode"]!="up_to" or deduplicate:raise ValueError("SFT requires up_to token budget mode and no implicit curation; complete masked examples are not padded")
            # Preserve the established SFT recipe and worker format.
            spec["schema"]=1;spec.pop("token_budget_mode");spec.pop("deduplicate")
        if sequence_length is not None:
            if type(sequence_length) is not int or not 8<=sequence_length<=spec["ctx_len"]:raise ValueError("Invalid posttraining sequence length")
            spec["ctx_len"]=sequence_length
    return spec,local,(tok.to_json() if tok else None)

def _public(job):
    return {k:v for k,v in job.items() if k not in ("training","spec","local","tokenizer_json","lease","peer_id","deadline","result")}

def _expire():
    for pid,j in list(_active.items()):
        if j.get("deadline",float("inf"))<time.monotonic():
            _finish(pid,j,"failed","Worker preparation lease expired; restart to reuse cached shards")

def _finish(pid,j,status,message):
    j.update(status=status,message=message)
    corpus_builder.atomic_json(directory(pid)/"status.json",_public(j))
    _active.pop(pid,None)
    job_events.finish(j["event_id"],"completed" if status=="complete" else status,message=message,preparation_id=pid)

def start(worker=None,deduplicate=False,*,training=None,post_objective=None,sequence_length=None,exclusive=False,library_recipe=None,workers=None,force=False):
    if type(deduplicate) is not bool:raise ValueError("deduplicate must be boolean")
    with state.lock:
        if worker and workers:raise ValueError("Select either a single preparation worker or a worker pool")
        requested=worker_pool.configured_names(workers if workers is not None else [],local_name=state.local_worker_name)
        if worker:requested=worker_pool.configured_names([worker],local_name=state.local_worker_name);worker=requested[0]
        if not state.settings["roles"]["coordinator"]:raise ValueError("Coordinator disabled")
        t=copy.deepcopy(training if training is not None else state.settings["training"])
        import server_training
        if not force and not post_objective and not server_training.requires_preparation(t) and server_training.corpus_ready(t):
            return {"status":"already_tokenized","message":"Selected dataset needs no tokenization"}
        for name in requested:
            if not state.settings["workers"].get(name,{}).get("enabled"):
                raise ValueError(f"Selected preparation worker is not registered and enabled: {name}")
    spec,local,tok=snapshot(t,post_objective,sequence_length,deduplicate=deduplicate)
    minimum=prep.required_protocol(spec)
    pid=prep.identity(spec)
    with state.lock,_lock:
        if training is None and state.settings["training"]!=t:raise ValueError("Configuration changed; retry")
        if not any(p.get("enabled") and state.nodes.get(n,{}).get("protocol",0)>=minimum
                   for n,p in state.settings["workers"].items() if not requested or n in requested):
            raise ValueError("Select an enabled worker updated to protocol "+str(minimum))
        _expire()
        if pid in _active:
            if exclusive:raise ValueError("An independent preparation is already running for these data")
            if _active[pid]["deduplicate"]!=deduplicate:raise ValueError("Preparation already running with a different curation choice")
            active_pool=_active[pid].get("workers",[])
            if requested and requested!=active_pool:
                raise ValueError("Preparation already running with a different worker selection")
            if library_recipe is not None and not _active[pid].get("library_recipe"):
                _active[pid]["library_recipe"]=library_recipe
                corpus_builder.atomic_json(directory(pid)/"status.json",_public(_active[pid]))
            return _public(_active[pid])
        old=lookup(t,require=False,spec=spec)
        if old is not None and old.get("deduplicate_requested")==deduplicate:
            reply={"id":pid,"status":"complete","message":"Compatible verified token preparation already available","curation":old["curation"],"deduplicate":deduplicate,**_result_counts(old)}
            corpus_builder.atomic_json(directory(pid)/"spec.json",spec)
            if library_recipe is not None:
                path=directory(pid)/"status.json"
                prior=json.loads(path.read_text()) if path.is_file() else {}
                corpus_builder.atomic_json(path,{**prior,**reply,"library_recipe":library_recipe})
            return reply
        # A previous owner may be unavailable. Reuse its exact tokenizer
        # rather than silently creating a new vocabulary when moving the job.
        if tok is None and spec["tokenizer_type"]=="bpe":
            try:
                previous=prep.validate_result(json.loads((directory(pid)/"result.json").read_text()),spec)
                if previous.get("deduplicate_requested")==deduplicate:tok=previous["tokenizer_json"]
            except (OSError,ValueError,TypeError,KeyError):pass
        event=job_events.begin("preprocessing",preparation_id=pid,node=worker,type="posttraining_data" if post_objective else "preprocessing")
        j={"id":pid,"status":"queued","phase":"waiting_workers","event_id":event,"worker":worker,"workers":requested,
           "training":t,"spec":spec,"local":str(local) if local else None,"tokenizer_json":tok,"deduplicate":deduplicate,"purpose":"posttraining" if post_objective else "pretraining",
           "source_curation":"provider-filtered" if spec["source"]["kind"]=="prepared" and all(prep.known_curation(x) for x in spec["source"]["tiles"]) else "unknown-or-partial"}
        if library_recipe is not None:j["library_recipe"]=library_recipe
        if spec.get("schema")==2:j.update(token_budget=spec["token_budget"],token_budget_mode=spec["token_budget_mode"])
        corpus_builder.atomic_json(directory(pid)/"spec.json",spec)
        _active[pid]=j
        corpus_builder.atomic_json(directory(pid)/"status.json",_public(j))
        return _public(j)

def _selected_spec(t,post_objective=None,sequence_length=None):
    """Legacy configuration has no exact data-product selector: use its most
    recent preparation, retaining separate immutable dedup/no-dedup IDs.
    Native graphs pass an explicit recipe instead."""
    plain=snapshot(t,post_objective,sequence_length)[0]
    if plain.get("schema")!=2:return plain
    alternative={**plain,"deduplicate":True}
    with _lock:
        for spec in (plain,alternative):
            if prep.identity(spec) in _active:return spec
    def modified(spec):
        path=directory(prep.identity(spec))/"result.json"
        return path.stat().st_mtime_ns if path.is_file() else 0
    return max((plain,alternative),key=modified)


def status(training=None,post_objective=None,sequence_length=None,*,force=False,deduplicate=None):
    t=training or state.settings["training"]
    import server_training
    if not force and not post_objective and not server_training.requires_preparation(t) and server_training.corpus_ready(t):
        return {"status":"already_tokenized","message":"Existing token shards or byte-identity input can be used without tokenization"}
    try:spec=_selected_spec(t,post_objective,sequence_length) if deduplicate is None else snapshot(t,post_objective,sequence_length,deduplicate=deduplicate)[0]
    except (ValueError,OSError) as ex:return {"status":"not_ready","message":str(ex)}
    pid=prep.identity(spec)
    with _lock:
        _expire()
        if pid in _active:return _public(_active[pid])
        path=directory(pid)/"status.json"
        if path.is_file():
            ret=json.loads(path.read_text())
            if ret["status"] in ("queued","running"):ret.update(status="interrupted",message="Restart preparation to reuse verified caches")
            if ret["status"]=="complete" and lookup(t,require=False,spec=spec) is None:
                ret.update(status="unavailable",message="Reconnect the preparation worker or prepare on another worker")
            return ret
    source=spec["source"]
    return {"id":pid,"status":"not_prepared","source_curation":"provider-filtered" if source["kind"]=="prepared" and all(prep.known_curation(x) for x in source["tiles"]) else "unknown-or-partial"}

def lookup(training,*,require=True,spec=None,deduplicate=None):
    spec=spec or (_selected_spec(training) if deduplicate is None else snapshot(training,deduplicate=deduplicate)[0])
    pid=prep.identity(spec)
    p=directory(pid)/"result.json"
    with _lock:
        if pid in _active:
            if require:raise ValueError("Selected data preparation is still running; wait for its verified token shards")
            return None
    try:
        result=prep.validate_result(json.loads(p.read_text()),spec)
        import server_corpus
        if not all(server_corpus.tile_ready(t) for t in prep.descriptors(result)):raise ValueError("Prepared token worker is offline or token files are missing")
        return result
    except (OSError,ValueError,TypeError,KeyError):
        if require:raise ValueError("No compatible available token preparation. Run 'tns corpus prepare' first.")
        return None

def worker_status(name):
    with _lock:
        _expire()
        for j in _active.values():
            if j["status"]=="running" and j["worker"]==name:
                return {"preparation_id":j["id"],"phase":j["phase"],"shards_done":j.get("shards_done",0),"shards_total":j.get("shards_total")}

def active_training():
    with _lock:return [(j["training"],j["id"]) for j in _active.values()]

def poll(name,peer_id):
    import server_corpus
    with _lock:
        _expire()
        if (state.nodes.get(name,{}).get("protocol",0)<prep.PROTOCOL or
                server_corpus._peers.get(name,{}).get("peer_id")!=peer_id or
                not state.settings["workers"].get(name,{}).get("enabled")):return None
        for j in _active.values():
            if (j["status"]=="queued" and j["worker"] in (None,name)
                    and (not j.get("workers") or name in j["workers"])
                    and state.nodes.get(name,{}).get("protocol",0)>=prep.required_protocol(j["spec"])):
                j.update(status="running",phase="preparing",worker=name,peer_id=peer_id,lease=secrets.token_hex(16),deadline=time.monotonic()+120)
                corpus_builder.atomic_json(directory(j["id"])/"status.json",_public(j))
                return {k:j[k] for k in ("id","spec","training","tokenizer_json","deduplicate","lease","worker")}
    return None

def _authorized(pid,peer_id,lease):
    j=_active.get(pid)
    if not j or j["status"]!="running" or j.get("peer_id")!=peer_id or not secrets.compare_digest(j.get("lease",""),str(lease)):
        raise ValueError("Preparation lease ended")
    return j

def source(pid,digest,peer_id,lease):
    import server_corpus
    with _lock:
        _expire()
        j=_authorized(pid,peer_id,lease)
        src=j["spec"]["source"]
        tiles=src["tiles"] if src["kind"]=="prepared" else [src["tile"]]
        tile=next((x for x in tiles if x["sha256"]==digest),None)
        if tile is None:raise ValueError("File is outside pinned preparation")
        return tile,j["local"]

def _result_counts(result):
    fields={k:result[k] for k in ("tokens","token_budget","token_budget_mode","underfilled","examples","skipped") if k in result}
    if result.get("schema")==2:fields["shard_counts"]=[row["counts"] for row in result["shards"]]
    return fields


def action(body,peer_id,ip):
    import server_corpus
    pid=body["id"]
    with _lock:
        _expire()
        j=_authorized(pid,peer_id,body.get("lease"))
        j["deadline"]=time.monotonic()+120
        server_corpus.touch_peer(j["worker"],ip,peer_id)
        if body["action"]=="progress":
            progress=body.get("progress",{})
            j.update({k:v for k,v in progress.items() if k in ("phase","shards_done","shards_total","examples")})
            if j["spec"].get("schema")==2:
                tokens=progress.get("tokens")
                if type(tokens) is int and 0<=tokens<=j["spec"]["token_budget"]:j["tokens"]=tokens
                counts=progress.get("shard_counts")
                if (isinstance(counts,list) and len(counts)==j["spec"]["shard_count"] and
                    all(isinstance(row,dict) and set(row)=={"train","val"} and
                        all(type(v) is int and 0<=v<=j["spec"]["token_budget"] for v in row.values()) for row in counts)
                    and sum(sum(row.values()) for row in counts)<=j["spec"]["token_budget"]):
                    j["shard_counts"]=counts
            corpus_builder.atomic_json(directory(pid)/"status.json",_public(j))
        elif body["action"]=="finish":
            if body.get("error"):
                _finish(pid,j,"failed",eventlog.clean_text(body["error"],500))
            else:
                result=prep.validate_result(body["result"],j["spec"])
                for tile in prep.descriptors(result):
                    server_corpus.remember_replica(tile,j["worker"],peer_id,ip)
                result["deduplicate_requested"]=j["deduplicate"]
                corpus_builder.atomic_json(directory(pid)/"spec.json",j["spec"])
                corpus_builder.atomic_json(directory(pid)/"result.json",result)
                j["curation"]=result["curation"];j.update(_result_counts(result))
                message="Verified token shards are ready; no training was started"
                if result.get("underfilled"):message=f"Verified {result['tokens']:,} of {result['token_budget']:,} permitted tokens; usable underfilled dataset"
                _finish(pid,j,"complete",message)
        elif body["action"]!="heartbeat":raise ValueError("Unknown preparation action")
        return {"accepted":True,"worker":j["worker"]}

def cancel(training=None,post_objective=None,sequence_length=None,*,deduplicate=None):
    t=training or state.settings["training"]
    spec=_selected_spec(t,post_objective,sequence_length) if deduplicate is None else snapshot(t,post_objective,sequence_length,deduplicate=deduplicate)[0]
    pid=prep.identity(spec)
    with _lock:
        j=_active.get(pid)
        if j:_finish(pid,j,"cancelled","Preparation cancelled")
        return {"id":pid,"status":"cancelled"} if j else {"id":pid,"status":"not_running"}

def cancel_receipt(pid,event_id):
    """Cancel only the preparation claimed by this exact execution."""
    with _lock:
        j=_active.get(pid)
        if j and j["event_id"]==event_id:
            _finish(pid,j,"cancelled","Graph preparation cancelled")
            return True
    return False


def library_action(action,recipe,worker=None,deduplicate=False,workers=None):
    from server_data import preparation_recipe
    d,t,objective,seq=preparation_recipe(recipe)
    if action=="status":return {**status(t,objective,seq,force=True,deduplicate=deduplicate),"library_recipe":d}
    if action=="prepare":return start(worker,deduplicate,training=t,post_objective=objective,sequence_length=seq,library_recipe=d,workers=workers,force=True)
    if action=="cancel":return cancel(t,objective,seq,deduplicate=deduplicate)
    raise ValueError("Unknown library preparation action")


def library_variants(ref):
    """List persisted recipe metadata; exact status is rechecked when selected."""
    if not isinstance(ref,str) or not ref or len(ref)>1024:raise ValueError("Select a dataset reference")
    if not root().is_dir():return []
    rows=[]
    for path in root().glob("*/status.json"):
        if not re.fullmatch(r"[a-f0-9]{64}",path.parent.name) or path.is_symlink() or path.parent.is_symlink():continue
        try:
            r=json.loads(path.read_text());d=r.get("library_recipe")
            if not isinstance(d,dict) or d.get("ref")!=ref or r.get("id")!=path.parent.name:continue
            with _lock:
                if r.get("status") in ("queued","running") and r["id"] not in _active:r["status"]="interrupted"
            rows.append({k:r.get(k) for k in ("id","status","event_id","library_recipe","message","tokens","token_budget","token_budget_mode","underfilled","shard_counts","examples","curation","deduplicate","worker","workers","shards_done","shards_total")})
        except (OSError,ValueError,TypeError):continue
    return sorted(rows,key=lambda x:x["id"] or "")


def ready_hint(training):
    try:
        spec=_selected_spec(training)
        pid=prep.identity(spec)
        with _lock:
            if pid in _active:return False
        product=json.loads((directory(pid)/"result.json").read_text())
        import server_corpus
        return product.get("recipe_id")==pid and bool(product.get("shards")) and all(server_corpus.tile_ready(t) for t in prep.descriptors(product))
    except (OSError,ValueError,TypeError,KeyError):return False
