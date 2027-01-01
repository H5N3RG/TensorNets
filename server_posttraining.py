"""Independent posttraining configuration, shared worker scheduler and artifact registry."""
import copy
import hashlib
import json
import math
import os
import re
import secrets
import time
import zipfile
from pathlib import Path

from flask import request,send_file
from safetensors import safe_open

import config
import core
import corpus_builder
import corpus_store
import inference
import job_events
import server_auth
import server_state as state
import server_training as st
import server_preprocessing as sp
import preprocessing
import tokenizer
import architecture

PROTOCOL=13
PEFT_VERSION="0.22.0"
TARGETS=("q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj")
DEFAULTS={
    "base_model":"","dataset":"","objective":"sft","update":"full","worker":"",
    "sequence_length":0,"steps":100,"lr":0.0001,"batch_size":2,"grad_accum_steps":1,"warmup_steps":0,
    "min_lr_ratio":1.0,"weight_decay":0.01,"grad_clip":1.0,"seed":42,
    "token_budget":1_000_000,"token_budget_mode":"up_to","val_ratio":0.1,"eval_rounds":10,"eval_batch_size":2,
    "rank":8,"alpha":16,"dropout":0.0,"target_modules":["q_proj","v_proj"],
    "allow_partial":False,
}


def path():return Path(state.ROOT)/".tensornets"/"posttraining.json"


def validate(raw):
    if not isinstance(raw,dict) or set(raw)-set(DEFAULTS):raise ValueError("Invalid posttraining configuration fields")
    d={**copy.deepcopy(DEFAULTS),**raw}
    for k in ("base_model","dataset","worker"):
        if not isinstance(d[k],str) or len(d[k])>512:raise ValueError("Invalid "+k)
    for k,options in (("objective",("sft","continued")),("update",("full","lora"))):
        if d[k] not in options:raise ValueError("Invalid "+k)
    if d["token_budget_mode"] not in ("up_to","exact") or (d["objective"]=="sft" and d["token_budget_mode"]!="up_to"):
        raise ValueError("SFT requires an upper token budget; continued pretraining supports up_to or exact")
    for k,lo,hi in (
        ("sequence_length",0,32768),("steps",1,500_000),("batch_size",1,4096),("grad_accum_steps",1,1024),("warmup_steps",0,500_000),
        ("seed",0,2**31-1),("token_budget",1024,2**63-1),("eval_rounds",1,1000),("eval_batch_size",1,1024),
        ("rank",1,1024),("alpha",1,65536)):
        if type(d[k]) is not int or not lo<=d[k]<=hi:raise ValueError(f"{k}: {lo}–{hi}")
    for k,lo,hi in (("lr",1e-9,1.0),("min_lr_ratio",0,1.0),("weight_decay",0,10.0),("grad_clip",0,1000.0),("val_ratio",.01,.95),("dropout",0,.95)):
        v=d[k]
        if type(v) not in (int,float) or not math.isfinite(v) or not lo<=v<=hi:raise ValueError(f"{k}: {lo}–{hi}")
        d[k]=float(v)
    tm=d["target_modules"]
    if not isinstance(tm,list) or not tm or any(x not in TARGETS for x in tm):raise ValueError("Invalid LoRA target modules")
    d["target_modules"]=list(dict.fromkeys(tm))
    if type(d["allow_partial"]) is not bool:raise ValueError("allow_partial must be boolean")
    if 0<d["sequence_length"]<8:raise ValueError("Sequence length must be 0 (auto) or at least 8")
    if d["warmup_steps"]>d["steps"]:raise ValueError("Warmup cannot exceed steps")
    return d


def load():
    return validate(json.loads(path().read_text())) if path().is_file() else copy.deepcopy(DEFAULTS)


def save(patch):
    if not isinstance(patch,dict):raise ValueError("Posttraining patch must be a JSON object")
    with state.lock:
        if not state.settings["roles"]["coordinator"]:raise ValueError("Coordinator disabled")
        d=validate({**load(),**patch})
        corpus_builder.atomic_json(path(),d)
        return d


def base_run(ref):
    if not isinstance(ref,str) or not ref.endswith(":merged") or ref.count(":")!=1:
        raise ValueError("Select an exact saved dense Safetensors model (run-id:merged)")
    rid=ref.split(":")[0]
    if rid in ("legacy","tensornets"):raise ValueError("Select a saved, run-qualified base model")
    rdir=st.run_dir_for(rid)
    artifact=rdir/"merged.safetensors"
    if rdir.is_symlink() or artifact.is_symlink() or not artifact.is_file():raise ValueError("Base model is unavailable")
    meta=st.load_run_meta(rid)
    t=meta["training"]
    if t["experts"] or t["model"]["arch_type"] not in ("qwen3","modern","classic","custom"):
        raise ValueError("Posttraining currently supports dense models")
    with safe_open(str(artifact),framework="pt",device="cpu") as f:
        sm=f.metadata() or {}
    if sm.get("format")!=inference.FORMAT or sm.get("arch_hash")!=meta["arch_hash"] or json.loads(sm.get("expert_slots","null"))!=[]:
        raise ValueError("Base model architecture metadata does not match the saved run")
    tok=tokenizer.load_tokenizer(t,run_dir=rdir)
    # Byte-identity snapshots from older runs may lack a digest; BPE must match.
    if sm.get("tokenizer_sha256") and tok.sha256()!=sm["tokenizer_sha256"]:
        raise ValueError("Base tokenizer hash mismatch")
    if tok.type=="bpe" and not sm.get("tokenizer_sha256"):
        raise ValueError("Base BPE tokenizer is not pinned")
    return rid,rdir,artifact,t,tok


def training_for(d):
    rid,rdir,base,t,tok=base_run(d["base_model"])
    if d["update"]=="lora" and t["model"]["arch_type"]!="qwen3":
        raise ValueError("LoRA currently supports the reference Qwen3 backend")
    if d["objective"]=="sft" and (tok.type!="bpe" or tok.eos_id is None):
        raise ValueError("SFT needs a base BPE tokenizer with EOS")
    t=copy.deepcopy(t)
    t["tokenizer"]["path"]=str(rdir/"tokenizer.json") if tok.type=="bpe" else ""
    c=t["corpus"]
    c.update(token_budget=d["token_budget"],token_budget_mode=d["token_budget_mode"],shards_dir="",build_id="",tiles=[])
    if d["dataset"].startswith("prepared:"):
        import server_corpus
        jid=d["dataset"].split(":",1)[1]
        r=server_corpus.result(jid)
        if not r.get("tiles") or (not r.get("complete") and not d["allow_partial"]):
            raise ValueError("Select a complete acquisition or explicitly allow available partial data")
        c.update(source="prepared",build_id=jid,tiles=r["tiles"])
    else:
        import server_data
        p,kind,name=server_data.resolve_local(d["dataset"])
        if kind=="shards":raise ValueError("Select original data, not a pretraining-only token-shard directory")
        if d["objective"]=="continued" and name.lower().endswith(".jsonl") and p.suffix.lower()!=".jsonl":
            raise ValueError("Re-upload this historical JSONL dataset to preserve its format")
        c.update(source="path",path=str(p.resolve()))
    hp=t["hyperparameters"]
    hp["steps"]["trunk"]=d["steps"];hp["lr"]["trunk"]=d["lr"];hp["batch_size"]["trunk"]=d["batch_size"]
    for k in ("grad_accum_steps","warmup_steps","min_lr_ratio","weight_decay","grad_clip","seed","eval_rounds","eval_batch_size"):
        hp[k]=d[k]
    hp["train_val_split"]=1-d["val_ratio"]
    t=config.validate_training(t)
    return rid,rdir,base,t,tok


def sequence_length(t,d):
    seq=d["sequence_length"] or min(256,t["model"]["ctx_len"])
    if seq>t["model"]["ctx_len"]:raise ValueError("Sequence length exceeds base model context")
    return seq


def worker_error(name,t,d):
    node=state.nodes.get(name,{})
    role=state.settings["roles"]
    if not state.settings["workers"].get(name,{}).get("enabled") or time.time()-node.get("seen",0)>=15:
        return "Worker offline or disabled"
    if node.get("protocol",0)<PROTOCOL:return "Worker must update to protocol 13"
    if name==state.local_worker_name and (not role["worker"] or role["worker_target"]!="local" or state.inference_lock.locked()):
        return "Local worker is disabled or busy with inference"
    if name in state.active or name in state.jobs or state.merge_running or any(j.get("node")==name for j in state.preparing_jobs.values()):
        return "Worker is busy"
    import server_corpus
    if server_corpus.worker_busy(name):return "Worker is preparing data"
    if str(node.get("device","")).startswith("vulkan") or node.get("capabilities",{}).get("backend")=="vulkan":
        return "Posttraining has no verified Vulkan path; use CPU or CUDA"
    err=core.model_backends.worker_error(t,node)
    if err:return err
    if d["update"]=="lora" and node.get("capabilities",{}).get("peft_version")!=PEFT_VERSION:
        return "Worker needs PEFT "+PEFT_VERSION
    return None


def select_worker(t,d):
    names=[d["worker"]] if d["worker"] else sorted(state.settings["workers"])
    if d["worker"]=="local" and "local" not in state.settings["workers"]:names=[state.local_worker_name]
    reasons=[]
    for n in names:
        why=worker_error(n,t,d)
        if not why:return n
        reasons.append(f"{n}: {why}")
    raise ValueError("; ".join(reasons) or "No enabled online compatible worker")


def prep_status(d=None):
    d=d or load()
    try:
        _,_,_,t,_=training_for(d)
        return sp.status(t,d["objective"],sequence_length(t,d))
    except (ValueError,OSError) as ex:return {"status":"not_ready","message":str(ex)}


def prepare(d=None):
    d=d or load()
    _,_,_,t,_=training_for(d)
    worker=d["worker"] or None
    if worker=="local" and "local" not in state.settings["workers"]:worker=state.local_worker_name
    return sp.start(worker,False,training=t,post_objective=d["objective"],sequence_length=sequence_length(t,d))


def cancel():
    d=load();_,_,_,t,_=training_for(d)
    return sp.cancel(t,d["objective"],sequence_length(t,d))


def preflight(d=None):
    d=d or load()
    try:
        parent,_,_,t,tok=training_for(d)
        spec,_,_=sp.snapshot(t,d["objective"],sequence_length(t,d))
        product=sp.lookup(t,spec=spec)
        with state.lock:
            if not state.settings["roles"]["coordinator"]:raise ValueError("Coordinator disabled")
            worker=select_worker(t,d)
        return {"ready":True,"worker":worker,"base_run":parent,"parameters":core.count_parameters(t)["total"],"sequence_length":sequence_length(t,d),
                "recipe_id":product["recipe_id"],"tokenizer_sha256":tok.sha256(),"blockers":[]}
    except (ValueError,OSError,KeyError) as ex:return {"ready":False,"blockers":[str(ex)]}


def start(d=None, *, graph_recipe=None, graph_context=None, base_ref=None, expected_preparation=None):
    persisted=d is None
    d=load() if persisted else validate(d)
    parent,rdir,base,t,tok=training_for(d)
    spec,_,_=sp.snapshot(t,d["objective"],sequence_length(t,d))
    product=sp.lookup(t,spec=spec)
    if tok.sha256()!=product["tokenizer_hash"]:raise ValueError("Prepared tokenizer does not match base")
    if expected_preparation is not None and product["recipe_id"]!=expected_preparation:raise ValueError("Prepared data changed after the graph selected it")
    if base_ref is not None:
        import server_graph_artifacts
        server_graph_artifacts.inspect_artifact(base_ref)
    with state.lock:
        if not state.settings["roles"]["coordinator"]:raise ValueError("Coordinator disabled")
        if persisted and load()!=d:raise ValueError("Posttraining configuration changed; retry")
        worker=select_worker(t,d)
        if graph_recipe:
            import nodetorch_ops
            if state.nodes[worker].get("protocol",0)<nodetorch_ops.GRAPH_POSTTRAIN_PROTOCOL:raise ValueError("Graph posttraining requires worker protocol 16")
        rid=time.strftime("%Y%m%dT%H%M%SZ",time.gmtime())+"-pt-"+secrets.token_hex(4)
        child=st.run_dir_for(rid)
        child.mkdir(parents=True,exist_ok=False)
        key=secrets.token_hex(12)
        state.preparing_jobs[key]={"node":worker,"run_id":rid,"training":t,"type":"posttrain"}
    try:
        # Reserve the worker before IO, but never hold the coordinator lock
        # over copying/hashing large model artifacts.
        if base_ref is not None:
            # Hardlink creation/removal changes parent ctime and invalidates a
            # graph artifact revision even though its bytes are unchanged.
            import shutil
            shutil.copyfile(base,child/"posttrain-base.safetensors")
        else:
            try:
                os.link(base,child/"posttrain-base.safetensors")
            except OSError:
                import shutil
                shutil.copyfile(base,child/"posttrain-base.safetensors")
        base_sha,base_n=corpus_store.hash_file(child/"posttrain-base.safetensors")
        pinned=architecture.manifest_for_training(t)
        if tok.type=="bpe":tok.save(child/"tokenizer.json")
        # Child is self-contained and keeps the frozen original tokenizer.
        t["tokenizer"]["path"]=str(child/"tokenizer.json") if tok.type=="bpe" else ""
        corpus_builder.atomic_json(child/"architecture-manifest.json",pinned)
        manifest={k:v for k,v in product.items() if k!="tokenizer_json"}
        corpus_builder.atomic_json(child/"token-preparation.json",manifest)
        lineage={"base_run":parent,"base_sha256":base_sha,"objective":d["objective"],"update":d["update"],
                 "dataset":d["dataset"],"sequence_length":sequence_length(t,d),"template":"tns-role-lines-v1" if d["objective"]=="sft" else None,
                 "config":d}
        meta={"run_id":rid,"training":t,"arch_hash":config.arch_hash(t),"architecture_manifest_sha256":pinned["manifest_sha256"],
              "corpus_sha256":preprocessing.identity(spec),"created_at":time.strftime("%Y%m%dT%H%M%SZ",time.gmtime()),
              "tokenizer_sha256":tok.sha256(),"token_preparation_id":product["recipe_id"],
              "token_preparation_sha256":corpus_store.hash_file(child/"token-preparation.json")[0],"posttraining":lineage}
        if graph_context is not None:meta["graph_posttraining"]=graph_context
        if base_ref is not None:server_graph_artifacts.inspect_artifact(base_ref)
        corpus_builder.atomic_json(child/"run.json",meta)
        with state.lock:
            if (persisted and load()!=d) or not state.settings["roles"]["coordinator"]:raise ValueError("Configuration changed; retry")
            state.preparing_jobs.pop(key,None)
            if worker_error(worker,t,d):raise ValueError("Selected worker no longer idle and compatible")
            if graph_recipe and state.nodes[worker].get("protocol",0)<nodetorch_ops.GRAPH_POSTTRAIN_PROTOCOL:raise ValueError("Graph posttraining requires worker protocol 16")
            jid=f"j-{next(state._job_seq):06d}-{secrets.token_hex(6)}"
            eid=job_events.begin("training",type="posttrain",dense=True,run_id=rid,node=worker,job_id=jid,steps=d["steps"],objective=d["objective"],update=d["update"])
            state.jobs[worker]={"type":"posttrain","slot":None,"run_id":rid,"job_id":jid,"event_id":eid,"steps":d["steps"],
                "training":t,"arch_hash":meta["arch_hash"],"architecture_manifest":pinned,"token_preparation":manifest,
                "posttraining":lineage,"base":{"sha256":base_sha,"size_bytes":base_n},
                "precision":state.settings["hardware"].get("precision","auto"),
                "artifacts":{"base":f"/api/runs/{rid}/posttrain-base?event={eid}",
                             "tokenizer":f"/api/runs/{rid}/tokenizer","upload":f"/api/runs/{rid}/upload?name=posttrain",
                             "adapter":f"/api/runs/{rid}/upload?name=posttrain-adapter"}}
            if graph_recipe:state.jobs[worker]["graph_recipe"]=graph_recipe
        return {"run_id":rid,"event_id":eid,"job_id":jid,"node":worker,"type":"posttrain","base_run":parent}
    except BaseException:
        # Metadata-only failed attempts are still visible/deletable, don't leave
        # a large duplicated base snapshot if dispatch was never accepted.
        (child/"posttrain-base.safetensors").unlink(missing_ok=True)
        raise
    finally:
        with state.lock:state.preparing_jobs.pop(key,None)


def active_job(rid,eid):
    peer=request.headers.get("X-Peer-Id","")
    for name,j in state.active.items():
        if j.get("type")=="posttrain" and j.get("run_id")==rid and j.get("event_id")==eid:
            if peer and state.settings["workers"].get(name,{}).get("peer_id")!=peer:
                break
            return j
    raise ValueError("No matching active posttraining execution")


def base_artifact(rid):
    with state.lock:
        active_job(rid,request.args.get("event"))
        p=st.run_dir_for(rid)/"posttrain-base.safetensors"
        if not p.is_file():raise ValueError("Pinned base missing")
        return send_file(p,mimetype="application/octet-stream",conditional=False)


def upload(rid,name):
    import server_uploads
    from safetensors.torch import load as load_tensor_bytes
    eid=request.headers.get("X-TNS-Event-Id")
    with state.lock:
        job=copy.deepcopy(active_job(rid,eid))
    rdir=st.run_dir_for(rid)
    limit=server_uploads.checkpoint_limit()
    try:
        with server_uploads.receive_to_temp(rdir,name,limit) as rec:
            tmp=rec["path"]
            if name=="posttrain-adapter":
                if job["posttraining"]["update"]!="lora":raise ValueError("Not a LoRA job")
                with zipfile.ZipFile(tmp) as z:
                    if sorted(z.namelist())!=["adapter_config.json","adapter_model.safetensors","tns_base.json"]:
                        raise ValueError("Invalid adapter package")
                    if sum(x.file_size for x in z.infolist())>min(limit,512*1024**2):raise ValueError("Adapter package too large")
                    info=json.loads(z.read("tns_base.json"))
                    if info!={"base_run":job["posttraining"]["base_run"],"base_sha256":job["base"]["sha256"],
                              "tokenizer_sha256":job["token_preparation"]["tokenizer_hash"],"arch_hash":job["arch_hash"]}:
                        raise ValueError("Adapter base identity mismatch")
                    cfg=json.loads(z.read("adapter_config.json"))
                    if cfg.get("peft_type")!="LORA" or cfg.get("r")!=job["posttraining"]["config"]["rank"]:raise ValueError("Adapter configuration mismatch")
                    weights=load_tensor_bytes(z.read("adapter_model.safetensors"))
                    import torch
                    if not weights or any(not torch.isfinite(v).all() for v in weights.values()):raise ValueError("Invalid adapter weights")
                with state.lock:
                    j=active_job(rid,eid)
                    if j.get("checkpoint_committed"):raise ValueError("Output already committed")
                    os.replace(tmp,rdir/"adapter.zip")
                return {"ok":True},200
            if name!="posttrain":raise ValueError("Invalid posttraining upload")
            imported,_,_,_,_,sm=inference.load_merged_with_meta(tmp,expected_training=job["training"])
            import torch
            if not all(torch.isfinite(w).all() for w in imported.parameters()):raise ValueError("Non-finite posttraining weights")
            del imported
            if sm.get("run_id")!=rid or sm.get("tokenizer_sha256")!=job["token_preparation"]["tokenizer_hash"]:
                raise ValueError("Posttraining output identity mismatch")
            results=json.loads(sm.get("posttraining","{}"))
            if results.get("base_sha256")!=job["base"]["sha256"] or results.get("objective")!=job["posttraining"]["objective"]:
                raise ValueError("Posttraining provenance mismatch")
            before,after=results.get("before_loss"),results.get("after_loss")
            if any(type(x) not in (int,float) or not math.isfinite(x) or x<0 for x in (before,after)):
                raise ValueError("Missing or invalid held-out evaluation")
            with state.lock:
                j=active_job(rid,eid)
                if job["posttraining"]["update"]=="lora" and not (rdir/"adapter.zip").is_file():raise ValueError("Adapter not committed")
                if j.get("checkpoint_committed"):return {"ok":True},200
                corpus_builder.atomic_json(rdir/"eval.json",{"run_id":rid,"val_losses":{"merged":after},"before_loss":before,
                    "perplexities":{"merged":math.exp(min(after,700))},"objective":job["posttraining"]["objective"],
                    "summary":"Matched held-out posttraining evaluation before and after update"})
                os.replace(tmp,rdir/"merged.safetensors")
                j["checkpoint_committed"]=True
                (rdir/"posttrain-base.safetensors").unlink(missing_ok=True)
            return {"ok":True},200
    except server_uploads.UploadError as ex:return ex.body(),ex.code


def available_bases():
    result=[]
    for row in st.list_runs():
        rid=row["run_id"]
        if rid=="legacy":continue
        try:
            t=st.load_run_meta(rid)["training"]
            if not t["experts"] and (st.run_dir_for(rid)/"merged.safetensors").is_file():
                result.append({"id":rid+":merged","architecture":t["model"]["arch_type"],"parameters":core.count_parameters(t)["total"]})
        except (ValueError,OSError,KeyError):continue
    return result


def api():
    err=server_auth._require_api_token()
    if err:return err
    if not state.settings["roles"]["coordinator"]:return server_auth.json_response({"error":"Coordinator disabled"},code=409)
    try:
        if request.method=="GET":
            d=load()
            return server_auth.json_response({"config":d,"preparation":prep_status(d),"base_models":available_bases()})
        data=request.get_json(force=True)
        action=data.get("action")
        if action=="config":out=save(data.get("patch",{}))
        elif action=="prepare":out=prepare()
        elif action=="cancel":out=cancel()
        elif action=="preflight":out=preflight()
        elif action=="start":out=start()
        else:raise ValueError("Unknown posttraining action")
        return server_auth.json_response(out)
    except (ValueError,TypeError,KeyError,OSError) as ex:return server_auth.json_response({"error":str(ex)},code=400)
