"""Explicit, local model import. Treat configs and safetensors as data, never remote code."""
import copy
import hashlib
import json
import re
import secrets
import shutil
import threading
import time
from pathlib import Path

from flask import request,send_file
from safetensors import safe_open
import torch

import architecture
import config
import core
import corpus_builder
import corpus_store
import inference
import job_events
import server_auth
import server_state as state
import server_training as st
import tokenizer

_FOLDER=re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,100}")


def root():return Path(state.ROOT)/"model_imports"


def resolve(name):
    if not isinstance(name,str) or not _FOLDER.fullmatch(name) or name in (".",".."):
        raise ValueError("Select an exact folder under model_imports/")
    p=root()/name
    if root().is_symlink() or p.is_symlink() or not p.is_dir():
        raise ValueError("Import folder not found or is a symlink")
    return p


def regular(parent,name):
    if not isinstance(name,str) or Path(name).name!=name or name.startswith(".") or "\\" in name:
        raise ValueError("Invalid local model filename")
    p=parent/name
    if p.is_symlink() or not p.is_file():raise ValueError("Missing or nonregular model file: "+name)
    return p


def small_json(path):
    if path.stat().st_size>64*1024**2:raise ValueError("Model metadata too large")
    return json.loads(path.read_text(encoding="utf-8"))


def folders():
    output=[]
    if root().is_dir() and not root().is_symlink():
        for p in sorted(root().iterdir()):
            if not _FOLDER.fullmatch(p.name) or p.is_symlink() or not p.is_dir():continue
            entries=[f.name for f in p.iterdir() if f.is_file() and not f.is_symlink()]
            weights=[x for x in entries if x.endswith(".safetensors")]
            if weights:
                output.append({"folder":p.name,"format":"hf-qwen3" if "config.json" in entries else "tns-safetensors",
                               "files":len(weights),"tokenizer":"tokenizer.json" in entries})
    return {"directory":"model_imports/","folders":output}


def load_hf(folder):
    cfg=small_json(regular(folder,"config.json"))
    if not isinstance(cfg,dict) or cfg.get("model_type")!="qwen3":
        raise ValueError("External Hugging Face import currently supports text-only Qwen3")
    if cfg.get("quantization_config") or cfg.get("use_sliding_window") or cfg.get("attention_bias") or cfg.get("mlp_bias") or cfg.get("hidden_act","silu")!="silu":
        raise ValueError("Quantized, sliding-window, biased or non-SiLU Qwen3 variants are not supported")
    rp=cfg.get("rope_parameters") or cfg.get("rope_scaling") or {}
    if not isinstance(rp,dict) or rp.get("rope_type",rp.get("type","default"))!="default" or set(rp)-{"rope_type","type","rope_theta"}:
        raise ValueError("Non-default RoPE scaling is not supported")
    d,h,kv,l,v,inter=[cfg.get(k) for k in ("hidden_size","num_attention_heads","num_key_value_heads","num_hidden_layers","vocab_size","intermediate_size")]
    if any(type(x) is not int or x<=0 for x in (d,h,kv,l,v,inter)):raise ValueError("Incomplete Qwen3 dimensions")
    maxctx=cfg.get("max_position_embeddings",32768)
    if type(maxctx) is not int or maxctx<8:raise ValueError("Invalid Qwen3 context")
    jsonpath=regular(folder,"tokenizer.json")
    if small_json(jsonpath).get("model",{}).get("type")!="BPE":raise ValueError("Import requires a BPE tokenizer")
    tok=tokenizer.BPETokenizer.from_file(jsonpath)
    vocab=tok._tok.get_vocab()
    if sorted(vocab.values())!=list(range(tok.vocab_size)) or tok.vocab_size>v:
        raise ValueError("Tokenizer vocabulary does not fit the model")
    eos=cfg.get("eos_token_id")
    if eos is not None and eos!=tok.eos_id:raise ValueError("Unsupported external EOS convention")
    t=config.operator_default_training()
    t["model"].update(arch_type="qwen3",d_model=d,n_heads=h,n_kv_heads=kv,n_layers=l,
        vocab_size=v,ctx_len=min(maxctx,32768),ffn_mult=max(1,min(16,inter//d)),
        qwen3={"head_dim":cfg.get("head_dim",d//h),"intermediate_size":inter,
               "rope_theta":rp.get("rope_theta",cfg.get("rope_theta",1_000_000.0)),
               "rms_norm_eps":cfg.get("rms_norm_eps",1e-6),"tie_word_embeddings":cfg.get("tie_word_embeddings",False)})
    t["tokenizer"].update(type="bpe",vocab_size=v,path="")
    t=config.validate_training(t)
    mdl=core.ModelFactory(t).create("trunk")
    index=folder/"model.safetensors.index.json"
    if index.exists():
        mapping=small_json(regular(folder,index.name)).get("weight_map")
        if not isinstance(mapping,dict) or not mapping:raise ValueError("Invalid Safetensors shard index")
        names=sorted(set(mapping.values()))
        if any(not isinstance(n,str) or not n.endswith(".safetensors") for n in names):raise ValueError("Invalid shard filename")
    else:
        names=["model.safetensors"];mapping=None
    weights={};digests={}
    for name in names:
        p=regular(folder,name)
        digests[name]=corpus_store.hash_file(p)[0]
        with safe_open(str(p),framework="pt",device="cpu") as f:
            for k in f.keys():
                if k in weights or (mapping is not None and mapping.get(k)!=name):raise ValueError("Weight shard index mismatch")
                w=f.get_tensor(k)
                if not w.is_floating_point() or not torch.isfinite(w).all():raise ValueError("Invalid or quantized input tensor")
                weights[k]=w
    if mapping is not None and set(weights)!=set(mapping):raise ValueError("Missing indexed weights")
    if t["model"]["qwen3"]["tie_word_embeddings"]:
        a=weights.get("model.embed_tokens.weight");b=weights.get("lm_head.weight")
        if a is None and b is not None:weights["model.embed_tokens.weight"]=b
        elif b is None and a is not None:weights["lm_head.weight"]=a
        elif a is None or not torch.equal(a,b):raise ValueError("Tied embedding weights differ")
    mdl.model.load_state_dict(weights,strict=True)
    return mdl,t,tok,digests


def load_tns(folder):
    files=[f for f in folder.iterdir() if f.name.endswith(".safetensors") and not f.is_symlink() and f.is_file()]
    if len(files)!=1:raise ValueError("Place one TensorNets Safetensors export in the folder")
    p=files[0]
    m,experts,router,slots,t,sm=inference.load_merged_with_meta(p)
    if experts or router or slots or t["experts"]:raise ValueError("Posttraining import currently supports dense TensorNets models")
    tok=tokenizer.ByteTokenizer() if t["tokenizer"]["type"]=="byte" else tokenizer.BPETokenizer.from_file(regular(folder,"tokenizer.json"))
    if t["tokenizer"]["type"]=="bpe" and (not sm.get("tokenizer_sha256") or sm["tokenizer_sha256"]!=tok.sha256()):
        raise ValueError("Original tokenizer hash mismatch")
    if not all(torch.isfinite(w).all() for w in m.parameters()):raise ValueError("Non-finite imported weights")
    return m,t,tok,{p.name:corpus_store.hash_file(p)[0]}


def publish(stage,child,rid,m,t,tok,provenance):
    if tok.type=="bpe":tok.save(stage/"tokenizer.json")
    t=copy.deepcopy(t)
    t["tokenizer"]["path"]=str(child/"tokenizer.json") if tok.type=="bpe" else ""
    pin=architecture.manifest_for_training(t)
    corpus_builder.atomic_json(stage/"architecture-manifest.json",pin)
    info={"run_id":rid,"training":t,"arch_hash":config.arch_hash(t),"architecture_manifest_sha256":pin["manifest_sha256"],
          "tokenizer_sha256":tok.sha256(),"created_at":time.strftime("%Y%m%dT%H%M%SZ",time.gmtime()),
          "imported":provenance,"corpus_sha256":""}
    corpus_builder.atomic_json(stage/"run.json",info)
    inference.export_merged(stage/"merged.safetensors",m,[],[],None,training=t,run_id=rid,tokenizer_sha256=tok.sha256())
    if child.exists():raise ValueError("Import target already exists")
    stage.rename(child)


def import_job(name,rid,eid):
    child=st.run_dir_for(rid);stage=child.with_name("."+rid+".staging")
    try:
        folder=resolve(name)
        stage.mkdir(parents=True,exist_ok=False)
        if (folder/"config.json").exists():m,t,tok,digests=load_hf(folder)
        else:m,t,tok,digests=load_tns(folder)
        publish(stage,child,rid,m,t,tok,{"folder":name,"source_digests":digests})
        job_events.finish(eid,"completed",run_id=rid,message="External model imported as a new immutable run")
    except Exception as ex:
        job_events.finish(eid,"failed",run_id=rid,message=str(ex)[:500])
    finally:
        if stage.exists():shutil.rmtree(stage)
        state.inference_lock.release()


def _launch(target,arg,kind,*,background=True):
    with state.lock:
        if not state.settings["roles"]["coordinator"]:raise ValueError("Coordinator disabled")
        if state.active or state.jobs or state.preparing_jobs or state.merge_running or not state.inference_lock.acquire(blocking=False):
            raise ValueError("Wait for running training/inference to finish")
        rid=time.strftime("%Y%m%dT%H%M%SZ",time.gmtime())+"-"+kind+"-"+secrets.token_hex(4)
        try:
            eid=job_events.begin("model_import",run_id=rid,type=kind,node="Coordinator")
            if background:threading.Thread(target=target,args=(arg,rid,eid),daemon=True).start()
        except BaseException:
            state.inference_lock.release();raise
    if not background:target(arg,rid,eid)
    return {"run_id":rid,"event_id":eid,"type":kind,"model":rid+":merged"}


def start(name):
    resolve(name)
    return _launch(import_job,name,"import")


def adapter_path(rid):
    if not isinstance(rid,str) or rid.startswith(".") or rid in ("legacy","tensornets"):raise ValueError("Select an exact adapter run")
    d=st.run_dir_for(rid)
    p=d/"adapter.zip"
    if d.is_symlink() or p.is_symlink() or not p.is_file():raise ValueError("Adapter is unavailable")
    return p


def adapters():
    out=[]
    from server_openai import artifact_revision
    for row in st.list_runs():
        rid=row["run_id"]
        try:
            p=adapter_path(rid)
            lineage=st.load_run_meta(rid).get("posttraining")
            if not lineage or lineage.get("update")!="lora":continue
            base=lineage["base_run"]
            out.append({"run_id":rid,"base_run":base,"revision":artifact_revision(p),"bytes":p.stat().st_size,
                        "merged_available":(p.parent/"merged.safetensors").is_file(),
                        "asset":{"filename":"adapter.zip","format":"adapter","family":"causal_lm","origin":"trained"},
                        "base_available":(st.run_dir_for(base)/"merged.safetensors").is_file()})
        except (ValueError,OSError,KeyError):continue
    return {"adapters":out}


def compose_job(adapter_run,rid,eid):
    import zipfile
    import tempfile
    from peft import PeftModel
    import server_posttraining as post
    child=st.run_dir_for(rid);stage=child.with_name("."+rid+".staging")
    try:
        expected_revision=None
        if isinstance(adapter_run,dict):
            expected_revision=adapter_run["revision"];adapter_run=adapter_run["run_id"]
        p=adapter_path(adapter_run)
        if expected_revision is not None:
            from server_openai import artifact_revision
            if artifact_revision(p)!=expected_revision:raise ValueError("LoRA adapter changed after graph selection")
        lineage=st.load_run_meta(adapter_run)["posttraining"]
        if lineage["update"]!="lora":raise ValueError("Not a saved LoRA adapter")
        parent,_,artifact,t,tok=post.base_run(lineage["base_run"]+":merged")
        expected={"base_run":parent,"base_sha256":corpus_store.hash_file(artifact)[0],"tokenizer_sha256":tok.sha256(),"arch_hash":config.arch_hash(t)}
        stage.mkdir(parents=True,exist_ok=False)
        with tempfile.TemporaryDirectory(dir=state.ROOT) as folder:
            folder=Path(folder)
            with zipfile.ZipFile(p) as z:
                if sorted(z.namelist())!=["adapter_config.json","adapter_model.safetensors","tns_base.json"]:
                    raise ValueError("Invalid saved adapter archive")
                if sum(x.file_size for x in z.infolist())>512*1024**2:raise ValueError("Adapter package too large")
                if json.loads(z.read("tns_base.json"))!=expected:raise ValueError("Adapter requires its exact original base and tokenizer")
                for name in ("adapter_config.json","adapter_model.safetensors"):
                    (folder/name).write_bytes(z.read(name))
            m,_,_,_,_,_=inference.load_merged_with_meta(artifact,expected_training=t)
            m.model=PeftModel.from_pretrained(m.model,str(folder),is_trainable=False,local_files_only=True).merge_and_unload(safe_merge=True)
        if expected_revision is not None and artifact_revision(p)!=expected_revision:raise ValueError("LoRA adapter changed during composition")
        if not all(torch.isfinite(w).all() for w in m.parameters()):raise ValueError("Invalid composed weights")
        publish(stage,child,rid,m,t,tok,{"kind":"lora-compose","base_run":parent,"adapter_run":adapter_run,
            "base_sha256":expected["base_sha256"],"adapter_sha256":corpus_store.hash_file(p)[0]})
        job_events.finish(eid,"completed",run_id=rid,message="Adapter composed into a new merged model")
    except Exception as ex:
        job_events.finish(eid,"failed",run_id=rid,message=str(ex)[:500])
    finally:
        if stage.exists():shutil.rmtree(stage)
        state.inference_lock.release()


def compose(rid,*,expected_revision=None,background=True):
    adapter_path(rid)
    arg=rid if expected_revision is None else {"run_id":rid,"revision":expected_revision}
    return _launch(compose_job,arg,"compose",background=background)


def adapter_api():
    err=server_auth._require_api_token()
    if err:return err
    if not state.settings["roles"]["coordinator"]:return server_auth.json_response({"error":"Coordinator disabled"},code=409)
    try:
        if request.method=="GET":
            rid=request.args.get("run_id")
            if rid:return send_file(adapter_path(rid),as_attachment=True,download_name=rid+"-lora.zip",mimetype="application/zip",max_age=0)
            return server_auth.json_response(adapters())
        d=request.get_json(force=True);rid=d.get("run_id")
        if request.method=="POST":return server_auth.json_response(compose(rid))
        # Deleting adapter alone retains its already merged model.
        from server_openai import artifact_revision
        with state.lock:
            if state.inference_lock.locked() or any(j.get("run_id")==rid for j in [*state.active.values(),*state.jobs.values(),*state.preparing_jobs.values()]):
                raise ValueError("Adapter is currently in use")
            p=adapter_path(rid)
            if artifact_revision(p)!=d.get("revision"):raise ValueError("Adapter changed; refresh")
            p.unlink()
        return server_auth.json_response({"deleted":rid,"merged_model_retained":True})
    except (ValueError,OSError,KeyError,TypeError) as ex:return server_auth.json_response({"error":str(ex)},code=400)


def api():
    err=server_auth._require_api_token()
    if err:return err
    if not state.settings["roles"]["coordinator"]:return server_auth.json_response({"error":"Coordinator disabled"},code=409)
    try:
        result=folders() if request.method=="GET" else start(request.get_json(force=True).get("folder"))
        return server_auth.json_response(result)
    except (ValueError,OSError,TypeError,KeyError) as ex:return server_auth.json_response({"error":str(ex)},code=400)
