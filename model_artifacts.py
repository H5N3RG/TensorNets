"""ModelArtifact values for native graph operations.

References contain an explicit local run/variant and a revision, never a user
supplied filesystem path. The tokenizer is part of the artifact contract, not
an implicit setting from the currently selected training configuration.
"""
import json
import math
import shutil
import tempfile
import time
import uuid
import zipfile
from contextlib import contextmanager

import config
import inference
import server_state as state
import server_training as training
import tokenizer
from server_openai import artifact_revision, model_artifact


@contextmanager
def model_access():
    """Use the same exclusion lock as inference, import and model deletion."""
    with state.lock:
        if not state.settings["roles"]["coordinator"]:
            raise ValueError("Coordinator disabled")
        if (state.active or state.jobs or state.preparing_jobs or state.merge_running
                or (state.pipeline or {}).get("status")=="running"
                or not state.inference_lock.acquire(blocking=False)):
            raise ValueError("Wait for active jobs, merge or inference to finish")
    try:
        yield
    finally:
        state.inference_lock.release()


def resolve(model_ref):
    if not isinstance(model_ref,str) or model_ref.count(":")!=1:
        raise ValueError("Select an exact saved model (run_id:merged or run_id:trunk)")
    rid,variant=model_ref.split(":")
    if rid in ("tensornets","default") or variant not in ("merged","trunk"):
        raise ValueError("Select an exact local Safetensors model or checkpoint")
    folder=training.run_dir_for(rid)
    path=model_artifact(folder,variant)
    if folder.is_symlink() or path.is_symlink() or not path.is_file():
        raise ValueError("Model artifact is missing or not a regular local file")
    meta=training.load_run_meta(rid)
    t=meta["training"]
    if t["tokenizer"]["type"]=="bpe":
        tokpath=folder/"tokenizer.json"
        if tokpath.is_symlink() or not tokpath.is_file():
            raise ValueError("Model needs its original run-local tokenizer.json")
        tok=tokenizer.BPETokenizer.from_file(tokpath)
    else:
        tok=tokenizer.ByteTokenizer()
    digest=tok.sha256()
    if meta.get("tokenizer_sha256") and meta["tokenizer_sha256"]!=digest:
        raise ValueError("Saved tokenizer differs from the original run")
    if variant=="merged":
        from safetensors import safe_open
        with safe_open(str(path),framework="pt",device="cpu") as f:
            sm=f.metadata() or {}
            if sm.get("arch_hash")!=meta["arch_hash"] or sm.get("tokenizer_sha256")!=digest:
                raise ValueError("Safetensors architecture or tokenizer does not match the saved run")
    # Byte-tokenizer legacy checkpoints can be consumed; BPE must be pinned.
    elif t["tokenizer"]["type"]=="bpe" and not meta.get("tokenizer_sha256"):
        raise ValueError("Checkpoint is missing its original tokenizer hash")
    result={"model_ref":model_ref,"run_id":rid,"variant":variant,"filename":path.name,
            "format":"safetensors" if variant=="merged" else "checkpoint",
            "revision":artifact_revision(path),"arch_hash":meta["arch_hash"],
            "tokenizer_sha256":digest,"dense":not t["experts"],"vocab_size":tok.vocab_size,"bytes":path.stat().st_size}
    return result,folder,path,t,tok


def inspect_artifact(ref):
    current,*rest=resolve(ref["model_ref"])
    if current!=ref:
        raise ValueError("Model artifact changed since the graph selected it; reload or run again")
    return current,*rest


def validate_merge(a,b,weight):
    if type(weight) not in (int,float) or not math.isfinite(weight) or not 0<=weight<=1:
        raise ValueError("Merge weight_b must be between 0 and 1")
    if not a["dense"] or not b["dense"]:
        raise ValueError("Linear merge currently supports dense models only")
    if a["arch_hash"]!=b["arch_hash"]:
        raise ValueError("Models must have the same architecture and tensor layout")
    if a.get("tokenizer_sha256") and b.get("tokenizer_sha256") and a["tokenizer_sha256"]!=b["tokenizer_sha256"]:
        raise ValueError("Models must have the exact same tokenizer")
    if a.get("model_ref") and a.get("model_ref")==b.get("model_ref"):
        raise ValueError("Connect two different model artifacts")


def merge(a,b,weight,provenance):
    """Explicit linear weight interpolation, not a promise of model quality."""
    import torch
    import server_model_import
    with model_access():
        _,ar,_,at,tok=inspect_artifact(a)
        _,br,_,bt,_=inspect_artifact(b)
        validate_merge(a,b,weight)
        am=inference.load_variant(ar,a["variant"],training=at)[0]
        bm=inference.load_variant(br,b["variant"],training=bt)[0]
        av,bv=am.state_dict(),bm.state_dict()
        if av.keys()!=bv.keys():raise ValueError("Model tensor keys differ")
        merged={}
        for name,x in av.items():
            y=bv[name]
            if x.shape!=y.shape or x.dtype!=y.dtype:raise ValueError("Incompatible tensor: "+name)
            if x.is_floating_point():
                if not torch.isfinite(x).all() or not torch.isfinite(y).all():raise ValueError("Non-finite input tensor: "+name)
                v=torch.lerp(x,y,weight)
                if not torch.isfinite(v).all():raise ValueError("Non-finite merged tensor: "+name)
                merged[name]=v
            else:
                if not torch.equal(x,y):raise ValueError("Non-floating buffers differ: "+name)
                merged[name]=x
        am.load_state_dict(merged,strict=True)
        rid=time.strftime("%Y%m%dT%H%M%SZ",time.gmtime())+"-graphmerge-"+uuid.uuid4().hex[:12]
        child=training.run_dir_for(rid);stage=child.with_name("."+rid+".staging")
        try:
            stage.mkdir(parents=True,exist_ok=False)
            server_model_import.publish(stage,child,rid,am,at,tok,{
                "kind":"graph-linear-merge","sources":[a,b],"weight_b":weight,
                "graph":provenance})
        finally:
            if stage.exists():shutil.rmtree(stage)
        return resolve(rid+":merged")[0]


def validate_inference(p,vocab_size=None):
    prompt=p["prompt"]
    if not isinstance(prompt,str) or not prompt.strip() or len(prompt.encode("utf-8"))>32768:
        raise ValueError("Prompt must contain 1–32768 UTF-8 bytes")
    for k,lo,hi in (("max_tokens",1,2048),("top_k",0,max(256,vocab_size) if vocab_size is not None else 2000000),("seed",0,2**31-1)):
        if type(p[k]) is not int or not lo<=p[k]<=hi:raise ValueError(f"{k}: {lo}–{hi}")
    for k,lo,hi in (("temperature",0,2),("top_p",0.000001,1)):
        if type(p[k]) not in (int,float) or not math.isfinite(p[k]) or not lo<=p[k]<=hi:
            raise ValueError(f"{k}: {lo}–{hi}")


def generate(artifact,p):
    validate_inference(p,artifact.get("vocab_size"))
    with model_access():
        _,folder,_,t,tok=inspect_artifact(artifact)
        result=inference.generate(folder,artifact["variant"],p["prompt"],max_bytes=p["max_tokens"],
            temperature=p["temperature"],top_k=p["top_k"],top_p=p["top_p"],seed=p["seed"],
            max_limit=2048,training=t,tok=tok)
    return result


def bundle(artifact):
    """Make a portable model archive on disk; do not expose private run paths."""
    out=tempfile.TemporaryFile()
    try:
        with model_access():
            current,folder,path,t,tok=inspect_artifact(artifact)
            with zipfile.ZipFile(out,"w",compression=zipfile.ZIP_STORED,allowZip64=True) as z:
                z.write(path,path.name)
                if tok.type=="bpe":z.write(folder/"tokenizer.json","tokenizer.json")
                z.writestr("artifact.json",json.dumps({**current,"architecture":config.arch_spec(t)},indent=2))
        size=out.tell();out.seek(0)
        return out,size
    except BaseException:
        out.close();raise
