"""Portable, verified graph checkpoint lineage and child-run staging."""
import hashlib
import json
import shutil
from pathlib import Path

import config
import core
from corpus_store import hash_file


def data_identity(meta, folder, t, tok_hash):
    from server_training import shards_dir_path
    folder=Path(folder)
    prep=folder/"token-preparation.json"
    kind="prepared-tokens" if prep.is_file() else "local-shards" if shards_dir_path(t) else "raw-byte"
    result={"kind":kind,"corpus_sha256":meta.get("corpus_sha256"),
            "tokenizer_sha256":tok_hash}
    for key,name in (("token_preparation_sha256","token-preparation.json"),("dataset_manifest_sha256","dataset-manifest.json")):
        path=folder/name
        expected=meta.get(key)
        if path.is_file():
            actual=hashlib.sha256(path.read_bytes()).hexdigest()
            if actual!=expected:raise ValueError("Pinned "+name+" changed")
            result[key]=actual
        elif expected:raise ValueError("Pinned "+name+" is missing")
    if not result["corpus_sha256"]:raise ValueError("Run lacks a pinned corpus identity")
    return result


def _check_data(t,folder,identity):
    import server_training as training
    if identity["kind"]=="local-shards":
        raise ValueError("Local shard manifests do not verify shard contents; use a prepared token dataset for continuation")
    if not training.is_prepared_corpus(t):
        if training.corpus_sha256(t)!=identity["corpus_sha256"]:
            raise ValueError("The checkpoint's original corpus changed; restore it before continuing")
    if identity["kind"]=="prepared-tokens":
        product=training.token_preparation(t,folder)
        if not product or product.get("tokenizer_hash")!=identity["tokenizer_sha256"]:
            raise ValueError("The checkpoint's pinned token preparation/tokenizer is unavailable")
    if training.is_prepared_corpus(t):
        import corpus_tokens,architecture
        manifest=corpus_tokens.build_manifest(t,identity["tokenizer_sha256"],shard_index=0,
                                             shard_count=architecture.data_shard_count(t))
        raw=json.dumps({k:v for k,v in manifest.items() if k!="shard_index"},ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()
        if hashlib.sha256(raw).hexdigest()!=identity.get("dataset_manifest_sha256"):
            raise ValueError("The checkpoint's original prepared dataset manifest changed")


def inspect_source(model_ref):
    import server_graph_artifacts as artifacts
    import server_training as training
    if not isinstance(model_ref,str) or not model_ref.endswith(":trunk"):
        raise ValueError("Select an exact saved training checkpoint (run_id:trunk), not Safetensors")
    ref,folder,path,t,tok=artifacts.resolve(model_ref)
    manifest=training.load_run_meta(ref["run_id"])
    if t["experts"] or not isinstance(manifest.get("graph_run"),dict):
        raise ValueError("Select a committed dense graph training checkpoint")
    meta,_=core.inspect_checkpoint_file(path)
    core.verify_checkpoint_arch(meta,t)
    if not isinstance(meta,dict) or meta.get("run_id")!=ref["run_id"] or meta.get("kind")!="trunk":
        raise ValueError("Checkpoint does not identify this graph training run")
    g=core.graph_checkpoint_state(meta,manifest["graph_run"])
    identity=data_identity(manifest,folder,t,tok.sha256())
    if g["data_identity"]!=identity:
        raise ValueError("Checkpoint data identity does not match the saved run")
    _check_data(t,folder,identity)
    digest=hash_file(path)[0]
    artifacts.inspect_artifact(ref) # reject replacement during inspection
    return {"artifact":ref,"sha256":digest,"step":meta["step"],
            "training":t,"recipe":g["recipe"],"data_identity":identity,
            "dataset_ref":manifest["graph_run"]["dataset_ref"],
            "device_type":g["device_type"],"precision":g["precision"],"torch_version":g["torch_version"]}


def validate_recipe(source,t,ref,optimizer,scheduler):
    import copy
    previous=copy.deepcopy(source["training"]);candidate=copy.deepcopy(t)
    previous["hyperparameters"]["steps"]["trunk"]=candidate["hyperparameters"]["steps"]["trunk"]
    if previous!=candidate or source["dataset_ref"]!=ref:
        raise ValueError("Resume must use the checkpoint's exact architecture, tokenizer, dataset and training recipe; only additional steps may differ")
    if source["recipe"]!={"optimizer":optimizer,"scheduler":scheduler}:
        raise ValueError("Resume must use the checkpoint's exact optimizer and scheduler settings")


def stage_source(source,child):
    """Snapshot the parent checkpoint and verified tokenizer/preparation."""
    import server_graph_artifacts as artifacts
    import server_training as training
    ref,folder,path,t,tok=artifacts.inspect_artifact(source["artifact"])
    manifest=training.load_run_meta(ref["run_id"])
    identity=data_identity(manifest,folder,t,tok.sha256())
    if identity!=source["data_identity"]:raise ValueError("Parent data identity changed before dispatch")
    _check_data(t,folder,identity)
    child=Path(child)
    dst=child/"resume-source.pt"
    shutil.copyfile(path,dst)
    if hash_file(dst)[0]!=source["sha256"]:raise ValueError("Parent checkpoint changed before dispatch")
    artifacts.inspect_artifact(source["artifact"])
    for filename,key in (("token-preparation.json","token_preparation_sha256"),("tokenizer.json","tokenizer_sha256")):
        if (folder/filename).is_file():
            shutil.copyfile(folder/filename,child/filename)
            if filename=="token-preparation.json" and hash_file(child/filename)[0]!=identity.get(key):
                raise ValueError("Pinned token preparation changed before dispatch")
    if (child/"tokenizer.json").exists():
        import tokenizer
        if tokenizer.BPETokenizer.from_file(child/"tokenizer.json").sha256()!=identity["tokenizer_sha256"]:
            raise ValueError("Pinned tokenizer changed before dispatch")
