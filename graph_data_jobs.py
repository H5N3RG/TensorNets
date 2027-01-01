"""Explicit graph-side data operations using the existing dataset library/jobs.

The planner describes late-bound raw/prepared artifacts; execution resolves
their actual immutable identities before successors dispatch. No trainer
creates a tokenizer or a prepared dataset.
"""
import copy
import hashlib
import json
import time

import corpus_builder
import corpus_store
import preprocessing
import server_corpus
import server_data
import server_preprocessing
import server_sources
import server_state as state
import server_training
import tokenizer
from tensornets.network import worker_pool
from data_recipe import PRETRAINING_DEFAULTS


def _pool(inputs,protocol):
    with state.lock:
        requested=worker_pool.configured_names(inputs.get("pool",{}).get("workers",[]),local_name=state.local_worker_name)
        for name in requested:
            if not state.settings["workers"].get(name,{}).get("enabled"):
                raise ValueError(f"Worker is not registered and enabled: {name}")
        eligible=[n for n,p in state.settings["workers"].items()
                  if p.get("enabled") and state.nodes.get(n,{}).get("protocol",0)>=protocol
                  and time.time()-state.nodes.get(n,{}).get("seen",0)<30]
        selected=worker_pool.select_names(requested,eligible)
        if not selected:raise ValueError(f"No online enabled worker in pool with protocol {protocol}")
    return requested,selected


def _placement(requested,eligible,mode):
    return {"worker":", ".join(eligible),"execution_context":{"strategy":mode,"workers":requested}}


def plan_acquire(ctx,key,inputs):
    p=ctx["nodes"][key]["params"]
    if type(p["unlimited"]) is not bool or type(p["allow_partial"]) is not bool:
        raise ValueError("Acquisition switches must be boolean")
    requested,eligible=_pool(inputs,corpus_store.ORIGINAL_PROTOCOL)
    if p["resume_id"]:
        old=server_corpus.status(p["resume_id"])
        if old["status"] not in ("failed","interrupted","cancelled","underfilled"):
            raise ValueError("Only interrupted or stopped acquisitions can resume")
        folder=server_corpus.job_dir(p["resume_id"])
        pinned=server_corpus._read(folder/"spec.json")
        if pinned.get("text_mode")!=corpus_builder.ORIGINAL_MODE:
            raise ValueError("An older repacked acquisition cannot resume")
        if old["status"]=="underfilled" and (folder/"plan.json").is_file():
            tasks=server_corpus._read(folder/"plan.json").get("tasks",[])
            if all(task["state"]=="complete" for task in tasks):
                raise ValueError("Pinned file plan exhausted; start a new acquisition")
        pinned_names=worker_pool.configured_names(pinned.get("workers") or ([pinned["worker"]] if pinned.get("worker") else []),local_name=state.local_worker_name)
        if pinned_names!=requested:
            raise ValueError("Resume must use the exact worker selection pinned by the acquisition")
        spec=None
    else:
        if not p["source_id"]:raise ValueError("Select a saved dataset source")
        if type(p["download_bytes"]) is not int or p["download_bytes"]<0:
            raise ValueError("Download byte budget must be a nonnegative integer (0=automatic)")
        opts={"workers":requested,"target_bytes":None if p["unlimited"] else p["target_bytes"]}
        if p["unlimited"]:opts["max_download_bytes"]=None
        elif p["download_bytes"]:opts["max_download_bytes"]=p["download_bytes"]
        spec=corpus_builder.validate_spec(server_sources.snapshot(p["source_id"],opts))
    with server_corpus._lock:
        if server_corpus._active:raise ValueError("Wait for the current acquisition to finish")
    return {"outputs":{"dataset":{"type":"RawDataset","pending":True,"ref":"","allow_partial":p["allow_partial"],"producer":key}},"acquisition_spec":spec,"resume_id":p["resume_id"],
            "allow_partial":p["allow_partial"],"placement":_placement(requested,eligible,"manifest-pool")}


def raw_dataset(ref,allow_partial=False,*,producer=None):
    """Pin the exact original manifest or local content identity."""
    if not isinstance(ref,str) or not ref or ref=="current":
        raise ValueError("Select an exact Dataset Library entry")
    if type(allow_partial) is not bool:raise ValueError("allow_partial must be boolean")
    if ref.startswith("prepared:"):
        report=server_corpus.result(ref.split(":",1)[1])
        if not report.get("tiles") or (not report.get("complete") and not allow_partial):
            raise ValueError("Dataset is incomplete; choose an explicitly allowed partial acquisition")
        tiles=corpus_store.validate_tiles(report["tiles"])
        if not all(server_corpus.tile_ready(t) for t in tiles):
            raise ValueError("Original source files are unavailable; reconnect their owner")
        # Artifact references carry a digest, not a second copy of a potentially
        # huge publisher manifest in every graph receipt / UI refresh.
        digest=hashlib.sha256(json.dumps(tiles,sort_keys=True,separators=(",",":")).encode()).hexdigest()
        identity={"kind":"acquired","manifest_sha256":digest,"files":len(tiles),
                  "size_bytes":sum(tile["size_bytes"] for tile in tiles)}
    else:
        path,kind,_=server_data.resolve_local(ref)
        if kind=="shards":
            # Legacy local token-shard paths remain loadable via the old
            # compatibility tokenizer only; cannot be re-tokenized as text.
            from dataset import MANIFEST_NAME
            manifest=path/MANIFEST_NAME
            if not manifest.is_file():raise ValueError("Local token-shard manifest is missing")
            digest,_=corpus_store.hash_file(manifest)
            identity={"kind":"legacy-shards","sha256":digest}
        else:
            stat=path.stat()
            digest,size=server_preprocessing._file_identity(str(path),(stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns))
            if not size:raise ValueError("Empty original dataset")
            identity={"kind":"local","sha256":digest,"size_bytes":size}
    return {"type":"RawDataset","pending":False,"ref":ref,"allow_partial":allow_partial,
            "identity":identity,"producer":producer}


def inspect_raw(value):
    if value.get("type")!="RawDataset" or value.get("pending"):
        raise ValueError("Raw dataset has not been materialized")
    actual=raw_dataset(value["ref"],value["allow_partial"],producer=value.get("producer"))
    if value!=actual:raise ValueError("Original dataset changed after selection")
    return actual


def plan_library(ctx,key,inputs):
    return plan_library_request(key,ctx["nodes"][key]["params"])


def plan_library_request(key,p):
    return {"outputs":{"dataset":raw_dataset(p["ref"],p["allow_partial"],producer=key)}}


def run_library(ex,key,inputs):
    return run_library_request(ex.plan["plans"][key])


def run_library_request(plan):
    return {"dataset":inspect_raw(plan["outputs"]["dataset"])}


def recipe_for_raw(raw,p):
    return {"ref":raw["ref"],"allow_partial":raw["allow_partial"],"objective":"pretraining",
            **{k:p[k] for k in PRETRAINING_DEFAULTS}}


def token_outputs(artifact):
    # The same immutable artifact reference flows through both typed ports.
    # No independently configurable tokenizer survives.
    return {"tokens":artifact,"tokenizer":{**artifact,"type":"Tokenizer"}}


def _read_result(pid):
    folder=server_preprocessing.directory(pid);path=folder/"result.json"
    if folder.is_symlink() or path.is_symlink() or not path.is_file():
        raise ValueError("Prepared dataset is missing")
    raw=path.read_bytes()
    return json.loads(raw),hashlib.sha256(raw).hexdigest()


def prepared_artifact(pid,expected_hash="",*,producer=None):
    """Resolve and verify a single immutable prepared product from the library."""
    if not isinstance(pid,str) or not pid:raise ValueError("Select a prepared dataset from the library")
    folder=server_preprocessing.directory(pid)
    status_path=folder/"status.json"
    if folder.is_symlink() or status_path.is_symlink():raise ValueError("Invalid preparation library entry")
    status=json.loads(status_path.read_text())
    recipe=status.get("library_recipe")
    if status.get("status")!="complete" or status.get("id")!=pid or not isinstance(recipe,dict) or recipe.get("objective","pretraining")!="pretraining":
        raise ValueError("Choose a completed pretraining preparation with its exact library recipe")
    d,t,objective,seq=server_data.preparation_recipe(recipe)
    spec,_,_=server_preprocessing.snapshot(t,deduplicate=bool(status.get("deduplicate",False)))
    # Older recipes without a persisted spec fail safely on mismatch rather
    # than being silently re-interpreted under the new token-budget contract.
    spec_path=folder/"spec.json"
    if spec_path.is_file():
        if spec_path.is_symlink():raise ValueError("Invalid prepared dataset specification")
        pinned=json.loads(spec_path.read_text())
        if pinned!=spec:raise ValueError("Preparation recipe/source changed; re-prepare the dataset")
    if preprocessing.identity(spec)!=pid:raise ValueError("Preparation recipe/source changed; re-prepare the dataset")
    result,digest=_read_result(pid)
    if expected_hash and digest!=expected_hash:raise ValueError("Prepared dataset result changed; select its exact new identity")
    product=server_preprocessing.lookup(t,spec=spec)
    if product!=result:raise ValueError("Prepared artifact changed during verification")
    tok=tokenizer.ByteTokenizer() if d["tokenizer_type"]=="byte" else tokenizer.BPETokenizer.from_json(product["tokenizer_json"])
    counts=[{split:row[split]["size_bytes"]//4 for split in ("train","val")} for row in product["shards"]]
    return {"type":"PreparedDataset","pending":False,"producer":producer,"recipe":d,
            "preparation_id":pid,"preparation_sha256":digest,"tokenizer_hash":tok.sha256(),
            "actual_vocab_size":tok.vocab_size,"shard_count":len(counts),
            "tokens":sum(sum(row.values()) for row in counts),"counts":counts}


def inspect_prepared(value):
    if value.get("type")!="PreparedDataset" or value.get("pending"):
        raise ValueError("Prepared dataset has not been materialized")
    actual=prepared_artifact(value["preparation_id"],value["preparation_sha256"],producer=value.get("producer"))
    if actual!=value:raise ValueError("Prepared artifact changed after selection")
    return actual


def product_for_artifact(value):
    actual=inspect_prepared(value)
    product,digest=_read_result(actual["preparation_id"])
    if digest!=actual["preparation_sha256"]:raise ValueError("Prepared result changed before dispatch")
    return product


def plan_prepared_library(ctx,key,inputs):
    return plan_prepared_library_request(key,ctx["nodes"][key]["params"])


def plan_prepared_library_request(key,p):
    return {"outputs":token_outputs(prepared_artifact(p["preparation_id"],p["preparation_sha256"],producer=key))}


def run_prepared_library(ex,key,inputs):
    return run_prepared_library_request(ex.plan["plans"][key])


def run_prepared_library_request(plan):
    return token_outputs(inspect_prepared(plan["outputs"]["tokens"]))


def plan_prepare(ctx,key,inputs):
    return plan_prepare_request(key,inputs,ctx["nodes"][key]["params"])

def plan_prepare_request(key,inputs,p):
    """Shared preflight for native and SDK preparation recipes."""
    if type(p["deduplicate"]) is not bool:raise ValueError("Deduplicate must be boolean")
    raw=inputs["dataset"]
    if raw.get("type")!="RawDataset":raise ValueError("Connect an original Dataset Library or Acquire Dataset output")
    requested,eligible=_pool(inputs,getattr(preprocessing,"BUDGET_PROTOCOL",preprocessing.PROTOCOL))
    recipe=recipe_for_raw(raw,p)
    d,t,objective,seq=server_data.preparation_recipe(recipe,resolve=not raw["pending"])
    if not raw["pending"]:
        inspect_raw(raw)
        server_preprocessing.snapshot(t,deduplicate=p["deduplicate"])
        if server_preprocessing.status(t,force=True,deduplicate=p["deduplicate"])["status"] in ("queued","running"):
            raise ValueError("An independent preparation is already running for these data")
    artifact={"type":"PreparedDataset","pending":True,"producer":key,"recipe":d,
              "preparation_id":"","preparation_sha256":"","tokenizer_hash":None,
              "actual_vocab_size":None,"shard_count":d["specialist_count"]+1}
    return {"outputs":token_outputs(artifact),"library_recipe":d,"preparation_workers":requested,
            "deduplicate":p["deduplicate"],"placement":_placement(requested,eligible,"preparation-pool")}

def _update(ex,key,field,value):
    row=ex.row["node_results"][key]
    if row.get(field)!=value:
        row[field]=copy.deepcopy(value)
        ex.persist()


def _cancel_acquisition(receipt):
    jid,eid=receipt["id"],receipt["event_id"]
    # Do not cancel a separately resumed attempt that happens to share a build ID.
    with server_corpus._lock:
        job=server_corpus._active.get(jid)
        if job and job["state"].get("event_id")==eid:
            server_corpus.cancel(jid)


def run_acquire(ex,key,inputs):
    p=ex.plan["plans"][key]
    ex.check_stop()
    r=server_corpus.resume(p["resume_id"]) if p["resume_id"] else server_corpus.start(p["acquisition_spec"])
    row=ex.row["node_results"][key]
    row.update(acquisition_id=r["id"],acquisition_event_id=r["event_id"])
    ex.persist()
    try:
        while True:
            ex.check_stop()
            status=server_corpus.status(r["id"])
            if status.get("event_id")!=r["event_id"]:
                raise RuntimeError("Acquisition attempt changed")
            _update(ex,key,"acquisition",status)
            if status["status"]!="running":break
            ex.stop_flag.wait(.25)
        if status["status"]!="complete" and not (status["status"]=="underfilled" and p["allow_partial"]):
            raise RuntimeError(status.get("message") or "Acquisition did not complete")
        result=server_corpus.result(r["id"])
        if not result.get("tiles"):raise RuntimeError("Acquisition contains no verified files")
        row["dataset_ref"]="prepared:"+r["id"]
        ex.persist()
        raw=raw_dataset(row["dataset_ref"],p["allow_partial"],producer=key)
        return {"dataset":raw}
    except Exception:
        if ex.root==str(state.ROOT.resolve()):_cancel_acquisition(r)
        raise


def run_prepare(ex,key,inputs):
    return run_prepare_request(ex,key,inputs,ex.plan["plans"][key])

def run_prepare_request(ex,key,inputs,p):
    """Run the already validated preparation through the actual worker service."""
    ex.check_stop()
    raw=inspect_raw(inputs["dataset"])
    planned=p["library_recipe"]
    d,t,objective,seq=server_data.preparation_recipe({**planned,"ref":raw["ref"],"allow_partial":raw["allow_partial"]})
    r=server_preprocessing.start(deduplicate=p["deduplicate"],workers=p["preparation_workers"],training=t,library_recipe=d,exclusive=True,force=True)
    row=ex.row["node_results"][key]
    row.update(dataset_ref=d["ref"],preparation_id=r.get("id"),preparation_event_id=r.get("event_id"));ex.persist()
    try:
        if r["status"]=="complete":
            _update(ex,key,"preparation",r)
        else:
            while True:
                ex.check_stop()
                status=server_preprocessing.status(t,force=True,deduplicate=p["deduplicate"])
                if r.get("event_id") and status.get("event_id")!=r["event_id"]:
                    raise RuntimeError("Preparation attempt changed")
                _update(ex,key,"preparation",status)
                if status["status"] not in ("queued","running"):break
                ex.stop_flag.wait(.25)
            if status["status"]!="complete":
                raise RuntimeError(status.get("message") or "Preparation did not complete")
        inspect_raw(raw)
        artifact=prepared_artifact(r["id"],producer=key)
        if artifact["recipe"]!=d:raise ValueError("Prepared dataset recipe differs from graph")
        return token_outputs(artifact)
    except Exception:
        if ex.root==str(state.ROOT.resolve()) and r.get("event_id"):
            server_preprocessing.cancel_receipt(r["id"],r["event_id"])
        raise


PLANNERS={"tns-acquire-data":plan_acquire,"tns-prepare-data":plan_prepare,
          "tns-dataset":plan_library,"tns-prepared-dataset":plan_prepared_library}
RUNNERS={"tns-acquire-data":run_acquire,"tns-prepare-data":run_prepare,
         "tns-dataset":run_library,"tns-prepared-dataset":run_prepared_library}
