"""Explicit graph-side data operations using the existing dataset library/jobs.

These are separately executable data pipelines. They publish verified library
products, rather than advertising a not-yet-known DatasetRef or tokenizer to
the training compiler. Model training still requires an exact prepared recipe.
"""
import copy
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
import worker_pool


def _pool(inputs,protocol):
    with state.lock:
        requested=worker_pool.configured_names(inputs["pool"]["workers"],local_name=state.local_worker_name)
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
    return {"outputs":{},"acquisition_spec":spec,"resume_id":p["resume_id"],
            "allow_partial":p["allow_partial"],"placement":_placement(requested,eligible,"manifest-pool")}


def plan_prepare(ctx,key,inputs):
    p=ctx["nodes"][key]["params"]
    if type(p["deduplicate"]) is not bool:raise ValueError("Deduplicate must be boolean")
    upstream=ctx["links"][key]["dataset"][0]
    if ctx["nodes"][upstream]["operation"]!="tns-dataset":
        raise ValueError("Connect an exact Dataset library node")
    requested,eligible=_pool(inputs,preprocessing.PROTOCOL)
    recipe={**ctx["nodes"][upstream]["params"],**{k:p[k] for k in ("tokenizer_type","vocab_size","context_length","specialist_count")}}
    d,t,objective,seq=server_data.preparation_recipe(recipe)
    # This is read-only and catches malformed/missing sources before dispatch.
    if server_training.requires_preparation(t) or not server_training.corpus_ready(t):
        server_preprocessing.snapshot(t)
        if server_preprocessing.status(t)["status"] in ("queued","running"):
            raise ValueError("An independent preparation is already running for these data")
    return {"outputs":{},"library_recipe":d,"preparation_workers":requested,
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
        return {}
    except Exception:
        if ex.root==str(state.ROOT.resolve()):_cancel_acquisition(r)
        raise


def run_prepare(ex,key,inputs):
    p=ex.plan["plans"][key]
    ex.check_stop()
    d,t,objective,seq=server_data.preparation_recipe(p["library_recipe"])
    r=server_preprocessing.start(deduplicate=p["deduplicate"],workers=p["preparation_workers"],training=t,library_recipe=d,exclusive=True)
    row=ex.row["node_results"][key]
    row.update(dataset_ref=d["ref"],preparation_id=r.get("id"),preparation_event_id=r.get("event_id"))
    ex.persist()
    try:
        if r["status"] in ("complete","already_tokenized"):
            _update(ex,key,"preparation",r)
            return {}
        while True:
            ex.check_stop()
            status=server_preprocessing.status(t)
            if r.get("event_id") and status.get("event_id")!=r["event_id"]:
                raise RuntimeError("Preparation attempt changed")
            _update(ex,key,"preparation",status)
            if status["status"] not in ("queued","running"):break
            ex.stop_flag.wait(.25)
        if status["status"] not in ("complete","already_tokenized"):
            raise RuntimeError(status.get("message") or "Preparation did not complete")
        return {}
    except Exception:
        if ex.root==str(state.ROOT.resolve()) and r.get("event_id"):
            server_preprocessing.cancel_receipt(r["id"],r["event_id"])
        raise


PLANNERS={"tns-acquire-data":plan_acquire,"tns-prepare-data":plan_prepare}
RUNNERS={"tns-acquire-data":run_acquire,"tns-prepare-data":run_prepare}
