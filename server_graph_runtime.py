"""Compile a pinned workflow into the existing TNS worker pipeline.

Initial executable contract: one fresh dense causal-LM run. No arbitrary Python
evaluation, shadow scheduler, global configuration rewrite or implicit curation.
"""
import copy
import json
from pathlib import Path

import config
import nodetorch
import nodetorch_ops as ops
import server_state as state
import server_training as training
import job_events


# Adapter-specific contract, not the global node catalogue. Adding an operation
# or another execution adapter must not change the required nodes of dense runs.
DENSE_OPERATIONS = {"tns-dataset","tns-tokenizer","tns-model","torch-optimizer",
                    "torch-scheduler","tns-worker","tns-train","tns-export"}


def _flatten(graph):
    """Resolve subgraph interface wires to leaf-to-leaf inputs (no code runs)."""
    leaves, incoming, aliases = {}, {}, {}
    def visit(g, prefix=""):
        for n in g["nodes"]:
            key=prefix+n["id"]
            if n["kind"]=="subgraph":
                child=n["graph"]
                for b in child["nodes"]:
                    if b["kind"]=="boundary_in":
                        for p in b["ports"]:aliases[(key+"/"+b["id"],"out",p)]=(key,"in",p)
                    if b["kind"]=="boundary_out":
                        for p in b["ports"]:aliases[(key,"out",p)]=(key+"/"+b["id"],"in",p)
                visit(child,key+"/")
            elif n["kind"] not in nodetorch.BOUNDARIES:leaves[key]=n
        for e in g["edges"]:
            incoming[(prefix+e["to"]["node"],"in",e["to"]["port"])]=(prefix+e["from"]["node"],"out",e["from"]["port"])
    visit(graph)
    def source(key):
        seen=set()
        while key not in seen:
            seen.add(key)
            if key[0] in leaves and key[1]=="out":return (key[0],key[2])
            key=aliases.get(key,incoming.get(key))
            if key is None:return None
        raise ValueError("Subgraph connection cycle")
    bindings={k:{p:source((k,"in",p)) for p in nodetorch.ports(n)[0]} for k,n in leaves.items()}
    return leaves,bindings


def _dataset(t,p):
    import server_data,server_corpus
    ref=p["ref"]
    c=t["corpus"]
    if ref=="current":
        c.update(copy.deepcopy(state.settings["training"]["corpus"]))
    elif isinstance(ref,str) and ref.startswith("prepared:"):
        jid=ref.split(":",1)[1]
        r=server_corpus.result(jid)
        if not r["tiles"] or (not r["complete"] and p["allow_partial"] is not True):
            raise ValueError("Dataset is incomplete; choose an explicitly allowed partial corpus")
        c.update(source="prepared",build_id=jid,tiles=r["tiles"])
    else:
        path,kind,_=server_data.resolve_local(ref)
        c.update(source="upload" if kind=="upload" else "bundled" if kind=="sample" else "path",
                 path=str(path) if kind!="shards" else c["path"],shards_dir=str(path) if kind=="shards" else "")
    c["token_budget"]=p["token_budget"]
    t["hyperparameters"].update(train_val_split=1-float(p["validation_fraction"]),seed=p["seed"])
    return ref


def compile_graph(graph):
    """Return a reviewed executable recipe or node-specific blockers."""
    graph,_=nodetorch.validate(graph)
    nodes,links=_flatten(graph)
    errors=[]
    def err(k,msg):errors.append({"node":k,"message":str(msg)})
    roles={}
    for k,n in nodes.items():
        if n["kind"]!="core":
            err(k,"This Python/legacy operation is design-only; no trusted executor is registered")
            continue
        op=n["operation"]
        if op not in DENSE_OPERATIONS:
            err(k,"No dense training execution adapter for this operation")
            continue
        if op in roles:err(k,"Initial runtime supports one instance of each operation per dense run")
        roles[op]=k
        for p,v in links[k].items():
            if v is None:err(k,"Required input is not connected: "+p)
    if not any(n.get("operation") in ops.CORE and ops.CORE[n["operation"]]["role"]=="init" for n in nodes.values()):
        err("","Workflow needs a valid source")
    if "tns-export" not in roles:err("","Workflow needs a valid output (checkpoint or Safetensors)")
    for op in sorted(DENSE_OPERATIONS):
        if op not in roles:err("","Missing operation for dense training: "+ops.CORE[op]["label"])
    if errors:return {"ready":False,"errors":errors}
    # Verify origin identity, not merely type names. Every operation must feed
    # the chosen terminal; cannot wire a different model into an optimizer.
    def require(k,port,op,source_port):
        if links[roles[k]].get(port)!=(roles[op],source_port):
            err(roles[k],"Incompatible lineage for "+port)
    require("tns-tokenizer","dataset","tns-dataset","dataset")
    require("tns-model","tokenizer","tns-tokenizer","tokenizer")
    require("torch-optimizer","model","tns-model","model")
    require("torch-scheduler","optimizer","torch-optimizer","optimizer")
    for p,o,q in (("tokens","tns-tokenizer","tokens"),("model","tns-model","model"),("optimizer","torch-optimizer","optimizer"),("scheduler","torch-scheduler","scheduler"),("worker","tns-worker","worker")):
        require("tns-train",p,o,q)
    require("tns-export","checkpoint","tns-train","checkpoint")
    if errors:return {"ready":False,"errors":errors}
    params=lambda op:nodes[roles[op]]["params"]
    t=config.operator_default_training()
    try:ref=_dataset(t,params("tns-dataset"))
    except Exception as ex:err(roles["tns-dataset"],ex)
    try:
        p=params("tns-tokenizer")
        path=p["tokenizer_path"]
        # The graph cannot turn tokenizer selection into arbitrary host file access.
        if path and path!=state.settings["training"]["tokenizer"]["path"]:
            raise ValueError("Use the existing configured tokenizer path or an explicit prepared dataset")
        t["tokenizer"].update(type=p["type"],vocab_size=p["vocab_size"],path=path)
        m=dict(params("tns-model"));arch=m.pop("architecture")
        if arch not in ("modern","qwen3"):raise ValueError("Select Native Dense or Qwen3 Dense")
        t["model"].update(m,arch_type=arch,vocab_size=p["vocab_size"])
        t["experts"]=[]
    except Exception as ex:err(roles["tns-model"],ex)
    try:
        p=params("tns-train")
        t["hyperparameters"].update({k:p[k] for k in ("grad_accum_steps","grad_clip","eval_rounds","eval_batch_size")})
        t["hyperparameters"]["steps"]["trunk"]=p["steps"]
        t["hyperparameters"]["batch_size"]["trunk"]=p["batch_size"]
        optimizer=copy.deepcopy(params("torch-optimizer"));scheduler=copy.deepcopy(params("torch-scheduler"))
        # Preserve the selected hyperparameters in ordinary run metadata too.
        t=config.validate_training(t)
        if p["steps"]>500000:raise ValueError("Worker supports at most 500000 steps in one job")
        effective=ops.probe(optimizer,scheduler,p["steps"])
        t["hyperparameters"]["lr"]["trunk"]=float(effective.get("lr",t["hyperparameters"]["lr"]["trunk"]))
        t["hyperparameters"]["weight_decay"]=float(effective.get("weight_decay",0.0))
        t=config.validate_training(t)
    except Exception as ex:
        msg=str(ex)
        err(roles["torch-optimizer" if msg.startswith("Optimizer:") else "torch-scheduler" if msg.startswith("Scheduler:") else "tns-train"],ex)
    fmt=params("tns-export")["format"]
    if fmt not in ("safetensors","checkpoint"):err(roles["tns-export"],"Choose safetensors or checkpoint")
    if errors:return {"ready":False,"errors":errors}
    try:
        if training.requires_preparation(t):training.token_preparation(t)
        else:
            if not training.corpus_ready(t):raise ValueError("Dataset is missing or too small")
            if training.shards_dir_path(t) is None and training.corpus_path(t).stat().st_size>t["corpus"]["max_bytes"]:
                raise ValueError("Dataset exceeds local corpus limit; use prepared token shards")
            training.shards(t,run_dir=False)
    except Exception as ex:err(roles["tns-tokenizer"],ex)
    with state.lock:
        available=training._available_enabled_workers_locked(t,min_protocol=ops.GRAPH_PROTOCOL)
        wanted=params("tns-worker")["worker"]
        if wanted!="auto":available=[x for x in available if x==wanted or (wanted=="local" and x==state.local_worker_name)]
        if not state.settings["roles"]["coordinator"]:err(roles["tns-worker"],"Coordinator role disabled")
        if not available:err(roles["tns-worker"],"No compatible, idle, enabled worker (update to graph protocol 14)")
        if state.active or state.jobs or state.preparing_jobs or state.merge_running or (state.pipeline or {}).get("status")=="running" or state.inference_lock.locked():
            err(roles["tns-worker"],"Wait for current jobs and inference to finish")
    if errors:return {"ready":False,"errors":errors}
    return {"ready":True,"errors":[],"training":t,"worker":available[0],"roles":roles,"dataset_ref":ref,
            "optimizer":optimizer,"scheduler":scheduler,"format":fmt}


def _runs_path():return Path(state.ROOT)/".tensornets"/"graph-runs.json"

def latest(workflow_id):
    path=_runs_path()
    if not path.is_file():return None
    try:
        row=json.loads(path.read_text()).get(workflow_id)
        if not row:return None
        receipt=job_events.get(row["event_id"])
        live=training.pipeline_snapshot()
        with state.lock:
            job=state.active.get(row["worker"]) or state.jobs.get(row["worker"]) or {}
            progress=copy.deepcopy(job.get("progress")) if job.get("run_id")==row["run_id"] else None
        artifact=training.run_dir_for(row["run_id"])/("merged.safetensors" if row["format"]=="safetensors" else "trunk.pt")
        return {**row,"status":(receipt or {}).get("status","unknown"),"artifact":artifact.name if artifact.is_file() else None,"progress":progress,
                "message":(receipt or {}).get("message",""),
                "stage":(live or {}).get("stage") if (live or {}).get("id")==row["pipeline_id"] else None}
    except (OSError,ValueError,TypeError,KeyError):return None


def start(graph,workflow_id,revision):
    plan=compile_graph(graph)
    if not plan["ready"]:return plan
    # Shared backend queues a protocol-14 job and evaluates/exports the result.
    context={"workflow_id":workflow_id,"revision":revision,"roles":plan["roles"],"dataset_ref":plan["dataset_ref"],
             "optimizer":plan["optimizer"],"scheduler":plan["scheduler"],"format":plan["format"]}
    result=training.start_pipeline(steps=plan["training"]["hyperparameters"]["steps"]["trunk"],new_run=True,
        no_merge=plan["format"]=="checkpoint",training_override=plan["training"],graph_context=context,
        workflow=graph,worker=plan["worker"])
    pipe=result["pipeline"]
    row={**context,"event_id":pipe["event_id"],"pipeline_id":pipe["id"],"run_id":result["run_id"],"worker":plan["worker"]}
    from corpus_builder import atomic_json
    p=_runs_path()
    with state.lock:
        rows=json.loads(p.read_text()) if p.is_file() else {}
        rows[workflow_id]=row;atomic_json(p,rows)
    return {"ready":True,"run":latest(workflow_id), "pipeline":pipe,"event_id":pipe["event_id"]}
