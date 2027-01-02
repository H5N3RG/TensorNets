"""Compile and execute a pinned typed DAG using the existing TNS services.

Training is one operation adapter, not the shape of the whole graph. Native
operations are registered below; arbitrary Python source stays inert.
"""
import copy
import json
import math
import threading
import time
import uuid
from pathlib import Path

import config
import eventlog
import nodetorch
import nodetorch_ops as ops
from tensornets.network import worker_pool
import server_state as state
import server_training as training
import job_events
import server_graph_artifacts as artifacts
import graph_posttraining as postgraph
import graph_data_jobs
from corpus_builder import atomic_json


# Training recipe dependencies are local to the causal-LM trainer, never a
# required global graph shape. Multiple trainer branches can share inputs.
RECIPE_OPERATIONS = {"tns-dataset","tns-prepared-dataset","tns-tokenizer","tns-model","torch-optimizer","torch-scheduler","tns-worker-pool","tns-distribution","tns-load-training-checkpoint","tns-posttrain-update"}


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
    from server_data import apply_dataset_recipe
    return apply_dataset_recipe(t,p)


def _pool(params):
    return {"workers":worker_pool.validate_names(params["workers"])}


def _strategy(params,pool=None):
    strategy=params["strategy"]
    if strategy not in ("single","coordinator","flexolmo"):
        raise ValueError("Unsupported distribution strategy")
    if strategy=="coordinator" and pool is not None:
        raise ValueError("Coordinator only does not accept a Worker Pool")
    result={"strategy":strategy,"workers":(pool or {}).get("workers",[])}
    if strategy=="flexolmo":
        workers=result["workers"]
        reference=params["reference_worker"]; experts=params["expert_workers"]
        if not workers:
            raise ValueError("FlexOlmo needs an explicit Worker Pool")
        if not isinstance(experts,list) or not 1<=len(experts)<=64:
            raise ValueError("Assign each FlexOlmo specialist a worker in slot order")
        for worker in [reference,*experts]:
            worker_pool.validate_names([worker])
        result.update(reference_worker=reference,expert_workers=experts.copy())
    return result


def _resolve_flex_workers_locked(t, execution):
    """Pin explicit worker assignments. Repeated workers run sequentially."""
    if execution["strategy"]!="flexolmo":
        raise ValueError("FlexOlmo requires the FlexOlmo distribution strategy")
    if len(execution["expert_workers"])!=len(t["experts"]):
        raise ValueError("Assign exactly one worker per FlexOlmo specialist slot")
    pool=worker_pool.configured_names(execution["workers"],local_name=state.local_worker_name)
    names=[worker_pool.configured_names([name],local_name=state.local_worker_name)[0]
           for name in [execution["reference_worker"],*execution["expert_workers"]]]
    available=training._available_enabled_workers_locked(t,min_protocol=ops.GRAPH_FLEXOLMO_PROTOCOL,require_slot=False)
    for name in names:
        if name not in pool:
            raise ValueError(f"Assigned worker {name!r} is not in the connected Worker Pool")
        if name not in available:
            raise ValueError(f"Assigned worker {name!r} is not online, enabled, idle and compatible (graph protocol {ops.GRAPH_FLEXOLMO_PROTOCOL})")
    return {"reference":names[0],"experts":names[1:]}


def _resolve_worker_locked(t, execution, resume=None):
    """Use the existing TNS capability/role/busy checks at preflight AND dispatch."""
    protocol=ops.GRAPH_RESUME_PROTOCOL if resume else ops.GRAPH_PROTOCOL
    available=training._available_enabled_workers_locked(t,min_protocol=protocol)
    if resume:
        import core
        available=[w for w in available if core.device_type(state.nodes[w].get("device",""))==resume["device_type"]
                   and state.nodes[w].get("capabilities",{}).get("torch_version",resume["torch_version"])==resume["torch_version"]
                   and resume["precision"] in state.nodes[w].get("capabilities",{}).get("precision_supported",[resume["precision"]])]
    available=ops.context_workers(execution,available,state.local_worker_name)
    if not available:
        raise ValueError(f"No compatible, idle, enabled worker in the execution context (graph protocol {protocol}"+("; matching Torch version, device and precision required)" if resume else ")"))
    return available[0]


ARTIFACT_COMPUTE = {"tns-save-model","tns-merge-models","tns-inference","tns-compose-lora"}

def _artifact_context(inputs):
    if inputs.get("execution",{}).get("strategy","coordinator")!="coordinator":
        raise ValueError("This operation runs on the Coordinator; remote execution is not implemented yet")


def _compile_train(nodes, links, key, inputs):
    """Compile one trainer's upstream recipe and enforce object lineage."""
    roles={"tns-train":key}
    errors=[]
    def err(k,msg):errors.append({"node":k,"message":str(msg)})
    def dependency(k,port,op,source_port):
        binding=links[k].get(port)
        allowed=(op,) if isinstance(op,str) else op
        if not binding or binding[1]!=source_port or nodes[binding[0]].get("operation") not in allowed:
            raise ValueError(f"{port} needs "+" or ".join(ops.CORE[x]["label"] for x in allowed))
        return binding[0]
    try:
        from tensornets.extensions.references import origin
        token_binding=links[key].get("tokens")
        if not token_binding:raise ValueError("Connect a typed prepared dataset output")
        provider,provider_port=origin(nodes,links,token_binding)
        provider_op=nodes[provider]["operation"]
        if ops.CORE[provider_op]["outputs"].get(provider_port)!="PreparedDataset":
            raise ValueError("Training requires a typed prepared dataset output")
        roles[provider_op]=provider
        for port,op,source_port in (("model","tns-model","model"),
                ("optimizer","torch-optimizer","optimizer"),("scheduler","torch-scheduler","scheduler")):
            roles[op]=dependency(key,port,op,source_port)
        tokenizer_binding=links[roles["tns-model"]].get("tokenizer")
        if not tokenizer_binding:raise ValueError("Model requires the matching tokenizer")
        tokenizer_provider,tokenizer_port=origin(nodes,links,tokenizer_binding)
        if tokenizer_provider!=provider or ops.CORE[nodes[tokenizer_provider]["operation"]]["outputs"].get(tokenizer_port)!="Tokenizer":
            err(roles["tns-model"],"Tokenizer and data must come from the same prepared artifact")
        for op,port,parent,source_port in (("torch-optimizer","model","tns-model","model"),("torch-scheduler","optimizer","torch-optimizer","optimizer")):
            if dependency(roles[op],port,parent,source_port)!=roles[parent]:
                err(roles[op],"Incompatible lineage for "+port)
        if provider_op=="tns-tokenizer":
            if token_binding!=(provider,"tokens") or tokenizer_binding!=(provider,"tokenizer"):
                raise ValueError("Legacy tokenizer recipe cannot pass through a custom reference node")
            roles["tns-dataset"]=dependency(provider,"dataset","tns-dataset","dataset")
            # Old saved graphs can still consume an existing exact preparation,
            # but a separate Prepare job plus legacy tokenizer is ambiguous.
            for other,node in nodes.items():
                if node.get("operation")=="tns-prepare-data" and links[other].get("dataset")==links[provider].get("dataset"):
                    raise ValueError("Legacy Prepared tokens / tokenizer duplicates Prepare Dataset. Connect Prepare Dataset's tokens and tokenizer outputs directly to training and model; remove the legacy node.")
    except ValueError as ex:err(key,ex)
    if errors:return {"ready":False,"errors":errors}
    params=lambda op:nodes[roles[op]]["params"]
    # An unconnected trainer uses the scheduler's automatic single-worker policy.
    try:
        if links[key].get("execution"):
            context_key=dependency(key,"execution","tns-distribution","execution")
            roles["tns-distribution"]=context_key
            if links[context_key].get("pool"):
                roles["tns-worker-pool"]=dependency(context_key,"pool","tns-worker-pool","pool")
            execution=copy.deepcopy(inputs["execution"])
        else:execution={"strategy":"single","workers":[]}
    except ValueError as ex:
        err(key,ex)
        return {"ready":False,"errors":errors}
    t=config.operator_default_training();typed=provider_op!="tns-tokenizer";prepared=None
    try:
        if typed:
            prepared=inputs["tokens"]
            if prepared.get("type")!="PreparedDataset" or prepared.get("producer")!=provider:
                raise ValueError("Training requires a typed prepared dataset output")
            if not prepared.get("pending"):prepared=graph_data_jobs.inspect_prepared(prepared)
            d,t,objective,seq=graph_data_jobs.server_data.preparation_recipe(prepared["recipe"],resolve=bool(prepared["recipe"]["ref"]))
            ref=d["ref"];p={"type":d["tokenizer_type"],"vocab_size":d["vocab_size"]}
        else:
            ref=_dataset(t,params("tns-dataset"));p=params("tns-tokenizer")
            t["tokenizer"].update(type=p["type"],vocab_size=p["vocab_size"],path="")
        m=dict(params("tns-model"));arch=m.pop("architecture")
        count=m.pop("specialist_count");top_k=m.pop("flex_top_k")
        if arch not in ("modern","qwen3","flexolmo"):raise ValueError("Select Native Dense, Qwen3 Dense or FlexOlmo")
        if typed:
            if m["ctx_len"]!=d["context_length"]:
                raise ValueError("Model context length differs from the prepared dataset context")
            if d["specialist_count"]!=(count if arch=="flexolmo" else 0):
                raise ValueError("Model specialist count differs from the prepared dataset shard count")
        t["model"].update(m,arch_type=arch,vocab_size=p["vocab_size"])
        t["experts"]=[]
        if arch=="flexolmo":
            if type(count) is not int or not 1<=count<=64:
                raise ValueError("FlexOlmo needs 1–64 independent specialists")
            t["model"]["flex_top_k"]=top_k
            t["experts"]=[{"name":f"specialist{i}","width":m["d_model"]*m["ffn_mult"]} for i in range(count)]
    except Exception as ex:err(provider,ex)
    try:
        p=params("tns-train")
        t["hyperparameters"].update({k:p[k] for k in ("grad_accum_steps","grad_clip","eval_rounds","eval_batch_size")})
        t["hyperparameters"]["steps"]["trunk"]=p["steps"]
        t["hyperparameters"]["batch_size"]["trunk"]=p["batch_size"]
        if t["experts"]:
            t["hyperparameters"]["steps"]["expert"]=p["expert_steps"]
            t["hyperparameters"]["batch_size"]["expert"]=p["expert_batch_size"]
        optimizer=copy.deepcopy(params("torch-optimizer"));scheduler=copy.deepcopy(params("torch-scheduler"))
        # Preserve the selected hyperparameters in ordinary run metadata too.
        t=config.validate_training(t)
        if p["steps"]>500000 or (t["experts"] and p["expert_steps"]>500000):raise ValueError("Worker supports at most 500000 steps in one job")
        effective=ops.probe(optimizer,scheduler,p["steps"])
        if t["experts"]:
            specialist=ops.probe(optimizer,scheduler,p["expert_steps"])
            t["hyperparameters"]["lr"]["expert"]=float(specialist["lr"])
        t["hyperparameters"]["lr"]["trunk"]=float(effective.get("lr",t["hyperparameters"]["lr"]["trunk"]))
        t["hyperparameters"]["weight_decay"]=float(effective.get("weight_decay",0.0))
        t=config.validate_training(t)
    except Exception as ex:
        msg=str(ex)
        err(roles["torch-optimizer" if msg.startswith("Optimizer:") else "torch-scheduler" if msg.startswith("Scheduler:") else "tns-train"],ex)
    if errors:return {"ready":False,"errors":errors}
    resume=inputs.get("resume")
    tok_hash=None
    try:
        if resume is not None:
            if t["experts"]:raise ValueError("Exact graph checkpoint continuation currently supports dense models only")
            if typed and prepared.get("pending"):
                raise ValueError("Resume requires an exact saved prepared dataset; select it in Dataset Library · Prepared")
            import graph_resume
            roles["tns-load-training-checkpoint"]=dependency(key,"resume","tns-load-training-checkpoint","checkpoint")
            graph_resume.validate_recipe(resume,t,ref,optimizer,scheduler)
            tok_hash=resume["data_identity"]["tokenizer_sha256"]
            if typed:
                if prepared["tokenizer_hash"]!=tok_hash:raise ValueError("Prepared tokenizer differs from the resume checkpoint")
                import hashlib
                product=graph_data_jobs.product_for_artifact(prepared)
                manifest={k:v for k,v in product.items() if k!="tokenizer_json"}
                digest=hashlib.sha256(json.dumps(manifest,ensure_ascii=False,indent=2).encode()).hexdigest()
                if digest!=resume["data_identity"].get("token_preparation_sha256"):
                    raise ValueError("Resume must use the exact checkpoint's prepared token artifact")
        elif typed:
            tok_hash=prepared["tokenizer_hash"]
        elif training.requires_preparation(t):
            prep=training.token_preparation(t)
            tok_hash=(prep or {}).get("tokenizer_hash")
        else:
            if not training.corpus_ready(t):raise ValueError("Dataset is missing or too small")
            if training.shards_dir_path(t) is None and training.corpus_path(t).stat().st_size>t["corpus"]["max_bytes"]:
                raise ValueError("Dataset exceeds local corpus limit; use prepared token shards")
            training.shards(t,run_dir=False)
        if t["tokenizer"]["type"]=="byte":
            import tokenizer
            tok_hash=tokenizer.ByteTokenizer().sha256()
    except Exception as ex:err(provider,ex)
    with state.lock:
        worker_key=roles.get("tns-distribution",key)
        if not state.settings["roles"]["coordinator"]:err(worker_key,"Coordinator role disabled")
        assignment=None
        try:
            if t["experts"]:
                assignment=_resolve_flex_workers_locked(t,execution)
                worker=assignment["reference"]
            else:
                worker=_resolve_worker_locked(t,execution,resume)
        except ValueError as ex:err(worker_key,ex)
        if state.active or state.jobs or state.preparing_jobs or state.merge_running or (state.pipeline or {}).get("status")=="running" or state.inference_lock.locked():
            err(worker_key,"Wait for current jobs and inference to finish")
    if errors:return {"ready":False,"errors":errors}
    return {"ready":True,"errors":[],"training":t,"worker":worker,"execution_context":execution,"roles":roles,"dataset_ref":ref,
            "optimizer":optimizer,"scheduler":scheduler,"tokenizer_sha256":tok_hash,"resume":resume,"assignment":assignment,
            "prepared_data":prepared if typed else None}


def _order(nodes,links):
    """Topological order of flattened leaf dependencies, independent of layout."""
    deps={k:{v[0] for v in ports.values() if v} for k,ports in links.items()}
    ordered=[]
    while deps:
        ready=[k for k in nodes if k in deps and not deps[k]]
        if not ready:raise ValueError("Flattened graph contains a cycle")
        ordered.extend(ready)
        for k in ready:del deps[k]
        for ds in deps.values():ds.difference_update(ready)
    return ordered


def _plan_recipe(ctx,key,inputs):
    # These are recipe objects, materialised by the trainer's backend, not
    # eager model allocations on the coordinator before a worker is selected.
    return {"outputs":{p:{"node":key,"type":t} for p,t in ops.CORE[ctx["nodes"][key]["operation"]]["outputs"].items()}}


def _plan_pool(ctx,key,inputs):
    return {"outputs":{"pool":_pool(_params(ctx,key))}}


def _plan_distribution(ctx,key,inputs):
    return {"outputs":{"execution":_strategy(_params(ctx,key),inputs.get("pool"))}}


def _plan_train(ctx,key,inputs):
    recipe=_compile_train(ctx["nodes"],ctx["links"],key,inputs)
    if not recipe["ready"]:return recipe
    return {"recipe":recipe,"outputs":{"checkpoint":{"format":"checkpoint","dense":not bool(recipe["training"]["experts"]),
        "arch_hash":config.arch_hash(recipe["training"]),"tokenizer_sha256":recipe["tokenizer_sha256"],
        "vocab_size":recipe["training"]["model"]["vocab_size"],"training":recipe["training"]}}}


def _params(ctx,key):return ctx["nodes"][key]["params"]


def _plan_save(ctx,key,inputs):
    _artifact_context(inputs)
    fmt=_params(ctx,key)["format"]
    if fmt not in ("safetensors","checkpoint"):raise ValueError("Choose safetensors or checkpoint")
    if not inputs["checkpoint"]["dense"] and fmt!="safetensors":
        raise ValueError("FlexOlmo has several independent checkpoints; Save Model must assemble Safetensors")
    return {"outputs":{"artifact":{**inputs["checkpoint"],"format":fmt}}}


def _plan_load_training_checkpoint(ctx,key,inputs):
    import graph_resume
    return {"outputs":{"checkpoint":graph_resume.inspect_source(_params(ctx,key)["model_ref"])}}


def _plan_load(ctx,key,inputs):
    ref=artifacts.resolve(_params(ctx,key)["model_ref"])[0]
    return {"outputs":{"artifact":ref}}


def _plan_merge(ctx,key,inputs):
    _artifact_context(inputs)
    a,b=inputs["a"],inputs["b"]
    artifacts.validate_merge(a,b,_params(ctx,key)["weight_b"])
    if ctx["links"][key]["a"]==ctx["links"][key]["b"]:raise ValueError("Connect two different model artifacts")
    return {"outputs":{"artifact":{"format":"safetensors","dense":True,"arch_hash":a["arch_hash"],
        "tokenizer_sha256":a.get("tokenizer_sha256") or b.get("tokenizer_sha256"),"vocab_size":a.get("vocab_size"),
        "training":a.get("training") or (artifacts.resolve(a["model_ref"])[3] if a.get("model_ref") else None)}}}


def _plan_inference(ctx,key,inputs):
    _artifact_context(inputs)
    artifacts.validate_inference(_params(ctx,key),inputs["artifact"].get("vocab_size"))
    return {"outputs":{"text":{"type":"Text"}}}


def _plan_download(ctx,key,inputs):return {"outputs":{}}


# Extension point: adding a native operation requires only a node contract plus
# its planner and runner. The executor does not impose a list of mandatory nodes.
PLANNERS={
    **graph_data_jobs.PLANNERS,
    **dict.fromkeys(RECIPE_OPERATIONS,_plan_recipe),
    "tns-dataset":graph_data_jobs.plan_library,
    "tns-prepared-dataset":graph_data_jobs.plan_prepared_library,
    "tns-worker-pool":_plan_pool,
    "tns-distribution":_plan_distribution,
    "tns-train":_plan_train,
    "tns-posttrain-data":postgraph.plan_data,
    "tns-posttrain-update":postgraph.plan_update,
    "tns-posttrain":postgraph.plan_train,
    "tns-lora-adapter":postgraph.plan_adapter,
    "tns-load-adapter":postgraph.plan_load_adapter,
    "tns-compose-lora":postgraph.plan_compose,
    "tns-download-adapter":_plan_download,
    "tns-save-model":_plan_save,
    "tns-load-training-checkpoint":_plan_load_training_checkpoint,
    "tns-load-model":_plan_load,
    "tns-merge-models":_plan_merge,
    "tns-download-model":_plan_download,
    "tns-inference":_plan_inference,
}


def compile_graph(graph):
    """Validate all connected paths before any work is queued."""
    from tensornets.extensions.custom_nodes import refresh
    refresh(state.ROOT)
    graph,_=nodetorch.validate(graph)
    nodes,links=_flatten(graph)
    errors=[]
    def err(k,msg):errors.append({"node":k,"message":str(msg)})
    used={v[0] for ports in links.values() for v in ports.values() if v}
    if not any(n.get("operation") in ops.CORE and ops.CORE[n["operation"]]["role"]=="init" for n in nodes.values()):
        err("","Workflow needs a valid source")
    if not any(n.get("operation") in ops.CORE and ops.CORE[n["operation"]]["role"]=="exit" for n in nodes.values()):
        err("","Workflow needs a valid output")
    for k,n in nodes.items():
        op=n.get("operation")
        if n["kind"]!="core" or op not in PLANNERS or op not in RUNNERS:
            err(k,"This Python operation is design-only; no trusted executor is registered")
            continue
        if k not in used and ops.CORE[op]["role"]!="exit":
            err(k,"Connect this operation to a valid workflow output")
        for p,v in links[k].items():
            if v is None and p not in ops.CORE[op].get("optional_inputs",[]):err(k,"Required input is not connected: "+p)
    if errors:return {"ready":False,"errors":errors}
    with state.lock:
        if not state.settings["roles"]["coordinator"]:err("","Coordinator role disabled")
        if state.active or state.jobs or state.preparing_jobs or state.merge_running or (state.pipeline or {}).get("status")=="running" or state.inference_lock.locked():
            err("","Wait for current jobs and inference to finish")
    if _active_for_root():err("","A graph execution is already running")
    if errors:return {"ready":False,"errors":errors}
    order=_order(nodes,links)
    ctx={"nodes":nodes,"links":links,"order":order}
    plans={}
    for k in order:
        if any(v[0] not in plans for v in links[k].values() if v):continue
        inputs={p:plans[v[0]]["outputs"][v[1]] for p,v in links[k].items() if v}
        try:
            plan=PLANNERS[nodes[k]["operation"]](ctx,k,inputs)
            if plan.get("ready") is False:errors.extend(plan["errors"])
            else:
                if set(plan["outputs"])!=set(nodetorch.ports(nodes[k])[1]):
                    raise ValueError("Native planner did not provide its declared outputs")
                plans[k]=plan
        except (ValueError,TypeError,KeyError,OSError,RuntimeError) as ex:err(k,ex)
    if errors:return {"ready":False,"errors":errors}
    recipes=[p["recipe"] for p in plans.values() if "recipe" in p]
    placements={}
    for k in order:
        if "recipe" in plans[k]:
            r=plans[k]["recipe"]
            placements[k]={"worker":r["worker"],"execution_context":r["execution_context"]}
            if r.get("assignment"):placements[k]["assignment"]=r["assignment"]
        elif "placement" in plans[k]:placements[k]=plans[k]["placement"]
        elif nodes[k]["operation"] in ARTIFACT_COMPUTE:
            placements[k]={"worker":"Coordinator","execution_context":{"strategy":"coordinator","workers":[]}}
    return {"ready":True,"errors":[],"placements":placements,
        "train_count":len(recipes)+sum("post_recipe" in p for p in plans.values()),
        "order":order,"nodes":nodes,"links":links,"plans":plans}


def public_plan(plan):
    """Do not return internal compiler structures to every UI preflight."""
    return {k:v for k,v in plan.items() if k not in ("nodes","links","plans")}


_journal_lock=threading.RLock()
# The workflow API uses the same guard when resolving the run's revision and
# before removing a workflow. Always acquire it BEFORE state.lock.
_launch_lock=threading.RLock()


def workflow_launch_guard():
    return _launch_lock


def workflow_running(workflow_id):
    ex=_active_for_root()
    return ex is not None and ex.wid==workflow_id
_active={}


def _root_key():return str(Path(state.ROOT).resolve())


def _active_for_root():
    with _journal_lock:return _active.get(_root_key())


def _record(wid,row):
    with _journal_lock:job_events.record_graph_snapshot({"workflow_id":wid,**row})


def _archived_history():
    try:job_events.import_graph_history(Path(state.ROOT)/".tensornets"/"graph-runs.json")
    except (OSError,ValueError,TypeError,KeyError):pass  # Historical data must not block current workflows.


def latest(workflow_id,event_id=None):
    """Project the exact graph execution without borrowing newer job results."""
    try:
        with _journal_lock:
            row=job_events.graph_snapshot(workflow_id,event_id)
            if row is None:
                _archived_history()
                row=job_events.graph_snapshot(workflow_id,event_id)
        if not row:return None
        receipt=job_events.get(row["event_id"])
        status=(receipt or {}).get("status","unknown")
        with state.lock:
            job=state.active.get(row.get("worker")) or state.jobs.get(row.get("worker")) or {}
            progress=copy.deepcopy(job.get("progress")) if job.get("run_id")==row.get("run_id") and row.get("run_id") else None
        # Posttraining's explicit preparation uses the same durable receipt,
        # but older graph snapshots do not contain a preparation projection.
        if status=="pending":
            for item in row.get("node_results",{}).values():
                if item.get("status")=="running" and item.get("operation")=="tns-posttrain-data" and item.get("preparation_event_id"):
                    import server_jobs
                    detail=server_jobs.detail(item["preparation_event_id"],include_hidden=True)
                    if detail:
                        job=detail["job"]
                        item["preparation"]={k:job[k] for k in ("status","phase","shards_done","shards_total","worker") if k in job}
        timing={"created_at":(receipt or {}).get("created_at"),"finished_at":(receipt or {}).get("finished_at")}
        if status=="interrupted":
            for item in row.get("node_results",{}).values():
                if item["status"] in ("queued","running"):item.update(status="interrupted",message="Coordinator restarted")
        return {**row,**timing,"status":status,"progress":progress,
            "message":(receipt or {}).get("message",row.get("message",""))}
    except (OSError,ValueError,TypeError,KeyError):return None


def history(workflow_id,limit=20,before=None):
    with _journal_lock:_archived_history()
    rows,cursor=job_events.graph_history(workflow_id,limit=limit,before=before)
    return {"runs":rows,"next_cursor":cursor}


def active_summary():
    with _journal_lock:
        ex=_active.get(_root_key())
        if not ex:return None
        row=job_events.graph_snapshot(ex.wid,ex.row["event_id"])
        if not row:return None
        nodes=row.get("node_results",{})
        return {**{k:row.get(k) for k in ("workflow_id","event_id","revision","stage","worker","run_id","current_node")},
                "completed_stages":sum(v.get("status")=="completed" for v in nodes.values()),
                "total_stages":len(nodes),
                "queued_nodes":[{"id":k,"label":v.get("label",k)} for k,v in nodes.items() if v.get("status")=="queued"]}


def node_metrics(workflow_id,event_id,node_key):
    """Use existing exact-job monitoring, not a second loss/metrics store."""
    row=latest(workflow_id,event_id)
    if not row or row.get("event_id")!=event_id:raise ValueError("Unknown graph execution")
    result=row.get("node_results",{}).get(node_key)
    if result is None:raise ValueError("Unknown execution node")
    if result.get("operation") not in ("tns-train","tns-posttrain") or not result.get("run_id"):
        return {"available":False,"node":node_key,"reason":"No training execution recorded for this node"}
    if result.get("assignment"):
        import server_jobs
        pipe=job_events.get(result.get("event_id")) or {}
        receipts=job_events.training_receipts_for_pipeline(result["run_id"],pipe.get("job_id"))
        stages=[]
        for receipt in receipts:
            detail=server_jobs.detail(receipt["event_id"],include_hidden=True)
            if detail:
                label="Public reference" if receipt["type"]=="trunk" else f"Specialist {receipt['slot']}"
                stages.append({"available":True,"label":label,**detail})
        return {"available":bool(stages),"node":node_key,"stages":stages,"assignment":result["assignment"]}
    eid=result.get("training_event_id")
    if not eid:
        pipe=job_events.get(result.get("event_id")) or {}
        old=job_events.training_receipt_for_pipeline(result["run_id"],pipe.get("job_id"))
        eid=(old or {}).get("event_id")
    receipt=job_events.get(eid) if eid else None
    if not receipt or receipt.get("kind")!="training" or receipt.get("run_id")!=result["run_id"]:
        return {"available":False,"node":node_key,"reason":"No exact worker receipt recorded"}
    import server_jobs
    report=server_jobs.detail(eid,include_hidden=True)
    if report and result.get("operation")=="tns-train":
        # Attach only a measured dense export evaluation belonging to this
        # exact graph execution and training run, not a mutable run-wide result.
        for saved in row.get("node_results",{}).values():
            if saved.get("operation")!="tns-save-model" or saved.get("run_id")!=result["run_id"]:continue
            val=job_events.get(saved.get("validation_event_id")) or {}
            loss=val.get("merged_loss")
            step=report["job"].get("progress",{}).get("step")
            if val.get("status")=="completed" and val.get("dense") and val.get("run_id")==result["run_id"] and type(loss) in (float,int) and math.isfinite(loss) and type(step) is int:
                report["validation"]=[[step,loss]]
                break
    return {"available":bool(report),"node":node_key,**(report or {})}


def stop_execution(workflow_id,event_id):
    # A stop action must target the exact current graph, never a later job.
    with _launch_lock:
        ex=_active_for_root()
        if not ex or ex.wid!=workflow_id or ex.row["event_id"]!=event_id:
            raise ValueError("This graph execution is no longer active")
        ex.stop_flag.set()
        # A graph data job owns the acquisition/preparation receipt, not all
        # training on the coordinator. Its runner cancels that exact receipt.
        if ex.row.get("stage") in ("tns-acquire-data","tns-prepare-data","tns-posttrain-data"):
            return {"graph_stopped":True,"message":"Graph stop requested for its current data job"}
        return training.stop_training_jobs()


class GraphStopped(Exception):pass


class PendingTraining:
    def __init__(self,result):
        self.result=result

    def wait(self,execution):
        pipe=self.result["pipeline"]
        rid=self.result["run_id"]
        while True:
            execution.check_stop()
            receipt=job_events.get(pipe["event_id"])
            if receipt is None:raise RuntimeError("Training receipt disappeared")
            if receipt["status"]!="pending":break
            execution.stop_flag.wait(.15)
        if receipt["status"]!="completed":
            if receipt["status"] in ("stopped","cancelled","interrupted"):raise GraphStopped(receipt.get("message") or receipt["status"])
            raise RuntimeError(receipt.get("message") or "Training failed")
        # A committed checkpoint is verified by the existing worker upload
        # protocol. Resolve it by exact run ID, never by the active model.
        anchor=artifacts.resolve(rid+":trunk")[0]
        if pipe.get("graph_context",{}).get("assignment"):
            from corpus_store import hash_file
            folder=training.run_dir_for(rid)
            meta=training.load_run_meta(rid)
            if hash_file(folder/"trunk.pt")[0]!=meta.get("graph_anchor_sha256"):
                raise ValueError("The sealed public reference changed after specialist training")
            # Match every specialist to its exact committed stage receipt.
            receipts=job_events.training_receipts_for_pipeline(rid,pipe["id"])
            files={}
            assignment=pipe["graph_context"]["assignment"]
            for i,worker in enumerate(assignment["experts"]):
                path=folder/f"expert{i}.pt"
                matches=[r for r in receipts if r.get("type")=="expert" and r.get("slot")==i and r.get("node")==worker and r.get("status")=="completed"]
                if not path.is_file() or path.is_symlink() or len(matches)!=1:
                    raise ValueError("Missing specialist checkpoint or exact completed receipt")
                digest=hash_file(path)[0]
                if matches[0].get("checkpoint_sha256")!=digest:
                    raise ValueError("Specialist checkpoint differs from its committed worker receipt")
                files[path.name]=digest
            return {"checkpoint":{"kind":"flexolmo-checkpoint-set","reference":anchor,
                                   "expert_sha256":files,"run_id":rid,"dense":False}}
        return {"checkpoint":anchor}


def _run_recipe(ex,key,inputs):
    return ex.plan["plans"][key]["outputs"]


def _run_train(ex,key,inputs):
    recipe=ex.plan["plans"][key]["recipe"]
    if recipe.get("prepared_data") is not None:
        actual=inputs["tokens"]
        graph_data_jobs.inspect_prepared(actual)
        planned=recipe["prepared_data"]
        if not planned.get("pending") and actual!=planned:
            raise ValueError("Prepared training artifact changed since preflight")
        if planned.get("pending") and ({k:v for k,v in actual["recipe"].items() if k not in ("ref","allow_partial")}!={k:v for k,v in planned["recipe"].items() if k not in ("ref","allow_partial")}):
            raise ValueError("Prepared training recipe changed since preflight")
        finalized=_compile_train(ex.plan["nodes"],ex.plan["links"],key,inputs)
        if not finalized["ready"]:raise ValueError(finalized["errors"][0]["message"])
        if finalized["assignment"]!=recipe["assignment"]:raise ValueError("Worker assignment changed since preflight")
        recipe=finalized
    # A reusable context stays a policy; actual worker selection is refreshed
    # at each dispatch so a former preflight candidate is never blindly used.
    assignment=None
    with state.lock:
        if recipe["training"]["experts"]:
            assignment=_resolve_flex_workers_locked(recipe["training"],recipe["execution_context"])
            if assignment!=recipe["assignment"]:raise ValueError("FlexOlmo worker assignment changed before dispatch")
            worker=assignment["reference"]
        else:
            worker=_resolve_worker_locked(recipe["training"],recipe["execution_context"],recipe.get("resume"))
    context={"workflow_id":ex.wid,"revision":ex.revision,"roles":recipe["roles"],"dataset_ref":recipe["dataset_ref"],
             "optimizer":recipe["optimizer"],"scheduler":recipe["scheduler"],"format":"checkpoint",
             "graph_event_id":ex.row["event_id"],"train_node":key,
             "execution_context":recipe["execution_context"],"worker":worker}
    if recipe.get("resume"):context["resume"]=recipe["resume"]
    if recipe.get("prepared_data"):context["prepared_data"]=recipe["prepared_data"]
    if assignment:context["assignment"]=assignment
    result=training.start_pipeline(steps=None if assignment else recipe["training"]["hyperparameters"]["steps"]["trunk"],new_run=True,
        no_merge=True,training_override=recipe["training"],graph_context=context,workflow=ex.graph,worker=worker)
    pipe=result["pipeline"]
    ex.row.update(run_id=result["run_id"],worker=worker,pipeline_id=pipe["id"],stage="trunk")
    ex.row["node_results"][key].update(run_id=result["run_id"],event_id=pipe["event_id"],training_event_id=result["trunk"].get("event_id"),
                                                  training_job_id=result["trunk"].get("job_id"),worker=worker,execution_context=recipe["execution_context"])
    if assignment:ex.row["node_results"][key]["assignment"]=assignment
    ex.persist()
    if ex.stop_flag.is_set():
        training.stop_training_jobs()
        raise GraphStopped("Graph stopped by user")
    return PendingTraining(result)


def _run_save(ex,key,inputs):
    source=inputs["checkpoint"];fmt=ex.params(key)["format"]
    # Saving a checkpoint is exposing the verified, immutable checkpoint
    # already committed by the worker. Safetensors is a distinct export step.
    if fmt=="checkpoint":
        artifacts.inspect_artifact(source)
        ref=source
    else:
        rid=source["run_id"]
        with artifacts.model_access():
            if source.get("kind")=="flexolmo-checkpoint-set":
                from corpus_store import hash_file
                artifacts.inspect_artifact(source["reference"])
                folder=training.run_dir_for(rid)
                meta=training.load_run_meta(rid)
                if hash_file(folder/"trunk.pt")[0]!=meta.get("graph_anchor_sha256"):
                    raise ValueError("Sealed reference changed before assembly")
                for name,digest in source["expert_sha256"].items():
                    path=folder/name
                    if not path.is_file() or path.is_symlink() or hash_file(path)[0]!=digest:
                        raise ValueError("Specialist checkpoint changed before assembly")
            else:artifacts.inspect_artifact(source)
            if not (training.run_dir_for(rid)/"merged.safetensors").is_file():
                training._assert_run_corpus_unchanged(rid,training.load_run_meta(rid)["training"])
                with state.lock:
                    eid=job_events.begin("merge",run_id=rid,type="merge",dense=source.get("kind")!="flexolmo-checkpoint-set")
                    state.merge_running=True;state.merge_event_id=eid
                ex.row["node_results"][key].update(run_id=rid,validation_event_id=eid)
                ex.persist()
                training.merge_job(rid,eid)
                r=job_events.get(eid)
                if not r or r["status"]!="completed":raise RuntimeError((r or {}).get("message","Save Model export failed"))
            ref=artifacts.resolve(rid+":merged")[0]
    ex.row["artifact"]=ref["filename"]
    return {"artifact":ref}


def _run_load(ex,key,inputs):
    ref=ex.plan["plans"][key]["outputs"]["artifact"]
    artifacts.inspect_artifact(ref)
    return {"artifact":ref}


def _run_merge(ex,key,inputs):
    ref=artifacts.merge(inputs["a"],inputs["b"],ex.params(key)["weight_b"],
        {"workflow_id":ex.wid,"revision":ex.revision,"node":key,"event_id":ex.row["event_id"]})
    ex.row["artifact"]=ref["filename"]
    return {"artifact":ref}


def _run_download(ex,key,inputs):
    ref=inputs["artifact"];artifacts.inspect_artifact(ref)
    ex.row["node_results"][key]["download"]=ref
    return {}


def _run_inference(ex,key,inputs):
    params=ex.params(key)
    result=artifacts.generate(inputs["artifact"],params)
    ex.row["node_results"][key].update(input_artifact=inputs["artifact"],inference=result,
        prompt_excerpt=eventlog.clean_text(params["prompt"],300,(state.TOKEN,state.BROKER_TOKEN)),
        temperature=params["temperature"])
    return {"text":result["continuation"]}


RUNNERS={
    **graph_data_jobs.RUNNERS,
    **dict.fromkeys(RECIPE_OPERATIONS,_run_recipe),
    "tns-dataset":graph_data_jobs.run_library,
    "tns-prepared-dataset":graph_data_jobs.run_prepared_library,
    "tns-train":_run_train,
    "tns-posttrain-data":postgraph.run_data,
    "tns-posttrain-update":_run_recipe,
    "tns-posttrain":postgraph.run_train,
    "tns-lora-adapter":postgraph.run_adapter,
    "tns-load-adapter":postgraph.run_load_adapter,
    "tns-compose-lora":postgraph.run_compose,
    "tns-download-adapter":postgraph.run_download_adapter,
    "tns-save-model":_run_save,
    "tns-load-training-checkpoint":_run_recipe,
    "tns-load-model":_run_load,
    "tns-merge-models":_run_merge,
    "tns-download-model":_run_download,
    "tns-inference":_run_inference,
}


class Execution:
    def __init__(self,graph,wid,revision,plan):
        self.root=_root_key();self.graph=graph;self.wid=wid;self.revision=revision;self.plan=plan
        self.values={};self.index=0;self.deferred=None;self.stop_flag=threading.Event()
        self.row={"workflow_id":wid,"revision":revision,"run_id":None,"worker":None,"stage":"preparing",
                  "artifact":None,"node_results":{k:{"status":"queued","operation":plan["nodes"][k]["operation"],"label":plan["nodes"][k]["label"]} for k in plan["order"]}}
        self.row["event_id"]=job_events.begin("graph",workflow_id=wid,job_id="graph-"+uuid.uuid4().hex,
                                             total_stages=len(plan["order"]),node="Coordinator")
        self.persist()

    def persist(self):
        if self.root!=_root_key():raise GraphStopped("Workspace changed")
        _record(self.wid,copy.deepcopy(self.row))

    def check_stop(self):
        if self.stop_flag.is_set() or self.root!=_root_key():raise GraphStopped("Graph stopped by user or workspace changed")

    def params(self,key):return self.plan["nodes"][key]["params"]

    def next_key(self):return self.plan["order"][self.index] if self.index<len(self.plan["order"]) else None

    def step(self,prime=False):
        self.check_stop()
        key=self.next_key()
        if key is None:return False
        op=self.plan["nodes"][key]["operation"]
        if prime and op not in RECIPE_OPERATIONS and op!="tns-train":return False
        if self.deferred:
            if prime:return False
            output=self.deferred.wait(self)
            self.deferred=None
        else:
            self.row["stage"]=op;self.row["current_node"]=key
            self.row["node_results"][key]["status"]="running"
            if key in self.plan["placements"]:
                placement=self.plan["placements"][key]
                self.row["node_results"][key].update(placement)
                self.row["worker"]=placement["worker"]
            self.persist()
            inputs={p:self.values[v[0]][v[1]] for p,v in self.plan["links"][key].items() if v}
            output=RUNNERS[op](self,key,inputs)
            if isinstance(output,PendingTraining):
                self.deferred=output
                if prime:return False
                output=output.wait(self);self.deferred=None
        if set(output)!=set(nodetorch.ports(self.plan["nodes"][key])[1]):
            raise RuntimeError("Native runner did not provide its declared outputs")
        self.values[key]=output
        row=self.row["node_results"][key];row["status"]="completed"
        if op not in RECIPE_OPERATIONS or op in ("tns-dataset","tns-prepared-dataset"):row["outputs"]=output
        self.index+=1;self.persist()
        return True

    def finish(self,status,message):
        if self.root!=_root_key():return
        key=self.next_key()
        if status!="completed":
            if key and self.row["node_results"][key]["status"]=="running":
                self.row["node_results"][key].update(status=status,message=message)
            for result in self.row["node_results"].values():
                if result["status"]=="queued":result.update(status="skipped",message="Graph did not reach this operation")
        self.row.update(stage="done" if status=="completed" else status,current_node=None,message=message)
        self.persist()
        job_events.finish(self.row["event_id"],status,run_id=self.row.get("run_id"),
                          message=message,completed_stages=self.index)
        state.event("Graph",message,"INFO" if status=="completed" else "WARN")

    def run(self):
        try:
            while self.step():pass
            self.finish("completed","Graph completed")
        except GraphStopped as ex:self.finish("stopped",str(ex))
        except Exception as ex:self.finish("failed",str(ex)[:500])
        finally:
            with _journal_lock:
                if _active.get(self.root) is self:_active.pop(self.root,None)


def start(graph,workflow_id,revision):
    with _launch_lock:
        plan=compile_graph(graph)
        if not plan["ready"]:return plan
        ex=Execution(graph,workflow_id,revision,plan)
        with _journal_lock:_active[ex.root]=ex
        try:
            # Prime only cheap recipe nodes and queue the first training job
            # synchronously, keeping the existing immediate job contract.
            while ex.step(prime=True):pass
            threading.Thread(target=ex.run,daemon=True,name="tns-graph").start()
        except Exception as err:
            ex.finish("failed",str(err)[:500])
            with _journal_lock:_active.pop(ex.root,None)
            return {"ready":False,"errors":[{"node":ex.next_key() or "","message":str(err)}]}
        return {"ready":True,"run":latest(workflow_id),"pipeline":training.pipeline_snapshot() if ex.row.get("pipeline_id") else None,
                "event_id":ex.row["event_id"]}


def request_stop():
    ex=_active_for_root()
    if ex:
        ex.stop_flag.set()
        return True
    return False


def output_for(workflow_id,event_id,node,field):
    # Exact receipt + node, no arbitrary model/path overrides through this API.
    row=latest(workflow_id,event_id)
    if not row or row.get("event_id")!=event_id:
        raise ValueError("Graph result has changed; reload the current execution")
    result=row.get("node_results",{}).get(node,{})
    if result.get("status")!="completed" or field not in result:
        raise ValueError("This node has no completed "+field+" result")
    return result[field]


def live_receipts():
    with _journal_lock:
        ex=_active.get(_root_key())
        if not ex:return {}
        row=job_events.graph_snapshot(ex.wid)
        if not row:return {}
    return {row["event_id"]:{"status":"running","phase":row["stage"],
        "completed_stages":sum(v["status"]=="completed" for v in row["node_results"].values()),
        "run_id":row.get("run_id"),"node":row.get("worker","Coordinator")}}
