"""Declarative native operation contracts and installed Torch module families.

Native operations and explicitly trusted local package contracts share this
registry. Embedded Python source nodes remain inert designs.
"""
import copy
import inspect
import json
from functools import lru_cache
from data_recipe import PRETRAINING_DEFAULTS

GRAPH_PROTOCOL = 14
GRAPH_RESUME_PROTOCOL = 15
GRAPH_POSTTRAIN_PROTOCOL = 16
GRAPH_FLEXOLMO_PROTOCOL = 17
CORE = {
    "tns-dataset": dict(label="Dataset Library · Original",category="Data",role="init",inputs={},outputs={"dataset":"RawDataset"},params={"ref":"","token_budget":80000000,"token_budget_mode":"up_to","validation_fraction":0.05,"seed":0,"allow_partial":False}),
    "tns-tokenizer": dict(label="Prepared tokens / tokenizer (legacy)",category="Data",role="operation",legacy=True,inputs={"dataset":"RawDataset"},outputs={"tokens":"PreparedDataset","tokenizer":"Tokenizer"},params={"type":"byte","vocab_size":256}),
    "tns-acquire-data": dict(label="Acquire Dataset",category="Data",role="exit",inputs={"pool":"WorkerPool"},outputs={"dataset":"RawDataset"},params={"source_id":"","target_bytes":64000000,"download_bytes":0,"unlimited":False,"allow_partial":False,"resume_id":""}),
    "tns-prepare-data": dict(label="Prepare Dataset",category="Data",role="exit",inputs={"dataset":"RawDataset","pool":"WorkerPool"},optional_inputs=["pool"],outputs={"tokens":"PreparedDataset","tokenizer":"Tokenizer"},params={**PRETRAINING_DEFAULTS,"deduplicate":False},choices={"tokenizer_type":[{"value":"byte","label":"Byte"},{"value":"bpe","label":"BPE"}],"token_budget_mode":[{"value":"up_to","label":"Up to budget"},{"value":"exact","label":"Exact budget"}]}),
    "tns-prepared-dataset": dict(label="Dataset Library · Prepared",category="Data",role="init",inputs={},outputs={"tokens":"PreparedDataset","tokenizer":"Tokenizer"},params={"preparation_id":"","preparation_sha256":""}),
    "tns-model": dict(label="Causal LM architecture",category="Model",role="operation",inputs={"tokenizer":"Tokenizer"},outputs={"model":"Model"},params={"architecture":"qwen3","d_model":128,"n_layers":2,"n_heads":4,"n_kv_heads":2,"ctx_len":128,"ffn_mult":4,"grad_checkpointing":False,"specialist_count":2,"flex_top_k":2},choices={"architecture":[{"value":"qwen3","label":"Qwen3 Dense"},{"value":"modern","label":"Native Dense"},{"value":"flexolmo","label":"FlexOlmo"}]}),
    "torch-optimizer": dict(label="Optimizer",category="Torch",role="operation",inputs={"model":"Model"},outputs={"optimizer":"Optimizer"},params={"implementation":"AdamW","options":{"lr":0.0003}}),
    "torch-scheduler": dict(label="Learning rate scheduler",category="Torch",role="operation",inputs={"optimizer":"Optimizer"},outputs={"scheduler":"Scheduler"},params={"implementation":"None","options":{}}),
    "tns-worker-pool": dict(label="Worker Pool",category="Network",role="init",inputs={},outputs={"pool":"WorkerPool"},params={"workers":[]}),
    "tns-distribution": dict(label="Distribution Strategy",category="Network",role="operation",inputs={"pool":"WorkerPool"},optional_inputs=["pool"],outputs={"execution":"ExecutionContext"},params={"strategy":"single","reference_worker":"","expert_workers":[]},choices={"strategy":[{"value":"single","label":"Single worker"},{"value":"coordinator","label":"Coordinator only"},{"value":"flexolmo","label":"FlexOlmo independent specialists"}]}),
    "tns-train": dict(label="Causal LM training",category="Training",role="operation",inputs={"tokens":"PreparedDataset","model":"Model","optimizer":"Optimizer","scheduler":"Scheduler","execution":"ExecutionContext","resume":"TrainingCheckpoint"},optional_inputs=["execution","resume"],outputs={"checkpoint":"Checkpoint"},params={"steps":200,"batch_size":4,"grad_accum_steps":1,"grad_clip":1.0,"eval_rounds":10,"eval_batch_size":4,"expert_steps":200,"expert_batch_size":4}),
    # A terminal-capable operation is not necessarily a sink: saving creates a
    # reusable model artifact with a pinned architecture and tokenizer.
    "tns-save-model": dict(label="Save Model",category="Model",role="exit",inputs={"checkpoint":"Checkpoint","execution":"ExecutionContext"},optional_inputs=["execution"],outputs={"artifact":"ModelArtifact"},params={"format":"safetensors"}),
    "tns-load-training-checkpoint": dict(label="Load Training Checkpoint",category="Training",role="init",inputs={},outputs={"checkpoint":"TrainingCheckpoint"},params={"model_ref":""}),
    "tns-posttrain-data": dict(label="Prepare Posttraining Data",category="Data",role="exit",inputs={"base":"ModelArtifact","dataset":"RawDataset","execution":"ExecutionContext"},optional_inputs=["execution"],outputs={"prepared":"PosttrainingData","model":"Model"},params={"objective":"sft","sequence_length":0,"token_budget":80000000,"token_budget_mode":"up_to","validation_fraction":0.05,"seed":0},choices={"objective":[{"value":"sft","label":"Supervised fine-tuning"},{"value":"continued","label":"Continued pretraining"}]}),
    "tns-posttrain-update": dict(label="Weight Update Strategy",category="Training",role="init",inputs={},outputs={"update":"WeightUpdate"},params={"update":"full","rank":8,"alpha":16,"dropout":0.0,"target_modules":["q_proj","v_proj"]},choices={"update":[{"value":"full","label":"Full weights"},{"value":"lora","label":"LoRA (PEFT)"}]}),
    "tns-posttrain": dict(label="Posttraining",category="Training",role="exit",inputs={"prepared":"PosttrainingData","update":"WeightUpdate","optimizer":"Optimizer","scheduler":"Scheduler","execution":"ExecutionContext"},optional_inputs=["execution"],outputs={"artifact":"ModelArtifact"},params={"steps":100,"batch_size":2,"grad_accum_steps":1,"grad_clip":1.0,"eval_rounds":10,"eval_batch_size":2}),
    "tns-lora-adapter": dict(label="Extract LoRA Adapter",category="Model",role="operation",inputs={"artifact":"ModelArtifact"},outputs={"adapter":"AdapterArtifact"},params={}),
    "tns-load-adapter": dict(label="Load LoRA Adapter",category="Model",role="init",inputs={},outputs={"adapter":"AdapterArtifact"},params={"adapter_run":""}),
    "tns-compose-lora": dict(label="Compose LoRA Adapter",category="Model",role="exit",inputs={"adapter":"AdapterArtifact","execution":"ExecutionContext"},optional_inputs=["execution"],outputs={"artifact":"ModelArtifact"},params={}),
    "tns-download-adapter": dict(label="Download LoRA Adapter",category="Output",role="exit",inputs={"adapter":"AdapterArtifact"},outputs={},params={}),
    "tns-load-model": dict(label="Load Saved Model",category="Model",role="init",inputs={},outputs={"artifact":"ModelArtifact"},params={"model_ref":""}),
    "tns-merge-models": dict(label="Merge Models (linear)",category="Model",role="exit",inputs={"a":"ModelArtifact","b":"ModelArtifact","execution":"ExecutionContext"},optional_inputs=["execution"],outputs={"artifact":"ModelArtifact"},params={"weight_b":0.5}),
    "tns-download-model": dict(label="Download Model",category="Output",role="exit",inputs={"artifact":"ModelArtifact"},outputs={},params={}),
    "tns-inference": dict(label="Inference Playground",category="Inference",role="exit",inputs={"artifact":"ModelArtifact","execution":"ExecutionContext"},optional_inputs=["execution"],outputs={"text":"Text"},params={"prompt":"The sun rises", "max_tokens":64,"temperature":0.8,"top_k":40,"top_p":1.0,"seed":42}),
}

def context_workers(execution,available,local_name):
    """One placement order for all native compute operations."""
    from tensornets.network import worker_pool
    if execution["strategy"]=="flexolmo":
        raise ValueError("FlexOlmo distribution requires a compatible FlexOlmo trainer")
    wanted=["local"] if execution["strategy"]=="coordinator" else execution["workers"]
    return worker_pool.select_names(wanted,available,local_name=local_name)


# Exceptions are capability constraints, not a menu of optimizer names. These
# need closures, sparse parameters, arbitrary callbacks, metrics, or nested
# scheduler objects, which the causal-LM step contract does not supply.
_EXCLUDED_OPTIMIZERS = {"LBFGS", "SparseAdam", "Muon"}
_EXCLUDED_SCHEDULERS = {"LambdaLR","MultiplicativeLR","ReduceLROnPlateau",
                        "SequentialLR","ChainedScheduler","SWALR","CyclicLR"}

@lru_cache(maxsize=2)
def family(kind):
    import torch
    if kind=="optimizer":
        module, base, skip, first = torch.optim, torch.optim.Optimizer, _EXCLUDED_OPTIMIZERS, "params"
    elif kind=="scheduler":
        module, base, skip, first = torch.optim.lr_scheduler, torch.optim.lr_scheduler.LRScheduler, _EXCLUDED_SCHEDULERS, "optimizer"
    else: raise ValueError("Unknown Torch family")
    rows={}
    if kind=="scheduler":rows["None"]={"defaults":{},"required":[],"parameters":[]}
    for name,obj in sorted(vars(module).items()):
        if name.startswith("_") or name in skip or obj is base or not inspect.isclass(obj) or not issubclass(obj,base):
            continue
        if not obj.__module__.startswith("torch.optim"):continue
        try:
            sig=inspect.signature(obj)
            step=inspect.signature(obj.step)
            if any(p.default is inspect.Parameter.empty and p.name not in ("self",) and p.kind not in (p.VAR_KEYWORD,p.VAR_POSITIONAL) for p in step.parameters.values()):
                continue
            defaults,required,parameters={},[],[]
            for p in sig.parameters.values():
                if p.name==first or p.kind in (p.VAR_KEYWORD,p.VAR_POSITIONAL):continue
                if p.name in ("last_epoch","differentiable"):continue
                parameters.append(p.name)
                if p.default is p.empty:required.append(p.name)
                else:
                    try:defaults[p.name]=json.loads(json.dumps(p.default,allow_nan=False))
                    except (ValueError,TypeError):pass
            rows[name]={"defaults":defaults,"required":required,"parameters":parameters}
        except (ValueError,TypeError):continue
    return rows

def catalog():
    out=copy.deepcopy(CORE)
    from tensornets.extensions.references import FORKABLE,contract
    for op,service in FORKABLE.items():
        out[op]["forkable"]=True
        out[op]["fork_parameters"]=list(contract(service)["params"])
    for op, kind in (("torch-optimizer","optimizer"),("torch-scheduler","scheduler")):
        out[op]["variants"]=family(kind)
    return out

def make_optimizer(params, spec):
    import torch
    name=spec.get("implementation");options=spec.get("options")
    row=family("optimizer").get(name)
    if row is None or not isinstance(options,dict) or set(options)-set(row["parameters"]):
        raise ValueError("Unsupported optimizer or optimizer parameters")
    if set(row["required"])-set(options):raise ValueError("Missing optimizer parameters: "+", ".join(sorted(set(row["required"])-set(options))))
    return getattr(torch.optim,name)(params,**options)

def make_scheduler(opt, spec, steps):
    import torch
    name=spec.get("implementation");options=spec.get("options")
    row=family("scheduler").get(name)
    if row is None or not isinstance(options,dict) or set(options)-set(row["parameters"]):
        raise ValueError("Unsupported scheduler or scheduler parameters")
    if name=="None":return None
    options=dict(options)
    if name=="OneCycleLR":options.setdefault("total_steps",steps)
    if set(row["required"])-set(options):raise ValueError("Missing scheduler parameters: "+", ".join(sorted(set(row["required"])-set(options))))
    return getattr(torch.optim.lr_scheduler,name)(opt,**options)

def probe(optimizer,scheduler,steps):
    import torch
    parameter=torch.nn.Parameter(torch.ones(2))
    try:opt=make_optimizer([parameter],optimizer)
    except Exception as ex:raise ValueError("Optimizer: "+str(ex)) from ex
    effective={k:opt.param_groups[0][k] for k in ("lr","weight_decay") if k in opt.param_groups[0]}
    try:sched=make_scheduler(opt,scheduler,steps)
    except Exception as ex:raise ValueError("Scheduler: "+str(ex)) from ex
    parameter.grad=torch.ones_like(parameter)
    try:opt.step()
    except Exception as ex:raise ValueError("Optimizer: "+str(ex)) from ex
    try:
        if sched:sched.step()
    except Exception as ex:raise ValueError("Scheduler: "+str(ex)) from ex
    return effective
