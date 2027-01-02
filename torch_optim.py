"""Native worker optimizer/scheduler adapters.

No graph registry or UI contracts.
"""
import inspect
import json
from functools import lru_cache

GRAPH_PROTOCOL = 14
GRAPH_RESUME_PROTOCOL = 15
GRAPH_POSTTRAIN_PROTOCOL = 16
GRAPH_FLEXOLMO_PROTOCOL = 17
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
