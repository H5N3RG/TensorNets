"""Portable merged snapshot and byte-level autoregressive inference."""
import json
import math
import os
import tempfile
import time
from pathlib import Path
import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file
import core

ARCH = {"d":core.D,"layers":core.LAYERS,"heads":core.HEADS,"context":core.CTX,"expert_widths":core.WIDTHS,"vocab":256}
FORMAT = 'tensornets-nursery-v1'


def export_merged(path,trunk,slots,experts,router):
    """Store the exact accepted experts and trained router, independently of run/*.pt."""
    if len(slots)!=len(experts) or len(set(slots))!=len(slots) or any(s not in range(3) for s in slots):
        raise ValueError('Ungültige Expertenslots')
    if bool(router is not None)!=(len(slots)>1):raise ValueError('Router passt nicht zu Expertenzahl')
    tensors={}
    for prefix,module in [('trunk',trunk),*((f'experts.{s}',e) for s,e in zip(slots,experts)),*([('router',router)] if router is not None else [])]:
        tensors.update({f'{prefix}.{k}':v.detach().cpu().contiguous() for k,v in module.state_dict().items()})
    meta={'format':FORMAT,'architecture':json.dumps(ARCH,sort_keys=True),'expert_slots':json.dumps(slots),'router':json.dumps(router is not None),'created_unix':str(time.time())}
    path=Path(path);fd,temp=tempfile.mkstemp(prefix='.merged-',suffix='.safetensors',dir=path.parent);os.close(fd)
    try:
        save_file(tensors,temp,metadata=meta);os.replace(temp,path)
    finally:
        if os.path.exists(temp):os.unlink(temp)
    return {'expert_slots':slots,'parameters':sum(t.numel() for t in tensors.values()),'bytes':path.stat().st_size}


def load_merged(path):
    with safe_open(str(path),framework='pt',device='cpu') as f:
        meta=f.metadata() or {}
        if meta.get('format')!=FORMAT or json.loads(meta['architecture'])!=ARCH:raise ValueError('Unbekannte oder inkompatible Modellarchitektur')
        slots=json.loads(meta['expert_slots']);has_router=json.loads(meta['router'])
        if not isinstance(slots,list) or any(type(s) is not int or s not in range(3) for s in slots) or len(set(slots))!=len(slots) or type(has_router) is not bool or has_router!=(len(slots)>1):
            raise ValueError('Ungültige Snapshot-Metadaten')
        expected=set()
        def restore(prefix,module):
            state={}
            for k in module.state_dict():
                full=f'{prefix}.{k}';expected.add(full);state[k]=f.get_tensor(full)
            module.load_state_dict(state,strict=True);return module.eval().requires_grad_(False)
        trunk=restore('trunk',core.Trunk());experts=[restore(f'experts.{s}',core.expert(s)) for s in slots]
        router=restore('router',nn.Linear(core.D,len(slots))) if has_router else None
        if set(f.keys())!=expected:raise ValueError('Snapshot enthält unerwartete Gewichte')
    return trunk,experts,router,slots


def available(run):
    models=[]
    if (run/'trunk.pt').is_file():
        models.append({'id':'trunk','label':'Stamm allein'})
        for s in range(3):
            if (run/f'expert{s}.pt').is_file():models.append({'id':f'expert{s}','label':f'Stamm + Experte {s}'})
    if (run/'merged.safetensors').is_file():models.insert(0,{'id':'merged','label':'Zusammengesetztes Modell (Safetensors)'})
    if (run/'baseline.pt').is_file():models.append({'id':'baseline','label':'Zentral trainierter Vergleich'})
    return models


def load_variant(run,model):
    if model=='merged':return load_merged(run/'merged.safetensors')
    if model=='baseline':
        m=core.unpack(nn.ModuleList([core.Trunk(),*map(core.expert,range(3)),nn.Linear(core.D,3)]),(run/'baseline.pt').read_bytes()).eval().requires_grad_(False)
        return m[0],list(m[1:4]),m[4],[0,1,2]
    if model not in ('trunk','expert0','expert1','expert2'):raise ValueError('Unbekannte Modellvariante')
    trunk=core.unpack(core.Trunk(),(run/'trunk.pt').read_bytes()).eval().requires_grad_(False)
    slots=[int(model[-1])] if model.startswith('expert') else []
    experts=[core.unpack(core.expert(i),(run/f'expert{i}.pt').read_bytes()).eval().requires_grad_(False) for i in slots]
    return trunk,experts,None,slots


def generate(run,model,prompt,max_bytes=64,temperature=.8,top_k=40,seed=42):
    if not isinstance(prompt,str) or not prompt.strip() or len(prompt.encode('utf-8'))>8192:raise ValueError('Prompt: 1–8192 UTF-8-Bytes')
    if type(max_bytes) is not int or not 1<=max_bytes<=256:raise ValueError('Ausgabelänge: 1–256 Bytes')
    if not isinstance(temperature,(int,float)) or not math.isfinite(temperature) or not 0<=temperature<=2:raise ValueError('Temperatur: 0–2')
    if type(top_k) is not int or not 0<=top_k<=256:raise ValueError('Top-k: 0–256')
    if type(seed) is not int or not 0<=seed<=2**31-1:raise ValueError('Seed: 0–2147483647')
    if model not in {m['id'] for m in available(run)}:raise ValueError('Diese Modellvariante wurde noch nicht trainiert oder gespeichert')
    trunk,experts,router,slots=load_variant(run,model)
    prompt_raw=prompt.encode('utf-8');history=list(prompt_raw[-core.CTX:]);out=[]
    rng=torch.Generator(device='cpu').manual_seed(seed);start=time.monotonic()
    with torch.inference_mode():
        for _ in range(max_bytes):
            x=torch.tensor([history[-core.CTX:]],dtype=torch.long)
            logits=core.logits(trunk,x,experts,router)[0,-1].float()
            if not torch.isfinite(logits).all():raise ValueError('Modell erzeugt ungültige Logits')
            if temperature==0:n=int(logits.argmax())
            else:
                logits=logits/temperature
                if top_k:
                    values,indices=torch.topk(logits,top_k);n=int(indices[torch.multinomial(values.softmax(-1),1,generator=rng)].item())
                else:n=int(torch.multinomial(logits.softmax(-1),1,generator=rng).item())
            out.append(n);history.append(n)
    return {'model':model,'expert_slots':slots,'continuation':bytes(out).decode('utf-8',errors='replace'),'generated_bytes':len(out),'context_bytes':core.CTX,'prompt_truncated':len(prompt_raw)>core.CTX,'seconds':round(time.monotonic()-start,3),'seed':seed}
