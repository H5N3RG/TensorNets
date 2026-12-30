"""Small-scale FlexOlmo adapter for TNS's asynchronous artifact protocol.

Architecture: upstream transformers FlexOlmoForCausalLM. Training adapts
FlexOlmo (Shi et al., 2025, §3.3) to ordinary local Torch workers:
one public FFN per layer, a frozen public router row, a separately trained
specialist FFN and router row, additive nonpositive bias, sparse top-k merge.
Domain router initialization uses local seed-layer activation centroids instead
of the paper's separate GritLM encoder. No central routing optimization.

Sources: https://arxiv.org/abs/2507.07024 and
https://github.com/allenai/FlexOlmo (Apache-2.0, rev 65e9b46b43ecb6ae66995b9d97b375c4b4dfd70c).
"""
import hashlib
import random
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F
import architecture


class ExpertLayer(nn.Module):
    def __init__(self, d, f):
        super().__init__()
        self.gate_up = nn.Parameter(torch.zeros(2*f, d))
        self.down = nn.Parameter(torch.zeros(d, f))
        self.route = nn.Parameter(torch.zeros(d))
        self.bias = nn.Parameter(torch.tensor(-0.02))


class Specialist(nn.Module):
    """Only specialist parameters and immutable seed identity travel."""
    def __init__(self, model):
        super().__init__()
        d=model["d_model"]
        self.layers=nn.ModuleList(ExpertLayer(d,d*model["ffn_mult"]) for _ in range(model["n_layers"]))
        self.register_buffer("anchor_id",torch.zeros(32,dtype=torch.uint8))

    @torch.no_grad()
    def initialize(self, anchor, batches):
        vectors=anchor.centroids(batches)
        self.anchor_id.copy_(anchor.anchor_id)
        for i,(layer,src) in enumerate(zip(self.layers,anchor.blocks)):
            layer.gate_up.copy_(src.mlp.experts.gate_up_proj[0])
            layer.down.copy_(src.mlp.experts.down_proj[0])
            layer.route.copy_(vectors[i])


class Anchor(nn.Module):
    def __init__(self, model):
        super().__init__()
        from transformers import FlexOlmoConfig, FlexOlmoForCausalLM
        self.ctx_len=model["ctx_len"]
        self.top_k=model["flex_top_k"]
        self.model=FlexOlmoForCausalLM(FlexOlmoConfig(**architecture.flexolmo_config(model)))
        self.register_buffer("anchor_id",torch.zeros(32,dtype=torch.uint8))

    @property
    def blocks(self):
        return self.model.model.layers

    @torch.no_grad()
    def centroids(self,batches):
        sums=[None]*len(self.blocks)
        handles=[]
        def collect(i):
            def hook(module,args):
                h=args[0].detach().float().reshape(-1,args[0].shape[-1])
                v=h.sum(0)
                sums[i]=v if sums[i] is None else sums[i]+v
            return hook
        for i,block in enumerate(self.blocks):
            handles.append(block.mlp.register_forward_pre_hook(collect(i)))
        try:
            for x in batches:self(x)
        finally:
            for handle in handles:handle.remove()
        if any(s is None for s in sums):raise ValueError("No router calibration examples")
        # Set the same scale for public and specialist scores; keep relative
        # direction of each local domain. Only the public row is frozen.
        return [F.normalize(s,dim=0)*(.02*s.numel()**.5) for s in sums]

    @torch.no_grad()
    def seal(self,batches):
        for block,vector in zip(self.blocks,self.centroids(batches)):
            block.mlp.gate.weight[0].copy_(vector)
        self.anchor_id.copy_(self.identity())

    @torch.no_grad()
    def identity(self):
        h=hashlib.sha256()
        for name,value in sorted(self.model.state_dict().items()):
            h.update(name.encode())
            h.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        return torch.tensor(list(h.digest()),dtype=torch.uint8,device=self.anchor_id.device)

    def verify_identity(self):
        if not torch.equal(self.anchor_id,self.identity()):
            raise ValueError("FlexOlmo public anchor checkpoint failed identity verification")

    def verify_specialist(self,expert):
        if not torch.equal(self.anchor_id,expert.anchor_id) or not bool(self.anchor_id.any()):
            raise ValueError("FlexOlmo specialist belongs to a different or unsealed public anchor")

    def forward(self,x,experts=(),*,train_pair=False):
        if not experts:
            return self.model(input_ids=x,use_cache=False).logits
        for expert in experts:self.verify_specialist(expert)
        # Reuse the official decoder, norm, attention and LM head. Only replace
        # the per-layer expert dispatch for this call so gradients flow into
        # the private slices without allocating or optimizing the public ones.
        # TNS serializes access to models. FlexOlmo checkpoint recomputation is
        # disabled until a persistent recomputation-safe dispatch is available.
        k=1 if train_pair else min(self.top_k,len(experts)+1)
        aux=[] if train_pair else None
        if train_pair and len(experts)!=1:raise ValueError("Train exactly one local specialist")
        with self.dispatch(experts,k,aux):
            logits=self.model(input_ids=x,use_cache=False).logits
        return (logits,torch.stack(aux).mean()) if train_pair else logits

    @contextmanager
    def dispatch(self,experts,k,aux):
        saved=[]
        try:
            for i,block in enumerate(self.blocks):
                mlp=block.mlp
                previous=mlp.forward
                saved.append((mlp,previous))
                parts=[expert.layers[i] for expert in experts]
                mlp.forward=lambda h,base=mlp,parts=parts: coordinated_mlp(base,parts,h,k,aux)
            yield
        finally:
            for mlp,previous in saved:mlp.forward=previous


def coordinated_mlp(base,parts,h,k,aux=None):
    """Same gated FFN semantics as upstream FlexOlmo, sparse token dispatch.

    Public parameters are used directly; the coordinator never averages or
    overwrites them. Private router rows are compared to one shared reference.
    """
    shape=h.shape
    x=h.reshape(-1,shape[-1])
    rows=torch.cat([base.gate.weight,*[p.route[None] for p in parts]],dim=0)
    bias=torch.cat([x.new_zeros(1),torch.stack([p.bias.clamp(max=0) for p in parts]).to(x.dtype)])
    scores=F.linear(x,rows).float()+bias.float()
    probs=scores.softmax(-1)
    weights,indices=probs.topk(k,dim=-1)
    if aux is not None:
        # Released FlexOlmo local recipe uses load-balancing and router z loss.
        freq=F.one_hot(indices,num_classes=len(parts)+1).float().mean((0,1))
        aux.append(.01*(len(parts)+1)*(freq*probs.mean(0)).sum()+.001*scores.logsumexp(-1).square().mean())
    # No renormalization: top-1 still has a useful routing gradient.
    out=torch.zeros_like(x)
    for i in range(len(parts)+1):
        token,col=torch.where(indices==i)
        if token.numel()==0:continue
        if i==0:
            up=base.experts.gate_up_proj[0];down=base.experts.down_proj[0]
        else:
            up=parts[i-1].gate_up;down=parts[i-1].down
        a,b=F.linear(x[token],up).chunk(2,dim=-1)
        value=F.linear(F.silu(a)*b,down)*weights[token,col,None].to(x.dtype)
        out.index_add_(0,token,value.to(out.dtype))
    return out.reshape(shape)


def calibration_batches(data,ctx,dev,seed):
    # A bounded, reproducible local calibration pass, no network/peer traffic.
    import core
    rng=random.Random(seed)
    for _ in range(8):
        x,_=core.batch(data,2,rng,dev,ctx_len=ctx)
        yield x
