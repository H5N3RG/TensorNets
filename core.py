"""Model, data, checkpoint envelopes, and training loop (CPU or GPU)."""
import contextlib
import io
import math
import os
import platform
import random
import re
import time
import eventlog
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as _ckpt
import config
import architecture
import model_backends

# Legacy module-level defaults retained for backward compatibility.
D, LAYERS, HEADS, CTX = 256, 4, 4, 256
WIDTHS = [128, 384, 896]
CHECKPOINT_FORMAT = "tensornets-checkpoint-v2"


def _model_cfg(cfg=None):
    if cfg is None:
        return config.default_training()["model"]
    if "model" in cfg:
        return cfg["model"]
    return cfg


def _expert_widths(cfg=None):
    if cfg is None:
        return list(WIDTHS)
    if "experts" in cfg:
        return [e["width"] for e in cfg["experts"]]
    return list(WIDTHS)


def seed_all(seed):
    if seed is None:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight


def _swiglu_hidden(d_model, ffn_mult):
    return architecture.swiglu_hidden(d_model, ffn_mult)


class SwiGLU(nn.Module):
    def __init__(self, d_model, hidden_dim, bias=False):
        super().__init__()
        self.w_gate = nn.Linear(d_model, hidden_dim, bias=bias)
        self.w_up = nn.Linear(d_model, hidden_dim, bias=bias)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=bias)

    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


def _build_rope_cache(ctx_len, head_dim, theta=10000.0, scale=1.0):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    pos = torch.arange(ctx_len, dtype=torch.float32) / scale
    freqs = torch.outer(pos, inv_freq)
    return freqs.cos(), freqs.sin()


def _apply_rope(x, cos, sin):
    # x: (B, H, T, head_dim)
    T = x.shape[2]
    c = cos[:T].to(dtype=x.dtype).unsqueeze(0).unsqueeze(0)
    s = sin[:T].to(dtype=x.dtype).unsqueeze(0).unsqueeze(0)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)


class Block(nn.Module):
    def __init__(self, d_model=D, n_heads=HEADS, ffn_mult=4):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n1, self.n2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.qkv, self.out = nn.Linear(d_model, 3 * d_model), nn.Linear(d_model, d_model)
        ff_dim = ffn_mult * d_model
        self.ff = nn.Sequential(nn.Linear(d_model, ff_dim), nn.GELU(), nn.Linear(ff_dim, d_model))

    def forward(self, x):
        B, T, _ = x.shape
        q, k, v = (t.view(B, T, self.n_heads, -1).transpose(1, 2) for t in self.qkv(self.n1(x)).chunk(3, -1))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(a.transpose(1, 2).reshape(B, T, self.d_model))
        return x + self.ff(self.n2(x))


class ModernBlock(nn.Module):
    """Pre-RMSNorm Transformer block with RoPE, GQA, and SwiGLU."""

    def __init__(self, d_model, n_heads, n_kv_heads=None, ffn_mult=4):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads or n_heads
        self.head_dim = d_model // n_heads
        self.n_rep = n_heads // self.n_kv_heads

        self.n1 = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        self.n2 = RMSNorm(d_model)
        self.ff = SwiGLU(d_model, _swiglu_hidden(d_model, ffn_mult))

    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        h = self.n1(x)
        q = self.q_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o_proj(a.transpose(1, 2).reshape(B, T, self.d_model))
        return x + self.ff(self.n2(x))


class ModernExpert(nn.Module):
    """RMSNorm + SwiGLU residual expert with zero-initialized output projection."""

    def __init__(self, d_model, width):
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.ff = SwiGLU(d_model, width)
        nn.init.zeros_(self.ff.w_down.weight)

    def forward(self, x):
        return self.ff(self.norm(x))


def _make_norm(kind, d, eps):
    return {"layernorm": nn.LayerNorm, "rmsnorm": RMSNorm}[kind](d,eps=eps)


def _make_ff(kind, d, hidden, bias):
    if kind=="swiglu":return SwiGLU(d,hidden,bias=bias)
    activation={"gelu":nn.GELU,"relu":nn.ReLU,"silu":nn.SiLU}[kind]
    return nn.Sequential(nn.Linear(d,hidden,bias=bias),activation(),nn.Linear(hidden,d,bias=bias))


class ModularBlock(nn.Module):
    """Native registered components; layout independent of legacy state keys."""
    def __init__(self, model, component):
        super().__init__()
        d=self.d_model=model["d_model"];h=self.n_heads=model["n_heads"]
        self.head_dim=d//h;self.n_kv_heads=model.get("n_kv_heads") or h
        self.attention=component["attention"]
        self.n1=_make_norm(component["normalization"],d,component["norm_eps"])
        self.n2=_make_norm(component["normalization"],d,component["norm_eps"])
        bias=component["attention_bias"]
        if self.attention=="fused_qkv":
            self.qkv=nn.Linear(d,3*d,bias=bias)
        else:
            kv=self.n_kv_heads*self.head_dim
            self.q_proj=nn.Linear(d,d,bias=bias)
            self.k_proj=nn.Linear(d,kv,bias=bias)
            self.v_proj=nn.Linear(d,kv,bias=bias)
        self.out=nn.Linear(d,d,bias=bias)
        self.ff=_make_ff(component["activation"],d,component["ffn_hidden"],component["ffn_bias"])

    def forward(self,x,cos=None,sin=None):
        b,t,_=x.shape;h=self.n1(x)
        if self.attention=="fused_qkv":
            q,k,v=[p.view(b,t,self.n_heads,self.head_dim).transpose(1,2) for p in self.qkv(h).chunk(3,-1)]
        else:
            q=self.q_proj(h).view(b,t,self.n_heads,self.head_dim).transpose(1,2)
            k=self.k_proj(h).view(b,t,self.n_kv_heads,self.head_dim).transpose(1,2)
            v=self.v_proj(h).view(b,t,self.n_kv_heads,self.head_dim).transpose(1,2)
        if cos is not None:
            q=_apply_rope(q,cos,sin);k=_apply_rope(k,cos,sin)
        if self.attention=="gqa" and self.n_kv_heads!=self.n_heads:
            n=self.n_heads//self.n_kv_heads
            k=k.repeat_interleave(n,dim=1);v=v.repeat_interleave(n,dim=1)
        a=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x=x+self.out(a.transpose(1,2).reshape(b,t,self.d_model))
        return x+self.ff(self.n2(x))


class ModularExpert(nn.Module):
    def __init__(self,d,width,c):
        super().__init__()
        self.norm=_make_norm(c["expert_normalization"],d,c["norm_eps"])
        self.ff=_make_ff(c["expert_activation"],d,width,c["expert_bias"])
        if c["expert_zero_init"]:
            out=self.ff.w_down if isinstance(self.ff,SwiGLU) else self.ff[-1]
            nn.init.zeros_(out.weight)
            if out.bias is not None:nn.init.zeros_(out.bias)

    def forward(self,x):return self.ff(self.norm(x))


class Trunk(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        m = _model_cfg(cfg)
        self.arch_type = m.get("arch_type", "classic")
        if self.arch_type in ("qwen3","flexolmo"):raise ValueError("Create reference models via ModelFactory, not native Trunk")
        self.d_model = m["d_model"]
        self.n_layers = m["n_layers"]
        self.n_heads = m["n_heads"]
        self.n_kv_heads = m.get("n_kv_heads") or self.n_heads
        self.ctx_len = m["ctx_len"]
        self.ffn_mult = m.get("ffn_mult", 4)
        self.vocab_size = m.get("vocab_size", 256)
        self.grad_checkpointing = bool(m.get("grad_checkpointing", False))

        self.tok = nn.Embedding(self.vocab_size, self.d_model)
        if self.arch_type=="custom":
            c=architecture.resolve_components(m,m.get("components"))
            self.position_encoding=c["position_encoding"]
            nn.init.normal_(self.tok.weight,std=c["embedding_std"])
            if self.position_encoding=="learned":
                self.pos=nn.Embedding(self.ctx_len,self.d_model)
                nn.init.normal_(self.pos.weight,std=c["embedding_std"])
            elif self.position_encoding=="rope":
                cos,sin=_build_rope_cache(self.ctx_len,self.d_model//self.n_heads,c["rope_theta"],c["rope_scale"])
                self.register_buffer("rope_cos",cos,persistent=False);self.register_buffer("rope_sin",sin,persistent=False)
            self.blocks=nn.ModuleList(ModularBlock(m,architecture.layer_components(c,i)) for i in range(self.n_layers))
            self.norm=_make_norm(c["normalization"],self.d_model,c["norm_eps"])
            return
        nn.init.normal_(self.tok.weight, std=0.02)

        if self.arch_type == "modern":
            head_dim = self.d_model // self.n_heads
            cos, sin = _build_rope_cache(self.ctx_len, head_dim)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
            self.blocks = nn.ModuleList(
                ModernBlock(self.d_model, self.n_heads, self.n_kv_heads, self.ffn_mult)
                for _ in range(self.n_layers)
            )
            self.norm = RMSNorm(self.d_model)
        else:
            self.pos = nn.Embedding(self.ctx_len, self.d_model)
            nn.init.normal_(self.pos.weight, std=0.02)
            self.blocks = nn.ModuleList(Block(self.d_model, self.n_heads, self.ffn_mult) for _ in range(self.n_layers))
            self.norm = nn.LayerNorm(self.d_model)

    def forward(self, x):
        if self.arch_type=="custom":
            h=self.tok(x)
            if self.position_encoding=="learned":h=h+self.pos.weight[:x.shape[1]]
            cos=getattr(self,"rope_cos",None);sin=getattr(self,"rope_sin",None)
            for block in self.blocks:
                h=_ckpt.checkpoint(block,h,cos,sin,use_reentrant=False) if self.grad_checkpointing and self.training and h.requires_grad else block(h,cos,sin)
            return self.norm(h)
        if self.arch_type == "modern":
            h = self.tok(x)
            for b in self.blocks:
                if self.grad_checkpointing and self.training and h.requires_grad:
                    h = _ckpt.checkpoint(b, h, self.rope_cos, self.rope_sin, use_reentrant=False)
                else:
                    h = b(h, self.rope_cos, self.rope_sin)
            return self.norm(h)
        h = self.tok(x) + self.pos.weight[:x.shape[1]]
        for b in self.blocks:
            if self.grad_checkpointing and self.training and h.requires_grad:
                h = _ckpt.checkpoint(b, h, use_reentrant=False)
            else:
                h = b(h)
        return self.norm(h)


def expert(slot, cfg=None, *, width=None, d_model=None):
    m = _model_cfg(cfg)
    d = d_model if d_model is not None else m["d_model"]
    arch_type = m.get("arch_type", "classic")
    if width is None:
        widths = _expert_widths(cfg)
        if not 0 <= slot < len(widths):
            raise ValueError(f"Expert slot {slot} out of range (0..{len(widths) - 1}).")
        width = widths[slot]
    if arch_type=="custom":
        return ModularExpert(d,width,architecture.resolve_components(m,m.get("components")))
    if arch_type == "modern":
        return ModernExpert(d, width)
    mod = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, width), nn.GELU(), nn.Linear(width, d))
    nn.init.zeros_(mod[-1].weight)
    nn.init.zeros_(mod[-1].bias)
    return mod


def count_parameters(training_cfg):
    """Authoritative analytic Architecture Validator; no tensor allocation."""
    return architecture.estimate(architecture.from_training(training_cfg))


class ModelFactory:
    """Registered executable native strategy. All runtime consumers use roles.

    Legacy classes are retained as checkpoint-compatible implementations;
    preview-only architectures cannot reach this factory.
    """
    def __init__(self,training,manifest=None):
        self.training=config.validate_training(training)
        self.manifest=architecture.verify_manifest(self.training,manifest) if manifest is not None else architecture.manifest_for_training(self.training)
        self.plan=self.manifest["plan"]
        self.components=self.manifest.get("resolved_components")

    def create(self,role,slot=None,accepted=None):
        t=self.training
        if t["model"]["arch_type"]=="flexolmo":
            import flexolmo_backend
            if model_backends.transformers_version()!=architecture.TRANSFORMERS_VERSION:
                raise RuntimeError(f"FlexOlmo requires transformers=={architecture.TRANSFORMERS_VERSION}")
            if role=="trunk":return flexolmo_backend.Anchor(t["model"])
            if role=="expert" and type(slot) is int and 0<=slot<len(t["experts"]):
                return flexolmo_backend.Specialist(t["model"])
            raise ValueError("FlexOlmo has only public reference, independent specialist, and assembly roles")
        if role=="trunk":
            if t["model"]["arch_type"]=="qwen3":return model_backends.ReferenceCausalLM(t["model"])
            return Trunk(t)
        if t["model"]["arch_type"]=="qwen3":raise ValueError("Reference dense model has no expert/router/baseline roles")
        if role=="expert":
            if type(slot) is not int or not 0<=slot<len(t["experts"]):raise ValueError("Invalid expert slot")
            return expert(slot,t)
        if role=="router":
            n=len(t["experts"]) if accepted is None else accepted
            if type(n) is not int or not 2<=n<=len(t["experts"]):raise ValueError("Router needs at least two accepted experts")
            return nn.Linear(t["model"]["d_model"],n,bias=self.components["router_bias"])
        if role=="baseline":
            parts=[self.create("trunk"),*[self.create("expert",i) for i in range(len(t["experts"]))]]
            if len(t["experts"])>1:parts.append(self.create("router"))
            return nn.ModuleList(parts)
        raise ValueError(f"Unknown model module role: {role}")

    def parts(self,module):return baseline_parts(module,len(self.training["experts"]))

    def forward(self,trunk,x,experts=(),router=None):return logits(trunk,x,experts,router)


def baseline_model(cfg=None):
    if cfg is None or "model" in cfg:return ModelFactory(cfg or config.default_training()).create("baseline")
    # Compatibility for callers supplying a model-only legacy dict.
    m=_model_cfg(cfg);widths=_expert_widths(cfg)
    parts=[Trunk(cfg),*(expert(i,cfg) for i in range(len(widths)))]
    if len(widths)>1:parts.append(nn.Linear(m["d_model"],len(widths)))
    return nn.ModuleList(parts)


def baseline_parts(module, n_experts):
    trunk = module[0]
    experts = list(module[1:1 + n_experts])
    router = module[1 + n_experts] if n_experts > 1 else None
    return trunk, experts, router


def logits(trunk, x, experts=(), router=None):
    import flexolmo_backend
    if isinstance(trunk,flexolmo_backend.Anchor):
        if router is not None:raise ValueError("FlexOlmo router rows are part of each specialist")
        return trunk(x,experts)
    if isinstance(trunk,model_backends.ReferenceCausalLM):
        if experts or router is not None:raise ValueError("Reference dense models do not use TNS experts")
        return trunk(x)
    h = trunk(x)
    if experts:
        out = torch.stack([e(h) for e in experts], -2)
        g = router(h).softmax(-1) if router is not None else torch.ones_like(out[..., 0])
        h = h + (out * g[..., None]).sum(-2)
    return h @ trunk.tok.weight.T


def split(data, n=3, train_val_split=0.95, ctx_len=None):
    """Split bytes, token array, or ShardDataset into n (train, val) shards."""
    if hasattr(data, "split") and callable(data.split) and not isinstance(data, (bytes, bytearray, str)):
        return data.split(n=n, train_val_split=train_val_split, ctx_len=ctx_len)
    if type(n) is not int or n < 1:
        raise ValueError(f"Number of shards must be >= 1, got {n!r}.")
    if not 0.0 < train_val_split < 1.0:
        raise ValueError(f"train_val_split must be between 0 and 1, got {train_val_split!r}.")
    shard_len = len(data) // n
    cut = int(shard_len * train_val_split)
    val_len = shard_len - cut
    if ctx_len is not None:
        need = ctx_len + 2
        if cut < need or val_len < need:
            unit = "bytes" if isinstance(data, (bytes, bytearray)) else "tokens"
            min_total = n * int(need / min(train_val_split, 1.0 - train_val_split)) + n
            raise ValueError(
                f"Corpus ({len(data):,} {unit}) is too small for {n} shard(s) with ctx_len={ctx_len} "
                f"and train_val_split={train_val_split}: need at least {need} {unit} per train/val split "
                f"(~{min_total:,} {unit} total)."
            )
    parts = [data[i * shard_len:(i + 1) * shard_len] for i in range(n)]
    return [(p[:cut], p[cut:]) for p in parts]


def join_shards(slices):
    """Combine multiple train or val slices without copying when using ShardSlice."""
    slices = list(slices)
    if not slices:
        return b""
    first = slices[0]
    if isinstance(first, (bytes, bytearray)):
        return b"".join(slices)
    if isinstance(first, np.ndarray):
        if any(isinstance(s, np.memmap) for s in slices):
            import dataset
            return dataset.MultiSlice(dataset.ArraySlice(s) for s in slices)
        return np.concatenate(slices)
    if hasattr(first, "sample_batch"):
        import dataset
        return dataset.MultiSlice(slices)
    out = []
    for s in slices:
        out.extend(s)
    return np.asarray(out, dtype=np.int64)


def batch(data, size, rng, dev, ctx_len=CTX):
    if hasattr(data, "sample_batch"):
        return data.sample_batch(size, rng, dev, ctx_len)
    max_start = len(data) - ctx_len - 1
    if max_start <= 0:
        unit = "bytes" if isinstance(data, (bytes, bytearray)) else "tokens"
        raise ValueError(f"Data slice ({len(data)} {unit}) is too small for ctx_len={ctx_len}.")
    if isinstance(data, np.ndarray):
        arr = np.empty((size, ctx_len + 1), dtype=np.int64)
        for idx in range(size):
            off = rng.randrange(max_start)
            arr[idx] = data[off:off + ctx_len + 1]
        t = torch.from_numpy(arr).to(device=dev)
        return t[:, :-1], t[:, 1:]
    xs = [data[i:i + ctx_len + 1] for i in (rng.randrange(max_start) for _ in range(size))]
    t = torch.tensor([list(x) for x in xs], device=dev)
    return t[:, :-1], t[:, 1:]


def loss_of(fwd, data, size, rng, dev, ctx_len=CTX, precision="fp32"):
    x, y = batch(data, size, rng, dev, ctx_len=ctx_len)
    if precision in ("fp16", "bf16"):
        with autocast_context(dev, precision):
            out = fwd(x)
        pred, aux = out if isinstance(out,tuple) else (out,0)
        return F.cross_entropy(pred.flatten(0,1).float(), y.flatten())+aux
    out=fwd(x)
    pred,aux=out if isinstance(out,tuple) else (out,0)
    return F.cross_entropy(pred.flatten(0, 1), y.flatten())+aux


@torch.no_grad()
def evaluate(fwd, data, dev, n=20, batch_size=8, ctx_len=CTX, seed=0, precision="fp32"):
    rng = random.Random(seed)
    precision, _ = resolve_precision(precision, dev)
    return sum(loss_of(fwd, data, batch_size, rng, dev, ctx_len=ctx_len, precision=precision).item() for _ in range(n)) / n


def lr_at_step(step, total_steps, base_lr, warmup_steps=0, min_lr_ratio=1.0):
    """Linear warmup + cosine LR decay; constant base_lr when warmup_steps=0 and min_lr_ratio=1.0."""
    if warmup_steps <= 0 and min_lr_ratio >= 1.0:
        return float(base_lr)
    if warmup_steps > 0 and step <= warmup_steps:
        return float(base_lr) * (step / warmup_steps)
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, (step - warmup_steps) / decay_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(base_lr) * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def _cpu_opt_state(opt_state):
    """Move optimizer state tensors to CPU for portable checkpoint serialization."""
    out = {"param_groups": opt_state["param_groups"], "state": {}}
    for pid, st in opt_state["state"].items():
        out["state"][pid] = {
            k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
            for k, v in st.items()
        }
    return out



def _cpu_tree(value):
    """Portable tensor-bearing optimizer/scheduler/AMP state."""
    if isinstance(value,torch.Tensor):return value.detach().cpu()
    if isinstance(value,dict):return {k:_cpu_tree(v) for k,v in value.items()}
    if isinstance(value,tuple):return tuple(_cpu_tree(v) for v in value)
    if isinstance(value,list):return [_cpu_tree(v) for v in value]
    return value


def graph_checkpoint_state(meta, recipe=None):
    """Only complete, versioned graph continuation checkpoints are resumable."""
    if not isinstance(meta,dict) or not isinstance(meta.get("graph_state"),dict):
        raise ValueError("Checkpoint lacks protocol-15 graph continuation state; train and commit with an updated Worker first")
    g=meta["graph_state"]
    required={"version","recipe","data_identity","device_type","precision","torch_version",
              "scheduler_state_dict","scaler_state_dict","batch_rng","torch_rng","accelerator_rng"}
    if set(g)!=required or g["version"]!=1 or type(meta.get("step")) is not int or meta["step"]<1 or not isinstance(meta.get("optimizer_state_dict"),dict):
        raise ValueError("Checkpoint has incomplete graph continuation state")
    if g["device_type"] not in ("cpu","cuda"):
        raise ValueError("Graph checkpoint continuation is currently supported on CPU/CUDA workers only")
    if not isinstance(g["recipe"],dict) or set(g["recipe"])!={"optimizer","scheduler"}:
        raise ValueError("Checkpoint recipe is invalid")
    if recipe is not None and g["recipe"]!={k:recipe[k] for k in ("optimizer","scheduler")}:
        raise ValueError("Checkpoint optimizer/scheduler recipe does not match the graph")
    name=g["recipe"]["scheduler"]["implementation"]
    if name=="OneCycleLR":
        raise ValueError("OneCycleLR continuation is not supported: its saved total-step horizon cannot be extended")
    if (name=="None" and g["scheduler_state_dict"] is not None) or (name!="None" and not isinstance(g["scheduler_state_dict"],dict)):
        raise ValueError("Checkpoint scheduler state is missing or incompatible")
    if not isinstance(g["batch_rng"],tuple) or not isinstance(g["torch_rng"],torch.Tensor) or (g["device_type"]=="cuda" and not isinstance(g["accelerator_rng"],torch.Tensor)):
        raise ValueError("Checkpoint RNG state is incomplete")
    if not isinstance(g["data_identity"],dict) or g["data_identity"].get("kind") not in ("raw-byte","prepared-tokens"):
        raise ValueError("Checkpoint data identity cannot be verified for continuation")
    return g


def _graph_state(opt,scheduler,scaler,rng,dev,precision,recipe):
    device=device_type(dev)
    return {
        "version":1,"recipe":{k:recipe[k] for k in ("optimizer","scheduler")},
        "data_identity":recipe["data_identity"],
        "device_type":device,"precision":precision,"torch_version":str(torch.__version__),
        "scheduler_state_dict":_cpu_tree(scheduler.state_dict()) if scheduler is not None else None,
        "scaler_state_dict":_cpu_tree(scaler.state_dict()) if scaler is not None else None,
        "batch_rng":rng.getstate(),"torch_rng":torch.get_rng_state(),
        "accelerator_rng":torch.cuda.get_rng_state(dev) if device=="cuda" else None,
    }

def train(params, fwd, data, steps, dev, report, lr=3e-4, size=16, *,
          ctx_len=CTX, grad_clip=1.0, weight_decay=0.01, seed=None, precision="fp32",
          grad_accum_steps=1, warmup_steps=0, min_lr_ratio=1.0,
          resume_meta=None, state_out=None, betas=(0.9,0.999), graph_recipe=None):
    """Train params with optional AMP, Cosine+Warmup LR, Gradient Accumulation, and Resume."""
    params = list(params)
    grad_accum_steps = max(1, int(grad_accum_steps))
    warmup_steps = max(0, int(warmup_steps))
    min_lr_ratio = float(min_lr_ratio)
    precision, note = resolve_precision(precision, dev)
    if note:
        print(note, flush=True)
    scaler = make_grad_scaler(dev, precision)
    scheduler=None
    if graph_recipe:
        from nodetorch_ops import make_optimizer,make_scheduler
        continuation=graph_checkpoint_state(resume_meta,graph_recipe) if resume_meta is not None else None
        if continuation:
            if continuation["device_type"]!=device_type(dev) or continuation["precision"]!=precision or continuation["torch_version"]!=str(torch.__version__):
                raise ValueError("Resume requires the checkpoint's Torch version, device type and resolved precision")
            if continuation["data_identity"]!=graph_recipe.get("data_identity"):
                raise ValueError("Checkpoint dataset/tokenizer differs from the verified training data")
            if (scaler is None)!=(continuation["scaler_state_dict"] is None):
                raise ValueError("Checkpoint AMP scaler state does not match the selected precision")
        opt=make_optimizer(params,graph_recipe["optimizer"])
        scheduler=make_scheduler(opt,graph_recipe["scheduler"],steps)
    else:
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, betas=betas)

    start_step = 0
    best_val_loss = None
    if isinstance(resume_meta, dict):
        if isinstance(resume_meta.get("step"), int) and resume_meta["step"] >= 0:
            start_step = resume_meta["step"]
        best_val_loss = resume_meta.get("best_val_loss")
        if resume_meta.get("optimizer_state_dict") is not None:
            opt.load_state_dict(resume_meta["optimizer_state_dict"])
            # PyTorch's optimizer loader handles parameter-device placement
            # while retaining scalar step tensors on their required device.
            if not graph_recipe:
                for st in opt.state.values():
                    for k,v in st.items():
                        if isinstance(v,torch.Tensor):st[k]=v.to(dev)

    total_steps = start_step + steps
    rng = random.Random(seed + start_step if seed is not None else None) if seed is not None else random.Random()
    if graph_recipe and continuation:
        if scheduler is not None:scheduler.load_state_dict(continuation["scheduler_state_dict"])
        if scaler is not None:scaler.load_state_dict(continuation["scaler_state_dict"])
        rng.setstate(continuation["batch_rng"])
        torch.set_rng_state(continuation["torch_rng"])
        if device_type(dev)=="cuda":torch.cuda.set_rng_state(continuation["accelerator_rng"],dev)
    use_schedule = not graph_recipe and (warmup_steps > 0 or min_lr_ratio < 1.0)
    last_loss = None

    for step in range(start_step + 1, total_steps + 1):
        if use_schedule:
            cur_lr = lr_at_step(step, total_steps, lr, warmup_steps=warmup_steps, min_lr_ratio=min_lr_ratio)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
        opt.zero_grad()
        accum_loss = 0.0
        for _ in range(grad_accum_steps):
            loss = loss_of(fwd, data, size, rng, dev, ctx_len=ctx_len, precision=precision)
            accum_loss += loss.item() / grad_accum_steps
            scaled_loss = loss / grad_accum_steps if grad_accum_steps > 1 else loss
            if scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
        if scaler is not None:
            if grad_clip and grad_clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, grad_clip)
            scaler.step(opt)
            scaler.update()
        else:
            if grad_clip and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(params, grad_clip)
            opt.step()
        if scheduler is not None:scheduler.step()
        last_loss = accum_loss
        if step % 10 == 0 or step == total_steps:
            report(step, total_steps, accum_loss)

    if isinstance(state_out, dict):
        eventlog.emit("checkpoint", "optimizer_cpu_start", "Training steps finished; copying optimizer state to CPU", step=total_steps)
        checkpoint_started = time.monotonic()
        state_out["step"] = total_steps
        state_out["optimizer_state_dict"] = _cpu_opt_state(opt.state_dict())
        state_out["best_val_loss"] = best_val_loss
        state_out["last_loss"] = last_loss
        if graph_recipe and graph_recipe.get("data_identity"):
            state_out["graph_state"]=_graph_state(opt,scheduler,scaler,rng,dev,precision,graph_recipe)
        eventlog.emit("checkpoint", "optimizer_cpu_done", "Optimizer state copied to CPU", elapsed_s=round(time.monotonic()-checkpoint_started, 2))
    return precision


def pack(m, *, kind=None, slot=None, run_id=None, training=None,
         optimizer_state_dict=None, step=None, best_val_loss=None, graph_state=None):
    started = time.monotonic()
    eventlog.emit("checkpoint", "weights_cpu_start", "Copying model weights to CPU", artifact=kind or "checkpoint")
    state = {k: v.cpu() for k, v in m.state_dict().items()}
    eventlog.emit("checkpoint", "weights_cpu_done", "Model weights copied to CPU", elapsed_s=round(time.monotonic()-started, 2))
    started = time.monotonic()
    eventlog.emit("checkpoint", "serialize_start", "Serializing checkpoint", artifact=kind or "checkpoint", optimizer=optimizer_state_dict is not None)
    b = io.BytesIO()
    if training is not None:
        envelope = {
            "format": CHECKPOINT_FORMAT,
            "kind": kind,
            "slot": slot,
            "run_id": run_id,
            "arch_hash": config.arch_hash(training),
            "architecture_manifest_sha256":architecture.manifest_for_training(training)["manifest_sha256"],
            "training": config.arch_spec(training),
            "state_dict": state,
        }
        if step is not None:
            envelope["step"] = int(step)
        if best_val_loss is not None:
            envelope["best_val_loss"] = float(best_val_loss)
        if optimizer_state_dict is not None:
            envelope["optimizer_state_dict"] = _cpu_opt_state(optimizer_state_dict)
        if graph_state is not None:envelope["graph_state"]=_cpu_tree(graph_state)
        torch.save(envelope, b)
    else:
        torch.save(state, b)
    payload = b.getvalue()
    eventlog.emit("checkpoint", "serialize_done", "Checkpoint serialized in memory", bytes_total=len(payload), elapsed_s=round(time.monotonic()-started, 2))
    return payload


def inspect_checkpoint_file(path):
    """Validate a checkpoint stored on disk without reading the whole file into bytes."""
    try:
        obj = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except RuntimeError as ex:
        if "mmap can only be used" not in str(ex):
            raise
        with open(path, "rb") as f:
            obj = torch.load(f, map_location="cpu", weights_only=True)
    if isinstance(obj, dict) and obj.get("format") == CHECKPOINT_FORMAT:
        return obj, obj["state_dict"]
    return None, obj


def inspect_checkpoint(raw):
    obj = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if isinstance(obj, dict) and obj.get("format") == CHECKPOINT_FORMAT:
        return obj, obj["state_dict"]
    return None, obj


def verify_checkpoint_arch(meta, expected_training, label="checkpoint"):
    expected_hash = config.arch_hash(expected_training)
    if meta is None:
        default_t = config.default_training()
        default_hash = config.arch_hash(default_t)
        if expected_hash != default_hash:
            raise ValueError(
                f"{label} is a legacy checkpoint ({config.arch_summary(default_t)}, arch_hash {default_hash[:12]}); "
                f"active run uses {config.arch_summary(expected_training)} (arch_hash {expected_hash[:12]})."
            )
        return
    actual_hash = meta.get("arch_hash", "")
    actual_training = meta.get("training")
    manifest_hash=meta.get("architecture_manifest_sha256")
    if actual_hash != expected_hash:
        actual_desc = config.arch_summary(actual_training) if isinstance(actual_training, dict) and "model" in actual_training and "experts" in actual_training else "unknown architecture"
        raise ValueError(
            f"{label} was trained with {actual_desc} (arch_hash {actual_hash[:12]}); "
            f"active run uses {config.arch_summary(expected_training)} (arch_hash {expected_hash[:12]})."
        )

    if manifest_hash is not None and manifest_hash!=architecture.manifest_for_training(expected_training)["manifest_sha256"]:
        raise ValueError(f"{label} architecture manifest mismatch")
    if expected_training.get("model",{}).get("arch_type") in ("custom","qwen3","flexolmo") and not manifest_hash:
        raise ValueError(f"{label} custom checkpoint requires an architecture manifest")


def unpack(m, raw, *, expected_training=None, label="checkpoint"):
    meta, state = inspect_checkpoint(raw)
    if expected_training is not None:
        verify_checkpoint_arch(meta, expected_training, label=label)
    m.load_state_dict(state)
    if hasattr(m,"verify_identity"):m.verify_identity()
    return m




# ---------------------------------------------------------------------------
# Phase 3: hardware and backend abstraction
# ---------------------------------------------------------------------------

BACKENDS = ("cuda", "xpu", "mps", "vulkan", "cpu")
PRECISIONS = ("auto", "fp32", "bf16", "fp16")
_DEVICE_RE = re.compile(r"^(auto|cpu|cuda|rocm|xpu|mps|vulkan)(?::(\d+))?$")



def parse_device_pref(pref):
    """Return (backend, index) for a device preference string.

    Accepts auto, cpu, cuda, rocm (alias of cuda), xpu, mps, vulkan and indexed forms such as
    cuda:0, xpu:1 or vulkan:0. Raises ValueError with a clear message otherwise.
    """
    if pref is None:
        pref = "auto"
    if not isinstance(pref, str):
        raise ValueError(f"Invalid device preference {pref!r}; expected a string such as auto, cpu, cuda, cuda:0, xpu, mps, vulkan.")
    text = pref.strip().lower()
    m = _DEVICE_RE.match(text)
    if not m:
        raise ValueError(
            f"Unknown device {pref!r}. Use auto, cpu, cuda, cuda:<index>, xpu, xpu:<index>, mps, vulkan or vulkan:<index>."
        )
    backend, index = m.group(1), m.group(2)
    if backend == "rocm":
        backend = "cuda"
    if index is not None and backend in ("auto", "cpu", "mps"):
        raise ValueError(f"Device {pref!r} does not support an index; use cuda:<index>, xpu:<index> or vulkan:<index>.")
    return backend, (int(index) if index is not None else None)


def is_rocm():
    return bool(getattr(torch.version, "hip", None))


def _probe(dev):
    try:
        torch.ones(2, device=dev).sum().item()
        return True
    except Exception:
        return False


def _backend_available(backend):
    try:
        if backend == "cuda":
            return bool(torch.cuda.is_available()) and torch.cuda.device_count() > 0
        if backend == "xpu":
            xpu = getattr(torch, "xpu", None)
            return bool(xpu is not None and xpu.is_available())
        if backend == "mps":
            mps = getattr(torch.backends, "mps", None)
            return bool(mps is not None and mps.is_available())
        if backend == "vulkan":
            from vulkan_backend import physical_indices
            return bool(physical_indices())
        if backend == "cpu":
            return True
    except Exception:
        return False
    return False


def _device_count(backend):
    try:
        if backend == "cuda":
            return int(torch.cuda.device_count())
        if backend == "xpu":
            return int(torch.xpu.device_count())
        if backend == "vulkan":
            from vulkan_backend import extension
            module = extension()
            return module.device_count() if module else 0
        if backend in ("mps", "cpu"):
            return 1 if _backend_available(backend) else 0
    except Exception:
        return 0
    return 0


def _vulkan_device(index=None):
    from vulkan_backend import physical_indices
    indices = physical_indices()
    if index is None:
        return f"vulkan:{indices[0]}" if indices else None
    return f"vulkan:{index}" if index in indices else None


def available_backends():
    """Backends usable on this machine, in detection order."""
    out = []
    for b in BACKENDS:
        if b == "cpu" or (_backend_available(b) and _probe(_vulkan_device() if b == "vulkan" else b)):
            out.append("rocm" if b == "cuda" and is_rocm() else b)
    return out


def device(want="auto"):
    """Resolve a device preference to a torch device string.

    auto probes cuda (incl. ROCm) -> xpu -> mps -> vulkan -> cpu, verifying each candidate with a
    tiny tensor operation. An explicit backend that is unavailable raises ValueError.
    """
    backend, index = parse_device_pref(want)
    if backend == "auto":
        for cand in ("cuda", "xpu", "mps", "vulkan"):
            if _backend_available(cand):
                resolved = _vulkan_device() if cand == "vulkan" else cand
                if resolved is not None and _probe(resolved):
                    return resolved
        return "cpu"
    if backend == "cpu":
        return "cpu"
    label = "rocm" if backend == "cuda" and is_rocm() else backend
    if not _backend_available(backend):
        raise ValueError(
            f"Requested device {want!r} is not available: the {label} backend is not usable with this PyTorch "
            f"({torch.__version__}). Available: {', '.join(available_backends())}. Use --device auto or cpu."
        )
    if backend == "vulkan":
        dev = _vulkan_device(index)
        if dev is None:
            raise ValueError(f"Requested Vulkan device {want!r} is not a physical Vulkan 1.3 GPU.")
    elif index is not None:
        count = _device_count(backend)
        if index >= count:
            raise ValueError(f"Requested device {want!r} is not available: only {count} {label} device(s) found.")
        dev = f"{backend}:{index}"
    else:
        dev = backend
    if not _probe(dev):
        raise ValueError(f"Requested device {want!r} is present but failed a test computation. Available: {', '.join(available_backends())}.")
    return dev


def resolve_device_or_cpu(want="auto", log=None, purpose="merge/evaluation"):
    """Like device(), but fall back to cpu with a log note when the request cannot be satisfied."""
    try:
        return device(want)
    except ValueError as ex:
        msg = f"{purpose}: {ex} Falling back to cpu."
        if log is not None:
            log(msg)
        else:
            print(msg, flush=True)
        return "cpu"


def device_type(dev):
    return str(dev).split(":", 1)[0]


def training_memory_allocated(dev):
    """Accelerator bytes held by Torch tensors; unsupported devices report nothing."""
    backend = device_type(dev)
    if backend not in ("cuda", "xpu"):
        return {}
    try:
        allocated = getattr(torch, backend).memory_allocated(dev)
        if type(allocated) is int and allocated >= 0:
            return {"vram_allocated_bytes": allocated}
    except (AttributeError, RuntimeError, TypeError, ValueError, AssertionError):
        pass
    return {}


def _device_index(dev):
    parts = str(dev).split(":", 1)
    return int(parts[1]) if len(parts) == 2 and parts[1].isdigit() else 0


def backend_of(dev):
    t = device_type(dev)
    if t == "cuda" and is_rocm():
        return "rocm"
    return t


def _ram_gb():
    try:
        with open("/proc/meminfo", encoding="ascii") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return round(int(line.split()[1]) / (1024 * 1024), 2)
    except (OSError, ValueError, IndexError):
        pass
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1024 ** 3), 2)
    except (ValueError, OSError, AttributeError):
        return None


def _bf16_supported(dev):
    t = device_type(dev)
    try:
        if t == "cuda":
            fn = getattr(torch.cuda, "is_bf16_supported", None)
            return bool(fn()) if fn else False
        if t == "xpu":
            fn = getattr(torch.xpu, "is_bf16_supported", None)
            return bool(fn()) if fn else True
        if t == "cpu":
            return True
        if t == "mps":
            return False
    except Exception:
        return False
    return False


def precision_supported(dev):
    t = device_type(dev)
    out = ["fp32"]
    if _bf16_supported(dev):
        out.append("bf16")
    if t in ("cuda", "xpu", "mps"):
        out.append("fp16")
    return out


def collect_capabilities(device_pref="auto", *, resolved_device=None):
    """Structured hardware capability report for this machine."""
    fallback = None
    try:
        dev = resolved_device if resolved_device is not None else device(device_pref)
    except ValueError as ex:
        dev = device("auto")
        fallback = str(ex)
    backend = backend_of(dev)
    t = device_type(dev)
    idx = _device_index(dev)
    name = None
    vram = None
    try:
        if t == "cuda":
            props = torch.cuda.get_device_properties(idx)
            name = props.name
            vram = round(props.total_memory / (1024 ** 3), 2)
        elif t == "xpu":
            props = torch.xpu.get_device_properties(idx)
            name = getattr(props, "name", None)
            mem = getattr(props, "total_memory", None)
            vram = round(mem / (1024 ** 3), 2) if mem else None
        elif t == "vulkan":
            from vulkan_backend import extension
            module = extension()
            name = module.get_device_name(idx)
            props = module.get_device_properties(idx)
            mem = getattr(props, "total_memory", None)
            vram = round(mem / (1024 ** 3), 2) if mem else None
        elif t == "mps":
            name = f"Apple {platform.machine()} GPU (MPS)"
        else:
            name = platform.processor() or platform.machine() or "CPU"
            try:
                with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as f:
                    for line in f:
                        if line.lower().startswith("model name"):
                            name = line.split(":", 1)[1].strip()
                            break
            except OSError:
                pass
    except Exception:
        name = name or t
    prec = precision_supported(dev)
    caps = {
        "backend": backend,
        "device_preference": device_pref,
        "device": dev,
        "device_name": name or t,
        "device_count": _device_count(t),
        "vram_gb": vram,
        "ram_gb": _ram_gb(),
        "cpu_count": os.cpu_count(),
        "precision_supported": prec,
        "precision": prec,
        "torch_version": torch.__version__,
        "transformers_version": model_backends.transformers_version(),
        "available_backends": available_backends(),
    }
    if fallback:
        caps["device_error"] = fallback
    return caps


def resolve_precision(pref, dev):
    """Resolve auto/fp32/bf16/fp16 for a device.

    auto keeps fp32 (deterministic, identical to earlier behaviour). An explicit
    bf16/fp16 that the device does not support falls back to fp32.
    Returns (precision, note) where note is None or an explanatory message.
    """
    p = (pref or "auto").strip().lower() if isinstance(pref, str) or pref is None else None
    if p not in PRECISIONS:
        raise ValueError(f"Unknown precision {pref!r}. Use auto, fp32, bf16 or fp16.")
    if p in ("auto", "fp32"):
        return "fp32", None
    if p not in precision_supported(dev):
        return "fp32", f"Precision {p} is not supported on {dev}; using fp32."
    return p, None


def _amp_dtype(precision):
    return {"fp16": torch.float16, "bf16": torch.bfloat16}.get(precision)


def autocast_context(dev, precision):
    dtype = _amp_dtype(precision)
    t = device_type(dev)
    if dtype is None or t not in ("cuda", "xpu", "cpu", "mps"):
        return contextlib.nullcontext()
    try:
        return torch.amp.autocast(device_type=t, dtype=dtype)
    except Exception:
        return contextlib.nullcontext()


def make_grad_scaler(dev, precision):
    """GradScaler is only needed for fp16 on CUDA (incl. ROCm)."""
    if precision == "fp16" and device_type(dev) == "cuda":
        try:
            return torch.amp.GradScaler("cuda")
        except Exception:
            return None
    return None
