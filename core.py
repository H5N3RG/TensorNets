"""Model, data, checkpoint envelopes, and training loop (CPU or GPU)."""
import io
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import config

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


class Trunk(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        m = _model_cfg(cfg)
        self.d_model = m["d_model"]
        self.n_layers = m["n_layers"]
        self.n_heads = m["n_heads"]
        self.ctx_len = m["ctx_len"]
        self.ffn_mult = m.get("ffn_mult", 4)
        self.vocab_size = m.get("vocab_size", 256)
        self.tok = nn.Embedding(self.vocab_size, self.d_model)
        self.pos = nn.Embedding(self.ctx_len, self.d_model)
        self.blocks = nn.ModuleList(Block(self.d_model, self.n_heads, self.ffn_mult) for _ in range(self.n_layers))
        self.norm = nn.LayerNorm(self.d_model)
        for e in (self.tok, self.pos):
            nn.init.normal_(e.weight, std=0.02)

    def forward(self, x):
        h = self.tok(x) + self.pos.weight[:x.shape[1]]
        for b in self.blocks:
            h = b(h)
        return self.norm(h)


def expert(slot, cfg=None, *, width=None, d_model=None):
    m = _model_cfg(cfg)
    d = d_model if d_model is not None else m["d_model"]
    if width is None:
        widths = _expert_widths(cfg)
        if not 0 <= slot < len(widths):
            raise ValueError(f"Expert slot {slot} out of range (0..{len(widths) - 1}).")
        width = widths[slot]
    mod = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, width), nn.GELU(), nn.Linear(width, d))
    nn.init.zeros_(mod[-1].weight)
    nn.init.zeros_(mod[-1].bias)
    return mod


def baseline_model(cfg=None):
    m = _model_cfg(cfg)
    widths = _expert_widths(cfg)
    n = len(widths)
    parts = [Trunk(cfg), *(expert(i, cfg) for i in range(n))]
    if n > 1:
        parts.append(nn.Linear(m["d_model"], n))
    return nn.ModuleList(parts)


def baseline_parts(module, n_experts):
    trunk = module[0]
    experts = list(module[1:1 + n_experts])
    router = module[1 + n_experts] if n_experts > 1 else None
    return trunk, experts, router


def logits(trunk, x, experts=(), router=None):
    h = trunk(x)
    if experts:
        out = torch.stack([e(h) for e in experts], -2)
        g = router(h).softmax(-1) if router is not None else torch.ones_like(out[..., 0])
        h = h + (out * g[..., None]).sum(-2)
    return h @ trunk.tok.weight.T


def split(data, n=3, train_val_split=0.95, ctx_len=None):
    """Split data into n contiguous shards, each with train_val_split training data."""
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
            min_total = n * int(need / min(train_val_split, 1.0 - train_val_split)) + n
            raise ValueError(
                f"Corpus ({len(data):,} bytes) is too small for {n} shard(s) with ctx_len={ctx_len} "
                f"and train_val_split={train_val_split}: need at least {need} bytes per train/val split "
                f"(~{min_total:,} bytes total)."
            )
    parts = [data[i * shard_len:(i + 1) * shard_len] for i in range(n)]
    return [(p[:cut], p[cut:]) for p in parts]


def batch(data, size, rng, dev, ctx_len=CTX):
    max_start = len(data) - ctx_len - 1
    if max_start <= 0:
        raise ValueError(f"Data slice ({len(data)} bytes) is too small for ctx_len={ctx_len}.")
    xs = [data[i:i + ctx_len + 1] for i in (rng.randrange(max_start) for _ in range(size))]
    t = torch.tensor([list(x) for x in xs], device=dev)
    return t[:, :-1], t[:, 1:]


def loss_of(fwd, data, size, rng, dev, ctx_len=CTX):
    x, y = batch(data, size, rng, dev, ctx_len=ctx_len)
    return F.cross_entropy(fwd(x).flatten(0, 1), y.flatten())


@torch.no_grad()
def evaluate(fwd, data, dev, n=20, batch_size=8, ctx_len=CTX, seed=0):
    rng = random.Random(seed)
    return sum(loss_of(fwd, data, batch_size, rng, dev, ctx_len=ctx_len).item() for _ in range(n)) / n


def train(params, fwd, data, steps, dev, report, lr=3e-4, size=16, *,
          ctx_len=CTX, grad_clip=1.0, weight_decay=0.01, seed=None):
    params = list(params)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    rng = random.Random(seed) if seed is not None else random.Random()
    for step in range(1, steps + 1):
        loss = loss_of(fwd, data, size, rng, dev, ctx_len=ctx_len)
        opt.zero_grad()
        loss.backward()
        if grad_clip and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(params, grad_clip)
        opt.step()
        if step % 10 == 0 or step == steps:
            report(step, steps, loss.item())


def pack(m, *, kind=None, slot=None, run_id=None, training=None):
    state = {k: v.cpu() for k, v in m.state_dict().items()}
    b = io.BytesIO()
    if training is not None:
        envelope = {
            "format": CHECKPOINT_FORMAT,
            "kind": kind,
            "slot": slot,
            "run_id": run_id,
            "arch_hash": config.arch_hash(training),
            "training": config.arch_spec(training),
            "state_dict": state,
        }
        torch.save(envelope, b)
    else:
        torch.save(state, b)
    return b.getvalue()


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
    if actual_hash != expected_hash:
        actual_desc = config.arch_summary(actual_training) if isinstance(actual_training, dict) and "model" in actual_training and "experts" in actual_training else "unknown architecture"
        raise ValueError(
            f"{label} was trained with {actual_desc} (arch_hash {actual_hash[:12]}); "
            f"active run uses {config.arch_summary(expected_training)} (arch_hash {expected_hash[:12]})."
        )


def unpack(m, raw, *, expected_training=None, label="checkpoint"):
    meta, state = inspect_checkpoint(raw)
    if expected_training is not None:
        verify_checkpoint_arch(meta, expected_training, label=label)
    m.load_state_dict(state)
    return m


def device(want="auto"):
    if want == "cpu":
        return "cpu"
    try:
        torch.ones(2, device="cuda").sum().item()
        return "cuda"
    except Exception:
        return "cpu"
