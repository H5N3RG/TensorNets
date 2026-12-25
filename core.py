"""Model, data, checkpoint envelopes, and training loop (CPU or GPU)."""
import contextlib
import io
import os
import platform
import random
import re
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


def loss_of(fwd, data, size, rng, dev, ctx_len=CTX, precision="fp32"):
    x, y = batch(data, size, rng, dev, ctx_len=ctx_len)
    if precision in ("fp16", "bf16"):
        with autocast_context(dev, precision):
            out = fwd(x).flatten(0, 1)
        return F.cross_entropy(out.float(), y.flatten())
    return F.cross_entropy(fwd(x).flatten(0, 1), y.flatten())


@torch.no_grad()
def evaluate(fwd, data, dev, n=20, batch_size=8, ctx_len=CTX, seed=0, precision="fp32"):
    rng = random.Random(seed)
    precision, _ = resolve_precision(precision, dev)
    return sum(loss_of(fwd, data, batch_size, rng, dev, ctx_len=ctx_len, precision=precision).item() for _ in range(n)) / n


def train(params, fwd, data, steps, dev, report, lr=3e-4, size=16, *,
          ctx_len=CTX, grad_clip=1.0, weight_decay=0.01, seed=None, precision="fp32"):
    """Train params. precision fp16/bf16 enables autocast; fp16 on CUDA also uses a GradScaler.

    fp32 (the default) runs exactly the previous code path.
    """
    params = list(params)
    precision, note = resolve_precision(precision, dev)
    if note:
        print(note, flush=True)
    scaler = make_grad_scaler(dev, precision)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    rng = random.Random(seed) if seed is not None else random.Random()
    for step in range(1, steps + 1):
        loss = loss_of(fwd, data, size, rng, dev, ctx_len=ctx_len, precision=precision)
        opt.zero_grad()
        if scaler is not None:
            scaler.scale(loss).backward()
            if grad_clip and grad_clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, grad_clip)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            if grad_clip and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(params, grad_clip)
            opt.step()
        if step % 10 == 0 or step == steps:
            report(step, steps, loss.item())
    return precision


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




# ---------------------------------------------------------------------------
# Phase 3: hardware and backend abstraction
# ---------------------------------------------------------------------------

BACKENDS = ("cuda", "xpu", "mps", "cpu")
PRECISIONS = ("auto", "fp32", "bf16", "fp16")
_DEVICE_RE = re.compile(r"^(auto|cpu|cuda|rocm|xpu|mps)(?::(\d+))?$")



def parse_device_pref(pref):
    """Return (backend, index) for a device preference string.

    Accepts auto, cpu, cuda, rocm (alias of cuda), xpu, mps and indexed forms such as
    cuda:0 or xpu:1. Raises ValueError with a clear message otherwise.
    """
    if pref is None:
        pref = "auto"
    if not isinstance(pref, str):
        raise ValueError(f"Invalid device preference {pref!r}; expected a string such as auto, cpu, cuda, cuda:0, xpu, mps.")
    text = pref.strip().lower()
    m = _DEVICE_RE.match(text)
    if not m:
        raise ValueError(
            f"Unknown device {pref!r}. Use auto, cpu, cuda, cuda:<index>, xpu, xpu:<index> or mps."
        )
    backend, index = m.group(1), m.group(2)
    if backend == "rocm":
        backend = "cuda"
    if index is not None and backend in ("auto", "cpu", "mps"):
        raise ValueError(f"Device {pref!r} does not support an index; use cuda:<index> or xpu:<index>.")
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
        if backend in ("mps", "cpu"):
            return 1 if _backend_available(backend) else 0
    except Exception:
        return 0
    return 0


def available_backends():
    """Backends usable on this machine, in detection order."""
    out = []
    for b in BACKENDS:
        if b == "cpu" or (_backend_available(b) and _probe(b)):
            out.append("rocm" if b == "cuda" and is_rocm() else b)
    return out


def device(want="auto"):
    """Resolve a device preference to a torch device string.

    auto probes cuda (incl. ROCm) -> xpu -> mps -> cpu, verifying each candidate with a
    tiny tensor operation. An explicit backend that is unavailable raises ValueError.
    """
    backend, index = parse_device_pref(want)
    if backend == "auto":
        for cand in ("cuda", "xpu", "mps"):
            if _backend_available(cand) and _probe(cand):
                return cand
        return "cpu"
    if backend == "cpu":
        return "cpu"
    label = "rocm" if backend == "cuda" and is_rocm() else backend
    if not _backend_available(backend):
        raise ValueError(
            f"Requested device {want!r} is not available: the {label} backend is not usable with this PyTorch "
            f"({torch.__version__}). Available: {', '.join(available_backends())}. Use --device auto or cpu."
        )
    if index is not None:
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


def collect_capabilities(device_pref="auto"):
    """Structured hardware capability report for this machine."""
    fallback = None
    try:
        dev = device(device_pref)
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
        "device": dev,
        "device_name": name or t,
        "device_count": _device_count(t),
        "vram_gb": vram,
        "ram_gb": _ram_gb(),
        "cpu_count": os.cpu_count(),
        "precision_supported": prec,
        "precision": prec,
        "torch_version": torch.__version__,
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
