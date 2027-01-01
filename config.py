"""Persistent local settings, schema v2 migration, presets, and validation."""
import copy
import hashlib
import ipaddress
import json
import logging
import math
import re
import os
import secrets
import socket
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import urlsplit
from corpus_store import validate_tiles

ROOT = Path(__file__).resolve().parent
# This root module and cli.py deliberately have no mandatory package imports:
# copied installs can skip the bridge release and must still repair themselves.
_NETWORK_MODULES = (
    "broker_board", "server_board", "pairing", "radar", "swarm",
    "worker_pool", "server_federation", "server_swarm", "server_workers",
)
_NETWORK_LAYOUT = (
    "tensornets/__init__.py", "tensornets/network/__init__.py",
    *(f"tensornets/network/{name}.py" for name in _NETWORK_MODULES),
)

_EXTENSION_LAYOUT = tuple(f"tensornets/extensions/{name}.py" for name in ("__init__", "sdk", "custom_nodes", "runner", "server", "references"))

def missing_network_layout(root=None, *, include_extensions=True, include_reference_sdk=True, include_operator=True):
    """Check managed source files locally, without importing a package."""
    base = Path(root) if root is not None else Path(__file__).resolve().parent
    extensions=tuple(n for n in _EXTENSION_LAYOUT if include_reference_sdk or not n.endswith("/references.py"))
    return tuple(name for name in (*_NETWORK_LAYOUT,*(extensions if include_extensions else ()),*(("tensornets/operator.py","tensornets/attention.py") if include_operator else ())) if not (base / name).is_file())


def network_layout_error(missing, root=None):
    base = Path(root) if root is not None else Path(__file__).resolve().parent
    if (base / ".git").exists():
        repair = "Restore the missing application package files from your git checkout."
    else:
        repair = ("Run 'tns update --force' to repair the application files; "
                  "datasets, checkpoints and configuration are preserved.")
    return "Incomplete TensorNets installation (missing " + ", ".join(missing) + "). " + repair


def require_network_layout():
    missing = missing_network_layout()
    if missing:
        raise SystemExit(network_layout_error(missing))


def validate_package_copy(source_root, target_root):
    """Reject symlink redirection before copying the reserved package tree."""
    source = Path(source_root) / "tensornets"
    target = Path(target_root) / "tensornets"
    if source.is_symlink() or (source.exists() and not source.is_dir()):
        raise ValueError(f"Invalid TensorNets source package: {source}")
    if not source.is_dir():
        return
    if target.is_symlink() or (target.exists() and not target.is_dir()):
        raise ValueError(f"Unsafe TensorNets package destination: {target}")
    if (source / "network").is_dir():
        source_config=source.parent/"config.py"
        source_config_text=source_config.read_text(encoding="utf-8") if source_config.is_file() else ""
        needs_extensions=(source/"extensions").exists() or "_EXTENSION_LAYOUT" in source_config_text
        needs_reference_sdk=(source/"extensions/references.py").exists() or any("references" in line for line in source_config_text.splitlines() if line.startswith("_EXTENSION_LAYOUT"))
        needs_operator=(source/"operator.py").exists() or (source/"attention.py").exists() or "include_operator" in source_config_text
        missing = missing_network_layout(source.parent,include_extensions=needs_extensions,include_reference_sdk=needs_reference_sdk,include_operator=needs_operator)
        if missing:
            raise ValueError(network_layout_error(missing, source.parent))
    for path in source.rglob("*"):
        rel = path.relative_to(source)
        if "__pycache__" in rel.parts or path.suffix == ".pyc":
            continue
        if path.is_symlink():
            raise ValueError(f"Unexpected symlink in TensorNets package: {rel}")
        destination = target / rel
        if destination.is_symlink():
            raise ValueError(f"Unsafe package destination symlink: {rel}")
        if destination.exists() and path.is_dir() != destination.is_dir():
            raise ValueError(f"Package destination type mismatch: {rel}")

STATE = ROOT / '.tensornets'
CONFIG = STATE / 'config.json'
CONFIG_V1_BAK = STATE / 'config.json.v1.bak'
PRESETS_DIR = STATE / 'presets'
TOKEN_FILE = STATE / 'token'
BROKER_TOKEN_FILE = STATE / 'broker_token'
AGENT_AUTH_FILE = STATE / 'agent_auth.json'
PEERS_FILE = STATE / 'peers.json'

FIREWALL_MODES = ('manual', 'auto_lan', 'auto_all', 'closed')
_INSTANCE_ID_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{2,63}$')


def generate_instance_id():
    return f'tns-{secrets.token_hex(6)}'


def default_instance():
    host = socket.gethostname() or 'tensornets'
    return {
        'id': generate_instance_id(),
        'name': host[:64],
    }


def default_firewall():
    return {
        'mode': 'manual',
        'max_peers': 32,
        'max_workers': 16,
        'max_coordinators': 8,
        'max_brokers': 4,
        'lan_discovery': True,
        'lan_discovery_port': 8709,
        'allowlist': [],
        'denylist': [],
    }

PROVIDER_TYPES = ('openai_compatible', 'anthropic', 'chatgpt_oauth')
PROVIDER_AUTH_MODES = ('none', 'api_key_env', 'oauth', 'stored_token')
AGENT_AUTONOMY_MODES = ('ask', 'auto')

DEFAULT_AGENT_SYSTEM_PROMPT = (
    "You are the built-in TensorNets Training Agent. Inspect, configure, debug, orchestrate, "
    "and evaluate model workflows using the shared graph and local/federated workers. "
    "Interact with TensorNets exclusively through the unified `tns` tool using single CLI commands. "
    "Run READ commands freely, explain WRITE changes and approvals, and verify outcomes. "
    "The standard training workspace is the graph: inspect `tns graph get`, `tns graph list` and "
    "`tns workers`; use `tns graph get --core <operation>` to inspect native typed contracts. "
    "Edit with `tns graph apply --revision <sha> --json <operations>`, preserving the user's graph "
    "unless asked to create a new workflow. Use `tns graph preflight` and resolve blockers; "
    "run via `tns graph run --revision <sha>` and monitor `tns graph status`. "
    "Use `tns files list` and `tns corpus preparation --library` for exact stored dataset references. "
    "Only explicitly requested acquisition/preparation steps run; data curation is optional. "
    "Connect typed dataset, tokenizer, model, optimization, training and artifact nodes, and select "
    "workers via the distribution nodes. Inspect SFT and LoRA node contracts when fine-tuning. "
    "Custom Python definitions are inert designs, not executable operations. "
    "Use `tns logs`, `tns status`, `tns metrics`, `tns eval`, `tns compare`, and `tns infer` "
    "to inspect real outcomes and artifacts. Do not claim completion until confirmed. "
    "The legacy direct-training `tns pipeline` and `tns start` commands remain available for "
    "explicit compatibility tasks, not as defaults for new training. "
    "Use job events rather than repeated calls to `tns wait`."
)


def default_agent():
    return {
        'default_provider': '',
        'autonomy_mode': 'ask',
        'system_prompt': DEFAULT_AGENT_SYSTEM_PROMPT,
        'max_steps': 20,
        'temperature': 0.3,
        'max_tokens': 1024,
        'enabled_tools': ['*'],
    }

SCHEMA_VERSION = 2

ARCH_TYPES = ('classic', 'modern', 'custom', 'qwen3', 'flexolmo')
TOKENIZER_TYPES = ('byte', 'bpe')

_DEFAULT_TRAINING = {
    'preset': 'default',
    'model': {
        'arch_type': 'classic',
        'd_model': 256,
        'n_layers': 4,
        'n_heads': 4,
        'n_kv_heads': None,
        'ctx_len': 256,
        'ffn_mult': 4,
        'vocab_size': 256,
        'grad_checkpointing': False,
    },
    'tokenizer': {
        'type': 'byte',
        'vocab_size': 256,
        'path': '',
    },
    'experts': [
        {'name': 'small', 'width': 128},
        {'name': 'medium', 'width': 384},
        {'name': 'large', 'width': 896},
    ],
    'hyperparameters': {
        'steps': {'trunk': 2000, 'expert': 600, 'baseline': None, 'router': 200},
        'lr': {'trunk': 0.0003, 'expert': 0.001, 'baseline': 0.0003, 'router': 0.003},
        'batch_size': {'trunk': 16, 'expert': 16, 'baseline': 16, 'router': 8},
        'grad_accum_steps': 1,
        'warmup_steps': 0,
        'min_lr_ratio': 1.0,
        'grad_clip': 1.0,
        'weight_decay': 0.01,
        'train_val_split': 0.95,
        'eval_rounds': 20,
        'eval_batch_size': 8,
        'seed': 0,
    },
    'corpus': {
        'source': 'upload',
        'path': 'corpus.txt',
        'shards_dir': '',
        'min_bytes': 20001,
        'max_bytes': 50_000_000,
        'build_id': '', 'tiles': [], 'token_budget': 80_000_000, 'token_budget_mode': 'up_to',
    },
}

# Historical omitted fields/checkpoints and protocol-2 jobs must still resolve
# against the original classic model. Only operator-facing defaults change.
_OPERATOR_DEFAULT_TRAINING=copy.deepcopy(_DEFAULT_TRAINING)
_OPERATOR_DEFAULT_TRAINING["model"].update(arch_type="modern",n_kv_heads=2)
_OPERATOR_DEFAULT_TRAINING["experts"]=[]

PRESETS = {
    'default': {
        'description': 'Native Dense Transformer (d=256, 4 layers; no experts).',
        'training': copy.deepcopy(_OPERATOR_DEFAULT_TRAINING),
    },
    'laptop-cpu': {
        'description': 'Small Native Dense Transformer for a CPU, laptop or Vulkan worker.',
        'training': {
            'preset': 'laptop-cpu',
            'model': {'arch_type': 'modern', 'n_kv_heads': 2, 'd_model': 128, 'n_layers': 2, 'n_heads': 4, 'ctx_len': 128, 'ffn_mult': 4, 'vocab_size': 256},
            'experts': [],
            'hyperparameters': {
                'steps': {'trunk': 400},
                'batch_size': {'trunk': 8},
                'eval_rounds': 10,
                'eval_batch_size': 4,
            },
            'corpus': {'source': 'bundled'},
        },
        'hardware': {'device': 'auto', 'precision': 'fp32'},
    },
    'desktop-gpu': {
        'description': 'Native Dense Transformer for a single consumer GPU.',
        'training': {
            'preset': 'desktop-gpu',
            'model': {'arch_type': 'modern', 'n_kv_heads': 2, 'd_model': 384, 'n_layers': 6, 'n_heads': 6, 'ctx_len': 256, 'ffn_mult': 4, 'vocab_size': 256},
            'experts': [],
            'hyperparameters': {
                'steps': {'trunk': 4000},
                'batch_size': {'trunk': 32},
            },
        },
        'hardware': {'device': 'auto', 'precision': 'auto'},
    },
    'datacenter-h200': {
        'description': 'Larger Native Dense Transformer for a datacenter GPU (e.g. H200).',
        'training': {
            'preset': 'datacenter-h200',
            'model': {'arch_type': 'modern', 'n_kv_heads': 4, 'd_model': 768, 'n_layers': 12, 'n_heads': 12, 'ctx_len': 512, 'ffn_mult': 4, 'vocab_size': 256},
            'experts': [],
            'hyperparameters': {
                'steps': {'trunk': 10000},
                'batch_size': {'trunk': 64},
            },
        },
        'hardware': {'device': 'cuda', 'precision': 'bf16'},
    },
    'modern-tiny': {
        'description': 'Fast modern dense LLM test preset (RMSNorm, RoPE, SwiGLU, GQA, BPE 2k) for CPU/laptop.',
        'training': {
            'preset': 'modern-tiny',
            'model': {
                'arch_type': 'modern',
                'd_model': 128,
                'n_layers': 4,
                'n_heads': 4,
                'n_kv_heads': 2,
                'ctx_len': 128,
                'ffn_mult': 4,
                'vocab_size': 2048,
                'grad_checkpointing': False,
            },
            'tokenizer': {'type': 'bpe', 'vocab_size': 2048, 'path': ''},
            'experts': [],
            'hyperparameters': {
                'steps': {'trunk': 200},
                'lr': {'trunk': 0.001},
                'batch_size': {'trunk': 8},
                'grad_accum_steps': 2,
                'warmup_steps': 20,
                'min_lr_ratio': 0.1,
                'eval_rounds': 8,
                'eval_batch_size': 4,
            },
            'corpus': {'source': 'bundled'},
        },
        'hardware': {'device': 'auto', 'precision': 'fp32'},
    },
    'modern-200m': {
        'description': 'Modern ~200M-parameter dense LLM (RMSNorm, RoPE, SwiGLU, GQA, BPE 32k) with gradient checkpointing for FP16 GPU training.',
        'training': {
            'preset': 'modern-200m',
            'model': {
                'arch_type': 'modern',
                'd_model': 768,
                'n_layers': 28,
                'n_heads': 12,
                'n_kv_heads': 4,
                'ctx_len': 512,
                'ffn_mult': 4,
                'vocab_size': 32000,
                'grad_checkpointing': True,
            },
            'tokenizer': {'type': 'bpe', 'vocab_size': 32000, 'path': ''},
            'experts': [],
            'hyperparameters': {
                'steps': {'trunk': 20000},
                'lr': {'trunk': 0.0003},
                'batch_size': {'trunk': 2},
                'grad_accum_steps': 8,
                'warmup_steps': 500,
                'min_lr_ratio': 0.1,
                'grad_clip': 1.0,
                'weight_decay': 0.05,
                'eval_rounds': 20,
                'eval_batch_size': 2,
            },
            'corpus': {'source': 'path', 'path': 'corpus.txt', 'shards_dir': ''},
        },
        'hardware': {'device': 'cuda', 'precision': 'fp16'},
    },
}


def _deep_merge(base, override):
    if not isinstance(base, dict) or not isinstance(override, dict):
        return copy.deepcopy(override)
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def default_training():
    """Frozen compatibility defaults for old partial specs and checkpoints."""
    return copy.deepcopy(_DEFAULT_TRAINING)


def operator_default_training():
    """Fresh installations and preset selection use a dense model."""
    return copy.deepcopy(_OPERATOR_DEFAULT_TRAINING)


def _retired_preset(data):
    """Native independently-trained trunk/experts are no longer presets.

    Leave existing files intact for historical reconstruction. FlexOlmo has
    its own validated layer-MoE strategy, so experts there remain supported.
    """
    if not isinstance(data,dict):return False
    t=data.get("training",data)
    if not isinstance(t,dict):return False
    model=t.get("model",{})
    return isinstance(model,dict) and isinstance(t.get("experts"),list) and bool(t['experts']) and model.get("arch_type","modern")!="flexolmo"


def list_presets():
    names = list(PRESETS.keys())
    if PRESETS_DIR.is_dir():
        for p in sorted(PRESETS_DIR.glob('*.json')):
            if p.is_symlink() or p.resolve().parent != PRESETS_DIR.resolve():continue
            if p.stem not in names:
                try:
                    if _retired_preset(json.loads(p.read_text(encoding="utf-8"))):continue
                except (ValueError,OSError):pass # Invalid custom presets remain diagnosable.
                names.append(p.stem)
    return names


def get_preset(name):
    if not isinstance(name, str) or not name.strip():
        raise ValueError('Invalid preset name.')
    if name in PRESETS:
        return copy.deepcopy(PRESETS[name])
    custom = PRESETS_DIR / f'{name}.json'
    if custom.is_file() and custom.resolve().parent == PRESETS_DIR.resolve():
        data = json.loads(custom.read_text(encoding='utf-8'))
        if not isinstance(data, dict):
            raise ValueError(f'Preset {name!r} must be a JSON object.')
        if _retired_preset(data):
            raise ValueError("Native trunk/expert presets are retired; use Dense or FlexOlmo. Existing preset file is preserved.")
        return data
    raise ValueError(f'Unknown preset: {name!r}. Available: {", ".join(list_presets())}.')


def _require_pos_int(val, name, lo=1, hi=10_000_000):
    if type(val) is not int or not lo <= val <= hi:
        raise ValueError(f'{name} must be an integer between {lo} and {hi}.')
    return val


def _require_float(val, name, lo, hi, inclusive_lo=True, inclusive_hi=True):
    if type(val) not in (int, float) or not math.isfinite(val):
        raise ValueError(f'{name} must be a finite number.')
    val = float(val)
    ok_lo = val >= lo if inclusive_lo else val > lo
    ok_hi = val <= hi if inclusive_hi else val < hi
    if not (ok_lo and ok_hi):
        raise ValueError(f'{name} must be between {lo} and {hi}.')
    return val


def validate_training(raw):
    if not isinstance(raw, dict):
        raise ValueError('Training config must be an object.')
    merged = _deep_merge(_DEFAULT_TRAINING, raw)

    preset = merged.get('preset', 'default')
    if not isinstance(preset, str) or not preset.strip() or len(preset) > 64:
        raise ValueError('training.preset must be a non-empty string.')

    model = merged.get('model')
    if not isinstance(model, dict):
        raise ValueError('training.model must be an object.')
    arch_type = model.get('arch_type', 'classic')
    if arch_type not in ARCH_TYPES:
        raise ValueError(f"model.arch_type must be one of {', '.join(ARCH_TYPES)}, got {arch_type!r}.")
    d_model = _require_pos_int(model.get('d_model'), 'model.d_model', 8, 16384)
    n_layers = _require_pos_int(model.get('n_layers'), 'model.n_layers', 1, 128)
    n_heads = _require_pos_int(model.get('n_heads'), 'model.n_heads', 1, 256)
    if d_model % n_heads != 0:
        raise ValueError(f'model.d_model ({d_model}) must be divisible by model.n_heads ({n_heads}).')
    head_dim = d_model // n_heads
    if arch_type in ('modern','qwen3','flexolmo') and head_dim % 2 != 0:
        raise ValueError(f'model head_dim (d_model/n_heads = {head_dim}) must be even for RoPE architecture.')
    n_kv_heads = model.get('n_kv_heads')
    if n_kv_heads is not None:
        n_kv_heads = _require_pos_int(n_kv_heads, 'model.n_kv_heads', 1, n_heads)
        if n_heads % n_kv_heads != 0:
            raise ValueError(f'model.n_heads ({n_heads}) must be divisible by model.n_kv_heads ({n_kv_heads}).')
    ctx_len = _require_pos_int(model.get('ctx_len'), 'model.ctx_len', 8, 32768)
    ffn_mult = _require_pos_int(model.get('ffn_mult'), 'model.ffn_mult', 1, 16)
    grad_checkpointing = model.get('grad_checkpointing', False)
    if type(grad_checkpointing) is not bool:
        raise ValueError('model.grad_checkpointing must be a boolean.')

    tok = merged.get('tokenizer')
    if not isinstance(tok, dict):
        raise ValueError('training.tokenizer must be an object.')
    tok_type = tok.get('type', 'byte')
    if tok_type not in TOKENIZER_TYPES:
        raise ValueError(f"tokenizer.type must be one of {', '.join(TOKENIZER_TYPES)}, got {tok_type!r}.")
    tok_path = tok.get('path', '')
    if not isinstance(tok_path, str) or len(tok_path) > 512:
        raise ValueError('tokenizer.path must be a string (max 512 chars).')

    raw_model = raw.get('model') if isinstance(raw.get('model'), dict) else {}
    raw_tok = raw.get('tokenizer') if isinstance(raw.get('tokenizer'), dict) else {}
    raw_mv = raw_model.get('vocab_size')
    raw_tv = raw_tok.get('vocab_size')
    if tok_type == 'byte':
        vocab_size = _require_pos_int(model.get('vocab_size'), 'model.vocab_size', 1, 1_000_000)
        tok_vocab = _require_pos_int(tok.get('vocab_size'), 'tokenizer.vocab_size', 1, 1_000_000)
        if vocab_size != 256 or tok_vocab != 256:
            raise ValueError('model.vocab_size must be 256 for byte-level tokenization.')
    else:
        if raw_mv is not None and raw_tv is not None and raw_mv != raw_tv:
            raise ValueError(f'model.vocab_size ({raw_mv}) and tokenizer.vocab_size ({raw_tv}) must match.')
        if raw_tv is not None:
            vocab_size = _require_pos_int(raw_tv, 'tokenizer.vocab_size', 258, 1_000_000)
        elif raw_mv is not None:
            vocab_size = _require_pos_int(raw_mv, 'model.vocab_size', 258, 1_000_000)
        else:
            cand = tok.get('vocab_size', 32000)
            vocab_size = _require_pos_int(32000 if cand == 256 else cand, 'tokenizer.vocab_size', 258, 1_000_000)

    clean_model = {
        'arch_type': arch_type,
        'd_model': d_model,
        'n_layers': n_layers,
        'n_heads': n_heads,
        'n_kv_heads': n_kv_heads,
        'ctx_len': ctx_len,
        'ffn_mult': ffn_mult,
        'vocab_size': vocab_size,
        'grad_checkpointing': grad_checkpointing,
    }
    if raw_model.get("qwen3") is not None:
        if arch_type!="qwen3":raise ValueError("Qwen3 options require the Qwen3 architecture")
        q=raw_model["qwen3"]
        if not isinstance(q,dict) or set(q)-{"head_dim","intermediate_size","rope_theta","rms_norm_eps","tie_word_embeddings"}:
            raise ValueError("Unsupported Qwen3 options")
        hd=_require_pos_int(q.get("head_dim",head_dim),"qwen3.head_dim",2,1024)
        if hd%2:raise ValueError("Qwen3 head dimension must be even")
        tie=q.get("tie_word_embeddings",False)
        if type(tie) is not bool:raise ValueError("Qwen3 tie_word_embeddings must be boolean")
        clean_model["qwen3"]={"head_dim":hd,"intermediate_size":_require_pos_int(q.get("intermediate_size",d_model*ffn_mult),"qwen3.intermediate_size",8,262144),
            "rope_theta":_require_float(q.get("rope_theta",1_000_000.0),"qwen3.rope_theta",1.0,1e12),
            "rms_norm_eps":_require_float(q.get("rms_norm_eps",1e-6),"qwen3.rms_norm_eps",1e-12,1.0),
            "tie_word_embeddings":tie}
    if arch_type == 'custom':
        import architecture
        clean_model['components'] = architecture.resolve_components(clean_model, model.get('components'))
    elif raw_model.get('components') not in (None, {}):
        raise ValueError("Custom components require model.arch_type='custom'.")
    clean_tokenizer = {
        'type': tok_type,
        'vocab_size': vocab_size,
        'path': tok_path.strip(),
    }

    experts = merged.get('experts')
    if not isinstance(experts, list) or not 0 <= len(experts) <= 64:
        raise ValueError('training.experts must be a list of 0 to 64 experts; an empty list selects native dense.')
    if arch_type == 'qwen3' and experts:
        raise ValueError('Qwen3 reference must be dense, with no TNS experts.')
    clean_experts = []
    for idx, exp in enumerate(experts):
        if not isinstance(exp, dict):
            raise ValueError(f'training.experts[{idx}] must be an object.')
        name = exp.get('name', f'expert{idx}')
        if not isinstance(name, str) or not name.strip() or len(name) > 40 or any(ord(c) < 32 for c in name):
            raise ValueError(f'training.experts[{idx}].name must be a printable string (1-40 chars).')
        width = _require_pos_int(exp.get('width'), f'experts[{idx}].width', 4, 65536)
        clean_experts.append({'name': name.strip(), 'width': width})

    if arch_type == 'flexolmo':
        if not experts:
            raise ValueError("FlexOlmo requires at least one independent specialist.")
        if any(e["width"] != d_model * ffn_mult for e in clean_experts):
            raise ValueError("FlexOlmo specialists must have the reference FFN width (d_model × ffn_mult).")
        if grad_checkpointing:
            raise ValueError("FlexOlmo gradient checkpointing is not supported by this coordinated dispatch.")
        clean_model["flex_top_k"] = _require_pos_int(model.get("flex_top_k", min(4,len(experts)+1)),
                                                   "model.flex_top_k",1,len(experts)+1)

    hp = merged.get('hyperparameters')
    if not isinstance(hp, dict):
        raise ValueError('training.hyperparameters must be an object.')
    steps = hp.get('steps')
    lr = hp.get('lr')
    batch_size = hp.get('batch_size')
    if not isinstance(steps, dict) or not isinstance(lr, dict) or not isinstance(batch_size, dict):
        raise ValueError('hyperparameters.steps, lr, and batch_size must be objects.')

    clean_steps = {
        'trunk': _require_pos_int(steps.get('trunk'), 'steps.trunk', 1, 1_000_000),
        'expert': _require_pos_int(steps.get('expert'), 'steps.expert', 1, 1_000_000),
        'baseline': None if steps.get('baseline') is None else _require_pos_int(steps.get('baseline'), 'steps.baseline', 1, 10_000_000),
        'router': _require_pos_int(steps.get('router'), 'steps.router', 1, 1_000_000),
    }
    clean_lr = {
        k: _require_float(lr.get(k), f'lr.{k}', 0.0, 1.0, inclusive_lo=False, inclusive_hi=True)
        for k in ('trunk', 'expert', 'baseline', 'router')
    }
    clean_bs = {
        k: _require_pos_int(batch_size.get(k), f'batch_size.{k}', 1, 4096)
        for k in ('trunk', 'expert', 'baseline', 'router')
    }
    grad_accum_steps = _require_pos_int(hp.get('grad_accum_steps', 1), 'hyperparameters.grad_accum_steps', 1, 1024)
    warmup_steps = _require_pos_int(hp.get('warmup_steps', 0), 'hyperparameters.warmup_steps', 0, 1_000_000)
    min_lr_ratio = _require_float(hp.get('min_lr_ratio', 1.0), 'hyperparameters.min_lr_ratio', 0.0, 1.0)
    grad_clip = _require_float(hp.get('grad_clip'), 'hyperparameters.grad_clip', 0.0, 1000.0)
    weight_decay = _require_float(hp.get('weight_decay'), 'hyperparameters.weight_decay', 0.0, 10.0)
    train_val_split = _require_float(hp.get('train_val_split'), 'hyperparameters.train_val_split', 0.05, 0.99)
    eval_rounds = _require_pos_int(hp.get('eval_rounds'), 'hyperparameters.eval_rounds', 1, 1000)
    eval_batch_size = _require_pos_int(hp.get('eval_batch_size'), 'hyperparameters.eval_batch_size', 1, 1024)
    seed = _require_pos_int(hp.get('seed'), 'hyperparameters.seed', 0, 2**31 - 1)
    clean_hp = {
        'steps': clean_steps,
        'lr': clean_lr,
        'batch_size': clean_bs,
        'grad_accum_steps': grad_accum_steps,
        'warmup_steps': warmup_steps,
        'min_lr_ratio': min_lr_ratio,
        'grad_clip': grad_clip,
        'weight_decay': weight_decay,
        'train_val_split': train_val_split,
        'eval_rounds': eval_rounds,
        'eval_batch_size': eval_batch_size,
        'seed': seed,
    }

    corpus = merged.get('corpus')
    if not isinstance(corpus, dict):
        raise ValueError('training.corpus must be an object.')
    source = corpus.get('source', 'upload')
    if source not in ('upload', 'path', 'bundled','prepared'):
        raise ValueError("corpus.source must be upload, path, bundled or prepared.")
    cpath = corpus.get('path', 'corpus.txt')
    if not isinstance(cpath, str) or not cpath.strip() or len(cpath) > 512:
        raise ValueError('corpus.path must be a non-empty string.')
    shards_dir = corpus.get('shards_dir', '')
    if not isinstance(shards_dir, str) or len(shards_dir) > 512:
        raise ValueError('corpus.shards_dir must be a string (max 512 chars).')
    min_bytes = _require_pos_int(corpus.get('min_bytes'), 'corpus.min_bytes', 64, 500_000_000)
    max_bytes = _require_pos_int(corpus.get('max_bytes'), 'corpus.max_bytes', min_bytes, 2_000_000_000)
    clean_corpus = {
        'source': source,
        'path': cpath.strip(),
        'shards_dir': shards_dir.strip(),
        'min_bytes': min_bytes,
        'max_bytes': max_bytes,
    }

    clean_corpus["build_id"]=str(corpus.get("build_id",""))[:80]
    clean_corpus["tiles"]=validate_tiles(corpus.get("tiles",[]))
    budget=corpus.get("token_budget",80_000_000)
    if type(budget) is not int or budget<1024:raise ValueError("corpus.token_budget must be at least 1024")
    clean_corpus["token_budget"]=budget
    mode=corpus.get("token_budget_mode","up_to")
    if mode not in ("up_to","exact"):raise ValueError("corpus.token_budget_mode must be up_to or exact")
    clean_corpus["token_budget_mode"]=mode
    if source!="prepared":
        clean_corpus["build_id"]="";clean_corpus["tiles"]=[]
    return {
        'preset': preset.strip(),
        'model': clean_model,
        'tokenizer': clean_tokenizer,
        'experts': clean_experts,
        'hyperparameters': clean_hp,
        'corpus': clean_corpus,
    }


def resolve_training(base=None, *, preset=None, cli_overrides=None, api_overrides=None):
    """Resolve training config: defaults < preset < config file < CLI < API."""
    resolved = operator_default_training() if preset is not None or base is None else default_training()
    if preset is not None:
        p = get_preset(preset)
        p_training = p.get('training', p)
        resolved = _deep_merge(resolved, p_training)
        resolved['preset'] = preset
    elif base is not None:
        base_preset = base.get('preset')
        if base_preset and base_preset in PRESETS:
            p_training = PRESETS[base_preset].get('training', {})
            resolved = _deep_merge(resolved, p_training)
        resolved = _deep_merge(resolved, base)
    if cli_overrides:
        resolved = _deep_merge(resolved, cli_overrides)
    if api_overrides:
        resolved = _deep_merge(resolved, api_overrides)
        override_model=api_overrides.get('model',{}) if isinstance(api_overrides,dict) else {}
        if isinstance(override_model,dict) and override_model.get('arch_type') in ('classic','modern','qwen3','flexolmo') and 'components' not in override_model:
            resolved['model'].pop('components',None)
    return validate_training(resolved)


def arch_spec(training):
    t = validate_training(training)
    m = t['model']
    model_spec = {
        'd_model': m['d_model'],
        'n_layers': m['n_layers'],
        'n_heads': m['n_heads'],
        'ctx_len': m['ctx_len'],
        'ffn_mult': m['ffn_mult'],
        'vocab_size': m['vocab_size'],
    }
    if m['arch_type'] != 'classic':
        model_spec['arch_type'] = m['arch_type']
    if m["arch_type"]=="qwen3" and "qwen3" in m:
        model_spec["qwen3"]=m["qwen3"]
    if m['arch_type'] == 'flexolmo':
        model_spec['flex_top_k'] = m['flex_top_k']
    if m['arch_type'] == 'custom':
        model_spec['components'] = m['components']
    if m['n_kv_heads'] is not None and m['n_kv_heads'] != m['n_heads']:
        model_spec['n_kv_heads'] = m['n_kv_heads']
    spec = {'model': model_spec, 'experts': t['experts']}
    tok = t['tokenizer']
    if tok['type'] != 'byte':
        spec['tokenizer'] = {'type': tok['type'], 'vocab_size': tok['vocab_size']}
    return spec


def arch_hash(training):
    canonical = json.dumps(arch_spec(training), sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


def arch_summary(training):
    model = training['model']
    experts = training['experts']
    widths = [e['width'] for e in experts]
    tok = training.get('tokenizer') or {'type': 'byte', 'vocab_size': model.get('vocab_size', 256)}
    prefix = ''
    if model.get('arch_type', 'classic') != 'classic':
        prefix = f"{model['arch_type']}, "
    kv = f" (kv={model['n_kv_heads']})" if model.get('n_kv_heads') and model['n_kv_heads'] != model['n_heads'] else ''
    tok_s = f", {tok['type']}:{tok['vocab_size']}" if tok.get('type', 'byte') != 'byte' else ''
    return (
        f"{prefix}d_model={model['d_model']}, n_layers={model['n_layers']}, "
        f"n_heads={model['n_heads']}{kv}, ctx_len={model['ctx_len']}{tok_s}, "
        f"{len(experts)} expert{'s' if len(experts) != 1 else ''} {widths}"
    )


def baseline_steps(training):
    steps = training['hyperparameters']['steps']
    if steps['baseline'] is not None:
        return steps['baseline']
    return steps['trunk'] + len(training['experts']) * steps['expert']


# ---------------------------------------------------------------------------
# Phase 3: hardware settings validation
# ---------------------------------------------------------------------------

DEVICE_CHOICES = ('auto', 'cpu', 'cuda', 'mps', 'xpu', 'vulkan')
PRECISION_CHOICES = ('auto', 'fp32', 'bf16', 'fp16')
_DEVICE_PREF_RE = re.compile(r'^(auto|cpu|cuda|rocm|xpu|mps|vulkan)(?::(\d+))?$')


def validate_device_pref(value, name='hardware.device'):
    """Validate auto, cpu, cuda, xpu, mps, vulkan (rocm alias of cuda) and indexed GPUs."""
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string such as auto, cpu, cuda, cuda:0, xpu, mps or vulkan.")
    text = value.strip().lower()
    m = _DEVICE_PREF_RE.match(text)
    if not m:
        raise ValueError(f"{name} must be one of: auto, cpu, cuda, cuda:<index>, xpu, xpu:<index>, mps, vulkan, vulkan:<index> (got {value!r}).")
    backend, index = m.group(1), m.group(2)
    if index is not None and backend not in ('cuda', 'rocm', 'xpu', 'vulkan'):
        raise ValueError(f"{name}: {value!r} does not support an index; use cuda:<index>, xpu:<index> or vulkan:<index>.")
    if backend == 'rocm':
        backend = 'cuda'
    return backend if index is None else f'{backend}:{int(index)}'


def validate_precision(value, name='hardware.precision'):
    if not isinstance(value, str) or value.strip().lower() not in PRECISION_CHOICES:
        raise ValueError(f"{name} must be one of: {', '.join(PRECISION_CHOICES)} (got {value!r}).")
    return value.strip().lower()


def validate_hardware(raw, base=None):
    """Validate a (partial) hardware section and return a complete hardware dict."""
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError('hardware must be a JSON object.')
    unknown = set(raw) - {'device', 'precision', 'merge_device'}
    if unknown:
        raise ValueError(f"Unknown hardware field(s): {', '.join(sorted(unknown))}.")
    hw = dict(defaults()['hardware'])
    if isinstance(base, dict):
        hw.update({k: v for k, v in base.items() if k in hw})
    hw.update(raw)
    hw['device'] = validate_device_pref(hw['device'], 'hardware.device')
    hw['merge_device'] = validate_device_pref(hw['merge_device'], 'hardware.merge_device')
    hw['precision'] = validate_precision(hw['precision'])
    return hw


def lan_ip():
    # UDP connect chooses the kernel's default route without sending a packet.
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(('192.0.2.1', 9))
            value = sock.getsockname()[0]
            ip = ipaddress.IPv4Address(value)
            if not ip.is_global and not ip.is_unspecified:
                return value
    except OSError:
        pass
    return '127.0.0.1'


def tailnet_ip():
    try:
        p = subprocess.run(['tailscale', 'ip', '-4'], capture_output=True, text=True, timeout=3, check=True)
        ip = ipaddress.IPv4Address(p.stdout.strip().splitlines()[0])
        if ip in ipaddress.IPv4Network('100.64.0.0/10'):
            return str(ip)
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        pass
    return ''


DEFAULT_CHECKPOINT_UPLOAD_LIMIT = 8_000_000_000
MIN_CHECKPOINT_UPLOAD_LIMIT = 1_000_000
MAX_CHECKPOINT_UPLOAD_LIMIT = 64_000_000_000


def validate_checkpoint_upload_limit(value):
    if type(value) is not int or not MIN_CHECKPOINT_UPLOAD_LIMIT <= value <= MAX_CHECKPOINT_UPLOAD_LIMIT:
        raise ValueError(
            f'network.checkpoint_upload_limit_bytes must be an integer between '
            f'{MIN_CHECKPOINT_UPLOAD_LIMIT:,} and {MAX_CHECKPOINT_UPLOAD_LIMIT:,} bytes (1 MB to 64 GB).'
        )
    return value


def _validate_network_upload_limit(cfg):
    net = cfg.get('network')
    if not isinstance(net, dict):
        raise ValueError('network must be a JSON object.')
    validate_checkpoint_upload_limit(net.get('checkpoint_upload_limit_bytes', DEFAULT_CHECKPOINT_UPLOAD_LIMIT))
    if type(net.get('private_swarm', False)) is not bool:
        raise ValueError('network.private_swarm must be boolean.')


def defaults():
    local = lan_ip()
    return {
        'schema_version': SCHEMA_VERSION,
        'setup_completed': False,
        'inference_api_enabled': True,
        'roles': {
            'coordinator': True,
            'worker': True,
            'broker': False,
            'worker_target': 'local',
        },
        'network': {
            'bind_host': local,
            'port': 8700,
            'advertise_host': local,
            'wan_ip': '',
            'checkpoint_upload_limit_bytes': DEFAULT_CHECKPOINT_UPLOAD_LIMIT,
            'private_swarm': False,
        },
        'remote_address': '',
        'broker': {
            'enabled': False,
            'urls': [],
            'active_index': None,
            'token': '',
            'network_name': '',
            'share_capacity': True,
            'max_concurrent_leases': 2,
            'heartbeat_interval_s': 15,
            'lease_ttl_s': 300,
            'offline_timeout_s': 60,
            'auto_accept_leases': False,
            'listen_port': 8710,
        },
        'hardware': {
            'device': 'auto',
            'precision': 'auto',
            'merge_device': 'auto',
        },
        'training': operator_default_training(),
        'instance': default_instance(),
        'firewall': default_firewall(),
        'providers': [],
        'agent': default_agent(),
        'workers': {},
    }


def migrate_v1(raw):
    """Losslessly map a v1 flat config dict into schema_version 2."""
    cfg = defaults()
    # v1 without explicit training settings used the historical three experts.
    cfg['training']=default_training()
    net = cfg['network']
    for k in ('bind_host', 'port', 'advertise_host', 'wan_ip'):
        if k in raw:
            net[k] = raw[k]
    if 'masterservers' in raw:
        cfg['broker']['urls'] = list(raw['masterservers'])
    if 'masterserver_index' in raw:
        cfg['broker']['active_index'] = raw['masterserver_index']
    if 'remote_address' in raw:
        cfg['remote_address'] = raw['remote_address']
    if isinstance(raw.get('workers'), dict):
        cfg['workers'] = copy.deepcopy(raw['workers'])
    old_roles = raw.get('roles')
    if isinstance(old_roles, dict):
        if 'coordinator' in old_roles:
            cfg['roles']['coordinator'] = bool(old_roles['coordinator'])
        if 'worker' in old_roles:
            cfg['roles']['worker'] = bool(old_roles['worker'])
        if 'broker' in old_roles:
            cfg['roles']['broker'] = bool(old_roles['broker'])
        if 'target' in old_roles:
            cfg['roles']['worker_target'] = old_roles['target']
        elif 'worker_target' in old_roles:
            cfg['roles']['worker_target'] = old_roles['worker_target']
        if 'device' in old_roles:
            cfg['hardware']['device'] = old_roles['device']
    if isinstance(raw.get('training'), dict):
        cfg['training'] = validate_training(raw['training'])
    return cfg


def ensure_state():
    STATE.mkdir(mode=0o700, exist_ok=True)
    os.chmod(STATE, 0o700)


def training_data_dir(root=None):
    """Private, persistent dataset library, separate from runs and source files."""
    path = Path(root if root is not None else ROOT) / "training_data"
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.is_symlink() or not path.is_dir():
        raise ValueError("training_data must be a real directory")
    return path


def write_atomic(path, data):
    ensure_state()
    fd, temp = tempfile.mkstemp(prefix='settings-', dir=STATE)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def load():
    if not CONFIG.exists():
        return defaults()
    raw = json.loads(CONFIG.read_text(encoding='utf-8'))
    if not isinstance(raw, dict):
        raise ValueError('config.json must contain a JSON object.')
    if raw.get('schema_version', 1) < SCHEMA_VERSION:
        return migrate_v1(raw)
    previous=raw.get("training") or {}
    if "hf_dataset" in previous or "data_provider" in previous:
        backup=STATE/"config.json.pre-static-corpus.bak"
        if not backup.exists():write_atomic(backup,CONFIG.read_text(encoding="utf-8"))
        if previous.get("data_provider")=="huggingface":
            previous["corpus"]={**previous.get("corpus",{}),"source":"prepared","tiles":[],"build_id":""}
    cfg = _deep_merge(defaults(), raw)
    cfg['schema_version'] = SCHEMA_VERSION
    _validate_network_upload_limit(cfg)
    if type(cfg['inference_api_enabled']) is not bool:
        raise ValueError('inference_api_enabled must be boolean')
    cfg['training'] = validate_training(previous if isinstance(raw.get('training'),dict) else cfg['training'])
    cfg['broker'] = validate_broker(cfg.get('broker', {}))
    cfg['instance'] = validate_instance(raw.get('instance'), base=cfg.get('instance'))
    cfg['firewall'] = validate_firewall(cfg.get('firewall', {}))
    cfg['providers'] = validate_providers(_migrate_legacy_providers(cfg.get('providers', [])))
    cfg['agent'] = validate_agent(cfg.get('agent', {}))
    if 'setup_completed' in raw:
        cfg['setup_completed'] = bool(raw['setup_completed'])
    else:
        cfg['setup_completed'] = bool(raw.get('workers') or raw.get('providers'))
    return cfg


# Installed by the running server to coordinate with external CLI changes.
_checkpoint_limit_save_hook = None


def save(cfg):
    ensure_state()
    if CONFIG.exists() and not CONFIG_V1_BAK.exists():
        try:
            existing = json.loads(CONFIG.read_text(encoding='utf-8'))
            if isinstance(existing, dict) and existing.get('schema_version', 1) < SCHEMA_VERSION:
                write_atomic(CONFIG_V1_BAK, CONFIG.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            pass
    out = _deep_merge(defaults(), cfg) if cfg.get('schema_version') == SCHEMA_VERSION else migrate_v1(cfg)
    out['schema_version'] = SCHEMA_VERSION
    _validate_network_upload_limit(out)
    if type(out['inference_api_enabled']) is not bool:
        raise ValueError('inference_api_enabled must be boolean')
    out['training'] = validate_training(cfg['training'] if isinstance(cfg.get('training'),dict) else out['training'])
    out['broker'] = validate_broker(out.get('broker', {}))
    out['instance'] = validate_instance(cfg.get('instance'), base=out.get('instance'))
    out['firewall'] = validate_firewall(out.get('firewall', {}))
    out['providers'] = validate_providers(out.get('providers', []))
    out['agent'] = validate_agent(out.get('agent', {}))
    out['setup_completed'] = bool(cfg.get('setup_completed', out.get('setup_completed', False)))
    if _checkpoint_limit_save_hook is not None:
        _checkpoint_limit_save_hook(out)
    else:
        write_atomic(CONFIG, json.dumps(out, indent=2, ensure_ascii=False) + '\n')


def token():
    ensure_state()
    try:
        fd = os.open(TOKEN_FILE, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        pass
    else:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write(secrets.token_urlsafe(32) + '\n')
            f.flush()
            os.fsync(f.fileno())
    os.chmod(TOKEN_FILE, 0o600)
    value = TOKEN_FILE.read_text(encoding='utf-8').strip()
    if not value:
        raise ValueError('The token file is empty; check it rather than silently rotating the token.')
    return value


def broker_token():
    """Return the persisted Broker authentication token (.tensornets/broker_token), creating it on first use."""
    ensure_state()
    try:
        fd = os.open(BROKER_TOKEN_FILE, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        pass
    else:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write(secrets.token_urlsafe(32) + '\n')
            f.flush()
            os.fsync(f.fileno())
    os.chmod(BROKER_TOKEN_FILE, 0o600)
    value = BROKER_TOKEN_FILE.read_text(encoding='utf-8').strip()
    if not value:
        raise ValueError('The broker token file is empty; check it rather than silently rotating the token.')
    return value


def _validate_broker_urls(urls, active_index):
    if not isinstance(urls, list) or len(urls) > 32:
        raise ValueError('At most 32 broker server addresses are allowed.')
    clean = []
    for value in urls:
        if not isinstance(value, str) or len(value) > 512 or any(c.isspace() for c in value):
            raise ValueError('Invalid broker server URL.')
        p = urlsplit(value)
        if p.scheme not in ('http', 'https') or not p.hostname or p.username or p.password or p.query or p.fragment:
            raise ValueError('Broker server: HTTP(S) URL without credentials, query or fragment.')
        _ = p.port
        if value in clean:
            raise ValueError('The broker server list contains duplicate URLs.')
        clean.append(value)
    if active_index is not None and (type(active_index) is not int or not 0 <= active_index < len(clean)):
        raise ValueError('Invalid active broker index.')
    return clean, active_index


def validate_instance(raw, base=None):
    """Validate and normalize the persistent instance identity section."""
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError('instance configuration must be an object.')
    merged = {}
    if isinstance(base, dict):
        merged.update(base)
    merged.update(raw)

    raw_id = merged.get('id', '')
    if raw_id is None:
        raw_id = ''
    if not isinstance(raw_id, str):
        raise ValueError('instance.id must be a string.')
    inst_id = raw_id.strip()
    if not inst_id:
        inst_id = generate_instance_id()
    elif not _INSTANCE_ID_RE.fullmatch(inst_id):
        raise ValueError('instance.id must be 3..64 ASCII characters [A-Za-z0-9._-] starting with alphanumeric.')

    raw_name = merged.get('name', '')
    if raw_name is None:
        raw_name = ''
    if not isinstance(raw_name, str):
        raise ValueError('instance.name must be a string.')
    inst_name = raw_name.strip() or (socket.gethostname() or 'tensornets')[:64]
    if len(inst_name) > 64 or any(ord(c) < 32 or ord(c) == 127 for c in inst_name):
        raise ValueError('instance.name must be 1..64 printable characters.')

    return {
        'id': inst_id,
        'name': inst_name,
    }


def _validate_firewall_rules(entries, field_name):
    if entries is None:
        return []
    if not isinstance(entries, list):
        raise ValueError(f'{field_name} must be a list of IP addresses, CIDRs, or instance IDs.')
    if len(entries) > 256:
        raise ValueError(f'{field_name} may contain at most 256 entries.')
    clean = []
    seen = set()
    for item in entries:
        if not isinstance(item, str):
            raise ValueError(f'{field_name} entries must be strings.')
        val = item.strip()
        if not val:
            continue
        if len(val) > 64 or any(c.isspace() for c in val):
            raise ValueError(f'Invalid {field_name} entry: {val!r}')
        valid = False
        try:
            ipaddress.ip_network(val, strict=False)
            valid = True
        except ValueError:
            if _INSTANCE_ID_RE.fullmatch(val):
                valid = True
        if not valid:
            raise ValueError(
                f'Invalid {field_name} entry {val!r}: expected an IP address, CIDR (e.g. 192.168.1.0/24), or instance ID.'
            )
        if val not in seen:
            seen.add(val)
            clean.append(val)
    return clean


def validate_firewall(raw, base=None):
    """Validate and normalize the instance firewall and LAN radar configuration."""
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError('firewall configuration must be an object.')
    merged = dict(default_firewall())
    if isinstance(base, dict):
        merged.update(base)
    merged.update(raw)

    mode = str(merged.get('mode', 'manual')).strip().lower()
    if mode not in FIREWALL_MODES:
        raise ValueError(f"firewall.mode must be one of: {', '.join(FIREWALL_MODES)}.")

    def _quota(key, default_val):
        val = merged.get(key, default_val)
        if type(val) is not int or not 0 <= val <= 10000:
            raise ValueError(f'firewall.{key} must be an integer between 0 and 10000.')
        return val

    max_peers = _quota('max_peers', 32)
    max_workers = _quota('max_workers', 16)
    max_coordinators = _quota('max_coordinators', 8)
    max_brokers = _quota('max_brokers', 4)

    lan_discovery = merged.get('lan_discovery', True)
    if type(lan_discovery) is not bool:
        raise ValueError('firewall.lan_discovery must be a boolean.')

    lan_port = merged.get('lan_discovery_port', 8709)
    if type(lan_port) is not int or not 1024 <= lan_port <= 65535:
        raise ValueError('firewall.lan_discovery_port must be an integer between 1024 and 65535.')

    allowlist = _validate_firewall_rules(merged.get('allowlist', []), 'firewall.allowlist')
    denylist = _validate_firewall_rules(merged.get('denylist', []), 'firewall.denylist')

    return {
        'mode': mode,
        'max_peers': max_peers,
        'max_workers': max_workers,
        'max_coordinators': max_coordinators,
        'max_brokers': max_brokers,
        'lan_discovery': lan_discovery,
        'lan_discovery_port': lan_port,
        'allowlist': allowlist,
        'denylist': denylist,
    }


def ensure_instance_identity(cfg=None):
    """Ensure config.json persists a stable instance.id and return the validated instance dict."""
    if cfg is None:
        cfg = load()
    inst = validate_instance(cfg.get('instance'))
    cfg['instance'] = inst
    if CONFIG.exists():
        try:
            raw = json.loads(CONFIG.read_text(encoding='utf-8'))
            if isinstance(raw, dict) and (raw.get('instance') or {}).get('id') == inst['id']:
                return inst
        except (OSError, ValueError):
            pass
    save(cfg)
    return inst


def validate_broker(raw, base=None):
    """Validate and normalize the broker configuration section."""
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError('broker configuration must be an object.')
    merged = dict(defaults()['broker'])
    if isinstance(base, dict):
        merged.update(base)
    merged.update(raw)

    enabled = merged.get('enabled', False)
    if type(enabled) is not bool:
        raise ValueError('broker.enabled must be a boolean.')

    urls, active_index = _validate_broker_urls(merged.get('urls', []), merged.get('active_index'))

    tok = merged.get('token', '')
    if tok is None:
        tok = ''
    if not isinstance(tok, str):
        raise ValueError('broker.token must be a string.')
    tok = tok.strip()
    if len(tok) > 256 or (tok and (not tok.isascii() or any(ord(c) <= 32 or ord(c) >= 127 for c in tok))):
        raise ValueError('broker.token must be printable ASCII without whitespace (max 256 chars).')

    net_name = merged.get('network_name', '')
    if net_name is None:
        net_name = ''
    if not isinstance(net_name, str):
        raise ValueError('broker.network_name must be a string.')
    net_name = net_name.strip()
    if len(net_name) > 64 or any(ord(c) < 32 or ord(c) == 127 for c in net_name):
        raise ValueError('broker.network_name must be 0..64 printable characters.')

    share_capacity = merged.get('share_capacity', True)
    if type(share_capacity) is not bool:
        raise ValueError('broker.share_capacity must be a boolean.')

    max_leases = merged.get('max_concurrent_leases', 2)
    if type(max_leases) is not int or not 0 <= max_leases <= 1000:
        raise ValueError('broker.max_concurrent_leases must be an integer between 0 and 1000.')

    hb_interval = _require_pos_int(merged.get('heartbeat_interval_s', 15), 'broker.heartbeat_interval_s', 1, 3600)
    lease_ttl = _require_pos_int(merged.get('lease_ttl_s', 300), 'broker.lease_ttl_s', 10, 86400)
    offline_timeout = _require_pos_int(merged.get('offline_timeout_s', 60), 'broker.offline_timeout_s', 5, 86400)

    auto_accept = merged.get('auto_accept_leases', False)
    if type(auto_accept) is not bool:
        raise ValueError('broker.auto_accept_leases must be a boolean.')

    listen_port = _require_pos_int(merged.get('listen_port', 8710), 'broker.listen_port', 1, 65535)

    return {
        'enabled': enabled,
        'urls': urls,
        'active_index': active_index,
        'token': tok,
        'network_name': net_name,
        'share_capacity': share_capacity,
        'max_concurrent_leases': max_leases,
        'heartbeat_interval_s': hb_interval,
        'lease_ttl_s': lease_ttl,
        'offline_timeout_s': offline_timeout,
        'auto_accept_leases': auto_accept,
        'listen_port': listen_port,
    }


def active_broker_url(cfg):
    """Return the active Broker URL for a Coordinator, or empty string if none is configured."""
    brk = cfg.get('broker') if isinstance(cfg, dict) else None
    if not isinstance(brk, dict):
        return ''
    urls = brk.get('urls') or []
    if not urls:
        return ''
    idx = brk.get('active_index')
    if isinstance(idx, int) and 0 <= idx < len(urls):
        return urls[idx].rstrip('/')
    return urls[0].rstrip('/')


def validate_network(raw):
    net = raw.get('network', raw) if isinstance(raw.get('network'), dict) else raw
    brk = raw.get('broker', {}) if isinstance(raw.get('broker'), dict) else {}
    host = str(ipaddress.IPv4Address(net['bind_host']))
    port = net['port']
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError('Port must be between 1 and 65535.')
    advertised = net['advertise_host'].strip()
    if not advertised or len(advertised) > 253 or not all(c.isascii() and (c.isalnum() or c in '.-') for c in advertised):
        raise ValueError('Advertised address: IPv4 or DNS name without a scheme or port.')
    if advertised == '0.0.0.0':
        raise ValueError('0.0.0.0 is not a reachable worker address.')
    wan = net.get('wan_ip', '').strip()
    if wan:
        wan = str(ipaddress.ip_address(wan))
    urls = raw.get('masterservers', brk.get('urls', []))
    if not isinstance(urls, list) or len(urls) > 32:
        raise ValueError('At most 32 master server addresses are allowed.')
    clean = []
    for value in urls:
        if not isinstance(value, str) or len(value) > 512 or any(c.isspace() for c in value):
            raise ValueError('Invalid master server URL.')
        p = urlsplit(value)
        if p.scheme not in ('http', 'https') or not p.hostname or p.username or p.password or p.query or p.fragment:
            raise ValueError('Master server: HTTP(S) URL without credentials, query or fragment.')
        _ = p.port
        if value in clean:
            raise ValueError('The master server list contains duplicate URLs.')
        clean.append(value)
    index = raw.get('masterserver_index', brk.get('active_index'))
    if index is not None and (type(index) is not int or not 0 <= index < len(clean)):
        raise ValueError('Invalid master server index.')
    return {
        'bind_host': host,
        'port': port,
        'advertise_host': advertised,
        'wan_ip': wan,
        'masterservers': clean,
        'masterserver_index': index,
    }


def apply_network(cfg, raw):
    """Validate flat or nested network/broker fields and apply them to a v2 config."""
    v = validate_network(raw)
    net_in = raw.get('network', raw) if isinstance(raw.get('network'), dict) else raw
    previous = cfg.get('network') or {}
    upload_limit = net_in.get(
        'checkpoint_upload_limit_bytes',
        raw.get('checkpoint_upload_limit_bytes', previous.get('checkpoint_upload_limit_bytes', DEFAULT_CHECKPOINT_UPLOAD_LIMIT)),
    )
    cfg['network'] = {
        'bind_host': v['bind_host'],
        'port': v['port'],
        'advertise_host': v['advertise_host'],
        'wan_ip': v['wan_ip'],
        'checkpoint_upload_limit_bytes': validate_checkpoint_upload_limit(upload_limit),
        'private_swarm': net_in.get('private_swarm', previous.get('private_swarm', False)),
    }
    cfg.setdefault('broker', defaults()['broker'])
    has_urls = 'masterservers' in raw or (isinstance(raw.get('broker'), dict) and 'urls' in raw['broker'])
    if has_urls:
        cfg['broker']['urls'] = v['masterservers']
        cfg['broker']['active_index'] = v['masterserver_index']
    elif 'masterserver_index' in raw:
        idx = raw['masterserver_index']
        existing_urls = cfg['broker'].get('urls') or []
        if idx is not None and (type(idx) is not int or not 0 <= idx < len(existing_urls)):
            raise ValueError('Invalid master server index.')
        cfg['broker']['active_index'] = idx
    return cfg


def network_compat_view(cfg):
    """Flat network/broker view for backward-compatible /api/config responses."""
    net = cfg['network']
    brk = cfg['broker']
    return {
        'bind_host': net['bind_host'],
        'port': net['port'],
        'advertise_host': net['advertise_host'],
        'wan_ip': net['wan_ip'],
        'checkpoint_upload_limit_bytes': net.get('checkpoint_upload_limit_bytes', DEFAULT_CHECKPOINT_UPLOAD_LIMIT),
        'private_swarm': net.get('private_swarm', False),
        'masterservers': list(brk['urls']),
        'masterserver_index': brk['active_index'],
        'roles': roles_compat_view(cfg),
        'remote_address': cfg.get('remote_address', ''),
    }


def roles_compat_view(cfg):
    """Roles view including legacy target/device aliases for ui.html compatibility."""
    roles = cfg['roles']
    hw = cfg['hardware']
    return {
        'coordinator': roles['coordinator'],
        'worker': roles['worker'],
        'broker': roles.get('broker', False),
        'worker_target': roles['worker_target'],
        'target': roles['worker_target'],
        'device': hw['device'],
    }


def panel_url(cfg):
    net = cfg.get('network', cfg)
    return f"http://{net['advertise_host']}:{net['port']}"


# ---------------------------------------------------------------------------
# Phase 2: declarative schema, presets API helpers, dotted-key editing, samples
# ---------------------------------------------------------------------------

SAMPLES_DIR = ROOT / 'samples'
STARTER_SAMPLE = 'starter_corpus'

_PRESET_NAME_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$')


def valid_preset_name(name):
    return isinstance(name, str) and bool(_PRESET_NAME_RE.match(name)) and '..' not in name


def _field(key, type_, label, help_, group, default, section, **extra):
    f = {
        'key': key,
        'type': type_,
        'label': label,
        'help': help_,
        'group': group,
        'section': section,
        'default': default,
    }
    f.update(extra)
    return f


def schema_fields():
    """Declarative description of editable configuration fields (single source of truth)."""
    d = _OPERATOR_DEFAULT_TRAINING
    m = d['model']
    tk = d['tokenizer']
    hp = d['hyperparameters']
    c = d['corpus']
    jobs = ('trunk', 'expert', 'baseline', 'router')
    fields = [
        _field('training.preset', 'preset', 'Preset', 'Named starting point for the training configuration.', 'beginner', d['preset'], 'preset'),
        _field('training.model.arch_type', 'choice', 'Architecture', 'Qwen3 and FlexOlmo references; Native Dense is also available for hardware compatibility. Edit structure in Architecture Studio.', 'advanced', m['arch_type'], 'model', choices=list(ARCH_TYPES)),
        _field('training.model.d_model', 'integer', 'Model width (d_model)', 'Embedding dimension of the model. Must be divisible by the number of heads.', 'advanced', m['d_model'], 'model', min=8, max=16384),
        _field('training.model.n_layers', 'integer', 'Layers', 'Number of transformer blocks in the model.', 'advanced', m['n_layers'], 'model', min=1, max=128),
        _field('training.model.n_heads', 'integer', 'Attention heads', 'Number of attention heads; must divide d_model.', 'advanced', m['n_heads'], 'model', min=1, max=256),
        _field('training.model.n_kv_heads', 'integer', 'KV heads (GQA)', 'Key/value heads for Grouped-Query Attention; null uses n_heads.', 'advanced', m['n_kv_heads'], 'model', min=1, max=256, nullable=True),
        _field('training.model.ctx_len', 'integer', 'Context length', 'Tokens of context the model sees at once.', 'advanced', m['ctx_len'], 'model', min=8, max=32768),
        _field('training.model.ffn_mult', 'integer', 'Feed-forward multiplier', 'Model feed-forward width multiplier.', 'advanced', m['ffn_mult'], 'model', min=1, max=16),
        _field('training.model.vocab_size', 'integer', 'Vocabulary size', '256 for byte-level tokenization, or 258-1000000 for BPE.', 'advanced', m['vocab_size'], 'model', min=256, max=1_000_000),
        _field('training.model.flex_top_k', 'integer', 'FlexOlmo top-k', 'Number of selected experts in assembled FlexOlmo.', 'advanced', m.get('flex_top_k', 2), 'model', min=1, max=65),
        _field('training.model.grad_checkpointing', 'boolean', 'Gradient checkpointing', 'Recompute block activations during backward pass to reduce VRAM usage.', 'advanced', m['grad_checkpointing'], 'model'),
        _field('training.tokenizer.type', 'choice', 'Tokenizer type', 'byte (UTF-8 bytes, 256 vocab) or bpe (subword ByteLevel BPE).', 'advanced', tk['type'], 'tokenizer', choices=list(TOKENIZER_TYPES)),
        _field('training.tokenizer.vocab_size', 'integer', 'Tokenizer vocab size', 'Vocabulary size for BPE tokenization (256 for byte).', 'advanced', tk['vocab_size'], 'tokenizer', min=256, max=1_000_000),
        _field('training.tokenizer.path', 'string', 'Tokenizer path', 'Optional path to a pre-trained tokenizer.json file.', 'advanced', tk['path'], 'tokenizer', max_length=512),
        _field('training.experts', 'expert_list', 'Experts', 'Ordered list of specialists for FlexOlmo or legacy architectures; an empty list selects dense with no expert slots. Otherwise the list index is the worker slot. CLI accepts comma-separated widths (128,384,896) or a JSON list.', 'beginner', copy.deepcopy(d['experts']), 'experts', min_items=0, max_items=64, item={'name': {'type': 'string', 'max_length': 40}, 'width': {'type': 'integer', 'min': 4, 'max': 65536}}),
    ]
    step_help = {
        'trunk': 'Training steps for the dense model or shared reference.',
        'expert': 'Training steps for each expert.',
        'baseline': 'Training steps for the central baseline. Empty/null means trunk + N * expert steps.',
        'router': 'Training steps for the router used during merging.',
    }
    for j in jobs:
        fields.append(_field(f'training.hyperparameters.steps.{j}', 'integer', f'Steps ({j})', step_help[j], 'advanced', hp['steps'][j], 'hyperparameters', min=1, max=10_000_000 if j == 'baseline' else 1_000_000, nullable=(j == 'baseline')))
    for j in jobs:
        fields.append(_field(f'training.hyperparameters.lr.{j}', 'number', f'Learning rate ({j})', f'AdamW learning rate for {j} training.', 'advanced', hp['lr'][j], 'hyperparameters', min=0.0, max=1.0, exclusive_min=True))
    for j in jobs:
        fields.append(_field(f'training.hyperparameters.batch_size.{j}', 'integer', f'Batch size ({j})', f'Batch size for {j} training.', 'advanced', hp['batch_size'][j], 'hyperparameters', min=1, max=4096))
    fields += [
        _field('training.hyperparameters.grad_accum_steps', 'integer', 'Gradient accumulation steps', 'Number of micro-batches accumulated before each optimizer step.', 'advanced', hp['grad_accum_steps'], 'hyperparameters', min=1, max=1024),
        _field('training.hyperparameters.warmup_steps', 'integer', 'LR warmup steps', 'Linear learning rate warmup steps (0 disables warmup).', 'advanced', hp['warmup_steps'], 'hyperparameters', min=0, max=1_000_000),
        _field('training.hyperparameters.min_lr_ratio', 'number', 'Min LR ratio', 'Cosine decay floor as a fraction of base LR (1.0 keeps constant LR).', 'advanced', hp['min_lr_ratio'], 'hyperparameters', min=0.0, max=1.0),
        _field('training.hyperparameters.grad_clip', 'number', 'Gradient clipping', 'Maximum gradient norm (0 disables clipping).', 'advanced', hp['grad_clip'], 'hyperparameters', min=0.0, max=1000.0),
        _field('training.hyperparameters.weight_decay', 'number', 'Weight decay', 'AdamW weight decay.', 'advanced', hp['weight_decay'], 'hyperparameters', min=0.0, max=10.0),
        _field('training.hyperparameters.train_val_split', 'number', 'Train/validation split', 'Fraction of each shard used for training; the rest is validation.', 'advanced', hp['train_val_split'], 'hyperparameters', min=0.05, max=0.99),
        _field('training.hyperparameters.eval_rounds', 'integer', 'Evaluation rounds', 'Number of validation batches averaged per evaluation.', 'advanced', hp['eval_rounds'], 'hyperparameters', min=1, max=1000),
        _field('training.hyperparameters.eval_batch_size', 'integer', 'Evaluation batch size', 'Batch size used during evaluation.', 'advanced', hp['eval_batch_size'], 'hyperparameters', min=1, max=1024),
        _field('training.hyperparameters.seed', 'integer', 'Seed', 'Seeds model initialization, batch sampling and the router for reproducible runs.', 'beginner', hp['seed'], 'hyperparameters', min=0, max=2**31 - 1),
        _field('training.corpus.source', 'choice', 'Corpus source', 'Local upload, file, bundled sample, or activated prepared corpus.', 'advanced', c['source'], 'corpus', choices=['upload', 'path', 'bundled', 'prepared']),
        _field('training.corpus.token_budget', 'integer', 'Token budget', 'Maximum tokens to prepare (or exact count in strict mode); independent of acquisition byte budget.', 'advanced', c['token_budget'], 'corpus', min=1024),
        _field('training.corpus.token_budget_mode', 'choice', 'Token budget mode', 'Up to: keep valid underfilled shards. Exact: require every requested train/validation quota.', 'advanced', c['token_budget_mode'], 'corpus', choices=['up_to','exact']),
        _field('training.corpus.path', 'string', 'Corpus path', 'Corpus file, relative to the TensorNets directory or absolute.', 'advanced', c['path'], 'corpus', max_length=512),
        _field('training.corpus.shards_dir', 'string', 'Pre-tokenized shards dir', 'Optional directory containing manifest.json and .bin memmap token shards.', 'advanced', c['shards_dir'], 'corpus', max_length=512),
        _field('training.corpus.min_bytes', 'integer', 'Minimum corpus size', 'Smallest accepted corpus in bytes.', 'advanced', c['min_bytes'], 'corpus', min=64, max=500_000_000),
        _field('training.corpus.max_bytes', 'integer', 'Maximum corpus size', 'Largest accepted corpus in bytes.', 'advanced', c['max_bytes'], 'corpus', min=64, max=2_000_000_000),
        _field('hardware.device', 'choice', 'Compute device', 'Preferred device for the local worker: auto, cpu, cuda, xpu, mps or vulkan; indexed GPUs such as cuda:0, xpu:1 or vulkan:0 are also accepted.', 'advanced', 'auto', 'hardware', choices=['auto', 'cpu', 'cuda', 'mps', 'xpu', 'vulkan'], allow_indexed=True),
        _field('hardware.precision', 'choice', 'Precision', 'Training precision.', 'advanced', 'auto', 'hardware', choices=['auto', 'fp32', 'fp16', 'bf16']),
        _field('hardware.merge_device', 'choice', 'Merge device', 'Device used for merge and evaluation on the coordinator; falls back to cpu if unavailable. Indexed GPUs such as cuda:0 are accepted.', 'advanced', 'auto', 'hardware', choices=['auto', 'cpu', 'cuda', 'mps', 'xpu', 'vulkan'], allow_indexed=True),
        _field('network.private_swarm', 'boolean', 'Private training swarm', 'Opt in to trusted LAN/Tailnet BitTorrent cache sharing; HTTP remains available.', 'advanced', False, 'network'),
        _field('network.checkpoint_upload_limit_bytes', 'integer', 'Checkpoint upload limit (bytes)', 'Maximum size in bytes of a checkpoint upload, including optimizer state. Other API requests remain limited to 50 MB. Takes effect without restart.', 'advanced', DEFAULT_CHECKPOINT_UPLOAD_LIMIT, 'network', min=MIN_CHECKPOINT_UPLOAD_LIMIT, max=MAX_CHECKPOINT_UPLOAD_LIMIT),
        _field('setup_completed', 'boolean', 'Setup completed', 'Whether the first-run setup wizard has been completed.', 'advanced', False, 'instance'),
        _field('instance.name', 'string', 'Instance name', 'Human-readable name of this TensorNets instance.', 'beginner', '', 'instance', max_length=64),
        _field('roles.coordinator', 'boolean', 'Coordinator role', 'Run the Coordinator / Master control plane on this instance.', 'beginner', True, 'roles'),
        _field('roles.worker', 'boolean', 'Worker role', 'Run a local worker process on this instance.', 'beginner', True, 'roles'),
        _field('roles.worker_target', 'choice', 'Worker target', 'Connect the local worker to the local coordinator or a remote coordinator.', 'advanced', 'local', 'roles', choices=['local', 'remote']),
        _field('roles.broker', 'boolean', 'Broker role', 'Enable the Federation Broker control plane on this instance.', 'advanced', False, 'broker'),
        _field('broker.enabled', 'boolean', 'Connect to broker', 'Register this coordinator with the active broker for federation.', 'advanced', False, 'broker'),
        _field('broker.urls', 'string_list', 'Broker servers', 'Broker URLs for optional federation (formerly master servers). CLI accepts comma-separated URLs or a JSON list.', 'advanced', [], 'broker', max_items=32),
        _field('broker.active_index', 'integer', 'Active broker', 'Zero-based index into broker.urls; null if none is selected.', 'advanced', None, 'broker', min=0, max=31, nullable=True),
        _field('broker.token', 'string', 'Broker token', 'Shared authentication token for registering this coordinator with a broker.', 'advanced', '', 'broker', max_length=256),
        _field('broker.network_name', 'string', 'Network name', 'Display name for this coordinator network in a federation.', 'advanced', '', 'broker', max_length=64),
        _field('broker.share_capacity', 'boolean', 'Share capacity', 'Allow the broker to match federated leases to this network.', 'advanced', True, 'broker'),
        _field('broker.max_concurrent_leases', 'integer', 'Max concurrent leases', 'Maximum number of simultaneous federated leases accepted by this network.', 'advanced', 2, 'broker', min=0, max=1000),
        _field('broker.heartbeat_interval_s', 'integer', 'Heartbeat interval (s)', 'Seconds between coordinator heartbeats to the broker.', 'advanced', 15, 'broker', min=1, max=3600),
        _field('broker.lease_ttl_s', 'integer', 'Lease TTL (s)', 'Default lease time-to-live in seconds.', 'advanced', 300, 'broker', min=10, max=86400),
        _field('broker.offline_timeout_s', 'integer', 'Offline timeout (s)', 'Seconds without a heartbeat before the broker marks a network offline.', 'advanced', 60, 'broker', min=5, max=86400),
        _field('broker.auto_accept_leases', 'boolean', 'Auto-accept leases', 'Automatically accept incoming federated leases matched by the broker.', 'advanced', False, 'broker'),
        _field('broker.listen_port', 'integer', 'Broker listen port', 'Default port when running broker.py standalone.', 'advanced', 8710, 'broker', min=1, max=65535),
    ]
    return fields


def _get_path(obj, dotted):
    cur = obj
    for part in dotted.split('.'):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _set_path(obj, dotted, value):
    parts = dotted.split('.')
    cur = obj
    for part in parts[:-1]:
        nxt = cur.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[part] = nxt
        cur = nxt
    cur[parts[-1]] = value


def resolved_preset(name):
    """Return {'training': ..., 'hardware': {...}} for a preset with defaults filled in."""
    if not valid_preset_name(name):
        raise ValueError(f'Invalid preset name: {name!r}.')
    p = get_preset(name)
    training = resolve_training(preset=name)
    hw = p.get('hardware') if isinstance(p.get('hardware'), dict) else {}
    return {'description': str(p.get('description', '') or ''), 'training': training, 'hardware': copy.deepcopy(hw)}


def preset_summary(training):
    m = training['model']
    experts = training['experts']
    steps = training['hyperparameters']['steps']
    return {
        'd_model': m['d_model'],
        'n_layers': m['n_layers'],
        'n_heads': m['n_heads'],
        'ctx_len': m['ctx_len'],
        'experts': len(experts),
        'expert_widths': [e['width'] for e in experts],
        'steps_trunk': steps['trunk'],
        'steps_expert': steps['expert'],
        'corpus_source': training['corpus']['source'],
        'text': (
            f"d_model {m['d_model']} · {m['n_layers']} layers · ctx {m['ctx_len']} · " +
            (f"{len(experts)} specialists · {steps['trunk']} reference / {steps['expert']} expert steps"
             if m["arch_type"]=="flexolmo" else
             f"{len(experts)} legacy experts · {steps['trunk']} trunk / {steps['expert']} expert steps"
             if experts else f"Dense · {steps['trunk']} steps")
        ),
    }


def presets_info():
    """List built-in and custom presets with descriptions and summaries."""
    out = []
    for name in list_presets():
        builtin = name in PRESETS
        try:
            rp = resolved_preset(name)
            out.append({
                'name': name,
                'builtin': builtin,
                'description': rp['description'] or ('Custom preset.' if not builtin else ''),
                'summary': preset_summary(rp['training']),
                'training': rp['training'],
                'hardware': rp['hardware'],
                'arch_hash': arch_hash(rp['training']),
                'valid': True,
            })
        except (ValueError, OSError, KeyError, TypeError) as e:
            out.append({'name': name, 'builtin': builtin, 'description': '', 'valid': False, 'error': str(e)})
    return out


def schema_descriptor(cfg=None):
    """Schema for GUI/CLI: fields with type, bounds, labels, grouping, defaults and preset values."""
    fields = schema_fields()
    presets = {}
    for p in presets_info():
        if not p.get('valid'):
            continue
        full = {'training': p['training'], 'hardware': {**defaults()['hardware'], **p['hardware']}}
        presets[p['name']] = {f['key']: copy.deepcopy(_get_path(full, f['key'])) for f in fields}
    current = None
    if cfg is not None:
        current = {f['key']: copy.deepcopy(_get_path(cfg, f['key'])) for f in fields}
    return {
        'schema_version': SCHEMA_VERSION,
        'groups': [
            {'id': 'beginner', 'label': 'Beginner', 'help': 'Presets and the few settings most first runs need.'},
            {'id': 'advanced', 'label': 'Advanced', 'help': 'Full model, expert, hyperparameter, corpus and hardware control.'},
        ],
        'sections': [
            {'id': 'preset', 'label': 'Preset'},
            {'id': 'model', 'label': 'Model'},
            {'id': 'experts', 'label': 'Experts'},
            {'id': 'hyperparameters', 'label': 'Hyperparameters'},
            {'id': 'corpus', 'label': 'Corpus'},
            {'id': 'hardware', 'label': 'Hardware'},
            {'id': 'broker', 'label': 'Broker'},
        ],
        'fields': fields,
        'presets': presets,
        'current': current,
    }


def apply_preset(cfg, name):
    """Copy a preset's resolved training (and optional hardware) into cfg."""
    rp = resolved_preset(name)
    cfg['training'] = rp['training']
    if rp['hardware']:
        hw = dict(cfg.get('hardware') or defaults()['hardware'])
        for k, v in rp['hardware'].items():
            hw[k] = v
        cfg['hardware'] = hw
    cfg['workers'] = reconcile_worker_slots(cfg.get('workers', {}), len(cfg['training']['experts']))
    return cfg


def reconcile_worker_slots(workers, n):
    """Copy worker preferences, disabling assignments outside the expert list."""
    out = {}
    for wn, pref in workers.items():
        wp = dict(pref)
        if n == 0:
            # Dense trains on any enabled worker; no dummy expert assignment.
            wp['slot'] = None
        elif wp.get('slot') is None or wp['slot'] >= n:
            wp['slot'] = None
            wp['enabled'] = False
        out[wn] = wp
    return out


KEY_ALIASES = {
    'training.seed': 'training.hyperparameters.seed',
    'training.steps': 'training.hyperparameters.steps.trunk',
    'training.batch_size': 'training.hyperparameters.batch_size.trunk',
    'training.lr': 'training.hyperparameters.lr.trunk',
    'masterservers': 'broker.urls',
    'broker.masterservers': 'broker.urls',
}


def canonical_key(key):
    key = str(key).strip()
    return KEY_ALIASES.get(key, key)


def parse_cli_value(key, text):
    """Parse a CLI string into a typed value according to the schema field for key."""
    key = canonical_key(key)
    spec = next((f for f in schema_fields() if f['key'] == key), None)
    if spec is None:
        raise ValueError(f'Unknown configuration key: {key}. Use "config show" to list keys.')
    raw = text.strip()
    t = spec['type']
    if spec.get('nullable') and raw.lower() in ('null', 'none', ''):
        return None
    if t == 'expert_list':
        if raw.startswith('['):
            try:
                data = json.loads(raw)
            except ValueError:
                raise ValueError('training.experts: invalid JSON list.')
            if not isinstance(data, list):
                raise ValueError('training.experts must be a list.')
            out = []
            for i, item in enumerate(data):
                if isinstance(item, dict):
                    out.append(item)
                else:
                    out.append({'name': f'expert{i}', 'width': item})
            return out
        widths = []
        for part in raw.split(','):
            part = part.strip()
            if not re.fullmatch(r'[+-]?\d+', part):
                raise ValueError('training.experts: use comma-separated widths such as 128,384,896 or a JSON list.')
            widths.append(int(part))
        return widths  # names assigned by set_value, preserving existing names where possible
    if t == 'string_list':
        if raw.startswith('['):
            try:
                data = json.loads(raw)
            except ValueError:
                raise ValueError(f'{key}: invalid JSON list.')
            if not isinstance(data, list):
                raise ValueError(f'{key} must be a list.')
            return data
        if raw == '':
            return []
        return [p.strip() for p in raw.split(',') if p.strip()]
    if t == 'boolean':
        low = raw.lower()
        if low in ('true', '1', 'yes', 'on'):
            return True
        if low in ('false', '0', 'no', 'off'):
            return False
        raise ValueError(f'{key} must be a boolean (true/false).')
    if t == 'integer':
        if not re.fullmatch(r'[+-]?\d+', raw):
            raise ValueError(f'{key} must be an integer.')
        return int(raw)
    if t == 'number':
        try:
            val = float(raw)
        except ValueError:
            raise ValueError(f'{key} must be a number.')
        if not math.isfinite(val):
            raise ValueError(f'{key} must be a finite number.')
        return val
    if t in ('string', 'choice', 'preset'):
        if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ('"', "'"):
            raw = raw[1:-1]
        return raw
    return raw


def set_value(cfg, key, text):
    """Set a dotted configuration key from a CLI string, validating the whole config. Returns cfg."""
    key = canonical_key(key)
    value = parse_cli_value(key, text)
    if key == 'training.preset':
        return apply_preset(cfg, value)
    if key == 'training.experts' and isinstance(value, list) and all(type(v) is int for v in value):
        old = cfg.get('training', {}).get('experts') or []
        named = []
        for i, w in enumerate(value):
            name = old[i]['name'] if i < len(old) and isinstance(old[i], dict) and old[i].get('name') else f'expert{i}'
            named.append({'name': name, 'width': w})
        value = named
    new = copy.deepcopy(cfg)
    _set_path(new, key, value)
    if key == 'training.tokenizer.vocab_size':
        _set_path(new, 'training.model.vocab_size', value)
    elif key == 'training.model.vocab_size':
        _set_path(new, 'training.tokenizer.vocab_size', value)
    elif key == 'training.tokenizer.type' and value == 'byte':
        _set_path(new, 'training.model.vocab_size', 256)
        _set_path(new, 'training.tokenizer.vocab_size', 256)
    section = key.split('.')[0]
    if section == 'training':
        new['training'] = validate_training(new['training'])
        new['workers'] = reconcile_worker_slots(new.get('workers', {}), len(new['training']['experts']))
    elif section == 'hardware':
        field = key.split('.', 1)[1] if '.' in key else ''
        if field not in ('device', 'precision', 'merge_device'):
            raise ValueError(f"Unknown hardware key: {key}.")
        new['hardware'] = validate_hardware({field: value}, base=cfg.get('hardware'))
    elif section == 'roles':
        field = key.split('.', 1)[1] if '.' in key else ''
        if field in ('coordinator', 'worker', 'broker'):
            new['roles'][field] = bool(value)
        elif field == 'worker_target':
            if value not in ('local', 'remote'):
                raise ValueError('roles.worker_target must be local or remote.')
            new['roles']['worker_target'] = value
        else:
            raise ValueError(f"Unknown roles key: {key}.")
    elif section == 'instance':
        new['instance'] = validate_instance(new.get('instance'), base=cfg.get('instance'))
    elif key == 'setup_completed':
        new['setup_completed'] = bool(value)
    elif section == 'broker':
        new['broker'] = validate_broker(new['broker'])
    elif key == 'network.private_swarm':
        if type(value) is not bool:
            raise ValueError('network.private_swarm must be boolean.')
        new['network']['private_swarm'] = value
    elif key == 'network.checkpoint_upload_limit_bytes':
        new['network']['checkpoint_upload_limit_bytes'] = validate_checkpoint_upload_limit(value)
    return new


def build_operator_candidate(current, payload):
    """Assemble a complete training/hardware patch without persistence.

    The legacy preset, JSON shorthand and key/value syntax are normalized before
    validation. Coupled model/tokenizer fields are checked only after all edits.
    Only the explicitly supported domains can be changed through this contract.
    """
    if not isinstance(payload, dict) or set(payload) - {"preset", "json_patch", "updates"}:
        raise ValueError("Invalid configuration patch")
    cfg = copy.deepcopy(current)
    changed = False
    training_changed = False
    preset = payload.get("preset")
    if preset:
        cfg = apply_preset(cfg, preset)
        changed = training_changed = True
    # Retain original worker preferences until the final architecture is known.
    cfg["workers"] = copy.deepcopy(current.get("workers", {}))
    allowed_training = default_training()
    allowed_training["model"]["components"] = {}
    allowed_training["model"]["flex_top_k"] = None

    def check_fields(patch, shape, prefix):
        if not isinstance(patch, dict):
            raise ValueError(f"{prefix} must be an object")
        for key, value in patch.items():
            if key not in shape:
                raise ValueError(f"Unknown configuration key: {prefix}.{key}")
            if isinstance(shape[key], dict) and key != "components":
                check_fields(value, shape[key], f"{prefix}.{key}")

    def sync_vocab(model_patch, tok_patch):
        m, t = cfg["training"]["model"], cfg["training"]["tokenizer"]
        if tok_patch.get("type") == "byte" and "vocab_size" not in model_patch and "vocab_size" not in tok_patch:
            m["vocab_size"] = t["vocab_size"] = 256
        elif "vocab_size" in model_patch and "vocab_size" not in tok_patch:
            t["vocab_size"] = m["vocab_size"]
        elif "vocab_size" in tok_patch and "vocab_size" not in model_patch:
            m["vocab_size"] = t["vocab_size"]
        if model_patch.get("arch_type") in ("classic", "modern", "qwen3", "flexolmo") and "components" not in model_patch:
            m.pop("components", None)

    patch = payload.get("json_patch")
    if patch is not None:
        if not isinstance(patch, dict) or not patch:
            raise ValueError("JSON patch must be a non-empty object")
        if not set(patch) & {"training", "hardware", "network"}:
            patch = {"training": patch}
        if set(patch) - {"training", "hardware", "network"}:
            raise ValueError("Only training, hardware and checkpoint upload limit may be patched here")
        if "training" in patch:
            tr = patch["training"]
            check_fields(tr, allowed_training, "training")
            cfg["training"] = _deep_merge(cfg["training"], tr)
            sync_vocab(tr.get("model", {}), tr.get("tokenizer", {}))
            training_changed = True
        if "hardware" in patch:
            cfg["hardware"] = validate_hardware(patch["hardware"], base=cfg["hardware"])
        if "network" in patch:
            net = patch["network"]
            if not isinstance(net, dict) or set(net) != {"checkpoint_upload_limit_bytes"}:
                raise ValueError("Only network.checkpoint_upload_limit_bytes can be changed here")
            cfg["network"]["checkpoint_upload_limit_bytes"] = validate_checkpoint_upload_limit(net["checkpoint_upload_limit_bytes"])
        changed = True

    updates = payload.get("updates") or []
    if not isinstance(updates, (list, tuple)):
        raise ValueError("updates must be a list of key/value pairs")
    for pair in updates:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("Invalid key/value update")
        key, value = pair
        key = canonical_key(key)
        if key == "training.preset":
            if not isinstance(value, str):
                raise ValueError("preset must be a string")
            cfg = apply_preset(cfg, value)
            cfg["workers"] = copy.deepcopy(current.get("workers", {}))
            training_changed = changed = True
            continue
        if not (key.startswith("training.") or key.startswith("hardware.") or key == "network.checkpoint_upload_limit_bytes"):
            raise ValueError(f"Unsupported key for configuration patch: {key}")
        if isinstance(value, str):
            value = parse_cli_value(key, value)
        else:
            # Typed MCP values must still identify a real, declared setting.
            if key not in {f["key"] for f in schema_fields()}:
                raise ValueError(f"Unknown configuration key: {key}")
        if key == "training.experts" and isinstance(value, list) and all(type(v) is int for v in value):
            old = cfg["training"]["experts"]
            value = [{"name": old[i]["name"] if i < len(old) else f"expert{i}", "width": v} for i,v in enumerate(value)]
        _set_path(cfg, key, value)
        if key.startswith("training."):
            training_changed = True
            if key.startswith("training.model."):
                sync_vocab({key.rsplit(".",1)[1]:value}, {})
            elif key.startswith("training.tokenizer."):
                sync_vocab({}, {key.rsplit(".",1)[1]:value})
        changed = True
    if not changed:
        raise ValueError("No configuration updates provided")
    cfg["training"] = validate_training(cfg["training"])
    cfg["hardware"] = validate_hardware(cfg["hardware"])
    cfg["network"]["checkpoint_upload_limit_bytes"] = validate_checkpoint_upload_limit(cfg["network"].get("checkpoint_upload_limit_bytes", DEFAULT_CHECKPOINT_UPLOAD_LIMIT))
    cfg["workers"] = reconcile_worker_slots(current.get("workers", {}), len(cfg["training"]["experts"]))
    return cfg, training_changed


def flatten_config(cfg):
    """Return ordered (key, value) pairs for the schema fields of cfg."""
    return [(f['key'], _get_path(cfg, f['key'])) for f in schema_fields()]


def list_samples():
    """Bundled starter corpora shipped in samples/."""
    out = []
    if SAMPLES_DIR.is_dir():
        for p in sorted(SAMPLES_DIR.glob('*.txt')):
            # File-list indexes are acquisition metadata, never training text.
            if p.name.endswith(".urls.txt"):
                continue
            try:
                size = p.stat().st_size
            except OSError:
                continue
            out.append({
                'id': p.stem,
                'file': f'samples/{p.name}',
                'bytes': size,
                'description': (
                    'Public-domain English starter corpus: excerpts from Alice\'s Adventures in Wonderland, '
                    'Pride and Prejudice and The Adventures of Sherlock Holmes (Project Gutenberg).'
                    if p.stem == STARTER_SAMPLE else 'Bundled sample corpus.'
                ),
                'license': 'Public domain',
            })
    return out


def sample_path(sample_id=STARTER_SAMPLE):
    if not isinstance(sample_id, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,63}', sample_id) or '..' in sample_id:
        raise ValueError('Invalid sample id.')
    p = SAMPLES_DIR / f'{sample_id}.txt'
    if not p.is_file() or p.name.endswith(".urls.txt"):
        known = ', '.join(s['id'] for s in list_samples()) or 'none'
        raise ValueError(f'Unknown sample corpus: {sample_id!r}. Available: {known}.')
    return p


_PROVIDER_NAME_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$')
_ENV_VAR_NAME_RE = re.compile(r'^[A-Za-z_][A-Za-z0-9_]{0,127}$')
_FORBIDDEN_PROVIDER_KEYS = frozenset({
    'api_key', 'apikey', 'token', 'secret', 'password', 'bearer',
    'access_token', 'refresh_token', 'oauth_token',
})
_FORBIDDEN_HEADER_NAMES = frozenset({
    'authorization', 'x-api-key', 'api-key', 'cookie', 'x-token', 'x-broker-token',
})
_LOG = logging.getLogger('tensornets.config')
_DEFAULT_PROVIDER_BASE_URLS = {
    'anthropic': 'https://api.anthropic.com',
    'chatgpt_oauth': 'https://api.openai.com/v1',
}


def _migrate_legacy_providers(raw):
    """Migrate removed/legacy provider entries from existing config.json without crashing startup.

    Legacy 'claude_oauth' providers are disabled, converted to API-key Anthropic entries,
    and any stored tokens for them are deleted from .tensornets/agent_auth.json.
    """
    if not isinstance(raw, list):
        return raw
    migrated = []
    for entry in raw:
        if not isinstance(entry, dict):
            migrated.append(entry)
            continue
        ptype = str(entry.get('type', '') or '').strip().lower()
        if ptype == 'claude_oauth':
            name = str(entry.get('name', '') or '').strip()
            _LOG.warning(
                "Legacy provider '%s' used removed type 'claude_oauth'. "
                "It has been disabled and converted to 'anthropic' (API key via ANTHROPIC_API_KEY); "
                "any stored OAuth tokens for this provider have been deleted.",
                name or '<unnamed>',
            )
            if name:
                try:
                    import agent_auth
                    agent_auth.delete_token(name)
                except Exception:
                    pass
            updated = dict(entry)
            updated['type'] = 'anthropic'
            updated['enabled'] = False
            updated['auth_mode'] = 'api_key_env'
            if not str(updated.get('api_key_env', '') or '').strip():
                updated['api_key_env'] = 'ANTHROPIC_API_KEY'
            if not str(updated.get('base_url', '') or '').strip():
                updated['base_url'] = _DEFAULT_PROVIDER_BASE_URLS['anthropic']
            migrated.append(updated)
            continue
        migrated.append(entry)
    return migrated


def validate_providers(raw):
    """Validate provider-agnostic OpenAI-compatible, Anthropic, and OAuth provider entries.

    Never allows raw API keys or secret fields in config.json — only an optional
    environment variable name via api_key_env, or local OAuth/stored tokens kept in
    .tensornets/agent_auth.json (0o600).
    """
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError('providers must be a list of provider objects.')
    if len(raw) > 100:
        raise ValueError('At most 100 providers may be configured.')
    out = []
    seen = set()
    for i, entry in enumerate(raw):
        if not isinstance(entry, dict):
            raise ValueError(f'providers[{i}] must be a JSON object.')
        for k in entry:
            if str(k).lower() in _FORBIDDEN_PROVIDER_KEYS:
                raise ValueError(
                    f"providers[{i}] must not store raw credentials ('{k}'); "
                    "use 'api_key_env' with an environment variable name or the secure auth store instead."
                )
        name = str(entry.get('name', '')).strip()
        if not _PROVIDER_NAME_RE.fullmatch(name):
            raise ValueError(
                f"providers[{i}].name must be 1..64 characters matching [A-Za-z0-9._-]."
            )
        if name.lower() in seen:
            raise ValueError(f"Duplicate provider name: '{name}'.")
        seen.add(name.lower())

        ptype = str(entry.get('type', 'openai_compatible') or 'openai_compatible').strip().lower()
        if ptype not in PROVIDER_TYPES:
            raise ValueError(
                f"providers[{i}].type must be one of: {', '.join(PROVIDER_TYPES)}."
            )

        base_url = str(entry.get('base_url', '') or '').strip().rstrip('/')
        if not base_url and ptype in _DEFAULT_PROVIDER_BASE_URLS:
            base_url = _DEFAULT_PROVIDER_BASE_URLS[ptype]
        # Migrate any legacy chatgpt.com base_url to the official OpenAI Responses API endpoint.
        if ptype == 'chatgpt_oauth' and base_url and urlsplit(base_url).hostname == 'chatgpt.com':
            base_url = _DEFAULT_PROVIDER_BASE_URLS['chatgpt_oauth']
        if not base_url:
            raise ValueError(f"providers[{i}].base_url is required.")
        p = urlsplit(base_url)
        if p.scheme not in ('http', 'https') or not p.hostname or p.username or p.password:
            raise ValueError(
                f"providers[{i}].base_url must be a clean http:// or https:// URL without embedded credentials."
            )

        model = str(entry.get('model', '')).strip()
        if not model or len(model) > 128 or any(ord(c) < 32 or ord(c) == 127 for c in model):
            raise ValueError(f"providers[{i}].model must be 1..128 printable characters.")

        api_key_env = str(entry.get('api_key_env', '') or '').strip()
        if api_key_env:
            if not _ENV_VAR_NAME_RE.fullmatch(api_key_env):
                raise ValueError(
                    f"providers[{i}].api_key_env must be a valid environment variable name "
                    "(e.g. OPENAI_API_KEY, OWUI_API_KEY), never a raw API key."
                )

        default_auth_mode = (
            'api_key_env' if api_key_env
            else ('oauth' if ptype == 'chatgpt_oauth' else 'none')
        )
        auth_mode = str(entry.get('auth_mode', default_auth_mode) or default_auth_mode).strip().lower()
        if auth_mode not in PROVIDER_AUTH_MODES:
            raise ValueError(
                f"providers[{i}].auth_mode must be one of: {', '.join(PROVIDER_AUTH_MODES)}."
            )

        raw_headers = entry.get('headers', {})
        if raw_headers is None:
            raw_headers = {}
        if not isinstance(raw_headers, dict):
            raise ValueError(f"providers[{i}].headers must be a JSON object of string header pairs.")
        if len(raw_headers) > 16:
            raise ValueError(f"providers[{i}].headers may contain at most 16 entries.")
        headers = {}
        for hk, hv in raw_headers.items():
            hks = str(hk).strip()
            hvs = str(hv).strip()
            if not hks or len(hks) > 64 or any(ord(c) < 33 or ord(c) > 126 or c == ':' for c in hks):
                raise ValueError(f"providers[{i}].headers has invalid header name: '{hk}'.")
            if hks.lower() in _FORBIDDEN_HEADER_NAMES:
                raise ValueError(
                    f"providers[{i}].headers must not include credential header '{hks}'; "
                    "use api_key_env or secure auth storage."
                )
            if len(hvs) > 256 or any(ord(c) < 32 or ord(c) == 127 for c in hvs):
                raise ValueError(f"providers[{i}].headers['{hks}'] has invalid value.")
            headers[hks] = hvs

        client_id = str(entry.get('client_id', '') or '').strip()
        if client_id:
            if len(client_id) > 256 or any(ord(c) < 33 or ord(c) > 126 for c in client_id):
                raise ValueError(
                    f"providers[{i}].client_id must be 1..256 printable non-whitespace ASCII characters."
                )

        enabled = entry.get('enabled', True)
        if type(enabled) is not bool:
            raise ValueError(f"providers[{i}].enabled must be a boolean.")

        out.append({
            'name': name,
            'type': ptype,
            'auth_mode': auth_mode,
            'base_url': base_url,
            'model': model,
            'api_key_env': api_key_env,
            'client_id': client_id,
            'headers': headers,
            'enabled': enabled,
        })
    return out


def validate_agent(raw):
    """Validate the built-in agent harness configuration section."""
    base = default_agent()
    if raw is None:
        return base
    if not isinstance(raw, dict):
        raise ValueError('agent must be a JSON object.')
    merged = {**base, **raw}

    default_provider = str(merged.get('default_provider', '') or '').strip()
    if default_provider and not _PROVIDER_NAME_RE.fullmatch(default_provider):
        raise ValueError('agent.default_provider must be empty or match [A-Za-z0-9._-]{1,64}.')

    autonomy_mode = str(merged.get('autonomy_mode', 'ask') or 'ask').strip().lower()
    if autonomy_mode not in AGENT_AUTONOMY_MODES:
        raise ValueError(f"agent.autonomy_mode must be one of: {', '.join(AGENT_AUTONOMY_MODES)}.")

    system_prompt = merged.get('system_prompt', DEFAULT_AGENT_SYSTEM_PROMPT)
    if not isinstance(system_prompt, str):
        raise ValueError('agent.system_prompt must be a string.')
    if len(system_prompt) > 16000:
        raise ValueError('agent.system_prompt must be at most 16000 characters.')

    max_steps = merged.get('max_steps', 20)
    if type(max_steps) is bool or not isinstance(max_steps, int) or not 1 <= max_steps <= 60:
        raise ValueError('agent.max_steps must be an integer between 1 and 60.')

    temperature = merged.get('temperature', 0.3)
    if type(temperature) is bool or not isinstance(temperature, (int, float)) or not 0.0 <= float(temperature) <= 2.0:
        raise ValueError('agent.temperature must be a number between 0.0 and 2.0.')

    max_tokens = merged.get('max_tokens', 1024)
    if type(max_tokens) is bool or not isinstance(max_tokens, int) or not 64 <= max_tokens <= 32768:
        raise ValueError('agent.max_tokens must be an integer between 64 and 32768.')

    raw_tools = merged.get('enabled_tools', ['*'])
    if not isinstance(raw_tools, list) or not raw_tools:
        raise ValueError('agent.enabled_tools must be a non-empty list of tool names or ["*"].')
    enabled_tools = []
    seen_tools = set()
    for t in raw_tools:
        ts = str(t or '').strip()
        if not ts or len(ts) > 64 or any(ord(c) < 33 or ord(c) > 126 for c in ts):
            raise ValueError(f"Invalid tool name in agent.enabled_tools: '{t}'.")
        if ts not in seen_tools:
            seen_tools.add(ts)
            enabled_tools.append(ts)

    return {
        'default_provider': default_provider,
        'autonomy_mode': autonomy_mode,
        'system_prompt': system_prompt,
        'max_steps': int(max_steps),
        'temperature': round(float(temperature), 4),
        'max_tokens': int(max_tokens),
        'enabled_tools': enabled_tools,
    }


def add_provider(cfg, entry):
    """Return a copy of cfg with a new or updated provider entry."""
    new = copy.deepcopy(cfg)
    validated = validate_providers([entry])[0]
    existing = validate_providers(new.get('providers', []))
    replaced = False
    for idx, item in enumerate(existing):
        if item['name'].lower() == validated['name'].lower():
            existing[idx] = validated
            replaced = True
            break
    if not replaced:
        existing.append(validated)
    new['providers'] = validate_providers(existing)
    return new


def remove_provider(cfg, name):
    """Return (new_cfg, removed_bool) removing a provider by name."""
    new = copy.deepcopy(cfg)
    target = str(name or '').strip().lower()
    existing = validate_providers(new.get('providers', []))
    kept = [p for p in existing if p['name'].lower() != target]
    if len(kept) == len(existing):
        return new, False
    new['providers'] = kept
    return new, True
