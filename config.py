"""Persistent local settings, schema v2 migration, presets, and validation."""
import copy
import hashlib
import ipaddress
import json
import math
import os
import secrets
import socket
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
STATE = ROOT / '.tensornets'
CONFIG = STATE / 'config.json'
CONFIG_V1_BAK = STATE / 'config.json.v1.bak'
PRESETS_DIR = STATE / 'presets'
TOKEN_FILE = STATE / 'token'

SCHEMA_VERSION = 2

_DEFAULT_TRAINING = {
    'preset': 'default',
    'model': {
        'd_model': 256,
        'n_layers': 4,
        'n_heads': 4,
        'ctx_len': 256,
        'ffn_mult': 4,
        'vocab_size': 256,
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
        'min_bytes': 20001,
        'max_bytes': 50_000_000,
    },
}

PRESETS = {
    'default': {
        'description': 'Classic TensorNets defaults (d=256, 4 layers, 3 experts).',
        'training': copy.deepcopy(_DEFAULT_TRAINING),
    },
    'laptop-cpu': {
        'description': 'Quick first run on a CPU or small laptop.',
        'training': {
            'preset': 'laptop-cpu',
            'model': {'d_model': 128, 'n_layers': 2, 'n_heads': 4, 'ctx_len': 128, 'ffn_mult': 4, 'vocab_size': 256},
            'experts': [
                {'name': 'small', 'width': 64},
                {'name': 'medium', 'width': 192},
            ],
            'hyperparameters': {
                'steps': {'trunk': 400, 'expert': 200, 'baseline': None, 'router': 100},
                'batch_size': {'trunk': 8, 'expert': 8, 'baseline': 8, 'router': 8},
                'eval_rounds': 10,
                'eval_batch_size': 4,
            },
            'corpus': {'source': 'bundled'},
        },
        'hardware': {'device': 'auto', 'precision': 'fp32'},
    },
    'desktop-gpu': {
        'description': 'Single consumer GPU.',
        'training': {
            'preset': 'desktop-gpu',
            'model': {'d_model': 384, 'n_layers': 6, 'n_heads': 6, 'ctx_len': 256, 'ffn_mult': 4, 'vocab_size': 256},
            'experts': [
                {'name': 'small', 'width': 256},
                {'name': 'medium', 'width': 512},
                {'name': 'large', 'width': 1024},
            ],
            'hyperparameters': {
                'steps': {'trunk': 4000, 'expert': 1200, 'baseline': None, 'router': 300},
                'batch_size': {'trunk': 32, 'expert': 32, 'baseline': 32, 'router': 16},
            },
        },
        'hardware': {'device': 'auto', 'precision': 'auto'},
    },
    'datacenter-h200': {
        'description': 'Large datacenter GPU (e.g. H200).',
        'training': {
            'preset': 'datacenter-h200',
            'model': {'d_model': 768, 'n_layers': 12, 'n_heads': 12, 'ctx_len': 512, 'ffn_mult': 4, 'vocab_size': 256},
            'experts': [
                {'name': 'e0', 'width': 512},
                {'name': 'e1', 'width': 1024},
                {'name': 'e2', 'width': 1536},
                {'name': 'e3', 'width': 2048},
            ],
            'hyperparameters': {
                'steps': {'trunk': 10000, 'expert': 3000, 'baseline': None, 'router': 500},
                'batch_size': {'trunk': 64, 'expert': 64, 'baseline': 64, 'router': 32},
            },
        },
        'hardware': {'device': 'cuda', 'precision': 'bf16'},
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
    return copy.deepcopy(_DEFAULT_TRAINING)


def list_presets():
    names = list(PRESETS.keys())
    if PRESETS_DIR.is_dir():
        for p in sorted(PRESETS_DIR.glob('*.json')):
            if p.stem not in names:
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
    d_model = _require_pos_int(model.get('d_model'), 'model.d_model', 8, 16384)
    n_layers = _require_pos_int(model.get('n_layers'), 'model.n_layers', 1, 128)
    n_heads = _require_pos_int(model.get('n_heads'), 'model.n_heads', 1, 256)
    if d_model % n_heads != 0:
        raise ValueError(f'model.d_model ({d_model}) must be divisible by model.n_heads ({n_heads}).')
    ctx_len = _require_pos_int(model.get('ctx_len'), 'model.ctx_len', 8, 32768)
    ffn_mult = _require_pos_int(model.get('ffn_mult'), 'model.ffn_mult', 1, 16)
    vocab_size = _require_pos_int(model.get('vocab_size'), 'model.vocab_size', 1, 1_000_000)
    if vocab_size != 256:
        raise ValueError('model.vocab_size must be 256 for byte-level tokenization.')
    clean_model = {
        'd_model': d_model,
        'n_layers': n_layers,
        'n_heads': n_heads,
        'ctx_len': ctx_len,
        'ffn_mult': ffn_mult,
        'vocab_size': vocab_size,
    }

    experts = merged.get('experts')
    if not isinstance(experts, list) or not 1 <= len(experts) <= 64:
        raise ValueError('training.experts must be a list of 1 to 64 experts.')
    clean_experts = []
    for idx, exp in enumerate(experts):
        if not isinstance(exp, dict):
            raise ValueError(f'training.experts[{idx}] must be an object.')
        name = exp.get('name', f'expert{idx}')
        if not isinstance(name, str) or not name.strip() or len(name) > 40 or any(ord(c) < 32 for c in name):
            raise ValueError(f'training.experts[{idx}].name must be a printable string (1-40 chars).')
        width = _require_pos_int(exp.get('width'), f'experts[{idx}].width', 4, 65536)
        clean_experts.append({'name': name.strip(), 'width': width})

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
    if source not in ('upload', 'path', 'bundled'):
        raise ValueError("corpus.source must be 'upload', 'path', or 'bundled'.")
    cpath = corpus.get('path', 'corpus.txt')
    if not isinstance(cpath, str) or not cpath.strip() or len(cpath) > 512:
        raise ValueError('corpus.path must be a non-empty string.')
    min_bytes = _require_pos_int(corpus.get('min_bytes'), 'corpus.min_bytes', 64, 500_000_000)
    max_bytes = _require_pos_int(corpus.get('max_bytes'), 'corpus.max_bytes', min_bytes, 2_000_000_000)
    clean_corpus = {
        'source': source,
        'path': cpath.strip(),
        'min_bytes': min_bytes,
        'max_bytes': max_bytes,
    }

    return {
        'preset': preset.strip(),
        'model': clean_model,
        'experts': clean_experts,
        'hyperparameters': clean_hp,
        'corpus': clean_corpus,
    }


def resolve_training(base=None, *, preset=None, cli_overrides=None, api_overrides=None):
    """Resolve training config: defaults < preset < config file < CLI < API."""
    resolved = default_training()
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
    return validate_training(resolved)


def arch_spec(training):
    t = validate_training(training)
    return {'model': t['model'], 'experts': t['experts']}


def arch_hash(training):
    canonical = json.dumps(arch_spec(training), sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


def arch_summary(training):
    model = training['model']
    experts = training['experts']
    widths = [e['width'] for e in experts]
    return (
        f"d_model={model['d_model']}, n_layers={model['n_layers']}, "
        f"n_heads={model['n_heads']}, ctx_len={model['ctx_len']}, "
        f"{len(experts)} expert{'s' if len(experts) != 1 else ''} {widths}"
    )


def baseline_steps(training):
    steps = training['hyperparameters']['steps']
    if steps['baseline'] is not None:
        return steps['baseline']
    return steps['trunk'] + len(training['experts']) * steps['expert']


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


def defaults():
    local = lan_ip()
    return {
        'schema_version': SCHEMA_VERSION,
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
        },
        'remote_address': '',
        'broker': {
            'enabled': False,
            'urls': [],
            'active_index': None,
            'network_name': '',
            'share_capacity': True,
            'listen_port': 8710,
        },
        'hardware': {
            'device': 'auto',
            'precision': 'auto',
            'merge_device': 'auto',
        },
        'training': default_training(),
        'workers': {},
    }


def migrate_v1(raw):
    """Losslessly map a v1 flat config dict into schema_version 2."""
    cfg = defaults()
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
    cfg = _deep_merge(defaults(), raw)
    cfg['schema_version'] = SCHEMA_VERSION
    cfg['training'] = validate_training(cfg.get('training', {}))
    return cfg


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
    out['training'] = validate_training(out.get('training', {}))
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
    cfg['network'] = {
        'bind_host': v['bind_host'],
        'port': v['port'],
        'advertise_host': v['advertise_host'],
        'wan_ip': v['wan_ip'],
    }
    cfg.setdefault('broker', defaults()['broker'])
    cfg['broker']['urls'] = v['masterservers']
    cfg['broker']['active_index'] = v['masterserver_index']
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
