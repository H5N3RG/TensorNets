"""Initialize settings, cluster token, optional corpus, and optional systemd user unit."""
import argparse
import os
import shutil
import sys
from pathlib import Path
import config


def systemd_quote(value):
    return '"' + value.replace('\\', '\\\\').replace('"', '\\"').replace('$', '$$').replace('%', '%%') + '"'


def systemd_path(value):
    """Format a path for directives such as WorkingDirectory= that treat quotes as literal characters."""
    text = str(value)
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in text):
        raise ValueError('systemd paths must not contain newlines or control characters.')
    if not text.startswith('/'):
        raise ValueError(f'systemd WorkingDirectory must be an absolute path: {text}')
    return text.replace('%', '%%')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--host', help='Bind address (IPv4); 0.0.0.0 binds all interfaces')
    ap.add_argument('--port', help='Panel and coordinator port')
    ap.add_argument('--corpus', help='Optional UTF-8 corpus file to copy to corpus.txt')
    ap.add_argument('--preset', help='Training preset to apply: ' + ', '.join(config.list_presets()))
    ap.add_argument('--sample-corpus', nargs='?', const=config.STARTER_SAMPLE, default=None, metavar='ID', help='Copy a bundled sample corpus from samples/ to corpus.txt (default: starter_corpus)')
    ap.add_argument('--systemd', action='store_true', help='Write a systemd user service unit')
    ap.add_argument('--python', default=sys.executable)
    a = ap.parse_args()
    cfg = config.load()
    config.training_data_dir()
    net = dict(cfg['network'])
    if a.host:
        net['bind_host'] = a.host
        net['advertise_host'] = a.host if a.host != '0.0.0.0' else config.lan_ip()
    if a.port:
        net['port'] = int(a.port)
    config.apply_network(cfg, {'network': net, 'broker': cfg['broker']})
    if a.corpus and a.sample_corpus:
        raise ValueError('Use either --corpus or --sample-corpus, not both.')
    if a.preset:
        config.apply_preset(cfg, a.preset)
        print(f"Preset: {a.preset} ({config.arch_summary(cfg['training'])})")
    sample = a.sample_corpus
    if not sample and not a.corpus and cfg['training']['corpus']['source'] == 'bundled' and not (config.ROOT / 'corpus.txt').exists():
        sample = config.STARTER_SAMPLE
    if sample:
        src = config.sample_path(sample).resolve()
        dst = config.ROOT / 'corpus.txt'
        min_bytes = cfg['training']['corpus']['min_bytes']
        if src.stat().st_size < min_bytes:
            raise ValueError(f'Sample corpus must be at least {min_bytes:,} bytes.')
        if dst.exists():
            print('corpus.txt already exists; keeping it (replace it through the panel).')
        else:
            shutil.copyfile(src, dst)
            cfg['training']['corpus']['source'] = 'bundled'
            print(f'Sample corpus: copied samples/{src.name} to corpus.txt ({dst.stat().st_size:,} bytes)')
    if a.corpus:
        src = Path(a.corpus).expanduser().resolve()
        dst = config.ROOT / 'corpus.txt'
        min_bytes = cfg['training']['corpus']['min_bytes']
        if src.stat().st_size < min_bytes:
            raise ValueError(f'Corpus must be at least {min_bytes:,} bytes.')
        if dst.exists() and src != dst.resolve():
            raise ValueError('corpus.txt already exists; explicitly replace it through the panel.')
        if not dst.exists():
            shutil.copyfile(src, dst)
    config.save(cfg)
    tok = config.token()
    print(f"Panel: {config.panel_url(cfg)}\nBind: {cfg['network']['bind_host']}:{cfg['network']['port']}\nLAN: {config.lan_ip()}\nTailscale: {config.tailnet_ip() or 'not detected'}\nToken: {tok}")
    if not (config.ROOT / 'corpus.txt').exists():
        print('No corpus: upload a UTF-8 text file through the panel.')
    if a.systemd:
        unit_dir = Path(os.environ.get('XDG_CONFIG_HOME', str(Path.home() / '.config'))) / 'systemd' / 'user'
        unit_dir.mkdir(parents=True, exist_ok=True)
        unit = unit_dir / 'tensornets.service'
        content = f'''[Unit]
Description=TensorNets Coordinator and Control Panel

[Service]
Type=simple
WorkingDirectory={systemd_path(config.ROOT)}
ExecStart={systemd_quote(str(Path(a.python).absolute()))} -u {systemd_quote(str(config.ROOT / 'server.py'))}
Restart=on-failure
RestartSec=5
UMask=0077
NoNewPrivileges=yes

[Install]
WantedBy=default.target
'''
        if unit.exists() and unit.read_text() != content:
            raise ValueError(f'A different unit already exists at {unit}; it was not overwritten.')
        unit.write_text(content, encoding='utf-8')
        print(f'User unit: {unit}')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError) as e:
        print(f'Setup failed: {e}', file=sys.stderr)
        sys.exit(1)
