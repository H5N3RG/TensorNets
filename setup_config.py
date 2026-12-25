"""Initialisation for setup.sh (stdlib only)."""
import argparse
import os
from pathlib import Path
import shutil
import sys
import config


def systemd_quote(text):
    if any(c in text for c in '\n\r\x00'):
        raise ValueError('Ungültiger Pfad für systemd.')
    return '"' + text.replace('\\', '\\\\').replace('"', '\\"').replace('%', '%%').replace('$', '$$') + '"'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--host', default=''); p.add_argument('--port', default='')
    p.add_argument('--corpus', default=''); p.add_argument('--python', required=True)
    p.add_argument('--systemd', action='store_true')
    a = p.parse_args()
    cfg = config.load()
    if a.host:
        cfg['bind_host'] = a.host
        cfg['advertise_host'] = a.host if a.host != '0.0.0.0' else config.lan_ip()
    if a.port:
        cfg['port'] = int(a.port)
    cfg.update(config.validate_network(cfg))
    if a.corpus:
        src = Path(a.corpus).expanduser().resolve()
        dst = config.ROOT / 'corpus.txt'
        if src.stat().st_size <= 20000:
            raise ValueError('Korpus muss größer als 20.000 Bytes sein.')
        if dst.exists() and src != dst.resolve():
            raise ValueError('corpus.txt existiert bereits; über das Panel bewusst ersetzen.')
        if not dst.exists(): shutil.copyfile(src, dst)
    config.save(cfg)
    token = config.token()
    print(f"Panel: {config.panel_url(cfg)}\nBind: {cfg['bind_host']}:{cfg['port']}\nLAN: {config.lan_ip()}\nTailscale: {config.tailnet_ip() or 'nicht erkannt'}\nToken: {token}")
    if not (config.ROOT/'corpus.txt').exists():
        print('Kein Korpus: im Panel eine UTF-8-Textdatei hochladen.')
    if a.systemd:
        unit_dir = Path(os.environ.get('XDG_CONFIG_HOME', str(Path.home()/'.config'))) / 'systemd' / 'user'
        unit_dir.mkdir(parents=True, exist_ok=True)
        unit = unit_dir / 'tensornets.service'
        content = f'''[Unit]
Description=TensorNets Coordinator and Control Panel

[Service]
Type=simple
WorkingDirectory={systemd_quote(str(config.ROOT))}
ExecStart={systemd_quote(str(Path(a.python).absolute()))} -u {systemd_quote(str(config.ROOT/'server.py'))}
Restart=on-failure
RestartSec=5
UMask=0077
NoNewPrivileges=yes

[Install]
WantedBy=default.target
'''
        if unit.exists() and unit.read_text() != content:
            raise ValueError(f'Abweichende Unit {unit} existiert bereits; nicht überschrieben.')
        unit.write_text(content, encoding='utf-8')
        print(f'User-Unit: {unit}')


if __name__ == '__main__':
    try: main()
    except (OSError, ValueError, KeyError) as e:
        print(f'Setup fehlgeschlagen: {e}', file=sys.stderr); sys.exit(1)
