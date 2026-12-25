"""Persistent local settings; never contact an external service for discovery."""
import ipaddress
import json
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
TOKEN_FILE = STATE / 'token'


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
    return {'bind_host': local, 'port': 8700, 'advertise_host': local,
            'wan_ip': '', 'masterservers': [], 'masterserver_index': None, 'workers': {},
            'roles': {'coordinator': True, 'worker': True, 'target': 'local', 'device': 'auto'}, 'remote_address': ''}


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
    if CONFIG.exists():
        cfg = defaults()
        cfg.update(json.loads(CONFIG.read_text(encoding='utf-8')))
        return cfg
    return defaults()


def save(cfg):
    write_atomic(CONFIG, json.dumps(cfg, indent=2, ensure_ascii=False) + '\n')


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
        raise ValueError('Leere Token-Datei; bitte prüfen statt unbemerkt rotieren.')
    return value


def validate_network(raw):
    host = str(ipaddress.IPv4Address(raw['bind_host']))
    port = raw['port']
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError('Port muss zwischen 1 und 65535 liegen.')
    advertised = raw['advertise_host'].strip()
    if not advertised or len(advertised) > 253 or not all(c.isascii() and (c.isalnum() or c in '.-') for c in advertised):
        raise ValueError('Angekündigte Adresse: IPv4 oder DNS-Name ohne Schema/Port.')
    if advertised == '0.0.0.0':
        raise ValueError('0.0.0.0 ist keine erreichbare Worker-Adresse.')
    wan = raw.get('wan_ip', '').strip()
    if wan:
        wan = str(ipaddress.ip_address(wan))
    urls = raw.get('masterservers', [])
    if not isinstance(urls, list) or len(urls) > 32:
        raise ValueError('Maximal 32 Masterserver-Adressen.')
    clean = []
    for value in urls:
        if not isinstance(value, str) or len(value) > 512 or any(c.isspace() for c in value):
            raise ValueError('Ungültige Masterserver-URL.')
        p = urlsplit(value)
        if p.scheme not in ('http', 'https') or not p.hostname or p.username or p.password or p.query or p.fragment:
            raise ValueError('Masterserver: HTTP(S)-URL ohne Zugangsdaten, Query oder Fragment.')
        _ = p.port
        if value in clean:
            raise ValueError('Masterserver-Liste enthält doppelte URLs.')
        clean.append(value)
    index = raw.get('masterserver_index')
    if index is not None and (type(index) is not int or not 0 <= index < len(clean)):
        raise ValueError('Masterserver-Index ist ungültig.')
    return {'bind_host': host, 'port': port, 'advertise_host': advertised, 'wan_ip': wan,
            'masterservers': clean, 'masterserver_index': index}


def panel_url(cfg):
    return f"http://{cfg['advertise_host']}:{cfg['port']}"
