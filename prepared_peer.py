"""Private, content-addressed serving of worker-built corpus tiles.

Only explicitly published tiles can be requested, with per-digest HMAC access.
The coordinator observes the worker's IP and receives the ephemeral port/key
over its existing authenticated worker channel. No origin credentials travel.
"""
import hashlib
import hmac
import json
import os
import re
import secrets
import threading
import urllib.request
from urllib.parse import urlparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import shutil

import corpus_builder as cb
import corpus_store as registry
from tensornets.network import swarm
import eventlog

SCOPE = "prepared-v1"
DIGEST = re.compile(r"[a-f0-9]{64}")


def token(key, digest):
    return hmac.new(key.encode(), digest.encode(), hashlib.sha256).hexdigest()


class Peer:
    def __init__(self, coordinator, root, *, private_swarm=False, port=None):
        parsed = urlparse(coordinator)
        self.ip = swarm.route_ip(parsed.hostname, parsed.port or (443 if parsed.scheme=="https" else 80))
        self.root = Path(root)
        self.cache = self.root / "dataset_cache"
        self.published = self.root / "prepared_published"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.published.mkdir(parents=True, exist_ok=True)
        self.key = secrets.token_hex(32)
        self.private_swarm = private_swarm
        self.session = None
        self.lock = threading.RLock()
        peer = self
        class H(BaseHTTPRequestHandler):
            def log_message(self, *_): pass
            def do_GET(self):
                m = re.fullmatch(r"/(tile|seed)/([a-f0-9]{64})", self.path)
                if not m or not swarm.trusted_ip(self.client_address[0]):
                    self.send_error(404);return
                kind,digest=m.groups()
                if not hmac.compare_digest(self.headers.get("X-Prepared-Token",""),token(peer.key,digest)):
                    self.send_error(403);return
                try:
                    tile=json.loads((peer.published/digest).read_text())
                    tile=registry.validate_tile(tile)
                    path=peer.cache/digest
                    if tile["sha256"]!=digest or not registry._verify_file(path,tile):
                        raise ValueError("Missing or corrupt tile")
                    if kind=="seed":
                        with peer.lock:
                            if not peer.private_swarm or not swarm.shareable_tile(tile):
                                self.send_error(409);return
                            if peer.session is None:
                                peer.session=swarm.Session(peer.ip,peer.published)
                            encoded=peer.session.seed(path,SCOPE,digest,tile["size_bytes"],immutable=True)
                            data=json.dumps({"torrent":encoded,"port":peer.session.port}).encode()
                        self.send_response(200);self.send_header("Content-Length",str(len(data)));self.end_headers();self.wfile.write(data)
                    else:
                        with path.open("rb") as f:
                            self.send_response(200);self.send_header("Content-Length",str(tile["size_bytes"]));self.end_headers()
                            shutil.copyfileobj(f,self.wfile,1024*1024)
                except (OSError,ValueError,KeyError,ImportError,RuntimeError):
                    try:self.send_error(404)
                    except OSError:pass
        port=int(os.environ.get("TNS_PREPARED_PORT","0")) if port is None else port
        if not 0<=port<=65535:raise ValueError("Invalid prepared peer port")
        self.http=ThreadingHTTPServer((self.ip,port),H)
        self.http.daemon_threads=True
        self.thread=threading.Thread(target=self.http.serve_forever,daemon=True)
        self.thread.start()

    def set_swarm_enabled(self,enabled):
        with self.lock:
            self.private_swarm=enabled
            if not enabled and self.session:
                self.session.close();self.session=None

    def advertise(self):
        return {"port":self.http.server_port,"key":self.key}

    def publish(self,tile):
        tile=registry.validate_tile(tile)
        if not tile["url"].startswith("tns://prepared/") or not registry._verify_file(self.cache/tile["sha256"],tile):
            raise ValueError("Cannot publish unverified prepared tile")
        cb.atomic_json(self.published/tile["sha256"],tile)

    def close(self):
        self.http.shutdown();self.http.server_close()
        with self.lock:
            if self.session:self.session.close();self.session=None


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kw):return None


def fetch(tile, out, location, *, use_swarm=False, directory=None):
    """Fetch only from a coordinator-authorized private peer, then verify at CAS boundary."""
    ip,port,digest=location["ip"],location["port"],tile["sha256"]
    if not swarm.trusted_ip(ip) or type(port) is not int or not 1<=port<=65535:
        raise ValueError("Invalid prepared peer endpoint")
    key=location["token"]
    if not isinstance(key,str) or not DIGEST.fullmatch(key):raise ValueError("Invalid prepared peer access token")
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),_NoRedirect())
    def req(kind):
        return urllib.request.Request(f"http://{ip}:{port}/{kind}/{digest}",headers={"X-Prepared-Token":key})
    if use_swarm and location.get("swarm") and directory is not None and swarm.shareable_tile(tile):
        session=None
        try:
            with opener.open(req("seed"),timeout=10) as r:
                report=json.loads(r.read(2_000_001))
            bind=swarm.route_ip(ip,port)
            session=swarm.Session(bind,directory)
            path=session.download({"torrent":report["torrent"],"peers":[[ip,report["port"]]]},SCOPE,digest,tile["size_bytes"])
            with path.open("rb") as f:shutil.copyfileobj(f,out,1024*1024)
            return
        except Exception as ex:
            eventlog.emit("swarm","prepared_seed_fallback","Prepared origin seed unavailable; using authenticated peer HTTP","WARN",sha256=digest[:12],error_type=type(ex).__name__)
        finally:
            if session:session.close()
    with opener.open(req("tile"),timeout=60) as r:
        count=0;sha=hashlib.sha256()
        while True:
            chunk=r.read(1024*1024)
            if not chunk:break
            count+=len(chunk)
            if count>tile["size_bytes"]:raise ValueError("Prepared peer exceeded pinned size")
            sha.update(chunk);out.write(chunk)
        if count!=tile["size_bytes"] or sha.hexdigest()!=digest:
            raise ValueError("Prepared peer failed SHA-256/size verification")
    eventlog.emit("transfer","prepared_peer_http","Prepared tile received directly from worker",sha256=digest[:12],bytes_total=count)
