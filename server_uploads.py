"""Checkpoint upload limits, early authentication, and streaming to disk."""
import hashlib
import json
import logging
import os
import re
import secrets
import threading
import time
import eventlog
from contextlib import contextmanager
from http import HTTPStatus
from types import SimpleNamespace
from urllib.parse import urlparse, unquote

from flask import Request, current_app, request
from waitress.channel import HTTPChannel
from waitress.parser import HTTPRequestParser
from waitress.utilities import Error
from werkzeug.datastructures import EnvironHeaders
from werkzeug.wsgi import get_path_info

import config
import server_auth
import server_state

ORDINARY_REQUEST_LIMIT = 50_000_000
CHUNK_SIZE = 1024 * 1024
TRANSFER_LOG_INTERVAL = 5
KEY = "checkpoint_upload_limit_bytes"

_RUN_UPLOAD = re.compile(r"/api/runs/[^/]+/upload")
_FED_UPLOAD = re.compile(r"/api/federation/runs/([^/]+)/artifacts/([^/]+)")

_log = logging.getLogger("waitress")
_sync_lock = threading.RLock()
_disk_watch = None


class UploadError(Exception):
    def __init__(self, message, code=400, limit=None):
        super().__init__(message)
        self.code = code
        self.limit = limit

    def body(self):
        out = {"error": str(self)}
        if self.limit is not None:
            out["limit_bytes"] = self.limit
        return out


def _read_disk_limit():
    try:
        st = config.CONFIG.stat()
    except FileNotFoundError:
        return None
    signature = (str(config.CONFIG), st.st_ino, st.st_mtime_ns, st.st_size)
    return signature


def _disk_limit_value():
    raw = json.loads(config.CONFIG.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("config.json must contain a JSON object.")
    net = raw.get("network") or {}
    if not isinstance(net, dict):
        raise ValueError("network must be a JSON object.")
    return config.validate_checkpoint_upload_limit(net.get(KEY, config.DEFAULT_CHECKPOINT_UPLOAD_LIMIT))


def enable_disk_sync():
    """Pick up changes made to the config file by the local CLI without a restart."""
    global _disk_watch
    with _sync_lock:
        try:
            sig = _read_disk_limit()
            value = _disk_limit_value() if sig is not None else config.DEFAULT_CHECKPOINT_UPLOAD_LIMIT
            _disk_watch = {"signature": sig, "value": value}
        except (OSError, ValueError):
            _disk_watch = {"signature": None, "value": _memory_limit()}
        config._checkpoint_limit_save_hook = _save_with_sync


def _sync_disk():
    with _sync_lock:
        if _disk_watch is None:
            return
        try:
            sig = _read_disk_limit()
            if sig is None or sig == _disk_watch["signature"]:
                return
            value = _disk_limit_value()
        except (OSError, ValueError) as ex:
            _log.warning("Could not reload checkpoint upload limit: %s", ex)
            return
        changed = value != _disk_watch["value"]
        _disk_watch["signature"] = sig
        _disk_watch["value"] = value
        if changed:
            net = dict(server_state.settings.get("network") or {})
            net[KEY] = value
            server_state.settings["network"] = net


def _save_with_sync(out):
    with _sync_lock:
        if _disk_watch is not None:
            try:
                sig = _read_disk_limit()
                disk_value = _disk_limit_value() if sig is not None else None
            except (OSError, ValueError):
                disk_value = None
            net = out.get("network")
            if (
                disk_value is not None
                and disk_value != _disk_watch["value"]
                and isinstance(net, dict)
                and net.get(KEY) == _disk_watch["value"]
            ):
                # Preserve a change made by the local CLI that this process has not seen yet.
                net[KEY] = disk_value
                current = dict(server_state.settings.get("network") or {})
                current[KEY] = disk_value
                server_state.settings["network"] = current
        config.write_atomic(config.CONFIG, json.dumps(out, indent=2, ensure_ascii=False) + "\n")
        if _disk_watch is not None:
            _disk_watch["signature"] = _read_disk_limit()
            _disk_watch["value"] = out["network"][KEY]


def _memory_limit():
    net = server_state.settings.get("network") or {}
    return config.validate_checkpoint_upload_limit(net.get(KEY, config.DEFAULT_CHECKPOINT_UPLOAD_LIMIT))


def checkpoint_limit():
    _sync_disk()
    return _memory_limit()


def preserve_external_limit(updated):
    """Apply an external CLI change before the server saves other settings."""
    _sync_disk()
    net = updated.get("network")
    if isinstance(net, dict) and KEY in (server_state.settings.get("network") or {}):
        updated["network"] = {**net, KEY: _memory_limit()}


def upload_kind(method, path):
    if method == "POST" and (path == "/api/upload" or _RUN_UPLOAD.fullmatch(path)):
        return "checkpoint"
    if method in ("POST", "PUT"):
        m = _FED_UPLOAD.fullmatch(path)
        if m and m.group(2).endswith((".pt", ".safetensors")):
            return "federation"
    return None


def federation_authorized(run_id, req=None):
    req = request if req is None else req
    lease_tok = req.headers.get("X-Lease-Token", "")
    local_tok = req.headers.get("X-Token", "")
    return bool(
        server_state.federation.authorize_lease_token(run_id, lease_tok)
        or secrets.compare_digest(local_tok.encode("utf-8"), server_state.TOKEN.encode("utf-8"))
        or server_state.radar_manager.verify_peer_request(
            req.headers.get("X-Peer-Id", ""),
            req.headers.get("X-Peer-Secret", ""),
        )
    )


def format_size(size):
    return f"{size:,} bytes ({size / 1_000_000:.1f} MB)"


def too_large(path, size, limit, checkpoint=True):
    if checkpoint:
        msg = (
            f"Checkpoint upload rejected for {path}: upload size {format_size(size)} exceeds "
            f"the checkpoint upload limit of {format_size(limit)}. "
            f"Increase network.checkpoint_upload_limit_bytes in Network > Address & ports "
            f"or with 'tns config set network.checkpoint_upload_limit_bytes <bytes>'."
        )
    else:
        msg = f"Request rejected for {path}: request size {format_size(size)} exceeds the limit of {format_size(limit)}."
    try:
        server_state.event("Coordinator", msg, "WARN")
    except Exception:
        pass
    _log.warning(msg)
    return UploadError(msg, 413, limit)


class UploadRequest(Request):
    """Per-request Flask limit, compatible with Flask 3.0 and newer."""

    @property
    def max_content_length(self):
        path = self.path
        kind = upload_kind(self.method, path)
        if kind is not None:
            try:
                same = urlparse(self.full_path).path == path
            except ValueError:
                same = False
            if same:
                return checkpoint_limit()
        if current_app:
            return current_app.config["MAX_CONTENT_LENGTH"]
        return ORDINARY_REQUEST_LIMIT

    @max_content_length.setter
    def max_content_length(self, value):
        self._max_content_length = value


def _create_temp(directory, prefix):
    directory.mkdir(parents=True, exist_ok=True)
    while True:
        tmp = directory / f".{prefix}.{secrets.token_hex(8)}.tmp"
        try:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o666)
            return tmp, fd
        except FileExistsError:
            continue


@contextmanager
def receive_to_temp(directory, prefix, limit, checkpoint=True):
    """Stream the current request body to a temporary file; remove it unless replaced."""
    path = request.path
    length = request.content_length
    if length is not None and length < 0:
        raise UploadError("Invalid length", 400)
    if length is not None and length > limit:
        raise too_large(path, length, limit, checkpoint)

    tmp, fd = _create_temp(directory, prefix)
    info = {"path": tmp, "size": 0, "sha256": ""}
    try:
        digest = hashlib.sha256()
        total = 0
        source = request.environ.get("wsgi.input")
        terminated = "wsgi.input_terminated" in request.environ
        with os.fdopen(fd, "wb") as out:
            while source is not None:
                if length is not None:
                    remaining = length - total
                    if remaining <= 0:
                        break
                    want = min(CHUNK_SIZE, remaining)
                elif terminated:
                    want = min(CHUNK_SIZE, limit - total + 1)
                else:
                    break
                chunk = source.read(want)
                if not chunk:
                    break
                total += len(chunk)
                if total > limit:
                    raise too_large(path, total, limit, checkpoint)
                out.write(chunk)
                digest.update(chunk)
        if length is not None and total != length:
            raise UploadError(f"Incomplete upload: received {total:,} of {length:,} bytes.", 400)
        info["size"] = total
        info["sha256"] = digest.hexdigest()
        yield info
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


class _JSONError(Error):
    def __init__(self, code, body):
        super().__init__("")
        self.code = code
        self.reason = HTTPStatus(code).phrase
        self.payload = body

    def to_response(self, ident=None):
        body = json.dumps(self.payload).encode("utf-8")
        return (
            f"{self.code} {self.reason}",
            [("Content-Type", "application/json"), ("Cache-Control", "no-store")],
            body,
        )


class _ParserAdjustments:
    def __init__(self, adj):
        self._adj = adj
        self.max_request_body_size = adj.max_request_body_size

    def __getattr__(self, name):
        return getattr(self._adj, name)


class UploadRequestParser(HTTPRequestParser):
    """Enforce route-specific limits before Waitress buffers the request body."""

    upload_kind = None
    upload_limit = None
    upload_path = ""
    early_error = None

    def __init__(self, adj):
        super().__init__(_ParserAdjustments(adj))
        self._transfer_started = None
        self._transfer_last = 0
        self._transfer_reported = 0
        self._transfer_run_id = None
        self._transfer_job_id = None
        self._transfer_worker = "Coordinator"
        self._transfer_id = secrets.token_hex(6)

    def _reject(self, code, body):
        self.error = _JSONError(code, body)
        self.early_error = self.error
        self.completed = True
        # Waitress would otherwise send 100 Continue and resume reading the body.
        self.expect_continue = False
        self.close()
        self.body_rcv = None

    def _transfer_event(self, code, message, done, level="INFO"):
        if self._transfer_started is None:
            return
        try:
            server_state.event(self._transfer_worker, message, level, category="transfer", code=code,
                               run_id=self._transfer_run_id, job_id=self._transfer_job_id,
                               details={"transfer_id": self._transfer_id, "direction": "receive",
                                        **eventlog.transfer_fields(done, None if self.chunked else self.content_length, self._transfer_started)})
        except Exception:
            pass

    def parse_header(self, header_plus):
        super().parse_header(header_plus)
        path = self.path
        if path.startswith("/"):
            path = "/" + path.lstrip("/")
        path = get_path_info({"PATH_INFO": path})
        method = self.command.decode("latin-1") if isinstance(self.command, bytes) else self.command
        kind = upload_kind(method, path)
        if kind is None:
            return
        try:
            if urlparse(f"{path}?{self.query}").path != path:
                return
        except ValueError:
            return
        self.upload_kind = kind
        self.upload_path = path
        if self.body_rcv is None:
            return
        try:
            env = {"HTTP_" + k: v for k, v in self.headers.items()}
            req = SimpleNamespace(headers=EnvironHeaders(env))
            if kind == "federation":
                run_id = _FED_UPLOAD.fullmatch(path).group(1)
                authorized = federation_authorized(run_id, req)
                denied = {"error": "Invalid or expired lease token"}
            else:
                authorized = server_auth.is_admin_token(req) or server_auth.is_worker_peer_authorized(path, req)
                denied = {"error": "Invalid token"}
            if not authorized:
                self._reject(403, denied)
                return
            if kind == "checkpoint" and not server_state.settings["roles"]["coordinator"]:
                self._reject(409, {"error": "This instance's coordinator role is disabled"})
                return
            limit = checkpoint_limit()
            self.upload_limit = limit
            # Waitress rejects bodies when size >= max_request_body_size.
            self.adj.max_request_body_size = limit + 1
            if not self.chunked and self.content_length > limit:
                err = too_large(path, self.content_length, limit)
                self._reject(err.code, err.body())
                return
            # This parser sees network bytes before Waitress hands a fully buffered
            # request to Flask. Do not confuse later disk copy with wire receipt.
            self._transfer_started = self._transfer_last = time.monotonic()
            if kind == "checkpoint":
                match = _RUN_UPLOAD.fullmatch(path)
                self._transfer_run_id = path.split("/")[3] if match else server_state.active_run_id
                claimed = unquote(req.headers.get("X-TNS-Worker", ""))
                job = server_state.active.get(claimed)
                pref = server_state.settings.get("workers", {}).get(claimed, {})
                peer = req.headers.get("X-Peer-Id", "")
                eid = req.headers.get("X-TNS-Event-Id")
                if job and job.get("run_id") == self._transfer_run_id and (not peer or pref.get("peer_id") == peer):
                    self._transfer_worker = claimed
                    if eid and eid == job.get("event_id"):
                        self._transfer_job_id = job.get("job_id")
            elif kind == "federation":
                self._transfer_run_id = _FED_UPLOAD.fullmatch(path).group(1)
            self._transfer_event("wire_receive_start", "Coordinator accepted authenticated upload headers", 0)
        except Exception as ex:
            _log.exception("Could not check checkpoint upload request")
            self._reject(500, {"error": f"Could not check checkpoint upload: {ex}"})

    def received(self, data):
        was_body = self.body_rcv is not None
        n = super().received(data)
        if self.early_error is not None:
            self.error = self.early_error
            self.completed = True
            self.expect_continue = False
        elif self.error is not None and self.error.code == 413:
            if self.upload_kind is not None and self.upload_limit is not None:
                size = self.body_bytes_received if was_body else self.content_length
                err = too_large(self.upload_path, size, self.upload_limit)
            else:
                size = self.body_bytes_received if was_body else self.content_length
                path = getattr(self, "path", "") or ""
                err = too_large(path, size, ORDINARY_REQUEST_LIMIT, checkpoint=False)
            self._reject(err.code, err.body())
        if self._transfer_started is not None and not self.early_error and self.error is None:
            done = self.body_bytes_received
            now = time.monotonic()
            if done > self._transfer_reported and (now-self._transfer_last >= TRANSFER_LOG_INTERVAL or self.completed):
                self._transfer_event("wire_receive_done" if self.completed else "wire_receive_progress",
                                     "Coordinator received entire HTTP body" if self.completed else "Coordinator receiving HTTP body", done)
                self._transfer_reported = done
                self._transfer_last = now
        return n


class UploadChannel(HTTPChannel):
    parser_class = UploadRequestParser


def create_http_server(create_server, app, **kwargs):
    srv = create_server(app, max_request_body_size=ORDINARY_REQUEST_LIMIT, **kwargs)
    if hasattr(srv, "channel_class"):
        servers = [srv]
    else:
        servers = [item for item in list(srv.map.values()) if hasattr(item, "channel_class")]
    for item in servers:
        item.channel_class = UploadChannel
    enable_disk_sync()
    return srv
