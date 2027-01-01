"""Authentication and response helpers for TensorNets server."""
import json
import re
import secrets

from flask import Response, request

import server_state


def json_response(body, kind="application/json", code=200):
    if kind == "application/json":
        body = json.dumps(body).encode()
    return Response(body, status=code, content_type=kind, headers={
        "Cache-Control": "no-store",
        "X-Content-Type-Options": "nosniff",
    })


def valid_token(tok):
    return isinstance(tok, str) and 12 <= len(tok) <= 256 and tok.isascii() and all(32 < ord(c) < 127 for c in tok)


def is_admin_token(req=None):
    req = request if req is None else req
    return secrets.compare_digest(req.headers.get("X-Token", "").encode(), server_state.TOKEN.encode())


def is_worker_peer_authorized(path, req=None):
    req = request if req is None else req
    is_worker_path = (
        path in ("/api/poll", "/api/heartbeat", "/api/progress", "/api/job-done", "/api/corpus", "/api/trunk", "/api/upload", "/api/data/builder/worker", "/api/data/preprocessing/worker")
        or bool(re.match(r"^/api/runs/[^/]+/(corpus|trunk|tokenizer|upload|swarm|posttrain-base|resume-source)$", path))
        or bool(re.fullmatch(r"/api/runs/[^/]+/prepared/[0-9a-f]{64}(?:/locations|/replica)?", path))
        or bool(re.fullmatch(r"/api/data/preprocessing/[0-9a-f]{64}/source/[0-9a-f]{64}(?:/locations)?", path))
        or bool(re.fullmatch(r"/api/runs/[^/]+/tokens/[0-9]{1,3}", path))
    )
    return is_worker_path and server_state.radar_manager.verify_peer_request(
        req.headers.get("X-Peer-Id", ""),
        req.headers.get("X-Peer-Secret", ""),
    )


def _require_api_token():
    if not is_admin_token():
        return json_response({"error": "Invalid token"}, code=403)
    return None


def _openai_error(message, *, code=400, err_type="invalid_request_error", err_code=None):
    payload = {
        "error": {
            "message": str(message),
            "type": err_type,
            "code": err_code,
        }
    }
    return json_response(payload, code=code)


def _extract_openai_token(req):
    auth = req.headers.get("Authorization", "")
    if isinstance(auth, str) and auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return req.headers.get("X-Token", "").strip()


def _authorize_openai(req):
    provided = _extract_openai_token(req)
    if not provided or not secrets.compare_digest(provided.encode("utf-8"), server_state.TOKEN.encode("utf-8")):
        return _openai_error(
            "Invalid API key or token. Pass 'Authorization: Bearer <token>' or 'X-Token: <token>'.",
            code=401,
            err_type="authentication_error",
            err_code="invalid_api_key",
        )
    return None
