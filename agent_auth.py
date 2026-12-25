"""Secure local auth store (.tensornets/agent_auth.json) and official OpenAI
Open-Source "Sign in with ChatGPT" (SIWC) OAuth 2.0 PKCE flow.

Never writes raw tokens or API keys to config.json, never logs raw tokens or
URLs containing ID-token hints, and never exposes raw token strings in public
status summaries.
"""
import base64
import hashlib
import hmac
import html
import json
import logging
import os
import secrets
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import config

_LOG = logging.getLogger("tensornets.agent_auth")

_STORE_LOCK = threading.RLock()
_PKCE_LOCK = threading.RLock()
_REFRESH_LOCK = threading.RLock()
_JWKS_LOCK = threading.RLock()
_CALLBACK_LOCK = threading.RLock()

_PENDING_PKCE = {}
_PKCE_TTL_S = 900  # 15 minutes
_HOST_META_KEY = "__host__"

# Official OpenAI Open-Source "Sign in with ChatGPT" (SIWC) constants.
# Overrideable via environment variables only for testing or custom gateways.
SIWC_ISSUER_DEFAULT = "https://auth.openai.com"
SIWC_AUTHORIZE_URL_DEFAULT = "https://auth.openai.com/api/accounts/authorize"
SIWC_TOKEN_URL_DEFAULT = "https://auth.openai.com/api/accounts/oauth/token"
SIWC_JWKS_URL_DEFAULT = "https://auth.openai.com/.well-known/jwks.json"
SIWC_RESOURCE_DEFAULT = "https://api.openai.com/v1"
SIWC_DYNAMIC_CLIENT_ID = "dynamic_agent_client"
SIWC_AGENT_NAME_HINT = "TensorNets"
SIWC_REQUIRED_PLAN_SCOPE = "chatgpt.tokens.use.direct"
SIWC_SCOPES = (
    "openid profile email offline_access resource.invoke "
    "chatgpt.tokens.use.direct"
)

_UNUSABLE_REFRESH_ERRORS = frozenset({
    "invalid_grant",
    "invalid_refresh_token",
    "token_expired",
    "refresh_token_expired",
    "refresh_token_invalidated",
    "refresh_token_reused",
})

_CALLBACK = {
    "provider": None,
    "server": None,
    "thread": None,
    "timer": None,
    "listening": False,
    "completed": False,
    "error": "",
    "port": None,
    "redirect_uri": "",
}
_CALLBACK_TIMEOUT_S = 300.0
_REFRESH_SKEW_S = 60.0

# In-memory JWKS cache keyed by JWKS URL: {url: {"keys": [...], "fetched_at": float}}
_JWKS_CACHE = {}
_JWKS_CACHE_TTL_S = 300.0

# RFC 8017 PKCS#1 v1.5 DigestInfo DER prefixes for RSA signature verification
_PKCS1_DIGEST_PREFIXES = {
    "RS256": (hashlib.sha256, bytes.fromhex("3031300d060960864801650304020105000420")),
    "RS384": (hashlib.sha384, bytes.fromhex("3041300d060960864801650304020205000430")),
    "RS512": (hashlib.sha512, bytes.fromhex("3051300d060960864801650304020305000440")),
}


def auth_file_path() -> Path:
    return config.AGENT_AUTH_FILE


def _norm_key(provider_id: str) -> str:
    key = str(provider_id or "").strip().lower()
    if not key or key == _HOST_META_KEY:
        raise ValueError("Provider ID is required")
    return key


def _mask_token(tok: str) -> str:
    s = str(tok or "").strip()
    if not s:
        return ""
    if len(s) <= 8:
        return "****"
    return f"{s[:4]}...{s[-4:]}"


def _b64url_decode(segment: str) -> bytes:
    pad = "=" * (-len(segment) % 4)
    return base64.urlsafe_b64decode(segment + pad)


def _siwc_issuer() -> str:
    return (
        os.environ.get("TENSORNETS_OPENAI_OAUTH_ISSUER", "").strip()
        or SIWC_ISSUER_DEFAULT
    ).rstrip("/")


def _siwc_authorize_url() -> str:
    return (
        os.environ.get("TENSORNETS_OPENAI_OAUTH_AUTHORIZE_URL", "").strip()
        or SIWC_AUTHORIZE_URL_DEFAULT
    )


def _siwc_token_url() -> str:
    return (
        os.environ.get("TENSORNETS_OPENAI_OAUTH_TOKEN_URL", "").strip()
        or SIWC_TOKEN_URL_DEFAULT
    )


def _siwc_jwks_url() -> str:
    return (
        os.environ.get("TENSORNETS_OPENAI_OAUTH_JWKS_URL", "").strip()
        or SIWC_JWKS_URL_DEFAULT
    )


def _siwc_resource() -> str:
    return (
        os.environ.get("TENSORNETS_OPENAI_OAUTH_RESOURCE", "").strip()
        or SIWC_RESOURCE_DEFAULT
    )


def _read_store() -> dict:
    path = auth_file_path()
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_store(data: dict) -> None:
    path = auth_file_path()
    state_dir = path.parent
    state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(state_dir, 0o700)
    fd, temp = tempfile.mkstemp(prefix="agent-auth-", dir=state_dir)
    try:
        os.chmod(temp, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.chmod(temp, 0o600)
        os.replace(temp, path)
        os.chmod(path, 0o600)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def get_or_create_host_id() -> str:
    """Return this host's stable, persistent ext_agent_host_id (urn:uuid:...)."""
    with _STORE_LOCK:
        store = _read_store()
        meta = store.get(_HOST_META_KEY)
        if isinstance(meta, dict):
            existing = str(meta.get("ext_agent_host_id") or "").strip()
            if existing:
                return existing
        host_id = f"urn:uuid:{uuid.uuid4()}"
        store[_HOST_META_KEY] = {
            "ext_agent_host_id": host_id,
            "created_at": time.time(),
        }
        _write_store(store)
        return host_id


def _get_raw_entry(provider_id: str):
    key = _norm_key(provider_id)
    with _STORE_LOCK:
        entry = _read_store().get(key)
        return entry if isinstance(entry, dict) else None


def _parse_scopes(scope_value) -> list:
    if isinstance(scope_value, list):
        raw = [str(s).strip() for s in scope_value if str(s).strip()]
    else:
        raw = [s.strip() for s in str(scope_value or "").split() if s.strip()]
    seen = set()
    out = []
    for s in raw:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def set_token(
    provider_id: str,
    access_token: str,
    *,
    auth_type: str = "stored_token",
    refresh_token: str = "",
    expires_at=None,
    token_type: str = "Bearer",
    account_label: str = "",
    provider_type: str = "",
    client_id: str = "",
    ext_agent_host_id: str = "",
    id_token: str = "",
    subject: str = "",
    email: str = "",
    issuer: str = "",
    scopes=None,
    plan_usage_enabled=None,
) -> dict:
    """Persist a provider credential in .tensornets/agent_auth.json (0o600)."""
    key = _norm_key(provider_id)
    tok = str(access_token or "").strip()
    if not tok:
        raise ValueError("Token must not be empty")
    if any(ord(c) < 32 or ord(c) == 127 for c in tok):
        raise ValueError("Token contains invalid control characters")

    entry = {
        "auth_type": str(auth_type or "stored_token"),
        "access_token": tok,
        "refresh_token": str(refresh_token or "").strip(),
        "expires_at": float(expires_at) if expires_at else None,
        "token_type": str(token_type or "Bearer"),
        "account_label": str(account_label or "").strip()[:120],
        "updated_at": time.time(),
    }
    if client_id and client_id != SIWC_DYNAMIC_CLIENT_ID:
        entry["client_id"] = str(client_id).strip()
    if ext_agent_host_id:
        entry["ext_agent_host_id"] = str(ext_agent_host_id).strip()
    if id_token:
        entry["id_token"] = str(id_token).strip()
    if subject:
        entry["subject"] = str(subject).strip()
    if email:
        entry["email"] = str(email).strip()[:160]
    if issuer:
        entry["issuer"] = str(issuer).strip()
    if scopes is not None:
        entry["scopes"] = _parse_scopes(scopes)
    if plan_usage_enabled is not None:
        entry["plan_usage_enabled"] = bool(plan_usage_enabled)

    with _STORE_LOCK:
        store = _read_store()
        prev = store.get(key)
        if isinstance(prev, dict):
            # Preserve registration metadata when updating tokens if not supplied
            for keep_field in ("client_id", "ext_agent_host_id", "subject", "email", "issuer"):
                if keep_field not in entry and prev.get(keep_field):
                    entry[keep_field] = prev[keep_field]
        store[key] = entry
        _write_store(store)
    return public_status(provider_id)


def _save_registration_without_plan_usage(
    provider_id: str,
    *,
    client_id: str,
    ext_agent_host_id: str,
    id_token: str,
    subject: str,
    email: str,
    issuer: str,
    scopes: list,
) -> None:
    """Record a validated registration where ChatGPT plan usage was not granted."""
    key = _norm_key(provider_id)
    with _STORE_LOCK:
        store = _read_store()
        store[key] = {
            "auth_type": "oauth",
            "access_token": "",
            "refresh_token": "",
            "expires_at": None,
            "token_type": "Bearer",
            "account_label": email or subject,
            "client_id": client_id,
            "ext_agent_host_id": ext_agent_host_id,
            "id_token": id_token,
            "subject": subject,
            "email": email,
            "issuer": issuer,
            "scopes": list(scopes),
            "plan_usage_enabled": False,
            "updated_at": time.time(),
        }
        _write_store(store)


def sign_out(provider_id: str) -> bool:
    """Clear active tokens for provider_id while retaining issued client_id mapping."""
    key = _norm_key(provider_id)
    with _PKCE_LOCK:
        _PENDING_PKCE.pop(key, None)
    stop_callback_listener(key)
    with _STORE_LOCK:
        store = _read_store()
        prev = store.get(key)
        if not isinstance(prev, dict):
            return False
        client_id = str(prev.get("client_id") or "").strip()
        if client_id and client_id != SIWC_DYNAMIC_CLIENT_ID:
            # Retain issued client_id and host mapping for future returning sign-in;
            # clear access, refresh, and ID tokens per OpenAI SIWC guidelines.
            store[key] = {
                "auth_type": "oauth",
                "access_token": "",
                "refresh_token": "",
                "id_token": "",
                "expires_at": None,
                "client_id": client_id,
                "ext_agent_host_id": str(prev.get("ext_agent_host_id") or ""),
                "subject": str(prev.get("subject") or ""),
                "email": str(prev.get("email") or ""),
                "issuer": str(prev.get("issuer") or ""),
                "scopes": [],
                "plan_usage_enabled": None,
                "updated_at": time.time(),
            }
        else:
            store.pop(key, None)
        _write_store(store)
        return True


def delete_token(provider_id: str) -> bool:
    """Remove all stored credentials and pending OAuth PKCE state for provider_id."""
    key = _norm_key(provider_id)
    with _PKCE_LOCK:
        _PENDING_PKCE.pop(key, None)
    stop_callback_listener(key)
    with _STORE_LOCK:
        store = _read_store()
        if key not in store:
            return False
        store.pop(key, None)
        _write_store(store)
        return True


def _status_extras(entry) -> dict:
    if not isinstance(entry, dict):
        return {
            "has_refresh_token": False,
            "client_id_registered": False,
            "plan_usage_enabled": None,
            "email": "",
            "scopes": [],
        }
    return {
        "has_refresh_token": bool(entry.get("refresh_token")),
        "client_id_registered": bool(
            entry.get("client_id") and entry.get("client_id") != SIWC_DYNAMIC_CLIENT_ID
        ),
        "plan_usage_enabled": entry.get("plan_usage_enabled"),
        "email": str(entry.get("email") or ""),
        "scopes": list(entry.get("scopes") or []),
    }


def public_status(provider_id: str, provider_entry: dict = None) -> dict:
    """Return a safe, secret-free auth summary for API responses and UI."""
    entry = _get_raw_entry(provider_id)
    extras = _status_extras(entry)
    if isinstance(entry, dict) and entry.get("access_token"):
        exp = entry.get("expires_at")
        expired = bool(exp and time.time() >= float(exp))
        refreshable = bool(
            expired
            and entry.get("refresh_token")
            and entry.get("client_id")
            and entry.get("client_id") != SIWC_DYNAMIC_CLIENT_ID
        )
        plan_blocked = entry.get("plan_usage_enabled") is False
        return {
            "authenticated": (not plan_blocked) and ((not expired) or refreshable),
            "refreshable": refreshable,
            "has_stored_token": True,
            "auth_type": entry.get("auth_type", "stored_token"),
            "account_label": entry.get("account_label") or entry.get("email") or "",
            "expired": expired,
            "masked_preview": _mask_token(entry.get("access_token", "")),
            "env_var": "",
            **extras,
        }

    if isinstance(provider_entry, dict):
        auth_mode = provider_entry.get("auth_mode", "none")
        env_var = provider_entry.get("api_key_env", "")
        if auth_mode == "api_key_env" and env_var:
            env_val = os.environ.get(env_var, "").strip()
            return {
                "authenticated": bool(env_val),
                "has_stored_token": False,
                "auth_type": "api_key_env",
                "account_label": f"env:{env_var}",
                "expired": False,
                "masked_preview": _mask_token(env_val) if env_val else "",
                "env_var": env_var,
                **extras,
            }
        if auth_mode == "none":
            return {
                "authenticated": True,
                "has_stored_token": False,
                "auth_type": "none",
                "account_label": "No auth required",
                "expired": False,
                "masked_preview": "",
                "env_var": "",
                **extras,
            }

    return {
        "authenticated": False,
        "has_stored_token": False,
        "auth_type": (provider_entry or {}).get("auth_mode", "none"),
        "account_label": "",
        "expired": False,
        "masked_preview": "",
        "env_var": (provider_entry or {}).get("api_key_env", ""),
        **extras,
    }


def resolve_credentials(provider_entry: dict):
    """Resolve (secret_token_or_None, auth_type_str) for runtime HTTP calls.

    Never returns credentials to API clients; only used internally by agent.py.
    """
    pid = provider_entry.get("name", "")
    auth_mode = provider_entry.get("auth_mode", "none")
    ptype = provider_entry.get("type", "openai_compatible")
    env_var = provider_entry.get("api_key_env", "")

    if auth_mode == "none":
        return None, "none"

    if auth_mode == "api_key_env":
        if env_var:
            val = os.environ.get(env_var, "").strip()
            if val:
                return val, "api_key_env"
        entry = _get_raw_entry(pid)
        if isinstance(entry, dict) and entry.get("access_token"):
            exp = entry.get("expires_at")
            if not (exp and time.time() >= float(exp)):
                return entry["access_token"], entry.get("auth_type", "stored_token")
        return None, "api_key_env"

    # oauth or stored_token
    entry = _get_raw_entry(pid)
    if isinstance(entry, dict):
        if ptype == "chatgpt_oauth" and entry.get("plan_usage_enabled") is False:
            raise RuntimeError(
                f"ChatGPT plan usage ({SIWC_REQUIRED_PLAN_SCOPE}) is not enabled for "
                f"provider '{pid}'. Reauthorize and grant ChatGPT plan usage, or use an API key."
            )
        if entry.get("access_token"):
            entry = _maybe_refresh_entry(pid, entry, provider_entry)
            exp = entry.get("expires_at")
            if exp and time.time() >= float(exp):
                raise RuntimeError(
                    f"Stored OAuth/token for provider '{pid}' has expired. Please sign in again."
                )
            return entry["access_token"], entry.get("auth_type", auth_mode)

    if env_var:
        val = os.environ.get(env_var, "").strip()
        if val:
            return val, "api_key_env"

    return None, auth_mode


# ---------------------------------------------------------------------------
# PKCE & JWT / JWKS ID-token validation
# ---------------------------------------------------------------------------

def _pkce_challenge(verifier: str) -> str:
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def _cleanup_expired_pkce() -> None:
    now = time.time()
    expired = [k for k, v in _PENDING_PKCE.items() if now - v.get("created_at", 0) > _PKCE_TTL_S]
    for k in expired:
        _PENDING_PKCE.pop(k, None)


def decode_jwt_payload(token: str) -> dict:
    """Decode the payload segment of a JWT without verifying the signature."""
    parts = str(token or "").split(".")
    if len(parts) < 2:
        return {}
    try:
        payload = json.loads(_b64url_decode(parts[1]).decode("utf-8"))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def _fetch_jwks(jwks_url: str, *, force_refresh: bool = False) -> list:
    now = time.time()
    with _JWKS_LOCK:
        cached = _JWKS_CACHE.get(jwks_url)
        if (
            not force_refresh
            and cached
            and (now - cached.get("fetched_at", 0)) < _JWKS_CACHE_TTL_S
        ):
            return list(cached.get("keys") or [])

    req = urllib.request.Request(
        jwks_url,
        headers={"Accept": "application/json"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception as ex:
        raise RuntimeError(f"Failed to fetch JWKS for ID token verification: {ex}") from ex

    keys = body.get("keys") if isinstance(body, dict) else None
    if not isinstance(keys, list) or not keys:
        raise RuntimeError("JWKS response did not contain any signing keys.")

    with _JWKS_LOCK:
        _JWKS_CACHE[jwks_url] = {"keys": keys, "fetched_at": time.time()}
    return list(keys)


def _verify_rsa_pkcs1v15(alg: str, signing_input: bytes, sig_bytes: bytes, jwk: dict) -> bool:
    spec = _PKCS1_DIGEST_PREFIXES.get(alg)
    if not spec:
        return False
    hash_fn, prefix = spec
    try:
        n_bytes = _b64url_decode(str(jwk["n"]))
        e_bytes = _b64url_decode(str(jwk["e"]))
    except Exception:
        return False
    n = int.from_bytes(n_bytes, "big")
    e = int.from_bytes(e_bytes, "big")
    if n <= 0 or e <= 0:
        return False
    k = (n.bit_length() + 7) // 8
    if len(sig_bytes) != k:
        return False
    sig_int = int.from_bytes(sig_bytes, "big")
    if sig_int >= n:
        return False
    em = pow(sig_int, e, n).to_bytes(k, "big")
    digest_info = prefix + hash_fn(signing_input).digest()
    ps_len = k - len(digest_info) - 3
    if ps_len < 8:
        return False
    expected = b"\x00\x01" + (b"\xff" * ps_len) + b"\x00" + digest_info
    return hmac.compare_digest(em, expected)


def _verify_jwt_signature(id_token: str, jwks_url: str) -> tuple:
    """Verify JWT signature against JWKS and return (header, payload)."""
    parts = str(id_token or "").split(".")
    if len(parts) != 3:
        raise ValueError("ID token is not a valid 3-part JWT.")
    try:
        header = json.loads(_b64url_decode(parts[0]).decode("utf-8"))
        payload = json.loads(_b64url_decode(parts[1]).decode("utf-8"))
        sig_bytes = _b64url_decode(parts[2])
    except Exception as ex:
        raise ValueError("ID token could not be decoded.") from ex

    if not isinstance(header, dict) or not isinstance(payload, dict):
        raise ValueError("ID token header/payload must be JSON objects.")

    alg = str(header.get("alg") or "")
    kid = header.get("kid")
    if alg not in _PKCS1_DIGEST_PREFIXES:
        raise ValueError(f"Unsupported ID token signing algorithm: '{alg}'.")

    signing_input = f"{parts[0]}.{parts[1]}".encode("ascii")

    for attempt in range(2):
        keys = _fetch_jwks(jwks_url, force_refresh=(attempt == 1))
        candidates = [
            k for k in keys
            if isinstance(k, dict)
            and k.get("kty") == "RSA"
            and (not kid or k.get("kid") == kid)
            and (not k.get("use") or k.get("use") == "sig")
        ]
        for jwk in candidates:
            if _verify_rsa_pkcs1v15(alg, signing_input, sig_bytes, jwk):
                return header, payload
        if attempt == 0 and kid:
            continue
        break

    raise ValueError("ID token signature verification failed against OpenAI JWKS.")


def validate_id_token(
    id_token: str,
    *,
    expected_client_id: str,
    expected_nonce: str,
    expected_issuer: str = "",
    jwks_url: str = "",
    expected_subject: str = "",
) -> dict:
    """Validate an OIDC ID token: JWKS signature, iss, aud, exp, nonce, and sub."""
    issuer = (expected_issuer or _siwc_issuer()).rstrip("/")
    jwks = jwks_url or _siwc_jwks_url()
    _header, payload = _verify_jwt_signature(id_token, jwks)

    iss = str(payload.get("iss") or "").rstrip("/")
    if iss != issuer:
        raise ValueError(f"ID token issuer mismatch (got '{iss}', expected '{issuer}').")

    aud = payload.get("aud")
    aud_ok = (
        (isinstance(aud, str) and aud == expected_client_id)
        or (isinstance(aud, list) and expected_client_id in aud)
    )
    if not aud_ok:
        raise ValueError("ID token audience does not match the issued client_id.")

    exp = payload.get("exp")
    if not isinstance(exp, (int, float)):
        raise ValueError("ID token is missing a valid 'exp' claim.")
    if time.time() >= float(exp) + 60.0:
        raise ValueError("ID token has expired.")

    if expected_nonce:
        if not hmac.compare_digest(str(payload.get("nonce") or ""), str(expected_nonce)):
            raise ValueError("ID token nonce mismatch.")

    sub = str(payload.get("sub") or "").strip()
    if not sub:
        raise ValueError("ID token is missing a valid 'sub' claim.")

    if expected_subject and sub != expected_subject:
        raise ValueError(
            "Signed-in account identity does not match the selected ChatGPT registration."
        )

    return payload


# ---------------------------------------------------------------------------
# Loopback callback listener (strictly 127.0.0.1, path /auth/callback)
# ---------------------------------------------------------------------------

def _preferred_callback_port() -> int:
    raw = os.environ.get("TENSORNETS_OPENAI_OAUTH_CALLBACK_PORT", "").strip()
    if raw:
        try:
            port = int(raw)
            if 1 <= port <= 65535:
                return port
        except ValueError:
            pass
    return 1455


def _callback_html(title: str, detail: str, ok: bool) -> bytes:
    color = "#10b981" if ok else "#ef4444"
    body = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        f"<title>{html.escape(title)}</title>"
        "<style>body{font-family:system-ui,sans-serif;background:#0f172a;color:#e2e8f0;"
        "display:flex;align-items:center;justify-content:center;min-height:100vh;margin:0}"
        ".card{max-width:460px;padding:28px;border-radius:12px;background:#1e293b;"
        f"border:1px solid {color}}}"
        f"h1{{margin:0 0 10px;font-size:20px;color:{color}}}p{{margin:0;line-height:1.5}}"
        "</style></head><body><div class='card'>"
        f"<h1>{html.escape(title)}</h1><p>{html.escape(detail)}</p>"
        "</div></body></html>"
    )
    return body.encode("utf-8")


def stop_callback_listener(provider_id: str = None) -> None:
    with _CALLBACK_LOCK:
        if provider_id is not None and _CALLBACK["provider"] not in (None, _norm_key(provider_id)):
            return
        srv = _CALLBACK["server"]
        timer = _CALLBACK["timer"]
        _CALLBACK["server"] = None
        _CALLBACK["thread"] = None
        _CALLBACK["timer"] = None
        _CALLBACK["listening"] = False
        _CALLBACK["port"] = None
    if timer is not None:
        timer.cancel()
    if srv is not None:
        try:
            srv.shutdown()
        except Exception:
            pass
        try:
            srv.server_close()
        except Exception:
            pass


def _start_callback_listener(provider_id: str, preferred_port: int = 1455) -> tuple:
    """Start a temporary HTTP loopback callback listener on 127.0.0.1.

    Tries preferred_port first; if busy, falls back to an available ephemeral
    port on 127.0.0.1 while keeping scheme (http), host (127.0.0.1), and path
    (/auth/callback) unchanged per OpenAI SIWC requirements.
    Returns (listening_bool, actual_port_or_None).
    """
    key = _norm_key(provider_id)
    stop_callback_listener()

    class _CallbackHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_GET(self):
            parsed = urllib.parse.urlsplit(self.path)
            if parsed.path != "/auth/callback":
                self.send_response(404)
                self.end_headers()
                return
            params = urllib.parse.parse_qs(parsed.query)
            err = (params.get("error") or [""])[0]
            err_desc = (params.get("error_description") or [""])[0]
            code = (params.get("code") or [""])[0]
            state = (params.get("state") or [""])[0]
            cb_client_id = (params.get("client_id") or [""])[0]
            cb_scope = (params.get("scope") or [""])[0]
            if err:
                msg = f"Sign-in was denied or failed: {err_desc or err}"
                # Still clear pending PKCE if state matches
                with _PKCE_LOCK:
                    pending = _PENDING_PKCE.get(key)
                    if pending and (not state or pending.get("state") == state):
                        _PENDING_PKCE.pop(key, None)
                with _CALLBACK_LOCK:
                    _CALLBACK["error"] = msg
                payload = _callback_html("Sign-in cancelled", msg, False)
                self.send_response(400)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                threading.Thread(target=stop_callback_listener, args=(key,), daemon=True).start()
                return
            if not code:
                payload = _callback_html(
                    "Missing authorization code",
                    "The callback did not include an authorization code.",
                    False,
                )
                self.send_response(400)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            try:
                complete_oauth(
                    provider_id,
                    "chatgpt_oauth",
                    code=code,
                    state=state,
                    callback_client_id=cb_client_id,
                    callback_scope=cb_scope,
                )
            except Exception as ex:
                with _CALLBACK_LOCK:
                    _CALLBACK["error"] = str(ex)
                payload = _callback_html("Sign-in could not be completed", str(ex), False)
                self.send_response(400)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                threading.Thread(target=stop_callback_listener, args=(key,), daemon=True).start()
                return

            with _CALLBACK_LOCK:
                _CALLBACK["completed"] = True
                _CALLBACK["error"] = ""
            payload = _callback_html(
                "Signed in to TensorNets",
                "ChatGPT sign-in succeeded. You can close this tab and return to TensorNets.",
                True,
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            threading.Thread(target=stop_callback_listener, args=(key,), daemon=True).start()

    class _ReusableHTTPServer(HTTPServer):
        allow_reuse_address = True

    srv = None
    for candidate_port in (preferred_port, 0):
        try:
            srv = _ReusableHTTPServer(("127.0.0.1", candidate_port), _CallbackHandler)
            break
        except OSError:
            srv = None
    if srv is None:
        return False, None

    actual_port = srv.server_address[1]
    redir = f"http://127.0.0.1:{actual_port}/auth/callback"
    timer = threading.Timer(_CALLBACK_TIMEOUT_S, stop_callback_listener, args=(key,))
    timer.daemon = True
    thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.25}, daemon=True)
    with _CALLBACK_LOCK:
        _CALLBACK.update({
            "provider": key,
            "server": srv,
            "thread": thread,
            "timer": timer,
            "listening": True,
            "completed": False,
            "error": "",
            "port": actual_port,
            "redirect_uri": redir,
        })
    thread.start()
    timer.start()
    return True, actual_port


def callback_state(provider_id: str) -> dict:
    key = _norm_key(provider_id)
    with _CALLBACK_LOCK:
        if _CALLBACK["provider"] != key:
            return {
                "callback_listening": False,
                "callback_completed": False,
                "callback_error": "",
                "callback_port": None,
            }
        return {
            "callback_listening": bool(_CALLBACK["listening"]),
            "callback_completed": bool(_CALLBACK["completed"]),
            "callback_error": str(_CALLBACK["error"] or ""),
            "callback_port": _CALLBACK["port"],
        }


def auth_status(provider_id: str, provider_entry: dict = None) -> dict:
    st = public_status(provider_id, provider_entry)
    st.update(callback_state(provider_id))
    return st


# ---------------------------------------------------------------------------
# Official OpenAI Open-Source SIWC Authorization, Code Exchange & Refresh
# ---------------------------------------------------------------------------

def _resolve_start_client_id(provider_id: str, provider_entry: dict = None) -> tuple:
    """Resolve (client_id, is_dynamic_registration, existing_entry).

    Priority:
      1. Explicit provider_entry['client_id'] (if configured and not dynamic_agent_client)
      2. Environment variable TENSORNETS_OPENAI_OAUTH_CLIENT_ID
      3. Previously issued client_id saved for this provider
      4. Dynamic registration entrypoint: 'dynamic_agent_client'
    """
    existing = _get_raw_entry(provider_id)
    configured = str((provider_entry or {}).get("client_id") or "").strip()
    if configured and configured != SIWC_DYNAMIC_CLIENT_ID:
        return configured, False, existing

    env_cid = os.environ.get("TENSORNETS_OPENAI_OAUTH_CLIENT_ID", "").strip()
    if env_cid and env_cid != SIWC_DYNAMIC_CLIENT_ID:
        return env_cid, False, existing

    if isinstance(existing, dict):
        saved_cid = str(existing.get("client_id") or "").strip()
        if saved_cid and saved_cid != SIWC_DYNAMIC_CLIENT_ID:
            return saved_cid, False, existing

    return SIWC_DYNAMIC_CLIENT_ID, True, existing


def start_oauth(
    provider_id: str,
    provider_type: str,
    redirect_uri: str = "",
    provider_entry: dict = None,
) -> dict:
    """Start the official OpenAI Open-Source 'Sign in with ChatGPT' (SIWC) flow."""
    key = _norm_key(provider_id)
    if provider_type != "chatgpt_oauth":
        return {
            "provider": provider_id,
            "type": provider_type,
            "label": "Manual Token / API Key",
            "supports_oauth": False,
            "supports_manual_token": True,
            "auth_url": "",
            "instructions": (
                "Paste an API key or access token below, or configure api_key_env in the provider settings."
            ),
        }

    authorize_url = _siwc_authorize_url()
    resource = _siwc_resource()
    host_id = get_or_create_host_id()
    client_id, is_dynamic, existing = _resolve_start_client_id(provider_id, provider_entry)

    # Loopback callback listener strictly on 127.0.0.1:/auth/callback
    override_redir = (
        str(redirect_uri or "").strip()
        or os.environ.get("TENSORNETS_OPENAI_OAUTH_REDIRECT_URI", "").strip()
    )
    callback_listening = False
    callback_port = None
    if override_redir:
        parsed_redir = urllib.parse.urlsplit(override_redir)
        if parsed_redir.hostname == "localhost":
            raise ValueError(
                "SIWC redirect_uri must use 127.0.0.1, never localhost."
            )
        redir = override_redir
        if parsed_redir.hostname == "127.0.0.1" and parsed_redir.port:
            callback_listening, callback_port = _start_callback_listener(
                provider_id, preferred_port=int(parsed_redir.port)
            )
            if callback_listening and callback_port:
                redir = f"http://127.0.0.1:{callback_port}/auth/callback"
    else:
        preferred = _preferred_callback_port()
        callback_listening, callback_port = _start_callback_listener(
            provider_id, preferred_port=preferred
        )
        if callback_listening and callback_port:
            redir = f"http://127.0.0.1:{callback_port}/auth/callback"
        else:
            redir = f"http://127.0.0.1:{preferred}/auth/callback"

    verifier = secrets.token_urlsafe(48)
    challenge = _pkce_challenge(verifier)
    state = secrets.token_urlsafe(24)
    nonce = secrets.token_urlsafe(24)

    params = {
        "response_type": "code",
        "client_id": client_id,
        "redirect_uri": redir,
        "scope": SIWC_SCOPES,
        "resource": resource,
        "state": state,
        "nonce": nonce,
        "code_challenge": challenge,
        "code_challenge_method": "S256",
        "ext_agent_host_id": host_id,
    }
    if is_dynamic:
        params["agent_name_hint"] = SIWC_AGENT_NAME_HINT
    elif isinstance(existing, dict):
        # For returning sign-in / reauthorization, omit agent_name_hint and
        # optionally include retained id_token_hint and login_hint.
        if existing.get("client_id") == client_id:
            if existing.get("id_token"):
                params["id_token_hint"] = str(existing["id_token"])
            if existing.get("email"):
                params["login_hint"] = str(existing["email"])

    expected_subject = ""
    if (
        not is_dynamic
        and isinstance(existing, dict)
        and existing.get("client_id") == client_id
        and existing.get("subject")
    ):
        expected_subject = str(existing["subject"])

    with _PKCE_LOCK:
        _cleanup_expired_pkce()
        _PENDING_PKCE[key] = {
            "provider_id": provider_id,
            "provider_type": provider_type,
            "state": state,
            "nonce": nonce,
            "verifier": verifier,
            "redirect_uri": redir,
            "client_id": client_id,
            "is_dynamic_registration": is_dynamic,
            "ext_agent_host_id": host_id,
            "resource": resource,
            "expected_subject": expected_subject,
            "created_at": time.time(),
        }

    auth_url = f"{authorize_url}?{urllib.parse.urlencode(params)}"
    instructions = (
        f"1. Click 'Continue with ChatGPT' to sign in via OpenAI (callback {redir}).\n"
        "2. TensorNets completes the sign-in automatically when the browser redirects to 127.0.0.1.\n"
        "3. On a remote/headless server, copy the full callback URL after redirect and paste it below."
    )
    return {
        "provider": provider_id,
        "type": provider_type,
        "label": "Continue with ChatGPT",
        "supports_oauth": True,
        "supports_manual_token": True,
        "auth_url": auth_url,
        "state": state,
        "redirect_uri": redir,
        "is_dynamic_registration": is_dynamic,
        "callback_listening": callback_listening,
        "callback_port": callback_port,
        "instructions": instructions,
    }


def _parse_callback_input(code: str = "", callback_url: str = "", state: str = "") -> dict:
    raw_url = str(callback_url or "").strip()
    raw_code = str(code or "").strip()
    raw_state = str(state or "").strip()
    cb_error = ""
    cb_error_desc = ""
    cb_client_id = ""
    cb_scope = ""

    if raw_url and ("?" in raw_url or raw_url.startswith("http://") or raw_url.startswith("https://")):
        parsed = urllib.parse.urlsplit(raw_url)
        qs = urllib.parse.parse_qs(parsed.query)
        cb_error = (qs.get("error") or [""])[0]
        cb_error_desc = (qs.get("error_description") or [""])[0]
        raw_code = (qs.get("code") or [raw_code])[0]
        raw_state = (qs.get("state") or [raw_state])[0]
        cb_client_id = (qs.get("client_id") or [""])[0]
        cb_scope = (qs.get("scope") or [""])[0]
    elif "#" in raw_code and not raw_state:
        parts = raw_code.split("#", 1)
        raw_code, raw_state = parts[0].strip(), parts[1].strip()

    return {
        "code": raw_code,
        "state": raw_state,
        "error": cb_error,
        "error_description": cb_error_desc,
        "client_id": cb_client_id,
        "scope": cb_scope,
    }


def complete_oauth(
    provider_id: str,
    provider_type: str,
    *,
    code: str = "",
    callback_url: str = "",
    token: str = "",
    state: str = "",
    account_label: str = "",
    callback_client_id: str = "",
    callback_scope: str = "",
) -> dict:
    """Complete SIWC OAuth code exchange (or direct manual token paste)."""
    key = _norm_key(provider_id)

    # Path 1: direct pasted token (for generic stored_token / custom gateways)
    if str(token or "").strip():
        return set_token(
            provider_id,
            token,
            auth_type="stored_token",
            account_label=account_label or "Pasted token",
            provider_type=provider_type,
        )

    if provider_type != "chatgpt_oauth":
        raise ValueError(
            f"OAuth code exchange is not supported for provider type '{provider_type}'. "
            "Use an API key environment variable or paste a token."
        )

    parsed = _parse_callback_input(code=code, callback_url=callback_url, state=state)
    auth_code = parsed["code"]
    cb_state = parsed["state"]
    cb_error = parsed["error"]
    cb_error_desc = parsed["error_description"]
    cb_cid = str(callback_client_id or parsed["client_id"] or "").strip()

    with _PKCE_LOCK:
        _cleanup_expired_pkce()
        pending = _PENDING_PKCE.get(key)

    if not pending:
        raise ValueError(
            "No active OAuth sign-in session found for this provider. Click 'Continue with ChatGPT' first."
        )

    # Validate state before inspecting result
    if cb_state and not hmac.compare_digest(cb_state, str(pending["state"])):
        raise ValueError("OAuth state mismatch. Start a fresh sign-in flow.")

    # Handle OAuth error cleanly without attempting code exchange
    if cb_error:
        with _PKCE_LOCK:
            _PENDING_PKCE.pop(key, None)
        stop_callback_listener(key)
        detail = cb_error_desc or cb_error
        raise ValueError(f"OAuth authorization failed ({cb_error}): {detail}")

    if not auth_code:
        raise ValueError("Provide an authorization code, callback URL, or access token.")

    # Determine issued client_id per OpenAI SIWC dynamic registration rules
    is_dynamic = bool(pending.get("is_dynamic_registration"))
    if is_dynamic:
        if not cb_cid or cb_cid == SIWC_DYNAMIC_CLIENT_ID:
            with _PKCE_LOCK:
                _PENDING_PKCE.pop(key, None)
            stop_callback_listener(key)
            raise ValueError(
                "Initial dynamic registration incomplete: callback did not return an issued client_id."
            )
        issued_client_id = cb_cid
    else:
        issued_client_id = str(pending["client_id"])
        if cb_cid and cb_cid != issued_client_id:
            with _PKCE_LOCK:
                _PENDING_PKCE.pop(key, None)
            stop_callback_listener(key)
            raise ValueError(
                "Callback returned a different client_id than the pending sign-in request."
            )

    token_url = _siwc_token_url()
    form_data = urllib.parse.urlencode({
        "grant_type": "authorization_code",
        "client_id": issued_client_id,
        "code": auth_code,
        "code_verifier": pending["verifier"],
        "redirect_uri": pending["redirect_uri"],
        "resource": pending.get("resource") or _siwc_resource(),
    }).encode("utf-8")

    req = urllib.request.Request(
        token_url,
        data=form_data,
        headers={
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as e:
        err_raw = e.read().decode("utf-8", errors="replace")
        err_code = ""
        try:
            err_body = json.loads(err_raw) if err_raw.strip() else {}
            err_code = str(err_body.get("error") or "")
        except Exception:
            err_body = {}
        with _PKCE_LOCK:
            _PENDING_PKCE.pop(key, None)
        stop_callback_listener(key)
        if err_code == "invalid_grant":
            raise RuntimeError(
                "Authorization code was rejected (invalid_grant). Start a fresh sign-in."
            ) from e
        raise RuntimeError(f"OAuth token exchange failed (HTTP {e.code}).") from e
    except Exception as e:
        raise RuntimeError(f"OAuth token exchange network error: {e}") from e

    with _PKCE_LOCK:
        _PENDING_PKCE.pop(key, None)

    access_token = str(body.get("access_token") or "").strip()
    if not access_token:
        raise RuntimeError("OAuth token response did not include an access_token.")

    id_token = str(body.get("id_token") or "").strip()
    if not id_token:
        raise RuntimeError("OAuth token response did not include an id_token.")

    # Validate ID token (JWKS signature, iss, aud, exp, nonce, sub)
    id_claims = validate_id_token(
        id_token,
        expected_client_id=issued_client_id,
        expected_nonce=str(pending["nonce"]),
        expected_subject=str(pending.get("expected_subject") or ""),
    )

    subject = str(id_claims.get("sub") or "")
    email = str(id_claims.get("email") or "")
    issuer = str(id_claims.get("iss") or _siwc_issuer())
    host_id = str(pending.get("ext_agent_host_id") or get_or_create_host_id())

    # Use the token response's granted scopes to determine ChatGPT plan usage
    granted_scopes = _parse_scopes(body.get("scope") or "")
    plan_enabled = SIWC_REQUIRED_PLAN_SCOPE in granted_scopes

    if not plan_enabled:
        _save_registration_without_plan_usage(
            provider_id,
            client_id=issued_client_id,
            ext_agent_host_id=host_id,
            id_token=id_token,
            subject=subject,
            email=email,
            issuer=issuer,
            scopes=granted_scopes,
        )
        raise ValueError(
            f"ChatGPT plan usage ({SIWC_REQUIRED_PLAN_SCOPE}) was not granted in the token response. "
            "Reauthorize and enable ChatGPT plan usage, or configure an OpenAI API key."
        )

    expires_in = body.get("expires_in")
    expires_at = (
        time.time() + float(expires_in)
        if isinstance(expires_in, (int, float)) and expires_in > 0
        else None
    )

    return set_token(
        provider_id,
        access_token,
        auth_type="oauth",
        refresh_token=str(body.get("refresh_token") or ""),
        expires_at=expires_at,
        token_type=str(body.get("token_type") or "Bearer"),
        account_label=account_label or email or "ChatGPT Sign-In",
        provider_type="chatgpt_oauth",
        client_id=issued_client_id,
        ext_agent_host_id=host_id,
        id_token=id_token,
        subject=subject,
        email=email,
        issuer=issuer,
        scopes=granted_scopes,
        plan_usage_enabled=True,
    )


def _clear_unusable_tokens_keep_registration(provider_id: str) -> None:
    """Clear unusable access/refresh tokens while preserving issued client_id & host ID."""
    key = _norm_key(provider_id)
    with _STORE_LOCK:
        store = _read_store()
        prev = store.get(key)
        if not isinstance(prev, dict):
            return
        prev["access_token"] = ""
        prev["refresh_token"] = ""
        prev["expires_at"] = None
        prev["updated_at"] = time.time()
        store[key] = prev
        _write_store(store)


def refresh_chatgpt_token(provider_id: str) -> dict:
    """Refresh a ChatGPT SIWC OAuth access token using the saved rotating refresh_token."""
    key = _norm_key(provider_id)
    with _REFRESH_LOCK:
        entry = _get_raw_entry(key)
        if not isinstance(entry, dict) or not entry.get("refresh_token"):
            raise RuntimeError(f"No refresh token available for provider '{provider_id}'.")
        issued_client_id = str(entry.get("client_id") or "").strip()
        if not issued_client_id or issued_client_id == SIWC_DYNAMIC_CLIENT_ID:
            raise RuntimeError(
                f"No issued client_id saved for provider '{provider_id}'. Sign in again."
            )

        token_url = _siwc_token_url()
        # Omit 'scope' on refresh to retain the existing grant per OpenAI SIWC spec.
        form_data = urllib.parse.urlencode({
            "grant_type": "refresh_token",
            "client_id": issued_client_id,
            "refresh_token": str(entry["refresh_token"]),
            "resource": _siwc_resource(),
        }).encode("utf-8")

        req = urllib.request.Request(
            token_url,
            data=form_data,
            headers={
                "Content-Type": "application/x-www-form-urlencoded",
                "Accept": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                body = json.loads(resp.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as e:
            err_raw = e.read().decode("utf-8", errors="replace")
            err_code = ""
            try:
                err_body = json.loads(err_raw) if err_raw.strip() else {}
                err_code = str(err_body.get("error") or "").strip().lower()
            except Exception:
                err_body = {}
            if err_code in _UNUSABLE_REFRESH_ERRORS:
                _clear_unusable_tokens_keep_registration(provider_id)
                raise RuntimeError(
                    f"ChatGPT session could not be renewed ({err_code}). Please sign in again."
                ) from e
            raise RuntimeError(f"ChatGPT token refresh failed (HTTP {e.code}).") from e
        except Exception as e:
            raise RuntimeError(f"ChatGPT token refresh network error: {e}") from e

        new_access = str(body.get("access_token") or "").strip()
        if not new_access:
            raise RuntimeError("ChatGPT token refresh response did not include an access_token.")
        new_refresh = str(body.get("refresh_token") or entry.get("refresh_token") or "").strip()
        expires_in = body.get("expires_in")
        expires_at = (
            time.time() + float(expires_in)
            if isinstance(expires_in, (int, float)) and expires_in > 0
            else None
        )
        new_scopes = (
            _parse_scopes(body["scope"])
            if "scope" in body and body.get("scope")
            else list(entry.get("scopes") or [])
        )
        plan_enabled = (
            SIWC_REQUIRED_PLAN_SCOPE in new_scopes
            if new_scopes
            else entry.get("plan_usage_enabled", True)
        )

        # Atomically replace access_token, rotating refresh_token, expiry, and scopes together
        set_token(
            provider_id,
            new_access,
            auth_type="oauth",
            refresh_token=new_refresh,
            expires_at=expires_at,
            token_type=str(body.get("token_type") or entry.get("token_type") or "Bearer"),
            account_label=str(entry.get("account_label") or entry.get("email") or "ChatGPT Sign-In"),
            provider_type="chatgpt_oauth",
            client_id=issued_client_id,
            ext_agent_host_id=str(entry.get("ext_agent_host_id") or ""),
            id_token=str(body.get("id_token") or entry.get("id_token") or ""),
            subject=str(entry.get("subject") or ""),
            email=str(entry.get("email") or ""),
            issuer=str(entry.get("issuer") or _siwc_issuer()),
            scopes=new_scopes,
            plan_usage_enabled=plan_enabled,
        )
        return _get_raw_entry(key)


def _maybe_refresh_entry(provider_id: str, entry: dict, provider_entry: dict = None) -> dict:
    if not isinstance(entry, dict):
        return entry
    ptype = (provider_entry or {}).get("type", "")
    if ptype != "chatgpt_oauth" or not entry.get("refresh_token"):
        return entry
    exp = entry.get("expires_at")
    if not exp or time.time() < float(exp) - _REFRESH_SKEW_S:
        return entry
    try:
        return refresh_chatgpt_token(provider_id)
    except Exception:
        if exp and time.time() >= float(exp):
            raise
        return entry
