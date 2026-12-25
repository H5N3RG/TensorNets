"""Secure local auth store (.tensornets/agent_auth.json) and optional OAuth PKCE
sign-in flows for ChatGPT (OpenAI) and Claude (Anthropic) providers.

Never writes raw tokens or API keys to config.json, and never exposes raw token
strings in public status summaries.
"""
import base64
import html
import hashlib
import json
import os
import secrets
import tempfile
from http.server import BaseHTTPRequestHandler, HTTPServer
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import config

_STORE_LOCK = threading.RLock()
_PKCE_LOCK = threading.RLock()
_PENDING_PKCE = {}
_PKCE_TTL_S = 900  # 15 minutes

# Default public OAuth endpoints (overrideable via environment variables for custom/test setups).
_OAUTH_SPECS = {
    "chatgpt_oauth": {
        "label": "ChatGPT / OpenAI Sign-In",
        "authorize_url_env": "TENSORNETS_OPENAI_OAUTH_AUTHORIZE_URL",
        "authorize_url_default": "https://auth.openai.com/oauth/authorize",
        "token_url_env": "TENSORNETS_OPENAI_OAUTH_TOKEN_URL",
        "token_url_default": "https://auth.openai.com/oauth/token",
        "client_id_env": "TENSORNETS_OPENAI_OAUTH_CLIENT_ID",
        "client_id_default": "app_EMoamEEZ73f0CkXaXp7hrann",
        "redirect_uri_default": "http://localhost:1455/auth/callback",
        "scope": "openid profile email offline_access",
        "instructions": (
            "1. Open the authorization URL in your browser and sign in with your ChatGPT/OpenAI account.\n"
            "2. After redirect, copy the full callback URL (or the authorization code) and paste it below.\n"
            "3. On headless/remote servers, you can alternatively paste an access/setup token directly."
        ),
    },
    "claude_oauth": {
        "label": "Claude / Anthropic Sign-In",
        "authorize_url_env": "TENSORNETS_CLAUDE_OAUTH_AUTHORIZE_URL",
        "authorize_url_default": "https://claude.ai/oauth/authorize",
        "token_url_env": "TENSORNETS_CLAUDE_OAUTH_TOKEN_URL",
        "token_url_default": "https://console.anthropic.com/v1/oauth/token",
        "client_id_env": "TENSORNETS_CLAUDE_OAUTH_CLIENT_ID",
        "client_id_default": "9d1c250a-e61b-44d9-88ed-5944d1962f5e",
        "redirect_uri_default": "https://console.anthropic.com/oauth/code/callback",
        "scope": "org:create_api_key user:profile user:inference",
        "instructions": (
            "1. Open the authorization URL in your browser and sign in with your Claude account.\n"
            "2. Copy the returned authorization code / callback URL and paste it below.\n"
            "3. Alternatively, paste a Claude setup-token (e.g. from 'claude setup-token') or API key directly."
        ),
    },
}


def auth_file_path() -> Path:
    return config.AGENT_AUTH_FILE


def _norm_key(provider_id: str) -> str:
    key = str(provider_id or "").strip().lower()
    if not key:
        raise ValueError("Provider ID is required")
    return key


def _mask_token(tok: str) -> str:
    s = str(tok or "").strip()
    if not s:
        return ""
    if len(s) <= 8:
        return "****"
    return f"{s[:4]}...{s[-4:]}"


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


def set_token(
    provider_id: str,
    access_token: str,
    *,
    auth_type: str = "stored_token",
    refresh_token: str = "",
    expires_at=None,
    token_type: str = "Bearer",
    account_label: str = "",
    account_id: str = "",
    provider_type: str = "",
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
        "expires_at": float(expires_at) if expires_at is not None else None,
        "token_type": str(token_type or "Bearer"),
        "account_label": str(account_label or "").strip()[:128],
        "updated_at": time.time(),
    }
    acct = str(account_id or "").strip()
    if not acct and provider_type == "chatgpt_oauth":
        acct = extract_chatgpt_account_id(tok)
    if acct:
        entry["account_id"] = acct[:128]
    if provider_type:
        entry["provider_type"] = str(provider_type)
    with _STORE_LOCK:
        store = _read_store()
        prev = store.get(key)
        if isinstance(prev, dict):
            # Preserve provider type / account id across re-saves when not re-supplied.
            if "provider_type" not in entry and prev.get("provider_type"):
                entry["provider_type"] = prev["provider_type"]
            if "account_id" not in entry and prev.get("account_id") and prev.get("access_token") == tok:
                entry["account_id"] = prev["account_id"]
        store[key] = entry
        _write_store(store)
    return public_status(provider_id)


def delete_token(provider_id: str) -> bool:
    """Remove stored credentials and any pending OAuth PKCE state for provider_id."""
    key = _norm_key(provider_id)
    with _PKCE_LOCK:
        _PENDING_PKCE.pop(key, None)
    stop_callback_listener(key)
    with _STORE_LOCK:
        store = _read_store()
        if key not in store:
            return False
        del store[key]
        _write_store(store)
        return True


def _get_raw_entry(provider_id: str):
    key = _norm_key(provider_id)
    with _STORE_LOCK:
        return _read_store().get(key)


def _status_extras(entry) -> dict:
    if not isinstance(entry, dict):
        return {"account_id_present": False, "has_refresh_token": False}
    return {
        "account_id_present": bool(entry.get("account_id")),
        "has_refresh_token": bool(entry.get("refresh_token")),
    }


def public_status(provider_id: str, provider_entry: dict = None) -> dict:
    """Return a safe, secret-free auth summary for API responses and UI."""
    entry = _get_raw_entry(provider_id)
    now = time.time()
    if isinstance(entry, dict) and entry.get("access_token"):
        exp = entry.get("expires_at")
        expired = bool(exp is not None and float(exp) <= now)
        refreshable = bool(expired and entry.get("refresh_token"))
        return {
            "authenticated": (not expired) or refreshable,
            "refreshable": refreshable,
            "has_stored_token": True,
            "auth_type": entry.get("auth_type", "stored_token"),
            "expires_at": exp,
            "expired": expired,
            "masked_preview": _mask_token(entry.get("access_token", "")),
            "account_label": entry.get("account_label", ""),
            "updated_at": entry.get("updated_at"),
            **_status_extras(entry),
        }

    # Fallback check for env-based API key or no-auth providers
    if isinstance(provider_entry, dict):
        auth_mode = provider_entry.get("auth_mode", "none")
        env_name = provider_entry.get("api_key_env", "")
        if auth_mode == "api_key_env" and env_name:
            env_val = os.environ.get(env_name, "").strip()
            return {
                "authenticated": bool(env_val),
                "has_stored_token": False,
                "auth_type": "api_key_env",
                "env_var": env_name,
                "expires_at": None,
                "expired": False,
                "masked_preview": _mask_token(env_val) if env_val else "",
                "account_label": "",
                "updated_at": None,
                "account_id_present": False,
                "has_refresh_token": False,
            }
        if auth_mode == "none":
            return {
                "authenticated": True,
                "has_stored_token": False,
                "auth_type": "none",
                "expires_at": None,
                "expired": False,
                "masked_preview": "",
                "account_label": "",
                "updated_at": None,
                "account_id_present": False,
                "has_refresh_token": False,
            }

    return {
        "authenticated": False,
        "has_stored_token": False,
        "auth_type": None,
        "expires_at": None,
        "expired": False,
        "masked_preview": "",
        "account_label": "",
        "updated_at": None,
        "account_id_present": False,
        "has_refresh_token": False,
    }


def resolve_credentials(provider_entry: dict):
    """Resolve (secret_token_or_None, auth_type_str) for runtime HTTP calls.

    Never mutates config.json and should never be serialized into API responses.
    """
    pid = provider_entry.get("name", "")
    auth_mode = provider_entry.get("auth_mode", "none")
    env_name = provider_entry.get("api_key_env", "")

    if auth_mode == "none":
        return None, "none"

    if auth_mode == "api_key_env":
        if env_name:
            val = os.environ.get(env_name, "").strip()
            if val:
                return val, "api_key_env"
        # Optional fallback to stored token if user pasted one
        entry = _get_raw_entry(pid)
        if isinstance(entry, dict) and entry.get("access_token"):
            exp = entry.get("expires_at")
            if exp is None or float(exp) > time.time():
                return entry["access_token"], entry.get("auth_type", "stored_token")
        return None, "api_key_env"

    # oauth or stored_token
    entry = _get_raw_entry(pid)
    if isinstance(entry, dict) and entry.get("access_token"):
        entry = _maybe_refresh_entry(pid, entry, provider_entry)
        exp = entry.get("expires_at")
        if exp is not None and float(exp) <= time.time():
            raise RuntimeError(
                f"Stored OAuth/token for provider '{pid}' has expired. Please sign in again."
            )
        return entry["access_token"], entry.get("auth_type", auth_mode)

    # Allow env fallback if configured
    if env_name:
        val = os.environ.get(env_name, "").strip()
        if val:
            return val, "api_key_env"

    return None, auth_mode


def _pkce_challenge(verifier: str) -> str:
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def _cleanup_expired_pkce() -> None:
    now = time.time()
    expired = [k for k, v in _PENDING_PKCE.items() if now - v["created_at"] > _PKCE_TTL_S]
    for k in expired:
        _PENDING_PKCE.pop(k, None)


def start_oauth(provider_id: str, provider_type: str, redirect_uri: str = "") -> dict:
    """Start an optional user-initiated OAuth 2.0 PKCE sign-in flow for ChatGPT or Claude."""
    key = _norm_key(provider_id)
    spec = _OAUTH_SPECS.get(provider_type)
    if spec is None:
        # Still allow manual token paste for any provider type
        return {
            "provider": provider_id,
            "provider_type": provider_type,
            "auth_url": "",
            "state": "",
            "redirect_uri": "",
            "supports_oauth": False,
            "supports_manual_token": True,
            "instructions": (
                "This provider uses API key or manual token authentication. "
                "Paste your token below to store it securely in .tensornets/agent_auth.json (0o600), "
                "or configure api_key_env to read it from an environment variable."
            ),
        }

    authorize_url = os.environ.get(spec["authorize_url_env"], spec["authorize_url_default"]).strip()
    token_url = os.environ.get(spec["token_url_env"], spec["token_url_default"]).strip()
    client_id = os.environ.get(spec["client_id_env"], spec["client_id_default"]).strip()
    redir = str(redirect_uri or "").strip()
    if not redir and provider_type == "chatgpt_oauth":
        redir = _chatgpt_redirect_uri()
    if not redir:
        redir = spec["redirect_uri_default"]

    state = secrets.token_urlsafe(24)
    verifier = secrets.token_urlsafe(48)
    challenge = _pkce_challenge(verifier)

    params = {
        "response_type": "code",
        "client_id": client_id,
        "redirect_uri": redir,
        "scope": spec["scope"],
        "state": state,
        "code_challenge": challenge,
        "code_challenge_method": "S256",
    }
    if provider_type == "claude_oauth":
        params["code"] = "true"
    if provider_type == "chatgpt_oauth":
        params["id_token_add_organizations"] = "true"
        params["codex_cli_simplified_flow"] = "true"
        params["originator"] = "codex_cli_rs"
    auth_url = f"{authorize_url}?{urllib.parse.urlencode(params)}"

    with _PKCE_LOCK:
        _cleanup_expired_pkce()
        _PENDING_PKCE[key] = {
            "provider_type": provider_type,
            "state": state,
            "code_verifier": verifier,
            "redirect_uri": redir,
            "client_id": client_id,
            "token_url": token_url,
            "created_at": time.time(),
        }

    callback_listening = False
    if provider_type == "chatgpt_oauth":
        callback_listening = start_callback_listener(provider_id, redir)

    instructions = spec["instructions"]
    if provider_type == "chatgpt_oauth" and callback_listening:
        instructions = (
            "1. Click 'Open Sign-In in Browser' and sign in with your ChatGPT account.\n"
            "2. After approving, the browser returns to the local callback on this machine and "
            "TensorNets completes the sign-in automatically.\n"
            "3. If the browser cannot reach the local callback (remote server), paste the callback URL "
            "or import ~/.codex/auth.json instead."
        )

    return {
        "provider": provider_id,
        "provider_type": provider_type,
        "label": spec["label"],
        "auth_url": auth_url,
        "state": state,
        "redirect_uri": redir,
        "supports_oauth": True,
        "supports_manual_token": True,
        "callback_listening": callback_listening,
        "instructions": instructions,
    }


def _extract_code_and_state(code: str = "", callback_url: str = "", state: str = ""):
    """Parse authorization code and optional state from a pasted callback URL or code#state string."""
    c = str(code or "").strip()
    st = str(state or "").strip()
    cb = str(callback_url or "").strip()

    if cb:
        parsed = urllib.parse.urlsplit(cb)
        qs = urllib.parse.parse_qs(parsed.query)
        if "code" in qs and qs["code"]:
            c = qs["code"][0].strip()
        if "state" in qs and qs["state"] and not st:
            st = qs["state"][0].strip()
        if not c and parsed.fragment:
            fqs = urllib.parse.parse_qs(parsed.fragment)
            if "code" in fqs and fqs["code"]:
                c = fqs["code"][0].strip()
            if "state" in fqs and fqs["state"] and not st:
                st = fqs["state"][0].strip()

    # Anthropic's code callback often formats pasted values as "<code>#<state>"
    if "#" in c and not c.startswith("http"):
        parts = c.split("#", 1)
        c = parts[0].strip()
        if not st and parts[1].strip():
            st = parts[1].strip()

    return c, st


def complete_oauth(
    provider_id: str,
    provider_type: str,
    *,
    code: str = "",
    callback_url: str = "",
    token: str = "",
    state: str = "",
    account_label: str = "",
    timeout_s: float = 15.0,
) -> dict:
    """Complete sign-in by either storing a pasted setup/access token or exchanging a PKCE code."""
    key = _norm_key(provider_id)

    # Mode 1: Direct pasted token / setup-token (ideal for headless/remote servers)
    raw_token = str(token or "").strip()
    if raw_token:
        auth_type = "oauth" if provider_type in ("chatgpt_oauth", "claude_oauth") else "stored_token"
        status = set_token(
            provider_id,
            raw_token,
            auth_type=auth_type,
            account_label=account_label,
            provider_type=provider_type,
        )
        stop_callback_listener(key)
        return status

    # Mode 2: OAuth PKCE code or callback URL exchange
    parsed_code, parsed_state = _extract_code_and_state(code=code, callback_url=callback_url, state=state)
    if not parsed_code:
        raise ValueError("Provide either a pasted token, an authorization code, or the callback URL.")

    with _PKCE_LOCK:
        _cleanup_expired_pkce()
        pending = _PENDING_PKCE.get(key)

    if not pending:
        raise ValueError("No active OAuth sign-in session for this provider. Click Start Sign-In first, or paste a token directly.")
    if parsed_state and not secrets.compare_digest(parsed_state, pending["state"]):
        raise ValueError("OAuth state mismatch. Please restart the sign-in flow.")

    payload = {
        "grant_type": "authorization_code",
        "code": parsed_code,
        "redirect_uri": pending["redirect_uri"],
        "client_id": pending["client_id"],
        "code_verifier": pending["code_verifier"],
    }
    if provider_type == "claude_oauth":
        payload["state"] = pending["state"]
        body = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
    else:
        body = urllib.parse.urlencode(payload).encode("utf-8")
        headers = {"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"}

    req = urllib.request.Request(pending["token_url"], data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"OAuth token exchange failed (HTTP {e.code}): {detail}") from e
    except Exception as e:
        raise RuntimeError(f"OAuth token exchange failed: {e}") from e

    access_token = str(data.get("access_token", "") or "").strip()
    if not access_token:
        raise RuntimeError("OAuth token endpoint response did not include an access_token.")

    expires_in = data.get("expires_in")
    expires_at = (time.time() + float(expires_in)) if isinstance(expires_in, (int, float)) and expires_in > 0 else None

    with _PKCE_LOCK:
        _PENDING_PKCE.pop(key, None)

    account_id = _account_id_from_token_response(data) if provider_type == "chatgpt_oauth" else ""
    status = set_token(
        provider_id,
        access_token,
        auth_type="oauth",
        refresh_token=str(data.get("refresh_token", "") or ""),
        expires_at=expires_at,
        token_type=str(data.get("token_type", "Bearer") or "Bearer"),
        account_label=account_label,
        account_id=account_id,
        provider_type=provider_type,
    )
    _mark_callback_completed(key)
    return status


# ---------------------------------------------------------------------------
# ChatGPT Codex OAuth helpers: JWT account id, token refresh, loopback callback,
# and ~/.codex/auth.json import.
# ---------------------------------------------------------------------------

_CALLBACK_LOCK = threading.RLock()
_CALLBACK = {
    "provider": None,
    "server": None,
    "thread": None,
    "timer": None,
    "listening": False,
    "completed": False,
    "error": "",
    "port": None,
}
_CALLBACK_TIMEOUT_S = 300.0
_REFRESH_SKEW_S = 60.0
_REFRESH_LOCK = threading.RLock()


def _chatgpt_callback_port() -> int:
    raw = os.environ.get("TENSORNETS_OPENAI_OAUTH_CALLBACK_PORT", "").strip()
    if raw:
        try:
            port = int(raw)
            if 1 <= port <= 65535:
                return port
        except ValueError:
            pass
    redir = os.environ.get("TENSORNETS_OPENAI_OAUTH_REDIRECT_URI", "").strip()
    if redir:
        try:
            parsed = urllib.parse.urlsplit(redir)
            if parsed.port:
                return int(parsed.port)
        except ValueError:
            pass
    return 1455


def _chatgpt_redirect_uri() -> str:
    override = os.environ.get("TENSORNETS_OPENAI_OAUTH_REDIRECT_URI", "").strip()
    if override:
        return override
    port_env = os.environ.get("TENSORNETS_OPENAI_OAUTH_CALLBACK_PORT", "").strip()
    if port_env:
        return f"http://localhost:{_chatgpt_callback_port()}/auth/callback"
    return "http://localhost:1455/auth/callback"


def _b64url_decode(segment: str) -> bytes:
    pad = "=" * (-len(segment) % 4)
    return base64.urlsafe_b64decode(segment + pad)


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


def extract_chatgpt_account_id(*tokens: str) -> str:
    """Extract chatgpt_account_id from the JWT claim 'https://api.openai.com/auth'."""
    for tok in tokens:
        payload = decode_jwt_payload(tok)
        if not payload:
            continue
        auth_claim = payload.get("https://api.openai.com/auth")
        if isinstance(auth_claim, dict):
            acct = str(auth_claim.get("chatgpt_account_id") or "").strip()
            if acct:
                return acct
        acct = str(payload.get("chatgpt_account_id") or "").strip()
        if acct:
            return acct
    return ""


def _account_id_from_token_response(data: dict) -> str:
    if not isinstance(data, dict):
        return ""
    direct = str(data.get("account_id") or "").strip()
    if direct:
        return direct
    return extract_chatgpt_account_id(
        str(data.get("id_token") or ""),
        str(data.get("access_token") or ""),
    )


def resolve_account_id(provider_entry: dict) -> str:
    """Return the stored ChatGPT account id for a provider, deriving it from the JWT if needed."""
    pid = provider_entry.get("name", "") if isinstance(provider_entry, dict) else ""
    entry = _get_raw_entry(pid) if pid else None
    if not isinstance(entry, dict):
        return ""
    acct = str(entry.get("account_id") or "").strip()
    if acct:
        return acct
    return extract_chatgpt_account_id(str(entry.get("access_token") or ""))


def _token_url_for(provider_type: str) -> str:
    spec = _OAUTH_SPECS.get(provider_type) or _OAUTH_SPECS["chatgpt_oauth"]
    return os.environ.get(spec["token_url_env"], spec["token_url_default"]).strip()


def _client_id_for(provider_type: str) -> str:
    spec = _OAUTH_SPECS.get(provider_type) or _OAUTH_SPECS["chatgpt_oauth"]
    return os.environ.get(spec["client_id_env"], spec["client_id_default"]).strip()


def _refresh_oauth_entry(key: str, entry: dict, provider_type: str, timeout_s: float = 15.0) -> dict:
    refresh_token = str(entry.get("refresh_token") or "").strip()
    if not refresh_token:
        return entry
    token_url = _token_url_for(provider_type)
    client_id = _client_id_for(provider_type)
    if provider_type == "claude_oauth":
        body = json.dumps({
            "grant_type": "refresh_token",
            "refresh_token": refresh_token,
            "client_id": client_id,
        }).encode("utf-8")
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
    else:
        body = urllib.parse.urlencode({
            "grant_type": "refresh_token",
            "refresh_token": refresh_token,
            "client_id": client_id,
            "scope": "openid profile email",
        }).encode("utf-8")
        headers = {"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"}
    req = urllib.request.Request(token_url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:
        return entry
    if not isinstance(data, dict):
        return entry
    access_token = str(data.get("access_token") or "").strip()
    if not access_token:
        return entry
    expires_in = data.get("expires_in")
    expires_at = (time.time() + float(expires_in)) if isinstance(expires_in, (int, float)) and expires_in > 0 else None
    if expires_at is None:
        jwt_exp = decode_jwt_payload(access_token).get("exp")
        if isinstance(jwt_exp, (int, float)):
            expires_at = float(jwt_exp)
    updated = dict(entry)
    updated["access_token"] = access_token
    new_refresh = str(data.get("refresh_token") or "").strip()
    if new_refresh:
        updated["refresh_token"] = new_refresh
    updated["expires_at"] = expires_at
    updated["updated_at"] = time.time()
    if provider_type == "chatgpt_oauth" or updated.get("provider_type") == "chatgpt_oauth":
        acct = _account_id_from_token_response(data) or extract_chatgpt_account_id(access_token)
        if acct:
            updated["account_id"] = acct
    with _STORE_LOCK:
        store = _read_store()
        store[key] = updated
        _write_store(store)
    return updated


def _maybe_refresh_entry(provider_id: str, entry: dict, provider_entry: dict) -> dict:
    """Transparently refresh an OAuth access token that expires within 60 seconds."""
    if not isinstance(entry, dict) or not entry.get("refresh_token"):
        return entry
    exp = entry.get("expires_at")
    if exp is None:
        return entry
    try:
        exp_f = float(exp)
    except (TypeError, ValueError):
        return entry
    if exp_f - time.time() > _REFRESH_SKEW_S:
        return entry
    ptype = str((provider_entry or {}).get("type") or entry.get("provider_type") or "chatgpt_oauth")
    key = _norm_key(provider_id)
    with _REFRESH_LOCK:
        latest = _get_raw_entry(key)
        if isinstance(latest, dict) and latest.get("access_token") != entry.get("access_token"):
            return latest
        return _refresh_oauth_entry(key, latest if isinstance(latest, dict) else entry, ptype)


def _callback_html(title: str, message: str, ok: bool = True) -> bytes:
    color = "#1a7f37" if ok else "#b42318"
    page = (
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        f"<title>{html.escape(title)}</title>"
        "<style>body{font-family:system-ui,sans-serif;background:#0f1419;color:#e6edf3;"
        "display:flex;min-height:100vh;align-items:center;justify-content:center;margin:0}"
        ".card{background:#161b22;border:1px solid #30363d;border-radius:12px;padding:32px 40px;max-width:480px}"
        f"h1{{color:{color};font-size:22px;margin:0 0 12px}}p{{margin:0;line-height:1.5}}</style></head>"
        f"<body><div class=\"card\"><h1>{html.escape(title)}</h1><p>{html.escape(message)}</p></div></body></html>"
    )
    return page.encode("utf-8")


def stop_callback_listener(provider_id: str = "") -> None:
    """Stop the temporary loopback OAuth callback listener (optionally only for one provider)."""
    key = _norm_key(provider_id) if provider_id else ""
    with _CALLBACK_LOCK:
        if key and _CALLBACK["provider"] not in (None, key):
            return
        srv = _CALLBACK["server"]
        timer = _CALLBACK["timer"]
        _CALLBACK["server"] = None
        _CALLBACK["timer"] = None
        _CALLBACK["listening"] = False
        if not key:
            _CALLBACK["provider"] = None
    if timer is not None:
        try:
            timer.cancel()
        except Exception:
            pass
    if srv is not None:
        def _shutdown():
            try:
                srv.shutdown()
            except Exception:
                pass
            try:
                srv.server_close()
            except Exception:
                pass
        threading.Thread(target=_shutdown, daemon=True).start()


def _mark_callback_completed(provider_id: str) -> None:
    key = _norm_key(provider_id)
    with _CALLBACK_LOCK:
        if _CALLBACK["provider"] == key:
            _CALLBACK["completed"] = True
            _CALLBACK["error"] = ""
    stop_callback_listener(key)


def callback_status(provider_id: str) -> dict:
    key = _norm_key(provider_id)
    with _CALLBACK_LOCK:
        mine = _CALLBACK["provider"] == key
        return {
            "callback_listening": bool(mine and _CALLBACK["listening"]),
            "callback_completed": bool(mine and _CALLBACK["completed"]),
            "callback_error": (_CALLBACK["error"] if mine else ""),
            "callback_port": _CALLBACK["port"] if mine else None,
        }


def auth_status(provider_id: str, provider_entry: dict = None) -> dict:
    status = public_status(provider_id, provider_entry)
    status.update(callback_status(provider_id))
    status["provider"] = provider_id
    return status


class _OAuthCallbackHandler(BaseHTTPRequestHandler):
    provider_key = ""

    def log_message(self, fmt, *args):
        pass

    def _reply(self, code: int, body: bytes):
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urllib.parse.urlsplit(self.path)
        if parsed.path != "/auth/callback":
            self._reply(404, _callback_html("Not found", "Unknown callback path.", ok=False))
            return
        qs = urllib.parse.parse_qs(parsed.query)
        code = (qs.get("code") or [""])[0].strip()
        state = (qs.get("state") or [""])[0].strip()
        err = (qs.get("error") or [""])[0].strip()
        key = self.provider_key
        if err:
            with _CALLBACK_LOCK:
                _CALLBACK["error"] = f"Sign-in was not completed: {err}"
            self._reply(400, _callback_html("Sign-in cancelled", "The sign-in was cancelled or denied. You can close this tab and try again in TensorNets.", ok=False))
            return
        if not code:
            self._reply(400, _callback_html("Missing authorization code", "The callback did not include an authorization code.", ok=False))
            return
        with _PKCE_LOCK:
            pending = _PENDING_PKCE.get(key)
        if not pending:
            self._reply(400, _callback_html("No active sign-in", "No active sign-in session was found. Start sign-in again from TensorNets.", ok=False))
            return
        if not state or not secrets.compare_digest(state, pending["state"]):
            self._reply(400, _callback_html("State mismatch", "The OAuth state did not match. Start sign-in again from TensorNets.", ok=False))
            return
        try:
            complete_oauth(key, pending.get("provider_type", "chatgpt_oauth"), code=code, state=state)
        except Exception as ex:
            with _CALLBACK_LOCK:
                _CALLBACK["error"] = str(ex)[:300]
            self._reply(502, _callback_html("Sign-in failed", "TensorNets could not exchange the authorization code. Return to TensorNets and try again.", ok=False))
            return
        self._reply(200, _callback_html("Signed in to TensorNets", "You can close this tab and return to TensorNets."))
        stop_callback_listener(key)


def start_callback_listener(provider_id: str, redirect_uri: str) -> bool:
    """Start a temporary loopback listener for the ChatGPT OAuth redirect. Fail-soft."""
    key = _norm_key(provider_id)
    parsed = urllib.parse.urlsplit(redirect_uri or "")
    host = (parsed.hostname or "").lower()
    if host not in ("localhost", "127.0.0.1", "::1"):
        stop_callback_listener()
        return False
    port = parsed.port or _chatgpt_callback_port()

    stop_callback_listener()
    # Give a previous listener a brief moment to release the port.
    deadline = time.time() + 1.5
    srv = None
    last_err = None
    while time.time() < deadline:
        try:
            handler = type("BoundOAuthCallbackHandler", (_OAuthCallbackHandler,), {"provider_key": key})
            srv = HTTPServer(("127.0.0.1", port), handler)
            break
        except OSError as ex:
            last_err = ex
            time.sleep(0.05)
    if srv is None:
        with _CALLBACK_LOCK:
            _CALLBACK.update({
                "provider": key,
                "listening": False,
                "completed": False,
                "error": f"Local callback port {port} is unavailable: {last_err}",
                "port": port,
            })
        return False

    thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True)
    thread.start()
    timer = threading.Timer(_CALLBACK_TIMEOUT_S, stop_callback_listener, args=(key,))
    timer.daemon = True
    timer.start()
    with _CALLBACK_LOCK:
        _CALLBACK.update({
            "provider": key,
            "server": srv,
            "thread": thread,
            "timer": timer,
            "listening": True,
            "completed": False,
            "error": "",
            "port": port,
        })
    return True


def codex_auth_path() -> Path:
    override = os.environ.get("TENSORNETS_CODEX_AUTH_FILE", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".codex" / "auth.json"


def import_codex_auth(provider_id: str, path=None) -> dict:
    """Import ChatGPT tokens from the Codex CLI auth file (~/.codex/auth.json)."""
    src = Path(path).expanduser() if path else codex_auth_path()
    if not src.is_file():
        raise ValueError(f"Codex auth file not found at {src}. Sign in with the Codex CLI first, or use browser sign-in.")
    try:
        raw = json.loads(src.read_text(encoding="utf-8"))
    except (OSError, ValueError) as ex:
        raise ValueError(f"Could not read Codex auth file: {ex}") from ex
    if not isinstance(raw, dict):
        raise ValueError("Codex auth file is not a JSON object.")
    tokens = raw.get("tokens") if isinstance(raw.get("tokens"), dict) else raw
    access_token = str(tokens.get("access_token") or "").strip()
    if not access_token:
        raise ValueError("Codex auth file does not contain an access_token.")
    refresh_token = str(tokens.get("refresh_token") or "").strip()
    id_token = tokens.get("id_token")
    if isinstance(id_token, dict):
        id_token = id_token.get("raw_jwt") or ""
    account_id = str(tokens.get("account_id") or raw.get("account_id") or "").strip()
    if not account_id:
        account_id = extract_chatgpt_account_id(str(id_token or ""), access_token)
    expires_at = None
    jwt_exp = decode_jwt_payload(access_token).get("exp")
    if isinstance(jwt_exp, (int, float)):
        expires_at = float(jwt_exp)
    status = set_token(
        provider_id,
        access_token,
        auth_type="oauth",
        refresh_token=refresh_token,
        expires_at=expires_at,
        account_id=account_id,
        provider_type="chatgpt_oauth",
        account_label="Imported from Codex CLI",
    )
    stop_callback_listener(_norm_key(provider_id))
    return status
