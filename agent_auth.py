"""Secure local auth store (.tensornets/agent_auth.json) and optional OAuth PKCE
sign-in flows for ChatGPT (OpenAI) and Claude (Anthropic) providers.

Never writes raw tokens or API keys to config.json, and never exposes raw token
strings in public status summaries.
"""
import base64
import hashlib
import json
import os
import secrets
import tempfile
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
    with _STORE_LOCK:
        store = _read_store()
        store[key] = entry
        _write_store(store)
    return public_status(provider_id)


def delete_token(provider_id: str) -> bool:
    """Remove stored credentials and any pending OAuth PKCE state for provider_id."""
    key = _norm_key(provider_id)
    with _PKCE_LOCK:
        _PENDING_PKCE.pop(key, None)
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


def public_status(provider_id: str, provider_entry: dict = None) -> dict:
    """Return a safe, secret-free auth summary for API responses and UI."""
    entry = _get_raw_entry(provider_id)
    now = time.time()
    if isinstance(entry, dict) and entry.get("access_token"):
        exp = entry.get("expires_at")
        expired = bool(exp is not None and float(exp) <= now)
        return {
            "authenticated": not expired,
            "has_stored_token": True,
            "auth_type": entry.get("auth_type", "stored_token"),
            "expires_at": exp,
            "expired": expired,
            "masked_preview": _mask_token(entry.get("access_token", "")),
            "account_label": entry.get("account_label", ""),
            "updated_at": entry.get("updated_at"),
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
    redir = str(redirect_uri or spec["redirect_uri_default"]).strip()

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

    return {
        "provider": provider_id,
        "provider_type": provider_type,
        "label": spec["label"],
        "auth_url": auth_url,
        "state": state,
        "redirect_uri": redir,
        "supports_oauth": True,
        "supports_manual_token": True,
        "instructions": spec["instructions"],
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
        return set_token(
            provider_id,
            raw_token,
            auth_type=auth_type,
            account_label=account_label,
        )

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

    return set_token(
        provider_id,
        access_token,
        auth_type="oauth",
        refresh_token=str(data.get("refresh_token", "") or ""),
        expires_at=expires_at,
        token_type=str(data.get("token_type", "Bearer") or "Bearer"),
        account_label=account_label,
    )
