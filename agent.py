"""Built-in TensorNets Agent Harness: provider clients (OpenAI-compatible & Anthropic),
tool registry with read/write safety classification, and thread-safe session execution
with Ask/Auto approval modes and live tool-call traces."""
import copy
import json
import secrets
import threading
import time
import urllib.error
import urllib.request

import agent_auth
import config

MAX_SESSIONS = 50
MAX_SESSION_MESSAGES = 200
MAX_TOOL_RESULT_CHARS = 12000


def _truncate_json(obj, max_chars=MAX_TOOL_RESULT_CHARS):
    try:
        text = json.dumps(obj, ensure_ascii=False, default=str)
    except Exception:
        text = str(obj)
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 32] + "... [truncated]"


def _summarize_value(obj, max_chars=600):
    return _truncate_json(obj, max_chars=max_chars)


def _openai_endpoint(base_url: str, suffix: str) -> str:
    b = str(base_url or "").strip().rstrip("/")
    if b.endswith(suffix):
        return b
    return f"{b}{suffix}"


def _anthropic_endpoint(base_url: str, suffix: str) -> str:
    b = str(base_url or "").strip().rstrip("/")
    if b.endswith(suffix):
        return b
    if b.endswith("/v1") and suffix.startswith("/v1/"):
        return f"{b}{suffix[3:]}"
    return f"{b}{suffix}"


def _http_json(method: str, url: str, headers: dict, payload=None, timeout_s: float = 60.0):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers = {"Accept": "application/json", **headers}
    if data is not None and "Content-Type" not in req_headers:
        req_headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            body = json.loads(raw) if raw.strip() else {}
            return resp.status, body, elapsed_ms
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        try:
            body = json.loads(raw) if raw.strip() else {}
        except Exception:
            body = {"error": raw[:500]}
        return e.code, body, elapsed_ms


def _extract_error_message(body, status_code: int) -> str:
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            return str(err.get("message") or err.get("type") or f"HTTP {status_code}")
        if err:
            return str(err)
        if body.get("message"):
            return str(body["message"])
    return f"HTTP {status_code}"


def _build_auth_headers(provider: dict, secret: str, auth_type: str) -> dict:
    headers = dict(provider.get("headers") or {})
    ptype = provider.get("type", "openai_compatible")
    if ptype in ("anthropic", "claude_oauth"):
        headers.setdefault("anthropic-version", "2023-06-01")
        if secret:
            if ptype == "claude_oauth" or auth_type == "oauth" or secret.startswith("sk-ant-oat"):
                headers["Authorization"] = f"Bearer {secret}"
                headers.setdefault("anthropic-beta", "oauth-2025-04-20")
            else:
                headers["x-api-key"] = secret
    else:
        if secret:
            headers["Authorization"] = f"Bearer {secret}"
    return headers


def list_provider_models(provider: dict, timeout_s: float = 12.0) -> dict:
    """List models exposed by a provider (Codex catalog, OpenAI /models, or Anthropic /v1/models)."""
    res = test_provider(provider, timeout_s=timeout_s)
    models = list(res.get("models") or res.get("available_models") or [])[:50]
    return {
        "ok": bool(res.get("ok")),
        "provider": res.get("provider"),
        "type": res.get("type"),
        "models": models,
        "configured_model": res.get("configured_model"),
        "status_code": res.get("status_code"),
        "error": res.get("error"),
    }


def test_provider(provider: dict, timeout_s: float = 12.0) -> dict:
    """Test connectivity, auth, and model listing for a configured provider."""
    ptype = provider.get("type", "openai_compatible")
    model = provider.get("model", "")
    auth_info = agent_auth.public_status(provider["name"], provider)

    try:
        secret, auth_type = agent_auth.resolve_credentials(provider)
    except Exception as ex:
        return {
            "ok": False,
            "provider": provider["name"],
            "type": ptype,
            "status_code": None,
            "latency_ms": 0,
            "configured_model": model,
            "model_found": False,
            "available_models": [],
            "auth": auth_info,
            "error": str(ex),
        }

    if provider.get("auth_mode") in ("api_key_env", "oauth", "stored_token") and not secret:
        hint = (
            f"Environment variable '{provider.get('api_key_env')}' is not set."
            if provider.get("auth_mode") == "api_key_env" and provider.get("api_key_env")
            else "Not signed in yet. Complete Sign-In or paste a token first."
        )
        return {
            "ok": False,
            "provider": provider["name"],
            "type": ptype,
            "status_code": None,
            "latency_ms": 0,
            "configured_model": model,
            "model_found": False,
            "available_models": [],
            "auth": auth_info,
            "error": hint,
        }

    if ptype == "chatgpt_oauth":
        headers = _codex_headers(provider, secret, accept="application/json")
        url = _codex_endpoint(provider.get("base_url") or CHATGPT_CODEX_DEFAULT_BASE_URL, "/models")
        url = f"{url}?client_version={CHATGPT_CODEX_CLIENT_VERSION}"
    else:
        headers = _build_auth_headers(provider, secret, auth_type)
        if ptype in ("anthropic", "claude_oauth"):
            url = _anthropic_endpoint(provider["base_url"], "/v1/models")
        else:
            url = _openai_endpoint(provider["base_url"], "/models")

    try:
        code, body, elapsed_ms = _http_json("GET", url, headers, timeout_s=timeout_s)
    except Exception as ex:
        return {
            "ok": False,
            "provider": provider["name"],
            "type": ptype,
            "status_code": None,
            "latency_ms": 0,
            "configured_model": model,
            "model_found": False,
            "available_models": [],
            "auth": auth_info,
            "error": f"Connection failed: {ex}",
        }

    models = _extract_model_ids(body)

    ok = 200 <= code < 300
    err = None if ok else _extract_error_message(body, code)
    # Some custom OpenAI-compatible gateways don't implement GET /models (404/405)
    if code in (404, 405) and ptype == "openai_compatible":
        ok = True
        err = "Endpoint reachable, but /models listing is not supported by this server."

    return {
        "ok": ok,
        "provider": provider["name"],
        "type": ptype,
        "status_code": code,
        "latency_ms": elapsed_ms,
        "configured_model": model,
        "model_found": (model in models) if models else None,
        "available_models": models[:50],
        "models": models[:50],
        "auth": auth_info,
        "error": err,
    }


def _call_openai_compatible(provider: dict, messages: list, tools: list, *, temperature: float, max_tokens: int, timeout_s: float = 90.0) -> dict:
    secret, auth_type = agent_auth.resolve_credentials(provider)
    if provider.get("auth_mode") in ("api_key_env", "oauth", "stored_token") and not secret:
        raise RuntimeError(
            f"Missing credentials for provider '{provider['name']}'. Configure its API key or sign in first."
        )
    headers = _build_auth_headers(provider, secret, auth_type)
    url = _openai_endpoint(provider["base_url"], "/chat/completions")

    openai_tools = [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["parameters"],
            },
        }
        for t in tools
    ]

    payload = {
        "model": provider["model"],
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if openai_tools:
        payload["tools"] = openai_tools
        payload["tool_choice"] = "auto"

    code, body, elapsed_ms = _http_json("POST", url, headers, payload=payload, timeout_s=timeout_s)

    # Graceful fallback for local/small endpoints that reject the 'tools' parameter
    if code in (400, 422) and openai_tools:
        err_msg = _extract_error_message(body, code).lower()
        if any(k in err_msg for k in ("tool", "function", "unsupported", "unknown field")):
            fallback_payload = dict(payload)
            fallback_payload.pop("tools", None)
            fallback_payload.pop("tool_choice", None)
            plain_msgs = []
            for m in messages:
                role = m.get("role", "user")
                if role == "tool":
                    plain_msgs.append({"role": "user", "content": f"[Tool result {m.get('name', '')}]: {m.get('content', '')}"})
                elif role == "assistant" and not m.get("content") and m.get("tool_calls"):
                    plain_msgs.append({"role": "assistant", "content": "[Requested tool call]"})
                else:
                    plain_msgs.append({"role": role, "content": str(m.get("content") or "")})
            fallback_payload["messages"] = plain_msgs
            code, body, elapsed_ms = _http_json("POST", url, headers, payload=fallback_payload, timeout_s=timeout_s)

    if code < 200 or code >= 300:
        raise RuntimeError(f"Provider '{provider['name']}' error ({code}): {_extract_error_message(body, code)}")

    choices = body.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        raise RuntimeError(f"Provider '{provider['name']}' returned an empty completion.")
    msg = choices[0].get("message") or {}
    content = msg.get("content") or ""
    if isinstance(content, list):
        content = "".join(
            part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") == "text"
        )

    parsed_calls = []
    for tc in (msg.get("tool_calls") or []):
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        name = str(fn.get("name") or "").strip()
        if not name:
            continue
        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, dict):
            args = raw_args
        else:
            try:
                args = json.loads(raw_args) if str(raw_args).strip() else {}
                if not isinstance(args, dict):
                    args = {}
            except Exception:
                args = {}
        parsed_calls.append({
            "id": str(tc.get("id") or f"call_{secrets.token_hex(6)}"),
            "name": name,
            "arguments": args,
        })

    return {
        "content": str(content),
        "tool_calls": parsed_calls,
        "usage": body.get("usage") or {},
        "model": body.get("model") or provider["model"],
        "latency_ms": elapsed_ms,
    }


def _to_anthropic_messages(messages: list):
    system_parts = []
    out = []
    for m in messages:
        role = m.get("role")
        if role == "system":
            if m.get("content"):
                system_parts.append(str(m["content"]))
            continue
        if role == "user":
            out.append({"role": "user", "content": str(m.get("content") or "")})
            continue
        if role == "assistant":
            blocks = []
            if m.get("content"):
                blocks.append({"type": "text", "text": str(m["content"])})
            for tc in (m.get("tool_calls") or []):
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments", "{}")
                try:
                    inp = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                except Exception:
                    inp = {}
                blocks.append({
                    "type": "tool_use",
                    "id": tc.get("id") or f"toolu_{secrets.token_hex(6)}",
                    "name": fn.get("name", ""),
                    "input": inp if isinstance(inp, dict) else {},
                })
            if blocks:
                out.append({"role": "assistant", "content": blocks})
            continue
        if role == "tool":
            block = {
                "type": "tool_result",
                "tool_use_id": m.get("tool_call_id") or "",
                "content": str(m.get("content") or ""),
            }
            if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                out[-1]["content"].append(block)
            else:
                out.append({"role": "user", "content": [block]})
    return "\n\n".join(system_parts), out


def _call_anthropic(provider: dict, messages: list, tools: list, *, temperature: float, max_tokens: int, timeout_s: float = 90.0) -> dict:
    secret, auth_type = agent_auth.resolve_credentials(provider)
    if not secret:
        raise RuntimeError(
            f"Missing credentials for Anthropic/Claude provider '{provider['name']}'. "
            "Configure api_key_env or sign in first."
        )
    headers = _build_auth_headers(provider, secret, auth_type)
    url = _anthropic_endpoint(provider["base_url"], "/v1/messages")

    system_text, anth_messages = _to_anthropic_messages(messages)
    payload = {
        "model": provider["model"],
        "messages": anth_messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if system_text:
        payload["system"] = system_text
    if tools:
        payload["tools"] = [
            {
                "name": t["name"],
                "description": t["description"],
                "input_schema": t["parameters"],
            }
            for t in tools
        ]

    code, body, elapsed_ms = _http_json("POST", url, headers, payload=payload, timeout_s=timeout_s)
    if code < 200 or code >= 300:
        raise RuntimeError(f"Provider '{provider['name']}' error ({code}): {_extract_error_message(body, code)}")

    text_parts = []
    parsed_calls = []
    for block in (body.get("content") or []):
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype == "text":
            text_parts.append(str(block.get("text") or ""))
        elif btype == "tool_use":
            inp = block.get("input")
            parsed_calls.append({
                "id": str(block.get("id") or f"toolu_{secrets.token_hex(6)}"),
                "name": str(block.get("name") or ""),
                "arguments": inp if isinstance(inp, dict) else {},
            })

    return {
        "content": "".join(text_parts),
        "tool_calls": parsed_calls,
        "usage": body.get("usage") or {},
        "model": body.get("model") or provider["model"],
        "latency_ms": elapsed_ms,
    }


def call_provider(provider: dict, messages: list, tools: list, *, temperature: float, max_tokens: int) -> dict:
    ptype = provider.get("type", "openai_compatible")
    if ptype == "chatgpt_oauth":
        return _call_chatgpt_codex(provider, messages, tools, temperature=temperature, max_tokens=max_tokens)
    if ptype in ("anthropic", "claude_oauth"):
        return _call_anthropic(provider, messages, tools, temperature=temperature, max_tokens=max_tokens)
    return _call_openai_compatible(provider, messages, tools, temperature=temperature, max_tokens=max_tokens)


# ---------------------------------------------------------------------------
# Tool definitions (read-only vs write/mutating classification)
# ---------------------------------------------------------------------------

TOOL_SPECS = [
    {
        "name": "get_status",
        "mode": "read",
        "description": "Get coordinator status: online workers, active/queued jobs, corpus readiness, run state, and recent loss metrics.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "get_logs",
        "mode": "read",
        "description": "Read recent TensorNets coordinator/worker log entries. Optionally filter by level or source.",
        "parameters": {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "minimum": 1, "maximum": 200, "description": "Max log lines to return (default 40)."},
                "level": {"type": "string", "description": "Optional level filter (INFO, TRAIN, WARN, ERROR)."},
                "source": {"type": "string", "description": "Optional source substring filter."},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "list_workers",
        "mode": "read",
        "description": "List all registered workers with online state, assigned expert slot, hardware capabilities (GPU/VRAM/backend), and errors.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "get_training_config",
        "mode": "read",
        "description": "Get active training configuration (model architecture, tokenizer, experts, hyperparameters, corpus, hardware, and parameter counts).",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "list_presets",
        "mode": "read",
        "description": "List built-in and custom TensorNets training presets with architecture summaries.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "get_federation_status",
        "mode": "read",
        "description": "Get Federation Broker connection status, shared capacity settings, active leases, and network info.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "list_federated_models",
        "mode": "read",
        "description": "List local and federated inference models available via OpenAI-compatible /v1/models.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "run_inference",
        "mode": "read",
        "description": "Run text generation on a trained local TensorNets model.",
        "parameters": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Prompt text to complete."},
                "model": {"type": "string", "description": "Model variant: merged, stamm, baseline, or OpenAI model ID."},
                "max_tokens": {"type": "integer", "minimum": 1, "maximum": 512, "description": "Maximum tokens to generate (default 80)."},
                "temperature": {"type": "number", "minimum": 0.0, "maximum": 2.0, "description": "Sampling temperature (default 0.8)."},
            },
            "required": ["prompt"],
            "additionalProperties": False,
        },
    },
    {
        "name": "apply_preset",
        "mode": "write",
        "description": "Apply a named TensorNets training preset (replaces active training architecture/hyperparameters).",
        "parameters": {
            "type": "object",
            "properties": {
                "preset": {"type": "string", "description": "Preset name (e.g. default, laptop-cpu, modern-tiny, modern-200m)."},
            },
            "required": ["preset"],
            "additionalProperties": False,
        },
    },
    {
        "name": "update_training_config",
        "mode": "write",
        "description": "Update training configuration by setting a dotted key+value (e.g. training.hyperparameters.steps.trunk=500) or passing a training patch object.",
        "parameters": {
            "type": "object",
            "properties": {
                "key": {"type": "string", "description": "Dotted config key under training.* or hardware.*."},
                "value": {"description": "New value for key."},
                "training": {"type": "object", "description": "Optional partial training config object to merge."},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "start_training",
        "mode": "write",
        "description": "Start a TensorNets training or merge job (trunk, expert, baseline, or merge).",
        "parameters": {
            "type": "object",
            "properties": {
                "type": {"type": "string", "enum": ["trunk", "expert", "baseline", "merge"], "description": "Job type to start."},
                "node": {"type": "string", "description": "Target worker name (required for trunk, expert, baseline)."},
                "steps": {"type": "integer", "minimum": 1, "maximum": 1000000, "description": "Optional step count override."},
                "resume": {"type": "boolean", "description": "Resume from existing checkpoint if supported."},
            },
            "required": ["type"],
            "additionalProperties": False,
        },
    },
    {
        "name": "stop_training",
        "mode": "write",
        "description": "Cancel queued training jobs and request stop on active coordinator jobs.",
        "parameters": {
            "type": "object",
            "properties": {
                "node": {"type": "string", "description": "Optional worker name to cancel; omit to cancel all queued/active jobs."},
            },
            "additionalProperties": False,
        },
    },
]

TOOL_SPEC_BY_NAME = {t["name"]: t for t in TOOL_SPECS}


class AgentHarness:
    """Thread-safe agent session manager and multi-step tool-calling loop."""

    def __init__(self, get_settings, tool_handlers: dict, on_event=None):
        self._get_settings = get_settings
        self._tool_handlers = dict(tool_handlers)
        self._on_event = on_event or (lambda *a, **kw: None)
        self._lock = threading.RLock()
        self._sessions = {}

    def list_tools(self) -> list:
        cfg = self._get_settings().get("agent") or config.default_agent()
        enabled = cfg.get("enabled_tools", ["*"])
        all_enabled = "*" in enabled
        out = []
        for spec in TOOL_SPECS:
            out.append({
                "name": spec["name"],
                "mode": spec["mode"],
                "description": spec["description"],
                "parameters": spec["parameters"],
                "enabled": all_enabled or (spec["name"] in enabled),
                "available": spec["name"] in self._tool_handlers,
            })
        return out

    def _active_tool_specs(self, agent_cfg: dict) -> list:
        enabled = agent_cfg.get("enabled_tools", ["*"])
        all_enabled = "*" in enabled
        return [
            spec for spec in TOOL_SPECS
            if (all_enabled or spec["name"] in enabled) and spec["name"] in self._tool_handlers
        ]

    def _resolve_provider(self, provider_name: str = "") -> dict:
        settings = self._get_settings()
        providers = settings.get("providers") or []
        enabled_providers = [p for p in providers if p.get("enabled", True)]
        target = (provider_name or (settings.get("agent") or {}).get("default_provider") or "").strip()
        if target:
            for p in providers:
                if p["name"].lower() == target.lower():
                    if not p.get("enabled", True):
                        raise ValueError(f"Provider '{p['name']}' is disabled.")
                    return copy.deepcopy(p)
            raise ValueError(f"Provider '{target}' is not configured.")
        if enabled_providers:
            return copy.deepcopy(enabled_providers[0])
        raise ValueError(
            "No enabled LLM provider configured. Open the 'Agent' tab in the left sidebar to add a provider."
        )

    def create_session(self, provider: str = "", autonomy_mode: str = "") -> dict:
        agent_cfg = self._get_settings().get("agent") or config.default_agent()
        mode = (autonomy_mode or agent_cfg.get("autonomy_mode") or "ask").strip().lower()
        if mode not in config.AGENT_AUTONOMY_MODES:
            raise ValueError(f"Invalid autonomy_mode: {mode}")
        sid = f"ag-{secrets.token_hex(6)}"
        now = time.time()
        sess = {
            "id": sid,
            "created_at": now,
            "updated_at": now,
            "provider": str(provider or "").strip(),
            "autonomy_mode": mode,
            "status": "idle",
            "error": None,
            "messages": [],
            "llm_messages": [],
            "pending_approval": None,
            "_stop_event": threading.Event(),
            "_resume": None,
        }
        with self._lock:
            if len(self._sessions) >= MAX_SESSIONS:
                oldest = sorted(self._sessions.values(), key=lambda s: s["updated_at"])[: len(self._sessions) - MAX_SESSIONS + 1]
                for old in oldest:
                    self._sessions.pop(old["id"], None)
            self._sessions[sid] = sess
            return self._snapshot(sess)

    def list_sessions(self) -> list:
        with self._lock:
            ordered = sorted(self._sessions.values(), key=lambda s: s["updated_at"], reverse=True)
            return [
                {
                    "id": s["id"],
                    "created_at": s["created_at"],
                    "updated_at": s["updated_at"],
                    "provider": s["provider"],
                    "autonomy_mode": s["autonomy_mode"],
                    "status": s["status"],
                    "message_count": len(s["messages"]),
                    "has_pending_approval": s["pending_approval"] is not None,
                }
                for s in ordered
            ]

    def get_session(self, sid: str) -> dict:
        with self._lock:
            sess = self._sessions.get(sid)
            if sess is None:
                raise KeyError(f"Unknown agent session: {sid}")
            return self._snapshot(sess)

    def _snapshot(self, sess: dict) -> dict:
        return {
            "id": sess["id"],
            "created_at": sess["created_at"],
            "updated_at": sess["updated_at"],
            "provider": sess["provider"],
            "autonomy_mode": sess["autonomy_mode"],
            "status": sess["status"],
            "error": sess["error"],
            "messages": copy.deepcopy(sess["messages"]),
            "pending_approval": copy.deepcopy(sess["pending_approval"]),
        }

    def send_message(self, sid: str, content: str, *, provider: str = "", autonomy_mode: str = "") -> dict:
        text = str(content or "").strip()
        if not text:
            raise ValueError("Message content must not be empty.")
        if len(text) > 16000:
            raise ValueError("Message is too long (max 16000 characters).")

        with self._lock:
            sess = self._sessions.get(sid)
            if sess is None:
                raise KeyError(f"Unknown agent session: {sid}")
            if sess["status"] == "running":
                raise RuntimeError("Agent is currently running a turn. Wait or click Stop first.")
            if sess["status"] == "awaiting_approval" and sess["pending_approval"] is not None:
                raise RuntimeError("Approve or deny the pending tool action before sending a new message.")

            if provider:
                sess["provider"] = str(provider).strip()
            if autonomy_mode:
                mode = str(autonomy_mode).strip().lower()
                if mode not in config.AGENT_AUTONOMY_MODES:
                    raise ValueError(f"Invalid autonomy_mode: {mode}")
                sess["autonomy_mode"] = mode

            provider_entry = self._resolve_provider(sess["provider"])

            now = time.time()
            sess["messages"].append({
                "id": f"m-{secrets.token_hex(4)}",
                "role": "user",
                "content": text,
                "created_at": now,
                "tool_calls": [],
            })
            if len(sess["messages"]) > MAX_SESSION_MESSAGES:
                sess["messages"] = sess["messages"][-MAX_SESSION_MESSAGES:]
            sess["llm_messages"].append({"role": "user", "content": text})
            sess["status"] = "running"
            sess["error"] = None
            sess["pending_approval"] = None
            sess["_resume"] = None
            sess["_stop_event"].clear()
            sess["updated_at"] = now
            snap = self._snapshot(sess)

        threading.Thread(
            target=self._run_loop,
            args=(sid, provider_entry, 0, None),
            daemon=True,
        ).start()
        return snap

    def approve_tool(self, sid: str, approve: bool, approval_id: str = "") -> dict:
        with self._lock:
            sess = self._sessions.get(sid)
            if sess is None:
                raise KeyError(f"Unknown agent session: {sid}")
            pa = sess["pending_approval"]
            if pa is None or sess["status"] != "awaiting_approval":
                raise RuntimeError("No pending tool approval in this session.")
            if approval_id and approval_id != pa["approval_id"]:
                raise ValueError("Approval ID does not match the pending tool call.")

            resume = sess["_resume"]
            sess["pending_approval"] = None
            sess["_resume"] = None
            sess["status"] = "running"
            sess["error"] = None
            sess["_stop_event"].clear()
            sess["updated_at"] = time.time()
            snap = self._snapshot(sess)

        threading.Thread(
            target=self._resume_after_approval,
            args=(sid, pa, bool(approve), resume),
            daemon=True,
        ).start()
        return snap

    def stop_session(self, sid: str) -> dict:
        with self._lock:
            sess = self._sessions.get(sid)
            if sess is None:
                raise KeyError(f"Unknown agent session: {sid}")
            sess["_stop_event"].set()
            if sess["pending_approval"] is not None:
                call_id = sess["pending_approval"]["call_id"]
                self._update_trace_entry(sess, call_id, status="denied", error="Stopped by user")
                sess["llm_messages"].append({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": sess["pending_approval"]["tool"],
                    "content": json.dumps({"denied": True, "reason": "Stopped by user"}),
                })
                sess["pending_approval"] = None
                sess["_resume"] = None
            if sess["status"] in ("running", "awaiting_approval"):
                sess["status"] = "stopped"
            sess["updated_at"] = time.time()
            return self._snapshot(sess)

    def _update_trace_entry(self, sess: dict, call_id: str, **updates) -> None:
        for msg in reversed(sess["messages"]):
            if msg["role"] != "assistant":
                continue
            for tc in msg.get("tool_calls") or []:
                if tc["call_id"] == call_id:
                    tc.update(updates)
                    return

    def _execute_tool(self, sess: dict, tc: dict) -> str:
        name = tc["name"]
        args = tc["arguments"]
        call_id = tc["id"]
        handler = self._tool_handlers.get(name)
        t0 = time.monotonic()

        with self._lock:
            self._update_trace_entry(sess, call_id, status="running")
            sess["updated_at"] = time.time()

        if handler is None:
            err = f"Tool '{name}' is not available."
            with self._lock:
                self._update_trace_entry(sess, call_id, status="error", error=err, duration_ms=0)
            return json.dumps({"error": err})

        try:
            res = handler(args)
            dur = int((time.monotonic() - t0) * 1000)
            with self._lock:
                self._update_trace_entry(
                    sess,
                    call_id,
                    status="done",
                    duration_ms=dur,
                    result=res,
                    summary=_summarize_value(res),
                )
                sess["updated_at"] = time.time()
            self._on_event("Agent", f"Tool {name} completed ({dur} ms)")
            return _truncate_json(res)
        except Exception as ex:
            dur = int((time.monotonic() - t0) * 1000)
            err = str(ex)
            with self._lock:
                self._update_trace_entry(sess, call_id, status="error", duration_ms=dur, error=err)
                sess["updated_at"] = time.time()
            self._on_event("Agent", f"Tool {name} failed: {err}", "WARN")
            return json.dumps({"error": err})

    def _resume_after_approval(self, sid: str, pa: dict, approved: bool, resume: dict) -> None:
        with self._lock:
            sess = self._sessions.get(sid)
            if sess is None:
                return
        current_tc = {"id": pa["call_id"], "name": pa["tool"], "arguments": pa["args"]}
        if approved:
            tool_out = self._execute_tool(sess, current_tc)
        else:
            tool_out = json.dumps({"denied": True, "reason": "User denied this action in Ask mode."})
            with self._lock:
                self._update_trace_entry(sess, pa["call_id"], status="denied", error="Denied by user")
                sess["updated_at"] = time.time()
            self._on_event("Agent", f"User denied tool {pa['tool']}")

        with self._lock:
            sess["llm_messages"].append({
                "role": "tool",
                "tool_call_id": pa["call_id"],
                "name": pa["tool"],
                "content": tool_out,
            })

        provider_entry = resume["provider_entry"]
        remaining = list(resume.get("remaining_calls") or [])
        step = int(resume.get("step", 0))
        self._run_loop(sid, provider_entry, step, remaining)

    def _run_loop(self, sid: str, provider_entry: dict, start_step: int, pending_calls=None) -> None:
        try:
            with self._lock:
                sess = self._sessions.get(sid)
                if sess is None:
                    return
                stop_ev = sess["_stop_event"]

            agent_cfg = self._get_settings().get("agent") or config.default_agent()
            max_steps = int(agent_cfg.get("max_steps", 8))
            temperature = float(agent_cfg.get("temperature", 0.3))
            max_tokens = int(agent_cfg.get("max_tokens", 1024))
            system_prompt = str(agent_cfg.get("system_prompt") or config.DEFAULT_AGENT_SYSTEM_PROMPT)
            active_tools = self._active_tool_specs(agent_cfg)

            if pending_calls:
                paused = self._process_tool_calls(sess, provider_entry, start_step, pending_calls)
                if paused:
                    return
                start_step += 1

            for step in range(start_step, max_steps):
                if stop_ev.is_set():
                    with self._lock:
                        sess["status"] = "stopped"
                        sess["updated_at"] = time.time()
                    return

                with self._lock:
                    llm_msgs = [{"role": "system", "content": system_prompt}] + copy.deepcopy(sess["llm_messages"])

                resp = call_provider(
                    provider_entry,
                    llm_msgs,
                    active_tools,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )

                if stop_ev.is_set():
                    with self._lock:
                        sess["status"] = "stopped"
                        sess["updated_at"] = time.time()
                    return

                content = resp.get("content") or ""
                tool_calls = resp.get("tool_calls") or []

                trace_items = []
                openai_tc_list = []
                for tc in tool_calls:
                    spec = TOOL_SPEC_BY_NAME.get(tc["name"])
                    mode = spec["mode"] if spec else "read"
                    trace_items.append({
                        "call_id": tc["id"],
                        "name": tc["name"],
                        "mode": mode,
                        "args": tc["arguments"],
                        "status": "pending",
                        "duration_ms": None,
                        "result": None,
                        "summary": "",
                        "error": None,
                    })
                    openai_tc_list.append({
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": json.dumps(tc["arguments"], ensure_ascii=False),
                        },
                    })

                assistant_llm_msg = {"role": "assistant", "content": content}
                if openai_tc_list:
                    assistant_llm_msg["tool_calls"] = openai_tc_list

                with self._lock:
                    sess["messages"].append({
                        "id": f"m-{secrets.token_hex(4)}",
                        "role": "assistant",
                        "content": content,
                        "model": resp.get("model") or provider_entry["model"],
                        "latency_ms": resp.get("latency_ms"),
                        "created_at": time.time(),
                        "tool_calls": trace_items,
                    })
                    if len(sess["messages"]) > MAX_SESSION_MESSAGES:
                        sess["messages"] = sess["messages"][-MAX_SESSION_MESSAGES:]
                    sess["llm_messages"].append(assistant_llm_msg)
                    sess["updated_at"] = time.time()

                if not tool_calls:
                    with self._lock:
                        sess["status"] = "idle"
                        sess["updated_at"] = time.time()
                    return

                paused = self._process_tool_calls(sess, provider_entry, step, tool_calls)
                if paused:
                    return

            with self._lock:
                sess["messages"].append({
                    "id": f"m-{secrets.token_hex(4)}",
                    "role": "assistant",
                    "content": f"Reached the maximum step limit ({max_steps}) for this turn.",
                    "created_at": time.time(),
                    "tool_calls": [],
                })
                sess["status"] = "idle"
                sess["updated_at"] = time.time()
        except Exception as ex:
            err = str(ex)
            self._on_event("Agent", f"Turn error: {err}", "ERROR")
            with self._lock:
                sess = self._sessions.get(sid)
                if sess is not None:
                    sess["status"] = "error"
                    sess["error"] = err
                    sess["updated_at"] = time.time()

    def _process_tool_calls(self, sess: dict, provider_entry: dict, step: int, tool_calls: list) -> bool:
        """Execute tool calls sequentially; pause and return True if Ask mode requires approval."""
        stop_ev = sess["_stop_event"]
        for idx, tc in enumerate(tool_calls):
            if stop_ev.is_set():
                with self._lock:
                    sess["status"] = "stopped"
                    sess["updated_at"] = time.time()
                return True

            spec = TOOL_SPEC_BY_NAME.get(tc["name"])
            mode = spec["mode"] if spec else "write"

            with self._lock:
                autonomy = sess["autonomy_mode"]

            if mode == "write" and autonomy == "ask":
                approval_id = f"apr-{secrets.token_hex(5)}"
                desc = spec["description"] if spec else f"Execute tool {tc['name']}"
                with self._lock:
                    self._update_trace_entry(sess, tc["id"], status="awaiting_approval")
                    sess["pending_approval"] = {
                        "approval_id": approval_id,
                        "call_id": tc["id"],
                        "tool": tc["name"],
                        "mode": mode,
                        "args": copy.deepcopy(tc["arguments"]),
                        "description": desc,
                        "created_at": time.time(),
                    }
                    sess["_resume"] = {
                        "provider_entry": provider_entry,
                        "step": step,
                        "remaining_calls": tool_calls[idx + 1 :],
                    }
                    sess["status"] = "awaiting_approval"
                    sess["updated_at"] = time.time()
                self._on_event("Agent", f"Awaiting user approval for {tc['name']}")
                return True

            tool_out = self._execute_tool(sess, tc)
            with self._lock:
                sess["llm_messages"].append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "name": tc["name"],
                    "content": tool_out,
                })

CHATGPT_CODEX_DEFAULT_BASE_URL = "https://chatgpt.com/backend-api/codex"
CHATGPT_CODEX_CLIENT_VERSION = "0.101.0"


def _codex_endpoint(base_url: str, suffix: str) -> str:
    b = str(base_url or "").strip().rstrip("/") or CHATGPT_CODEX_DEFAULT_BASE_URL
    if b.endswith(suffix):
        return b
    return f"{b}{suffix}"


def _codex_headers(provider: dict, secret: str, *, accept: str) -> dict:
    headers = dict(provider.get("headers") or {})
    headers["Authorization"] = f"Bearer {secret}"
    account_id = agent_auth.resolve_account_id(provider)
    if account_id:
        headers["ChatGPT-Account-ID"] = account_id
    headers["originator"] = "codex_cli_rs"
    headers["Accept"] = accept
    headers["Content-Type"] = "application/json"
    return headers


def _responses_input(messages: list):
    """Convert chat-completions style messages into Responses API input items."""
    instructions = []
    items = []
    for m in messages:
        role = m.get("role")
        if role == "system":
            if m.get("content"):
                instructions.append(str(m["content"]))
            continue
        if role == "tool":
            items.append({
                "type": "function_call_output",
                "call_id": str(m.get("tool_call_id") or ""),
                "output": str(m.get("content") or ""),
            })
            continue
        if role == "assistant":
            if m.get("content"):
                items.append({
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": str(m["content"])}],
                })
            for tc in (m.get("tool_calls") or []):
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments", "{}")
                if not isinstance(raw_args, str):
                    raw_args = json.dumps(raw_args or {}, ensure_ascii=False)
                items.append({
                    "type": "function_call",
                    "call_id": str(tc.get("id") or f"call_{secrets.token_hex(6)}"),
                    "name": str(fn.get("name") or ""),
                    "arguments": raw_args or "{}",
                })
            continue
        items.append({
            "role": "user",
            "content": [{"type": "input_text", "text": str(m.get("content") or "")}],
        })
    return "\n\n".join(instructions), items


def _parse_tool_arguments(raw_args):
    if isinstance(raw_args, dict):
        return raw_args
    try:
        args = json.loads(raw_args) if str(raw_args or "").strip() else {}
    except Exception:
        return {}
    return args if isinstance(args, dict) else {}


def _collect_codex_output_item(item, text_parts, calls, seen_calls):
    if not isinstance(item, dict):
        return
    itype = item.get("type")
    if itype == "function_call":
        call_id = str(item.get("call_id") or item.get("id") or f"call_{secrets.token_hex(6)}")
        if call_id in seen_calls:
            return
        name = str(item.get("name") or "").strip()
        if not name:
            return
        seen_calls.add(call_id)
        calls.append({
            "id": call_id,
            "name": name,
            "arguments": _parse_tool_arguments(item.get("arguments", "{}")),
        })
    elif itype == "message":
        for part in item.get("content") or []:
            if isinstance(part, dict) and part.get("type") in ("output_text", "text") and part.get("text"):
                text_parts.append(str(part["text"]))


def _parse_codex_sse(raw: str):
    text_parts = []
    delta_seen = False
    calls = []
    seen_calls = set()
    usage = {}
    model = ""
    error = None
    completed_items = []
    for block in raw.replace("\r\n", "\n").split("\n\n"):
        data_lines = []
        for line in block.split("\n"):
            if line.startswith("data:"):
                data_lines.append(line[5:].lstrip())
        if not data_lines:
            continue
        data = "\n".join(data_lines).strip()
        if not data or data == "[DONE]":
            continue
        try:
            evt = json.loads(data)
        except Exception:
            continue
        if not isinstance(evt, dict):
            continue
        etype = str(evt.get("type") or "")
        if etype == "response.output_text.delta":
            delta_seen = True
            text_parts.append(str(evt.get("delta") or ""))
        elif etype == "response.output_item.done":
            completed_items.append(evt.get("item"))
        elif etype in ("response.completed", "response.done"):
            resp = evt.get("response") if isinstance(evt.get("response"), dict) else evt
            usage = resp.get("usage") or usage
            model = str(resp.get("model") or model)
            for item in resp.get("output") or []:
                completed_items.append(item)
        elif etype in ("error", "response.failed"):
            err = evt.get("error") or (evt.get("response") or {}).get("error") or evt.get("message")
            if isinstance(err, dict):
                error = str(err.get("message") or err.get("code") or "Codex backend error")
            else:
                error = str(err or "Codex backend error")
    final_text = []
    for item in completed_items:
        _collect_codex_output_item(item, final_text, calls, seen_calls)
    if not delta_seen:
        text_parts = final_text
    return "".join(text_parts), calls, usage, model, error


def _parse_codex_json(body: dict):
    text_parts = []
    calls = []
    seen = set()
    for item in body.get("output") or []:
        _collect_codex_output_item(item, text_parts, calls, seen)
    text = "".join(text_parts)
    if not text and isinstance(body.get("output_text"), str):
        text = body["output_text"]
    return text, calls, body.get("usage") or {}, str(body.get("model") or ""), None


def _call_chatgpt_codex(provider: dict, messages: list, tools: list, *, temperature: float, max_tokens: int, timeout_s: float = 120.0) -> dict:
    """Call the ChatGPT Codex Responses backend used by ChatGPT Sign-In tokens."""
    secret, _auth_type = agent_auth.resolve_credentials(provider)
    if not secret:
        raise RuntimeError(
            f"Missing ChatGPT sign-in for provider '{provider['name']}'. Complete Sign-In or import ~/.codex/auth.json first."
        )
    headers = _codex_headers(provider, secret, accept="text/event-stream")
    url = _codex_endpoint(provider.get("base_url") or CHATGPT_CODEX_DEFAULT_BASE_URL, "/responses")
    instructions, input_items = _responses_input(messages)
    payload = {
        "model": provider["model"],
        "store": False,
        "stream": True,
        "input": input_items,
    }
    if instructions:
        payload["instructions"] = instructions
    if tools:
        payload["tools"] = [
            {
                "type": "function",
                "name": t["name"],
                "description": t["description"],
                "parameters": t["parameters"],
            }
            for t in tools
        ]
        payload["tool_choice"] = "auto"

    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            ctype = str(resp.headers.get("Content-Type") or "")
            status = resp.status
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw) if raw.strip() else {}
        except Exception:
            body = {"error": raw[:500]}
        raise RuntimeError(
            f"Provider '{provider['name']}' error ({e.code}): {_extract_error_message(body, e.code)}"
        ) from e
    elapsed_ms = int((time.monotonic() - t0) * 1000)

    stripped = raw.lstrip()
    is_sse = "text/event-stream" in ctype or stripped.startswith("event:") or stripped.startswith("data:")
    if is_sse:
        text, calls, usage, model, error = _parse_codex_sse(raw)
    else:
        try:
            body = json.loads(raw) if raw.strip() else {}
        except Exception as ex:
            raise RuntimeError(f"Provider '{provider['name']}' returned an unreadable response.") from ex
        if not isinstance(body, dict):
            raise RuntimeError(f"Provider '{provider['name']}' returned an unexpected response.")
        if body.get("error"):
            raise RuntimeError(f"Provider '{provider['name']}' error: {_extract_error_message(body, status)}")
        text, calls, usage, model, error = _parse_codex_json(body)
    if error:
        raise RuntimeError(f"Provider '{provider['name']}' error: {error}")

    return {
        "content": text,
        "text": text,
        "tool_calls": calls,
        "usage": usage or {},
        "model": model or provider["model"],
        "latency_ms": elapsed_ms,
    }


def _extract_model_ids(body) -> list:
    models = []
    if not isinstance(body, dict):
        return models
    if isinstance(body.get("models"), list):
        for item in body["models"]:
            if isinstance(item, dict):
                mid = item.get("slug") or item.get("id") or item.get("name")
                if mid:
                    models.append(str(mid))
            elif isinstance(item, str):
                models.append(item)
    if isinstance(body.get("data"), list):
        for item in body["data"]:
            if isinstance(item, dict) and item.get("id"):
                models.append(str(item["id"]))
            elif isinstance(item, str):
                models.append(item)
    # de-duplicate, preserve order
    seen = set()
    out = []
    for m in models:
        if m not in seen:
            seen.add(m)
            out.append(m)
    return out
