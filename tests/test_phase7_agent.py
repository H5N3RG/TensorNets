"""Phase 7 tests: Built-in Agent Harness, secure auth store, OAuth PKCE flows,
OpenAI-compatible & Anthropic clients, Ask/Auto approval loop, /api/agent/* routes, and CLI."""
import io
import json
import os
import stat
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

import agent
import agent_auth
import cli
import config
import server


class _MockLLMState:
    def __init__(self):
        self.reset()

    def reset(self):
        self.openai_calls = []
        self.anthropic_calls = []
        self.oauth_calls = []
        self.openai_script = []
        self.anthropic_script = []
        self.reject_tools_once = False
        self.models = ["mock-gpt-4o", "mock-claude-sonnet"]


def _start_mock_server(state: _MockLLMState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, code, payload):
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path in ("/v1/models", "/models"):
                self._send(200, {
                    "object": "list",
                    "data": [{"id": m, "object": "model"} for m in state.models],
                })
                return
            self._send(404, {"error": "not found"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8", errors="replace")
            if self.path == "/oauth/token":
                state.oauth_calls.append({"headers": dict(self.headers), "body": raw})
                self._send(200, {
                    "access_token": "oauth_secret_access_tok_987654321",
                    "refresh_token": "oauth_refresh_tok_1234",
                    "expires_in": 3600,
                    "token_type": "Bearer",
                })
                return

            body = json.loads(raw) if raw.strip() else {}
            if self.path in ("/v1/chat/completions", "/chat/completions"):
                state.openai_calls.append({"headers": dict(self.headers), "body": body})
                if state.reject_tools_once and "tools" in body:
                    state.reject_tools_once = False
                    self._send(400, {"error": {"message": "tools parameter is unsupported on this model"}})
                    return
                idx = len([c for c in state.openai_calls if not (c["body"].get("tools") and False)]) - 1
                if state.openai_script:
                    resp = state.openai_script.pop(0)
                else:
                    resp = {
                        "id": "chatcmpl-default",
                        "model": body.get("model", "mock-gpt-4o"),
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "Default OK"}, "finish_reason": "stop"}],
                    }
                self._send(200, resp)
                return

            if self.path == "/v1/messages":
                state.anthropic_calls.append({"headers": dict(self.headers), "body": body})
                if state.anthropic_script:
                    resp = state.anthropic_script.pop(0)
                else:
                    resp = {
                        "id": "msg-default",
                        "model": body.get("model", "mock-claude-sonnet"),
                        "content": [{"type": "text", "text": "Anthropic default OK"}],
                    }
                self._send(200, resp)
                return

            self._send(404, {"error": "unknown route"})

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{port}"


def _wait_session_not_running(client, headers, sid, timeout=6.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = client.get(f"/api/agent/sessions/{sid}", headers=headers)
        assert r.status_code == 200
        sess = r.get_json()["session"]
        if sess["status"] != "running":
            return sess
        time.sleep(0.05)
    raise AssertionError("Session stayed in running state past timeout")


class Phase7AgentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.state_dir = Path(self.tmp.name) / ".tensornets"
        self.state_dir.mkdir(mode=0o700, parents=True)

        self._orig_state = config.STATE
        self._orig_config = config.CONFIG
        self._orig_bak = config.CONFIG_V1_BAK
        self._orig_presets = config.PRESETS_DIR
        self._orig_token = config.TOKEN_FILE
        self._orig_broker_token = config.BROKER_TOKEN_FILE
        self._orig_agent_auth = config.AGENT_AUTH_FILE

        config.STATE = self.state_dir
        config.CONFIG = self.state_dir / "config.json"
        config.CONFIG_V1_BAK = self.state_dir / "config.json.v1.bak"
        config.PRESETS_DIR = self.state_dir / "presets"
        config.TOKEN_FILE = self.state_dir / "token"
        config.BROKER_TOKEN_FILE = self.state_dir / "broker_token"
        config.AGENT_AUTH_FILE = self.state_dir / "agent_auth.json"

        self._orig_settings = {k: v for k, v in server.settings.items()}
        fresh = config.defaults()
        config.save(fresh)
        with server.lock:
            server.settings.clear()
            server.settings.update(fresh)
            server.jobs.clear()
            server.active.clear()
            server.merge_running = False

        self.mock_state = _MockLLMState()
        self.mock_srv, self.mock_url = _start_mock_server(self.mock_state)
        self.client = server.app.test_client()
        self.headers = {"X-Token": server.TOKEN}

    def tearDown(self):
        self.mock_srv.shutdown()
        self.mock_srv.server_close()
        with server.lock:
            server.settings.clear()
            server.settings.update(self._orig_settings)
        config.STATE = self._orig_state
        config.CONFIG = self._orig_config
        config.CONFIG_V1_BAK = self._orig_bak
        config.PRESETS_DIR = self._orig_presets
        config.TOKEN_FILE = self._orig_token
        config.BROKER_TOKEN_FILE = self._orig_broker_token
        config.AGENT_AUTH_FILE = self._orig_agent_auth
        self.tmp.cleanup()

    def test_config_agent_and_providers_roundtrip_and_secret_rejection(self):
        cfg = config.load()
        self.assertEqual(cfg["agent"]["autonomy_mode"], "ask")
        self.assertEqual(cfg["agent"]["max_steps"], 8)
        self.assertEqual(cfg["agent"]["enabled_tools"], ["*"])

        # Backward compatibility: Phase 6 provider dict without type/auth_mode/headers
        cfg = config.add_provider(cfg, {
            "name": "legacy-owui",
            "base_url": "http://127.0.0.1:3000/v1",
            "model": "llama3",
            "api_key_env": "OWUI_API_KEY",
        })
        p = cfg["providers"][0]
        self.assertEqual(p["type"], "openai_compatible")
        self.assertEqual(p["auth_mode"], "api_key_env")
        self.assertEqual(p["headers"], {})

        # Enhanced providers: chatgpt_oauth & claude_oauth default base URLs
        cfg = config.add_provider(cfg, {"name": "chatgpt", "type": "chatgpt_oauth", "model": "gpt-6.2-sol"})
        cfg = config.add_provider(cfg, {"name": "claude", "type": "claude_oauth", "model": "claude-sonnet-5-6"})
        config.save(cfg)
        reloaded = config.load()
        self.assertEqual(len(reloaded["providers"]), 3)
        self.assertEqual(reloaded["providers"][1]["auth_mode"], "oauth")
        self.assertEqual(reloaded["providers"][2]["base_url"], "https://api.anthropic.com")

        # Raw credential keys and credential headers must be rejected
        with self.assertRaises(ValueError):
            config.validate_providers([{"name": "bad", "base_url": "https://x.test/v1", "model": "m", "api_key": "sk-123"}])
        with self.assertRaises(ValueError):
            config.validate_providers([{"name": "bad2", "base_url": "https://x.test/v1", "model": "m", "headers": {"Authorization": "Bearer secret"}}])

        # Agent bounds validation
        with self.assertRaises(ValueError):
            config.validate_agent({"max_steps": 99})
        with self.assertRaises(ValueError):
            config.validate_agent({"autonomy_mode": "yolo"})

    def test_secure_auth_store_permissions_pkce_and_no_leakage(self):
        # Register chatgpt_oauth provider via API
        r = self.client.post("/api/agent/providers", headers=self.headers, json={
            "name": "my-chatgpt",
            "type": "chatgpt_oauth",
            "base_url": f"{self.mock_url}/v1",
            "model": "mock-gpt-4o",
        })
        self.assertEqual(r.status_code, 200)

        # Start OAuth PKCE flow with overridden mock token URL
        with mock.patch.dict(os.environ, {
            "TENSORNETS_OPENAI_OAUTH_TOKEN_URL": f"{self.mock_url}/oauth/token",
        }):
            r_start = self.client.post("/api/agent/auth/my-chatgpt/start", headers=self.headers, json={})
            self.assertEqual(r_start.status_code, 200)
            start_data = r_start.get_json()
            self.assertTrue(start_data["supports_oauth"])
            self.assertIn("code_challenge=", start_data["auth_url"])
            self.assertIn("code_challenge_method=S256", start_data["auth_url"])
            state_val = start_data["state"]

            # Complete via callback URL
            cb = f"http://localhost:1455/auth/callback?code=authcode_xyz&state={state_val}"
            r_done = self.client.post("/api/agent/auth/my-chatgpt/complete", headers=self.headers, json={"callback_url": cb})
            self.assertEqual(r_done.status_code, 200)
            done_data = r_done.get_json()
            self.assertTrue(done_data["auth"]["authenticated"])
            self.assertEqual(done_data["auth"]["auth_type"], "oauth")

        # Verify 0o600 permissions on agent_auth.json
        auth_path = config.AGENT_AUTH_FILE
        self.assertTrue(auth_path.exists())
        mode = stat.S_IMODE(auth_path.stat().st_mode)
        self.assertEqual(mode, 0o600)

        # Verify config.json never contains the raw secret
        cfg_text = config.CONFIG.read_text(encoding="utf-8")
        self.assertNotIn("oauth_secret_access_tok_987654321", cfg_text)

        # Verify API responses never leak the raw secret
        for path in ("/api/agent/config", "/api/agent/providers"):
            resp_txt = self.client.get(path, headers=self.headers).get_data(as_text=True)
            self.assertNotIn("oauth_secret_access_tok_987654321", resp_txt)

        # Sign out removes token
        r_del = self.client.delete("/api/agent/auth/my-chatgpt", headers=self.headers)
        self.assertEqual(r_del.status_code, 200)
        self.assertFalse(r_del.get_json()["auth"]["authenticated"])

    def test_openai_compatible_multistep_read_tool_and_fallback(self):
        self.client.post("/api/agent/providers", headers=self.headers, json={
            "name": "mock-openai",
            "type": "openai_compatible",
            "auth_mode": "none",
            "base_url": f"{self.mock_url}/v1",
            "model": "mock-gpt-4o",
        })

        # Step 1: model calls read-only get_status -> Step 2: model returns final answer
        self.mock_state.openai_script = [
            {
                "id": "c1",
                "model": "mock-gpt-4o",
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "get_status", "arguments": "{}"},
                        }],
                    },
                    "finish_reason": "tool_calls",
                }],
            },
            {
                "id": "c2",
                "model": "mock-gpt-4o",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "Status checked: preset is default."},
                    "finish_reason": "stop",
                }],
            },
        ]

        sid = self.client.post("/api/agent/sessions", headers=self.headers, json={"provider": "mock-openai"}).get_json()["session"]["id"]
        self.client.post(f"/api/agent/sessions/{sid}/message", headers=self.headers, json={"content": "Check status"})
        sess = _wait_session_not_running(self.client, self.headers, sid)
        self.assertEqual(sess["status"], "idle")
        self.assertEqual(len(self.mock_state.openai_calls), 2)
        assistant_msgs = [m for m in sess["messages"] if m["role"] == "assistant"]
        self.assertEqual(assistant_msgs[0]["tool_calls"][0]["name"], "get_status")
        self.assertEqual(assistant_msgs[0]["tool_calls"][0]["status"], "done")
        self.assertIn("Status checked", assistant_msgs[-1]["content"])

        # Test graceful fallback when endpoint rejects 'tools' parameter
        self.mock_state.reject_tools_once = True
        self.mock_state.openai_script = [{
            "id": "c3",
            "model": "mock-gpt-4o",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Fallback plain reply"}, "finish_reason": "stop"}],
        }]
        self.client.post(f"/api/agent/sessions/{sid}/message", headers=self.headers, json={"content": "Hello without tools"})
        sess2 = _wait_session_not_running(self.client, self.headers, sid)
        self.assertEqual(sess2["status"], "idle")
        self.assertEqual(sess2["messages"][-1]["content"], "Fallback plain reply")

    def test_ask_mode_approve_and_deny_and_auto_mode(self):
        self.client.post("/api/agent/providers", headers=self.headers, json={
            "name": "mock-openai",
            "type": "openai_compatible",
            "auth_mode": "none",
            "base_url": f"{self.mock_url}/v1",
            "model": "mock-gpt-4o",
        })

        # 1. Ask mode -> DENY write tool (apply_preset)
        self.mock_state.openai_script = [
            {
                "id": "d1",
                "model": "mock-gpt-4o",
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "I will apply laptop-cpu.",
                        "tool_calls": [{
                            "id": "call_deny",
                            "type": "function",
                            "function": {"name": "apply_preset", "arguments": json.dumps({"preset": "laptop-cpu"})},
                        }],
                    },
                    "finish_reason": "tool_calls",
                }],
            },
            {
                "id": "d2",
                "model": "mock-gpt-4o",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "Understood, skipped preset change."}, "finish_reason": "stop"}],
            },
        ]
        sid = self.client.post("/api/agent/sessions", headers=self.headers, json={"provider": "mock-openai", "autonomy_mode": "ask"}).get_json()["session"]["id"]
        self.client.post(f"/api/agent/sessions/{sid}/message", headers=self.headers, json={"content": "Switch to laptop-cpu"})
        paused = _wait_session_not_running(self.client, self.headers, sid)
        self.assertEqual(paused["status"], "awaiting_approval")
        self.assertEqual(paused["pending_approval"]["tool"], "apply_preset")
        self.assertEqual(server.settings["training"]["preset"], "default")

        # Deny
        self.client.post(f"/api/agent/sessions/{sid}/approve", headers=self.headers, json={"approve": False})
        after_deny = _wait_session_not_running(self.client, self.headers, sid)
        self.assertEqual(after_deny["status"], "idle")
        self.assertEqual(server.settings["training"]["preset"], "default")
        self.assertIn("skipped", after_deny["messages"][-1]["content"])

        # 2. Ask mode -> APPROVE write tool (apply_preset)
        self.mock_state.openai_script = [
            {
                "id": "a1",
                "model": "mock-gpt-4o",
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{
                            "id": "call_ok",
                            "type": "function",
                            "function": {"name": "apply_preset", "arguments": json.dumps({"preset": "laptop-cpu"})},
                        }],
                    },
                    "finish_reason": "tool_calls",
                }],
            },
            {
                "id": "a2",
                "model": "mock-gpt-4o",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "Applied laptop-cpu."}, "finish_reason": "stop"}],
            },
        ]
        self.client.post(f"/api/agent/sessions/{sid}/message", headers=self.headers, json={"content": "Apply laptop-cpu now"})
        paused2 = _wait_session_not_running(self.client, self.headers, sid)
        self.assertEqual(paused2["status"], "awaiting_approval")
        self.client.post(f"/api/agent/sessions/{sid}/approve", headers=self.headers, json={"approve": True})
        after_ok = _wait_session_not_running(self.client, self.headers, sid)
        self.assertEqual(after_ok["status"], "idle")
        self.assertEqual(server.settings["training"]["preset"], "laptop-cpu")

        # 3. Auto mode -> executes write tool immediately without pausing
        self.mock_state.openai_script = [
            {
                "id": "au1",
                "model": "mock-gpt-4o",
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{
                            "id": "call_auto",
                            "type": "function",
                            "function": {"name": "apply_preset", "arguments": json.dumps({"preset": "modern-tiny"})},
                        }],
                    },
                    "finish_reason": "tool_calls",
                }],
            },
            {
                "id": "au2",
                "model": "mock-gpt-4o",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "Switched to modern-tiny autonomously."}, "finish_reason": "stop"}],
            },
        ]
        sid_auto = self.client.post("/api/agent/sessions", headers=self.headers, json={"provider": "mock-openai", "autonomy_mode": "auto"}).get_json()["session"]["id"]
        self.client.post(f"/api/agent/sessions/{sid_auto}/message", headers=self.headers, json={"content": "Switch to modern-tiny"})
        done_auto = _wait_session_not_running(self.client, self.headers, sid_auto)
        self.assertEqual(done_auto["status"], "idle")
        self.assertEqual(server.settings["training"]["preset"], "modern-tiny")

    def test_anthropic_and_claude_oauth_tool_calling_and_headers(self):
        # Claude OAuth provider with pasted setup-token -> should send Authorization: Bearer
        self.client.post("/api/agent/providers", headers=self.headers, json={
            "name": "mock-claude",
            "type": "claude_oauth",
            "base_url": self.mock_url,
            "model": "mock-claude-sonnet",
        })
        r_tok = self.client.post("/api/agent/auth/mock-claude/complete", headers=self.headers, json={
            "token": "sk-ant-oat01-mock-setup-token-123456",
        })
        self.assertEqual(r_tok.status_code, 200)

        self.mock_state.anthropic_script = [
            {
                "id": "msg_1",
                "model": "mock-claude-sonnet",
                "content": [
                    {"type": "text", "text": "Checking presets..."},
                    {"type": "tool_use", "id": "toolu_1", "name": "list_presets", "input": {}},
                ],
            },
            {
                "id": "msg_2",
                "model": "mock-claude-sonnet",
                "content": [
                    {"type": "text", "text": "Found built-in presets including modern-200m."},
                ],
            },
        ]
        sid = self.client.post("/api/agent/sessions", headers=self.headers, json={"provider": "mock-claude"}).get_json()["session"]["id"]
        self.client.post(f"/api/agent/sessions/{sid}/message", headers=self.headers, json={"content": "What presets exist?"})
        sess = _wait_session_not_running(self.client, self.headers, sid)
        self.assertEqual(sess["status"], "idle")
        self.assertEqual(len(self.mock_state.anthropic_calls), 2)
        hdrs = {k.lower(): v for k, v in self.mock_state.anthropic_calls[0]["headers"].items()}
        self.assertEqual(hdrs.get("authorization"), "Bearer sk-ant-oat01-mock-setup-token-123456")
        self.assertIn("modern-200m", sess["messages"][-1]["content"])

    def test_provider_test_endpoint_auth_guard_stop_and_cli(self):
        # Unauthenticated request must fail with 403
        r_unauth = self.client.get("/api/agent/config")
        self.assertEqual(r_unauth.status_code, 403)

        # Register provider and test connectivity via API
        self.client.post("/api/agent/providers", headers=self.headers, json={
            "name": "mock-node",
            "type": "openai_compatible",
            "auth_mode": "none",
            "base_url": f"{self.mock_url}/v1",
            "model": "mock-gpt-4o",
        })
        r_test = self.client.post("/api/agent/providers/mock-node/test", headers=self.headers, json={})
        self.assertEqual(r_test.status_code, 200)
        td = r_test.get_json()
        self.assertTrue(td["ok"])
        self.assertTrue(td["model_found"])
        self.assertIn("mock-gpt-4o", td["available_models"])

        # Tools endpoint lists 12 tools with read/write classification
        r_tools = self.client.get("/api/agent/tools", headers=self.headers)
        self.assertEqual(r_tools.status_code, 200)
        tools_list = r_tools.get_json()["tools"]
        self.assertEqual(len(tools_list), 12)
        modes = {t["name"]: t["mode"] for t in tools_list}
        self.assertEqual(modes["get_status"], "read")
        self.assertEqual(modes["start_training"], "write")

        # Stop endpoint works on a session
        sid = self.client.post("/api/agent/sessions", headers=self.headers, json={}).get_json()["session"]["id"]
        r_stop = self.client.post(f"/api/agent/sessions/{sid}/stop", headers=self.headers, json={})
        self.assertEqual(r_stop.status_code, 200)

        # CLI agent status & providers test
        buf = io.StringIO()
        with mock.patch("sys.stdout", buf):
            rc = cli.main(["agent", "status", "--json"])
        self.assertEqual(rc, 0)
        st = json.loads(buf.getvalue())
        self.assertEqual(st["agent"]["autonomy_mode"], "ask")
        self.assertEqual(len(st["providers"]), 1)

        buf2 = io.StringIO()
        with mock.patch("sys.stdout", buf2):
            rc2 = cli.main(["providers", "test", "mock-node", "--json"])
        self.assertEqual(rc2, 0)
        pt = json.loads(buf2.getvalue())
        self.assertTrue(pt["ok"])

        # Delete provider via API
        r_del = self.client.delete("/api/agent/providers/mock-node", headers=self.headers)
        self.assertEqual(r_del.status_code, 200)
        self.assertEqual(r_del.get_json()["providers"], [])



def _b64url(data: bytes) -> str:
    import base64
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _fake_jwt(account_id: str, exp=None) -> str:
    header = _b64url(json.dumps({"alg": "none", "typ": "JWT"}).encode())
    payload = {"https://api.openai.com/auth": {"chatgpt_account_id": account_id}}
    if exp is not None:
        payload["exp"] = exp
    body = _b64url(json.dumps(payload).encode())
    return f"{header}.{body}.sig"


class _CodexState:
    def __init__(self):
        self.responses = []
        self.models_calls = []
        self.refresh_calls = []
        self.script = []


def _start_codex_mock(state: _CodexState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, code, payload, content_type="application/json"):
            raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path.endswith("/models"):
                state.models_calls.append({"path": self.path, "headers": dict(self.headers)})
                self._send(200, {"models": [{"slug": "gpt-6.2-sol"}, {"slug": "gpt-6.3-astra"}, {"slug": "gpt-6.1-terra"}]})
                return
            self._send(404, {"error": "not found"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8", errors="replace")
            if self.path == "/oauth/token":
                state.refresh_calls.append(raw)
                self._send(200, {
                    "access_token": _fake_jwt("acct_refreshed_42", exp=time.time() + 3600),
                    "refresh_token": "refresh_rotated",
                    "expires_in": 3600,
                    "token_type": "Bearer",
                })
                return
            body = json.loads(raw) if raw.strip() else {}
            if self.path.endswith("/responses"):
                state.responses.append({"headers": dict(self.headers), "body": body})
                if body.get("store") is not False:
                    self._send(400, {"error": {"message": "Store must be set to false"}})
                    return
                if state.script:
                    events = state.script.pop(0)
                else:
                    events = [
                        {"type": "response.output_text.delta", "delta": "Codex OK"},
                        {"type": "response.completed", "response": {"model": body.get("model"), "usage": {"input_tokens": 3, "output_tokens": 2}}},
                    ]
                chunks = []
                for evt in events:
                    chunks.append("event: " + evt["type"] + "\n")
                    chunks.append("data: " + json.dumps(evt) + "\n\n")
                self._send(200, "".join(chunks).encode("utf-8"), "text/event-stream")
                return
            self._send(404, {"error": "unknown"})

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


class Phase7ChatGPTCodexTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.state_dir = Path(self.tmp.name) / ".tensornets"
        self.state_dir.mkdir(mode=0o700, parents=True)
        self._orig = {
            "STATE": config.STATE,
            "CONFIG": config.CONFIG,
            "CONFIG_V1_BAK": config.CONFIG_V1_BAK,
            "PRESETS_DIR": config.PRESETS_DIR,
            "TOKEN_FILE": config.TOKEN_FILE,
            "BROKER_TOKEN_FILE": config.BROKER_TOKEN_FILE,
            "AGENT_AUTH_FILE": config.AGENT_AUTH_FILE,
        }
        config.STATE = self.state_dir
        config.CONFIG = self.state_dir / "config.json"
        config.CONFIG_V1_BAK = self.state_dir / "config.json.v1.bak"
        config.PRESETS_DIR = self.state_dir / "presets"
        config.TOKEN_FILE = self.state_dir / "token"
        config.BROKER_TOKEN_FILE = self.state_dir / "broker_token"
        config.AGENT_AUTH_FILE = self.state_dir / "agent_auth.json"
        self._orig_settings = {k: v for k, v in server.settings.items()}
        fresh = config.defaults()
        config.save(fresh)
        with server.lock:
            server.settings.clear()
            server.settings.update(fresh)
        self.codex = _CodexState()
        self.codex_srv, self.codex_url = _start_codex_mock(self.codex)
        self.client = server.app.test_client()
        self.headers = {"X-Token": server.TOKEN}

    def tearDown(self):
        agent_auth.stop_callback_listener()
        self.codex_srv.shutdown()
        self.codex_srv.server_close()
        with server.lock:
            server.settings.clear()
            server.settings.update(self._orig_settings)
        for k, v in self._orig.items():
            setattr(config, k, v)
        self.tmp.cleanup()

    def _save_chatgpt(self, name="chatgpt", base_url=None, model="gpt-6.2-sol"):
        payload = {"name": name, "type": "chatgpt_oauth", "model": model}
        if base_url is not None:
            payload["base_url"] = base_url
        r = self.client.post("/api/agent/providers", headers=self.headers, json=payload)
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        return r.get_json()["provider"]

    def test_chatgpt_default_base_url_is_codex_backend(self):
        prov = self._save_chatgpt()
        self.assertEqual(prov["base_url"], "https://chatgpt.com/backend-api/codex")
        legacy = config.validate_providers([{
            "name": "legacy-chatgpt",
            "type": "chatgpt_oauth",
            "base_url": "https://api.openai.com/v1",
            "model": "gpt-6.2-sol",
        }])[0]
        self.assertEqual(legacy["base_url"], "https://chatgpt.com/backend-api/codex")
        custom = config.validate_providers([{
            "name": "proxy-chatgpt",
            "type": "chatgpt_oauth",
            "base_url": "http://127.0.0.1:9999/codex",
            "model": "gpt-6.2-sol",
        }])[0]
        self.assertEqual(custom["base_url"], "http://127.0.0.1:9999/codex")
        root = Path(__file__).resolve().parents[1]
        for fname in ("ui.html", "config.py"):
            self.assertNotIn("gpt-4o", (root / fname).read_text(encoding="utf-8"))

    def test_chatgpt_codex_responses_tool_loop(self):
        self._save_chatgpt(base_url=self.codex_url + "/backend-api/codex")
        token = _fake_jwt("acct_jwt_123")
        agent_auth.set_token("chatgpt", token, auth_type="oauth", refresh_token="rt", provider_type="chatgpt_oauth")
        stored = json.loads(config.AGENT_AUTH_FILE.read_text(encoding="utf-8"))
        self.assertEqual(stored["chatgpt"]["account_id"], "acct_jwt_123")

        self.codex.script = [
            [
                {
                    "type": "response.output_item.done",
                    "item": {
                        "type": "function_call",
                        "call_id": "call_status_1",
                        "name": "get_status",
                        "arguments": "{}",
                    },
                },
                {"type": "response.completed", "response": {"model": "gpt-6.2-sol", "output": []}},
            ],
            [
                {"type": "response.output_text.delta", "delta": "All "},
                {"type": "response.output_text.delta", "delta": "workers idle."},
                {"type": "response.completed", "response": {"model": "gpt-6.2-sol", "usage": {"output_tokens": 4}}},
            ],
        ]
        sid = self.client.post("/api/agent/sessions", headers=self.headers, json={
            "provider": "chatgpt",
            "autonomy_mode": "auto",
        }).get_json()["session"]["id"]
        r = self.client.post(f"/api/agent/sessions/{sid}/message", headers=self.headers, json={"content": "How is training?"})
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        sess = _wait_session_not_running(self.client, self.headers, sid)
        self.assertEqual(sess["status"], "idle", sess)
        self.assertEqual(len(self.codex.responses), 2)
        first = self.codex.responses[0]
        hdrs = {k.lower(): v for k, v in first["headers"].items()}
        self.assertEqual(hdrs.get("authorization"), f"Bearer {token}")
        self.assertEqual(hdrs.get("chatgpt-account-id"), "acct_jwt_123")
        self.assertEqual(hdrs.get("originator"), "codex_cli_rs")
        self.assertIs(first["body"]["store"], False)
        self.assertIs(first["body"]["stream"], True)
        self.assertEqual(first["body"]["model"], "gpt-6.2-sol")
        self.assertTrue(any(t.get("type") == "function" and t.get("name") == "get_status" for t in first["body"].get("tools", [])))
        second_input = self.codex.responses[1]["body"]["input"]
        self.assertTrue(any(i.get("type") == "function_call" and i.get("call_id") == "call_status_1" for i in second_input))
        self.assertTrue(any(i.get("type") == "function_call_output" and i.get("call_id") == "call_status_1" for i in second_input))
        self.assertIn("workers idle", sess["messages"][-1]["content"])

    def test_codex_models_discovery(self):
        self._save_chatgpt(base_url=self.codex_url + "/backend-api/codex")
        agent_auth.set_token("chatgpt", _fake_jwt("acct_models"), auth_type="oauth", provider_type="chatgpt_oauth")
        r = self.client.get("/api/agent/providers/chatgpt/models", headers=self.headers)
        self.assertEqual(r.status_code, 200)
        data = r.get_json()
        self.assertTrue(data["ok"], data)
        self.assertIn("gpt-6.2-sol", data["models"])
        self.assertIn("gpt-6.3-astra", data["models"])
        self.assertIn("client_version=0.101.0", self.codex.models_calls[0]["path"])
        hdrs = {k.lower(): v for k, v in self.codex.models_calls[0]["headers"].items()}
        self.assertEqual(hdrs.get("originator"), "codex_cli_rs")
        self.assertEqual(hdrs.get("chatgpt-account-id"), "acct_models")

    def test_oauth_refresh_when_expired(self):
        self._save_chatgpt(base_url=self.codex_url + "/backend-api/codex")
        agent_auth.set_token(
            "chatgpt",
            _fake_jwt("acct_old"),
            auth_type="oauth",
            refresh_token="refresh_original",
            expires_at=time.time() - 5,
            provider_type="chatgpt_oauth",
        )
        with mock.patch.dict(os.environ, {"TENSORNETS_OPENAI_OAUTH_TOKEN_URL": self.codex_url + "/oauth/token"}):
            secret, auth_type = agent_auth.resolve_credentials({
                "name": "chatgpt",
                "type": "chatgpt_oauth",
                "auth_mode": "oauth",
            })
        self.assertEqual(auth_type, "oauth")
        self.assertEqual(agent_auth.extract_chatgpt_account_id(secret), "acct_refreshed_42")
        self.assertTrue(self.codex.refresh_calls)
        self.assertIn("grant_type=refresh_token", self.codex.refresh_calls[0])
        stored = json.loads(config.AGENT_AUTH_FILE.read_text(encoding="utf-8"))["chatgpt"]
        self.assertEqual(stored["refresh_token"], "refresh_rotated")
        self.assertEqual(stored["account_id"], "acct_refreshed_42")
        status = agent_auth.public_status("chatgpt")
        self.assertTrue(status["authenticated"])
        self.assertTrue(status["has_refresh_token"])
        self.assertTrue(status["account_id_present"])
        self.assertNotIn(secret, json.dumps(status))

    def test_loopback_callback_completes_sign_in(self):
        self._save_chatgpt()
        # Pick an ephemeral port for the temporary callback listener.
        import socket
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()
        env = {
            "TENSORNETS_OPENAI_OAUTH_CALLBACK_PORT": str(port),
            "TENSORNETS_OPENAI_OAUTH_REDIRECT_URI": f"http://localhost:{port}/auth/callback",
            "TENSORNETS_OPENAI_OAUTH_TOKEN_URL": self.codex_url + "/oauth/token",
        }
        with mock.patch.dict(os.environ, env):
            r = self.client.post("/api/agent/auth/chatgpt/start", headers=self.headers, json={})
            self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
            start = r.get_json()
            self.assertTrue(start["callback_listening"], start)
            self.assertIn("id_token_add_organizations=true", start["auth_url"])
            self.assertIn("codex_cli_simplified_flow=true", start["auth_url"])
            self.assertIn("originator=codex_cli_rs", start["auth_url"])
            self.assertIn(f"redirect_uri=http%3A%2F%2Flocalhost%3A{port}%2Fauth%2Fcallback", start["auth_url"])
            import urllib.request
            cb = f"http://127.0.0.1:{port}/auth/callback?code=loop_code&state={start['state']}"
            with urllib.request.urlopen(cb, timeout=5) as resp:
                page = resp.read().decode("utf-8")
            self.assertIn("Signed in to TensorNets", page)
            deadline = time.time() + 3
            status = {}
            while time.time() < deadline:
                status = self.client.get("/api/agent/auth/chatgpt/status", headers=self.headers).get_json()["auth"]
                if status.get("authenticated"):
                    break
                time.sleep(0.05)
            self.assertTrue(status.get("authenticated"), status)
            self.assertTrue(status.get("callback_completed"), status)
            self.assertFalse(status.get("callback_listening"))
            blob = json.dumps(status)
            self.assertNotIn("oauth_secret_access_tok", blob)

    def test_import_codex_auth_endpoint(self):
        self._save_chatgpt()
        codex_file = Path(self.tmp.name) / "codex-auth.json"
        token = _fake_jwt("acct_from_file")
        codex_file.write_text(json.dumps({
            "tokens": {
                "access_token": token,
                "refresh_token": "codex_refresh",
                "account_id": "acct_from_file",
            }
        }), encoding="utf-8")
        with mock.patch.dict(os.environ, {"TENSORNETS_CODEX_AUTH_FILE": str(codex_file)}):
            r = self.client.post("/api/agent/auth/chatgpt/import-codex", headers=self.headers, json={})
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        auth = r.get_json()["auth"]
        self.assertTrue(auth["authenticated"])
        self.assertTrue(auth["account_id_present"])
        self.assertTrue(auth["has_refresh_token"])
        self.assertNotIn(token, json.dumps(auth))
        stored = json.loads(config.AGENT_AUTH_FILE.read_text(encoding="utf-8"))["chatgpt"]
        self.assertEqual(stored["account_id"], "acct_from_file")
        self.assertEqual(stat.S_IMODE(config.AGENT_AUTH_FILE.stat().st_mode), 0o600)


if __name__ == "__main__":
    unittest.main()
