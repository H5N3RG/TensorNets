"""Phase 7 tests: Built-in Agent Harness, secure auth store, OAuth PKCE flows,
OpenAI-compatible & Anthropic clients, Ask/Auto approval loop, /api/agent/* routes, and CLI."""
import builtins
import io
import json
import os
import stat
import symtable
import sys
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
import server_agent
import server_state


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
        self._orig_run = server_state.RUN
        server_state.RUN = Path(self.tmp.name) / "run"
        server_state.RUN.mkdir(parents=True, exist_ok=True)

        self._orig_settings = {k: v for k, v in server_state.settings.items()}
        fresh = config.defaults()
        config.save(fresh)
        with server_state.lock:
            server_state.settings.clear()
            server_state.settings.update(fresh)
            server_state.jobs.clear()
            server_state.active.clear()
            server_state.merge_running = False

        self.mock_state = _MockLLMState()
        self.mock_srv, self.mock_url = _start_mock_server(self.mock_state)
        self.client = server.app.test_client()
        self.headers = {"X-Token": server_state.TOKEN}

    def tearDown(self):
        self.mock_srv.shutdown()
        self.mock_srv.server_close()
        with server_state.lock:
            server_state.settings.clear()
            server_state.settings.update(self._orig_settings)
        config.STATE = self._orig_state
        config.CONFIG = self._orig_config
        config.CONFIG_V1_BAK = self._orig_bak
        config.PRESETS_DIR = self._orig_presets
        config.TOKEN_FILE = self._orig_token
        config.BROKER_TOKEN_FILE = self._orig_broker_token
        config.AGENT_AUTH_FILE = self._orig_agent_auth
        server_state.RUN = self._orig_run
        self.tmp.cleanup()

    def test_config_agent_and_providers_roundtrip_and_secret_rejection(self):
        cfg = config.load()
        self.assertEqual(cfg["agent"]["autonomy_mode"], "ask")
        self.assertEqual(cfg["agent"]["max_steps"], 20)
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

        # chatgpt_oauth defaults to official OpenAI Responses API base_url and supports optional client_id
        cfg = config.add_provider(cfg, {
            "name": "chatgpt",
            "type": "chatgpt_oauth",
            "model": "gpt-6.2-sol",
            "client_id": "oaiapp_custom_cfg",
        })
        cfg = config.add_provider(cfg, {
            "name": "anthropic-api",
            "type": "anthropic",
            "model": "claude-sonnet-5-6",
            "api_key_env": "ANTHROPIC_API_KEY",
        })
        config.save(cfg)
        reloaded = config.load()
        self.assertEqual(len(reloaded["providers"]), 3)
        self.assertEqual(reloaded["providers"][1]["auth_mode"], "oauth")
        self.assertEqual(reloaded["providers"][1]["base_url"], "https://api.openai.com/v1")
        self.assertEqual(reloaded["providers"][1]["client_id"], "oaiapp_custom_cfg")
        self.assertEqual(reloaded["providers"][2]["base_url"], "https://api.anthropic.com")

        # Removed claude_oauth type must be rejected on new validation/add
        with self.assertRaises(ValueError):
            config.validate_providers([{"name": "old", "type": "claude_oauth", "model": "claude-sonnet-5-6"}])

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

    def test_secure_auth_store_permissions_and_no_leakage(self):
        # Register stored_token OpenAI-compatible provider via API
        r = self.client.post("/api/agent/providers", headers=self.headers, json={
            "name": "my-custom",
            "type": "openai_compatible",
            "auth_mode": "stored_token",
            "base_url": f"{self.mock_url}/v1",
            "model": "mock-gpt-4o",
        })
        self.assertEqual(r.status_code, 200)

        secret_tok = "stored_secret_tok_987654321"
        r_done = self.client.post("/api/agent/auth/my-custom/complete", headers=self.headers, json={"token": secret_tok})
        self.assertEqual(r_done.status_code, 200)
        done_data = r_done.get_json()
        self.assertTrue(done_data["auth"]["authenticated"])
        self.assertEqual(done_data["auth"]["auth_type"], "stored_token")

        # Verify 0o600 permissions on agent_auth.json
        auth_path = config.AGENT_AUTH_FILE
        self.assertTrue(auth_path.exists())
        mode = stat.S_IMODE(auth_path.stat().st_mode)
        self.assertEqual(mode, 0o600)

        # Verify config.json never contains the raw secret
        cfg_text = config.CONFIG.read_text(encoding="utf-8")
        self.assertNotIn(secret_tok, cfg_text)

        # Verify API responses never leak the raw secret
        for path in ("/api/agent/config", "/api/agent/providers"):
            resp_txt = self.client.get(path, headers=self.headers).get_data(as_text=True)
            self.assertNotIn(secret_tok, resp_txt)

        # Sign out removes token
        r_del = self.client.delete("/api/agent/auth/my-custom", headers=self.headers)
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
                            "function": {"name": "tns", "arguments": json.dumps({"command": "tns status"})},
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
        self.assertEqual(assistant_msgs[0]["tool_calls"][0]["name"], "tns")
        self.assertEqual(assistant_msgs[0]["tool_calls"][0]["command"], "tns status")
        self.assertEqual(assistant_msgs[0]["tool_calls"][0]["mode"], "read")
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
                            "function": {"name": "tns", "arguments": json.dumps({"command": "tns config set --preset laptop-cpu"})},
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
        self.assertEqual(paused["pending_approval"]["tool"], "tns")
        self.assertEqual(paused["pending_approval"]["command"], "tns config set --preset laptop-cpu")
        self.assertEqual(paused["pending_approval"]["mode"], "write")
        self.assertEqual(server_state.settings["training"]["preset"], "default")

        # Deny
        self.client.post(f"/api/agent/sessions/{sid}/approve", headers=self.headers, json={"approve": False})
        after_deny = _wait_session_not_running(self.client, self.headers, sid)
        self.assertEqual(after_deny["status"], "idle")
        self.assertEqual(server_state.settings["training"]["preset"], "default")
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
                            "function": {"name": "tns", "arguments": json.dumps({"command": "tns config set --preset laptop-cpu"})},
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
        self.assertEqual(server_state.settings["training"]["preset"], "laptop-cpu")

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
                            "function": {"name": "tns", "arguments": json.dumps({"command": "tns config set --preset modern-tiny"})},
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
        self.assertEqual(server_state.settings["training"]["preset"], "modern-tiny")

    def test_anthropic_api_key_tool_calling_and_headers(self):
        # Anthropic provider via API key env var -> must send x-api-key and anthropic-version
        self.client.post("/api/agent/providers", headers=self.headers, json={
            "name": "mock-anthropic",
            "type": "anthropic",
            "auth_mode": "api_key_env",
            "api_key_env": "TEST_ANTHROPIC_KEY",
            "base_url": self.mock_url,
            "model": "mock-claude-sonnet",
        })

        self.mock_state.anthropic_script = [
            {
                "id": "msg_1",
                "model": "mock-claude-sonnet",
                "content": [
                    {"type": "text", "text": "Checking presets..."},
                    {"type": "tool_use", "id": "toolu_1", "name": "tns", "input": {"command": "tns presets"}},
                ],
            },
            {
                "id": "msg_2",
                "model": "mock-claude-sonnet",
                "content": [
                    {"type": "text", "text": "Found presets including modern-200m."},
                ],
            },
        ]
        with mock.patch.dict(os.environ, {"TEST_ANTHROPIC_KEY": "sk-ant-api03-test-key-123456"}):
            sid = self.client.post("/api/agent/sessions", headers=self.headers, json={"provider": "mock-anthropic"}).get_json()["session"]["id"]
            self.client.post(f"/api/agent/sessions/{sid}/message", headers=self.headers, json={"content": "What presets exist?"})
            sess = _wait_session_not_running(self.client, self.headers, sid)
        self.assertEqual(sess["status"], "idle")
        self.assertEqual(len(self.mock_state.anthropic_calls), 2)
        hdrs = {k.lower(): v for k, v in self.mock_state.anthropic_calls[0]["headers"].items()}
        self.assertEqual(hdrs.get("x-api-key"), "sk-ant-api03-test-key-123456")
        self.assertEqual(hdrs.get("anthropic-version"), "2023-06-01")
        self.assertNotIn("anthropic-beta", hdrs)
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

        # Tools endpoint exposes unified tns tool + command registry with read/write classification
        r_tools = self.client.get("/api/agent/tools", headers=self.headers)
        self.assertEqual(r_tools.status_code, 200)
        tools_payload = r_tools.get_json()
        tools_list = tools_payload["tools"]
        self.assertEqual([t["name"] for t in tools_list], ["tns"])
        cmd_modes = {c["id"]: c["mode"] for c in tools_payload["commands"]}
        self.assertEqual(cmd_modes["status"], "read")
        self.assertEqual(cmd_modes["start"], "write")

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


    def test_agent_config_get_returns_json_with_mcp_command(self):
        """Regression: server_agent.py lost `import sys` (and core/dataset) in the refactoring,
        so GET /api/agent/config raised NameError and returned an HTML 500 page."""
        r = self.client.get("/api/agent/config", headers=self.headers)
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True)[:300])
        self.assertEqual(r.mimetype, "application/json")
        data = json.loads(r.get_data(as_text=True))
        self.assertIn("agent", data)
        self.assertIn("providers", data)
        self.assertIsInstance(data["providers"], list)
        self.assertEqual(data["mcp_command"]["command"], sys.executable)

        # The other two dropped imports: core (parameter count) and dataset (shard manifest).
        cfg = server_agent._agent_tool_get_training_config({})
        self.assertNotIn("params_warning", cfg)
        self.assertIsInstance(cfg["params"], dict)
        self.assertGreater(cfg["params"]["total"], 0)

        shards = Path(self.tmp.name) / "shards"
        shards.mkdir()
        (shards / "manifest.json").write_text("{}", encoding="utf-8")
        training = json.loads(json.dumps(server_state.settings["training"]))
        training.setdefault("corpus", {})["shards_dir"] = str(shards)
        status = server_agent._corpus_status(training)
        self.assertEqual(status["kind"], "shards")
        self.assertTrue(status["ready"])


# Names that the interpreter injects into every module's globals.
_IMPLICIT_MODULE_GLOBALS = frozenset({
    "__name__", "__doc__", "__package__", "__loader__", "__spec__", "__file__",
    "__cached__", "__builtins__", "__annotations__", "__dict__", "__path__",
})


def _undefined_global_names(source, filename):
    """Return sorted (name, scope) pairs that are read as globals but never bound in the module.

    Uses symtable so nested scopes (functions, classes, comprehensions, if/try blocks) are
    resolved exactly as CPython does it.
    """
    top = symtable.symtable(source, filename, "exec")
    module_names = set(top.get_identifiers())
    missing = set()

    def walk(table):
        for sym in table.get_symbols():
            if not (sym.is_referenced() and sym.is_global()):
                continue
            if sym.is_assigned() or sym.is_imported():
                continue
            name = sym.get_name()
            if name in module_names or name in _IMPLICIT_MODULE_GLOBALS or hasattr(builtins, name):
                continue
            missing.add((name, table.get_name()))
        for child in table.get_children():
            walk(child)

    walk(top)
    return sorted(missing)


class ServerModuleStaticAnalysisTests(unittest.TestCase):
    def test_checker_detects_missing_imports_in_nested_scopes(self):
        src = "\n".join([
            "import os",
            "CONST = 1",
            "def f(x):",
            "    if x:",
            "        try:",
            "            return sys.executable",
            "        except Exception:",
            "            pass",
            "    return [core.y for _ in range(2)] + [os.sep, CONST, len(x), __file__]",
            "class C:",
            "    def m(self):",
            "        return dataset.MANIFEST_NAME",
            "",
        ])
        found = {name for name, _ in _undefined_global_names(src, "<snippet>")}
        self.assertEqual(found, {"sys", "core", "dataset"})

    def test_server_modules_have_no_undefined_global_names(self):
        repo_root = Path(__file__).resolve().parent.parent
        files = sorted(repo_root.glob("server*.py"))
        names = {f.name for f in files}
        self.assertIn("server.py", names)
        self.assertIn("server_agent.py", names)
        problems = {}
        for f in files:
            source = f.read_text(encoding="utf-8")
            self.assertNotIn("import *", source, f"{f.name} uses a star import; static check would be unreliable")
            missing = _undefined_global_names(source, f.name)
            if missing:
                problems[f.name] = missing
        self.assertEqual(problems, {}, f"Undefined global names (missing imports?): {problems}")


import base64 as _base64
import hashlib as _hashlib
import urllib.parse as _urlparse
import urllib.request as _urlrequest

# Throwaway 1024-bit RSA keypair used solely for local unit-test RS256 JWKS verification.
_TEST_RSA_N = 0xb4b1ae645c5ee9e09a4203f7644f9808d2d5c15f49b33cde5d9acf5c3cf47449844b61db29287e4ab1c77a2ab0ce339f613fb8f41c304fda2471216df3c23e871f6b94a75e1acdf46efa8a12fc65c1cdbde938eaadea3a327ad96601a5e91285c6b14ef2ed5b3cb77816e2ff4d50cb5abb261cf21eb69297ee6c8304c95d5f69
_TEST_RSA_E = 65537
_TEST_RSA_D = 0x693379a11cd675bc3a936cd3c0274710fc0f4f8236da8ff9b6edc704a0c8825bbb165866ccd3b293b265bd0ed5d977dcb735ee6cd16c9f51161e77a41863631b35a664af8db713f56761f81b11984976b02ea3b45abc900c76552bebe52cbefff357ea4b5387074afa54595e6ec5b1268a8fa928208238b8fab6a0398104e9f1
_TEST_RSA_KID = "siwc-test-kid-1"
_RS256_DER_PREFIX = bytes.fromhex("3031300d060960864801650304020105000420")


def _b64url(data: bytes) -> str:
    return _base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _int_to_b64url(val: int) -> str:
    length = (val.bit_length() + 7) // 8
    return _b64url(val.to_bytes(length, "big"))


def _sign_rs256_jwt(payload: dict, kid: str = _TEST_RSA_KID) -> str:
    header = {"alg": "RS256", "typ": "JWT", "kid": kid}
    h_b64 = _b64url(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    p_b64 = _b64url(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{h_b64}.{p_b64}".encode("ascii")
    k = (_TEST_RSA_N.bit_length() + 7) // 8
    digest_info = _RS256_DER_PREFIX + _hashlib.sha256(signing_input).digest()
    ps = b"\xff" * (k - len(digest_info) - 3)
    em = b"\x00\x01" + ps + b"\x00" + digest_info
    sig_int = pow(int.from_bytes(em, "big"), _TEST_RSA_D, _TEST_RSA_N)
    sig_b64 = _b64url(sig_int.to_bytes(k, "big"))
    return f"{h_b64}.{p_b64}.{sig_b64}"


def _test_jwks() -> dict:
    return {
        "keys": [{
            "kty": "RSA",
            "use": "sig",
            "alg": "RS256",
            "kid": _TEST_RSA_KID,
            "n": _int_to_b64url(_TEST_RSA_N),
            "e": _int_to_b64url(_TEST_RSA_E),
        }]
    }


class _SIWCMockState:
    def __init__(self):
        self.token_requests = []
        self.responses_requests = []
        self.models_requests = []
        self.next_scopes = agent_auth.SIWC_SCOPES
        self.next_nonce = ""
        self.next_sub = "user_siwc_sub_1"
        self.next_email = "alice@example.com"
        self.next_refresh_error = None
        self.responses_script = []


def _start_siwc_mock(state: _SIWCMockState):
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
            if path == "/.well-known/jwks.json":
                self._send(200, _test_jwks())
                return
            if path.endswith("/models"):
                state.models_requests.append({"path": self.path, "headers": dict(self.headers)})
                self._send(200, {
                    "models": [
                        {"slug": "gpt-6.2-sol", "display_name": "GPT-6.2 Sol", "visibility": "list"},
                        {"slug": "gpt-6.3-astra", "display_name": "GPT-6.3 Astra", "visibility": "list"},
                        {"slug": "internal-hidden", "display_name": "Hidden", "visibility": "hide"},
                    ]
                })
                return
            self._send(404, {"error": "not found"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8", errors="replace")
            if self.path == "/api/accounts/oauth/token":
                form = {k: v[0] for k, v in _urlparse.parse_qs(raw, keep_blank_values=True).items()}
                state.token_requests.append(form)
                grant_type = form.get("grant_type")
                cid = form.get("client_id", "")
                if grant_type == "refresh_token" and state.next_refresh_error:
                    err = state.next_refresh_error
                    state.next_refresh_error = None
                    self._send(400, {"error": err})
                    return
                if grant_type == "authorization_code":
                    id_tok = _sign_rs256_jwt({
                        "iss": "https://auth.openai.com",
                        "aud": cid,
                        "sub": state.next_sub,
                        "email": state.next_email,
                        "nonce": state.next_nonce,
                        "exp": int(time.time()) + 3600,
                    })
                    self._send(200, {
                        "access_token": f"siwc_access_{len(state.token_requests)}",
                        "refresh_token": f"siwc_refresh_{len(state.token_requests)}",
                        "id_token": id_tok,
                        "token_type": "Bearer",
                        "expires_in": 3600,
                        "scope": state.next_scopes,
                    })
                    return
                if grant_type == "refresh_token":
                    self._send(200, {
                        "access_token": f"siwc_access_refreshed_{len(state.token_requests)}",
                        "refresh_token": f"siwc_refresh_rotated_{len(state.token_requests)}",
                        "token_type": "Bearer",
                        "expires_in": 3600,
                        "scope": state.next_scopes,
                    })
                    return
                self._send(400, {"error": "unsupported_grant_type"})
                return

            body = json.loads(raw) if raw.strip() else {}
            if self.path.endswith("/responses"):
                state.responses_requests.append({"headers": dict(self.headers), "body": body})
                if body.get("store") is not False or body.get("stream") is not True:
                    self._send(400, {"error": {"message": "store=false and stream=true are required"}})
                    return
                if state.responses_script:
                    events = state.responses_script.pop(0)
                else:
                    events = [
                        {"type": "response.output_text.delta", "delta": "SIWC OK"},
                        {
                            "type": "response.completed",
                            "response": {
                                "model": body.get("model"),
                                "usage": {"input_tokens": 5, "output_tokens": 2},
                            },
                        },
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


class TestOpenAISIWCSignIn(unittest.TestCase):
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
        self._orig_run = server_state.RUN
        server_state.RUN = Path(self.tmp.name) / "run"
        server_state.RUN.mkdir(parents=True, exist_ok=True)

        self._orig_settings = {k: v for k, v in server_state.settings.items()}
        config.save(config.defaults())
        with server_state.lock:
            server_state.settings.clear()
            server_state.settings.update(config.load())

        self.siwc_state = _SIWCMockState()
        self.siwc_srv, self.siwc_url = _start_siwc_mock(self.siwc_state)
        self._orig_srv_token = server_state.TOKEN
        server_state.TOKEN = config.token()
        self.client = server.app.test_client()
        self.headers = {"X-Token": server_state.TOKEN}
        agent_auth._JWKS_CACHE.clear()

    def tearDown(self):
        agent_auth.stop_callback_listener()
        self.siwc_srv.shutdown()
        self.siwc_srv.server_close()
        server_state.TOKEN = self._orig_srv_token
        with server_state.lock:
            server_state.settings.clear()
            server_state.settings.update(self._orig_settings)
        config.STATE = self._orig_state
        config.CONFIG = self._orig_config
        config.CONFIG_V1_BAK = self._orig_bak
        config.PRESETS_DIR = self._orig_presets
        config.TOKEN_FILE = self._orig_token
        config.BROKER_TOKEN_FILE = self._orig_broker_token
        config.AGENT_AUTH_FILE = self._orig_agent_auth
        server_state.RUN = self._orig_run
        self.tmp.cleanup()

    def _siwc_env(self):
        return {
            "TENSORNETS_OPENAI_OAUTH_TOKEN_URL": f"{self.siwc_url}/api/accounts/oauth/token",
            "TENSORNETS_OPENAI_OAUTH_JWKS_URL": f"{self.siwc_url}/.well-known/jwks.json",
            "TENSORNETS_OPENAI_OAUTH_ISSUER": "https://auth.openai.com",
        }

    def _save_chatgpt(self, base_url=None, client_id=""):
        payload = {
            "name": "chatgpt",
            "type": "chatgpt_oauth",
            "auth_mode": "oauth",
            "model": "gpt-6.2-sol",
            "client_id": client_id,
        }
        if base_url is not None:
            payload["base_url"] = base_url
        r = self.client.post("/api/agent/providers", headers=self.headers, json=payload)
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        return r.get_json()["provider"]

    def test_claude_oauth_startup_migration_disables_deletes_token_and_logs(self):
        # Seed a legacy config.json with a claude_oauth provider and a stored token
        agent_auth.set_token("old-claude", "legacy-claude-secret-token", auth_type="oauth")
        self.assertIn("old-claude", json.loads(config.AGENT_AUTH_FILE.read_text(encoding="utf-8")))

        raw_cfg = config.defaults()
        raw_cfg["providers"] = [
            {
                "name": "old-claude",
                "type": "claude_oauth",
                "auth_mode": "oauth",
                "base_url": "https://api.anthropic.com",
                "model": "claude-sonnet-5-6",
                "enabled": True,
            },
            {
                "name": "old-chatgpt",
                "type": "chatgpt_oauth",
                "auth_mode": "oauth",
                "base_url": "https://chatgpt.com/legacy-path",
                "model": "gpt-6.2-sol",
                "enabled": True,
            },
        ]
        config.CONFIG.write_text(json.dumps(raw_cfg), encoding="utf-8")

        with self.assertLogs("tensornets.config", level="WARNING") as cm:
            loaded = config.load()

        # Must not crash; claude_oauth converted & disabled, token deleted, warning logged
        self.assertTrue(any("claude_oauth" in msg for msg in cm.output))
        by_name = {p["name"]: p for p in loaded["providers"]}
        self.assertEqual(by_name["old-claude"]["type"], "anthropic")
        self.assertFalse(by_name["old-claude"]["enabled"])
        self.assertEqual(by_name["old-claude"]["auth_mode"], "api_key_env")
        self.assertEqual(by_name["old-claude"]["api_key_env"], "ANTHROPIC_API_KEY")
        self.assertNotIn("old-claude", json.loads(config.AGENT_AUTH_FILE.read_text(encoding="utf-8")))

        # Legacy chatgpt.com base_url migrated cleanly to https://api.openai.com/v1
        self.assertEqual(by_name["old-chatgpt"]["base_url"], "https://api.openai.com/v1")

    def test_siwc_dynamic_registration_loopback_jwks_and_reauthorization(self):
        self._save_chatgpt(base_url=f"{self.siwc_url}/v1")

        with mock.patch.dict(os.environ, self._siwc_env()):
            r_start = self.client.post("/api/agent/auth/chatgpt/start", headers=self.headers, json={})
            self.assertEqual(r_start.status_code, 200, r_start.get_data(as_text=True))
            start = r_start.get_json()
            self.assertTrue(start["supports_oauth"])
            self.assertTrue(start["is_dynamic_registration"])
            self.assertTrue(start["callback_listening"])
            self.assertTrue(start["redirect_uri"].startswith("http://127.0.0.1:"))
            self.assertTrue(start["redirect_uri"].endswith("/auth/callback"))
            self.assertNotIn("localhost", start["redirect_uri"])

            parsed = _urlparse.urlsplit(start["auth_url"])
            self.assertEqual(f"{parsed.scheme}://{parsed.netloc}{parsed.path}", "https://auth.openai.com/api/accounts/authorize")
            qs = {k: v[0] for k, v in _urlparse.parse_qs(parsed.query).items()}
            self.assertEqual(qs["client_id"], "dynamic_agent_client")
            self.assertEqual(qs["agent_name_hint"], "TensorNets")
            self.assertTrue(qs["ext_agent_host_id"].startswith("urn:uuid:"))
            self.assertEqual(qs["response_type"], "code")
            self.assertEqual(qs["resource"], "https://api.openai.com/v1")
            self.assertEqual(qs["redirect_uri"], start["redirect_uri"])
            self.assertEqual(qs["code_challenge_method"], "S256")
            self.assertIn("chatgpt.tokens.use.direct", qs["scope"].split())
            self.assertIn("resource.invoke", qs["scope"].split())
            self.assertIn("offline_access", qs["scope"].split())
            host_id_1 = qs["ext_agent_host_id"]
            self.siwc_state.next_nonce = qs["nonce"]

            # Simulate browser redirect to the 127.0.0.1 loopback callback with issued client_id
            cb_url = (
                f"{start['redirect_uri']}?code=authcode_123"
                f"&state={qs['state']}&client_id=oaiapp_issued_001"
            )
            with _urlrequest.urlopen(cb_url, timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                self.assertIn("Signed in to TensorNets", resp.read().decode("utf-8"))

            # Verify token exchange payload
            self.assertEqual(len(self.siwc_state.token_requests), 1)
            tok_req = self.siwc_state.token_requests[0]
            self.assertEqual(tok_req["grant_type"], "authorization_code")
            self.assertEqual(tok_req["client_id"], "oaiapp_issued_001")
            self.assertEqual(tok_req["redirect_uri"], start["redirect_uri"])
            self.assertEqual(tok_req["resource"], "https://api.openai.com/v1")
            self.assertNotIn("client_secret", tok_req)

            # Verify stored record & 0600 permissions
            self.assertEqual(stat.S_IMODE(config.AGENT_AUTH_FILE.stat().st_mode), 0o600)
            stored = json.loads(config.AGENT_AUTH_FILE.read_text(encoding="utf-8"))["chatgpt"]
            self.assertEqual(stored["client_id"], "oaiapp_issued_001")
            self.assertEqual(stored["ext_agent_host_id"], host_id_1)
            self.assertEqual(stored["subject"], "user_siwc_sub_1")
            self.assertTrue(stored["plan_usage_enabled"])

            # Returning sign-in / reauthorization: reuses issued client_id + host_id, OMITS agent_name_hint, sends id_token_hint
            r_reauth = self.client.post("/api/agent/auth/chatgpt/start", headers=self.headers, json={})
            self.assertEqual(r_reauth.status_code, 200)
            reauth = r_reauth.get_json()
            self.assertFalse(reauth["is_dynamic_registration"])
            rqs = {k: v[0] for k, v in _urlparse.parse_qs(_urlparse.urlsplit(reauth["auth_url"]).query).items()}
            self.assertEqual(rqs["client_id"], "oaiapp_issued_001")
            self.assertEqual(rqs["ext_agent_host_id"], host_id_1)
            self.assertNotIn("agent_name_hint", rqs)
            self.assertIn("id_token_hint", rqs)
            self.assertEqual(rqs.get("login_hint"), "alice@example.com")

    def test_siwc_incomplete_dynamic_registration_and_missing_plan_scope_blocked(self):
        self._save_chatgpt(base_url=f"{self.siwc_url}/v1")
        with mock.patch.dict(os.environ, self._siwc_env()):
            # 1) Initial dynamic registration callback missing issued client_id must fail cleanly
            start = self.client.post("/api/agent/auth/chatgpt/start", headers=self.headers, json={}).get_json()
            cb_missing = f"{start['redirect_uri']}?code=c1&state={start['state']}"
            r_fail = self.client.post("/api/agent/auth/chatgpt/complete", headers=self.headers, json={"callback_url": cb_missing})
            self.assertEqual(r_fail.status_code, 400)
            self.assertIn("issued client_id", r_fail.get_json()["error"])

            # 2) Token response missing chatgpt.tokens.use.direct must record plan_usage_enabled=False and block inference
            start2 = self.client.post("/api/agent/auth/chatgpt/start", headers=self.headers, json={}).get_json()
            qs2 = {k: v[0] for k, v in _urlparse.parse_qs(_urlparse.urlsplit(start2["auth_url"]).query).items()}
            self.siwc_state.next_nonce = qs2["nonce"]
            self.siwc_state.next_scopes = "openid profile email"
            cb_no_plan = f"{start2['redirect_uri']}?code=c2&state={start2['state']}&client_id=oaiapp_no_plan"
            r_no_plan = self.client.post("/api/agent/auth/chatgpt/complete", headers=self.headers, json={"callback_url": cb_no_plan})
            self.assertEqual(r_no_plan.status_code, 400)
            self.assertIn("chatgpt.tokens.use.direct", r_no_plan.get_json()["error"])

            st = self.client.get("/api/agent/auth/chatgpt/status", headers=self.headers).get_json()["auth"]
            self.assertFalse(st["authenticated"])
            self.assertIs(st["plan_usage_enabled"], False)

            prov = server_agent._find_provider("chatgpt")
            with self.assertRaises(RuntimeError) as ctx:
                agent_auth.resolve_credentials(prov)
            self.assertIn("chatgpt.tokens.use.direct", str(ctx.exception))

    def test_siwc_custom_client_id_and_refresh_rotation(self):
        self._save_chatgpt(base_url=f"{self.siwc_url}/v1", client_id="oaiapp_configured_99")
        with mock.patch.dict(os.environ, self._siwc_env()):
            start = self.client.post("/api/agent/auth/chatgpt/start", headers=self.headers, json={}).get_json()
            self.assertFalse(start["is_dynamic_registration"])
            qs = {k: v[0] for k, v in _urlparse.parse_qs(_urlparse.urlsplit(start["auth_url"]).query).items()}
            self.assertEqual(qs["client_id"], "oaiapp_configured_99")
            self.assertNotIn("agent_name_hint", qs)

            # Seed an expired token with issued client_id + rotating refresh token
            agent_auth.set_token(
                "chatgpt",
                "expired_access_tok",
                auth_type="oauth",
                refresh_token="old_refresh_tok",
                expires_at=time.time() - 30,
                client_id="oaiapp_configured_99",
                ext_agent_host_id="urn:uuid:host-1",
                plan_usage_enabled=True,
                scopes=agent_auth.SIWC_SCOPES.split(),
            )
            prov = server_agent._find_provider("chatgpt")
            new_tok, auth_type = agent_auth.resolve_credentials(prov)
            self.assertEqual(auth_type, "oauth")
            self.assertTrue(new_tok.startswith("siwc_access_refreshed_"))
            self.assertEqual(len(self.siwc_state.token_requests), 1)
            ref_req = self.siwc_state.token_requests[0]
            self.assertEqual(ref_req["grant_type"], "refresh_token")
            self.assertEqual(ref_req["client_id"], "oaiapp_configured_99")
            self.assertEqual(ref_req["refresh_token"], "old_refresh_tok")
            self.assertEqual(ref_req["resource"], "https://api.openai.com/v1")
            self.assertNotIn("scope", ref_req)

            stored = json.loads(config.AGENT_AUTH_FILE.read_text(encoding="utf-8"))["chatgpt"]
            self.assertTrue(stored["refresh_token"].startswith("siwc_refresh_rotated_"))

            # Unusable refresh error clears tokens while preserving client_id & host_id
            self.siwc_state.next_refresh_error = "invalid_grant"
            with self.assertRaises(RuntimeError):
                agent_auth.refresh_chatgpt_token("chatgpt")
            stored_after = json.loads(config.AGENT_AUTH_FILE.read_text(encoding="utf-8"))["chatgpt"]
            self.assertEqual(stored_after["access_token"], "")
            self.assertEqual(stored_after["refresh_token"], "")
            self.assertEqual(stored_after["client_id"], "oaiapp_configured_99")
            self.assertEqual(stored_after["ext_agent_host_id"], "urn:uuid:host-1")

    def test_siwc_responses_api_fields_tool_calls_models_and_error_handling(self):
        self._save_chatgpt(base_url=f"{self.siwc_url}/v1")
        agent_auth.set_token(
            "chatgpt",
            "siwc_valid_access_tok",
            auth_type="oauth",
            client_id="oaiapp_issued_001",
            plan_usage_enabled=True,
            scopes=agent_auth.SIWC_SCOPES.split(),
        )

        # Model listing filters visibility=="list"
        r_models = self.client.get("/api/agent/providers/chatgpt/models", headers=self.headers)
        self.assertEqual(r_models.status_code, 200)
        models = r_models.get_json()["models"]
        self.assertEqual(models, ["gpt-6.2-sol", "gpt-6.3-astra"])
        self.assertNotIn("internal-hidden", models)

        # Multi-step tool call via official /v1/responses SSE stream
        self.siwc_state.responses_script = [
            [
                {
                    "type": "response.output_item.done",
                    "item": {
                        "type": "function_call",
                        "call_id": "call_status_1",
                        "name": "tns",
                        "arguments": json.dumps({"command": "tns status"}),
                    },
                },
                {"type": "response.completed", "response": {"model": "gpt-6.2-sol", "usage": {"input_tokens": 12, "output_tokens": 4}}},
            ],
            [
                {"type": "response.output_text.delta", "delta": "Coordinator is healthy."},
                {"type": "response.completed", "response": {"model": "gpt-6.2-sol", "usage": {"input_tokens": 20, "output_tokens": 5}}},
            ],
        ]
        sid = self.client.post("/api/agent/sessions", headers=self.headers, json={"provider": "chatgpt"}).get_json()["session"]["id"]
        self.client.post(f"/api/agent/sessions/{sid}/message", headers=self.headers, json={"content": "Check coordinator status"})
        sess = _wait_session_not_running(self.client, self.headers, sid)
        self.assertEqual(sess["status"], "idle")
        self.assertIn("Coordinator is healthy.", sess["messages"][-1]["content"])
        self.assertEqual(len(self.siwc_state.responses_requests), 2)

        first = self.siwc_state.responses_requests[0]
        body = first["body"]
        self.assertIs(body["store"], False)
        self.assertIs(body["stream"], True)
        self.assertIn("instructions", body)
        self.assertFalse(any(item.get("role") == "system" for item in body["input"]))
        # Must omit all unsupported SIWC preview fields
        for forbidden_field in (
            "temperature", "max_output_tokens", "top_p", "metadata", "user",
            "truncation", "background", "conversation", "max_tool_calls",
            "moderation", "prompt", "safety_identifier", "top_logprobs",
        ):
            self.assertNotIn(forbidden_field, body)

        # Structured response.failed error propagates cleanly without looping
        self.siwc_state.responses_script = [[
            {
                "type": "response.failed",
                "response": {"error": {"code": "subscription_sharing_usage_limit_exceeded", "message": "Five-hour limit reached"}},
            }
        ]]
        prov = server_agent._find_provider("chatgpt")
        with self.assertRaises(RuntimeError) as ctx:
            agent.call_provider(prov, [{"role": "user", "content": "hi"}], [], temperature=0.3, max_tokens=256)
        self.assertIn("subscription_sharing_usage_limit_exceeded", str(ctx.exception))

        # Stream ending without response.completed must raise
        self.siwc_state.responses_script = [[
            {"type": "response.output_text.delta", "delta": "partial only"},
        ]]
        with self.assertRaises(RuntimeError) as ctx2:
            agent.call_provider(prov, [{"role": "user", "content": "hi"}], [], temperature=0.3, max_tokens=256)
        self.assertIn("response.completed", str(ctx2.exception))

    def test_repo_cleanup_invariants(self):
        repo_root = Path(__file__).resolve().parent.parent
        forbidden_everywhere = (
            "app_EMoam" + "EEZ73f0CkXaXp7hrann",
            "9d1c250a-" + "e61b-44d9-88ed-5944d1962f5e",
            "backend-api/" + "codex",
            "codex_cli_" + "rs",
            "import-" + "codex",
            "oauth-2025-" + "04-20",
        )
        claude_oauth_files = set()
        for path in repo_root.rglob("*"):
            if not path.is_file():
                continue
            rel = path.relative_to(repo_root).as_posix()
            if rel.startswith(".git/") or rel.startswith(".tensornets/") or "__pycache__" in rel:
                continue
            if path.suffix not in (".py", ".html", ".md", ".sh", ".json", ".txt", ".yml", ".yaml"):
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            for needle in forbidden_everywhere:
                self.assertNotIn(needle, text, f"Forbidden string {needle!r} found in {rel}")
            if ("claude_" + "oauth") in text:
                claude_oauth_files.add(rel)
        # claude_oauth must appear ONLY in config.py (migration) and this test file
        self.assertEqual(claude_oauth_files, {"config.py", "tests/test_phase7_agent.py"})


if __name__ == "__main__":
    unittest.main()
