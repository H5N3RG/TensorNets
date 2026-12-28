"""Comprehensive tests for the unified in-process `tns` Agent Harness CLI.

Covers:
- Safe shlex + non-exiting argparse parsing and shell injection rejection
- Strict READ vs WRITE command classification (unknown defaults to WRITE / denied)
- Manual-to-registry synchronization (zero drift between COMMAND_REGISTRY and tns help)
- End-to-end execution of tns commands against real server_agent handlers
- Full AgentHarness turn loop with mocked LLM provider (Ask READ auto-run, Ask WRITE approval, Auto WRITE)
- Secret redaction / no token leakage in outputs or errors
"""
import json
import re
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import agent
import agent_tns
import config
import server
import server_agent
import server_state
import server_training


def _wait_session_not_running(client, headers, sid, timeout_s=5.0):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        r = client.get(f"/api/agent/sessions/{sid}", headers=headers)
        sess = r.get_json()["session"]
        if sess["status"] != "running":
            return sess
        time.sleep(0.02)
    raise TimeoutError(f"Agent session {sid} stayed running")


class TestTnsParserAndRegistry(unittest.TestCase):
    def test_rejects_shell_injection_and_metacharacters(self):
        bad_commands = [
            "status; rm -rf /",
            "tns status && tns stop",
            "tns status || tns stop",
            "tns status | cat",
            "tns status `id`",
            "tns logs --source $(whoami)",
            "tns status\ntns stop",
            "tns status > /tmp/pwn",
            "tns status < /etc/passwd",
        ]
        for raw in bad_commands:
            with self.subTest(cmd=raw):
                with self.assertRaises(agent_tns.TnsParseError) as ctx:
                    agent_tns.parse_tns_command(raw)
                self.assertIn("tns help", str(ctx.exception))
                cls = agent_tns.classify_tns_command(raw)
                self.assertFalse(cls["valid"])
                self.assertEqual(cls["mode"], "write")

    def test_allows_special_characters_and_newlines_inside_quotes(self):
        p1 = agent_tns.parse_tns_command('tns infer "a > b"')
        self.assertEqual(p1["command_id"], "infer")
        self.assertEqual(p1["mode"], "read")
        self.assertEqual(p1["args"]["prompt"], "a > b")

        p2 = agent_tns.parse_tns_command('tns infer "line 1\nline 2\nline 3"')
        self.assertEqual(p2["command_id"], "infer")
        self.assertEqual(p2["args"]["prompt"], "line 1\nline 2\nline 3")

        p3 = agent_tns.parse_tns_command("tns infer 'x < y; a | b & c'")
        self.assertEqual(p3["command_id"], "infer")
        self.assertEqual(p3["args"]["prompt"], "x < y; a | b & c")

        p4 = agent_tns.parse_tns_command("""tns config set --json '{"corpus": {"path": "a;b>c|d"}}'""")
        self.assertEqual(p4["command_id"], "config set")
        self.assertEqual(p4["mode"], "write")
        self.assertEqual(p4["args"]["json_patch"], {"corpus": {"path": "a;b>c|d"}})

        # Unquoted operators right after a quoted string must still be rejected
        for chained in (
            'tns infer "a > b"; tns stop',
            'tns infer "a > b" && tns stop',
            'tns infer "a > b" | cat',
            'tns infer "a > b" > /tmp/out',
            'tns infer "a > b"\ntns stop',
        ):
            with self.subTest(chained=chained):
                with self.assertRaises(agent_tns.TnsParseError):
                    agent_tns.parse_tns_command(chained)

    def test_rejects_unknown_commands_malformed_quotes_and_disallowed_flags(self):
        bad_inputs = [
            "",
            "   ",
            "tns",
            "tns nonexistent",
            "tns config drop",
            "tns worker nuke local",
            "tns hf delete foo/bar",
            "tns status --unknown-flag",
            'tns infer "unclosed quote',
            "tns config set",
            "tns config set missing_equals",
            "tns config set --json '{bad json}'",
        ]
        for raw in bad_inputs:
            with self.subTest(cmd=raw):
                with self.assertRaises(agent_tns.TnsParseError) as ctx:
                    agent_tns.parse_tns_command(raw)
                self.assertIn("tns help", str(ctx.exception))
                cls = agent_tns.classify_tns_command(raw)
                self.assertFalse(cls["valid"])
                self.assertEqual(cls["mode"], "write")

    def test_read_vs_write_classification_exact(self):
        read_examples = [
            "tns help",
            "tns help config",
            "status",
            "tns status",
            "tns config get",
            "tns preflight",
            "tns workers",
            "tns worker list",
            "tns runs",
            "tns run list",
            "tns metrics --limit 10",
            "tns logs --level INFO --limit 5",
            "tns logs --category transfer --search wire_receive",
            "tns index",
            "tns presets",
            "tns hf presets",
            "tns hf manifest",
            "tns federation",
            "tns models",
            'tns infer "Hello world"',
            'tns infer "a > b" --model trunk',
            'tns infer "hello" --model tensornets:merged',
            'tns infer "hello" --model expert0',
        ]
        for cmd in read_examples:
            with self.subTest(read_cmd=cmd):
                info = agent_tns.classify_tns_command(cmd)
                self.assertTrue(info["valid"], info)
                self.assertEqual(info["mode"], "read")

        write_examples = [
            "tns start",
            "tns start --preset laptop-cpu",
            "tns stop",
            "tns config set n_layers=6",
            "tns config set --preset laptop-cpu",
            """tns config set --json '{"model": {"n_layers": 6}}'""",
            "tns worker enable local",
            "tns worker enable local --slots all",
            "tns worker disable local",
            "tns worker slots local expert0",
            "tns hf use HuggingFaceFW/fineweb-edu --budget 500000 --mode distributed",
            "tns hf search fineweb",
            'tns infer "Hello world" --model fed:net-alpha:merged',
            'tns infer "Hello world" --model remote-peer/merged',
            'tns infer "Hello world" --model other-coord:trunk',
        ]
        for cmd in write_examples:
            with self.subTest(write_cmd=cmd):
                info = agent_tns.classify_tns_command(cmd)
                self.assertTrue(info["valid"], info)
                self.assertEqual(info["mode"], "write")

    def test_manual_and_registry_stay_in_exact_sync(self):
        manual = agent_tns.build_tns_manual()
        registry_ids = {c["id"] for c in agent_tns.COMMAND_REGISTRY}

        # Every registered command must appear in the generated manual
        for spec in agent_tns.COMMAND_REGISTRY:
            self.assertIn(spec["usage"], manual, f"Missing {spec['id']} in manual")

        # Extract every command line from manual and verify it maps to a registered command
        listed_ids = set()
        for line in manual.splitlines():
            m = re.match(r"^\s+tns\s+([a-z]+(?:\s+[a-z]+)?)", line)
            if not m:
                continue
            cand = m.group(1)
            if cand in agent_tns.COMMAND_BY_ID:
                listed_ids.add(cand)
            else:
                first = cand.split()[0]
                if first in agent_tns.COMMAND_BY_ID:
                    listed_ids.add(first)
                else:
                    self.fail(f"Manual lists unregistered command: {cand!r}")

        self.assertEqual(listed_ids, registry_ids)

        # Every topic works in tns help <topic>
        for topic in agent_tns.TOPICS:
            txt = agent_tns.build_tns_manual(topic)
            self.assertIn(f"topic: {topic}", txt)

        # Every command id works in tns help <cmd> (topics like 'workers'/'runs' show their full topic)
        for cid in registry_ids:
            txt = agent_tns.build_tns_manual(cid)
            if cid in agent_tns.TOPICS:
                self.assertIn(f"topic: {cid}", txt)
            else:
                self.assertIn(f"tns help: {cid}", txt)

    def test_secret_sanitization(self):
        sample = {
            "token": "super-secret-value-12345",
            "nested": {
                "api_key": "sk-proj-abcdefghijkl123456",
                "msg": "Failed with hf_AbCdEfGhIjKlMnOpQrSt and Bearer my-bearer-secret-9999",
                "runtime": "leaked_runtime_token_xyz123",
                "token_budget": 1000000,
                "hf_token_env": "HF_TOKEN",
            },
        }
        cleaned = agent_tns.sanitize_output(sample, extra_secrets=["leaked_runtime_token_xyz123"])
        self.assertEqual(cleaned["token"], "[REDACTED]")
        self.assertEqual(cleaned["nested"]["api_key"], "[REDACTED]")
        self.assertNotIn("hf_AbCdEfGhIjKlMnOpQrSt", cleaned["nested"]["msg"])
        self.assertNotIn("my-bearer-secret-9999", cleaned["nested"]["msg"])
        self.assertNotIn("leaked_runtime_token_xyz123", cleaned["nested"]["runtime"])
        # Safe metadata fields must remain intact
        self.assertEqual(cleaned["nested"]["token_budget"], 1000000)
        self.assertEqual(cleaned["nested"]["hf_token_env"], "HF_TOKEN")


class TestTnsEndToEndAndHarnessLoop(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self._orig = {
            "STATE": config.STATE,
            "CONFIG": config.CONFIG,
            "CONFIG_V1_BAK": config.CONFIG_V1_BAK,
            "PRESETS_DIR": config.PRESETS_DIR,
            "TOKEN_FILE": config.TOKEN_FILE,
            "BROKER_TOKEN_FILE": config.BROKER_TOKEN_FILE,
            "AGENT_AUTH_FILE": config.AGENT_AUTH_FILE,
            "RUN": server_state.RUN,
            "active_run_id": server_state.active_run_id,
            "settings": json.loads(json.dumps(server_state.settings)),
        }
        self.state_dir = root / "state"
        self.state_dir.mkdir()
        config.STATE = self.state_dir
        config.CONFIG = self.state_dir / "config.json"
        config.CONFIG_V1_BAK = self.state_dir / "config.v1.bak"
        config.PRESETS_DIR = self.state_dir / "presets"
        config.TOKEN_FILE = self.state_dir / "token"
        config.BROKER_TOKEN_FILE = self.state_dir / "broker_token"
        config.AGENT_AUTH_FILE = self.state_dir / "agent_auth.json"
        server_state.RUN = root / "run"
        server_state.RUN.mkdir()
        fresh = config.defaults()
        server_state.settings.clear()
        server_state.settings.update(fresh)
        server_state.active_run_id = None
        with server_state.lock:
            server_state.curves.clear()
            server_state.jobs.clear()
            server_state.active.clear()
            server_state.nodes.clear()
        self.client = server.app.test_client()
        self.headers = {"X-Token": server_state.TOKEN}
        self.local = "cli-testbox (lokal)"
        self._orig_local = server_state.local_worker_name
        server_state.local_worker_name = self.local
        with server_state.lock:
            server_state.settings["workers"] = {self.local: {"slot": None, "enabled": False}}
            server_state.nodes[self.local] = {"device": "cpu", "seen": time.time(), "protocol": 3, "local_worker": True}
            server_state.settings["roles"]["worker"] = True
            server_state.settings["roles"]["worker_target"] = "local"
            server_state.settings["roles"]["coordinator"] = True

    def tearDown(self):
        server_state.local_worker_name = self._orig_local
        server_state.RUN = self._orig["RUN"]
        server_state.active_run_id = self._orig["active_run_id"]
        with server_state.lock:
            server_state.settings.clear()
            server_state.settings.update(self._orig["settings"])
            server_state.curves.clear()
            server_state.jobs.clear()
            server_state.active.clear()
            server_state.nodes.clear()
        for k in ("STATE", "CONFIG", "CONFIG_V1_BAK", "PRESETS_DIR", "TOKEN_FILE", "BROKER_TOKEN_FILE", "AGENT_AUTH_FILE"):
            setattr(config, k, self._orig[k])
        self.tmp.cleanup()

    def _run_tns(self, command):
        return server_agent._agent_tool_tns({"command": command})

    def test_end_to_end_commands_against_real_server_handlers(self):
        # help, status, config get, presets, workers, runs, index, hf presets, hf manifest
        h = self._run_tns("tns help")
        self.assertIn("=== TensorNets `tns` CLI Manual ===", h["manual"])
        self.assertLess(len(json.dumps(h)), agent.MAX_TOOL_RESULT_CHARS)
        scoped = self._run_tns("tns help arch")
        self.assertTrue(scoped["commands"])
        self.assertTrue(all(c["topic"] == "arch" for c in scoped["commands"]))

        st = self._run_tns("tns status")
        self.assertIn("preset", st)

        cfg = self._run_tns("tns config get")
        self.assertIn("training", cfg)
        self.assertIn("params", cfg)

        presets = self._run_tns("tns presets")
        self.assertTrue(any(p["name"] == "laptop-cpu" for p in presets["presets"]))

        workers = self._run_tns("tns workers")
        self.assertIn("workers", workers)
        self.assertEqual(workers["workers"], self._run_tns("tns worker list")["workers"])

        # Worker enable / slots / disable
        en = self._run_tns("tns worker enable local --slots expert0")
        self.assertTrue(en["enabled"])
        self.assertEqual(en["slot_name"], "expert0")

        sl = self._run_tns("tns worker slots local expert1")
        self.assertEqual(sl["slot_name"], "expert1")

        dis = self._run_tns("tns worker disable local")
        self.assertFalse(dis["enabled"])
        reenabled = self._run_tns("tns worker set local --enabled --slots expert0")
        self.assertTrue(reenabled["enabled"])
        self.assertEqual(reenabled["slot_name"], "expert0")
        disabled = self._run_tns("tns worker set local --disabled")
        self.assertFalse(disabled["enabled"])


        # Config set: shorthand key, preset, and json
        self._run_tns("tns config set n_layers=6 d_model=128")
        self.assertEqual(server_state.settings["training"]["model"]["n_layers"], 6)
        self.assertEqual(server_state.settings["training"]["model"]["d_model"], 128)

        self._run_tns("tns config set --preset laptop-cpu")
        self.assertEqual(server_state.settings["training"]["preset"], "laptop-cpu")

        self._run_tns("""tns config set --json '{"model": {"n_layers": 3}}'""")
        self.assertEqual(server_state.settings["training"]["model"]["n_layers"], 3)

        # Broker index (unconfigured state cleanly returned, never leaks tokens/IPs)
        idx = self._run_tns("tns index")
        self.assertIn("state", idx)
        raw_idx = json.dumps(idx)
        self.assertNotIn(server_state.TOKEN, raw_idx)

        # HF presets, manifest, and hf use (including raw token rejection)
        hfp = self._run_tns("tns hf presets")
        self.assertGreater(len(hfp["presets"]), 0)
        self.assertIn("token_budget_recommendation", hfp)

        with self.assertRaises(ValueError):
            self._run_tns("tns hf use HuggingFaceFW/fineweb-edu --token-env hf_rawSecretToken123456")

        hfu = self._run_tns("tns hf use HuggingFaceFW/fineweb-edu --budget 500000 --mode distributed")
        self.assertEqual(hfu["data_provider"], "huggingface")
        self.assertEqual(server_state.settings["training"]["data_provider"], "huggingface")

        hfm = self._run_tns("tns hf manifest --shard-index 0 --shard-count 2")
        self.assertIn("manifest", hfm)
        self.assertEqual(hfm["manifest"]["shard_count"], 2)

        # Preflight, runs, metrics, logs
        self._run_tns("tns worker enable local --slots all")
        pre = self._run_tns("tns preflight")
        self.assertTrue(pre["ready"], pre)

        # Start & Stop training via tns
        started = self._run_tns("tns start --type trunk")
        self.assertIsInstance(started, dict)
        self.assertGreater(len(server_state.jobs), 0)
        stopped = self._run_tns("tns stop")
        self.assertGreaterEqual(len(stopped.get("cancelled_queued", [])), 1)
        self.assertEqual(len(server_state.jobs), 0)

        # Logs and metrics with --limit
        run_id = "20261226T120000Z-clitest"
        rdir = server_state.RUN / run_id
        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / "run.json").write_text(json.dumps({
            "run_id": run_id,
            "training": server_state.settings["training"],
            "created_at": "2026-12-26T12:00:00Z",
        }), encoding="utf-8")
        server_state.active_run_id = run_id
        for step in range(1, 6):
            server_training.curve("trunk", step, 3.0 - step * 0.1, run_id=run_id)
        server_state.event("Coordinator", "tns cli log test entry", "INFO")

        runs = self._run_tns("tns runs")
        self.assertTrue(any(r["run_id"] == run_id for r in runs["runs"]))
        self.assertEqual(runs["runs"], self._run_tns("tns run list")["runs"])

        metrics = self._run_tns(f"tns metrics --run {run_id} --limit 2")
        self.assertEqual(len(metrics["curves"]["trunk"]), 2)

        logs = self._run_tns(f"tns logs --run {run_id} --limit 10 --level INFO")
        self.assertTrue(any("tns cli log test entry" in e["message"] for e in logs["entries"]))
        server_state.event("Mintference", "Testing checkpoint upload", category="transfer", code="wire_receive_progress", details={"bytes_done":512,"bytes_total":1024}, run_id=run_id)
        transfers = self._run_tns(f"tns logs --run {run_id} --source Mintference --category transfer --search wire_receive --limit 5")
        self.assertEqual(len(transfers["entries"]),1)
        self.assertEqual(transfers["entries"][0]["details"]["bytes_done"],512)

    def test_harness_turn_loop_read_auto_and_write_approval_and_manual_in_prompt(self):
        # Register a dummy provider so AgentHarness resolves it; mock agent.call_provider directly.
        self.client.post("/api/agent/providers", headers=self.headers, json={
            "name": "mock-llm",
            "type": "openai_compatible",
            "auth_mode": "none",
            "base_url": "http://127.0.0.1:9/v1",
            "model": "mock-model",
        })

        seen_system_prompts = []
        responses = [
            # Turn 1 (Ask mode): READ command -> executes automatically
            {
                "content": "",
                "model": "mock-model",
                "latency_ms": 5,
                "tool_calls": [{"id": "c_read", "name": "tns", "arguments": {"command": "tns status"}}],
            },
            {
                "content": "Status looks healthy.",
                "model": "mock-model",
                "latency_ms": 4,
                "tool_calls": [],
            },
            # Turn 2 (Ask mode): WRITE command -> pauses for approval, then resumes after approve
            {
                "content": "I will set n_layers to 6.",
                "model": "mock-model",
                "latency_ms": 5,
                "tool_calls": [{"id": "c_write", "name": "tns", "arguments": {"command": "tns config set n_layers=6"}}],
            },
            {
                "content": "Updated n_layers to 6.",
                "model": "mock-model",
                "latency_ms": 4,
                "tool_calls": [],
            },
        ]

        def fake_call_provider(provider, messages, tools, *, temperature, max_tokens):
            seen_system_prompts.append(messages[0]["content"])
            # Only the single unified 'tns' tool schema is sent to the LLM
            self.assertEqual([t["name"] for t in tools], ["tns"])
            return responses.pop(0)

        with mock.patch("agent.call_provider", side_effect=fake_call_provider):
            sid = self.client.post(
                "/api/agent/sessions",
                headers=self.headers,
                json={"provider": "mock-llm", "autonomy_mode": "ask"},
            ).get_json()["session"]["id"]

            # 1. READ call auto-completes in Ask mode
            self.client.post(f"/api/agent/sessions/{sid}/message", headers=self.headers, json={"content": "Check status"})
            s1 = _wait_session_not_running(self.client, self.headers, sid)
            self.assertEqual(s1["status"], "idle")
            self.assertIn("Status looks healthy.", s1["messages"][-1]["content"])
            self.assertIn("=== TensorNets `tns` CLI Manual ===", seen_system_prompts[0])

            # 2. WRITE call pauses in Ask mode with exact tns command on approval card
            self.client.post(f"/api/agent/sessions/{sid}/message", headers=self.headers, json={"content": "Set 6 layers"})
            s2 = _wait_session_not_running(self.client, self.headers, sid)
            self.assertEqual(s2["status"], "awaiting_approval")
            pa = s2["pending_approval"]
            self.assertEqual(pa["tool"], "tns")
            self.assertEqual(pa["command"], "tns config set n_layers=6")
            self.assertEqual(pa["mode"], "write")
            self.assertNotEqual(server_state.settings["training"]["model"]["n_layers"], 6)

            # 3. Approve -> executes and finishes turn
            self.client.post(f"/api/agent/sessions/{sid}/approve", headers=self.headers, json={"approve": True})
            s3 = _wait_session_not_running(self.client, self.headers, sid)
            self.assertEqual(s3["status"], "idle")
            self.assertEqual(server_state.settings["training"]["model"]["n_layers"], 6)
            self.assertIn("Updated n_layers to 6.", s3["messages"][-1]["content"])

    def test_shell_injection_in_turn_loop_is_rejected_without_approval_or_execution(self):
        self.client.post("/api/agent/providers", headers=self.headers, json={
            "name": "mock-llm",
            "type": "openai_compatible",
            "auth_mode": "none",
            "base_url": "http://127.0.0.1:9/v1",
            "model": "mock-model",
        })
        responses = [
            {
                "content": "",
                "model": "mock-model",
                "latency_ms": 5,
                "tool_calls": [{"id": "c_bad", "name": "tns", "arguments": {"command": "tns status; rm -rf /"}}],
            },
            {
                "content": "Sorry, command was rejected.",
                "model": "mock-model",
                "latency_ms": 4,
                "tool_calls": [],
            },
        ]
        with mock.patch("agent.call_provider", side_effect=lambda *a, **kw: responses.pop(0)):
            sid = self.client.post(
                "/api/agent/sessions",
                headers=self.headers,
                json={"provider": "mock-llm", "autonomy_mode": "ask"},
            ).get_json()["session"]["id"]
            self.client.post(f"/api/agent/sessions/{sid}/message", headers=self.headers, json={"content": "Run bad cmd"})
            sess = _wait_session_not_running(self.client, self.headers, sid)
            self.assertEqual(sess["status"], "idle")
            self.assertIsNone(sess["pending_approval"])
            tc = [m for m in sess["messages"] if m["role"] == "assistant"][0]["tool_calls"][0]
            self.assertEqual(tc["status"], "error")
            self.assertIn("not allowed", tc["error"])


    def test_external_and_federated_commands_gated_in_ask_and_allowed_in_auto(self):
        self.client.post("/api/agent/providers", headers=self.headers, json={
            "name": "mock-llm",
            "type": "openai_compatible",
            "auth_mode": "none",
            "base_url": "http://127.0.0.1:9/v1",
            "model": "mock-model",
        })

        # --- Ask mode: both tns hf search and federated tns infer pause for approval ---
        ask_responses = [
            {
                "content": "Searching Hugging Face Hub.",
                "model": "mock-model",
                "latency_ms": 5,
                "tool_calls": [{"id": "c_hf", "name": "tns", "arguments": {"command": "tns hf search fineweb --limit 2"}}],
            },
            {
                "content": "Found datasets.",
                "model": "mock-model",
                "latency_ms": 4,
                "tool_calls": [],
            },
            {
                "content": "Running federated inference.",
                "model": "mock-model",
                "latency_ms": 5,
                "tool_calls": [{"id": "c_fed", "name": "tns", "arguments": {"command": 'tns infer "a > b" --model fed:alpha:merged'}}],
            },
            {
                "content": "Federated inference done.",
                "model": "mock-model",
                "latency_ms": 4,
                "tool_calls": [],
            },
        ]

        fake_hf = {"query": "fineweb", "results": [{"repo_id": "HuggingFaceFW/fineweb-edu"}]}
        fake_infer = {"text": "a > b => True", "model": "fed:alpha:merged"}

        with (
            mock.patch("agent.call_provider", side_effect=lambda *a, **kw: ask_responses.pop(0)),
            mock.patch("data_providers.search_hf_datasets", return_value=fake_hf) as mock_hf,
            mock.patch("server_openai._run_openai_generate", return_value=(fake_infer, None)) as mock_gen,
        ):
            sid = self.client.post(
                "/api/agent/sessions",
                headers=self.headers,
                json={"provider": "mock-llm", "autonomy_mode": "ask"},
            ).get_json()["session"]["id"]

            # 1. tns hf search pauses in Ask mode
            self.client.post(f"/api/agent/sessions/{sid}/message", headers=self.headers, json={"content": "Search fineweb"})
            s1 = _wait_session_not_running(self.client, self.headers, sid)
            self.assertEqual(s1["status"], "awaiting_approval")
            self.assertEqual(s1["pending_approval"]["mode"], "write")
            self.assertIn("hf search", s1["pending_approval"]["command"])
            self.assertEqual(mock_hf.call_count, 0)

            self.client.post(f"/api/agent/sessions/{sid}/approve", headers=self.headers, json={"approve": True})
            s1_done = _wait_session_not_running(self.client, self.headers, sid)
            self.assertEqual(s1_done["status"], "idle")
            self.assertEqual(mock_hf.call_count, 1)

            # 2. Federated tns infer pauses in Ask mode (and preserves quoted 'a > b')
            self.client.post(f"/api/agent/sessions/{sid}/message", headers=self.headers, json={"content": "Run fed infer"})
            s2 = _wait_session_not_running(self.client, self.headers, sid)
            self.assertEqual(s2["status"], "awaiting_approval")
            self.assertEqual(s2["pending_approval"]["mode"], "write")
            self.assertIn("fed:alpha:merged", s2["pending_approval"]["command"])
            self.assertEqual(mock_gen.call_count, 0)

            self.client.post(f"/api/agent/sessions/{sid}/approve", headers=self.headers, json={"approve": True})
            s2_done = _wait_session_not_running(self.client, self.headers, sid)
            self.assertEqual(s2_done["status"], "idle")
            self.assertEqual(mock_gen.call_count, 1)
            self.assertEqual(mock_gen.call_args[0][1], "a > b")

        # --- Auto mode: both execute directly without pausing for approval ---
        auto_responses = [
            {
                "content": "",
                "model": "mock-model",
                "latency_ms": 5,
                "tool_calls": [
                    {"id": "c_hf_auto", "name": "tns", "arguments": {"command": "tns hf search fineweb --limit 2"}},
                    {"id": "c_fed_auto", "name": "tns", "arguments": {"command": 'tns infer "a > b" --model fed:alpha:merged'}},
                ],
            },
            {
                "content": "Both executed in Auto mode.",
                "model": "mock-model",
                "latency_ms": 4,
                "tool_calls": [],
            },
        ]

        with (
            mock.patch("agent.call_provider", side_effect=lambda *a, **kw: auto_responses.pop(0)),
            mock.patch("data_providers.search_hf_datasets", return_value=fake_hf) as mock_hf2,
            mock.patch("server_openai._run_openai_generate", return_value=(fake_infer, None)) as mock_gen2,
        ):
            sid_auto = self.client.post(
                "/api/agent/sessions",
                headers=self.headers,
                json={"provider": "mock-llm", "autonomy_mode": "auto"},
            ).get_json()["session"]["id"]

            self.client.post(f"/api/agent/sessions/{sid_auto}/message", headers=self.headers, json={"content": "Run both"})
            s_auto = _wait_session_not_running(self.client, self.headers, sid_auto)
            self.assertEqual(s_auto["status"], "idle")
            self.assertIsNone(s_auto["pending_approval"])
            self.assertEqual(mock_hf2.call_count, 1)
            self.assertEqual(mock_gen2.call_count, 1)


if __name__ == "__main__":
    unittest.main()


def test_canonical_worker_aliases_and_compact_discovery():
    assert len(agent_tns.list_commands()) == 40
    assert len(agent_tns.build_tns_index()) < 1000
    assert agent_tns.parse_tns_command("tns worker set local --enabled --slots 0")["args"] == agent_tns.parse_tns_command("tns worker enable local --slots 0")["args"]
    assert agent_tns.parse_tns_command("tns worker slots local 0")["command_id"] == "worker set"
    assert agent_tns.parse_tns_command("tns worker disable local")["args"]["enabled"] is False
    for cmd in ("tns worker set local", "tns worker set local --enabled --disabled", "tns worker set local --slots ''"):
        assert not agent_tns.classify_tns_command(cmd)["valid"]
    assert agent_tns.classify_tns_command("tns worker set local --disabled")["mode"] == "write"
    assert agent_tns.classify_tns_command("tns corpus inspect")["mode"] == "read"
    for cmd in ("tns corpus inspect https://example.org/croissant.json --limit 0", "tns corpus inspect https://example.org/croissant.json --offset -1"):
        assert not agent_tns.classify_tns_command(cmd)["valid"]


def test_truncated_result_is_valid_json_and_bounded():
    data = {"rows": ['\"\\\n' * 10000]}
    result = agent._truncate_json(data)
    assert len(result) <= agent.MAX_TOOL_RESULT_CHARS
    obj = json.loads(result)
    assert obj["truncated"] and obj["original_chars"] > len(result)
    assert obj["preview"]
    assert json.loads(agent._truncate_json({"ok": True})) == {"ok": True}
