"""Phase 6 tests: OpenAI-compatible inference API (/v1/*), Broker federated inference
discovery, provider-agnostic provider registry & CLI, and stdio MCP server (mcp_server.py)."""
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.nn as nn
from werkzeug.serving import make_server

import broker
import cli
import config
import core
import inference
import mcp_server
import server
import server_state
import tokenizer

ROOT = Path(__file__).resolve().parent.parent


def _sample_corpus():
    base = (
        "TensorNets connects laptops, desktop GPUs, and datacenter nodes into a federated AI network. "
        "OpenAI compatible endpoints allow Open WebUI and any client to query trained models directly. "
        "Stop markers like END_HERE help verify clean truncation during generation.\n"
    )
    return base * 120


def _build_trained_modern_tiny_run(run_dir: Path, run_id: str = "run-phase6-modern"):
    """Train a tiny BPE + modern-tiny model for a few steps and export merged.safetensors."""
    run_dir.mkdir(parents=True, exist_ok=True)
    corpus_file = run_dir / "corpus_src.txt"
    corpus_file.write_text(_sample_corpus(), encoding="utf-8")

    tok = tokenizer.BPETokenizer.train([corpus_file], vocab_size=384)
    tok.save(run_dir / "tokenizer.json")

    t = config.resolve_training(
        preset="modern-tiny",
        api_overrides={
            "model": {"d_model": 64, "n_layers": 2, "n_heads": 4, "n_kv_heads": 2, "ctx_len": 64, "vocab_size": tok.vocab_size},
            "tokenizer": {"type": "bpe", "vocab_size": tok.vocab_size, "path": str(run_dir / "tokenizer.json")},
            "experts": [
                {"name": "Small", "width": 64},
                {"name": "Large", "width": 128},
            ],
            "hyperparameters": {
                "steps": {"trunk": 3, "expert": 2, "router": 2},
                "batch_size": {"trunk": 2, "expert": 2, "router": 2},
                "grad_accum_steps": 1,
                "warmup_steps": 1,
                "seed": 7,
            },
        },
    )

    ids = tok.encode(_sample_corpus())
    data = torch.tensor(ids, dtype=torch.long)
    dev = torch.device("cpu")
    ctx_len = t["model"]["ctx_len"]

    trunk = core.Trunk(t)
    core.train(
        trunk.parameters(),
        lambda x: core.logits(trunk, x),
        data,
        steps=2,
        dev=dev,
        report=lambda *_: None,
        lr=3e-4,
        size=2,
        ctx_len=ctx_len,
        seed=7,
    )
    (run_dir / "trunk.pt").write_bytes(core.pack(trunk, kind="trunk", training=t, run_id=run_id))

    trunk.eval().requires_grad_(False)
    experts = []
    for s in range(len(t["experts"])):
        exp = core.expert(s, t)
        core.train(
            exp.parameters(),
            lambda x, e=exp: core.logits(trunk, x, [e]),
            data,
            steps=2,
            dev=dev,
            report=lambda *_: None,
            lr=1e-3,
            size=2,
            ctx_len=ctx_len,
            seed=10 + s,
        )
        (run_dir / f"expert{s}.pt").write_bytes(core.pack(exp, kind="expert", slot=s, training=t, run_id=run_id))
        experts.append(exp)

    router = nn.Linear(t["model"]["d_model"], len(experts))
    inference.export_merged(
        run_dir / "merged.safetensors",
        trunk,
        list(range(len(experts))),
        experts,
        router,
        training=t,
        run_id=run_id,
        tokenizer_sha256=tok.sha256(),
    )

    meta = {
        "run_id": run_id,
        "arch_hash": config.arch_hash(t),
        "training": t,
        "created_at": "2026-12-25T18:00:00Z",
    }
    (run_dir / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return t, tok


class _IsolatedCoordinatorMixin:
    """Temporarily point server.py globals at an isolated temp RUN directory."""

    def _setup_isolated_server(self):
        self._td = tempfile.TemporaryDirectory()
        self._tmp = Path(self._td.name)
        self._run_root = self._tmp / "run"
        self._run_root.mkdir()
        self._run_id = "run-phase6-modern"
        self._rdir = self._run_root / self._run_id
        self._training, self._tok = _build_trained_modern_tiny_run(self._rdir, self._run_id)

        self._orig_run = server_state.RUN
        self._orig_active_run_id = server_state.active_run_id
        self._orig_token = server_state.TOKEN
        self._orig_settings = server_state.settings
        self._orig_merge_running = server_state.merge_running
        self._orig_active = dict(server_state.active)

        cfg = config.defaults()
        cfg["training"] = self._training
        cfg["roles"]["coordinator"] = True
        cfg["roles"]["broker"] = True

        server_state.RUN = self._run_root
        server_state.active_run_id = self._run_id
        server_state.TOKEN = "test-phase6-secret-token-12345"
        server_state.settings = cfg
        server_state.merge_running = False
        server_state.active.clear()

    def _teardown_isolated_server(self):
        server_state.RUN = self._orig_run
        server_state.active_run_id = self._orig_active_run_id
        server_state.TOKEN = self._orig_token
        server_state.settings = self._orig_settings
        server_state.merge_running = self._orig_merge_running
        server_state.active.clear()
        server_state.active.update(self._orig_active)
        self._td.cleanup()


class TestOpenAIInferenceAPI(_IsolatedCoordinatorMixin, unittest.TestCase):
    def setUp(self):
        self._setup_isolated_server()
        self.client = server.app.test_client()
        self.bearer = {"Authorization": f"Bearer {server_state.TOKEN}"}

    def tearDown(self):
        self._teardown_isolated_server()

    def test_auth_bearer_and_x_token(self):
        r_no = self.client.get("/v1/models")
        self.assertEqual(r_no.status_code, 401)
        self.assertEqual(r_no.get_json()["error"]["type"], "authentication_error")

        r_bad = self.client.get("/v1/models", headers={"Authorization": "Bearer wrong-token"})
        self.assertEqual(r_bad.status_code, 401)

        r_bearer = self.client.get("/v1/models", headers=self.bearer)
        self.assertEqual(r_bearer.status_code, 200)

        r_xtok = self.client.get("/v1/models", headers={"X-Token": server_state.TOKEN})
        self.assertEqual(r_xtok.status_code, 200)

    def test_models_completions_chat_and_stop_sequences(self):
        # 1. GET /v1/models
        r = self.client.get("/v1/models", headers=self.bearer)
        self.assertEqual(r.status_code, 200)
        body = r.get_json()
        self.assertEqual(body["object"], "list")
        ids = [m["id"] for m in body["data"]]
        self.assertIn("tensornets:merged", ids)
        self.assertIn("tensornets:trunk", ids)
        self.assertIn(f"{self._run_id}:merged", ids)

        # 2. POST /v1/completions (deterministic with seed)
        r1 = self.client.post(
            "/v1/completions",
            headers=self.bearer,
            json={
                "model": "tensornets:merged",
                "prompt": "TensorNets connects",
                "max_tokens": 12,
                "temperature": 0.7,
                "top_k": 20,
                "seed": 123,
            },
        )
        self.assertEqual(r1.status_code, 200, r1.get_data(as_text=True))
        c1 = r1.get_json()
        self.assertEqual(c1["object"], "text_completion")
        self.assertEqual(c1["model"], "tensornets:merged")
        self.assertEqual(len(c1["choices"]), 1)
        full_text = c1["choices"][0]["text"]
        self.assertIsInstance(full_text, str)
        self.assertGreater(c1["usage"]["prompt_tokens"], 0)
        self.assertGreater(c1["usage"]["completion_tokens"], 0)
        self.assertEqual(
            c1["usage"]["total_tokens"],
            c1["usage"]["prompt_tokens"] + c1["usage"]["completion_tokens"],
        )

        # 3. Stop sequence cuts output cleanly and sets finish_reason="stop"
        if len(full_text) >= 2:
            stop_marker = full_text[1:2]
            r_stop = self.client.post(
                "/v1/completions",
                headers=self.bearer,
                json={
                    "model": "merged",  # plain variant resolution
                    "prompt": "TensorNets connects",
                    "max_tokens": 12,
                    "temperature": 0.7,
                    "top_k": 20,
                    "seed": 123,
                    "stop": [stop_marker],
                },
            )
            self.assertEqual(r_stop.status_code, 200)
            cs = r_stop.get_json()
            self.assertEqual(cs["choices"][0]["finish_reason"], "stop")
            self.assertNotIn(stop_marker, cs["choices"][0]["text"])
            self.assertLessEqual(len(cs["choices"][0]["text"]), len(full_text))

        # 4. POST /v1/chat/completions
        r_chat = self.client.post(
            "/v1/chat/completions",
            headers=self.bearer,
            json={
                "model": "default",
                "messages": [
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": "Explain TensorNets."},
                ],
                "max_tokens": 10,
                "temperature": 0.5,
                "seed": 99,
            },
        )
        self.assertEqual(r_chat.status_code, 200, r_chat.get_data(as_text=True))
        chat = r_chat.get_json()
        self.assertEqual(chat["object"], "chat.completion")
        self.assertTrue(chat["id"].startswith("chatcmpl-"))
        self.assertEqual(chat["choices"][0]["message"]["role"], "assistant")
        self.assertIsInstance(chat["choices"][0]["message"]["content"], str)
        self.assertIn(chat["choices"][0]["finish_reason"], ("stop", "length"))
        self.assertEqual(
            chat["usage"]["total_tokens"],
            chat["usage"]["prompt_tokens"] + chat["usage"]["completion_tokens"],
        )

        # 5. Unknown model returns 404
        r_404 = self.client.post(
            "/v1/chat/completions",
            headers=self.bearer,
            json={
                "model": "nonexistent:model",
                "messages": [{"role": "user", "content": "Hi"}],
            },
        )
        self.assertEqual(r_404.status_code, 404)
        self.assertEqual(r_404.get_json()["error"]["code"], "model_not_found")


class TestBrokerInferenceDiscovery(unittest.TestCase):
    def test_online_vs_offline_inference_discovery(self):
        fake_now = [1000.0]
        svc = broker.BrokerService(
            token="broker-discovery-token-12345",
            offline_timeout_s=30,
            clock=lambda: fake_now[0],
        )
        app = broker.create_standalone_app(service=svc)
        client = app.test_client()
        hdrs = {"X-Broker-Token": svc.token}

        # Register Network A with 2 models
        r_a = client.post(
            "/api/broker/v1/networks/register",
            headers=hdrs,
            json={
                "network_id": "net-alpha",
                "name": "Alpha Lab",
                "advertise_url": "http://10.0.0.10:8700",
                "inference_models": [
                    {"id": "tensornets:merged", "variant": "merged", "run_id": "run-1"},
                    {"id": "tensornets:trunk", "variant": "trunk", "run_id": "run-1"},
                ],
            },
        )
        self.assertEqual(r_a.status_code, 200)

        # Register Network B initially with no models, then advertise via heartbeat
        r_b = client.post(
            "/api/broker/v1/networks/register",
            headers=hdrs,
            json={
                "network_id": "net-beta",
                "name": "Beta Cluster",
                "advertise_url": "http://10.0.0.20:8700",
            },
        )
        self.assertEqual(r_b.status_code, 200)

        # Only Alpha has models so far
        d1 = client.get("/api/broker/v1/inference/models", headers=hdrs).get_json()
        self.assertEqual(d1["total_networks"], 1)
        self.assertEqual(d1["total_models"], 2)
        self.assertEqual(d1["networks"][0]["base_url"], "http://10.0.0.10:8700/v1")

        # Advance time 20s and heartbeat Beta with a model (Alpha stays online at 20s < 30s)
        fake_now[0] += 20.0
        hb_b = client.post(
            "/api/broker/v1/networks/net-beta/heartbeat",
            headers=hdrs,
            json={
                "inference_base_url": "http://10.0.0.20:8700/v1",
                "inference_models": ["tensornets:merged"],
            },
        )
        self.assertEqual(hb_b.status_code, 200)

        d2 = client.get("/api/broker/v1/inference/models", headers=hdrs).get_json()
        self.assertEqual(d2["total_networks"], 2)
        self.assertEqual(d2["total_models"], 3)

        # Advance another 20s -> Alpha is now 40s stale (offline), Beta is 20s (online)
        fake_now[0] += 20.0
        d3 = client.get("/api/broker/v1/inference/models", headers=hdrs).get_json()
        self.assertEqual(d3["total_networks"], 1)
        self.assertEqual(d3["total_models"], 1)
        self.assertEqual(d3["networks"][0]["network_id"], "net-beta")
        self.assertEqual(d3["networks"][0]["base_url"], "http://10.0.0.20:8700/v1")


class TestProviderRegistryAndCLI(unittest.TestCase):
    def test_validate_providers_blocks_raw_secrets(self):
        # Valid local no-auth and env-var-auth providers
        valid = config.validate_providers([
            {
                "name": "local-ollama",
                "base_url": "http://127.0.0.1:11434/v1/",
                "model": "llama3",
            },
            {
                "name": "tensornets-peer",
                "base_url": "http://10.0.0.5:8700/v1",
                "model": "tensornets:merged",
                "api_key_env": "TN_PEER_TOKEN",
                "enabled": True,
            },
        ])
        self.assertEqual(len(valid), 2)
        self.assertEqual(valid[0]["base_url"], "http://127.0.0.1:11434/v1")
        self.assertEqual(valid[0]["api_key_env"], "")

        # Raw API key in api_key_env must be rejected
        with self.assertRaises(ValueError):
            config.validate_providers([
                {
                    "name": "bad-key",
                    "base_url": "https://api.example.com/v1",
                    "model": "gpt-4",
                    "api_key_env": "sk-proj-1234567890abcdef",
                }
            ])

        # Forbidden raw secret fields must be rejected
        with self.assertRaises(ValueError):
            config.validate_providers([
                {
                    "name": "bad-field",
                    "base_url": "https://api.example.com/v1",
                    "model": "gpt-4",
                    "api_key": "super-secret",
                }
            ])

        # Embedded credentials in URL must be rejected
        with self.assertRaises(ValueError):
            config.validate_providers([
                {
                    "name": "bad-url",
                    "base_url": "http://user:pass@127.0.0.1:8700/v1",
                    "model": "m",
                }
            ])

        # Duplicate names rejected
        with self.assertRaises(ValueError):
            config.validate_providers([
                {"name": "dup", "base_url": "http://127.0.0.1:8700/v1", "model": "a"},
                {"name": "DUP", "base_url": "http://127.0.0.1:8701/v1", "model": "b"},
            ])

    def test_cli_providers_add_list_remove(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            state = td / ".tensornets"
            cfg_path = state / "config.json"
            with (
                mock.patch.object(config, "STATE", state),
                mock.patch.object(config, "CONFIG", cfg_path),
                mock.patch.object(config, "CONFIG_V1_BAK", state / "config.json.v1.bak"),
            ):
                # Add a provider
                buf = io.StringIO()
                with mock.patch("sys.stdout", buf):
                    rc = cli.main([
                        "providers", "add", "owui-local",
                        "--base-url", "https://hal.tail095530.ts.net/api/v1",
                        "--model", "tensornets:merged",
                        "--api-key-env", "OWUI_API_KEY",
                    ])
                self.assertEqual(rc, 0)

                # List --json
                buf = io.StringIO()
                with mock.patch("sys.stdout", buf):
                    rc = cli.main(["providers", "list", "--json"])
                self.assertEqual(rc, 0)
                listed = json.loads(buf.getvalue())
                self.assertEqual(len(listed), 1)
                self.assertEqual(listed[0]["name"], "owui-local")
                self.assertEqual(listed[0]["api_key_env"], "OWUI_API_KEY")
                self.assertNotIn("api_key", listed[0])

                # Raw secret fails cleanly with exit code 1
                err_buf = io.StringIO()
                with mock.patch("sys.stderr", err_buf):
                    rc = cli.main([
                        "providers", "add", "bad",
                        "--base-url", "http://127.0.0.1:8700/v1",
                        "--model", "m",
                        "--api-key-env", "sk-raw-secret-key",
                    ])
                self.assertEqual(rc, 1)

                # Remove provider
                buf = io.StringIO()
                with mock.patch("sys.stdout", buf):
                    rc = cli.main(["providers", "remove", "owui-local"])
                self.assertEqual(rc, 0)
                self.assertEqual(config.load()["providers"], [])


class TestMCPServerStdioE2E(_IsolatedCoordinatorMixin, unittest.TestCase):
    def setUp(self):
        self._setup_isolated_server()
        # Register a mock online network on the local broker_service so discover_inference returns data
        server_state.broker_service.register_network({
            "network_id": "net-local-test",
            "name": "Local Test Net",
            "advertise_url": "http://127.0.0.1:8700",
            "inference_models": [{"id": "tensornets:merged", "variant": "merged", "run_id": self._run_id}],
        })
        self._httpd = make_server("127.0.0.1", 0, server.app)
        self._port = self._httpd.server_port
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def tearDown(self):
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=3)
        self._teardown_isolated_server()

    def _send_content_length(self, proc, obj):
        raw = json.dumps(obj).encode("utf-8")
        proc.stdin.write(f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii") + raw)
        proc.stdin.flush()

    def _recv_content_length(self, proc):
        headers = {}
        while True:
            line = proc.stdout.readline()
            self.assertTrue(line, "Unexpected EOF from mcp_server")
            s = line.decode("ascii").strip()
            if not s:
                break
            k, v = s.split(":", 1)
            headers[k.strip().lower()] = v.strip()
        length = int(headers["content-length"])
        body = proc.stdout.read(length)
        return json.loads(body.decode("utf-8"))

    def test_mcp_stdio_subprocess_content_length_and_tools(self):
        proc = subprocess.Popen(
            [
                sys.executable,
                str(ROOT / "mcp_server.py"),
                "--coordinator", f"http://127.0.0.1:{self._port}",
                "--token", server_state.TOKEN,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(ROOT),
        )
        try:
            # 1. initialize
            self._send_content_length(proc, {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2024-11-05", "clientInfo": {"name": "pytest", "version": "1.0"}},
            })
            init_resp = self._recv_content_length(proc)
            self.assertEqual(init_resp["id"], 1)
            self.assertEqual(init_resp["result"]["serverInfo"]["name"], "tensornets-mcp")

            # 2. notifications/initialized (no response expected) + ping
            self._send_content_length(proc, {"jsonrpc": "2.0", "method": "notifications/initialized"})
            self._send_content_length(proc, {"jsonrpc": "2.0", "id": 2, "method": "ping"})
            ping_resp = self._recv_content_length(proc)
            self.assertEqual(ping_resp["id"], 2)
            self.assertEqual(ping_resp["result"], {})

            # 3. tools/list
            self._send_content_length(proc, {"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
            list_resp = self._recv_content_length(proc)
            tool_names = {t["name"] for t in list_resp["result"]["tools"]}
            expected_tools = {
                "tensornets_status",
                "tensornets_list_presets",
                "tensornets_get_config",
                "tensornets_set_config",
                "tensornets_apply_preset",
                "tensornets_estimate_params",
                "tensornets_start_job",
                "tensornets_generate",
                "tensornets_federation_status",
                "tensornets_discover_inference",
            }
            self.assertEqual(tool_names, expected_tools)

            # 4. tools/call: tensornets_status
            self._send_content_length(proc, {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "tensornets_status", "arguments": {}},
            })
            st_resp = self._recv_content_length(proc)
            self.assertFalse(st_resp["result"]["isError"])
            st_data = json.loads(st_resp["result"]["content"][0]["text"])
            self.assertEqual(st_data["run_id"], self._run_id)

            # 5. tools/call: tensornets_list_presets
            self._send_content_length(proc, {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "tensornets_list_presets", "arguments": {}},
            })
            pr_resp = self._recv_content_length(proc)
            self.assertFalse(pr_resp["result"]["isError"])
            pr_data = json.loads(pr_resp["result"]["content"][0]["text"])
            preset_names = {p["name"] for p in pr_data["presets"]}
            self.assertIn("modern-200m", preset_names)

            # 6. tools/call: tensornets_estimate_params
            self._send_content_length(proc, {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {"name": "tensornets_estimate_params", "arguments": {"preset": "modern-200m"}},
            })
            ep_resp = self._recv_content_length(proc)
            self.assertFalse(ep_resp["result"]["isError"])
            ep_data = json.loads(ep_resp["result"]["content"][0]["text"])
            self.assertGreater(ep_data["total"], 190_000_000)

            # 7. tools/call: tensornets_generate (chat messages via /v1/chat/completions)
            self._send_content_length(proc, {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "tensornets_generate",
                    "arguments": {
                        "model": "tensornets:merged",
                        "messages": [{"role": "user", "content": "Hello TensorNets"}],
                        "max_tokens": 8,
                        "temperature": 0.5,
                        "seed": 7,
                    },
                },
            })
            gen_resp = self._recv_content_length(proc)
            self.assertFalse(gen_resp["result"]["isError"], gen_resp)
            gen_data = json.loads(gen_resp["result"]["content"][0]["text"])
            self.assertEqual(gen_data["object"], "chat.completion")
            self.assertEqual(gen_data["model"], "tensornets:merged")

            # 8. tools/call: tensornets_discover_inference
            self._send_content_length(proc, {
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {"name": "tensornets_discover_inference", "arguments": {}},
            })
            disc_resp = self._recv_content_length(proc)
            self.assertFalse(disc_resp["result"]["isError"])
            disc_data = json.loads(disc_resp["result"]["content"][0]["text"])
            self.assertGreaterEqual(disc_data["total_networks"], 1)

            proc.stdin.close()
            rc = proc.wait(timeout=5)
            self.assertEqual(rc, 0)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)

    def test_mcp_ndjson_framing(self):
        proc = subprocess.Popen(
            [
                sys.executable,
                str(ROOT / "mcp_server.py"),
                "--coordinator", f"http://127.0.0.1:{self._port}",
                "--token", server_state.TOKEN,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(ROOT),
        )
        try:
            req = json.dumps({"jsonrpc": "2.0", "id": 10, "method": "ping"}) + "\n"
            proc.stdin.write(req.encode("utf-8"))
            proc.stdin.flush()
            line = proc.stdout.readline().decode("utf-8")
            resp = json.loads(line)
            self.assertEqual(resp["id"], 10)
            self.assertEqual(resp["result"], {})
            proc.stdin.close()
            self.assertEqual(proc.wait(timeout=5), 0)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
