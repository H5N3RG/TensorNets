"""Phase 3 tests: backend detection, capabilities, AMP, hardware config, worker reporting, merge device, setup.sh."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

import config
import core
import server
import server_state
import server_training

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


class FakeCuda:
    def __init__(self, available=False, count=0, bf16=True):
        self._a, self._c, self._b = available, count, bf16

    def is_available(self):
        return self._a

    def device_count(self):
        return self._c

    def is_bf16_supported(self):
        return self._b

    def get_device_properties(self, idx=0):
        return SimpleNamespace(name="Fake GPU", total_memory=24 * 1024 ** 3)


def fake_backends(cuda=False, hip=None, xpu=False, mps=False, probe=True):
    """Context managers mocking backend availability; probe controls the tiny tensor check."""
    return [
        mock.patch.object(torch, "cuda", FakeCuda(cuda, 2 if cuda else 0)),
        mock.patch.object(torch.version, "hip", hip),
        mock.patch.object(torch, "xpu", SimpleNamespace(is_available=lambda: xpu, device_count=lambda: 1 if xpu else 0,
                                                         get_device_properties=lambda i=0: SimpleNamespace(name="Intel Arc", total_memory=16 * 1024 ** 3)), create=True),
        mock.patch.object(torch.backends, "mps", SimpleNamespace(is_available=lambda: mps), create=True),
        mock.patch.object(core, "_probe", lambda dev: probe),
    ]


class Backends:
    def __init__(self, **kw):
        self.p = fake_backends(**kw)

    def __enter__(self):
        for p in self.p:
            p.start()

    def __exit__(self, *a):
        for p in reversed(self.p):
            p.stop()


class DetectionTest(unittest.TestCase):
    def test_detection_order(self):
        with Backends(cuda=True, xpu=True, mps=True):
            self.assertEqual(core.device("auto"), "cuda")
            self.assertEqual(core.collect_capabilities()["backend"], "cuda")
        with Backends(cuda=True, hip="6.3", xpu=True):
            self.assertEqual(core.device("auto"), "cuda")
            caps = core.collect_capabilities()
            self.assertEqual(caps["backend"], "rocm")
            self.assertEqual(caps["device"], "cuda")
            self.assertEqual(caps["vram_gb"], 24.0)
        with Backends(xpu=True, mps=True):
            self.assertEqual(core.device("auto"), "xpu")
            self.assertEqual(core.collect_capabilities()["backend"], "xpu")
        with Backends(mps=True):
            self.assertEqual(core.device("auto"), "mps")
            caps = core.collect_capabilities()
            self.assertEqual(caps["backend"], "mps")
            self.assertIsNone(caps["vram_gb"])
        with Backends():
            self.assertEqual(core.device("auto"), "cpu")
            self.assertEqual(core.device(), "cpu")

    def test_failed_probe_falls_through_on_auto(self):
        with Backends(cuda=True, probe=False):
            self.assertEqual(core.device("auto"), "cpu")

    def test_explicit_unavailable_raises_clear_error(self):
        with Backends():
            for want in ("cuda", "cuda:0", "xpu", "mps", "rocm"):
                with self.assertRaises(ValueError, msg=want) as cm:
                    core.device(want)
                self.assertIn("not available", str(cm.exception))
        self.assertEqual(core.device("cpu"), "cpu")

    def test_indexed_devices_and_invalid_strings(self):
        with Backends(cuda=True, xpu=True):
            self.assertEqual(core.device("cuda:1"), "cuda:1")
            self.assertEqual(core.device("xpu:0"), "xpu:0")
            with self.assertRaises(ValueError):
                core.device("cuda:5")
        for bad in ("tpu", "cpu:0", "cuda:x", "", 5):
            with self.assertRaises(ValueError, msg=bad):
                core.parse_device_pref(bad)
        self.assertEqual(core.parse_device_pref("CUDA:01"), ("cuda", 1))

    def test_merge_fallback_to_cpu(self):
        notes = []
        with Backends():
            self.assertEqual(core.resolve_device_or_cpu("cuda", log=notes.append), "cpu")
        self.assertTrue(notes and "Falling back to cpu" in notes[0])

    def test_collect_capabilities_structure(self):
        caps = core.collect_capabilities("auto")
        for key in ("backend", "device", "device_name", "vram_gb", "ram_gb", "cpu_count", "precision_supported", "torch_version"):
            self.assertIn(key, caps)
        self.assertIn(caps["backend"], ("cuda", "rocm", "xpu", "mps", "vulkan", "cpu"))
        self.assertIn("fp32", caps["precision_supported"])
        self.assertIsInstance(caps["ram_gb"], float)
        self.assertGreater(caps["ram_gb"], 0)
        self.assertEqual(caps["torch_version"], torch.__version__)
        json.dumps(caps)
        # An unavailable explicit preference is reported, not fatal, for capability collection.
        with Backends():
            caps = core.collect_capabilities("cuda")
            self.assertEqual(caps["device"], "cpu")
            self.assertIn("device_error", caps)


class PrecisionTest(unittest.TestCase):
    def test_resolve_precision(self):
        self.assertEqual(core.resolve_precision("auto", "cpu")[0], "fp32")
        self.assertEqual(core.resolve_precision(None, "cpu")[0], "fp32")
        self.assertEqual(core.resolve_precision("fp32", "cpu")[0], "fp32")
        self.assertEqual(core.resolve_precision("bf16", "cpu")[0], "bf16")
        p, note = core.resolve_precision("fp16", "cpu")
        self.assertEqual(p, "fp32")
        self.assertIn("fp16", note)
        with Backends(cuda=True):
            self.assertEqual(core.resolve_precision("fp16", "cuda")[0], "fp16")
        # GradScaler construction needs a real CUDA runtime; only the gating logic is checked here.
        with mock.patch.object(torch.amp, "GradScaler", lambda dev: ("scaler", dev)):
            self.assertEqual(core.make_grad_scaler("cuda:0", "fp16"), ("scaler", "cuda"))
            self.assertIsNone(core.make_grad_scaler("cuda", "bf16"))
            self.assertIsNone(core.make_grad_scaler("xpu", "fp16"))
            self.assertIsNone(core.make_grad_scaler("cuda", "bf16"))
        self.assertIsNone(core.make_grad_scaler("cpu", "fp16"))
        with self.assertRaises(ValueError):
            core.resolve_precision("fp8", "cpu")

    def _run(self, precision):
        t = config.default_training()
        t["model"].update({"d_model": 32, "n_layers": 1, "n_heads": 2, "ctx_len": 32})
        core.seed_all(0)
        m = core.Trunk(t)
        data = (b"the quick brown fox jumps over the lazy dog. " * 20)
        losses = []
        used = core.train(m.parameters(), lambda x: core.logits(m, x), data, 12, "cpu",
                          lambda s, n, l: losses.append(l), ctx_len=32, seed=0, precision=precision)
        return used, losses, m

    def test_amp_training_steps_on_cpu(self):
        used, losses, _ = self._run("fp32")
        self.assertEqual(used, "fp32")
        self.assertTrue(losses)
        used, losses_bf16, _ = self._run("bf16")
        self.assertEqual(used, "bf16")
        self.assertTrue(all(l == l for l in losses_bf16))
        used, _, _ = self._run("fp16")  # unsupported on CPU -> fp32 fallback
        self.assertEqual(used, "fp32")

    def test_fp32_is_deterministic_and_unchanged(self):
        _, a, _ = self._run("fp32")
        _, b, _ = self._run("auto")
        self.assertEqual(a, b)


class HardwareConfigTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.patches = [
            mock.patch.object(config, "ROOT", root),
            mock.patch.object(config, "STATE", root / ".tensornets"),
            mock.patch.object(config, "CONFIG", root / ".tensornets" / "config.json"),
            mock.patch.object(config, "CONFIG_V1_BAK", root / ".tensornets" / "config.json.v1.bak"),
            mock.patch.object(config, "PRESETS_DIR", root / ".tensornets" / "presets"),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def cli(self, *args):
        env = {**os.environ}
        code = (
            "import sys, config; from pathlib import Path;"
            f"r=Path({str(Path(self.tmp.name))!r});"
            "config.ROOT=r; config.STATE=r/'.tensornets'; config.CONFIG=config.STATE/'config.json';"
            "config.CONFIG_V1_BAK=config.STATE/'config.json.v1.bak'; config.PRESETS_DIR=config.STATE/'presets';"
            "import cli; sys.exit(cli.main(sys.argv[1:]))"
        )
        return subprocess.run([PY, "-c", code, *args], cwd=ROOT, env=env, capture_output=True, text=True)

    def test_validation(self):
        hw = config.validate_hardware({"device": "cuda:1", "precision": "bf16", "merge_device": "xpu:0"})
        self.assertEqual(hw, {"device": "cuda:1", "precision": "bf16", "merge_device": "xpu:0"})
        self.assertEqual(config.validate_hardware({"device": "rocm"})["device"], "cuda")
        for bad in ({"device": "tpu"}, {"precision": "fp8"}, {"merge_device": "cpu:1"}, {"foo": "x"}, {"device": 1}):
            with self.assertRaises(ValueError, msg=bad):
                config.validate_hardware(bad)
        self.assertEqual(config.validate_hardware({"precision": "fp16"}, base={"device": "mps"})["device"], "mps")

    def test_schema_lists_hardware_fields(self):
        fields = {f["key"]: f for f in config.schema_fields()}
        for key in ("hardware.device", "hardware.precision", "hardware.merge_device"):
            self.assertIn(key, fields)
        self.assertEqual(fields["hardware.precision"]["choices"], ["auto", "fp32", "fp16", "bf16"])

    def test_cli_sets_hardware(self):
        for key, value in (("hardware.device", "cuda:0"), ("hardware.precision", "bf16"), ("hardware.merge_device", "cpu")):
            r = self.cli("config", "set", key, value)
            self.assertEqual(r.returncode, 0, r.stderr)
        hw = config.load()["hardware"]
        self.assertEqual(hw, {"device": "cuda:0", "precision": "bf16", "merge_device": "cpu"})
        for key, value in (("hardware.device", "tpu"), ("hardware.precision", "int8"), ("hardware.merge_device", "mps:0")):
            r = self.cli("config", "set", key, value)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("Error", r.stderr)
        self.assertEqual(config.load()["hardware"], hw)


class ApiTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.run_dir = self.root / "run"
        self.run_dir.mkdir()
        self.state_dir = self.root / ".tensornets"
        self.state_dir.mkdir()
        self.headers = {"X-Token": server_state.TOKEN}
        self.patches = [
            mock.patch.object(config, "ROOT", self.root),
            mock.patch.object(config, "STATE", self.state_dir),
            mock.patch.object(config, "CONFIG", self.state_dir / "config.json"),
            mock.patch.object(config, "CONFIG_V1_BAK", self.state_dir / "config.json.v1.bak"),
            mock.patch.object(config, "PRESETS_DIR", self.state_dir / "presets"),
            mock.patch.object(server_state, "ROOT", self.root),
            mock.patch.object(server_state, "RUN", self.run_dir),
            mock.patch.object(server_state, "settings", config.defaults()),
            mock.patch.object(server_state, "nodes", {}),
            mock.patch.object(server_state, "jobs", {}),
            mock.patch.object(server_state, "active", {}),
            mock.patch.object(server_state, "curves", {}),
            mock.patch.object(server_state, "worker_errors", {}),
            mock.patch.object(server_state, "active_run_id", None),
            mock.patch.object(server_state, "merge_running", False),
            mock.patch.object(server_state, "coordinator_capabilities", None),
        ]
        for p in self.patches:
            p.start()
        self.client = server.app.test_client()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def post(self, path, body):
        return self.client.post(path, headers=self.headers, json=body)


CAPS = {
    "backend": "rocm", "device": "cuda", "device_name": "AMD Radeon RX 7900 XTX", "vram_gb": 24.0,
    "ram_gb": 64.0, "cpu_count": 16, "precision_supported": ["fp32", "bf16", "fp16"], "torch_version": "2.5.0",
    "protocol": 3,
}


class CapabilityApiTest(ApiTestBase):
    def test_capabilities_stored_and_exposed(self):
        r = self.post("/api/poll", {"name": "gpu-worker", "slot": None, "device": "cuda", "protocol": 3, "capabilities": CAPS})
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        self.assertIn("hardware", r.get_json())
        r = self.post("/api/heartbeat", {"name": "gpu-worker", "capabilities": {**CAPS, "ram_gb": 63.5}})
        self.assertEqual(r.status_code, 200)
        state = self.client.get("/api/state", headers=self.headers).get_json()
        caps = state["nodes"]["gpu-worker"]["capabilities"]
        self.assertEqual(caps["backend"], "rocm")
        self.assertEqual(caps["device_name"], "AMD Radeon RX 7900 XTX")
        self.assertEqual(caps["vram_gb"], 24.0)
        self.assertEqual(caps["ram_gb"], 63.5)
        self.assertEqual(caps["precision_supported"], ["fp32", "bf16", "fp16"])
        self.assertIn("capabilities", state)
        self.assertIn("backend", state["capabilities"])
        self.assertEqual(state["hardware"], config.defaults()["hardware"])
        # A later poll without capabilities keeps the stored report.
        self.post("/api/poll", {"name": "gpu-worker", "slot": None, "device": "cuda", "protocol": 3})
        state = self.client.get("/api/state", headers=self.headers).get_json()
        self.assertEqual(state["nodes"]["gpu-worker"]["capabilities"]["backend"], "rocm")

    def test_join_capabilities_and_sanitization(self):
        r = self.post("/api/join", {"name": "joiner", "port": 8700, "capabilities": {**CAPS, "backend": "evil", "device_name": "x" * 500, "vram_gb": "lots"}})
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        caps = server_state.nodes["joiner"]["capabilities"]
        self.assertNotIn("backend", caps)
        self.assertEqual(len(caps["device_name"]), 120)
        self.assertNotIn("vram_gb", caps)
        r = self.post("/api/poll", {"name": "legacy", "slot": 0, "device": "cpu", "protocol": 2})
        self.assertEqual(r.status_code, 200)
        self.assertNotIn("capabilities", server_state.nodes["legacy"])

    def test_device_preference_change_refreshes_capabilities_and_reports_errors(self):
        import vulkan_backend
        with Backends(), mock.patch.object(vulkan_backend, "physical_indices", return_value=[0]), \
             mock.patch.object(vulkan_backend, "extension", return_value=SimpleNamespace(
                device_count=lambda: 1, get_device_name=lambda _: "Radeon 780M",
                get_device_properties=lambda _: SimpleNamespace(total_memory=4*1024**3))):
            cpu = self.post("/api/hardware", {"device": "cpu"}).get_json()
            self.assertEqual(cpu["capabilities"]["backend"], "cpu")
            self.assertIn("vulkan", cpu["available_backends"])
            vk = self.post("/api/hardware", {"device": "vulkan:0"}).get_json()
            self.assertEqual(vk["resolved_device"], "vulkan:0")
            self.assertEqual(vk["capabilities"]["backend"], "vulkan")
            self.assertEqual(vk["capabilities"]["device_name"], "Radeon 780M")
            roles = self.client.get("/api/roles", headers=self.headers).get_json()
            self.assertEqual(roles["capabilities"]["backend"], "vulkan")
            bad = self.post("/api/hardware", {"device": "vulkan:1"}).get_json()
            self.assertIsNone(bad["resolved_device"])
            self.assertIn("device_error", bad["capabilities"])
            self.assertNotIn("backend", bad["capabilities"])
            auto = self.post("/api/hardware", {"device": "auto"}).get_json()
            self.assertEqual(auto["resolved_device"], "vulkan:0")

    def test_worker_device_change_drops_stale_legacy_capabilities(self):
        self.post("/api/poll", {"name":"worker", "device":"cpu", "protocol":3,
                               "capabilities":{"backend":"cpu","device":"cpu"}})
        self.post("/api/poll", {"name":"worker", "device":"vulkan:0", "protocol":3})
        self.assertNotIn("capabilities", server_state.nodes["worker"])
        self.post("/api/poll", {"name":"worker", "device":"vulkan:0", "protocol":7,
            "capabilities":{"backend":"vulkan","device":"vulkan:0","device_preference":"auto",
                            "device_name":"Radeon 780M","available_backends":["vulkan","cpu"]}})
        caps = self.client.get("/api/state", headers=self.headers).get_json()["nodes"]["worker"]["capabilities"]
        self.assertEqual(caps["backend"],"vulkan")
        self.assertEqual(caps["device_preference"],"auto")

    def test_hardware_endpoints(self):
        r = self.client.get("/api/hardware", headers=self.headers)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()["hardware"]["merge_device"], "auto")
        r = self.post("/api/hardware", {"precision": "bf16", "merge_device": "cuda:0"})
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        self.assertEqual(config.load()["hardware"], {"device": "auto", "precision": "bf16", "merge_device": "cuda:0"})
        r = self.post("/api/hardware", {"hardware": {"device": "xpu"}})
        self.assertEqual(r.get_json()["hardware"]["device"], "xpu")
        self.assertEqual(self.post("/api/hardware", {"precision": "fp8"}).status_code, 400)

        roles = self.client.get("/api/roles", headers=self.headers).get_json()
        self.assertEqual(roles["hardware"]["precision"], "bf16")
        r = self.post("/api/roles", {"coordinator": True, "worker": True, "target": "local", "device": "cuda:1", "precision": "fp16", "merge_device": "cpu"})
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        self.assertEqual(r.get_json()["roles"]["device"], "cuda:1")
        self.assertEqual(config.load()["hardware"], {"device": "cuda:1", "precision": "fp16", "merge_device": "cpu"})
        self.assertEqual(self.post("/api/roles", {"coordinator": True, "worker": True, "target": "local", "device": "tpu"}).status_code, 400)
        # Legacy roles POST without hardware fields keeps precision/merge_device.
        r = self.post("/api/roles", {"coordinator": True, "worker": True, "target": "local", "device": "cpu"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(config.load()["hardware"], {"device": "cpu", "precision": "fp16", "merge_device": "cpu"})

        cfg = self.client.get("/api/config", headers=self.headers).get_json()
        r = self.post("/api/config", {"hardware": {"merge_device": "auto", "precision": "auto"}})
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        self.assertEqual(r.get_json()["hardware"]["precision"], "auto")
        self.assertEqual(r.get_json()["network"]["port"], cfg["network"]["port"])
        # Flat legacy network POST still works and leaves hardware untouched.
        net = cfg["network"]
        r = self.post("/api/config", {"bind_host": net["bind_host"], "port": net["port"], "advertise_host": net["advertise_host"], "wan_ip": "", "masterservers": []})
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        self.assertEqual(config.load()["hardware"]["device"], "cpu")
        self.assertEqual(self.post("/api/config", {"hardware": {"device": "nope"}}).status_code, 400)

    def test_job_carries_precision(self):
        server_state.settings["hardware"]["precision"] = "bf16"
        corpus = (b"TensorNets hardware test corpus. " * 2000)
        (self.root / "corpus.txt").write_bytes(corpus)
        server_state.settings["workers"]["w"] = {"slot": None, "enabled": True}
        self.post("/api/poll", {"name": "w", "slot": None, "device": "cpu", "protocol": 7, "capabilities": CAPS})
        r = self.post("/api/start", {"type": "trunk", "node": "w"})
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        r = self.post("/api/poll", {"name": "w", "slot": None, "device": "cpu", "protocol": 7})
        job = r.get_json()["job"]
        self.assertEqual(job["precision"], "bf16")


class MergeDeviceTest(ApiTestBase):
    def _prepare(self):
        t = config.validate_training({"model": {"d_model": 32, "n_layers": 1, "n_heads": 2, "ctx_len": 32},
                                      "experts": [{"name": "a", "width": 16}, {"name": "b", "width": 24}],
                                      "hyperparameters": {"eval_rounds": 2, "steps": {"router": 2}}})
        server_state.settings["training"] = t
        (self.root / "corpus.txt").write_bytes(b"merge device test corpus text " * 400)
        rid, rdir, _ = server_training.ensure_active_run()
        core.seed_all(0)
        (rdir / "trunk.pt").write_bytes(core.pack(core.Trunk(t), kind="trunk", run_id=rid, training=t))
        for i in range(2):
            (rdir / f"expert{i}.pt").write_bytes(core.pack(core.expert(i, t), kind="expert", slot=i, run_id=rid, training=t))
        return rid

    def test_merge_uses_merge_device_and_falls_back(self):
        rid = self._prepare()
        server_state.settings["hardware"]["merge_device"] = "cuda"
        seen = []
        orig = core.evaluate

        def spy(*a, **kw):
            seen.append(a[2])
            return orig(*a, **kw)

        with mock.patch.object(core, "evaluate", spy):
            server_training.merge(rid)
        self.assertTrue(server_state.result["status"].startswith("Done"), server_state.result)
        self.assertEqual(server_state.result["device"], "cpu")
        self.assertTrue(seen and set(seen) == {"cpu"})
        self.assertTrue((server_training.run_dir_for(rid) / "merged.safetensors").is_file())

    def test_merge_device_resolution(self):
        server_state.settings["hardware"]["merge_device"] = "auto"
        self.assertEqual(server_training.merge_device()[0], core.device("auto"))
        with Backends(xpu=True):
            server_state.settings["hardware"]["merge_device"] = "xpu"
            self.assertEqual(server_training.merge_device()[0], "xpu")


class NodeAndSetupTest(unittest.TestCase):
    def test_node_device_flag_accepts_all_backends(self):
        out = subprocess.run([PY, "node.py", "--help"], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(out.returncode, 0)
        self.assertNotIn("{auto,cpu}", out.stdout)
        r = subprocess.run([PY, "node.py", "http://127.0.0.1:9", "--device", "cuda", "--once"], cwd=ROOT,
                           env={**os.environ, "TN_TOKEN": "x" * 20}, capture_output=True, text=True, timeout=60)
        if not torch.cuda.is_available():
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("not available", r.stderr)
        r = subprocess.run([PY, "node.py", "http://127.0.0.1:9", "--device", "tpu", "--once"], cwd=ROOT,
                           env={**os.environ, "TN_TOKEN": "x" * 20}, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 2)
        self.assertIn("Unknown device", r.stderr)

    def test_setup_syntax_and_detection(self):
        r = subprocess.run(["bash", "-n", "setup.sh"], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        r = subprocess.run(["bash", "setup.sh", "--detect-torch-backend"], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn(r.stdout.strip(), ("cpu", "cuda", "rocm", "xpu", "mps", "vulkan"))
        r = subprocess.run(["bash", "setup.sh", "--torch-backend", "tpu"], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)
        self.assertIn("--torch-backend", subprocess.run(["bash", "setup.sh", "--help"], cwd=ROOT, capture_output=True, text=True).stdout)

    def test_setup_detects_nvidia_with_fake_nvidia_smi(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "nvidia-smi"
            fake.write_text("#!/bin/sh\necho 'GPU 0: Fake NVIDIA (UUID: GPU-0)'\n")
            fake.chmod(0o755)
            # Pin the free-disk probe so hosts with < 8 GB free still exercise CUDA detection.
            env = {
                **os.environ,
                "PATH": tmp + os.pathsep + os.environ["PATH"],
                "TENSORNETS_ASSUME_FREE_DISK_GB": "50",
            }
            r = subprocess.run(["bash", "setup.sh", "--detect-torch-backend"], cwd=ROOT, env=env, capture_output=True, text=True)
            self.assertEqual(r.stdout.strip(), "cuda")

    def test_disk_free_override_is_optional_and_defaults_to_real_usage(self):
        import hardware

        real = shutil.disk_usage(ROOT)
        env = {k: v for k, v in os.environ.items() if k != "TENSORNETS_ASSUME_FREE_DISK_GB"}
        with mock.patch.dict(os.environ, env, clear=True):
            disk = hardware.probe_disk(ROOT)
        self.assertAlmostEqual(disk["free_gib"], round(real.free / (1024 ** 3), 2), places=1)
        self.assertAlmostEqual(disk["total_gib"], round(real.total / (1024 ** 3), 2), places=1)

        with mock.patch.dict(os.environ, {"TENSORNETS_ASSUME_FREE_DISK_GB": "50"}):
            self.assertEqual(hardware.probe_disk(ROOT)["free_gib"], 50.0)
        # Invalid or negative overrides are ignored and the real disk usage is used.
        for bad in ("", "lots", "-3", "nan", "inf"):
            with mock.patch.dict(os.environ, {"TENSORNETS_ASSUME_FREE_DISK_GB": bad}):
                self.assertAlmostEqual(hardware.probe_disk(ROOT)["free_gib"], round(real.free / (1024 ** 3), 2), places=1)

    def test_setup_nvidia_detection_falls_back_to_cpu_when_disk_is_low(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "nvidia-smi"
            fake.write_text("#!/bin/sh\necho 'GPU 0: Fake NVIDIA (UUID: GPU-0)'\n")
            fake.chmod(0o755)
            env = {
                **os.environ,
                "PATH": tmp + os.pathsep + os.environ["PATH"],
                "TENSORNETS_ASSUME_FREE_DISK_GB": "2",
            }
            r = subprocess.run(["bash", "setup.sh", "--detect-torch-backend"], cwd=ROOT, env=env, capture_output=True, text=True)
            self.assertEqual(r.stdout.strip(), "cpu")

    def test_ui_has_hardware_controls(self):
        combined = (ROOT / "ui.html").read_text(encoding="utf-8") + "\n" + (ROOT / "assets" / "app.js").read_text(encoding="utf-8")
        for needle in ('id="role-precision"', 'id="role-merge-device"', 'value="xpu"', 'value="mps"', "workerHardware"):
            self.assertIn(needle, combined)


if __name__ == "__main__":
    unittest.main()
