"""Phase 9 tests: stdlib hardware audit, rootless setup.sh installer, tns CLI, and First-Run Wizard + UI parity."""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
import hardware


def _base_probes(
    *,
    system="Linux",
    arch="x86_64",
    cores=8,
    ram_gib=16.0,
    disk_free_gib=50.0,
    nvidia=None,
    amd=None,
    intel_vulkan=None,
    apple_mps=None,
):
    return {
        "os": {"system": system, "distro": "Test Linux", "arch": arch, "python_version": "3.12.0"},
        "cpu": {"model": "Test CPU", "logical_cores": cores, "physical_cores": max(1, cores // 2), "avx2": True, "avx512": False, "neon": arch == "arm64"},
        "ram": {"total_mib": int(ram_gib * 1024), "available_mib": int(ram_gib * 768), "total_gib": ram_gib, "available_gib": ram_gib * 0.75},
        "disk": {"path": "/tmp/tn", "checked_path": "/tmp", "total_gib": 200.0, "free_gib": disk_free_gib},
        "nvidia": nvidia or {"present": False, "driver_usable": False, "cuda_version": None, "gpus": []},
        "amd": amd or {"present": False, "kfd_exists": False, "kfd_accessible": False, "rocm_installed": False, "rocm_version": None, "gpus": []},
        "intel_vulkan": intel_vulkan or {"vulkan_available": False, "vulkan_devices": [], "intel_xpu_capable": False, "intel_gpus": []},
        "apple_mps": apple_mps or {"available": False},
    }


class HardwareAuditDecisionMatrixTest(unittest.TestCase):
    def test_rtx_2070_super_8gb_recommends_cuda(self):
        probes = _base_probes(
            disk_free_gib=40.0,
            nvidia={
                "present": True,
                "driver_usable": True,
                "cuda_version": "12.4",
                "gpus": [{"name": "GeForce RTX 2070 SUPER", "vram_mib": 8192, "compute_cap": 7.5, "driver_version": "550.54"}],
            },
        )
        rep = hardware.audit_hardware(probes=probes)
        rec = rep["recommendation"]
        self.assertEqual(rec["backend"], "cuda")
        self.assertEqual(rec["preset"], "desktop-gpu")
        self.assertEqual(rec["device_pref"], "cuda")
        self.assertFalse(rec["warnings"])

    def test_low_vram_2gb_nvidia_falls_back_to_cpu(self):
        probes = _base_probes(
            disk_free_gib=40.0,
            nvidia={
                "present": True,
                "driver_usable": True,
                "cuda_version": "12.2",
                "gpus": [{"name": "GeForce MX250", "vram_mib": 2048, "compute_cap": 6.1, "driver_version": "535.10"}],
            },
        )
        rep = hardware.audit_hardware(probes=probes)
        rec = rep["recommendation"]
        self.assertEqual(rec["backend"], "cpu")
        self.assertTrue(any("VRAM" in r for r in rec["reasons"]), rec["reasons"])

    def test_low_disk_nvidia_falls_back_to_cpu(self):
        probes = _base_probes(
            disk_free_gib=4.5,
            nvidia={
                "present": True,
                "driver_usable": True,
                "cuda_version": "12.4",
                "gpus": [{"name": "GeForce RTX 3080", "vram_mib": 10240, "compute_cap": 8.6, "driver_version": "550.54"}],
            },
        )
        rep = hardware.audit_hardware(probes=probes)
        rec = rep["recommendation"]
        self.assertEqual(rec["backend"], "cpu")
        self.assertTrue(any("disk" in r.lower() for r in rec["reasons"]), rec["reasons"])

    def test_amd_rocm_ready_recommends_rocm(self):
        probes = _base_probes(
            disk_free_gib=50.0,
            amd={
                "present": True,
                "kfd_exists": True,
                "kfd_accessible": True,
                "rocm_installed": True,
                "rocm_version": "6.3.0",
                "gpus": [{"name": "Radeon RX 7900 XTX", "vram_mib": 24576, "arch": "gfx1100"}],
            },
        )
        rep = hardware.audit_hardware(probes=probes)
        rec = rep["recommendation"]
        self.assertEqual(rec["backend"], "rocm")
        self.assertEqual(rec["preset"], "modern-200m")

    def test_amd_without_kfd_or_rocm_falls_back_to_cpu(self):
        probes = _base_probes(
            disk_free_gib=50.0,
            amd={
                "present": True,
                "kfd_exists": False,
                "kfd_accessible": False,
                "rocm_installed": False,
                "rocm_version": None,
                "gpus": [{"name": "Radeon Vega 8", "vram_mib": 2048, "arch": None}],
            },
        )
        rep = hardware.audit_hardware(probes=probes)
        rec = rep["recommendation"]
        self.assertEqual(rec["backend"], "cpu")
        self.assertTrue(any("/dev/kfd" in r for r in rec["reasons"]), rec["reasons"])

    def test_intel_laptop_8gb_ram_cpu_only(self):
        probes = _base_probes(cores=4, ram_gib=8.0, disk_free_gib=25.0)
        rep = hardware.audit_hardware(probes=probes)
        rec = rep["recommendation"]
        self.assertEqual(rec["backend"], "cpu")
        self.assertEqual(rec["preset"], "laptop-cpu")
        self.assertEqual(rec["role"], "coordinator")

    def test_vulkan_igpu_notes_vulkan_with_cpu_wheel(self):
        probes = _base_probes(
            cores=8,
            ram_gib=16.0,
            disk_free_gib=40.0,
            intel_vulkan={
                "vulkan_available": True,
                "vulkan_devices": ["Intel(R) Iris(R) Xe Graphics"],
                "intel_xpu_capable": False,
                "intel_gpus": ["Intel Iris Xe Graphics"],
            },
        )
        rep = hardware.audit_hardware(probes=probes)
        rec = rep["recommendation"]
        self.assertEqual(rec["backend"], "cpu")
        self.assertTrue(rec["vulkan_available"])
        self.assertTrue(any("Vulkan" in r for r in rec["reasons"]), rec["reasons"])

    def test_hardware_cli_stdlib_only(self):
        r = subprocess.run([PY, "-S", str(ROOT / "hardware.py"), "--json"], capture_output=True, text=True, timeout=20)
        self.assertEqual(r.returncode, 0, r.stderr)
        data = json.loads(r.stdout)
        self.assertIn("recommendation", data)
        self.assertIn(data["recommendation"]["backend"], ("cpu", "cuda", "rocm", "xpu", "mps", "vulkan"))


class SetupShRootlessInstallerTest(unittest.TestCase):
    def test_syntax_and_help(self):
        for script in ("setup.sh", "tns"):
            r = subprocess.run(["bash", "-n", script], cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, f"{script}: {r.stderr}")
        h = subprocess.run(["bash", "setup.sh", "--help"], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(h.returncode, 0)
        for flag in ("--prefix", "--bin-dir", "--backend", "--torch-backend", "--dev", "--dry-run", "--uninstall", "--skip-wizard", "--no-systemd"):
            self.assertIn(flag, h.stdout)

    def test_dry_run_has_zero_side_effects(self):
        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp) / "app"
            bin_dir = Path(tmp) / "bin"
            cfg_dir = Path(tmp) / "cfg"
            r = subprocess.run(
                ["bash", "setup.sh", "--dry-run", "--prefix", str(prefix), "--bin-dir", str(bin_dir), "--config-dir", str(cfg_dir)],
                cwd=ROOT,
                env={**os.environ, "PYTHON": PY},
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("DRY RUN", r.stdout)
            self.assertIn("TensorNets Hardware Audit", r.stdout)
            self.assertFalse(prefix.exists())
            self.assertFalse(bin_dir.exists())
            self.assertFalse(cfg_dir.exists())

    def test_rootless_prefix_shim_install_and_uninstall(self):
        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp) / "install_prefix"
            bin_dir = Path(tmp) / "local_bin"
            cfg_dir = Path(tmp) / "config_dir"
            env = {**os.environ, "PYTHON": PY, "XDG_CONFIG_HOME": str(Path(tmp) / "xdg")}
            r = subprocess.run(
                [
                    "bash", "setup.sh",
                    "--prefix", str(prefix),
                    "--bin-dir", str(bin_dir),
                    "--config-dir", str(cfg_dir),
                    "--no-install",
                    "--no-systemd",
                    "--no-path",
                    "--non-interactive",
                ],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            shim = bin_dir / "tns"
            self.assertTrue(shim.is_file())
            self.assertTrue(os.access(shim, os.X_OK))
            self.assertTrue((prefix / "cli.py").is_file())
            self.assertTrue((prefix / "hardware.py").is_file())

            # Run installed tns shim
            hw_r = subprocess.run([str(shim), "hardware", "--json"], env=env, capture_output=True, text=True, timeout=20)
            self.assertEqual(hw_r.returncode, 0, hw_r.stderr)
            hw_data = json.loads(hw_r.stdout)
            self.assertIn("recommendation", hw_data)

            # Uninstall cleanly
            un_r = subprocess.run(
                ["bash", "setup.sh", "--uninstall", "--prefix", str(prefix), "--bin-dir", str(bin_dir)],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(un_r.returncode, 0, un_r.stderr)
            self.assertFalse(shim.exists())
            self.assertFalse(prefix.exists())


class TnsCliTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "tn_cli"
        self.root.mkdir()
        for source in (*ROOT.glob("*.py"), ROOT / "tns"):
            shutil.copy2(source, self.root / source.name)
        shutil.copytree(ROOT / "tensornets", self.root / "tensornets", ignore=shutil.ignore_patterns("__pycache__"))
        self.env = {**os.environ, "TENSORNETS_PYTHON": PY, "TENSORNETS_HOME": str(self.root)}

    def tearDown(self):
        self.tmp.cleanup()

    def run_tns(self, *args):
        return subprocess.run([str(self.root / "tns"), *args], cwd=self.root, env=self.env, capture_output=True, text=True, timeout=30)

    def test_tns_help_hardware_doctor_init_config_status(self):
        r = self.run_tns("--help")
        self.assertEqual(r.returncode, 0, r.stderr)
        for cmd in ("init", "wizard", "hardware", "doctor", "start", "stop", "restart", "status", "logs", "config", "radar", "firewall", "agent", "train", "update", "uninstall"):
            self.assertIn(cmd, r.stdout)

        hw = self.run_tns("hardware", "--json")
        self.assertEqual(hw.returncode, 0, hw.stderr)
        self.assertIn("recommendation", json.loads(hw.stdout))

        init = self.run_tns(
            "init",
            "--non-interactive",
            "--name", "cli-test-rig",
            "--role", "coordinator",
            "--preset", "laptop-cpu",
            "--firewall", "auto_lan",
            "--max-peers", "12",
            "--json",
        )
        self.assertEqual(init.returncode, 0, init.stderr)
        summary = json.loads(init.stdout)
        self.assertTrue(summary["setup_completed"])
        self.assertEqual(summary["instance"]["name"], "cli-test-rig")
        self.assertEqual(summary["preset"], "laptop-cpu")
        self.assertEqual(summary["firewall"]["mode"], "auto_lan")
        self.assertEqual(summary["firewall"]["max_peers"], 12)

        doc = self.run_tns("doctor", "--json")
        self.assertEqual(doc.returncode, 0, doc.stderr)
        doc_data = json.loads(doc.stdout)
        self.assertIn(doc_data["status"], ("ok", "warn"))
        self.assertTrue(any(c["name"] == "config" and c["status"] == "ok" for c in doc_data["checks"]))

        get_p = self.run_tns("config", "get", "training.preset")
        self.assertEqual(get_p.returncode, 0, get_p.stderr)
        self.assertEqual(get_p.stdout.strip(), "laptop-cpu")

        st = self.run_tns("status", "--json")
        self.assertEqual(st.returncode, 0, st.stderr)
        st_data = json.loads(st.stdout)
        self.assertTrue(st_data["setup_completed"])
        self.assertEqual(st_data["instance"]["name"], "cli-test-rig")


class WizardApiAndUiParityTest(unittest.TestCase):
    def test_wizard_and_hardware_audit_api(self):
        import server
        import server_state
        orig_state = (config.STATE, config.CONFIG, config.TOKEN_FILE, server_state.TOKEN, server_state.RUN, server_state.active_run_id)
        with tempfile.TemporaryDirectory() as tmp:
            st = Path(tmp) / ".tensornets"
            run_dir = Path(tmp) / "run"
            run_dir.mkdir()
            config.STATE = st
            config.CONFIG = st / "config.json"
            config.TOKEN_FILE = st / "token"
            server_state.RUN = run_dir
            server_state.active_run_id = None
            try:
                tok = config.token()
                server_state.TOKEN = tok
                fresh = config.defaults()
                config.save(fresh)
                with server_state.lock:
                    server_state.settings.clear()
                    server_state.settings.update(config.load())

                client = server.app.test_client()
                hdr = {"X-Token": tok}

                # Unauthenticated rejected
                self.assertEqual(client.get("/api/hardware/audit").status_code, 403)
                self.assertEqual(client.get("/api/wizard").status_code, 403)

                # Hardware audit
                r_hw = client.get("/api/hardware/audit", headers=hdr)
                self.assertEqual(r_hw.status_code, 200)
                hw = r_hw.get_json()
                self.assertIn("recommendation", hw)

                # Initial wizard state
                r_w = client.get("/api/wizard", headers=hdr)
                self.assertEqual(r_w.status_code, 200)
                w = r_w.get_json()
                self.assertFalse(w["setup_completed"])
                self.assertIn("presets", w)
                self.assertIn("hardware_audit", w)

                # Complete wizard
                r_done = client.post(
                    "/api/wizard/complete",
                    headers=hdr,
                    json={
                        "instance_name": "wizard-rig",
                        "role": "coordinator",
                        "preset": "laptop-cpu",
                        "device": "cpu",
                        "firewall": {"mode": "auto_lan", "max_peers": 16, "lan_discovery": True},
                    },
                )
                self.assertEqual(r_done.status_code, 200, r_done.get_json())
                done = r_done.get_json()
                self.assertTrue(done["setup_completed"])
                self.assertEqual(done["instance"]["name"], "wizard-rig")
                self.assertEqual(done["preset"], "laptop-cpu")
                self.assertEqual(done["firewall"]["mode"], "auto_lan")

                # Persisted on disk
                saved = config.load()
                self.assertTrue(saved["setup_completed"])
                self.assertEqual(saved["instance"]["name"], "wizard-rig")
                self.assertEqual(saved["training"]["preset"], "laptop-cpu")
            finally:
                config.STATE, config.CONFIG, config.TOKEN_FILE, server_state.TOKEN, server_state.RUN, server_state.active_run_id = orig_state
                with server_state.lock:
                    server_state.settings.clear()
                    server_state.settings.update(config.load())

    def test_ui_wizard_parity_and_js_syntax(self):
        html = (ROOT / "ui.html").read_text(encoding="utf-8")
        js = (ROOT / "assets" / "app.js").read_text(encoding="utf-8")
        combined = html + "\n" + js
        for needle in (
            'id="wizard-modal"',
            'id="wiz-step-1"',
            'id="wiz-step-2"',
            'id="wiz-step-3"',
            'id="wiz-step-4"',
            'id="wiz-step-5"',
            'id="open-wizard-btn"',
            'id="hardware-audit-card"',
            'id="instance-name"',
            'id="instance-id-pill"',
            "/api/hardware/audit",
            "/api/wizard",
            "/api/wizard/complete",
        ):
            self.assertIn(needle, combined)
        # Ensure Network & Federation remain unified in the sidebar
        self.assertIn('data-page="network"', html)
        self.assertNotIn('data-page="federation"', html)

        # Verify JS syntax with node --check
        self.assertIn('<script src="/assets/app.js"></script>', html)
        if shutil.which("node"):
            r = subprocess.run(["node", "--check", str(ROOT / "assets" / "app.js")], capture_output=True, text=True, timeout=20)
            self.assertEqual(r.returncode, 0, f"assets/app.js syntax error: {r.stderr}")



class TnsStartOutputAndTokenTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "tn_cli"
        self.root.mkdir()
        for source in (*ROOT.glob("*.py"), ROOT / "tns"):
            shutil.copy2(source, self.root / source.name)
        shutil.copytree(ROOT / "tensornets", self.root / "tensornets", ignore=shutil.ignore_patterns("__pycache__"))
        self.env = {**os.environ, "TENSORNETS_PYTHON": PY, "TENSORNETS_HOME": str(self.root)}

    def tearDown(self):
        self.tmp.cleanup()

    def run_tns(self, *args):
        return subprocess.run([str(self.root / "tns"), *args], cwd=self.root, env=self.env, capture_output=True, text=True, timeout=30)

    def test_tns_token_prints_instance_and_broker_tokens(self):
        tok = self.run_tns("token")
        self.assertEqual(tok.returncode, 0, tok.stderr)
        token_file = self.root / ".tensornets" / "token"
        self.assertTrue(token_file.is_file())
        self.assertEqual(tok.stdout.strip(), token_file.read_text(encoding="utf-8").strip())
        self.assertEqual(len(tok.stdout.strip().splitlines()), 1)

        broker = self.run_tns("token", "--broker")
        self.assertEqual(broker.returncode, 0, broker.stderr)
        broker_file = self.root / ".tensornets" / "broker_token"
        self.assertTrue(broker_file.is_file())
        self.assertEqual(broker.stdout.strip(), broker_file.read_text(encoding="utf-8").strip())
        self.assertNotEqual(broker.stdout.strip(), tok.stdout.strip())

        path = self.run_tns("token", "--path")
        self.assertEqual(path.returncode, 0, path.stderr)
        self.assertEqual(Path(path.stdout.strip()).resolve(), token_file.resolve())
        self.assertNotIn(tok.stdout.strip(), path.stdout)

        js = self.run_tns("token", "--broker", "--json")
        self.assertEqual(js.returncode, 0, js.stderr)
        payload = json.loads(js.stdout)
        self.assertEqual(payload["token"], broker.stdout.strip())
        self.assertEqual(Path(payload["path"]).resolve(), broker_file.resolve())

        help_r = self.run_tns("--help")
        self.assertEqual(help_r.returncode, 0, help_r.stderr)
        self.assertIn("token", help_r.stdout)

    def _isolated_cli(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("tn_cli_under_test", self.root / "cli.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        state = self.root / ".tensornets"
        state.mkdir(exist_ok=True)
        mod.config.ROOT = self.root
        mod.config.STATE = state
        mod.config.CONFIG = state / "config.json"
        mod.config.TOKEN_FILE = state / "token"
        mod.config.BROKER_TOKEN_FILE = state / "broker_token"
        mod.SERVICE_PID_FILE = state / "service.pid"
        mod.SERVICE_LOG_FILE = state / "service.log"
        cfg = mod.config.defaults()
        cfg["network"]["bind_host"] = "127.0.0.1"
        cfg["network"]["advertise_host"] = "127.0.0.1"
        cfg["network"]["port"] = 8700
        mod.config.save(cfg)
        mod._systemd_unit_path = lambda: self.root / "no-such-tensornets.service"
        mod._systemd_user_available = lambda: False
        return mod

    def _start(self, mod, role, poll_rc=None, log_lines=None):
        import io
        from contextlib import redirect_stderr, redirect_stdout
        from types import SimpleNamespace
        from unittest import mock

        if log_lines:
            mod.SERVICE_LOG_FILE.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

        proc = mock.Mock()
        proc.pid = 4242
        proc.poll.return_value = poll_rc
        args = SimpleNamespace(role=role, host=None, port=None, foreground=False, daemon=True)
        out, err = io.StringIO(), io.StringIO()
        with mock.patch("subprocess.Popen", return_value=proc) as popen, mock.patch.object(mod.time, "sleep", return_value=None):
            with redirect_stdout(out), redirect_stderr(err):
                rc = mod.cmd_start(args)
        return rc, out.getvalue(), err.getvalue(), popen

    def test_cmd_start_worker_launches_server_and_prints_panel(self):
        mod = self._isolated_cli()
        rc, out, err, popen = self._start(mod, "worker")
        self.assertEqual(rc, 0, err)
        self.assertTrue(popen.called)
        self.assertIn("server.py", popen.call_args[0][0][-1])
        self.assertIn("Panel : http://127.0.0.1:8700", out)
        self.assertIn(f"  Token : {mod.config.token()}", out)
        self.assertNotIn("Worker-only mode has no Web UI", out)
        self.assertTrue(mod.SERVICE_PID_FILE.is_file())

    def test_cmd_start_coordinator_prints_panel(self):
        mod = self._isolated_cli()
        rc, out, err, popen = self._start(mod, "coordinator")
        self.assertEqual(rc, 0, err)
        self.assertTrue(popen.called)
        self.assertIn("Panel : http://127.0.0.1:8700", out)
        self.assertNotIn("Worker RPC", out)

    def test_cmd_start_broker_launches_server_and_prints_panel(self):
        mod = self._isolated_cli()
        rc, out, err, popen = self._start(mod, "broker")
        self.assertEqual(rc, 0, err)
        self.assertIn("server.py", popen.call_args[0][0][-1])
        self.assertIn("Panel : http://127.0.0.1:8700", out)
        self.assertIn(f"  Broker Token : {mod.config.broker_token()}", out)

    def test_cmd_start_detects_immediate_exit(self):
        mod = self._isolated_cli()
        lines = [f"boot line {i}" for i in range(20)]
        rc, out, err, popen = self._start(mod, "worker", poll_rc=1, log_lines=lines)
        self.assertEqual(rc, 1)
        self.assertFalse(mod.SERVICE_PID_FILE.exists())
        self.assertIn("Failed to start TensorNets (worker): exited immediately with code 1.", err)
        self.assertIn("boot line 19", err)
        self.assertNotIn("boot line 4", err)
        self.assertNotIn("Started TensorNets", out)

    def test_init_worker_summary_uses_panel_url(self):
        init = self.run_tns("init", "--non-interactive", "--role", "worker", "--preset", "laptop-cpu")
        self.assertEqual(init.returncode, 0, init.stderr)
        self.assertIn("Panel    :", init.stdout)
        self.assertNotIn("Worker-only mode has no Web UI", init.stdout)
        js = self.run_tns("init", "--non-interactive", "--role", "worker", "--preset", "laptop-cpu", "--json")
        self.assertEqual(js.returncode, 0, js.stderr)
        self.assertIn("panel_url", json.loads(js.stdout))




class TnsStartTokenOutputTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "tn_cli"
        self.root.mkdir()
        for source in (*ROOT.glob("*.py"), ROOT / "tns"):
            shutil.copy2(source, self.root / source.name)
        shutil.copytree(ROOT / "tensornets", self.root / "tensornets", ignore=shutil.ignore_patterns("__pycache__"))
        self.env = {**os.environ, "TENSORNETS_PYTHON": PY, "TENSORNETS_HOME": str(self.root)}

    def tearDown(self):
        self.tmp.cleanup()

    def run_tns(self, *args):
        return subprocess.run([str(self.root / "tns"), *args], cwd=self.root, env=self.env, capture_output=True, text=True, timeout=30)

    def test_tns_token_prints_instance_and_broker_tokens(self):
        tok = self.run_tns("token")
        self.assertEqual(tok.returncode, 0, tok.stderr)
        token_file = self.root / ".tensornets" / "token"
        self.assertTrue(token_file.is_file())
        self.assertEqual(tok.stdout.strip(), token_file.read_text(encoding="utf-8").strip())
        self.assertEqual(len(tok.stdout.strip().splitlines()), 1)

        broker = self.run_tns("token", "--broker")
        self.assertEqual(broker.returncode, 0, broker.stderr)
        broker_file = self.root / ".tensornets" / "broker_token"
        self.assertTrue(broker_file.is_file())
        self.assertEqual(broker.stdout.strip(), broker_file.read_text(encoding="utf-8").strip())
        self.assertNotEqual(broker.stdout.strip(), tok.stdout.strip())

        path = self.run_tns("token", "--path")
        self.assertEqual(path.returncode, 0, path.stderr)
        self.assertEqual(Path(path.stdout.strip()).resolve(), token_file.resolve())
        self.assertNotIn(tok.stdout.strip(), path.stdout)

        js = self.run_tns("token", "--broker", "--json")
        self.assertEqual(js.returncode, 0, js.stderr)
        payload = json.loads(js.stdout)
        self.assertEqual(payload["token"], broker.stdout.strip())
        self.assertEqual(Path(payload["path"]).resolve(), broker_file.resolve())

        help_r = self.run_tns("--help")
        self.assertEqual(help_r.returncode, 0, help_r.stderr)
        self.assertIn("token", help_r.stdout)

    def _isolated_cli(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("tn_cli_under_test", self.root / "cli.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        state = self.root / ".tensornets"
        state.mkdir(exist_ok=True)
        mod.config.ROOT = self.root
        mod.config.STATE = state
        mod.config.CONFIG = state / "config.json"
        mod.config.TOKEN_FILE = state / "token"
        mod.config.BROKER_TOKEN_FILE = state / "broker_token"
        mod.SERVICE_PID_FILE = state / "service.pid"
        mod.SERVICE_LOG_FILE = state / "service.log"
        cfg = mod.config.defaults()
        cfg["network"]["bind_host"] = "127.0.0.1"
        cfg["network"]["advertise_host"] = "127.0.0.1"
        cfg["network"]["port"] = 8700
        mod.config.save(cfg)
        mod._systemd_unit_path = lambda: self.root / "no-such-tensornets.service"
        mod._systemd_user_available = lambda: False
        return mod

    def _start(self, mod, role, poll_rc=None, log_lines=None):
        import io
        from contextlib import redirect_stderr, redirect_stdout
        from types import SimpleNamespace
        from unittest import mock

        if log_lines:
            mod.SERVICE_LOG_FILE.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

        proc = mock.Mock()
        proc.pid = 4242
        proc.poll.return_value = poll_rc
        args = SimpleNamespace(role=role, host=None, port=None, foreground=False, daemon=True)
        out, err = io.StringIO(), io.StringIO()
        with mock.patch("subprocess.Popen", return_value=proc) as popen, mock.patch.object(mod.time, "sleep", return_value=None):
            with redirect_stdout(out), redirect_stderr(err):
                rc = mod.cmd_start(args)
        return rc, out.getvalue(), err.getvalue(), popen

    def test_cmd_start_coordinator_prints_token(self):
        mod = self._isolated_cli()
        rc, out, err, popen = self._start(mod, "coordinator")
        self.assertEqual(rc, 0, err)
        self.assertIn("Panel : http://127.0.0.1:8700", out)
        self.assertIn(f"  Token : {mod.config.token()}", out)

    def test_cmd_start_broker_prints_panel_and_broker_tokens(self):
        mod = self._isolated_cli()
        rc, out, err, popen = self._start(mod, "broker")
        self.assertEqual(rc, 0, err)
        self.assertIn("Panel : http://127.0.0.1:8700", out)
        self.assertIn(f"  Token : {mod.config.token()}", out)
        self.assertIn(f"  Broker Token : {mod.config.broker_token()}", out)

    def test_cmd_start_worker_prints_panel_token(self):
        mod = self._isolated_cli()
        rc, out, err, popen = self._start(mod, "worker")
        self.assertEqual(rc, 0, err)
        self.assertIn("Panel : http://127.0.0.1:8700", out)
        self.assertIn(f"  Token : {mod.config.token()}", out)

    def test_cmd_start_systemd_coordinator_prints_panel_and_token(self):
        import io
        from contextlib import redirect_stdout
        from types import SimpleNamespace
        from unittest import mock

        mod = self._isolated_cli()
        unit = self.root / "tensornets.service"
        unit.write_text("[Unit]\n", encoding="utf-8")
        mod._systemd_unit_path = lambda: unit
        mod._systemd_user_available = lambda: True
        done = subprocess.CompletedProcess(["systemctl"], 0, "", "")
        args = SimpleNamespace(role="coordinator", host=None, port=None, foreground=False, daemon=True)
        out = io.StringIO()
        with mock.patch("subprocess.run", return_value=done) as run, redirect_stdout(out):
            rc = mod.cmd_start(args)
        self.assertEqual(rc, 0)
        self.assertEqual(run.call_args[0][0][:3], ["systemctl", "--user", "start"])
        self.assertIn("via systemd", out.getvalue())
        self.assertIn("Panel : http://127.0.0.1:8700", out.getvalue())
        self.assertIn(f"  Token : {mod.config.token()}", out.getvalue())

    def test_cmd_start_already_running_coordinator_prints_token(self):
        import io
        from contextlib import redirect_stdout
        from types import SimpleNamespace

        mod = self._isolated_cli()
        mod._read_service_pid = lambda: {"pid": 4242, "role": "coordinator"}
        args = SimpleNamespace(role="coordinator", host=None, port=None, foreground=False, daemon=True)
        out = io.StringIO()
        with redirect_stdout(out):
            rc = mod.cmd_start(args)
        self.assertEqual(rc, 0)
        self.assertIn("already running (pid 4242, role=coordinator)", out.getvalue())
        self.assertIn("Panel : http://127.0.0.1:8700", out.getvalue())
        self.assertIn(f"  Token : {mod.config.token()}", out.getvalue())


GIT_ENV = {
    "GIT_AUTHOR_NAME": "TensorNets Test",
    "GIT_AUTHOR_EMAIL": "test@example.invalid",
    "GIT_COMMITTER_NAME": "TensorNets Test",
    "GIT_COMMITTER_EMAIL": "test@example.invalid",
    "GIT_CONFIG_NOSYSTEM": "1",
}


def _git(cwd, *args):
    r = subprocess.run(
        ["git", "-c", "commit.gpgsign=false", "-c", "init.defaultBranch=main", *args],
        cwd=str(cwd),
        env={**os.environ, **GIT_ENV},
        capture_output=True,
        text=True,
        timeout=60,
    )
    if r.returncode != 0:
        raise AssertionError(f"git {' '.join(args)} failed: {r.stdout}{r.stderr}")
    return r.stdout.strip()


def _snapshot_tree(root: Path):
    snap = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            snap[str(p.relative_to(root))] = p.read_bytes()
    return snap


class TnsUpdateTest(unittest.TestCase):
    def setUp(self):
        if not shutil.which("git"):
            self.skipTest("git is required")
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        # Upstream working repo with the current TensorNets sources.
        self.src = self.base / "upstream_src"
        self.src.mkdir()
        for p in ROOT.iterdir():
            if p.name in (".git", ".tensornets", "run", ".venv", "venv", "__pycache__", ".pytest_cache", "corpus", ".tensornets-install.json"):
                continue
            if p.is_dir():
                shutil.copytree(p, self.src / p.name, ignore=shutil.ignore_patterns("__pycache__"))
            else:
                shutil.copy2(p, self.src / p.name)
        _git(self.src, "init", "-q", "-b", "main")
        _git(self.src, "add", "-A")
        _git(self.src, "commit", "-q", "-m", "Initial")
        self.initial_commit = _git(self.src, "rev-parse", "HEAD")
        self.bare = self.base / "upstream.git"
        _git(self.base, "clone", "-q", "--bare", str(self.src), str(self.bare))

    def tearDown(self):
        self.tmp.cleanup()

    def publish_change(self, marker="UPDATED-BY-TEST"):
        (self.src / "ui.html").write_text((self.src / "ui.html").read_text(encoding="utf-8") + f"\n<!-- {marker} -->\n", encoding="utf-8")
        (self.src / "cli.py").write_text((self.src / "cli.py").read_text(encoding="utf-8") + f"\n# {marker}\n", encoding="utf-8")
        _git(self.src, "commit", "-q", "-am", "Change ui and cli")
        _git(self.src, "push", "-q", str(self.bare), "main")
        return _git(self.src, "rev-parse", "HEAD")

    def make_copied_install(self, with_metadata=True):
        prefix = self.base / "install_prefix"
        bin_dir = self.base / "local_bin"
        cfg_dir = self.base / "config_dir"
        env = {**os.environ, **GIT_ENV, "PYTHON": PY, "XDG_CONFIG_HOME": str(self.base / "xdg")}
        r = subprocess.run(
            ["bash", "setup.sh", "--prefix", str(prefix), "--bin-dir", str(bin_dir), "--config-dir", str(cfg_dir),
             "--no-install", "--no-systemd", "--no-path", "--non-interactive"],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertFalse((prefix / ".git").exists())
        meta_path = prefix / ".tensornets-install.json"
        self.assertTrue(meta_path.is_file(), "setup.sh must write .tensornets-install.json")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.assertEqual(meta["mode"], "copy")
        self.assertEqual(meta["branch"], "main")
        self.assertTrue(meta["source_repo"].startswith("https://"))
        self.assertNotIn("@", meta["source_repo"].split("://", 1)[1])
        self.assertEqual(meta["commit"], _git(ROOT, "rev-parse", "HEAD"))
        self.assertRegex(meta["installed_at"], r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
        # Pretend this install came from the upstream's initial commit.
        meta["commit"] = self.initial_commit
        meta["source_repo"] = str(self.bare)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if not with_metadata:
            meta_path.unlink()
        # User state that must survive updates.
        state = prefix / ".tensornets"
        state.mkdir(exist_ok=True)
        (state / "token").write_text("secret-instance-token\n", encoding="utf-8")
        (state / "config.json").write_text('{"user": "state"}\n', encoding="utf-8")
        (prefix / "run").mkdir(exist_ok=True)
        (prefix / "run" / "keep.txt").write_text("run-data\n", encoding="utf-8")
        (prefix / "corpus").mkdir(exist_ok=True)
        (prefix / "corpus" / "mine.txt").write_text("corpus\n", encoding="utf-8")
        (prefix / "training_data").mkdir(exist_ok=True)
        (prefix / "training_data" / "mine.txt").write_text("dataset\n", encoding="utf-8")
        return prefix

    def run_installed(self, prefix, *args):
        env = {**os.environ, **GIT_ENV, "TENSORNETS_PYTHON": PY}
        env.pop("TENSORNETS_HOME", None)
        return subprocess.run(
            [PY, str(prefix / "cli.py"), *args], cwd=str(prefix), env=env, capture_output=True, text=True, timeout=120,
        )

    def assert_user_state_preserved(self, prefix):
        self.assertEqual((prefix / ".tensornets" / "token").read_text(encoding="utf-8"), "secret-instance-token\n")
        self.assertEqual((prefix / ".tensornets" / "config.json").read_text(encoding="utf-8"), '{"user": "state"}\n')
        self.assertEqual((prefix / "run" / "keep.txt").read_text(encoding="utf-8"), "run-data\n")
        self.assertEqual((prefix / "corpus" / "mine.txt").read_text(encoding="utf-8"), "corpus\n")
        self.assertEqual((prefix / "training_data" / "mine.txt").read_text(encoding="utf-8"), "dataset\n")

    def _copied_install_flow(self, source):
        prefix = self.make_copied_install()
        new_commit = self.publish_change()

        before = _snapshot_tree(prefix)
        chk = self.run_installed(prefix, "update", "--check", "--source", str(source))
        self.assertEqual(chk.returncode, 0, chk.stdout + chk.stderr)
        self.assertIn("Update available", chk.stdout)
        self.assertIn(self.initial_commit, chk.stdout)
        self.assertIn(new_commit, chk.stdout)
        self.assertEqual(_snapshot_tree(prefix), before, "--check must not modify files")

        upd = self.run_installed(prefix, "update", "--no-deps", "--no-restart", "--source", str(source))
        self.assertEqual(upd.returncode, 0, upd.stdout + upd.stderr)
        self.assertIn(f"Updated TensorNets: {self.initial_commit[:7]} -> {new_commit[:7]}", upd.stdout)
        self.assertIn("UPDATED-BY-TEST", (prefix / "ui.html").read_text(encoding="utf-8"))
        self.assertIn("UPDATED-BY-TEST", (prefix / "cli.py").read_text(encoding="utf-8"))
        self.assertTrue((prefix / "tests" / "test_phase9_installer_cli_wizard.py").is_file())
        self.assertTrue((prefix / "README.md").is_file())
        self.assertTrue(os.access(prefix / "setup.sh", os.X_OK))
        self.assertTrue(os.access(prefix / "tns", os.X_OK))
        meta = json.loads((prefix / ".tensornets-install.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["commit"], new_commit)
        self.assertIn("updated_at", meta)
        self.assert_user_state_preserved(prefix)
        self.assertFalse((prefix / ".git").exists())

        again = self.run_installed(prefix, "update", "--no-deps", "--no-restart", "--source", str(source))
        self.assertEqual(again.returncode, 0, again.stdout + again.stderr)
        self.assertIn(f"Already up to date ({new_commit[:7]}).", again.stdout)
        self.assertIn("Hardware audit:", again.stdout)
        self.assertIn("migration skipped (--no-deps)", again.stdout)
        self.assert_user_state_preserved(prefix)

        chk2 = self.run_installed(prefix, "update", "--check", "--source", str(source))
        self.assertEqual(chk2.returncode, 0, chk2.stdout + chk2.stderr)
        self.assertIn("Already up to date", chk2.stdout)

    def test_copied_install_updates_from_local_bare_repo(self):
        self._copied_install_flow(self.bare)

    def test_copied_install_updates_from_local_non_bare_repo(self):
        self._copied_install_flow(self.src)

    def test_copied_install_without_metadata_falls_back_to_source_flag(self):
        prefix = self.make_copied_install(with_metadata=False)
        new_commit = self.publish_change("NO-META")
        upd = self.run_installed(prefix, "update", "--no-deps", "--no-restart", "--source", str(self.bare), "--branch", "main")
        self.assertEqual(upd.returncode, 0, upd.stdout + upd.stderr)
        self.assertIn("NO-META", (prefix / "ui.html").read_text(encoding="utf-8"))
        meta = json.loads((prefix / ".tensornets-install.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["commit"], new_commit)
        self.assertEqual(meta["source_repo"], str(self.bare))
        self.assert_user_state_preserved(prefix)

    def test_git_checkout_check_and_pull(self):
        checkout = self.base / "checkout"
        _git(self.base, "clone", "-q", "-b", "main", str(self.bare), str(checkout))
        self.assertTrue((checkout / ".git").exists())
        env = {**os.environ, **GIT_ENV, "TENSORNETS_PYTHON": PY}
        env.pop("TENSORNETS_HOME", None)

        def run_cli(*args):
            return subprocess.run([PY, str(checkout / "cli.py"), *args], cwd=str(checkout), env=env, capture_output=True, text=True, timeout=120)

        same = run_cli("update", "--check")
        self.assertEqual(same.returncode, 0, same.stdout + same.stderr)
        self.assertIn("Already up to date", same.stdout)

        new_commit = self.publish_change("GIT-CHECKOUT")
        chk = run_cli("update", "--check")
        self.assertEqual(chk.returncode, 0, chk.stdout + chk.stderr)
        self.assertIn("Update available", chk.stdout)
        self.assertIn(new_commit, chk.stdout)
        self.assertEqual(_git(checkout, "rev-parse", "HEAD"), self.initial_commit)

        upd = run_cli("update", "--no-deps", "--no-restart")
        self.assertEqual(upd.returncode, 0, upd.stdout + upd.stderr)
        self.assertIn(f"Updated TensorNets: {self.initial_commit[:7]} -> {new_commit[:7]}", upd.stdout)
        self.assertEqual(_git(checkout, "rev-parse", "HEAD"), new_commit)
        self.assertIn("GIT-CHECKOUT", (checkout / "ui.html").read_text(encoding="utf-8"))

        again = run_cli("update", "--no-deps", "--no-restart")
        self.assertEqual(again.returncode, 0, again.stdout + again.stderr)
        self.assertIn("Already up to date", again.stdout)

    def test_flat_install_upgrades_to_package_capable_bridge_then_package_source(self):
        prefix = self.make_copied_install()
        # Reproduce the actual pre-bridge file enumerator. All other code is
        # unchanged; the old process must copy the new CLI before any package
        # becomes a required import.
        old = prefix / "cli.py"
        bridge = old.read_text(encoding="utf-8")
        old.write_text(bridge.replace(
            '_UPDATE_DIRS = ("docs", "tests", "samples", "assets", "tensornets")',
            '_UPDATE_DIRS = ("docs", "tests", "samples", "assets")',
        ), encoding="utf-8")
        self.assertNotEqual(old.read_text(encoding="utf-8"), bridge)
        self.publish_change("PACKAGE-BRIDGE")
        first = self.run_installed(prefix, "update", "--no-deps", "--no-restart", "--source", str(self.bare))
        self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
        self.assertIn('"assets", "tensornets"', old.read_text(encoding="utf-8"))
        # Existing network package remains intact; newly introduced packages
        # are copied by the now package-aware updater.
        self.assertFalse((prefix / "tensornets/runtime").exists())
        self.assert_user_state_preserved(prefix)

        package = self.src / "tensornets"
        (package / "runtime").mkdir(parents=True)
        for file in ("__init__.py", "runtime/__init__.py"):
            (package / file).write_text("", encoding="utf-8")
        (package / "runtime" / "probe.py").write_text("VALUE = 42\n", encoding="utf-8")
        # A non-code asset must also travel with its owning package.
        (package / "runtime" / "template.txt").write_text("package asset", encoding="utf-8")
        # The allowlist must not copy unrelated directories.
        (self.src / "unmanaged").mkdir()
        (self.src / "unmanaged" / "user.txt").write_text("not application code", encoding="utf-8")
        # Require the nested module in the next CLI so an incomplete copy fails.
        cli = self.src / "cli.py"
        source = cli.read_text(encoding="utf-8")
        cli.write_text(source.replace('if __name__ == "__main__":',
            'from tensornets.runtime.probe import VALUE\nassert VALUE == 42\n\nif __name__ == "__main__":'),
            encoding="utf-8")
        _git(self.src, "add", "-A")
        _git(self.src, "commit", "-q", "-m", "Nested application package")
        _git(self.src, "push", "-q", str(self.bare), "main")
        second = self.run_installed(prefix, "update", "--no-deps", "--no-restart", "--source", str(self.bare))
        self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
        probe = self.run_installed(prefix, "--help")
        self.assertEqual(probe.returncode, 0, probe.stdout + probe.stderr)
        self.assertEqual((prefix / "tensornets/runtime/template.txt").read_text(), "package asset")
        self.assertFalse((prefix / "unmanaged").exists())
        self.assert_user_state_preserved(prefix)

        fresh = self.base / "fresh_package_install"
        env = {**os.environ, **GIT_ENV, "PYTHON": PY, "XDG_CONFIG_HOME": str(self.base / "xdg")}
        setup = subprocess.run(
            ["bash", "setup.sh", "--prefix", str(fresh), "--bin-dir", str(self.base / "fresh_bin"),
             "--config-dir", str(self.base / "fresh_config"), "--no-install", "--no-systemd", "--no-path", "--non-interactive"],
            cwd=self.src, env=env, capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(setup.returncode, 0, setup.stdout + setup.stderr)
        self.assertEqual((fresh / "tensornets/runtime/template.txt").read_text(), "package asset")
        self.assertFalse((fresh / "unmanaged").exists())

    def test_skipped_bridge_requires_force_with_independent_bootstrap(self):
        import socket
        import time
        import urllib.request
        prefix = self.make_copied_install()
        old = prefix / "cli.py"
        bridge = old.read_text(encoding="utf-8")
        # Reproduce the old file enumerator and pre-migration update behavior.
        # Flat source files are deliberately retained to catch accidental
        # imports of stale legacy modules after the repair.
        for module in (prefix / "tensornets/network").glob("*.py"):
            if module.name != "__init__.py":
                (prefix / module.name).write_text('raise RuntimeError("stale flat module loaded")\n')
        shutil.rmtree(prefix / "tensornets")
        old.write_text(bridge.replace(
            '_UPDATE_DIRS = ("docs", "tests", "samples", "assets", "tensornets")',
            '_UPDATE_DIRS = ("docs", "tests", "samples", "assets")',
        ).replace(
            'missing = config.missing_network_layout(config.ROOT)',
            'missing = ()',
        ).replace(
            'if (src_root / "tensornets" / "network").is_dir():',
            'if False:',  # the old updater had no post-copy package check
        ), encoding="utf-8")
        self.publish_change("MANDATORY-PACKAGE")
        opts = ("--no-deps", "--no-restart", "--source", str(self.bare))
        first = self.run_installed(prefix, "update", *opts)
        self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
        self.assertFalse((prefix / "tensornets").exists())
        self.assertEqual(json.loads((prefix / ".tensornets-install.json").read_text())["commit"],
                         _git(self.src, "rev-parse", "HEAD"))
        second = self.run_installed(prefix, "update", *opts)
        self.assertNotEqual(second.returncode, 0)
        self.assertIn("tns update --force", second.stderr)
        status = self.run_installed(prefix, "status")
        self.assertNotEqual(status.returncode, 0)
        self.assertIn("tns update --force", status.stderr)
        startup = subprocess.run([PY, "server.py", "--help"], cwd=prefix,
                                 capture_output=True, text=True, timeout=30)
        self.assertNotEqual(startup.returncode, 0)
        self.assertIn("tns update --force", startup.stderr)
        repaired = self.run_installed(prefix, "update", "--force", *opts)
        self.assertEqual(repaired.returncode, 0, repaired.stdout + repaired.stderr)
        self.assertTrue((prefix / "tensornets/network/server_workers.py").is_file())
        self.assertTrue((prefix / "server_workers.py").is_file())
        self.assert_user_state_preserved(prefix)
        help_result = self.run_installed(prefix, "--help")
        self.assertEqual(help_result.returncode, 0, help_result.stdout + help_result.stderr)

        # Start the real repaired coordinator with an isolated loopback port;
        # the stale flat-module traps above must never be imported.
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        env = {**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
        env.pop("TN_TOKEN", None)
        with subprocess.Popen([PY, "-u", "server.py", "--host", "127.0.0.1",
                               "--port", str(port), "--no-local-worker"], cwd=prefix,
                              env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True) as server:
            try:
                request = urllib.request.Request(f"http://127.0.0.1:{port}/api/state",
                                                 headers={"X-Token": "secret-instance-token"})
                for _ in range(120):
                    if server.poll() is not None:
                        self.fail(server.stdout.read())
                    try:
                        with urllib.request.urlopen(request, timeout=1) as response:
                            self.assertEqual(response.status, 200)
                            break
                    except OSError:
                        time.sleep(.15)
                else:
                    self.fail("Repaired coordinator never became reachable")
            finally:
                server.terminate()
                server.wait(timeout=15)

    def test_update_help_lists_options(self):
        r = subprocess.run([PY, str(ROOT / "cli.py"), "update", "--help"], cwd=str(ROOT), capture_output=True, text=True, timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr)
        for flag in ("--source", "--branch", "--check", "--force", "--no-deps", "--no-restart"):
            self.assertIn(flag, r.stdout)



class BootstrapInstallShTest(unittest.TestCase):
    """curl one-liner bootstrap installer (install.sh)."""

    INSTALL = ROOT / "install.sh"

    def _env(self, tmp: Path, **extra):
        home = tmp / "home"
        home.mkdir(exist_ok=True)
        env = {
            **os.environ,
            "HOME": str(home),
            "XDG_DATA_HOME": str(home / ".local" / "share"),
            "XDG_CONFIG_HOME": str(home / ".config"),
            "XDG_BIN_HOME": str(home / ".local" / "bin"),
            "PYTHON": PY,
            "TENSORNETS_REPO": str(ROOT),
            "TENSORNETS_BRANCH": "main",
        }
        env.pop("TENSORNETS_TARBALL_URL", None)
        env.pop("TENSORNETS_HOME", None)
        env.update(extra)
        return env

    def test_syntax_and_executable(self):
        r = subprocess.run(["bash", "-n", str(self.INSTALL)], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(os.access(self.INSTALL, os.X_OK))
        self.assertTrue(self.INSTALL.read_text(encoding="utf-8").startswith("#!/usr/bin/env bash"))

    def test_dry_run_from_local_repo(self):
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            prefix = tmp / "app"
            r = subprocess.run(
                ["bash", str(self.INSTALL), "--dry-run", "--prefix", str(prefix)],
                cwd=tmp,
                env=self._env(tmp),
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("DRY RUN", r.stdout)
            self.assertFalse(prefix.exists())

    def test_piped_stdin_installs_without_hanging(self):
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            prefix = tmp / "app"
            bin_dir = tmp / "bin"
            cfg_dir = tmp / "cfg"
            r = subprocess.run(
                [
                    "bash", "-s", "--",
                    "--prefix", str(prefix),
                    "--bin-dir", str(bin_dir),
                    "--config-dir", str(cfg_dir),
                    "--no-install",
                    "--no-systemd",
                    "--skip-wizard",
                ],
                cwd=tmp,
                env=self._env(tmp),
                input=self.INSTALL.read_bytes(),
                capture_output=True,
                timeout=90,
                start_new_session=True,
            )
            out = r.stdout.decode() + r.stderr.decode()
            self.assertEqual(r.returncode, 0, out)
            self.assertTrue((bin_dir / "tns").is_file(), out)
            self.assertTrue((prefix / "server.py").is_file(), out)
            self.assertTrue((prefix / "assets" / "app.js").is_file(), out)
            self.assertTrue((prefix / ".tensornets-install.json").is_file(), out)

    def test_tarball_fallback_dry_run(self):
        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            archive = tmp / "archive.tar.gz"
            made = subprocess.run(
                ["git", "archive", "--format=tar.gz", "--prefix=TensorNets-main/", "-o", str(archive), "HEAD"],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(made.returncode, 0, made.stderr)
            prefix = tmp / "app"
            r = subprocess.run(
                ["bash", str(self.INSTALL), "--dry-run", "--prefix", str(prefix)],
                cwd=tmp,
                env=self._env(tmp, TENSORNETS_TARBALL_URL=archive.as_uri()),
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("Downloading TensorNets from file://", r.stdout)
            self.assertIn("DRY RUN", r.stdout)
            self.assertFalse(prefix.exists())

if __name__ == "__main__":
    unittest.main()
