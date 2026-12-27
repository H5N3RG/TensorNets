"""Regression tests for the CUDA wheel detector and rootless installer."""
import os
import subprocess
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import hardware


def nvidia(version="13.2", cc=7.5):
    return {"present": True, "driver_usable": True, "cuda_version": version,
            "gpus": [{"name": "GeForce RTX 2070 SUPER", "vram_mib": 8192,
                      "compute_cap": cc, "driver_version": "595.112.07"}]}


class CudaWheelSelection(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {"TN_TORCH_CUDA_INDEX": ""})
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_mintference_prefers_cu132_and_never_too_new(self):
        candidates = hardware.cuda_wheel_candidates(nvidia())
        self.assertTrue(candidates[0].endswith("/cu132"))
        self.assertNotIn(hardware.TORCH_INDEX_ROOT + "/cu134", candidates)
        self.assertNotIn(hardware.TORCH_INDEX_ROOT + "/cu135", candidates)

    def test_old_gpu_uses_legacy_cuda12_and_driver_limits_channel(self):
        self.assertTrue(hardware.cuda_wheel_candidates(nvidia("13.2", 6.1))[0].endswith("/cu126"))
        self.assertTrue(hardware.cuda_wheel_candidates(nvidia("12.4"))[0].endswith("/cu124"))
        self.assertEqual(hardware.cuda_wheel_candidates(nvidia("13.2", 5.2)), [])
        self.assertEqual(hardware.cuda_wheel_candidates(nvidia(None)), [])

    def test_resolver_probes_actual_python_then_falls_back_to_matching_wheel(self):
        calls = []
        def probe(cmd, timeout):
            calls.append(cmd)
            if cmd[cmd.index("--index-url") + 1].endswith("/cu132"):
                return 1, "", "ERROR: No matching distribution found for torch"
            return 0, "torch (2.14.1+cu130)\nAvailable versions: 2.14.1+cu130", ""
        result = hardware.resolve_cuda_wheel(nvidia(), python="/venv/bin/python", runner=probe)
        self.assertTrue(result.endswith("/cu130"))
        self.assertEqual(len(calls), 2)
        for cmd in calls:
            self.assertEqual(cmd[0], "/venv/bin/python")
            self.assertIn("versions", cmd)
            self.assertIn("--only-binary=:all:", cmd)
            self.assertIn("--isolated", cmd)

    def test_explicit_override_is_not_replaced_or_cpu_fallback(self):
        url = hardware.TORCH_INDEX_ROOT + "/cu126"
        with patch.dict(os.environ, {"TN_TORCH_CUDA_INDEX": url}):
            self.assertEqual(hardware.cuda_wheel_candidates(nvidia()), [url])
            with self.assertRaisesRegex(RuntimeError, "No compatible CUDA Torch wheel"):
                hardware.resolve_cuda_wheel(nvidia(), runner=lambda *a, **k: (1, "", "No matching distribution found"))

    def test_amd_probe_does_not_match_nvidia_corporation(self):
        # The old substring "ATI" matched the word "Corporation".
        lines = ("26:00.0 VGA compatible controller: NVIDIA Corporation TU104 [GeForce RTX 2070 SUPER]\n"
                 "27:00.0 VGA compatible controller: Advanced Micro Devices, Inc. [AMD/ATI] Radeon RX 7900\n")
        def which(name):
            return "/usr/bin/lspci" if name == "lspci" else None
        with patch.object(hardware.shutil, "which", side_effect=which), patch.object(hardware, "_run_cmd", return_value=(0, lines, "")):
            result = hardware.probe_amd()
        self.assertEqual(len(result["gpus"]), 1)
        self.assertIn("Radeon RX 7900", result["gpus"][0]["name"])

    def test_installer_uses_resolver_and_cuda_kernel_validation(self):
        import runtime_env
        from types import SimpleNamespace
        script = (ROOT / "setup.sh").read_text()
        self.assertIn("runtime_env.py", script)
        with patch.object(runtime_env, "execute", return_value=SimpleNamespace(stdout="https://download.pytorch.org/whl/cu132\n")) as run:
            self.assertEqual(runtime_env.torch_index("/candidate/bin/python", "cuda"),
                             "https://download.pytorch.org/whl/cu132")
            self.assertEqual(run.call_args.args[0][0], "/candidate/bin/python")
            self.assertIn("--resolve-cuda-wheel", run.call_args.args[0])
        with patch.object(runtime_env, "execute") as run, patch.object(runtime_env, "pip"):
            runtime_env.smoke("/candidate/bin/python", "cuda")
            self.assertIn("torch.ones(1, device='cuda')", run.call_args.args[0][2])
            self.assertIn("assert (x+1).item()==2", run.call_args.args[0][2])


if __name__ == "__main__":
    unittest.main()
