"""Experimental backend gates and migration policy (no GPU required)."""
from pathlib import Path
from unittest.mock import patch
import sys
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
import core
import hardware
import runtime_env as rt
import vulkan_backend as vk


def probes(physical=True):
    return {"os":{"system":"Linux", "arch":"x86_64"},
            "cpu":{"logical_cores":8}, "disk":{"free_gib":40},
            "intel_vulkan":{"vulkan_available":True, "vulkan_devices":["Radeon"],
                            "vulkan_training_candidate":physical}}


def env_at(path):
    (path / ".venv/bin").mkdir(parents=True)
    (path / ".venv/bin/python").touch()


def test_vulkan_only_as_fallback():
    assert hardware.recommend_backend(probes())["backend"] == "vulkan"
    assert hardware.recommend_backend(probes(False))["backend"] == "cpu"
    p = probes()
    p["nvidia"] = {"present":True, "gpus":[{"vram_mib":8192,"compute_cap":7.5}],
                   "driver_usable":True, "cuda_version":"13.2"}
    assert hardware.recommend_backend(p)["backend"] == "cuda"


def test_core_selects_physical_index_and_fp32():
    with patch.object(vk, "physical_indices", return_value=[1]), \
         patch.object(core, "_probe", return_value=True):
        assert core.device("vulkan") == "vulkan:1"
        assert core.device("vulkan:1") == "vulkan:1"
        with pytest.raises(ValueError, match="physical"):
            core.device("vulkan:0")
        assert core.precision_supported("vulkan:1") == ["fp32"]
    assert config.validate_device_pref("vulkan:01") == "vulkan:1"


def test_no_software_gpu_available():
    with patch.object(vk, "physical_indices", return_value=[]):
        with pytest.raises(ValueError, match="not available"):
            core.device("vulkan")


def test_update_audits_and_migrates_cpu_to_vulkan(tmp_path):
    env_at(tmp_path)
    with patch.object(hardware, "audit_hardware", return_value={"recommendation":{"backend":"vulkan"}}) as audit, \
         patch.object(rt, "existing_backend", return_value="cpu"), \
         patch.object(rt, "running", return_value=False), \
         patch.object(rt, "prepare") as prep:
        assert "vulkan runtime verified" == rt.reconcile(tmp_path, update=True)
        prep.assert_called_once_with(tmp_path, "auto", "vulkan", repair=False)
        audit.assert_called_once()
        prep.reset_mock()
        assert "cpu runtime retained" in rt.reconcile(tmp_path, requested="cpu", update=True)
        prep.assert_not_called()


def test_running_and_no_deps_never_migrate(tmp_path):
    env_at(tmp_path)
    with patch.object(hardware, "audit_hardware", return_value={"recommendation":{"backend":"vulkan"}}) as audit, \
         patch.object(rt, "existing_backend", return_value="cpu"), \
         patch.object(rt, "running", return_value=True), \
         patch.object(rt, "prepare") as prep:
        assert "while running" in rt.reconcile(tmp_path, update=True)
        assert "skipped" in rt.reconcile(tmp_path, update=True, no_deps=True)
        assert audit.call_count == 2
        prep.assert_not_called()


def test_auto_vulkan_failure_preserves_existing(tmp_path):
    env_at(tmp_path)
    with patch.object(hardware, "audit_hardware", return_value={"recommendation":{"backend":"vulkan"}}), \
         patch.object(rt, "existing_backend", return_value="cpu"), \
         patch.object(rt, "running", return_value=False), \
         patch.object(rt, "prepare", side_effect=RuntimeError("missing kernel")) as prep:
        assert "previous cpu" in rt.reconcile(tmp_path, update=True)
        assert prep.call_count == 1
        with pytest.raises(RuntimeError, match="missing kernel"):
            rt.reconcile(tmp_path, requested="vulkan", update=True)


def test_fresh_auto_falls_back_to_cpu(tmp_path):
    with patch.object(hardware, "audit_hardware", return_value={"recommendation":{"backend":"vulkan"}}), \
         patch.object(rt, "running", return_value=False), \
         patch.object(rt, "prepare", side_effect=[RuntimeError("no compatible wheel"), None]) as prep:
        assert "CPU runtime verified" in rt.reconcile(tmp_path)
        assert [c.args[2] for c in prep.call_args_list] == ["vulkan", "cpu"]


def test_vulkan_install_pins_abi_and_smokes_real_backend(tmp_path):
    with patch.object(rt, "pip") as pip, patch.object(rt, "smoke") as smoke, patch.object(rt, "install_optional"):
        rt.build_candidate(tmp_path/"python", rt.torch_index(None, "vulkan"), [], False, "vulkan")
        assert vk.TORCH_REQUIREMENT in pip.call_args_list[0].args
        assert vk.EXTENSION in pip.call_args_list[1].args
        assert "--no-deps" in pip.call_args_list[1].args
        smoke.assert_called_once_with(tmp_path/"python", "vulkan")
    with patch.object(rt, "execute") as execute, patch.object(rt, "pip"):
        rt.smoke(tmp_path/"python", "vulkan")
        assert execute.call_args_list[0].args[0][-1] == "--physical"
        assert execute.call_args_list[0].kwargs["env"]["TORCHVULKAN_STRICT"] == "1"


def test_vulkan_capabilities_match_selected_device_even_with_cpu_torch_wheel():
    from types import SimpleNamespace
    module = SimpleNamespace(device_count=lambda: 2,
                             get_device_name=lambda idx: "Radeon 780M",
                             get_device_properties=lambda idx: SimpleNamespace(total_memory=4 * 1024**3))
    with patch.object(vk, "physical_indices", return_value=[1]), \
         patch.object(vk, "extension", return_value=module), \
         patch.object(core, "_probe", return_value=True), \
         patch.object(core, "BACKENDS", ("vulkan", "cpu")):
        caps = core.collect_capabilities("auto", resolved_device="vulkan:1")
        assert caps["device"] == "vulkan:1"
        assert caps["backend"] == "vulkan" and caps["device_name"] == "Radeon 780M"
        assert caps["vram_gb"] == 4 and caps["available_backends"] == ["vulkan", "cpu"]
        assert caps["device_preference"] == "auto"
        cpu = core.collect_capabilities("cpu")
        assert cpu["backend"] == "cpu" and "vulkan" in cpu["available_backends"]


def test_audit_identifies_physical_vulkan_gpu_separately_from_loader():
    details = {"name":"Radeon 780M", "training_candidate":True, "api_version":"1.3"}
    audit = {"gpus":{"intel_vulkan":{"vulkan_details":[details], "vulkan_training_candidate":True}},
             "recommendation":{"backend":"vulkan","vulkan_available":True}}
    formatted = hardware.format_audit_table(audit)
    assert "Radeon 780M (Vulkan 1.3)" in formatted
    assert "Physical GPU detected" in formatted
    assert "Recommended Backend" in formatted
    details["training_candidate"] = False
    audit["gpus"]["intel_vulkan"]["vulkan_training_candidate"] = False
    assert "Loader only / no eligible GPU" in hardware.format_audit_table(audit)
