#!/usr/bin/env python3
"""Meticulous stdlib-only hardware & PyTorch backend audit for TensorNets.

This module MUST stay 100% Python stdlib-only (no torch, numpy, flask, etc.)
so setup.sh can run it *before* creating a virtual environment or downloading
multi-gigabyte PyTorch wheels.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

# Decision thresholds for PyTorch wheel recommendations.
CUDA_MIN_VRAM_MIB = 4096          # 4 GiB minimum for worthwhile CUDA training
CUDA_WARN_VRAM_MIB = 6144         # Warn if < 6 GiB
CUDA_MIN_COMPUTE_CAP = 6.0        # Pascal (sm_60) minimum; >= 7.0 preferred
CUDA_PREFERRED_COMPUTE_CAP = 7.0
CUDA_MIN_DISK_GIB = 8.0           # ~2.5-4 GB wheel + unpacked venv + headroom

ROCM_MIN_VRAM_MIB = 4096          # 4 GiB minimum for ROCm
ROCM_MIN_DISK_GIB = 10.0          # ROCm wheels + runtime footprint

XPU_MIN_DISK_GIB = 8.0
MPS_MIN_DISK_GIB = 4.0

TORCH_WHEEL_INFO = {
    "cuda": {
        "index_url": "",
        "wheel_size_mb": 2800,
        "label": "CUDA (wheel selection at install time)",
    },
    "rocm": {
        "index_url": os.environ.get("TN_TORCH_ROCM_INDEX", "https://download.pytorch.org/whl/rocm6.3"),
        "wheel_size_mb": 3200,
        "label": "ROCm (rocm6.3)",
    },
    "xpu": {
        "index_url": os.environ.get("TN_TORCH_XPU_INDEX", "https://download.pytorch.org/whl/xpu"),
        "wheel_size_mb": 2500,
        "label": "Intel XPU",
    },
    "mps": {
        "index_url": "",
        "wheel_size_mb": 350,
        "label": "Apple Silicon MPS",
    },
    "vulkan": {
        "index_url": "https://download.pytorch.org/whl/cpu",
        "wheel_size_mb": 280,
        "label": "Experimental Vulkan training (torchvulkan)",
    },
    "cpu": {
        "index_url": "https://download.pytorch.org/whl/cpu",
        "wheel_size_mb": 250,
        "label": "Lightweight CPU",
    },
}


# Official published CUDA wheel families. Ordering is descending and capped by
# nvidia-smi's supported CUDA runtime, not the locally installed nvcc toolkit.
CUDA_CHANNELS = ((13, 5), (13, 4), (13, 2), (13, 0), (12, 9), (12, 8),
                 (12, 6), (12, 4), (12, 1), (11, 8))
TORCH_INDEX_ROOT = "https://download.pytorch.org/whl"


def cuda_wheel_candidates(nvidia):
    override = os.environ.get("TN_TORCH_CUDA_INDEX", "").strip()
    if override:
        return [override]
    gpus = nvidia.get("gpus") or []
    if not gpus or not nvidia.get("driver_usable"):
        return []
    # All detected CUDA devices must be compatible. Unknown older architectures
    # are treated conservatively instead of guessing that CUDA 13 supports them.
    capacities = [g.get("compute_cap") for g in gpus]
    known = [cc for cc in capacities if cc is not None]
    if known and min(known) < CUDA_MIN_COMPUTE_CAP:
        return []
    legacy = len(known) != len(capacities) or min(known, default=0) < 7.5
    match = re.fullmatch(r"(\d+)\.(\d+)", str(nvidia.get("cuda_version") or ""))
    if match:
        ceiling = tuple(map(int, match.groups()))
    else:
        # Without the driver's CUDA version we cannot reliably choose a wheel.
        return []
    if legacy:
        ceiling = min(ceiling, (12, 6))
    return [f"{TORCH_INDEX_ROOT}/cu{major}{minor}" for major, minor in CUDA_CHANNELS
            if (major, minor) <= ceiling]


def resolve_cuda_wheel(nvidia, python=sys.executable, *, runner=None):
    """Probe the real target Python's pip tags, without downloading a wheel.

    Only official CUDA indexes are considered by default. A deliberate override
    is respected and never silently replaced. No silent CPU fallback.
    """
    candidates = cuda_wheel_candidates(nvidia)
    version = platform.python_version()
    if not candidates:
        raise RuntimeError("No compatible CUDA channel from the NVIDIA driver/GPU. "
                           "Check nvidia-smi or set TN_TORCH_CUDA_INDEX explicitly.")
    runner = runner or _run_cmd
    failures = []
    for index in candidates:
        print(f"Checking CUDA torch wheel for Python {version}: {index}", file=sys.stderr)
        cmd = [python, "-m", "pip", "--disable-pip-version-check", "--isolated",
               "index", "versions", "torch", "--only-binary=:all:",
               "--index-url", index, "--timeout", "8", "--retries", "1"]
        rc, stdout, stderr = runner(cmd, timeout=30)
        if rc == 0 and re.search(r"(?m)^torch\s+\(", stdout, re.I):
            return index
        if "No matching distribution found" in stderr or "No matching distribution found" in stdout:
            failures.append(f"{index}: no compatible wheel")
        else:
            failures.append(f"{index}: index unavailable or pip probe failed")
    raise RuntimeError(f"No compatible CUDA Torch wheel for Python {version}. "
                       + "; ".join(failures)
                       + ". Check network/Python support; use a supported Python (PYTHON=python3.12), "
                         "upgrade the NVIDIA driver if required, or deliberately select --backend cpu.")



def _run_cmd(cmd: list[str], timeout: float = 4.0) -> tuple[int, str, str]:
    """Run an external probe command safely; never raises."""
    try:
        p = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return p.returncode, p.stdout or "", p.stderr or ""
    except (OSError, subprocess.SubprocessError):
        return -1, "", ""


def _parse_float(text: str) -> float | None:
    try:
        return float(text.strip())
    except (ValueError, AttributeError):
        return None


def _parse_int(text: str) -> int | None:
    try:
        return int(float(text.strip()))
    except (ValueError, AttributeError):
        return None


def probe_os() -> dict[str, Any]:
    system = platform.system()
    arch = platform.machine().lower()
    distro = platform.platform()
    if system == "Linux":
        os_release = Path("/etc/os-release")
        if os_release.is_file():
            try:
                for line in os_release.read_text(encoding="utf-8", errors="replace").splitlines():
                    if line.startswith("PRETTY_NAME="):
                        distro = line.split("=", 1)[1].strip().strip('"')
                        break
            except OSError:
                pass
    elif system == "Darwin":
        ver = platform.mac_ver()[0]
        distro = f"macOS {ver}" if ver else "macOS"
    return {
        "system": system,
        "distro": distro,
        "arch": arch,
        "python_version": platform.python_version(),
    }


def probe_cpu() -> dict[str, Any]:
    system = platform.system()
    arch = platform.machine().lower()
    model = platform.processor() or arch
    logical_cores = os.cpu_count() or 1
    physical_cores: int | None = None
    avx2 = False
    avx512 = False
    neon = arch in ("aarch64", "arm64")

    if system == "Linux":
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.is_file():
            try:
                text = cpuinfo.read_text(encoding="utf-8", errors="replace")
                core_ids: set[tuple[str, str]] = set()
                phys_id = "0"
                for line in text.splitlines():
                    if ":" not in line:
                        continue
                    k, v = (part.strip() for part in line.split(":", 1))
                    if k in ("model name", "Model", "Hardware") and v and model in (arch, "", platform.processor()):
                        model = v
                    elif k == "physical id":
                        phys_id = v
                    elif k == "core id":
                        core_ids.add((phys_id, v))
                    elif k in ("flags", "Features"):
                        tokens = set(v.lower().split())
                        if "avx2" in tokens:
                            avx2 = True
                        if any(t.startswith("avx512") for t in tokens):
                            avx512 = True
                        if "asimd" in tokens or "neon" in tokens:
                            neon = True
                if core_ids:
                    physical_cores = len(core_ids)
            except OSError:
                pass
    elif system == "Darwin":
        rc, out, _ = _run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"])
        if rc == 0 and out.strip():
            model = out.strip()
        rc, out, _ = _run_cmd(["sysctl", "-n", "hw.physicalcpu"])
        if rc == 0 and out.strip().isdigit():
            physical_cores = int(out.strip())
        rc, out, _ = _run_cmd(["sysctl", "-n", "machdep.cpu.leaf7_features"])
        if rc == 0 and "avx2" in out.lower():
            avx2 = True

    return {
        "model": model or "Unknown CPU",
        "logical_cores": logical_cores,
        "physical_cores": physical_cores or logical_cores,
        "avx2": avx2,
        "avx512": avx512,
        "neon": neon,
    }


def probe_ram() -> dict[str, Any]:
    system = platform.system()
    total_mib = 0
    available_mib = 0

    if system == "Linux":
        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            try:
                vals: dict[str, int] = {}
                for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
                    m = re.match(r"^(\w+):\s+(\d+)\s+kB", line)
                    if m:
                        vals[m.group(1)] = int(m.group(2))
                total_mib = vals.get("MemTotal", 0) // 1024
                avail_kb = vals.get("MemAvailable", vals.get("MemFree", 0))
                available_mib = avail_kb // 1024
            except OSError:
                pass
    elif system == "Darwin":
        rc, out, _ = _run_cmd(["sysctl", "-n", "hw.memsize"])
        if rc == 0 and out.strip().isdigit():
            total_mib = int(out.strip()) // (1024 * 1024)
            available_mib = total_mib // 2

    return {
        "total_mib": total_mib,
        "available_mib": available_mib,
        "total_gib": round(total_mib / 1024.0, 2) if total_mib else 0.0,
        "available_gib": round(available_mib / 1024.0, 2) if available_mib else 0.0,
    }


DISK_FREE_OVERRIDE_ENV = "TENSORNETS_ASSUME_FREE_DISK_GB"


def _disk_free_override() -> float | None:
    """Optional free-disk override (GiB) for tests and dry runs; None means use the real disk."""
    raw = os.environ.get(DISK_FREE_OVERRIDE_ENV)
    if raw is None or not raw.strip():
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    if value < 0 or value != value or value in (float("inf"), float("-inf")):
        return None
    return value


def probe_disk(prefix: str | Path | None = None) -> dict[str, Any]:
    target = Path(prefix).expanduser() if prefix else Path.cwd()
    probe_path = target
    while not probe_path.exists() and probe_path != probe_path.parent:
        probe_path = probe_path.parent
    try:
        usage = shutil.disk_usage(probe_path)
        total_gib = round(usage.total / (1024 ** 3), 2)
        free_gib = round(usage.free / (1024 ** 3), 2)
    except OSError:
        total_gib = 0.0
        free_gib = 0.0
    override = _disk_free_override()
    if override is not None:
        free_gib = round(override, 2)
    return {
        "path": str(target),
        "checked_path": str(probe_path),
        "total_gib": total_gib,
        "free_gib": free_gib,
    }


def probe_nvidia() -> dict[str, Any]:
    """Detect NVIDIA GPUs via nvidia-smi."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return {"present": False, "driver_usable": False, "cuda_version": None, "gpus": []}

    cuda_version: str | None = None
    rc_hdr, out_hdr, _ = _run_cmd([smi])
    if rc_hdr == 0 and out_hdr:
        m = re.search(r"CUDA Version:\s*([0-9]+\.[0-9]+)", out_hdr)
        if m:
            cuda_version = m.group(1)

    rc, out, _ = _run_cmd([
        smi,
        "--query-gpu=name,memory.total,compute_cap,driver_version",
        "--format=csv,noheader,nounits",
    ])
    gpus: list[dict[str, Any]] = []
    if rc == 0 and out.strip():
        for raw_line in out.strip().splitlines():
            line = raw_line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 4:
                gpus.append({
                    "name": parts[0],
                    "vram_mib": _parse_int(parts[1]),
                    "compute_cap": _parse_float(parts[2]),
                    "driver_version": parts[3] if parts[3] not in ("", "[N/A]", "N/A") else None,
                    "cuda_version": cuda_version,
                })
            elif line.startswith("GPU "):
                # Fallback for minimal/mocked nvidia-smi that ignores --query-gpu and prints -L format.
                name = line.split(":", 1)[1].split("(")[0].strip() if ":" in line else line
                gpus.append({
                    "name": name or "NVIDIA GPU",
                    "vram_mib": None,
                    "compute_cap": None,
                    "driver_version": None,
                    "cuda_version": cuda_version,
                })

    if not gpus:
        rc_l, out_l, _ = _run_cmd([smi, "-L"])
        if rc_l == 0 and out_l.strip():
            for raw_line in out_l.strip().splitlines():
                if raw_line.strip().startswith("GPU"):
                    name = raw_line.split(":", 1)[1].split("(")[0].strip() if ":" in raw_line else raw_line.strip()
                    gpus.append({
                        "name": name or "NVIDIA GPU",
                        "vram_mib": None,
                        "compute_cap": None,
                        "driver_version": None,
                        "cuda_version": cuda_version,
                    })

    return {
        "present": len(gpus) > 0,
        "driver_usable": len(gpus) > 0,
        "cuda_version": cuda_version,
        "gpus": gpus,
    }


def probe_amd() -> dict[str, Any]:
    """Detect AMD GPUs and ROCm runtime readiness."""
    kfd = Path("/dev/kfd")
    kfd_exists = kfd.exists()
    kfd_accessible = kfd_exists and os.access(kfd, os.R_OK | os.W_OK)

    rocm_dir = Path("/opt/rocm")
    rocm_version: str | None = None
    for ver_file in (rocm_dir / ".info/version", rocm_dir / ".info/version-dev"):
        if ver_file.is_file():
            try:
                rocm_version = ver_file.read_text(encoding="utf-8", errors="replace").strip().splitlines()[0]
                break
            except OSError:
                pass

    has_rocminfo = shutil.which("rocminfo") is not None
    has_amdsmi = shutil.which("amd-smi") is not None
    has_rocmsmi = shutil.which("rocm-smi") is not None
    rocm_installed = bool(rocm_dir.is_dir() or has_rocminfo or has_amdsmi or has_rocmsmi)

    gpus: list[dict[str, Any]] = []
    if has_amdsmi:
        rc, out, _ = _run_cmd(["amd-smi", "static", "--json"])
        if rc == 0 and out.strip():
            try:
                data = json.loads(out)
                items = data if isinstance(data, list) else data.get("gpu_data", [])
                for item in items:
                    asic = item.get("asic", {}) if isinstance(item, dict) else {}
                    vram = item.get("vram", {}) if isinstance(item, dict) else {}
                    name = asic.get("market_name") or asic.get("name") or "AMD GPU"
                    vram_mib = None
                    if isinstance(vram.get("size"), dict):
                        vram_mib = _parse_int(str(vram["size"].get("value", "")))
                    elif vram.get("size") is not None:
                        vram_mib = _parse_int(str(vram.get("size")))
                    gpus.append({"name": name, "vram_mib": vram_mib, "arch": asic.get("target_graphics_version")})
            except (ValueError, TypeError, AttributeError):
                pass

    if not gpus and has_rocminfo:
        rc, out, _ = _run_cmd(["rocminfo"])
        if rc == 0 and out:
            cur_name: str | None = None
            cur_arch: str | None = None
            for line in out.splitlines():
                s = line.strip()
                if s.startswith("Marketing Name:"):
                    cur_name = s.split(":", 1)[1].strip()
                elif s.startswith("Name:") and "gfx" in s:
                    cur_arch = s.split(":", 1)[1].strip()
                elif s.startswith("Device Type:") and "GPU" in s:
                    gpus.append({"name": cur_name or cur_arch or "AMD ROCm GPU", "vram_mib": None, "arch": cur_arch})
                    cur_name = None
                    cur_arch = None

    if not gpus and shutil.which("lspci"):
        rc, out, _ = _run_cmd(["lspci"])
        if rc == 0 and out:
            for line in out.splitlines():
                if re.search(r"(VGA|Display|3D)", line, re.I) and re.search(r"\b(?:AMD|ATI|Radeon|Instinct)\b|Advanced Micro Devices", line, re.I):
                    name = line.split(":", 2)[-1].strip()
                    gpus.append({"name": name, "vram_mib": None, "arch": None})

    return {
        "present": len(gpus) > 0,
        "kfd_exists": kfd_exists,
        "kfd_accessible": kfd_accessible,
        "rocm_installed": rocm_installed,
        "rocm_version": rocm_version,
        "gpus": gpus,
    }


def probe_intel_vulkan() -> dict[str, Any]:
    """Detect Vulkan capability and Intel GPUs (including discrete Intel Arc/XPU)."""
    # Probe the loader directly: vulkan-tools may not be installed.
    rc, out, _ = _run_cmd([sys.executable, str(Path(__file__).with_name("vulkan_backend.py")),
                           "--probe-driver"], timeout=12)
    try:
        devices = json.loads(out) if rc == 0 else []
    except (ValueError, TypeError):
        devices = []
    vulkan_devices = [d["name"] for d in devices]
    vulkan_available = bool(devices)
    vulkan_training_candidate = any(d["training_candidate"] for d in devices)
    intel_gpus: list[str] = []
    intel_xpu_capable = shutil.which("xpu-smi") is not None
    if shutil.which("lspci"):
        rc, out, _ = _run_cmd(["lspci"])
        if rc == 0 and out:
            for line in out.splitlines():
                if re.search(r"(VGA|Display|3D)", line, re.I) and re.search(r"Intel", line, re.I):
                    name = line.split(":", 2)[-1].strip()
                    intel_gpus.append(name)
                    if re.search(r"Arc|Data Center GPU|Flex", name, re.I):
                        intel_xpu_capable = True

    return {
        "vulkan_available": vulkan_available,
        "vulkan_devices": vulkan_devices,
        "vulkan_training_candidate": vulkan_training_candidate,
        "vulkan_details": devices,
        "intel_xpu_capable": intel_xpu_capable,
        "intel_gpus": intel_gpus,
    }


def probe_apple_mps(os_info: dict[str, Any] | None = None) -> dict[str, Any]:
    info = os_info or probe_os()
    available = info.get("system") == "Darwin" and info.get("arch") == "arm64"
    return {"available": available}


def collect_probes(prefix: str | Path | None = None) -> dict[str, Any]:
    """Collect all raw hardware probes from the live host."""
    os_info = probe_os()
    return {
        "os": os_info,
        "cpu": probe_cpu(),
        "ram": probe_ram(),
        "disk": probe_disk(prefix),
        "nvidia": probe_nvidia(),
        "amd": probe_amd(),
        "intel_vulkan": probe_intel_vulkan(),
        "apple_mps": probe_apple_mps(os_info),
    }


def recommend_backend(probes: dict[str, Any]) -> dict[str, Any]:
    """Pure decision engine: given probe data, recommend the optimal PyTorch backend."""
    disk_free = float(probes.get("disk", {}).get("free_gib") or 0.0)
    nvidia = probes.get("nvidia") or {}
    amd = probes.get("amd") or {}
    iv = probes.get("intel_vulkan") or {}
    mps = probes.get("apple_mps") or {}

    reasons: list[str] = []
    warnings: list[str] = []
    selected = "cpu"
    best_vram_mib: int | None = None

    # 1. NVIDIA / CUDA evaluation
    if nvidia.get("present") and nvidia.get("gpus"):
        gpus = nvidia["gpus"]
        best = max(gpus, key=lambda g: (g.get("vram_mib") or 0, g.get("compute_cap") or 0.0))
        name = best.get("name") or "NVIDIA GPU"
        vram = best.get("vram_mib")
        cc = best.get("compute_cap")
        driver_ok = bool(nvidia.get("driver_usable", True))
        blockers: list[str] = []

        if not driver_ok:
            blockers.append("NVIDIA driver is not usable")
        if cc is not None and cc < CUDA_MIN_COMPUTE_CAP:
            blockers.append(f"compute capability {cc:.1f} is below minimum {CUDA_MIN_COMPUTE_CAP:.1f}")
        if vram is not None and vram < CUDA_MIN_VRAM_MIB:
            blockers.append(
                f"only {vram / 1024:.1f} GB VRAM (< {CUDA_MIN_VRAM_MIB // 1024} GB minimum for worthwhile CUDA training)"
            )
        if disk_free > 0 and disk_free < CUDA_MIN_DISK_GIB:
            blockers.append(
                f"only {disk_free:.1f} GB free disk space (< {CUDA_MIN_DISK_GIB:.0f} GB needed for CUDA wheel + venv)"
            )

        if not blockers:
            selected = "cuda"
            best_vram_mib = vram
            vram_txt = f"{vram / 1024:.1f} GB VRAM" if vram is not None else "VRAM unspecified"
            cc_txt = f", compute capability {cc:.1f}" if cc is not None else ""
            reasons.append(f"NVIDIA {name} detected ({vram_txt}{cc_txt}) with {disk_free:.1f} GB free disk space.")
            if vram is not None and vram < CUDA_WARN_VRAM_MIB:
                warnings.append(
                    f"GPU has {vram / 1024:.1f} GB VRAM (< 6 GB): prefer smaller presets or enable gradient checkpointing."
                )
            if cc is not None and cc < CUDA_PREFERRED_COMPUTE_CAP:
                warnings.append(
                    f"Compute capability {cc:.1f} (< 7.0) does not support native bf16; fp32 or fp16 is recommended."
                )
        else:
            reasons.append(
                f"NVIDIA {name} detected, but CUDA is NOT recommended: {'; '.join(blockers)}. "
                "Recommending lightweight CPU PyTorch (~250 MB) instead of multi-GB CUDA wheels."
            )

    # 2. AMD / ROCm evaluation (if CUDA not selected)
    if selected == "cpu" and amd.get("present"):
        gpus = amd.get("gpus") or []
        best = max(gpus, key=lambda g: g.get("vram_mib") or 0) if gpus else {"name": "AMD GPU", "vram_mib": None}
        name = best.get("name") or "AMD GPU"
        vram = best.get("vram_mib")
        blockers = []
        if not amd.get("kfd_accessible"):
            if amd.get("kfd_exists"):
                blockers.append("/dev/kfd exists but is not read/write accessible (check render/video group)")
            else:
                blockers.append("/dev/kfd is not present")
        if not amd.get("rocm_installed"):
            blockers.append("ROCm runtime (/opt/rocm or rocminfo/amd-smi) not detected")
        if vram is not None and vram < ROCM_MIN_VRAM_MIB:
            blockers.append(f"only {vram / 1024:.1f} GB VRAM (< {ROCM_MIN_VRAM_MIB // 1024} GB minimum)")
        if disk_free > 0 and disk_free < ROCM_MIN_DISK_GIB:
            blockers.append(f"only {disk_free:.1f} GB free disk space (< {ROCM_MIN_DISK_GIB:.0f} GB required for ROCm)")

        if not blockers:
            selected = "rocm"
            best_vram_mib = vram
            ver_txt = f" (ROCm {amd.get('rocm_version')})" if amd.get("rocm_version") else ""
            reasons.append(f"AMD {name} with accessible /dev/kfd and ROCm runtime{ver_txt} detected.")
        else:
            reasons.append(
                f"AMD {name} detected, but ROCm is NOT recommended: {'; '.join(blockers)}. "
                "Falling back to lightweight CPU PyTorch."
            )

    # 3. Apple Silicon MPS
    if selected == "cpu" and mps.get("available"):
        if disk_free == 0 or disk_free >= MPS_MIN_DISK_GIB:
            selected = "mps"
            reasons.append("Apple Silicon (arm64 macOS) detected; recommending PyTorch with MPS acceleration.")
        else:
            reasons.append(
                f"Apple Silicon detected, but free disk space is low ({disk_free:.1f} GB < {MPS_MIN_DISK_GIB:.0f} GB)."
            )

    # 4. Discrete Intel XPU (Arc / Flex / Data Center GPU)
    if selected == "cpu" and iv.get("intel_xpu_capable"):
        if disk_free == 0 or disk_free >= XPU_MIN_DISK_GIB:
            selected = "xpu"
            reasons.append("Discrete Intel Arc / XPU GPU detected with sufficient disk space.")
        else:
            reasons.append(
                f"Discrete Intel GPU detected, but free disk space is {disk_free:.1f} GB (< {XPU_MIN_DISK_GIB:.0f} GB); falling back to CPU."
            )

    # 5. Lightweight CPU / Vulkan fallback
    vulkan_avail = bool(iv.get("vulkan_available"))
    if (selected == "cpu" and iv.get("vulkan_training_candidate")
            and (probes.get("os") or {}).get("arch") == "x86_64"
            and (probes.get("os") or {}).get("system") == "Linux"):
        selected = "vulkan"
        reasons.append("Physical Vulkan 1.3 GPU detected; trying torchvulkan with CPU PyTorch.")
        warnings.append("Experimental backend: install only after a real Transformer training smoke test.")
    if selected == "cpu":
        if not reasons:
            reasons.append(
                "No dedicated CUDA/ROCm/MPS/XPU training accelerator detected; "
                "recommending lightweight CPU PyTorch (~250 MB wheel) to keep install fast and small."
            )
        if vulkan_avail:
            devs = ", ".join((iv.get("vulkan_devices") or [])[:2])
            reasons.append(
                f"Vulkan loader detected ({devs or 'Vulkan device'}); "
                "no supported physical Vulkan 1.3 training candidate was verified; recommending CPU training."
            )

    wheel = dict(TORCH_WHEEL_INFO[selected])
    if selected == "cuda":
        candidates = cuda_wheel_candidates(nvidia)
        if candidates:
            wheel["index_url"] = candidates[0]
            wheel["label"] = f"CUDA ({candidates[0].rsplit('/', 1)[-1]}, checked during install)"
        else:
            warnings.append("CUDA wheel channel could not be inferred; installer will request a supported driver or explicit index.")
    return {
        "backend": selected,
        "label": wheel["label"],
        "torch_index_url": wheel["index_url"],
        "wheel_size_mb": wheel["wheel_size_mb"],
        "vulkan_available": vulkan_avail,
        "best_vram_mib": best_vram_mib,
        "reasons": reasons,
        "warnings": warnings,
    }


def recommend_preset(probes: dict[str, Any], backend_rec: dict[str, Any]) -> dict[str, Any]:
    """Recommend a beginner-friendly TensorNets training preset and default role."""
    backend = backend_rec["backend"]
    vram_mib = backend_rec.get("best_vram_mib")
    ram_gib = float(probes.get("ram", {}).get("total_gib") or 0.0)
    cores = int(probes.get("cpu", {}).get("logical_cores") or 1)

    if backend in ("cuda", "rocm", "xpu"):
        if vram_mib is not None and vram_mib >= 48 * 1024:
            preset = "datacenter-h200"
            precision = "bf16"
            reason = f"High-VRAM GPU ({vram_mib / 1024:.0f} GB) can comfortably run datacenter-scale presets."
        elif vram_mib is not None and vram_mib >= 16 * 1024:
            preset = "modern-200m"
            precision = "bf16"
            reason = f"{vram_mib / 1024:.1f} GB VRAM is well-suited for the modern 200M GQA/RoPE/SwiGLU preset."
        elif vram_mib is not None and vram_mib >= 7.5 * 1024:
            preset = "desktop-gpu"
            precision = "auto"
            reason = f"{vram_mib / 1024:.1f} GB VRAM is a great match for desktop-gpu."
        elif vram_mib is not None and vram_mib >= 4 * 1024:
            preset = "modern-tiny"
            precision = "auto"
            reason = f"{vram_mib / 1024:.1f} GB VRAM fits modern-tiny comfortably with headroom."
        else:
            preset = "desktop-gpu"
            precision = "auto"
            reason = "Dedicated GPU detected; desktop-gpu is a safe starting point."
        device_pref = "cuda" if backend in ("cuda", "rocm") else backend
    elif backend == "vulkan":
        preset = "laptop-cpu"
        precision = "fp32"
        reason = "Experimental Vulkan backend: start with a small FP32 model."
        device_pref = "auto"
    elif backend == "mps":
        if ram_gib >= 16:
            preset = "desktop-gpu"
            reason = f"Apple Silicon with {ram_gib:.0f} GB unified memory fits desktop-gpu."
        else:
            preset = "laptop-cpu"
            reason = f"Apple Silicon with {ram_gib:.0f} GB unified memory: laptop-cpu gives a fast first run."
        precision = "auto"
        device_pref = "mps"
    else:
        if (ram_gib and ram_gib <= 10.0) or cores <= 4:
            preset = "laptop-cpu"
            reason = f"CPU-only system ({cores} threads, {ram_gib:.1f} GB RAM): laptop-cpu gives a fast beginner run."
        else:
            preset = "default"
            reason = f"Multi-core CPU system ({cores} threads, {ram_gib:.1f} GB RAM): native dense default preset fits easily."
        precision = "fp32"
        device_pref = "cpu"

    return {
        "preset": preset,
        "preset_reason": reason,
        "role": "coordinator",
        "role_reason": "Coordinator + local worker is the simplest all-in-one starting mode; switch to Worker only if joining an existing cluster.",
        "device_pref": device_pref,
        "precision": precision,
    }


def audit_hardware(prefix: str | Path | None = None, probes: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run the full hardware audit and return a JSON-serializable report."""
    raw = probes if probes is not None else collect_probes(prefix=prefix)
    backend_rec = recommend_backend(raw)
    preset_rec = recommend_preset(raw, backend_rec)
    return {
        "os": raw.get("os", {}),
        "cpu": raw.get("cpu", {}),
        "ram": raw.get("ram", {}),
        "disk": raw.get("disk", {}),
        "gpus": {
            "nvidia": raw.get("nvidia", {}),
            "amd": raw.get("amd", {}),
            "intel_vulkan": raw.get("intel_vulkan", {}),
            "apple_mps": raw.get("apple_mps", {}),
        },
        "recommendation": {
            **backend_rec,
            **preset_rec,
        },
    }


def format_audit_table(audit: dict[str, Any]) -> str:
    """Render a clean human-readable hardware audit summary table."""
    os_i = audit.get("os", {})
    cpu = audit.get("cpu", {})
    ram = audit.get("ram", {})
    disk = audit.get("disk", {})
    gpus = audit.get("gpus", {})
    rec = audit.get("recommendation", {})

    simd = [f for f, ok in (("AVX2", cpu.get("avx2")), ("AVX-512", cpu.get("avx512")), ("NEON", cpu.get("neon"))) if ok]
    gpu_lines: list[str] = []
    for g in (gpus.get("nvidia", {}).get("gpus") or []):
        v = f"{g['vram_mib'] / 1024:.1f} GB" if g.get("vram_mib") else "VRAM unknown"
        cc = f"sm_{g['compute_cap']}" if g.get("compute_cap") else ""
        gpu_lines.append(f"NVIDIA {g.get('name', 'GPU')} ({v}{', ' + cc if cc else ''})")
    for g in (gpus.get("amd", {}).get("gpus") or []):
        v = f"{g['vram_mib'] / 1024:.1f} GB" if g.get("vram_mib") else "VRAM unknown"
        gpu_lines.append(f"AMD {g.get('name', 'GPU')} ({v})")
    if gpus.get("apple_mps", {}).get("available"):
        gpu_lines.append("Apple Silicon GPU (MPS)")
    for name in (gpus.get("intel_vulkan", {}).get("intel_gpus") or []):
        gpu_lines.append(f"Intel {name}")
    for d in gpus.get("intel_vulkan", {}).get("vulkan_details", []):
        name = d.get("name", "")
        if d.get("training_candidate") and name and not any(name.lower() in line.lower() for line in gpu_lines):
            gpu_lines.append(f"{name} (Vulkan {d.get('api_version', '?')})")
    if not gpu_lines:
        gpu_lines.append("No physical GPU detected")

    rows = [
        ("OS / Arch", f"{os_i.get('distro', 'Unknown')} ({os_i.get('arch', '?')})"),
        ("CPU", f"{cpu.get('model', 'Unknown')} ({cpu.get('logical_cores', '?')} threads{', ' + '/'.join(simd) if simd else ''})"),
        ("RAM", f"{ram.get('total_gib', 0):.1f} GB total ({ram.get('available_gib', 0):.1f} GB available)"),
        ("Disk Free", f"{disk.get('free_gib', 0):.1f} GB free at {disk.get('checked_path', '.')}"),
        ("GPU(s)", "; ".join(gpu_lines)),
        ("Vulkan driver", "Physical GPU detected" if gpus.get("intel_vulkan", {}).get("vulkan_training_candidate") else "Loader only / no eligible GPU" if rec.get("vulkan_available") else "Not detected"),
        ("Recommended Backend", f"{rec.get('backend', 'cpu')} — {rec.get('label', '')} (~{rec.get('wheel_size_mb', 250)} MB)"),
        ("Recommended Preset", f"{rec.get('preset', 'laptop-cpu')} (role: {rec.get('role', 'coordinator')})"),
    ]
    width = max(len(k) for k, _ in rows)
    out = ["TensorNets Hardware Audit", "=" * 60]
    for k, v in rows:
        out.append(f"  {k:<{width}} : {v}")
    out.append("-" * 60)
    for r in rec.get("reasons", []):
        out.append(f"  * {r}")
    for w in rec.get("warnings", []):
        out.append(f"  ! Warning: {w}")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="TensorNets stdlib-only hardware & backend audit")
    p.add_argument("--prefix", default=None, help="Install prefix path for free disk space check")
    p.add_argument("--json", action="store_true", help="Print JSON report")
    p.add_argument("--resolve-cuda-wheel", action="store_true", help="Resolve a compatible CUDA wheel index using this Python and pip")
    p.add_argument("--backend-only", action="store_true", help="Print only the recommended PyTorch backend")
    args = p.parse_args(argv)

    if args.resolve_cuda_wheel:
        try:
            print(resolve_cuda_wheel(probe_nvidia()))
            return 0
        except RuntimeError as ex:
            print(f"CUDA wheel selection failed: {ex}", file=sys.stderr)
            return 1
    report = audit_hardware(prefix=args.prefix)
    if args.backend_only:
        print(report["recommendation"]["backend"])
        return 0
    if args.json:
        print(json.dumps(report, indent=2))
        return 0
    print(format_audit_table(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
