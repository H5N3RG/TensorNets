"""Optional torchvulkan training backend. No dependency for CPU/CUDA users."""
from __future__ import annotations

import ctypes as C
import ctypes.util
import json
import os
import platform
import sys
from functools import lru_cache

EXTENSION = "torchvulkan==0.3.3"
TORCH_REQUIREMENT = "torch>=2.16,<2.17"


def probe_driver():
    """Enumerate Vulkan 1.3 devices without torch or vulkaninfo.

    Called in a short-lived subprocess because third-party ICDs can crash.
    VkPhysicalDeviceProperties begins with five uint32s and a 256 byte name;
    reserve aligned storage for the remaining limits and sparse properties.
    """
    if platform.system() != "Linux":
        return []
    lib = C.CDLL(ctypes.util.find_library("vulkan") or "libvulkan.so.1")
    u32, ptr = C.c_uint32, C.c_void_p
    class Application(C.Structure):
        _fields_ = [("sType", u32), ("pNext", ptr), ("pApplicationName", C.c_char_p),
                    ("applicationVersion", u32), ("pEngineName", C.c_char_p),
                    ("engineVersion", u32), ("apiVersion", u32)]
    class Instance(C.Structure):
        _fields_ = [("sType", u32), ("pNext", ptr), ("flags", u32),
                    ("pApplicationInfo", C.POINTER(Application)), ("enabledLayerCount", u32),
                    ("ppEnabledLayerNames", ptr), ("enabledExtensionCount", u32),
                    ("ppEnabledExtensionNames", ptr)]
    app = Application(0, None, b"TensorNets audit", 0, None, 0, (1 << 22) | (3 << 12))
    args = Instance(1, None, 0, C.pointer(app), 0, None, 0, None)
    instance = ptr()
    lib.vkCreateInstance.argtypes = [C.POINTER(Instance), ptr, C.POINTER(ptr)]
    lib.vkEnumeratePhysicalDevices.argtypes = [ptr, C.POINTER(u32), C.POINTER(ptr)]
    lib.vkGetPhysicalDeviceProperties.argtypes = [ptr, ptr]
    lib.vkDestroyInstance.argtypes = [ptr, ptr]
    lib.vkDestroyInstance.restype = None
    lib.vkGetPhysicalDeviceProperties.restype = None
    if lib.vkCreateInstance(C.byref(args), None, C.byref(instance)) != 0:
        return []
    try:
        count = u32()
        if lib.vkEnumeratePhysicalDevices(instance, C.byref(count), None) != 0 or not 0 < count.value <= 256:
            return []
        devices = (ptr * count.value)()
        if lib.vkEnumeratePhysicalDevices(instance, C.byref(count), devices) != 0:
            return []
        out = []
        for handle in devices[:count.value]:
            storage = (C.c_uint64 * 512)()
            lib.vkGetPhysicalDeviceProperties(handle, C.byref(storage))
            api, _, vendor, device, kind = (u32 * 5).from_buffer(storage)
            name = bytes(storage)[20:276].split(b"\0", 1)[0].decode("utf-8", "replace")
            major, minor = (api >> 22) & 127, (api >> 12) & 1023
            out.append({"name": name, "api_version": f"{major}.{minor}", "type": int(kind),
                        "vendor_id": int(vendor), "device_id": int(device),
                        "training_candidate": kind in (1, 2, 3) and (major, minor) >= (1, 3)})
        return out
    finally:
        lib.vkDestroyInstance(instance, None)


@lru_cache(maxsize=1)
def extension():
    """Import lazily; an unavailable optional extension must not break CPU jobs."""
    try:
        os.environ.setdefault("TORCHVULKAN_STRICT", "1")
        import torchvulkan
        return torchvulkan if torchvulkan.is_available() else None
    except Exception:
        return None


@lru_cache(maxsize=1)
def physical_indices():
    """Only devices reported as physical Vulkan 1.3 GPUs by the loader."""
    # Do not import/register torchvulkan unless loader found a real GPU.
    # This keeps CPU-only paths unaffected, even if its wheel is present.
    import importlib.util
    import subprocess
    if importlib.util.find_spec("torchvulkan") is None:
        return []
    try:
        proc = subprocess.run([sys.executable, __file__, "--probe-driver"],
                              text=True, capture_output=True, timeout=12, check=True)
        names = {d["name"] for d in json.loads(proc.stdout) if d["training_candidate"]}
    except (OSError, ValueError, subprocess.SubprocessError):
        return []
    if not names:
        return []
    module = extension()
    if module is None:
        return []
    return [i for i in range(module.device_count()) if module.get_device_name(i) in names]


def training_smoke(device="vulkan"):
    """Real TensorNets forward/backward, AdamW and checkpoint CPU transfer.

    The subprocess uses strict mode so missing operators cannot silently run on
    CPU. FP32 only until mixed precision is independently validated.
    """
    import torch
    import torchvulkan
    if not torchvulkan.is_available():
        raise RuntimeError("torchvulkan reports no usable Vulkan device")
    import core
    import config
    import math
    t = config.default_training()
    t["experts"] = []
    t["model"].update({"arch_type": "modern", "d_model": 32, "n_layers": 1,
                       "n_heads": 4, "n_kv_heads": 2, "ctx_len": 16})
    t = config.validate_training(t)
    m = core.ModelFactory(t).create("trunk").to(device)
    before = m.tok.weight.detach().cpu().clone()
    state = {}
    core.train(m.parameters(), lambda x: core.logits(m, x), bytes(range(128)),
               1, device, lambda *_: None, size=1, ctx_len=16, seed=7, state_out=state)
    val = float(state["last_loss"])
    raw = core.pack(m, kind="trunk", training=t, optimizer_state_dict=state["optimizer_state_dict"], step=1)
    restored = core.unpack(core.ModelFactory(t).create("trunk"), raw, expected_training=t)
    if not torch.allclose(restored.tok.weight, m.tok.weight.detach().cpu()):
        raise RuntimeError("Vulkan checkpoint roundtrip failed")
    after = m.tok.weight.detach().cpu()
    if not math.isfinite(val) or not torch.isfinite(after).all() or torch.equal(before, after):
        raise RuntimeError("Vulkan training smoke did not produce finite changed weights")
    print(f"Vulkan Transformer training verified: {torchvulkan.get_device_name(device)} loss={val:.4f}", flush=True)


if __name__ == "__main__":
    if "--probe-driver" in sys.argv:
        try:
            print(json.dumps(probe_driver()))
        except (OSError, ValueError):
            print("[]")
    elif "--physical" in sys.argv:
        indices = physical_indices()
        if not indices:
            raise RuntimeError("No physical Vulkan 1.3 GPU (software renderers are excluded)")
        training_smoke(f"vulkan:{indices[0]}")
    else:
        training_smoke(sys.argv[1] if len(sys.argv) > 1 else "vulkan")
