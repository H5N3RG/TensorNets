"""Registered upstream model implementations; no model downloads or remote code."""
from importlib.metadata import PackageNotFoundError, version
from torch import nn
import architecture


def transformers_version():
    try:
        return version("transformers")
    except PackageNotFoundError:
        return None


class ReferenceCausalLM(nn.Module):
    """A full causal model returns logits directly, unlike the native hidden-state trunk."""
    def __init__(self, model):
        super().__init__()
        if model["arch_type"] != "qwen3":
            raise ValueError("No registered reference causal model for this architecture")
        if transformers_version() != architecture.TRANSFORMERS_VERSION:
            raise RuntimeError(f"Qwen3 requires transformers=={architecture.TRANSFORMERS_VERSION}; update dependencies.")
        from transformers import Qwen3Config, Qwen3ForCausalLM
        # Construct only from our pinned local configuration. Never load a remote
        # model or weights, use AutoModel, or permit remote/custom code.
        self.ctx_len = model["ctx_len"]
        cfg = Qwen3Config(**architecture.qwen3_config(model))
        self.model = Qwen3ForCausalLM(cfg)
        if model.get("grad_checkpointing"):
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})

    def forward(self, token_ids):
        return self.model(input_ids=token_ids, use_cache=False).logits


def worker_error(training, node):
    """Require the reference runtime and a standard Torch device for this path."""
    arch=training["model"]["arch_type"]
    if arch not in ("qwen3","flexolmo"):
        return None
    caps=node.get("capabilities") or {}
    label="FlexOlmo" if arch=="flexolmo" else "Qwen3"
    protocol=9 if arch=="flexolmo" else 8
    if node.get("protocol",1)<protocol or caps.get("transformers_version")!=architecture.TRANSFORMERS_VERSION:
        return f"{label} requires an updated worker (protocol {protocol}, transformers=={architecture.TRANSFORMERS_VERSION})"
    if str(node.get("device","")).startswith("vulkan") or caps.get("backend")=="vulkan":
        return f"{label} reference has no verified torchvulkan path; use CPU or a standard PyTorch accelerator"
    return None
