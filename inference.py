"""Portable merged snapshot and byte-level autoregressive inference."""
import json
import math
import os
import tempfile
import time
from pathlib import Path
import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file
import config
import core
import architecture
import tokenizer

ARCH = {"d": core.D, "layers": core.LAYERS, "heads": core.HEADS, "context": core.CTX, "expert_widths": core.WIDTHS, "vocab": 256}
LEGACY_FORMAT = "tensornets-nursery-v1"
FORMAT = "tensornets-v2"


def _run_training(run, training=None):
    explicit=config.validate_training(training) if training is not None else None
    run_json = Path(run) / "run.json"
    if run_json.is_file():
        data = json.loads(run_json.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("training"), dict):
            t=config.validate_training(data["training"])
            manifest_path=Path(run)/"architecture-manifest.json"
            if manifest_path.is_file():
                pinned=architecture.verify_manifest(t,json.loads(manifest_path.read_text(encoding="utf-8")))
                if data.get("architecture_manifest_sha256") and data["architecture_manifest_sha256"]!=pinned["manifest_sha256"]:
                    raise ValueError("Run architecture manifest hash mismatch")
            elif data.get("architecture_manifest_sha256"):raise ValueError("Pinned architecture manifest missing")
            if explicit is not None:
                if architecture.manifest_for_training(explicit)!=architecture.manifest_for_training(t):
                    raise ValueError("Requested training architecture differs from pinned run")
                return explicit
            return t
    return explicit if explicit is not None else config.default_training()


def _check_expected_arch(actual_training, actual_hash, expected_training, label="merged.safetensors"):
    if expected_training is None:
        return
    expected_hash = config.arch_hash(expected_training)
    if actual_hash != expected_hash:
        raise ValueError(
            f"{label} was trained with {config.arch_summary(actual_training)} (arch_hash {actual_hash[:12]}); "
            f"active run uses {config.arch_summary(expected_training)} (arch_hash {expected_hash[:12]})."
        )


def export_merged(path, trunk, slots, experts, router, *, training=None, run_id=None, corpus_sha256=None, tokenizer_sha256=None, posttraining=None):
    """Store the exact accepted experts and trained router, independently of run/*.pt."""
    t = config.validate_training(training) if training is not None else config.default_training()
    n_experts = len(t["experts"])
    if len(slots) != len(experts) or len(set(slots)) != len(slots) or any(type(s) is not int or not 0 <= s < n_experts for s in slots):
        raise ValueError("Invalid expert slots")
    if bool(router is not None) != (len(slots) > 1 and t["model"]["arch_type"]!="flexolmo"):
        raise ValueError("Router does not match the number of experts")
    if t["model"]["arch_type"]=="flexolmo":
        trunk.verify_identity()
        for exp in experts:trunk.verify_specialist(exp)
    tensors = {}
    for prefix, module in [("trunk", trunk), *((f"experts.{s}", e) for s, e in zip(slots, experts)), *([("router", router)] if router is not None else [])]:
        for k,v in module.state_dict().items():
            w=v.detach().cpu().contiguous()
            # Safetensors cannot alias storage. Keep two explicit equal entries
            # for a tied imported Qwen3, while the runtime ties them again.
            if t["model"].get("qwen3",{}).get("tie_word_embeddings") and k=="model.lm_head.weight":w=w.clone()
            tensors[f"{prefix}.{k}"]=w
    ah = config.arch_hash(t)
    meta = {
        "format": FORMAT,
        "run_id": run_id or "",
        "arch_hash": ah,
        "training": json.dumps(config.arch_spec(t), sort_keys=True),
        "architecture_manifest":json.dumps(architecture.manifest_for_training(t),sort_keys=True),
        "corpus_sha256": corpus_sha256 or "",
        "tokenizer": json.dumps(t["tokenizer"], sort_keys=True),
        "tokenizer_sha256": tokenizer_sha256 or "",
        "expert_slots": json.dumps(slots),
        "router": json.dumps(router is not None),
        "created_unix": str(time.time()),
    }
    if posttraining is not None:
        meta["posttraining"]=json.dumps(posttraining,sort_keys=True,allow_nan=False)
    path = Path(path)
    fd, temp = tempfile.mkstemp(prefix=".merged-", suffix=".safetensors", dir=path.parent)
    os.close(fd)
    try:
        save_file(tensors, temp, metadata=meta)
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)
    return {
        "expert_slots": slots,
        "parameters": sum(p.numel() for module in [trunk,*experts,*([router] if router is not None else [])] for p in module.parameters()),
        "bytes": path.stat().st_size,
        "arch_hash": ah,
        "run_id": run_id or "",
    }


def load_merged_with_meta(path, expected_training=None):
    path = Path(path)
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        fmt = meta.get("format")
        if fmt == FORMAT:
            if "training" not in meta or "arch_hash" not in meta:
                raise ValueError("Snapshot missing training metadata or arch_hash")
            snap_arch = json.loads(meta["training"])
            snap_training = config.validate_training(snap_arch)
            computed_hash = config.arch_hash(snap_training)
            if meta["arch_hash"] != computed_hash:
                raise ValueError(f"Snapshot arch_hash mismatch: metadata has {meta['arch_hash'][:12]}, computed {computed_hash[:12]}")
            _check_expected_arch(snap_training, computed_hash, expected_training, label=path.name)
        elif fmt == LEGACY_FORMAT:
            if json.loads(meta.get("architecture", "null")) != ARCH:
                raise ValueError("Unknown or incompatible model architecture")
            snap_training = config.default_training()
            _check_expected_arch(snap_training, config.arch_hash(snap_training), expected_training, label=path.name)
        else:
            raise ValueError("Unknown or incompatible model architecture")

        n_experts = len(snap_training["experts"])
        slots = json.loads(meta["expert_slots"])
        has_router = json.loads(meta["router"])
        if (
            not isinstance(slots, list)
            or any(type(s) is not int or not 0 <= s < n_experts for s in slots)
            or len(set(slots)) != len(slots)
            or type(has_router) is not bool
            or has_router != (len(slots) > 1 and snap_training["model"]["arch_type"]!="flexolmo")
        ):
            raise ValueError("Invalid snapshot metadata")
        expected = set()

        def restore(prefix, module):
            state = {}
            for k in module.state_dict():
                full = f"{prefix}.{k}"
                expected.add(full)
                state[k] = f.get_tensor(full)
            module.load_state_dict(state, strict=True)
            return module.eval().requires_grad_(False)

        pinned=json.loads(meta["architecture_manifest"]) if "architecture_manifest" in meta else None
        if snap_training["model"]["arch_type"] in ("qwen3","flexolmo") and pinned is None:raise ValueError("Reference snapshot requires a pinned architecture manifest")
        factory=core.ModelFactory(snap_training,pinned)
        trunk=restore("trunk",factory.create("trunk"))
        experts=[restore(f"experts.{s}",factory.create("expert",s)) for s in slots]
        router=restore("router",factory.create("router",accepted=len(slots))) if has_router else None
        if snap_training["model"]["arch_type"]=="flexolmo":
            trunk.verify_identity()
            for exp in experts:trunk.verify_specialist(exp)
        if set(f.keys()) != expected:
            raise ValueError("Snapshot contains unexpected weights")
    return trunk, experts, router, slots, snap_training, meta


def load_merged(path, expected_training=None):
    trunk, experts, router, slots, _, _ = load_merged_with_meta(path, expected_training=expected_training)
    return trunk, experts, router, slots


def available(run, training=None):
    run = Path(run)
    if not run.is_dir():
        return []
    t = _run_training(run, training)
    n_experts = len(t["experts"])
    models = []
    if (run / "trunk.pt").is_file():
        models.append({"id": "trunk", "label": "Dense model (checkpoint)" if not n_experts else "Trunk only"})
        for s in range(n_experts):
            if (run / f"expert{s}.pt").is_file():
                models.append({"id": f"expert{s}", "label": f"Trunk + Expert {s}"})
    if (run / "merged.safetensors").is_file():
        models.insert(0, {"id": "merged", "label": "Dense model (Safetensors)" if not n_experts else "Merged model (Safetensors)"})
    if (run / "baseline.pt").is_file():
        models.append({"id": "baseline", "label": "Centrally trained baseline"})
    return models


def load_variant(run, model, training=None):
    run = Path(run)
    t = _run_training(run, training)
    n_experts = len(t["experts"])
    factory=core.ModelFactory(t)
    if model == "merged":
        # If run.json exists or explicit training was passed, enforce arch match; otherwise load self-describing snapshot.
        enforce = t if (training is not None or (run / "run.json").is_file()) else None
        return load_merged(run / "merged.safetensors", expected_training=enforce)
    if model == "baseline":
        m = core.unpack(
            factory.create("baseline"),
            (run / "baseline.pt").read_bytes(),
            expected_training=t,
            label="baseline.pt",
        ).eval().requires_grad_(False)
        tr_m, exps, rtr = factory.parts(m)
        return tr_m, exps, rtr, list(range(n_experts))
    if model == "trunk":
        trunk = core.unpack(
            factory.create("trunk"),
            (run / "trunk.pt").read_bytes(),
            expected_training=t,
            label="trunk.pt",
        ).eval().requires_grad_(False)
        return trunk, [], None, []
    if isinstance(model, str) and model.startswith("expert") and model[6:].isdigit():
        slot = int(model[6:])
        if not 0 <= slot < n_experts:
            raise ValueError("Unknown model variant")
        trunk = core.unpack(
            factory.create("trunk"),
            (run / "trunk.pt").read_bytes(),
            expected_training=t,
            label="trunk.pt",
        ).eval().requires_grad_(False)
        exp = core.unpack(
            factory.create("expert",slot),
            (run / f"expert{slot}.pt").read_bytes(),
            expected_training=t,
            label=f"expert{slot}.pt",
        ).eval().requires_grad_(False)
        return trunk, [exp], None, [slot]
    raise ValueError("Unknown model variant")


def normalize_stop(stop):
    """Normalize an OpenAI-style stop parameter (None, str, or list[str])."""
    if stop is None:
        return []
    if isinstance(stop, str):
        items = [stop]
    elif isinstance(stop, list):
        items = stop
    else:
        raise ValueError("stop must be a string or a list of strings")
    if len(items) > 8:
        raise ValueError("At most 8 stop sequences are allowed")
    cleaned = []
    for item in items:
        if not isinstance(item, str) or not item:
            raise ValueError("Each stop sequence must be a non-empty string")
        if len(item) > 256:
            raise ValueError("Each stop sequence must be at most 256 characters")
        cleaned.append(item)
    return cleaned


def _extract_message_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                parts.append(part["text"])
            elif isinstance(part, str):
                parts.append(part)
        return "".join(parts)
    raise ValueError("Message content must be a string or list of text content parts")


def format_chat_messages(messages):
    """Format OpenAI chat messages into a clean prompt string for autoregressive inference."""
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")
    lines = []
    role_labels = {
        "system": "System",
        "developer": "System",
        "user": "User",
        "assistant": "Assistant",
        "tool": "Tool",
    }
    for msg in messages:
        if not isinstance(msg, dict):
            raise ValueError("Each message must be a JSON object")
        role = str(msg.get("role", "")).strip().lower()
        if role not in role_labels:
            raise ValueError(f"Unsupported message role: {role!r}")
        text = _extract_message_text(msg.get("content", ""))
        lines.append(f"{role_labels[role]}: {text}")
    lines.append("Assistant:")
    return "\n".join(lines)


def _apply_stop(text, stops):
    earliest = None
    for s in stops:
        idx = text.find(s)
        if idx != -1 and (earliest is None or idx < earliest):
            earliest = idx
    if earliest is not None:
        return text[:earliest], True
    return text, False


SAMPLING_FIELDS = ("top_p", "min_p", "repetition_penalty", "frequency_penalty", "presence_penalty")


def sampling_options(data):
    return {name: data[name] for name in SAMPLING_FIELDS if name in data}


def _sample_token(logits, history, out, *, temperature, top_k, top_p, min_p,
                  repetition_penalty, frequency_penalty, presence_penalty, rng):
    """Apply penalties before temperature, then top-k, min-p and nucleus sampling."""
    if repetition_penalty != 1 and history:
        ids = torch.tensor(sorted(set(history)), dtype=torch.long)
        values = logits[ids]
        logits[ids] = torch.where(values < 0, values * repetition_penalty, values / repetition_penalty)
    if out and (frequency_penalty or presence_penalty):
        counts = torch.bincount(torch.tensor(out, dtype=torch.long), minlength=logits.numel())
        logits = logits - frequency_penalty * counts - presence_penalty * (counts > 0)
    if temperature == 0:
        return int(logits.argmax())
    logits = logits / temperature
    indices = None
    if top_k:
        logits, indices = torch.topk(logits, min(top_k, logits.numel()))
    if min_p:
        logits = logits.masked_fill(logits < logits.max() + math.log(min_p), -torch.inf)
    if top_p < 1:
        sorted_logits, order = logits.sort(descending=True)
        probs = sorted_logits.softmax(-1)
        # Keep the first token crossing the threshold as well as all before it.
        remove = (probs.cumsum(-1) - probs) >= top_p
        sorted_logits = sorted_logits.masked_fill(remove, -torch.inf)
        chosen = int(order[torch.multinomial(sorted_logits.softmax(-1), 1, generator=rng)].item())
    else:
        chosen = int(torch.multinomial(logits.softmax(-1), 1, generator=rng).item())
    return int(indices[chosen]) if indices is not None else chosen


def generate(
    run,
    model,
    prompt,
    max_bytes=64,
    temperature=0.8,
    top_k=40,
    seed=42,
    training=None,
    tok=None,
    stop=None,
    max_limit=256,
    *, top_p=1.0, min_p=0.0, repetition_penalty=1.0,
    frequency_penalty=0.0, presence_penalty=0.0,
):
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt.encode("utf-8")) > 32768:
        raise ValueError("Prompt: 1–32768 UTF-8 bytes")
    if type(max_bytes) is not int or not 1 <= max_bytes <= max_limit:
        raise ValueError(f"Output length: 1–{max_limit} tokens/bytes")
    if not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or not 0 <= temperature <= 2:
        raise ValueError("Temperature: 0–2")
    if type(seed) is not int or not 0 <= seed <= 2**31 - 1:
        raise ValueError("Seed: 0–2147483647")
    for name, value, low, high in (
        ("Top-p", top_p, 0.000001, 1), ("Min-p", min_p, 0, 1),
        ("Repetition penalty", repetition_penalty, 1, 2),
        ("Frequency penalty", frequency_penalty, -2, 2),
        ("Presence penalty", presence_penalty, -2, 2),
    ):
        if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"{name}: {low}–{high}")
    stops = normalize_stop(stop)
    if model not in {m["id"] for m in available(run, training=training)}:
        raise ValueError("This model variant has not been trained or saved yet")

    run_path = Path(run)
    if model == "merged":
        enforce = _run_training(run_path, training) if (training is not None or (run_path / "run.json").is_file()) else None
        trunk, experts, router, slots, eff_training, _ = load_merged_with_meta(run_path / "merged.safetensors", expected_training=enforce)
    else:
        eff_training = _run_training(run_path, training)
        trunk, experts, router, slots = load_variant(run_path, model, training=eff_training)

    if tok is None:
        tok = tokenizer.load_tokenizer(eff_training, run_dir=run_path)
    max_k = max(256, tok.vocab_size)
    if type(top_k) is not int or not 0 <= top_k <= max_k:
        raise ValueError(f"Top-k: 0–{max_k}")

    ctx_len = trunk.ctx_len
    prompt_ids = tok.encode(prompt)
    if not prompt_ids:
        raise ValueError("Prompt encoded to 0 tokens")
    history = list(prompt_ids[-ctx_len:])
    out = []
    eos_id = tok.eos_id
    finish_reason = "length"
    continuation = None
    rng = torch.Generator(device="cpu").manual_seed(seed)
    start = time.monotonic()
    with torch.inference_mode():
        for _ in range(max_bytes):
            x = torch.tensor([history[-ctx_len:]], dtype=torch.long)
            logits = core.logits(trunk, x, experts, router)[0, -1].float()
            if not torch.isfinite(logits).all():
                raise ValueError("Model produced invalid logits")
            if tok.vocab_size<logits.numel():
                logits[tok.vocab_size:]=float("-inf")
            n = _sample_token(logits, history[-ctx_len:], out, temperature=temperature,
                              top_k=top_k, top_p=top_p, min_p=min_p,
                              repetition_penalty=repetition_penalty, frequency_penalty=frequency_penalty,
                              presence_penalty=presence_penalty, rng=rng)
            if eos_id is not None and n == eos_id:
                finish_reason = "stop"
                break
            out.append(n)
            history.append(n)
            if stops:
                decoded = tok.decode(out)
                trimmed, hit = _apply_stop(decoded, stops)
                if hit:
                    continuation = trimmed
                    finish_reason = "stop"
                    break
    if continuation is None:
        continuation = tok.decode(out)
        if stops:
            continuation, hit = _apply_stop(continuation, stops)
            if hit:
                finish_reason = "stop"
    return {
        "model": model,
        "expert_slots": slots,
        "continuation": continuation,
        "generated_bytes": len(out) if (tok.type == "byte" and not stops) else len(continuation.encode("utf-8")),
        "generated_tokens": len(out),
        "prompt_tokens": len(prompt_ids),
        "finish_reason": finish_reason,
        "tokenizer_type": tok.type,
        "context_bytes": ctx_len,
        "prompt_truncated": len(prompt_ids) > ctx_len,
        "seconds": round(time.monotonic() - start, 3),
        "seed": seed,
    }
