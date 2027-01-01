"""One transaction for training configuration, architecture activation and presets.

Every mutating helper must be called with server_state.lock held. Config is
validated before the atomic persistence step; runtime state changes only after
the save succeeds. No operation here starts a job.
"""
import copy

import architecture
import config
import server_state


class ConfigBusy(ValueError):
    """The settings cannot be changed while a consumer is running."""


def guard_locked():
    if (server_state.jobs or server_state.active or server_state.merge_running
            or (server_state.pipeline or {}).get("status") == "running"
            or server_state.inference_lock.locked()):
        raise ConfigBusy("Cannot change training configuration while jobs, pipeline, merge or inference are active")


def _data_identity(t):
    # Only the selected provider affects this run. Remembering a different
    # provider's configuration or a byte tokenizer's unused file is harmless.
    tok_file = t["tokenizer"]["path"] if t["tokenizer"]["type"] == "bpe" else ""
    c=t["corpus"]
    if c["source"]=="prepared":
        return ("prepared",tok_file,c["tiles"],c["token_budget"],c.get("token_budget_mode","up_to"),t["hyperparameters"]["seed"],t["hyperparameters"]["train_val_split"])
    # Use the same rule as scheduling: capped/exact local Byte data and
    # local BPE/JSONL all require a pinned preparation. Only actual direct
    # byte inputs and externally pre-tokenized shards ignore this recipe.
    import server_training
    prepared_local=server_training.requires_preparation(t)
    budget=(c["token_budget"],c.get("token_budget_mode","up_to"),t["hyperparameters"]["seed"]) if prepared_local else ()
    return ("local",tok_file,c["source"],c["path"],c["shards_dir"],t["hyperparameters"]["train_val_split"],*budget)


def _recipe_identity(t):
    return (t["model"]["grad_checkpointing"],
            {k: v for k, v in t["hyperparameters"].items() if k != "train_val_split"})


def commit_locked(updated, *, reset_run=False):
    """Validate and persist candidate settings, then reconcile runtime pointers.

    The caller owns the lock and any operation-specific guard. Recipe edits
    keep an existing trained run pinned, but detach an empty run so the next
    start uses the new recipe. Effective data/architecture changes always detach
    the old run (never deleting its files).
    """
    t = config.validate_training(updated["training"])
    old = server_state.settings["training"]
    old_hash = config.arch_hash(old)
    new_hash = config.arch_hash(t)
    detach = reset_run or new_hash != old_hash or _data_identity(t) != _data_identity(old)
    if not detach and _recipe_identity(t) != _recipe_identity(old) and server_state.active_run_id:
        import server_training
        detach = not server_training.run_has_artifacts(server_training.active_run_dir())
    candidate = {**updated, "training": t,
                 "workers": config.reconcile_worker_slots(updated.get("workers", {}), len(t["experts"]))}
    config.save(candidate)
    server_state.settings.update(candidate)
    if detach:
        server_state.active_run_id = None
        server_state.curves.clear()
        server_state.result.clear()
        server_state.result["status"] = "Not merged yet."
    return t


def _architecture_candidate(current, info, patch, *, legacy_runtime=None):
    """Resolve the architecture and recipe independently, then validate together.

    The unified architecture owns tensor shapes, components and tokenizer type
    and vocabulary; an imported legacy path or checkpointing flag is not an
    instruction to overwrite current data or runtime settings. The legacy
    architecture-use endpoint can still explicitly provide its historical
    runtime fields.
    """
    if not info["plan"]["trainable"]:
        raise ValueError(info["plan"]["reason"])
    if not isinstance(patch, dict) or set(patch) - {"hyperparameters", "model", "preset"}:
        raise ValueError("Unified Apply accepts architecture, hyperparameters, model.grad_checkpointing and preset label only")
    hp = patch.get("hyperparameters", {})
    if not isinstance(hp, dict):
        raise ValueError("training.hyperparameters must be an object")
    if set(hp) - set(current["hyperparameters"]):
        raise ValueError("Unknown training hyperparameter")
    for section in ("steps", "lr", "batch_size"):
        if section in hp and (not isinstance(hp[section], dict)
                              or set(hp[section]) - set(current["hyperparameters"][section])):
            raise ValueError(f"Unknown or invalid hyperparameters.{section} key")
    runtime = patch.get("model", {})
    if not isinstance(runtime, dict) or set(runtime) - {"grad_checkpointing"}:
        raise ValueError("Model structure belongs to architecture; only model.grad_checkpointing belongs to the training recipe")
    spec = info["spec"]
    t = copy.deepcopy(current)
    t["model"] = copy.deepcopy(spec["model"])
    t["tokenizer"] = copy.deepcopy(spec["tokenizer"])
    t["experts"] = copy.deepcopy(spec["experts"])
    # Preserve the data-owned split even if an old complete HP object is sent.
    hp = {k: v for k, v in hp.items() if k != "train_val_split"}
    t["hyperparameters"] = config._deep_merge(current["hyperparameters"], hp)
    if "preset" in patch:
        # Metadata only: never re-apply a preset's unrelated settings.
        t["preset"] = patch["preset"]
    same_tokenizer = all(t["tokenizer"][k] == current["tokenizer"][k] for k in ("type", "vocab_size"))
    t["tokenizer"]["path"] = current["tokenizer"]["path"] if same_tokenizer else ""
    t["model"]["grad_checkpointing"] = False if t["model"]["arch_type"]=="flexolmo" else current["model"]["grad_checkpointing"]
    if isinstance(legacy_runtime, dict):
        # Compatibility for callers of /api/arch use that explicitly included
        # runtime fields, not for the unified Apply or partial specifications.
        if "path" in (legacy_runtime.get("tokenizer") or {}):
            t["tokenizer"]["path"] = spec["tokenizer"]["path"]
        if "grad_checkpointing" in (legacy_runtime.get("model") or {}):
            t["model"]["grad_checkpointing"] = spec["model"]["grad_checkpointing"]
    if "grad_checkpointing" in runtime:
        t["model"]["grad_checkpointing"] = runtime["grad_checkpointing"]
    t = config.validate_training(t)
    if architecture.manifest_for_training(t) != info["manifest"]:
        raise ValueError("Architecture activation would alter its manifest")
    return t


def apply_architecture_locked(info, patch=None, *, legacy_runtime=None):
    guard_locked()
    updated = {**server_state.settings,
               "training": _architecture_candidate(server_state.settings["training"], info,
                                                    {} if patch is None else patch,
                                                    legacy_runtime=legacy_runtime)}
    return commit_locked(updated)


def apply_training_locked(payload):
    """Unified editor payload or existing partial/full CLI configuration."""
    if not isinstance(payload, dict):
        raise ValueError("Training update must be a JSON object")
    if "architecture" in payload:
        if set(payload) - {"architecture", "training"}:
            raise ValueError("Unified Apply payload must contain architecture and optional training recipe")
        patch = payload.get("training", {})
        if not isinstance(patch, dict):
            raise ValueError("training must be an object")
        info = architecture.detail(payload["architecture"])
        return apply_architecture_locked(info, patch)
    # Legacy CLI, MCP, harness and data-only settings. Preserve the existing
    # semantics of a top-level preset and explicit partial overrides.
    guard_locked()
    preset_name = payload.get("preset")
    overrides = (payload["training"] if isinstance(payload.get("training"), dict)
                 else {k: v for k, v in payload.items() if k != "preset"})
    current = server_state.settings["training"]
    if preset_name is not None and preset_name != current.get("preset"):
        t = config.resolve_training(preset=preset_name, api_overrides=overrides or None)
    else:
        t = config.resolve_training(base=current, api_overrides=overrides or None)
    return commit_locked({**server_state.settings, "training": t})


def prepare_preset_locked(settings, name):
    """Resolve an explicit legacy full-machine preset for CLI/setup wizard."""
    guard_locked()
    return config.apply_preset(copy.deepcopy(settings), name)


def apply_operator_patch_locked(payload):
    """One validated commit for all CLI/Harness/MCP training and hardware edits."""
    candidate, training_changed = config.build_operator_candidate(server_state.settings, payload)
    if training_changed:
        guard_locked()
    commit_locked(candidate)
    return {**training_response_locked(), "hardware": server_state.settings["hardware"],
            "network": config.network_compat_view(server_state.settings)}


def training_response_locked():
    t = server_state.settings["training"]
    recipe_next = False
    if server_state.active_run_id:
        import server_training
        try:
            pinned = server_training.load_run_meta(server_state.active_run_id)["training"]
            recipe_next = _recipe_identity(t) != _recipe_identity(pinned)
        except (ValueError, KeyError, TypeError, OSError):
            pass
    return {
        "training": t,
        "arch_hash": config.arch_hash(t),
        "architecture_manifest": architecture.manifest_for_training(t),
        "recipe_applies_to_next_run": recipe_next,
        "presets": config.list_presets(),
        "active_run_id": server_state.active_run_id,
    }
