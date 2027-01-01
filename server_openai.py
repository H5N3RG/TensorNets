"""OpenAI-compatible /v1/* inference endpoints and model resolution for TensorNets server."""
import json
import hashlib
import re
import stat
import secrets
import time

from flask import request, has_request_context, send_file

import inference
import config
import core
import architecture
from safetensors import safe_open
import server_auth
import server_state
import server_training


def _run_created_unix(rdir):
    try:
        return int(rdir.stat().st_mtime)
    except OSError:
        return int(time.time())


def list_openai_models(*, catalog=False):
    """List locally available variants; add asset metadata only for the internal catalog."""
    entries = []
    seen = set()
    with server_state.lock:
        act_id = server_state.active_run_id
    runs = server_training.list_runs()
    by_id = {r["run_id"]: r for r in runs}

    def add_run_variants(rid, prefix):
        rdir = server_training.run_dir_for(rid)
        if not rdir.is_dir():
            return
        try:
            meta = server_training.load_run_meta(rid)
            training = meta["training"]
            ah = meta["arch_hash"]
        except Exception:
            meta = {}
            training = None
            ah = by_id.get(rid, {}).get("arch_hash", "")
        created = _run_created_unix(rdir)
        for m in inference.available(rdir, training=training):
            mid = f"{prefix}:{m['id']}"
            if mid in seen:
                continue
            seen.add(mid)
            entry = {
                "id": mid,
                "object": "model",
                "created": created,
                "owned_by": "tensornets",
                "run_id": rid,
                "variant": m["id"],
                "arch_hash": ah,
            }
            if catalog:
                artifact = model_artifact(rdir, m["id"])
                entry["asset"] = {
                    "filename": artifact.name,
                    "format": "safetensors" if artifact.suffix == ".safetensors" else "checkpoint",
                    "family": "causal_lm",
                    "architecture": (training or {}).get("model", {}).get("arch_type"),
                    "origin": "imported" if meta.get("imported") else "trained" if meta else "unknown",
                }
            entries.append(entry)

    if act_id and act_id in by_id:
        add_run_variants(act_id, "tensornets")
    elif runs:
        add_run_variants(runs[0]["run_id"], "tensornets")

    for r in runs:
        add_run_variants(r["run_id"], r["run_id"])
    return entries


def discover_federated_models():
    """Read the existing Federation discovery projection, without model access."""
    if server_state.federation.is_configured():
        return server_state.federation.discover_inference_models()
    with server_state.lock:
        brk_role = bool(server_state.settings["roles"].get("broker", False))
    if brk_role:
        return server_state.broker_service.list_inference_models()
    return {"networks": [], "total_networks": 0, "total_models": 0,
            "note": "Not connected to a Broker and local Broker role is disabled"}


def model_gallery_catalog():
    """One read-only catalog for the panel, terminal CLI and Harness.

    Concrete run-qualified IDs avoid duplicate local model aliases. Remote
    advertisements are preserved, not reclassified or contacted for inference.
    """
    from server_model_import import adapters
    local = [m for m in list_openai_models(catalog=True)
             if m["id"] == m["run_id"] + ":" + m["variant"]]
    try:
        remote = discover_federated_models()
    except Exception as ex:
        # Keep local assets available even when the Broker cannot be reached.
        remote = {"error": str(ex), "networks": []}
    return {"local_models": local, "adapters": adapters()["adapters"], "federated": remote}


def model_gallery_api():
    err = server_auth._require_api_token()
    if err:
        return err
    return server_auth.json_response(model_gallery_catalog())


def advertised_inference_models():
    """Compact model list advertised by this Coordinator to a Federation Broker."""
    if not external_api_enabled():
        return []
    return [
        {
            "id": m["id"],
            "run_id": m["run_id"],
            "variant": m["variant"],
            "arch_hash": m["arch_hash"],
        }
        for m in list_openai_models()
    ]


def resolve_openai_model(requested):
    """Resolve an OpenAI model string to (run_id, run_dir, variant, resolved_model_id)."""
    models = list_openai_models()
    if not models:
        raise KeyError("No trained models are available yet")
    name = str(requested or "").strip()
    if not name or name in ("default", "tensornets", "tensornets:default"):
        first = models[0]
        return first["run_id"], server_training.run_dir_for(first["run_id"]), first["variant"], first["id"]

    for m in models:
        if m["id"] == name:
            return m["run_id"], server_training.run_dir_for(m["run_id"]), m["variant"], m["id"]

    if ":" in name:
        prefix, variant = name.split(":", 1)
        if prefix == "tensornets":
            for m in models:
                if m["variant"] == variant:
                    return m["run_id"], server_training.run_dir_for(m["run_id"]), m["variant"], m["id"]
        else:
            for m in models:
                if m["run_id"] == prefix and m["variant"] == variant:
                    return m["run_id"], server_training.run_dir_for(m["run_id"]), m["variant"], m["id"]
    else:
        # Plain variant name like "merged", "trunk", "expert0", "baseline"
        for m in models:
            if m["variant"] == name:
                return m["run_id"], server_training.run_dir_for(m["run_id"]), m["variant"], m["id"]

    raise KeyError(f"Model '{name}' not found")


def _run_openai_generate(model_name, prompt, *, max_tokens=128, temperature=0.8, top_k=40, seed=42, stop=None, **sampling):
    with server_state.lock:
        if has_request_context() and request.path.startswith("/v1/") and not external_api_enabled():
            return None, disabled_error()
        if not server_state.settings["roles"].get("coordinator"):
            return None, server_auth._openai_error("This instance's coordinator role is disabled", code=409, err_type="server_error")
        if server_state.merge_running or server_state.local_worker_name in server_state.active:
            return None, server_auth._openai_error("Coordinator is busy; wait for training or merge to finish", code=409, err_type="server_error")
        if not server_state.inference_lock.acquire(blocking=False):
            return None, server_auth._openai_error("Inference is already running", code=409, err_type="server_error")
    try:
        try:
            rid, rdir, variant, resolved_id = resolve_openai_model(model_name)
        except KeyError as ex:
            return None, server_auth._openai_error(str(ex), code=404, err_type="invalid_request_error", err_code="model_not_found")
        generated = inference.generate(
            rdir,
            variant,
            prompt,
            max_bytes=max_tokens,
            temperature=temperature,
            top_k=top_k,
            seed=seed,
            stop=stop,
            max_limit=2048,
            **sampling,
        )
        generated["resolved_model"] = resolved_id
        generated["run_id"] = rid
        server_state.event("Inference", f"/v1 {resolved_id}: {generated['generated_tokens']} tokens in {generated['seconds']} s")
        return generated, None
    except ValueError as ex:
        return None, server_auth._openai_error(str(ex), code=400)
    except Exception as ex:
        server_state.event("Inference", f"/v1 error: {ex}", "ERROR")
        return None, server_auth._openai_error(str(ex), code=500, err_type="server_error")
    finally:
        server_state.inference_lock.release()


def _parse_openai_json():
    size = request.content_length or 0
    if size < 0 or size > 2_000_000:
        return None, server_auth._openai_error("Request body too large", code=413)
    raw = request.get_data(cache=False)
    if len(raw) > 2_000_000:
        return None, server_auth._openai_error("Request body too large", code=413)
    try:
        d = json.loads(raw) if raw.strip() else {}
    except Exception:
        return None, server_auth._openai_error("Invalid JSON body", code=400)
    if not isinstance(d, dict):
        return None, server_auth._openai_error("Request body must be a JSON object", code=400)
    if d.get("stream"):
        return None, server_auth._openai_error("Streaming (stream=true) is not supported yet; set stream=false.", code=400)
    return d, None


def external_api_enabled():
    return bool(server_state.settings.get("inference_api_enabled", True)
                and server_state.settings["roles"].get("coordinator"))


def disabled_error():
    return server_auth._openai_error("External inference API is disabled", code=503, err_type="server_error")


def _authorize_inference():
    err = server_auth._authorize_openai(request)
    if err:
        return err
    if request.path.startswith("/v1/") and not external_api_enabled():
        return disabled_error()
    return None


def api_switch():
    err = server_auth._require_api_token()
    if err:
        return err
    with server_state.lock:
        if request.method == "POST":
            body = request.get_json(silent=True, force=True)
            if not isinstance(body, dict) or type(body.get("enabled")) is not bool:
                return server_auth.json_response({"error": "enabled must be boolean"}, code=400)
            updated = {**server_state.settings, "inference_api_enabled": body["enabled"]}
            try:
                config.save(updated)
            except (OSError, ValueError) as ex:
                return server_auth.json_response({"error": str(ex)}, code=500)
            server_state.settings["inference_api_enabled"] = body["enabled"]
        return server_auth.json_response({"enabled": server_state.settings.get("inference_api_enabled", True),
                                          "available": external_api_enabled()})


def model_artifact(rdir, variant):
    if variant == "merged":
        return rdir / "merged.safetensors"
    if variant in ("trunk", "baseline") or re.fullmatch(r"expert[0-9]+", variant):
        return rdir / (variant + ".pt")
    raise ValueError("Invalid model variant")


def artifact_revision(path):
    st = path.lstat()
    if not stat.S_ISREG(st.st_mode):
        raise ValueError("Only regular local checkpoint files can be deleted")
    return hashlib.sha256(f"{st.st_dev}:{st.st_ino}:{st.st_size}:{st.st_mtime_ns}:{st.st_ctime_ns}".encode()).hexdigest()


def deletion_dependency(rdir, variant):
    if rdir.is_symlink() or model_artifact(rdir, variant).is_symlink():
        return "Symbolic links cannot be deleted from the model manager."
    if variant == "trunk" and any(re.fullmatch(r"expert[0-9]+\.pt", p.name) for p in rdir.iterdir()):
        return "Delete dependent expert checkpoints before deleting their trunk."
    return None


def delete_model():
    """Delete one explicitly selected local variant; preserve the run and its history."""
    err = server_auth._require_api_token()
    if err:
        return err
    body = request.get_json(force=True, silent=True)
    ref = body.get("model") if isinstance(body, dict) else None
    revision = body.get("revision") if isinstance(body, dict) else None
    if not isinstance(ref, str) or ref.count(":") != 1 or not isinstance(revision, str):
        return server_auth.json_response({"error": "Select an exact run-qualified model and its current revision"}, code=400)
    rid, variant = ref.split(":")
    try:
        if rid == "tensornets":
            raise ValueError("Active model aliases cannot be deleted; select an exact run")
        rdir = server_training.run_dir_for(rid)
        path = model_artifact(rdir, variant)
    except ValueError as ex:
        return server_auth.json_response({"error": str(ex)}, code=400)
    with server_state.lock:
        if not server_state.settings["roles"].get("coordinator"):
            return server_auth.json_response({"error": "Coordinator disabled"}, code=409)
        pipe = server_state.pipeline
        if (server_state.merge_running or server_state.active or server_state.jobs or
                isinstance(pipe, dict) and pipe.get("status") == "running"):
            return server_auth.json_response({"error": "Wait for training, queued jobs and merge to finish"}, code=409)
        if not server_state.inference_lock.acquire(blocking=False):
            return server_auth.json_response({"error": "Wait for inference or evaluation to finish"}, code=409)
        fed = getattr(server_state, "federation", None)
        fed_lock = getattr(fed, "_lock", None)
        fed_acquired = False
        try:
            # Federation status can acquire the coordinator lock while holding
            # its own lock. Never block on the reverse order.
            if fed_lock is not None:
                fed_acquired = fed_lock.acquire(blocking=False)
                if not fed_acquired:
                    return server_auth.json_response({"error": "Federation is busy; retry when idle"}, code=409)
                leases = list(fed.active_leases.values()) + list(fed.pending_leases.values())
                if any(l.get("run_id") == rid for l in leases) or any(
                    l.get("run_id") == rid and l.get("expires_at", 0) > time.time()
                    for l in fed.lease_tokens.values()
                ):
                    return server_auth.json_response({"error": "A federated lease still references this run"}, code=409)
            if not rdir.is_dir() or rdir.is_symlink():
                return server_auth.json_response({"error": "Unknown or non-local model run"}, code=404)
            meta = server_training.load_run_meta(rid)
            available = inference.available(rdir, training=meta["training"])
            if variant not in {m["id"] for m in available}:
                return server_auth.json_response({"error": "Model variant is not available"}, code=404)
            blocked = deletion_dependency(rdir, variant)
            if blocked:
                return server_auth.json_response({"error": blocked}, code=409)
            if artifact_revision(path) != revision:
                return server_auth.json_response({"error": "Model changed since selection; refresh before deleting"}, code=409)
            # One file, no recursive removal, no implicit deletion of dependent
            # weights, run metadata, logs, datasets or independent snapshots.
            path.unlink()
            if rid == server_state.active_run_id:
                if variant == "merged":
                    server_state.result.pop("snapshot", None)
                server_state.result["status"] = f"Model variant removed: {variant}"
            remaining = [m for m in available if m["id"] != variant]
        except (ValueError, KeyError, OSError) as ex:
            return server_auth.json_response({"error": str(ex)}, code=400)
        finally:
            if fed_acquired:
                fed_lock.release()
            server_state.inference_lock.release()
    server_state.event("Inference", f"Deleted local model variant {variant}", run_id=rid)
    return server_auth.json_response({"deleted": ref, "run_id": rid, "variant": variant,
                                       "remaining": remaining})


def model_details():
    err = server_auth._require_api_token()
    if err:
        return err
    try:
        rid, rdir, variant, model_id = resolve_openai_model(request.args.get("model"))
        meta = server_training.load_run_meta(rid)
        training = meta["training"]
        model = training["model"]
        metrics = server_training._run_metrics_payload(rid)
        evaluation = server_training.load_run_eval(rid) or {}
        artifact = model_artifact(rdir, variant)
        blocked = deletion_dependency(rdir, variant)
        revision = None if blocked else artifact_revision(artifact)
        counts = core.count_parameters(training)
        selected_count = counts.get("trunk")
        selected_slots = []
        if variant == "baseline":
            selected_count = counts.get("total")
            selected_slots = list(range(len(training["experts"])))
        elif variant.startswith("expert"):
            selected_slots = [int(variant[6:])]
            selected_count += counts["experts"][selected_slots[0]]
        elif variant == "merged":
            with safe_open(str(artifact), framework="pt", device="cpu") as f:
                selected_slots = json.loads(f.metadata()["expert_slots"])
            selected_count += sum(counts["experts"][i] for i in selected_slots)
            if len(selected_slots) > 1:
                selected_count += (model["d_model"] + int(architecture.resolve_components(model, model.get("components"))["router_bias"])) * len(selected_slots)
        return server_auth.json_response({
            "model": model_id, "run_id": rid, "variant": variant,
            "created_at": meta.get("created_at"), "arch_hash": meta["arch_hash"],
            "architecture": model["arch_type"], "d_model": model["d_model"],
            "layers": model["n_layers"], "heads": model["n_heads"],
            "context": model["ctx_len"], "vocab_size": model["vocab_size"],
            "tokenizer": training["tokenizer"]["type"], "configured_experts": len(training["experts"]),
            "parameters": selected_count, "included_expert_slots": selected_slots,
            "planned_parameters": counts.get("total"),
            "artifact_bytes": artifact.stat().st_size if artifact.is_file() else None,
            "delete_revision": revision, "delete_blocked": blocked,
            "history": metrics["summary"], "validation_losses": evaluation.get("val_losses", {}),
            "posttraining": {k:meta["posttraining"].get(k) for k in ("base_run","objective","update","sequence_length")} if meta.get("posttraining") else None,
            "imported": bool(meta.get("imported")), "before_validation_loss":evaluation.get("before_loss"),
            "adapter_available":(rdir/"adapter.zip").is_file(),
        })
    except (ValueError, KeyError, OSError) as ex:
        return server_auth.json_response({"error": str(ex)}, code=404)


def download_model():
    err = server_auth._require_api_token()
    if err:
        return err
    try:
        _, rdir, variant, _ = resolve_openai_model(request.args.get("model"))
        if variant != "merged":
            raise ValueError("Select an exported Safetensors model")
        return send_file(rdir / "merged.safetensors", as_attachment=True,
                         download_name="tensornets-merged.safetensors",
                         mimetype="application/octet-stream", max_age=0)
    except (ValueError, KeyError, OSError) as ex:
        return server_auth.json_response({"error": str(ex)}, code=404)


def openai_list_models():
    err = _authorize_inference()
    if err:
        return err
    return server_auth.json_response({"object": "list", "data": list_openai_models(catalog=request.path == "/api/inference/models")})


def openai_completions():
    err = _authorize_inference()
    if err:
        return err
    d, perr = _parse_openai_json()
    if perr:
        return perr
    prompt = d.get("prompt")
    if isinstance(prompt, list):
        if len(prompt) != 1 or not isinstance(prompt[0], str):
            return server_auth._openai_error("prompt must be a string or single-element list of strings", code=400)
        prompt = prompt[0]
    if not isinstance(prompt, str) or not prompt.strip():
        return server_auth._openai_error("prompt is required and must be a non-empty string", code=400)
    max_tokens = d.get("max_tokens", 128)
    temperature = d.get("temperature", 0.8)
    top_k = d.get("top_k", 40)
    seed = d.get("seed", 42)
    stop = d.get("stop")
    generated, gerr = _run_openai_generate(
        d.get("model"),
        prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        top_k=top_k,
        seed=seed,
        stop=stop,
        **inference.sampling_options(d),
    )
    if gerr:
        return gerr
    pt = int(generated["prompt_tokens"])
    ct = int(generated["generated_tokens"])
    return server_auth.json_response({
        "id": f"cmpl-{secrets.token_hex(12)}",
        "object": "text_completion",
        "created": int(time.time()),
        "model": generated["resolved_model"],
        "choices": [
            {
                "text": generated["continuation"],
                "index": 0,
                "logprobs": None,
                "finish_reason": generated["finish_reason"],
            }
        ],
        "usage": {
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "total_tokens": pt + ct,
        },
    })


def openai_chat_completions():
    err = _authorize_inference()
    if err:
        return err
    d, perr = _parse_openai_json()
    if perr:
        return perr
    try:
        prompt = inference.format_chat_messages(d.get("messages"))
    except ValueError as ex:
        return server_auth._openai_error(str(ex), code=400)
    max_tokens = d.get("max_tokens", 128)
    temperature = d.get("temperature", 0.8)
    top_k = d.get("top_k", 40)
    seed = d.get("seed", 42)
    stop = d.get("stop")
    generated, gerr = _run_openai_generate(
        d.get("model"),
        prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        top_k=top_k,
        seed=seed,
        stop=stop,
        **inference.sampling_options(d),
    )
    if gerr:
        return gerr
    pt = int(generated["prompt_tokens"])
    ct = int(generated["generated_tokens"])
    return server_auth.json_response({
        "id": f"chatcmpl-{secrets.token_hex(12)}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": generated["resolved_model"],
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": generated["continuation"],
                },
                "finish_reason": generated["finish_reason"],
            }
        ],
        "usage": {
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "total_tokens": pt + ct,
        },
    })


def register_routes(app):
    app.add_url_rule("/api/inference/settings", "inference_settings", api_switch, methods=["GET", "POST"])
    app.add_url_rule("/api/inference/catalog", "inference_catalog", model_gallery_api, methods=["GET"])
    app.add_url_rule("/api/inference/models", "internal_inference_models", openai_list_models, methods=["GET"])
    app.add_url_rule("/api/inference/models", "delete_inference_model", delete_model, methods=["DELETE"])
    app.add_url_rule("/api/inference/chat", "internal_inference_chat", openai_chat_completions, methods=["POST"])
    app.add_url_rule("/api/inference/download", "inference_download", download_model, methods=["GET"])
    app.add_url_rule("/api/inference/details", "inference_details", model_details, methods=["GET"])
    app.add_url_rule("/v1/models", "openai_list_models", openai_list_models, methods=["GET"])
    app.add_url_rule("/v1/completions", "openai_completions", openai_completions, methods=["POST"])
    app.add_url_rule("/v1/chat/completions", "openai_chat_completions", openai_chat_completions, methods=["POST"])
