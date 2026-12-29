"""OpenAI-compatible /v1/* inference endpoints and model resolution for TensorNets server."""
import json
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


def list_openai_models():
    """List all locally available trained variants in OpenAI /v1/models format."""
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
            training = None
            ah = by_id.get(rid, {}).get("arch_hash", "")
        created = _run_created_unix(rdir)
        for m in inference.available(rdir, training=training):
            mid = f"{prefix}:{m['id']}"
            if mid in seen:
                continue
            seen.add(mid)
            entries.append({
                "id": mid,
                "object": "model",
                "created": created,
                "owned_by": "tensornets",
                "run_id": rid,
                "variant": m["id"],
                "arch_hash": ah,
            })

    if act_id and act_id in by_id:
        add_run_variants(act_id, "tensornets")
    elif runs:
        add_run_variants(runs[0]["run_id"], "tensornets")

    for r in runs:
        add_run_variants(r["run_id"], r["run_id"])
    return entries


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
        artifact = rdir / ("merged.safetensors" if variant == "merged" else
                           "trunk.pt" if variant == "trunk" else variant + ".pt")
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
            "history": metrics["summary"], "validation_losses": evaluation.get("val_losses", {}),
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
    return server_auth.json_response({"object": "list", "data": list_openai_models()})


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
    app.add_url_rule("/api/inference/models", "internal_inference_models", openai_list_models, methods=["GET"])
    app.add_url_rule("/api/inference/chat", "internal_inference_chat", openai_chat_completions, methods=["POST"])
    app.add_url_rule("/api/inference/download", "inference_download", download_model, methods=["GET"])
    app.add_url_rule("/api/inference/details", "inference_details", model_details, methods=["GET"])
    app.add_url_rule("/v1/models", "openai_list_models", openai_list_models, methods=["GET"])
    app.add_url_rule("/v1/completions", "openai_completions", openai_completions, methods=["POST"])
    app.add_url_rule("/v1/chat/completions", "openai_chat_completions", openai_chat_completions, methods=["POST"])
