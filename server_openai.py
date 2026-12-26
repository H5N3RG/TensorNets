"""OpenAI-compatible /v1/* inference endpoints and model resolution for TensorNets server."""
import json
import secrets
import time

from flask import request

import inference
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


def _run_openai_generate(model_name, prompt, *, max_tokens=128, temperature=0.8, top_k=40, seed=42, stop=None):
    with server_state.lock:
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


def openai_list_models():
    err = server_auth._authorize_openai(request)
    if err:
        return err
    return server_auth.json_response({"object": "list", "data": list_openai_models()})


def openai_completions():
    err = server_auth._authorize_openai(request)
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
    err = server_auth._authorize_openai(request)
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
    app.add_url_rule("/v1/models", "openai_list_models", openai_list_models, methods=["GET"])
    app.add_url_rule("/v1/completions", "openai_completions", openai_completions, methods=["POST"])
    app.add_url_rule("/v1/chat/completions", "openai_chat_completions", openai_chat_completions, methods=["POST"])
