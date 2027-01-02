"""Built-in agent harness tool handlers and /api/agent/* endpoints."""
import math
import copy
import json
import re
import sys
import time

from flask import request

import agent
import agent_auth
import agent_tns
import architecture
import config
import core
import inference
import job_events
import server_auth
import server_openai
import server_state
import server_training
import server_uploads
from tensornets.network import server_workers

_flask_app = None


def _parse_agent_json():
    size = request.content_length or 0
    if size < 0 or size > 2_000_000:
        return None, server_auth.json_response({"error": "Request body too large"}, code=413)
    raw = request.get_data(cache=False)
    if len(raw) > 2_000_000:
        return None, server_auth.json_response({"error": "Request body too large"}, code=413)
    if not raw.strip():
        return {}, None
    try:
        data = json.loads(raw)
    except Exception:
        return None, server_auth.json_response({"error": "Invalid JSON body"}, code=400)
    if not isinstance(data, dict):
        return None, server_auth.json_response({"error": "Request body must be a JSON object"}, code=400)
    return data, None


def _internal_api(method: str, path: str, payload=None):
    """Invoke our own coordinator Flask routes via WSGI test_client for 100% consistent behavior."""
    if path.split("?",1)[0].rstrip("/") == "/api/operator/custom-node-approval":
        raise ValueError("Agent cannot grant or revoke custom-node trust")
    client = _flask_app.test_client()
    headers = {"X-Token": server_state.TOKEN,"X-TNS-Internal-Agent":"1"}
    if method == "GET":
        resp = client.get(path, headers=headers)
    elif method == "PUT":
        resp = client.put(path, headers=headers, data=json.dumps(payload or {}), content_type="application/json")
    elif method == "DELETE":
        resp = client.delete(path,headers=headers,json=payload or {})
    else:
        resp = client.post(path, headers=headers, data=json.dumps(payload or {}), content_type="application/json")
    try:
        data = json.loads(resp.get_data(as_text=True) or "{}")
    except Exception:
        data = {"raw": resp.get_data(as_text=True)[:500]}
    if resp.status_code >= 400:
        msg = data.get("error", f"HTTP {resp.status_code}") if isinstance(data, dict) else f"HTTP {resp.status_code}"
        if isinstance(msg, dict):
            msg = msg.get("message") or str(msg)
        raise RuntimeError(f"{method} {path} failed ({resp.status_code}): {msg}")
    return data


_stop_training_jobs = server_training.stop_training_jobs


def _agent_tool_get_status(args):
    st = _internal_api("GET", "/api/state")
    nodes_map = st.get("nodes") or {}
    online = [n for n, v in nodes_map.items() if v.get("online")]
    return {
        "run_id": st.get("run_id"),
        "corpus_ready": st.get("corpus_ready"),
        "training_data_ready":st.get("training_data_ready",st.get("corpus_ready")),
        "preprocessing_required":st.get("preprocessing_required",False),
        "merge_running": st.get("merge_running"),
        "workers_total": len(nodes_map),
        "workers_online": online,
        "queued_jobs": list((st.get("queued") or {}).keys()),
        "files": st.get("files") or [],
        "inference_models": st.get("inference_models") or [],
        "result": st.get("result") or {},
        "preset": (st.get("training") or {}).get("preset"),
        "arch_summary": config.arch_summary(st["training"]) if st.get("training") else "",
        "roles": st.get("roles"),
        "pipeline": st.get("pipeline"),
    }


def _agent_tool_get_logs(args):
    a = args or {}
    limit = max(1, min(200, int(a.get("limit") or 40)))
    level_f = str(a.get("level") or "").strip().upper()
    source_f = str(a.get("source") or "").strip().lower()
    category_f = str(a.get("category") or "").strip().lower()
    search_f = str(a.get("search") or "").strip().casefold()
    run_q = str(a.get("run_id") or "").strip()
    source_kind = "memory"
    if run_q:
        if not server_state._run_exists(run_q):
            raise ValueError(f"Unknown run: {run_q}")
        entries = server_state.read_run_logs(run_q)
        source_kind = "run"
    else:
        # EventLog.read returns the list under "events" (not "entries").
        entries = list(server_state.logs.tail(5000).get("events") or [])
        if not entries:
            rid = server_state._log_target_run_id()
            if rid:
                entries = server_state.read_run_logs(rid)
                run_q = rid
                source_kind = "run"
    if level_f:
        entries = [e for e in entries if str(e.get("level", "")).upper() == level_f]
    if source_f:
        entries = [e for e in entries if source_f in str(e.get("source", "")).lower()]
    if category_f:
        entries = [e for e in entries if str(e.get("category", "system")).lower() == category_f]
    if search_f:
        entries = [e for e in entries if search_f in json.dumps(e, ensure_ascii=False).casefold()]
    return {
        "entries": entries[-limit:],
        "total_matched": len(entries),
        "run_id": run_q or None,
        "source": source_kind,
    }


def _agent_tool_list_workers(args):
    st = _internal_api("GET", "/api/state")
    return {"workers": st.get("nodes") or {}, "queued": st.get("queued") or {}}


def _agent_tool_get_training_config(args):
    tr = _internal_api("GET", "/api/training")
    t = tr.get("training") or server_state.settings["training"]
    res = {
        "training": t,
        "hardware": dict(server_state.settings.get("hardware") or {}),
        "network": {"checkpoint_upload_limit_bytes": server_uploads.checkpoint_limit()},
        "arch_summary": config.arch_summary(t),
    }
    try:
        res["params"] = core.count_parameters(t)
    except Exception as ex:
        res["params"] = None
        res["params_warning"] = str(ex)
    return res


def _agent_tool_list_presets(args):
    return _internal_api("GET", "/api/presets")


def _agent_tool_get_federation_status(args):
    return _internal_api("GET", "/api/federation/status")


def _extract_error_response_message(resp, fallback="Request failed"):
    """Extract a clean, human-readable error message from a Flask Response or (Response, code) tuple."""
    obj = resp[0] if isinstance(resp, tuple) and resp else resp
    msg = None
    if hasattr(obj, "get_json"):
        try:
            body = obj.get_json(silent=True)
            if isinstance(body, dict):
                err = body.get("error")
                if isinstance(err, dict):
                    msg = err.get("message") or err.get("type")
                elif isinstance(err, str):
                    msg = err
                elif isinstance(body.get("message"), str):
                    msg = body.get("message")
        except Exception:
            msg = None
    if not msg and hasattr(obj, "get_data"):
        try:
            raw_txt = obj.get_data(as_text=True).strip()
            if raw_txt:
                msg = raw_txt
        except Exception:
            msg = None
    if not msg:
        return fallback
    clean = re.sub(r"[\x00-\x1f\x7f]+", " ", str(msg)).strip()
    return clean[:400] if clean else fallback


def _agent_tool_run_inference(args):
    prompt = str((args or {}).get("prompt") or "").strip()
    if not prompt:
        raise ValueError("prompt is required")
    model = str((args or {}).get("model") or "merged").strip()
    max_tokens = int((args or {}).get("max_tokens") or 80)
    temperature = float((args or {}).get("temperature") if (args or {}).get("temperature") is not None else 0.8)
    options = {k: args[k] for k in ("top_k", "seed", "stop", *inference.SAMPLING_FIELDS) if k in args}
    if ":" in model:
        generated, gerr = server_openai._run_openai_generate(model, prompt, max_tokens=max_tokens, temperature=temperature, **options)
        if gerr is not None:
            raise RuntimeError(_extract_error_response_message(gerr, fallback="Inference failed for requested model"))
        return generated
    return _internal_api("POST", "/api/infer", {
        "prompt": prompt,
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        **options,
    })


def _agent_tool_apply_preset(args):
    preset = str((args or {}).get("preset") or "").strip()
    if not preset:
        raise ValueError("preset is required")
    return _internal_api("POST", "/api/presets/apply", {"preset": preset})


def _agent_tool_start_training(args):
    a = args or {}
    payload = {"type": a.get("type")}
    if a.get("node"):
        payload["node"] = a["node"]
    if a.get("steps") is not None:
        payload["steps"] = int(a["steps"])
    if a.get("slot") is not None:
        payload["slot"] = int(a["slot"])
    if a.get("resume") is not None:
        payload["resume"] = bool(a["resume"])
    if a.get("resume_run_id"):
        payload["resume_run_id"] = str(a["resume_run_id"])
        payload["resume"] = True
    if a.get("new_run"):
        payload["new_run"] = True
    return _internal_api("POST", "/api/start", payload)


def _agent_tool_stop_training(args):
    return _internal_api("POST", "/api/training/stop", {"node": str((args or {}).get("node") or "")})


# Compatibility names used by older integrations; action logic lives in server_workers.
from tensornets.network.server_workers import _resolve_worker_id, _parse_slot_request

def _agent_tool_set_worker_enabled(args):
    return server_workers.update_worker_assignment(args)


# Kept for older callers/tests; preflight itself is a Coordinator operation.
_corpus_status = server_training._corpus_status

def _agent_tool_training_preflight(args):
    return server_training.training_preflight()


def _agent_tool_list_runs(args):
    import server_runs
    return server_runs.inventory()


def _tns_run_delete(args):
    import server_runs
    if not args.get("confirm"):raise ValueError("Use --confirm to explicitly remove this run and all its checkpoints")
    rid=args["run_id"]
    row=next((x for x in server_runs.inventory()["runs"] if x["run_id"]==rid),None)
    if not row or not row.get("delete_revision"):raise ValueError("Unknown or non-removable saved run")
    return server_runs.delete(rid,row["delete_revision"])


def _agent_tool_get_run_metrics(args):
    a = args or {}
    rid = str(a.get("run_id") or "").strip()
    if not rid:
        rid = server_state.active_run_id or server_state.latest_persisted_run_id(server_state.METRICS_FILE) or ""
        if not rid:
            runs = server_training.list_runs()
            rid = runs[0]["run_id"] if runs else ""
    if not rid:
        return {"run_id": None, "curves": {}, "summary": {}, "records": [], "persisted": False, "message": "No runs found."}
    if not server_state._run_exists(rid):
        raise ValueError(f"Unknown run: {rid}")
    payload = server_training._run_metrics_payload(rid)
    if not payload["curves"] and rid == server_state.active_run_id:
        with server_state.lock:
            payload["curves"] = {k: list(v) for k, v in server_state.curves.items()}
        payload["source"] = "memory"
    return payload


def _get_agent_settings_snapshot():
    with server_state.lock:
        return {
            "agent": dict(server_state.settings.get("agent") or config.default_agent()),
            "providers": list(server_state.settings.get("providers") or []),
        }


def _agent_tool_broker_index(args):
    """Return the strictly allowlisted broker participant index (no tokens, IPs, paths, or corpus)."""
    return server_state.federation.broker_index_for_ui()


def _tns_config_set(args):
    return _internal_api("POST", "/api/config/patch", args or {})


def _tns_start(args):
    a = args or {}
    if not server_state.settings["roles"]["coordinator"]:
        raise RuntimeError("This instance's coordinator role is disabled")
    if a.get("preset"):
        _agent_tool_apply_preset({"preset": a["preset"]})
    job_type = a.get("job_type") or "trunk"
    if job_type == "expert" and a.get("all_experts"):
        resume = a.get("resume")
        resume_flag = resume not in (None, False, "")
        resume_rid = resume.strip() if isinstance(resume, str) and resume.strip() else None
        return server_training.start_pipeline(
            steps=int(a["steps"]) if a.get("steps") is not None else None,
            resume=resume_flag,
            resume_run_id=resume_rid,
            no_merge=True,
            experts_only=True,
        )
    payload = {"type": job_type}
    node = str(a.get("node") or "").strip()
    if node:
        payload["node"] = _resolve_worker_id(node)
    if a.get("slot") is not None:
        payload["slot"] = int(a["slot"])
    if a.get("steps") is not None:
        payload["steps"] = int(a["steps"])
    resume = a.get("resume")
    if resume not in (None, False, ""):
        payload["resume"] = True
        if isinstance(resume, str):
            payload["resume_run_id"] = resume.strip()
    if a.get("new_run"):
        if payload.get("resume"):
            raise ValueError("Use either --new-run or --resume, not both.")
        payload["new_run"] = True
    return _agent_tool_start_training(payload)


def _tns_pipeline(args):
    a = args or {}
    if not server_state.settings["roles"]["coordinator"]:
        raise RuntimeError("This instance's coordinator role is disabled")
    if a.get("preset"):
        _agent_tool_apply_preset({"preset": a["preset"]})
    resume = a.get("resume")
    resume_flag = resume not in (None, False, "")
    resume_rid = resume.strip() if isinstance(resume, str) and resume.strip() else None
    new_run = bool(a.get("new_run", False))
    if new_run and (resume_flag or resume_rid):
        raise ValueError("Use either --new-run or --resume, not both.")
    return server_training.start_pipeline(
        steps=int(a["steps"]) if a.get("steps") is not None else None,
        new_run=new_run,
        resume=resume_flag,
        resume_run_id=resume_rid,
        no_merge=bool(a.get("no_merge", False)),
    )


def _tns_wait(args):
    a = args or {}
    timeout = float(a.get("timeout") if a.get("timeout") is not None else 600.0)
    poll = float(a.get("poll") if a.get("poll") is not None else 2.0)
    timeout = max(0.05, min(3600.0, timeout))
    poll = max(0.05, min(30.0, poll))
    t0 = time.monotonic()
    timed_out = False
    completed = False

    while True:
        with server_state.lock:
            queued = dict(server_state.jobs)
            active = dict(server_state.active)
            merging = bool(server_state.merge_running)
            pipe = copy.deepcopy(server_state.pipeline) if isinstance(server_state.pipeline, dict) else None
            w_errors = {
                wn: err
                for wn, err in server_state.worker_errors.items()
                if err and (server_state.settings.get("workers", {}).get(wn) or {}).get("enabled")
            }
        pipe_running = bool(pipe and pipe.get("status") == "running")
        pipe_failed = bool(pipe and pipe.get("status") in ("failed", "stopped"))
        busy = bool(queued or active or merging or pipe_running)

        if not busy:
            completed = (not w_errors) and (not pipe_failed)
            timed_out = False
            break
        if (w_errors or pipe_failed) and not active and not queued and not merging:
            completed = False
            timed_out = False
            break
        elapsed = time.monotonic() - t0
        if elapsed >= timeout:
            completed = False
            timed_out = True
            break
        time.sleep(min(poll, max(0.01, timeout - elapsed)))

    elapsed_s = round(time.monotonic() - t0, 3)
    with server_state.lock:
        rid = server_state.active_run_id
        rdir = server_training.active_run_dir()
        active_list = [
            {"worker": wn, "type": j.get("type"), "slot": j.get("slot")}
            for wn, j in server_state.active.items()
            if isinstance(j, dict)
        ]
        queued_list = [
            {"worker": wn, "type": j.get("type"), "slot": j.get("slot")}
            for wn, j in server_state.jobs.items()
            if isinstance(j, dict)
        ]
        merging = bool(server_state.merge_running)
        pipe = copy.deepcopy(server_state.pipeline) if isinstance(server_state.pipeline, dict) else None
        w_errors = {
            wn: err
            for wn, err in server_state.worker_errors.items()
            if err and (server_state.settings.get("workers", {}).get(wn) or {}).get("enabled")
        }
        res_copy = dict(server_state.result)
        curves_snap = {k: list(v) for k, v in server_state.curves.items()}

    artifacts = []
    if rdir is not None and rdir.is_dir():
        artifacts = sorted(
            p.name for p in rdir.iterdir()
            if p.is_file() and (p.suffix == ".pt" or p.name.endswith(".safetensors"))
        )

    latest_metrics = {}
    if not curves_snap and rid:
        _, curves_snap = server_state.load_run_metrics(rid)
    for k, pts in curves_snap.items():
        if pts:
            last = pts[-1]
            latest_metrics[k] = {"step": last[0], "loss": last[1]}

    return {
        "completed": completed,
        "timed_out": timed_out,
        "elapsed_s": elapsed_s,
        "run_id": rid,
        "active_jobs": active_list,
        "queued_jobs": queued_list,
        "merging": merging,
        "pipeline": pipe,
        "artifacts": artifacts,
        "latest_metrics": latest_metrics,
        "worker_errors": w_errors,
        "result": res_copy,
    }


def _tns_metrics(args):
    a = args or {}
    res = _agent_tool_get_run_metrics({"run_id": a.get("run_id") or ""})
    limit = a.get("limit")
    if limit is not None and isinstance(res, dict):
        n = max(1, int(limit))
        if isinstance(res.get("curves"), dict):
            res["curves"] = {k: (v[-n:] if isinstance(v, list) else v) for k, v in res["curves"].items()}
        if isinstance(res.get("records"), list):
            res["records"] = res["records"][-n:]
    return res


def _runtime_secrets():
    out = []
    tok = getattr(server_state, "TOKEN", "")
    if isinstance(tok, str) and tok:
        out.append(tok)
    try:
        fed = getattr(server_state, "federation", None)
        bt = getattr(fed, "broker_token", "") if fed is not None else ""
        if isinstance(bt, str) and bt:
            out.append(bt)
    except Exception:
        pass
    return out



_DEFAULT_EVAL_PROMPTS = ("The ", "In the beginning ", "TensorNets ")


def _parse_eval_prompts(raw_prompts):
    text = str(raw_prompts or "").strip()
    if not text:
        return []
    if text.lower() == "default":
        return list(_DEFAULT_EVAL_PROMPTS)
    parts = [p.strip() for p in text.split(";") if p.strip()]
    return parts[:12]


def _run_prompt_suite(rdir, model_variant, prompts, *, max_tokens=48):
    results = []
    for pr in prompts:
        t0 = time.monotonic()
        gen = inference.generate(
            rdir,
            model_variant,
            pr,
            max_bytes=max(1, min(2048, int(max_tokens))),
            temperature=0.0,
            top_k=40,
            seed=42,
            max_limit=2048,
        )
        latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
        results.append({
            "model": model_variant,
            "prompt": pr,
            "output": gen.get("continuation", ""),
            "full_text": gen.get("text", ""),
            "generated_tokens": gen.get("generated_tokens", gen.get("generated_bytes", 0)),
            "latency_ms": latency_ms,
        })
    return results


def _resolve_target_run_id(explicit_run_id=""):
    rid = str(explicit_run_id or "").strip()
    if rid:
        if not server_state._run_exists(rid):
            raise ValueError(f"Unknown run: {rid}")
        return rid
    if server_state.active_run_id and server_state._run_exists(server_state.active_run_id):
        return server_state.active_run_id
    runs = server_training.list_runs()
    if runs:
        return runs[0]["run_id"]
    raise ValueError("No training run found. Train a model first or pass --run <run_id>.")


def _tns_eval(args):
    a = args or {}
    explicit_rid = str(a.get("run_id") or "").strip()
    try:
        rid = _resolve_target_run_id(explicit_rid)
    except ValueError as ex:
        if explicit_rid:
            raise
        return {
            "run_id": None,
            "preset": (server_state.settings.get("training") or {}).get("preset"),
            "arch_hash": None,
            "available_models": [],
            "val_losses": {},
            "perplexities": {},
            "gate": None,
            "summary": "",
            "prompt_results": [],
            "warnings": [str(ex)],
        }
    meta = server_training.load_run_meta(rid)
    training = meta["training"]
    rdir = server_training.run_dir_for(rid)
    model_req = str(a.get("model") or "").strip()
    compute_val = bool(a.get("compute_val", False))
    max_tokens = int(a.get("max_tokens") or 48)
    prompts = _parse_eval_prompts(a.get("prompts") or "")

    avail = [m["id"] for m in inference.available(rdir, training=training)]
    existing = server_training.load_run_eval(rid)
    warnings = []

    need_live = compute_val or (existing is None and bool(avail)) or (
        bool(model_req) and model_req in avail and (not existing or model_req not in (existing.get("val_losses") or {}))
    )
    if need_live:
        eval_doc = server_training.evaluate_run_variants(
            rid,
            variants=[model_req] if (model_req and compute_val) else ([model_req] if (model_req and existing is not None) else None),
            save=True,
        )
        warnings.extend(eval_doc.get("warnings") or [])
    else:
        eval_doc = dict(existing or {})

    val_losses = dict(eval_doc.get("val_losses") or {})
    perplexities = dict(eval_doc.get("perplexities") or {})
    if model_req and model_req in val_losses:
        val_losses = {model_req: val_losses[model_req]}
        perplexities = {model_req: perplexities.get(model_req, server_training._perplexity(val_losses[model_req]))}

    prompt_results = []
    if prompts:
        if model_req:
            target_models = [model_req] if model_req in avail else []
            if not target_models:
                warnings.append(f"Cannot run prompts: variant '{model_req}' not available in run {rid}.")
        else:
            target_models = ["merged"] if "merged" in avail else avail[:1]
            if not target_models:
                warnings.append(f"Cannot run prompts: no trained model checkpoints in run {rid}.")
        for tm in target_models:
            prompt_results.extend(_run_prompt_suite(rdir, tm, prompts, max_tokens=max_tokens))

    return {
        "run_id": rid,
        "preset": training.get("preset"),
        "arch_hash": meta.get("arch_hash") or config.arch_hash(training),
        "available_models": avail,
        "val_losses": val_losses,
        "perplexities": perplexities,
        "gate": eval_doc.get("gate"),
        "summary": eval_doc.get("summary") or "",
        "prompt_results": prompt_results,
        "warnings": warnings,
    }


def _final_train_losses(run_id):
    _, curves = server_state.load_run_metrics(run_id)
    out = {}
    for name, pts in curves.items():
        if pts:
            out[name] = {"step": pts[-1][0], "loss": pts[-1][1]}
    return out


def _arch_brief(training):
    m = training.get("model") or {}
    params = core.count_parameters(training)
    return {
        "preset": training.get("preset"),
        "arch_type": m.get("arch_type"),
        "d_model": m.get("d_model"),
        "n_layers": m.get("n_layers"),
        "n_heads": m.get("n_heads"),
        "ctx_len": m.get("ctx_len"),
        "n_experts": len(training.get("experts") or []),
        "params_total": params.get("total"),
    }


def _pick_best_variant(val_losses):
    """Pick the best variant: lowest val_loss, tie-broken by primary artifact order merged > baseline > trunk."""
    numeric = {}
    for name, value in (val_losses or {}).items():
        try:
            v = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(v):
            numeric[name] = v
    if not numeric:
        return None
    priority = {"merged": 0, "baseline": 1, "trunk": 2}
    return min(numeric, key=lambda n: (numeric[n], priority.get(n, 3), n))


def _best_overall_comparison(vl_a, vl_b, ppl_a, ppl_b):
    """Best-variant-vs-best-variant comparison across two runs (cross-strategy friendly)."""
    va = _pick_best_variant(vl_a)
    vb = _pick_best_variant(vl_b)
    if va is None or vb is None:
        return None
    la, lb = float(vl_a[va]), float(vl_b[vb])
    pa = ppl_a.get(va, server_training._perplexity(la))
    pb = ppl_b.get(vb, server_training._perplexity(lb))
    try:
        ppl_delta = round(float(pb) - float(pa), 6)
    except (TypeError, ValueError):
        ppl_delta = None
    return {
        "variant_a": va,
        "variant_b": vb,
        "val_loss_a": la,
        "val_loss_b": lb,
        "val_loss_delta": round(lb - la, 6),
        "val_loss_pct": round((lb - la) / la * 100.0, 4) if la != 0 else None,
        "perplexity_a": pa,
        "perplexity_b": pb,
        "perplexity_delta": ppl_delta,
        "winner": "run_a" if la < lb else ("run_b" if lb < la else "tie"),
    }


def _tns_compare(args):
    a = args or {}
    target_a = str(a.get("target_a") or "").strip()
    target_b = str(a.get("target_b") or "").strip()
    model_req = str(a.get("model") or "").strip()
    max_tokens = int(a.get("max_tokens") or 48)
    prompts = _parse_eval_prompts(a.get("prompts") or "")

    if not target_a or not target_b:
        raise ValueError("Two targets are required: tns compare <run_a|var_a> <run_b|var_b>")

    a_is_run = server_state._run_exists(target_a)
    b_is_run = server_state._run_exists(target_b)

    # Case 1: Compare two runs side-by-side
    if a_is_run and b_is_run:
        meta_a = server_training.load_run_meta(target_a)
        meta_b = server_training.load_run_meta(target_b)
        rdir_a = server_training.run_dir_for(target_a)
        rdir_b = server_training.run_dir_for(target_b)
        brief_a = _arch_brief(meta_a["training"])
        brief_b = _arch_brief(meta_b["training"])
        config_diff = {
            k: {"a": brief_a[k], "b": brief_b[k]}
            for k in brief_a
            if brief_a[k] != brief_b[k]
        }

        eval_a = server_training.load_run_eval(target_a)
        if eval_a is None:
            eval_a = server_training.evaluate_run_variants(target_a, variants=[model_req] if model_req else None, save=True)
        eval_b = server_training.load_run_eval(target_b)
        if eval_b is None:
            eval_b = server_training.evaluate_run_variants(target_b, variants=[model_req] if model_req else None, save=True)

        vl_a = dict(eval_a.get("val_losses") or {})
        vl_b = dict(eval_b.get("val_losses") or {})
        ppl_a = dict(eval_a.get("perplexities") or {})
        ppl_b = dict(eval_b.get("perplexities") or {})

        variant = model_req
        if not variant:
            for cand in ("merged", "trunk", "baseline"):
                if cand in vl_a and cand in vl_b:
                    variant = cand
                    break
            if not variant:
                shared = sorted(set(vl_a) & set(vl_b))
                variant = shared[0] if shared else ""

        comparison = {}
        if variant and variant in vl_a and variant in vl_b:
            la, lb = float(vl_a[variant]), float(vl_b[variant])
            delta = round(lb - la, 6)
            winner = target_a if la < lb else (target_b if lb < la else "tie")
            comparison = {
                "variant": variant,
                "val_loss_a": la,
                "val_loss_b": lb,
                "perplexity_a": ppl_a.get(variant, server_training._perplexity(la)),
                "perplexity_b": ppl_b.get(variant, server_training._perplexity(lb)),
                "delta_val_loss": delta,
                "winner": winner,
            }

        best_overall = _best_overall_comparison(vl_a, vl_b, ppl_a, ppl_b)
        if best_overall is not None:
            comparison["best_overall"] = best_overall

        prompt_comparisons = []
        if prompts:
            avail_a = [m["id"] for m in inference.available(rdir_a, training=meta_a["training"])]
            avail_b = [m["id"] for m in inference.available(rdir_b, training=meta_b["training"])]
            va = variant if variant in avail_a else ("merged" if "merged" in avail_a else (avail_a[0] if avail_a else ""))
            vb = variant if variant in avail_b else ("merged" if "merged" in avail_b else (avail_b[0] if avail_b else ""))
            if va and vb:
                res_a = _run_prompt_suite(rdir_a, va, prompts, max_tokens=max_tokens)
                res_b = _run_prompt_suite(rdir_b, vb, prompts, max_tokens=max_tokens)
                for pa, pb in zip(res_a, res_b):
                    prompt_comparisons.append({
                        "prompt": pa["prompt"],
                        "a": {"run_id": target_a, "model": va, "output": pa["output"], "latency_ms": pa["latency_ms"]},
                        "b": {"run_id": target_b, "model": vb, "output": pb["output"], "latency_ms": pb["latency_ms"]},
                    })

        return {
            "mode": "runs",
            "run_a": target_a,
            "run_b": target_b,
            "arch_a": brief_a,
            "arch_b": brief_b,
            "config_diff": config_diff,
            "final_train_loss_a": _final_train_losses(target_a),
            "final_train_loss_b": _final_train_losses(target_b),
            "val_losses_a": vl_a,
            "val_losses_b": vl_b,
            "perplexities_a": ppl_a,
            "perplexities_b": ppl_b,
            "comparison": comparison,
            "prompt_comparisons": prompt_comparisons,
        }

    # Case 2: Compare two variants within the active/latest run
    if not a_is_run and not b_is_run:
        rid = _resolve_target_run_id("")
        meta = server_training.load_run_meta(rid)
        rdir = server_training.run_dir_for(rid)
        avail = [m["id"] for m in inference.available(rdir, training=meta["training"])]
        if target_a not in avail or target_b not in avail:
            raise ValueError(
                f"Targets '{target_a}' and '{target_b}' are neither known run IDs nor both available variants "
                f"in run {rid} (available: {', '.join(avail) or 'none'})."
            )
        ev = server_training.load_run_eval(rid) or {}
        missing = [v for v in (target_a, target_b) if v not in (ev.get("val_losses") or {})]
        if missing:
            ev = server_training.evaluate_run_variants(rid, variants=missing, save=True)
        vl = dict(ev.get("val_losses") or {})
        ppl = dict(ev.get("perplexities") or {})
        comparison = {}
        if target_a in vl and target_b in vl:
            la, lb = float(vl[target_a]), float(vl[target_b])
            comparison = {
                "val_loss_a": la,
                "val_loss_b": lb,
                "perplexity_a": ppl.get(target_a, server_training._perplexity(la)),
                "perplexity_b": ppl.get(target_b, server_training._perplexity(lb)),
                "delta_val_loss": round(lb - la, 6),
                "winner": target_a if la < lb else (target_b if lb < la else "tie"),
            }
        prompt_comparisons = []
        if prompts:
            res_a = _run_prompt_suite(rdir, target_a, prompts, max_tokens=max_tokens)
            res_b = _run_prompt_suite(rdir, target_b, prompts, max_tokens=max_tokens)
            for pa, pb in zip(res_a, res_b):
                prompt_comparisons.append({
                    "prompt": pa["prompt"],
                    "a": {"model": target_a, "output": pa["output"], "latency_ms": pa["latency_ms"]},
                    "b": {"model": target_b, "output": pb["output"], "latency_ms": pb["latency_ms"]},
                })
        return {
            "mode": "variants",
            "run_id": rid,
            "variant_a": target_a,
            "variant_b": target_b,
            "arch": _arch_brief(meta["training"]),
            "comparison": comparison,
            "prompt_comparisons": prompt_comparisons,
        }

    missing_run = target_b if a_is_run else target_a
    raise ValueError(f"Unknown run: {missing_run}")


def _tns_files_list(args):
    import server_data
    with server_state.lock:
        listing = server_training.list_managed_files()
        library = server_data.inventory(listing)
        return {**listing,"files":library["files"],"selected_dataset":library["active_ref"]}


def _tns_corpus_use(args):
    ref = (args or {}).get("ref", "")
    if isinstance(ref,str) and ref.startswith(("file:", "shards:")):
        import server_data
        return server_data.bind(ref,{})
    return server_training.activate_corpus_ref(ref)


def _tns_files_delete(args):
    import server_data
    ref = str((args or {}).get("ref", "") or "").strip()
    if ref.startswith("up-"):
        ref = "upload:"+ref
    result = server_data.remove(ref,force=(args or {}).get("force",False))
    return {**result, "ok":True,"deleted":ref}


def _tns_corpus_inspect(args):
    return _internal_api("POST","/api/data/builder",{"action":"inspect"})

def _tns_corpus_build(args):
    return _internal_api("POST","/api/data/builder",agent_tns.corpus_build_request(args or {}))


def _tns_operator(cmd_id,args):
    if cmd_id.startswith(("web ","custom-node ")) or cmd_id in ("graph apply","graph new","graph save-as"):
        serialized=json.dumps(args,ensure_ascii=False)
        if any(secret in serialized for secret in _runtime_secrets()) or agent_tns._SECRET_VALUE_RE.search(serialized):
            raise ValueError("Credentials must not be sent to web providers or stored in workflow graphs")
    return _internal_api(*agent_tns.operator_request(cmd_id,args))


def _tns_corpus_status(args):
    from urllib.parse import quote
    job=(args or {}).get("id","")
    return _internal_api("GET","/api/data/builder"+("?id="+quote(job,safe="") if job else ""))


def _tns_arch(args):
    # The parsed payload is already JSON-only. This is the exact same API
    # used by the normal CLI and Studio; no duplicated architecture rules.
    try:
        return _internal_api("POST", "/api/arch", args)
    except RuntimeError as ex:
        raise RuntimeError(agent_tns.sanitize_output(str(ex), extra_secrets=_runtime_secrets())) from None


_TNS_HANDLERS = {
    "status": _agent_tool_get_status,
    "preflight": _agent_tool_training_preflight,
    "presets": _agent_tool_list_presets,
    "config get": _agent_tool_get_training_config,
    "config set": _tns_config_set,
    "workers": _agent_tool_list_workers,
    "worker set": _agent_tool_set_worker_enabled,
    "runs": _agent_tool_list_runs,
    "run delete": _tns_run_delete,
    "metrics": _tns_metrics,
    "logs": _agent_tool_get_logs,
    "index": _agent_tool_broker_index,
    "federation": _agent_tool_get_federation_status,
    "infer": _agent_tool_run_inference,
    "eval": _tns_eval,
    "compare": _tns_compare,
    "start": _tns_start,
    "pipeline": _tns_pipeline,
    "wait": _tns_wait,
    "stop": _agent_tool_stop_training,
    "files list": _tns_files_list,
    "corpus use": _tns_corpus_use,
    "corpus prepare":lambda a:_internal_api(*agent_tns.corpus_preparation_request("prepare",a)),
    "corpus preparation":lambda a:_internal_api(*agent_tns.corpus_preparation_request("preparation",a)),
    "corpus prepstop":lambda a:_internal_api(*agent_tns.corpus_preparation_request("prepstop",a)),
    "corpus status": _tns_corpus_status,
    "corpus build": _tns_corpus_build,
    "corpus inspect": _tns_corpus_inspect,
    "corpus activate": lambda a:_internal_api("POST","/api/data/builder",{"action":"activate","id":a["id"],"token_budget":a.get("budget"),"allow_partial":a.get("allow_partial",False),**({"token_budget_mode":a["budget_mode"]} if a.get("budget_mode") else {})}),
    "corpus resume": lambda a:_internal_api("POST","/api/data/builder",{"action":"resume","id":a["id"]}),
    "corpus cancel": lambda a:_internal_api("POST","/api/data/builder",{"action":"cancel","id":a["id"]}),
    "files delete": _tns_files_delete,
    **{c["id"]: _tns_arch for c in agent_tns.list_commands() if c["id"].startswith("arch ")},
    **{c["id"]: (lambda a, key=c["id"]: _tns_operator(key,a)) for c in agent_tns.list_commands() if c["id"].startswith(("sources ","web ","posttrain ","model ","graph ","board ","custom-node "))},
}


def _agent_tool_tns(args):
    a = args or {}
    cmd = a.get("command")
    if not isinstance(cmd, str):
        raise agent_tns.TnsParseError("Missing 'command' string. Run 'tns help' for usage.")
    return agent_tns.dispatch_tns_command(cmd, _TNS_HANDLERS, extra_secrets=_runtime_secrets())


def _current_wait_events():
    """Explicit wait enrolls the active graph, otherwise only the current run."""
    import server_graph_runtime
    graph = server_graph_runtime.active_summary()
    if graph and graph.get("event_id"):
        return [graph["event_id"]]
    with server_state.lock:
        pipe = server_state.pipeline
        rid = server_state.active_run_id
        if isinstance(pipe, dict) and pipe.get("status") == "running" and pipe.get("run_id") == rid:
            return [pipe["event_id"]] if pipe.get("event_id") else []
        ids = [j["event_id"] for j in (*server_state.jobs.values(), *server_state.active.values())
               if j.get("run_id") == rid and j.get("event_id")]
        if server_state.merge_running and getattr(server_state, "merge_event_id", None):
            ids.append(server_state.merge_event_id)
        return ids


agent_harness = agent.AgentHarness(
    get_settings=_get_agent_settings_snapshot,
    tool_handlers={
        "tns": _agent_tool_tns,
    },
    on_event=server_state.event,
    sessions_dir_getter=lambda: server_state.RUN / "agent_sessions",
    get_wait_events=_current_wait_events,
)


job_events.configure(lambda: server_state.RUN, agent_harness.notify_job_event)

def restore_job_wakes():
    job_events.finish_pending_on_restart()
    # Also handle a terminal receipt committed just before process termination.
    agent_harness.notify_job_event()


def _serialize_providers_with_auth(providers_list):
    out = []
    for p in providers_list:
        item = dict(p)
        item["auth"] = agent_auth.public_status(p["name"], p)
        out.append(item)
    return out


def _find_provider(pid: str):
    target = str(pid or "").strip().lower()
    with server_state.lock:
        for p in (server_state.settings.get("providers") or []):
            if p["name"].lower() == target:
                return dict(p)
    return None


def api_agent_config():
    err = server_auth._require_api_token()
    if err:
        return err
    if request.method == "GET":
        with server_state.lock:
            return server_auth.json_response({
                "agent": dict(server_state.settings.get("agent") or config.default_agent()),
                "providers": _serialize_providers_with_auth(server_state.settings.get("providers") or []),
                "mcp_command": {
                    "command": sys.executable,
                    "args": [str(server_state.ROOT / "mcp_server.py")],
                },
            })
    d, perr = _parse_agent_json()
    if perr:
        return perr
    try:
        with server_state.lock:
            cur = dict(server_state.settings.get("agent") or config.default_agent())
            merged = {**cur, **d}
            validated = config.validate_agent(merged)
            updated = {**server_state.settings, "agent": validated}
            config.save(updated)
            server_state.settings["agent"] = validated
        server_state.event("Agent", f"Agent config updated (mode={validated['autonomy_mode']}, default_provider={validated['default_provider'] or 'auto'})")
        return server_auth.json_response({"agent": validated})
    except (ValueError, KeyError, TypeError) as ex:
        return server_auth.json_response({"error": str(ex)}, code=400)


def api_agent_providers():
    err = server_auth._require_api_token()
    if err:
        return err
    if request.method == "GET":
        with server_state.lock:
            return server_auth.json_response({"providers": _serialize_providers_with_auth(server_state.settings.get("providers") or [])})
    d, perr = _parse_agent_json()
    if perr:
        return perr
    try:
        with server_state.lock:
            updated = config.add_provider(server_state.settings, d)
            config.save(updated)
            server_state.settings["providers"] = updated["providers"]
            saved = next(p for p in server_state.settings["providers"] if p["name"].lower() == str(d.get("name", "")).strip().lower())
            item = dict(saved)
            item["auth"] = agent_auth.public_status(saved["name"], saved)
        server_state.event("Agent", f"Provider saved: {saved['name']} ({saved['type']})")
        return server_auth.json_response({"provider": item, "providers": _serialize_providers_with_auth(server_state.settings["providers"])})
    except (ValueError, KeyError, TypeError) as ex:
        return server_auth.json_response({"error": str(ex)}, code=400)


def api_agent_provider_delete(pid):
    err = server_auth._require_api_token()
    if err:
        return err
    with server_state.lock:
        updated, removed = config.remove_provider(server_state.settings, pid)
        if not removed:
            return server_auth.json_response({"error": f"Provider '{pid}' not found"}, code=404)
        # Clear default_provider if it pointed to the deleted provider
        ag = dict(server_state.settings.get("agent") or config.default_agent())
        if ag.get("default_provider", "").lower() == pid.strip().lower():
            ag["default_provider"] = ""
            updated["agent"] = ag
        config.save(updated)
        server_state.settings["providers"] = updated["providers"]
        server_state.settings["agent"] = updated.get("agent", server_state.settings.get("agent"))
    agent_auth.delete_token(pid)
    server_state.event("Agent", f"Provider removed: {pid}")
    return server_auth.json_response({"removed": pid, "providers": _serialize_providers_with_auth(server_state.settings["providers"])})


def api_agent_provider_test(pid):
    err = server_auth._require_api_token()
    if err:
        return err
    prov = _find_provider(pid)
    if prov is None:
        return server_auth.json_response({"error": f"Provider '{pid}' not found"}, code=404)
    res = agent.test_provider(prov)
    return server_auth.json_response(res)


def api_agent_provider_models(pid):
    err = server_auth._require_api_token()
    if err:
        return err
    prov = _find_provider(pid)
    if prov is None:
        return server_auth.json_response({"error": f"Provider '{pid}' not found"}, code=404)
    res = agent.list_provider_models(prov)
    return server_auth.json_response(res)


def api_agent_auth_status(pid):
    err = server_auth._require_api_token()
    if err:
        return err
    prov = _find_provider(pid)
    if prov is None:
        return server_auth.json_response({"error": f"Provider '{pid}' not found"}, code=404)
    return server_auth.json_response({"provider": prov["name"], "auth": agent_auth.auth_status(prov["name"], prov)})


def api_agent_auth_start(pid):
    err = server_auth._require_api_token()
    if err:
        return err
    prov = _find_provider(pid)
    if prov is None:
        return server_auth.json_response({"error": f"Provider '{pid}' not found"}, code=404)
    d, perr = _parse_agent_json()
    if perr:
        return perr
    try:
        res = agent_auth.start_oauth(
            prov["name"],
            prov["type"],
            redirect_uri=str(d.get("redirect_uri") or ""),
            provider_entry=prov,
        )
        return server_auth.json_response(res)
    except (ValueError, RuntimeError) as ex:
        return server_auth.json_response({"error": str(ex)}, code=400)


def api_agent_auth_complete(pid):
    err = server_auth._require_api_token()
    if err:
        return err
    prov = _find_provider(pid)
    if prov is None:
        return server_auth.json_response({"error": f"Provider '{pid}' not found"}, code=404)
    d, perr = _parse_agent_json()
    if perr:
        return perr
    try:
        status = agent_auth.complete_oauth(
            prov["name"],
            prov["type"],
            code=str(d.get("code") or ""),
            callback_url=str(d.get("callback_url") or ""),
            token=str(d.get("token") or ""),
            state=str(d.get("state") or ""),
            account_label=str(d.get("account_label") or ""),
        )
        server_state.event("Agent", f"Authentication completed for provider: {prov['name']}")
        return server_auth.json_response({"provider": prov["name"], "auth": status})
    except (ValueError, RuntimeError) as ex:
        return server_auth.json_response({"error": str(ex)}, code=400)


def api_agent_auth_delete(pid):
    err = server_auth._require_api_token()
    if err:
        return err
    prov = _find_provider(pid)
    if prov is None:
        return server_auth.json_response({"error": f"Provider '{pid}' not found"}, code=404)
    agent_auth.sign_out(prov["name"])
    server_state.event("Agent", f"Signed out provider: {prov['name']}")
    return server_auth.json_response({"provider": prov["name"], "auth": agent_auth.public_status(prov["name"], prov)})


def api_agent_tools():
    err = server_auth._require_api_token()
    if err:
        return err
    return server_auth.json_response({
        "tools": agent_harness.list_tools(),
        "commands": agent_tns.list_commands(),
        "manual": agent_tns.build_tns_manual(),
    })


def api_agent_sessions():
    err = server_auth._require_api_token()
    if err:
        return err
    if request.method == "GET":
        return server_auth.json_response({"sessions": agent_harness.list_sessions()})
    d, perr = _parse_agent_json()
    if perr:
        return perr
    try:
        sess = agent_harness.create_session(
            provider=str(d.get("provider") or ""),
            autonomy_mode=str(d.get("autonomy_mode") or ""),
        )
        return server_auth.json_response({"session": sess})
    except (ValueError, RuntimeError) as ex:
        return server_auth.json_response({"error": str(ex)}, code=400)


def api_agent_session_get(sid):
    err = server_auth._require_api_token()
    if err:
        return err
    try:
        return server_auth.json_response({"session": agent_harness.get_session(sid)})
    except KeyError as ex:
        return server_auth.json_response({"error": str(ex)}, code=404)


def api_agent_session_delete(sid):
    err = server_auth._require_api_token()
    if err:
        return err
    if not agent_harness.delete_session(sid):
        return server_auth.json_response({"error": f"Unknown agent session: {sid}"}, code=404)
    return server_auth.json_response({"ok": True, "deleted": sid})


def api_agent_session_message(sid):
    err = server_auth._require_api_token()
    if err:
        return err
    d, perr = _parse_agent_json()
    if perr:
        return perr
    try:
        sess = agent_harness.send_message(
            sid,
            str(d.get("content") or d.get("message") or ""),
            provider=str(d.get("provider") or ""),
            autonomy_mode=str(d.get("autonomy_mode") or ""),
        )
        return server_auth.json_response({"session": sess})
    except KeyError as ex:
        return server_auth.json_response({"error": str(ex)}, code=404)
    except (ValueError, RuntimeError) as ex:
        return server_auth.json_response({"error": str(ex)}, code=400)


def api_agent_session_approve(sid):
    err = server_auth._require_api_token()
    if err:
        return err
    d, perr = _parse_agent_json()
    if perr:
        return perr
    if "approve" not in d or type(d["approve"]) is not bool:
        return server_auth.json_response({"error": "'approve' boolean is required"}, code=400)
    try:
        sess = agent_harness.approve_tool(
            sid,
            d["approve"],
            approval_id=str(d.get("approval_id") or ""),
        )
        return server_auth.json_response({"session": sess})
    except KeyError as ex:
        return server_auth.json_response({"error": str(ex)}, code=404)
    except (ValueError, RuntimeError) as ex:
        return server_auth.json_response({"error": str(ex)}, code=400)


def api_agent_session_stop(sid):
    err = server_auth._require_api_token()
    if err:
        return err
    try:
        return server_auth.json_response({"session": agent_harness.stop_session(sid)})
    except KeyError as ex:
        return server_auth.json_response({"error": str(ex)}, code=404)


def api_agent_session_job_wake(sid):
    err = server_auth._require_api_token()
    if err:
        return err
    d, perr = _parse_agent_json()
    if perr:
        return perr
    try:
        sess = agent_harness.set_job_wake(sid, d.get("enabled"))
        return server_auth.json_response({"session": sess})
    except KeyError as ex:
        return server_auth.json_response({"error": str(ex)}, code=404)
    except ValueError as ex:
        return server_auth.json_response({"error": str(ex)}, code=400)


def register_routes(app):
    global _flask_app
    _flask_app = app
    app.add_url_rule('/api/agent/config', methods=['GET', 'POST'], view_func=api_agent_config)
    app.add_url_rule('/api/agent/providers', methods=['GET', 'POST'], view_func=api_agent_providers)
    app.add_url_rule('/api/agent/providers/<pid>', methods=['DELETE'], view_func=api_agent_provider_delete)
    app.add_url_rule('/api/agent/providers/<pid>/test', methods=['POST'], view_func=api_agent_provider_test)
    app.add_url_rule('/api/agent/providers/<pid>/models', methods=['GET'], view_func=api_agent_provider_models)
    app.add_url_rule('/api/agent/auth/<pid>/status', methods=['GET'], view_func=api_agent_auth_status)
    app.add_url_rule('/api/agent/auth/<pid>/start', methods=['POST'], view_func=api_agent_auth_start)
    app.add_url_rule('/api/agent/auth/<pid>/complete', methods=['POST'], view_func=api_agent_auth_complete)
    app.add_url_rule('/api/agent/auth/<pid>', methods=['DELETE'], view_func=api_agent_auth_delete)
    app.add_url_rule('/api/agent/tools', methods=['GET'], view_func=api_agent_tools)
    app.add_url_rule('/api/agent/sessions', methods=['GET', 'POST'], view_func=api_agent_sessions)
    app.add_url_rule('/api/agent/sessions/<sid>', methods=['GET'], view_func=api_agent_session_get)
    app.add_url_rule('/api/agent/sessions/<sid>', methods=['DELETE'], view_func=api_agent_session_delete)
    app.add_url_rule('/api/agent/sessions/<sid>/message', methods=['POST'], view_func=api_agent_session_message)
    app.add_url_rule('/api/agent/sessions/<sid>/approve', methods=['POST'], view_func=api_agent_session_approve)
    app.add_url_rule('/api/agent/sessions/<sid>/stop', methods=['POST'], view_func=api_agent_session_stop)
    app.add_url_rule('/api/agent/sessions/<sid>/job-wake', methods=['POST'], view_func=api_agent_session_job_wake)
