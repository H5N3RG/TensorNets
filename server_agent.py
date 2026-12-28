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
import config
import core
import inference
import job_events
import core
import data_providers
import dataset
import server_auth
import server_openai
import server_state
import server_training
import server_uploads
import tokenizer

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
    client = _flask_app.test_client()
    headers = {"X-Token": server_state.TOKEN}
    if method == "GET":
        resp = client.get(path, headers=headers)
    elif method == "PUT":
        resp = client.put(path, headers=headers, data=json.dumps(payload or {}), content_type="application/json")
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


def _stop_training_jobs(node_filter: str = ""):
    target = str(node_filter or "").strip()
    cancelled_queued = []
    active_list = []
    cancelled_jobs = []
    with server_state.lock:
        if target:
            if target in server_state.jobs:
                cancelled_jobs.append(server_state.jobs.pop(target, None))
                cancelled_queued.append(target)
            if target in server_state.active:
                active_list.append(target)
        else:
            cancelled_queued = list(server_state.jobs.keys())
            cancelled_jobs = list(server_state.jobs.values())
            server_state.jobs.clear()
            active_list = list(server_state.active.keys())
        mr = bool(server_state.merge_running)
    pipeline_stopped = server_training.stop_pipeline("Stopped by user") if not target else False
    for job in cancelled_jobs:
        server_training.cancel_queued_job(job, "Cancelled before worker dispatch")
        if target and job:
            server_training.advance_pipeline(completed_job=job, error="Queued worker job cancelled", worker_name=target)
    if cancelled_queued or active_list or pipeline_stopped:
        server_state.event("Coordinator", f"Stop requested (cancelled queued: {cancelled_queued}, active: {active_list}, pipeline_stopped={pipeline_stopped})")
    return {
        "cancelled_queued": cancelled_queued,
        "active_jobs_running": active_list,
        "merge_running": mr,
        "pipeline_stopped": pipeline_stopped,
        "message": (
            f"Cancelled {len(cancelled_queued)} queued job(s)."
            + (" Pipeline stopped." if pipeline_stopped else "")
            + (f" {len(active_list)} active worker job(s) will finish their current step." if active_list else "")
        ),
    }


def _agent_tool_get_status(args):
    st = _internal_api("GET", "/api/state")
    nodes_map = st.get("nodes") or {}
    online = [n for n, v in nodes_map.items() if v.get("online")]
    return {
        "run_id": st.get("run_id"),
        "corpus_ready": st.get("corpus_ready"),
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


def _agent_tool_list_federated_models(args):
    local_models = server_openai.list_openai_models()
    fed = {}
    try:
        fed = _internal_api("GET", "/api/federation/inference/models")
    except Exception as ex:
        fed = {"error": str(ex)}
    return {"local_models": local_models, "federated": fed}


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
    if ":" in model:
        generated, gerr = server_openai._run_openai_generate(model, prompt, max_tokens=max_tokens, temperature=temperature)
        if gerr is not None:
            raise RuntimeError(_extract_error_response_message(gerr, fallback="Inference failed for requested model"))
        return generated
    return _internal_api("POST", "/api/infer", {
        "prompt": prompt,
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
    })


def _agent_tool_apply_preset(args):
    preset = str((args or {}).get("preset") or "").strip()
    if not preset:
        raise ValueError("preset is required")
    return _internal_api("POST", "/api/presets/apply", {"preset": preset})


def _agent_tool_update_training_config(args):
    a = args or {}
    if "key" in a:
        key = config.canonical_key(str(a["key"]))
        val = a.get("value")
        if key.startswith("training."):
            cur = _internal_api("GET", "/api/training")["training"]
            temp_cfg = {"training": cur}
            parsed = config.parse_cli_value(key, val) if isinstance(val, str) else val
            config._set_path(temp_cfg, key, parsed)
            return _internal_api("POST", "/api/training", {"training": temp_cfg["training"]})
        if key == "network.checkpoint_upload_limit_bytes":
            parsed = config.parse_cli_value(key, val) if isinstance(val, str) else val
            return _internal_api("POST", "/api/config", {"checkpoint_upload_limit_bytes": config.validate_checkpoint_upload_limit(parsed)})
        if key.startswith("hardware."):
            field = key.split(".", 1)[1]
            parsed = config.parse_cli_value(key, val) if isinstance(val, str) else val
            return _internal_api("POST", "/api/config", {"hardware": {field: parsed}})
        raise ValueError(f"Unsupported key for update_training_config: {key}")
    if isinstance(a.get("training"), dict):
        return _internal_api("POST", "/api/training", {"training": a["training"]})
    raise ValueError("Provide either 'key'+'value' or a 'training' object.")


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
    return _stop_training_jobs(str((args or {}).get("node") or ""))


def _resolve_worker_id(worker_id):
    """Resolve an agent-supplied worker id ('local', exact name, case-insensitive name)."""
    wid = str(worker_id or "").strip()
    if not wid:
        raise ValueError("worker_id is required (use 'local' for the local worker or a registered worker name).")
    with server_state.lock:
        names = list(server_state.settings["workers"].keys())
    if wid in names:
        return wid
    if wid.lower() in ("local", "localhost", "local worker"):
        if server_state.local_worker_name in names:
            return server_state.local_worker_name
        local_nodes = [n for n in names if n.endswith("(lokal)")]
        if len(local_nodes) == 1:
            return local_nodes[0]
        raise ValueError(f"No local worker is registered. Registered workers: {names or 'none'}")
    for n in names:
        if n.lower() == wid.lower():
            return n
    raise ValueError(f"Unknown worker '{wid}'. Registered workers: {names or 'none'}")


def _parse_slot_request(slots, n_exp):
    """Translate agent slot names into one expert slot index.

    Returns (mode, slot) where mode is 'keep', 'auto' or 'set'.
    A worker holds exactly one expert slot; trunk and baseline jobs run on any
    enabled worker that has a slot, so 'trunk'/'baseline' only require a slot.
    """
    if slots is None:
        return "keep", None
    if isinstance(slots, str):
        items = [slots]
    elif isinstance(slots, (list, tuple)):
        items = list(slots)
    elif isinstance(slots, int) and not isinstance(slots, bool):
        items = [slots]
    else:
        raise ValueError("slots must be a list of slot names, a slot name, or 'all'.")
    valid = ", ".join(["trunk", "baseline"] + [f"expert{i}" for i in range(n_exp)])
    expert_idx = []
    saw_all = False
    saw_pipeline = False
    for item in items:
        if isinstance(item, bool):
            raise ValueError(f"Invalid slot {item!r}. Valid slots: {valid}")
        if isinstance(item, int):
            idx = item
        else:
            name = str(item).strip().lower().replace(" ", "").replace("_", "").replace("-", "")
            if name == "all":
                saw_all = True
                continue
            if name in ("trunk", "baseline", "stamm"):
                saw_pipeline = True
                continue
            m = re.fullmatch(r"(?:expert|slot)?(\d+)", name)
            if not m:
                raise ValueError(f"Unknown slot '{item}'. Valid slots: {valid}, or 'all'.")
            idx = int(m.group(1))
        if not 0 <= idx < n_exp:
            raise ValueError(f"Expert slot {idx} is out of range for {n_exp} expert(s). Valid slots: {valid}")
        if idx not in expert_idx:
            expert_idx.append(idx)
    if len(expert_idx) > 1:
        raise ValueError(
            "A worker can be assigned only one expert slot (it is used for that worker's expert job). "
            f"Got expert slots {expert_idx}; assign different experts to different workers."
        )
    if expert_idx:
        return "set", expert_idx[0]
    if saw_all:
        return "auto", None
    if saw_pipeline:
        return "auto", None
    return "keep", None


def _set_worker_enabled_impl(args, *, keep_enabled_if_omitted=False):
    a = args or {}
    name = _resolve_worker_id(a.get("worker_id", a.get("worker", a.get("name"))))
    enabled = a.get("enabled")
    if isinstance(enabled, str):
        low = enabled.strip().lower()
        if low in ("true", "yes", "1", "on", "enable", "enabled"):
            enabled = True
        elif low in ("false", "no", "0", "off", "disable", "disabled"):
            enabled = False
    if enabled is not None and type(enabled) is not bool:
        raise ValueError("enabled must be a boolean.")
    slots = a.get("slots", a.get("slot"))
    with server_state.lock:
        n_exp = len(server_state.settings["training"]["experts"])
        if name not in server_state.settings["workers"]:
            raise ValueError(f"Worker not registered: {name}")
        if name in server_state.active:
            raise RuntimeError(f"Worker '{name}' is still training; stop it before changing its assignment.")
        pref = dict(server_state.settings["workers"][name])
        if enabled is None:
            enabled = bool(pref.get("enabled")) if keep_enabled_if_omitted else True
            if keep_enabled_if_omitted and not enabled:
                # Assigning slots to a disabled worker enables it so the assignment takes effect.
                enabled = True
        mode, slot = _parse_slot_request(slots, n_exp)
        current = pref.get("slot")
        if current is not None and not (isinstance(current, int) and 0 <= current < n_exp):
            current = None
        note = ""
        if mode == "set":
            new_slot = slot
        else:
            new_slot = current
            if new_slot is None and (enabled or mode == "auto"):
                taken = {
                    p.get("slot") for n, p in server_state.settings["workers"].items()
                    if n != name and p.get("slot") is not None
                }
                free = [i for i in range(n_exp) if i not in taken]
                new_slot = free[0] if free else 0
                note = f"Worker had no slot; auto-assigned expert slot {new_slot}."
        if enabled and new_slot is None:
            raise ValueError("Enabled workers require a slot.")
        workers = {**server_state.settings["workers"], name: {**pref, "slot": new_slot, "enabled": enabled}}
        config.save({**server_state.settings, "workers": workers})
        server_state.settings["workers"] = workers
        cancelled = server_state.jobs.pop(name, None)
    server_training.cancel_queued_job(cancelled, "Worker assignment changed")
    if cancelled:
        server_training.advance_pipeline(completed_job=cancelled, error="Worker assignment changed", worker_name=name)
    server_state.event(name, f"Slot {new_slot if new_slot is not None else '-'} | {'enabled' if enabled else 'disabled'} (agent)")
    if new_slot is None:
        assigned = []
    elif enabled:
        assigned = ["trunk", "baseline", f"expert{new_slot}"]
    else:
        assigned = []
    others = []
    with server_state.lock:
        for n, p in server_state.settings["workers"].items():
            if p.get("enabled") and isinstance(p.get("slot"), int):
                others.append(p["slot"])
    unassigned_experts = [f"expert{i}" for i in range(n_exp) if i not in others]
    return {
        "worker_id": name,
        "enabled": enabled,
        "slot": new_slot,
        "slot_name": f"expert{new_slot}" if new_slot is not None else None,
        "assigned_slots": assigned,
        "unassigned_expert_slots": unassigned_experts,
        "note": note,
        "message": (
            f"Worker '{name}' is now {'enabled' if enabled else 'disabled'}"
            + (f" with expert slot {new_slot}." if new_slot is not None else " without a slot.")
        ),
    }


def _agent_tool_set_worker_enabled(args):
    return _set_worker_enabled_impl(args)


def _agent_tool_assign_worker_slots(args):
    a = dict(args or {})
    if "slots" not in a and "slot" not in a:
        raise ValueError("slots is required (list of slot names such as ['trunk', 'baseline', 'expert0'], or 'all').")
    return _set_worker_enabled_impl(a, keep_enabled_if_omitted=True)


def _corpus_status(training):
    if server_training.is_hf_provider(training):
        hf = training.get("hf_dataset") or data_providers.default_hf_dataset()
        sources = hf.get("sources") or []
        prepared = [s for s in sources if s.get("repo_id","").startswith("tns/prepared-corpus-")]
        if prepared:
            reports=[]
            import server_corpus
            for repo_id in dict.fromkeys(src["repo_id"] for src in prepared):
                try:
                    r=server_corpus.result(repo_id.split("tns/prepared-",1)[1])
                    reports.append({"clean_bytes":r["clean_bytes"],"target_bytes":r["target_bytes"],"tiles":r["tiles"],"complete":r["complete"]})
                except (ValueError,OSError,KeyError):pass
            return {"ready":server_training.corpus_ready(training),"path":"prepared corpus","kind":"prepared",
                    "provider":"registry","bytes":sum(r["clean_bytes"] for r in reports),"sources":len(sources),
                    "token_budget":hf.get("token_budget",0),"mode":hf.get("mode","distributed"),"prepared":reports}
        return {
            "ready": server_training.corpus_ready(training),
            "path": "huggingface",
            "bytes": 0,
            "kind": "huggingface",
            "provider": "huggingface",
            "mode": hf.get("mode", "distributed"),
            "sources": len(sources),
            "token_budget": hf.get("token_budget", 0),
            "gated_warning": data_providers.gated_sources_warning(hf),
        }
    sdir = server_training.shards_dir_path(training)
    if sdir is not None and (sdir / dataset.MANIFEST_NAME).is_file():
        size = sum(f.stat().st_size for f in sdir.glob("*") if f.is_file())
        return {"ready": True, "path": str(sdir), "bytes": size, "kind": "shards"}
    managed = server_training.active_managed_corpus(training)
    if managed:
        p = server_training.corpus_path(training)
        size = p.stat().st_size if p.is_file() else 0
        out = {
            "ready": server_training.corpus_ready(training),
            "ref": managed["ref"],
            "path": managed["ref"],
            "filename": managed.get("filename", ""),
            "bytes": size,
            "sha256": managed.get("sha256", ""),
            "min_bytes": training["corpus"]["min_bytes"],
            "kind": "upload" if managed["ref"].startswith("upload:") else "sample",
            "exists": p.is_file(),
        }
        if managed["ref"].startswith("upload:"):
            out["upload_id"] = managed["ref"]
        return out
    p = server_training.corpus_path(training)
    size = p.stat().st_size if p.is_file() else 0
    return {
        "ready": server_training.corpus_ready(training),
        "path": str(p),
        "bytes": size,
        "min_bytes": training["corpus"]["min_bytes"],
        "kind": "file",
        "exists": p.is_file(),
    }


def _agent_tool_training_preflight(args):
    with server_state.lock:
        training = server_state.settings["training"]
        workers_cfg = {n: dict(p) for n, p in server_state.settings["workers"].items()}
        node_state = {n: dict(v) for n, v in server_state.nodes.items()}
        roles = dict(server_state.settings["roles"])
        hardware = dict(server_state.settings["hardware"])
        busy = {n: bool(server_state.active.get(n) or n in server_state.jobs) for n in workers_cfg}
        rid = server_state.active_run_id
    n_exp = len(training["experts"])
    required = ["trunk", "baseline"] + [f"expert{i}" for i in range(n_exp)]
    now = time.time()
    enabled_workers, disabled_workers, worker_infos = [], [], []
    slot_owner = {}
    blockers, warnings = [], []
    for n, pref in workers_cfg.items():
        v = node_state.get(n, {})
        online = now - v.get("seen", 0) < 15
        slot = pref.get("slot")
        info = {
            "worker_id": n,
            "enabled": bool(pref.get("enabled")),
            "slot": slot,
            "slot_name": f"expert{slot}" if slot is not None else None,
            "online": online,
            "busy": busy.get(n, False),
            "device": v.get("device"),
        }
        caps = v.get("capabilities") or {}
        if caps.get("device_error"):
            info["device_error"] = caps["device_error"]
        worker_infos.append(info)
        if pref.get("enabled"):
            enabled_workers.append(n)
            if slot is None:
                blockers.append(f"Worker '{n}' is enabled but has no expert slot assigned")
            elif not 0 <= slot < n_exp:
                blockers.append(f"Worker '{n}' has slot {slot}, which is out of range for {n_exp} expert(s)")
            else:
                slot_owner.setdefault(slot, []).append(n)
            if not online:
                blockers.append(f"Enabled worker '{n}' is offline")
            if n == server_state.local_worker_name and (not roles.get("worker") or roles.get("worker_target") != "local"):
                blockers.append(f"Local worker '{n}' is disabled in instance roles")
            if server_training.is_hf_provider(training) and training["hf_dataset"]["mode"]=="prepared" and v.get("protocol",1)<5:
                blockers.append(f"Worker '{n}' needs updated protocol 5 for prepared data")
            if caps.get("device_error"):
                warnings.append(f"Worker '{n}' reported a device error: {caps['device_error']}")
        else:
            disabled_workers.append(n)
    if not workers_cfg:
        blockers.append("No workers are registered")
    elif not enabled_workers:
        blockers.append("No worker is enabled; enable a worker and assign it a slot (set_worker_enabled)")
    assigned = []
    missing = []
    pipeline_ok = any(
        pref.get("enabled") and pref.get("slot") is not None and 0 <= pref.get("slot") < n_exp
        for pref in workers_cfg.values()
    )
    for part in ("trunk", "baseline"):
        (assigned if pipeline_ok else missing).append(part)
    for i in range(n_exp):
        if slot_owner.get(i):
            assigned.append(f"expert{i}")
            if len(slot_owner[i]) > 1:
                warnings.append(f"Expert slot expert{i} is assigned to several enabled workers: {slot_owner[i]}")
        else:
            missing.append(f"expert{i}")
            warnings.append(f"Slot 'expert{i}' has no enabled worker assigned")
    if not pipeline_ok and workers_cfg:
        blockers.append("No enabled worker with a slot is available to train trunk/baseline")
    corpus = _corpus_status(training)
    tokenizer_auto_train = False
    if not corpus["ready"]:
        if corpus.get("kind") == "huggingface":
            blockers.append("Prepare and activate the saved remote mix with tns corpus prepare / status / activate; or configure a source first")
        elif corpus.get("kind")=="prepared":
            blockers.append("Prepared tiles are missing or their owner workers are offline")
        else:
            blockers.append(f"Corpus is missing or too small: {corpus['path']}")
    elif corpus.get("kind") in ("huggingface","prepared"):
        try:
            tok_hash = server_training.tokenizer_sha256_for_run(training)
            data_providers.build_dataset_manifest(training, tok_hash, shard_index=0, shard_count=max(1, n_exp))
            tokenizer_auto_train = server_training.hf_bpe_auto_train_pending(training)
            if corpus.get("kind")=="prepared":
                warnings.append("Prepared text tiles are available. The worker verifies/materializes exact token shards before its first training step; cached shards can be shared.")
            if tokenizer_auto_train:
                warnings.append(
                    "BPE tokenizer will be trained automatically from a sample of the configured dataset when the run starts."
                )
        except Exception as ex:
            blockers.append(f"Hugging Face dataset manifest invalid: {ex}")
        if corpus.get("kind")=="huggingface" and corpus.get("mode")!="prepared":
            warnings.append("Legacy direct streaming: worker Hub access is not verified. Prefer tns corpus prepare, then activate.")
        if corpus.get("gated_warning"):
            warnings.append(corpus["gated_warning"])
    else:
        try:
            server_training.shards(training)
        except Exception as ex:
            blockers.append(f"Corpus cannot be split for the configured architecture: {ex}")
    if not roles.get("coordinator", True):
        blockers.append("Coordinator role is disabled on this instance")
    device_pref = hardware.get("device", "auto")
    return {
        "ready": not blockers,
        "run_id": rid,
        "preset": training.get("preset"),
        "required_slots": required,
        "assigned_slots": assigned,
        "missing_slots": missing,
        "enabled_workers": enabled_workers,
        "disabled_workers": disabled_workers,
        "workers": worker_infos,
        "corpus": corpus,
        "tokenizer_auto_train": tokenizer_auto_train,
        "device": {"preference": device_pref, "precision": hardware.get("precision", "auto")},
        "blockers": blockers,
        "warnings": warnings,
    }


def _agent_tool_list_runs(args):
    runs = []
    for r in server_training.list_runs():
        rdir = server_state._persist_dir_for(r["run_id"])
        runs.append({
            **r,
            "has_metrics": bool(rdir and (rdir / server_state.METRICS_FILE).is_file()),
            "has_logs": bool(rdir and (rdir / server_state.LOGS_FILE).is_file()),
        })
    return {"runs": runs, "active_run_id": server_state.active_run_id}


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


def _agent_tool_hf_presets(args):
    with server_state.lock:
        training = copy.deepcopy(server_state.settings["training"])
    params = core.count_parameters(training)
    rec = data_providers.estimate_token_budget(params["total"], tokens_per_param=20)
    hf_cfg = training.get("hf_dataset") or data_providers.default_hf_dataset()
    return {
        "presets": list(data_providers.CURATED_HF_PRESETS) + list(data_providers.CURATED_BULK_PRESETS),
        "data_provider": training.get("data_provider", "local"),
        "hf_dataset": hf_cfg,
        "gated_warning": data_providers.gated_sources_warning(hf_cfg),
        "model_params": params["total"],
        "token_budget_recommendation": rec,
    }


def _agent_tool_hf_search(args):
    a = args or {}
    q = str(a.get("query") or "").strip()
    if not q:
        raise ValueError("Search query is required.")
    limit = int(a.get("limit") or 12)
    with server_state.lock:
        hf_env = (server_state.settings["training"].get("hf_dataset") or {}).get("hf_token_env", "HF_TOKEN")
    results = data_providers.search_hf_datasets(q, limit=limit, hf_token_env=hf_env)
    return {"query": q, "results": results, "count": len(results)}


def _agent_tool_hf_manifest(args):
    a = args or {}
    with server_state.lock:
        training = copy.deepcopy(server_state.settings["training"])
    training["hf_dataset"] = data_providers.validate_hf_dataset(training.get("hf_dataset"))
    params = core.count_parameters(training)
    rec = data_providers.estimate_token_budget(params["total"], tokens_per_param=20)
    if not training["hf_dataset"].get("sources"):
        return {
            "configured": False,
            "data_provider": training.get("data_provider", "local"),
            "manifest": None,
            "message": "No Hugging Face dataset sources configured yet. Use 'tns hf use <repo_id>' to configure one.",
            "token_budget_recommendation": rec,
        }
    shard_index = int(a.get("shard_index") or 0)
    shard_count = int(a.get("shard_count") or max(1, len(training["experts"])))
    try:
        tok_hash = server_training.tokenizer_sha256_for_run(training)
    except Exception:
        tok_hash = tokenizer.ByteTokenizer().sha256()
    manifest = data_providers.build_dataset_manifest(
        training,
        tok_hash,
        shard_index=shard_index,
        shard_count=shard_count,
    )
    budget = manifest["token_budget"]
    uint32_bytes = budget * 4
    return {
        "configured": True,
        "data_provider": training.get("data_provider", "local"),
        "manifest": manifest,
        "gated_warning": data_providers.gated_sources_warning(training["hf_dataset"]),
        "token_budget": budget,
        "estimated_uint32_mb": round(uint32_bytes / (1024 * 1024), 2),
        "token_budget_recommendation": rec,
    }


def _agent_tool_hf_use(args):
    a = args or {}
    repo_id = str(a.get("repo_id") or "").strip()
    if not repo_id:
        raise ValueError("repo_id is required.")
    with server_state.lock:
        training = copy.deepcopy(server_state.settings["training"])
    hf_cfg = copy.deepcopy(training.get("hf_dataset") or data_providers.default_hf_dataset())
    bulk = next((p for p in data_providers.CURATED_BULK_PRESETS if p["repo_id"] == repo_id), None)
    preset = data_providers.CURATED_BY_REPO.get(repo_id)
    src = {
        "repo_id": repo_id,
        "config": str(a.get("config_name") or (preset.get("config", "") if preset else "")),
        "split": str(a.get("split") or (preset.get("split", "train") if preset else "train")),
        "text_field": str(a.get("text_field") or (preset.get("text_field", "text") if preset else "text")),
        "weight": 1.0,
    }
    if bulk:
        src = copy.deepcopy(bulk)
    elif preset and preset.get("provider") == "huggingface":
        src.update(provider="huggingface", revision=preset.get("revision", "main"))
    hf_cfg["sources"] = [src]
    hf_cfg["mode"]=str(a["mode"]).strip().lower() if a.get("mode") else "prepared"
    if a.get("budget") is not None:
        hf_cfg["token_budget"] = int(a["budget"])
        hf_cfg["token_budget_auto"] = False
    if a.get("token_env"):
        # validate_hf_dataset explicitly rejects raw hf_... tokens and invalid env var names.
        hf_cfg["hf_token_env"] = str(a["token_env"]).strip()
    validated_hf = data_providers.validate_hf_dataset(hf_cfg)
    training["data_provider"] = "huggingface"
    training["hf_dataset"] = validated_hf
    res = _internal_api("POST", "/api/training", {"training": training})
    return {
        "data_provider": "huggingface",
        "hf_dataset": validated_hf,
        "gated_warning": data_providers.gated_sources_warning(validated_hf),
        "training": res.get("training", training),
    }


def _deep_merge_dict(base: dict, patch: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge_dict(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _tns_config_set(args):
    a = args or {}
    last = None
    if a.get("preset"):
        last = _agent_tool_apply_preset({"preset": a["preset"]})
    if isinstance(a.get("json_patch"), dict):
        patch = a["json_patch"]
        if "training" in patch and isinstance(patch["training"], dict):
            cur = _internal_api("GET", "/api/training")["training"]
            merged = _deep_merge_dict(cur, patch["training"])
            last = _internal_api("POST", "/api/training", {"training": merged})
        if "hardware" in patch and isinstance(patch["hardware"], dict):
            last = _internal_api("POST", "/api/config", {"hardware": patch["hardware"]})
        net_patch = patch.get("network")
        has_upload_limit = isinstance(net_patch, dict) and "checkpoint_upload_limit_bytes" in net_patch
        if has_upload_limit:
            if set(net_patch) != {"checkpoint_upload_limit_bytes"}:
                raise ValueError("Only network.checkpoint_upload_limit_bytes can be changed here under network.")
            last = _internal_api("POST", "/api/config", {"checkpoint_upload_limit_bytes": config.validate_checkpoint_upload_limit(net_patch["checkpoint_upload_limit_bytes"])})
        if "training" not in patch and "hardware" not in patch and not has_upload_limit:
            cur = _internal_api("GET", "/api/training")["training"]
            merged = _deep_merge_dict(cur, patch)
            last = _internal_api("POST", "/api/training", {"training": merged})
    for key, val in (a.get("updates") or []):
        last = _agent_tool_update_training_config({"key": key, "value": val})
    if last is None:
        raise ValueError("No configuration updates provided.")
    return last


def _tns_start(args):
    a = args or {}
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
    elif job_type != "merge":
        with server_state.lock:
            enabled_workers = [
                wn for wn, pref in server_state.settings.get("workers", {}).items()
                if pref.get("enabled")
            ]
        if not enabled_workers:
            raise ValueError("No enabled worker available. Run 'tns preflight' or 'tns worker enable local --slots all' first.")
        payload["node"] = enabled_workers[0]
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


def _tns_worker_slots(args):
    a = args or {}
    wid = a.get("worker_id")
    raw_slot = str(a.get("slot") or "").strip()
    return _agent_tool_assign_worker_slots({"worker_id": wid, "slots": raw_slot})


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
    with server_state.lock:
        return server_training.list_managed_files()


def _tns_corpus_use(args):
    return server_training.activate_corpus_ref((args or {}).get("ref", ""))


def _tns_files_delete(args):
    ref = str((args or {}).get("ref", "") or "").strip()
    if ref.startswith("sample:") or ref == "bundled":
        raise ValueError("Only managed uploads (upload:<id>) can be deleted; bundled samples are read-only.")
    kind, uid = server_training.parse_corpus_ref(ref)
    if kind != "upload":
        raise ValueError("Only managed uploads (upload:<id>) can be deleted.")
    with server_state.lock:
        server_training.delete_upload(uid)
    server_state.event("Coordinator", f"Managed upload deleted: upload:{uid}")
    return {"ok": True, "deleted": f"upload:{uid}"}


def _tns_corpus_inspect(args):
    a=args or {}
    return _internal_api("POST","/api/data/builder",{"action":"inspect","url":a.get("catalog_url",""),"query":a.get("query",""),"text_field":a.get("text_field","text")})


def _tns_corpus_build(args):
    a=args or {}
    target=float(a.get("target_gb",4))
    if not 0.000001024<=target<=64:
        raise ValueError("Invalid target GB")
    lang=a.get("language","de")
    sources=json.loads(a["sources_json"]) if a.get("sources_json") else [{"kind":"wikimedia","wiki":a.get("wiki","dewiki"),"date":a.get("date","latest"),"language":lang}]
    target_bytes=round(target*1e9)
    limit=round(float(a["download_gb"])*1e9) if a.get("download_gb") is not None else min(64*1024**3,max(512*1024**2,target_bytes*8))
    return _internal_api("POST","/api/data/builder",{"action":"start","spec":{"target_bytes":target_bytes,"max_download_bytes":limit,"language":lang,"sources":sources,"worker":a.get("worker"),"preserve_mix":a.get("preserve_mix",False) or any(isinstance(x,dict) and x.get("kind")=="open" for x in sources)}})


def _tns_corpus_prepare(args):
    a=args or {}
    payload={"action":"prepare"}
    if a.get("worker"):payload["worker"]=a["worker"]
    for key in ("target_gb","download_gb"):
        if a.get(key) is not None:
            value=float(a[key])
            if not 0.000001024<=value<=64:raise ValueError("Invalid GB budget")
            payload["target_bytes" if key=="target_gb" else "max_download_bytes"]=round(value*1e9)
    return _internal_api("POST","/api/data/builder",payload)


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
    "worker enable": lambda a: _agent_tool_set_worker_enabled({
        "worker_id": a.get("worker_id"),
        "enabled": True,
        "slots": a.get("slots"),
    }),
    "worker disable": lambda a: _agent_tool_set_worker_enabled({
        "worker_id": a.get("worker_id"),
        "enabled": False,
    }),
    "worker slots": _tns_worker_slots,
    "runs": _agent_tool_list_runs,
    "metrics": _tns_metrics,
    "logs": _agent_tool_get_logs,
    "index": _agent_tool_broker_index,
    "federation": _agent_tool_get_federation_status,
    "models": _agent_tool_list_federated_models,
    "infer": _agent_tool_run_inference,
    "eval": _tns_eval,
    "compare": _tns_compare,
    "start": _tns_start,
    "pipeline": _tns_pipeline,
    "wait": _tns_wait,
    "stop": _agent_tool_stop_training,
    "hf presets": _agent_tool_hf_presets,
    "hf search": _agent_tool_hf_search,
    "hf manifest": _agent_tool_hf_manifest,
    "hf use": _agent_tool_hf_use,
    "files list": _tns_files_list,
    "corpus use": _tns_corpus_use,
    "corpus status": _tns_corpus_status,
    "corpus build": _tns_corpus_build,
    "corpus inspect": _tns_corpus_inspect,
    "corpus prepare": _tns_corpus_prepare,
    "corpus activate": lambda a:_internal_api("POST","/api/data/builder",{"action":"activate","id":a["id"],"token_budget":a.get("budget"),"allow_partial":a.get("allow_partial",False)}),
    "corpus resume": lambda a:_internal_api("POST","/api/data/builder",{"action":"resume","id":a["id"]}),
    "corpus cancel": lambda a:_internal_api("POST","/api/data/builder",{"action":"cancel","id":a["id"]}),
    "files delete": _tns_files_delete,
    **{c["id"]: _tns_arch for c in agent_tns.list_commands() if c["id"].startswith("arch ")},
}


def _agent_tool_tns(args):
    a = args or {}
    cmd = a.get("command")
    if not isinstance(cmd, str):
        raise agent_tns.TnsParseError("Missing 'command' string. Run 'tns help' for usage.")
    return agent_tns.dispatch_tns_command(cmd, _TNS_HANDLERS, extra_secrets=_runtime_secrets())


def _current_wait_events():
    """Explicit session tns wait enrolls only the current run, if none watched."""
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
