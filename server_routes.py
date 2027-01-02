"""HTTP route handlers and catch-all API dispatcher for TensorNets server."""
import copy
import hashlib
import importlib.util
import json
import os
import re
import secrets
import socket
import threading
import time
import urllib.error
from pathlib import Path
from urllib.parse import unquote, urlparse

from flask import Response, request, send_file

import config
import core
import nodetorch_ops
import corpus_builder
import inference
import job_events
import eventlog
from tensornets.network import pairing
from tensornets.network import radar
import server_auth
import server_state
import server_training
import server_training_config
import server_uploads
from tensornets.network import server_workers
import tokenizer


class H:
    def send(s, body, kind="application/json", code=200):
        return server_auth.json_response(body, kind=kind, code=code)

    def handle_any(s):
        u = urlparse(request.full_path)
        q = request.args
        if u.path == "/" and request.method == "GET":
            return s.send((server_state.ROOT / "ui.html").read_bytes(), "text/html; charset=utf-8")
        if not server_auth.is_admin_token():
            if not server_auth.is_worker_peer_authorized(u.path):
                return s.send({"error": "Invalid token"}, code=403)

        # Match federation lease accept/decline endpoints: /api/federation/leases/<lease_id>/(accept|decline)
        lease_match = re.match(r"^/api/federation/leases/([^/]+)/(accept|decline)$", u.path)
        if lease_match:
            lid, action = lease_match.group(1), lease_match.group(2)
            if request.method != "POST":
                return s.send({"error": "Method not allowed"}, code=405)
            if not server_state.settings["roles"]["coordinator"]:
                return s.send({"error": "This instance's coordinator role is disabled"}, code=409)
            try:
                raw_body = request.get_data(cache=False)
                d = json.loads(raw_body) if raw_body.strip() else {}
                if action == "accept":
                    return s.send(server_state.federation.accept_lease(lid))
                return s.send(server_state.federation.decline_lease(lid, reason=d.get("reason", "")))
            except Exception as ex:
                return s.send({"error": str(ex)}, code=400)

        swarm_match = re.fullmatch(r"/api/runs/([^/]+)/swarm", u.path)
        if swarm_match:
            if request.method != "POST":
                return s.send({"error": "Method not allowed"}, code=405)
            if not server_state.settings["roles"]["coordinator"]:
                return s.send({"error": "Coordinator disabled"}, code=409)
            try:
                from tensornets.network import server_swarm
                body, code = server_swarm.exchange(swarm_match.group(1), request.get_json(force=True),
                                                   request.remote_addr, request.headers.get("X-Peer-Id", ""))
                return s.send(body, code=code)
            except (ValueError, KeyError, TypeError) as ex:
                return s.send({"error": str(ex)}, code=400)
            except Exception:
                return s.send({"error": "Private swarm unavailable; use existing HTTP/source transport"}, code=503)

        prepared_match = re.fullmatch(r"/api/runs/([^/]+)/prepared/([0-9a-f]{64})(/locations|/replica)?",u.path)
        if prepared_match:
            rid,digest,operation=prepared_match.groups()
            if request.method!=("POST" if operation=="/replica" else "GET"):return s.send({"error":"Method not allowed"},code=405)
            if not server_state.settings["roles"]["coordinator"]:return s.send({"error":"Coordinator disabled"},code=409)
            if not server_auth.is_admin_token():
                peer=request.headers.get("X-Peer-Id","")
                with server_state.lock:
                    authorized=any(j.get("run_id")==rid and server_state.settings["workers"].get(n,{}).get("peer_id")==peer for n,j in server_state.active.items())
                if not authorized:return s.send({"error":"No authorized active job"},code=403)
            try:
                import server_corpus
                if operation=="/replica":
                    d=request.get_json(force=True);peer=request.headers.get("X-Peer-Id","")
                    name=server_training.valid_name(d.get("name"))
                    with server_state.lock:
                        if peer:
                            name=next((wn for wn,wp in server_state.settings["workers"].items() if wp.get("peer_id")==peer),name)
                        job=server_state.active.get(name,{})
                        if job.get("run_id")!=rid:return s.send({"error":"No active job"},code=403)
                    server_corpus.remember_replica(server_corpus.manifest_tile(rid,digest),name,peer,request.remote_addr)
                    return s.send({"ok":True})
                if operation=="/locations":
                    return s.send({"locations":server_corpus.locations(server_corpus.manifest_tile(rid,digest))})
                return send_file(server_corpus.tile_for_run(rid,digest),mimetype="application/octet-stream",conditional=False)
            except ValueError as ex:
                return s.send({"error":str(ex)},code=404)

        if u.path=="/api/data/preprocessing":
            if not server_auth.is_admin_token():return s.send({"error":"Invalid token"},code=403)
            import server_preprocessing as sp
            try:
                if request.method=="GET":
                    if request.args.get("view")=="library":
                        import server_data
                        return s.send(server_data.prepared_token_inventory())
                    if "ref" in request.args:return s.send({"preparations":sp.library_variants(request.args["ref"])})
                    return s.send(sp.status(deduplicate=None if "deduplicate" not in request.args else request.args.get("deduplicate")=="true"))
                if request.method!="POST":return s.send({"error":"Method not allowed"},code=405)
                d=request.get_json(force=True)
                if "recipe" in d:return s.send(sp.library_action(d.get("action"),d["recipe"],d.get("worker"),d.get("deduplicate",False),workers=d.get("workers")))
                if d.get("action")=="cancel":return s.send(sp.cancel(deduplicate=d.get("deduplicate")))
                if d.get("action")=="prepare":return s.send(sp.start(d.get("worker"),d.get("deduplicate",False),workers=d.get("workers")))
                raise ValueError("Unknown preparation action")
            except (ValueError,TypeError,KeyError,OSError) as ex:return s.send({"error":str(ex)},code=400)

        if u.path=="/api/data/preprocessing/worker":
            if request.method!="POST":return s.send({"error":"Method not allowed"},code=405)
            import server_preprocessing as sp
            try:
                reply=sp.action(request.get_json(force=True),request.headers.get("X-Peer-Id",""),request.remote_addr)
                with server_state.lock:
                    if reply["worker"] in server_state.nodes:server_state.nodes[reply["worker"]]["seen"]=time.time()
                return s.send(reply)
            except (ValueError,TypeError,KeyError,OSError) as ex:return s.send({"error":str(ex)},code=400)

        pm=re.fullmatch(r"/api/data/preprocessing/([0-9a-f]{64})/source/([0-9a-f]{64})(/locations)?",u.path)
        if pm:
            if request.method!="GET":return s.send({"error":"Method not allowed"},code=405)
            import server_preprocessing as sp
            import server_corpus,corpus_store
            try:
                tile,local=sp.source(pm[1],pm[2],request.headers.get("X-Peer-Id",""),q.get("lease"))
                if pm[3]:return s.send({"locations":[] if local else server_corpus.locations(tile)})
                if local:
                    if not corpus_store._verify_file(local,tile):raise ValueError("Pinned local source changed")
                    return send_file(local,mimetype="application/octet-stream",conditional=False)
                return send_file(corpus_store.fetch_tile(tile,server_corpus.cache_dir(),prepared_fetch=server_corpus.fetch_prepared),mimetype="application/octet-stream",conditional=False)
            except (ValueError,TypeError,KeyError,OSError) as ex:return s.send({"error":str(ex)},code=404)

        if u.path=="/api/data/builder/worker":
            if request.method!="POST":return s.send({"error":"Method not allowed"},code=405)
            if not server_state.settings["roles"]["coordinator"]:return s.send({"error":"Coordinator disabled"},code=409)
            import server_corpus
            try:
                body=request.get_json(force=True)
                reply=server_corpus.worker_action(body,request.headers.get("X-Peer-Id",""),request.remote_addr)
                if reply.get("accepted"):
                    with server_state.lock:
                        if body.get("name") in server_state.nodes:server_state.nodes[body["name"]]["seen"]=time.time()
                return s.send(reply)
            except (ValueError,KeyError,TypeError) as ex:
                return s.send({"error":str(ex)},code=400)

        if u.path in ("/api/data/sources","/api/web"):
            if not server_auth.is_admin_token():return s.send({"error":"Invalid token"},code=403)
            if not server_state.settings["roles"]["coordinator"]:return s.send({"error":"Coordinator disabled"},code=409)
            import server_sources as sources
            import web_research as web
            try:
                if u.path=="/api/data/sources" and request.method=="GET":
                    return s.send(sources.inventory())
                if request.method!="POST":return s.send({"error":"Method not allowed"},code=405)
                d=request.get_json(force=True)
                if not isinstance(d,dict):raise ValueError("Expected object")
                action=d.get("action")
                if u.path=="/api/data/sources":
                    if action=="set":return s.send(sources.save(d.get("source"),d.get("revision")))
                    if action=="delete":return s.send(sources.delete(d.get("id"),d.get("revision")))
                    if action=="check":return s.send(sources.check(d.get("id")))
                else:
                    if action=="search":return s.send(web.search(d.get("query"),d.get("provider","ddgs"),d.get("limit",5)))
                    if action=="read":return s.send(web.read(d.get("url"),d.get("provider","local")))
                raise ValueError("Unknown research/source action")
            except (ValueError,TypeError,KeyError,OSError) as ex:return s.send({"error":str(ex)[:500]},code=400)
            except Exception:
                return s.send({"error":"Research provider or source unavailable"},code=502)

        if u.path=="/api/data/builder":
            if not server_auth.is_admin_token():return s.send({"error":"Invalid token"},code=403)
            import server_corpus
            try:
                if request.method=="GET":
                    return s.send(server_corpus.status(q.get("id")))
                if request.method!="POST":return s.send({"error":"Method not allowed"},code=405)
                d=request.get_json(force=True)
                action=d.get("action","start")
                if action=="inspect":
                    return s.send({**corpus_builder.reference_source(),"formats":["jsonl","json.gz","jsonl.gz","jsonl.zst","jsonl.bz2","txt","txt.gz"],"notice":"Static HTTPS URL list. Original files stay unchanged; byte targets count stored source bytes. Publisher SHA256 and size optional; complete downloads always get an observed hash."})
                if action=="start":
                    spec=d.get("spec",{})
                    if "source_id" in d:
                        import server_sources
                        spec=server_sources.snapshot(d["source_id"],spec,d.get("source_revision"))
                    return s.send(server_corpus.start(spec))
                if action=="cancel":return s.send(server_corpus.cancel(d["id"]))
                if action=="resume":return s.send(server_corpus.resume(d["id"]))
                if action=="activate":return s.send(server_corpus.activate(d["id"],d.get("token_budget"),d.get("allow_partial",False),val_ratio=d.get("val_ratio"),seed=d.get("seed"),tokenizer_path=d.get("tokenizer_path"),token_budget_mode=d.get("token_budget_mode")))
                return s.send({"error":"Unknown corpus builder action"},code=400)
            except (ValueError,KeyError,TypeError) as ex:
                return s.send({"error":str(ex)},code=400)

        post_base=re.fullmatch(r"/api/runs/([^/]+)/posttrain-base",u.path)
        if post_base:
            if request.method!="GET":return s.send({"error":"Method not allowed"},code=405)
            if not server_state.settings["roles"]["coordinator"]:return s.send({"error":"Coordinator disabled"},code=409)
            try:
                import server_posttraining
                return server_posttraining.base_artifact(post_base[1])
            except (ValueError,OSError) as ex:return s.send({"error":str(ex)},code=400)

        resume_match=re.fullmatch(r"/api/runs/([^/]+)/resume-source",u.path)
        if resume_match:
            if request.method!="GET":return s.send({"error":"Method not allowed"},code=405)
            rid=resume_match[1]
            if not server_state.settings["roles"]["coordinator"]:return s.send({"error":"Coordinator disabled"},code=409)
            if not server_auth.is_admin_token():
                peer=request.headers.get("X-Peer-Id","")
                with server_state.lock:
                    authorized=any(j.get("run_id")==rid and j.get("graph_recipe",{}).get("resume") and
                                   server_state.settings["workers"].get(n,{}).get("peer_id")==peer for n,j in server_state.active.items())
                if not authorized:return s.send({"error":"No authorized active resume job"},code=403)
            try:
                meta=server_training.load_run_meta(rid)
                path=server_training.run_dir_for(rid)/"resume-source.pt"
                if not meta.get("graph_run",{}).get("resume") or path.is_symlink() or not path.is_file():
                    return s.send({"error":"Pinned resume checkpoint unavailable"},code=404)
                return send_file(path,mimetype="application/octet-stream",conditional=False)
            except (ValueError,OSError) as ex:return s.send({"error":str(ex)},code=400)

        # Match run-scoped artifact endpoints: /api/runs/<run_id>/(corpus|trunk|tokenizer|checkpoint|upload)
        run_match = re.match(r"^/api/runs/([^/]+)/(corpus|trunk|tokenizer|checkpoint|upload)$", u.path)
        if run_match:
            rid, action = run_match.group(1), run_match.group(2)
            try:
                if not server_state.settings["roles"]["coordinator"]:
                    return s.send({"error": "This instance's coordinator role is disabled"}, code=409)
                if action in ("corpus", "trunk", "tokenizer", "checkpoint") and request.method != "GET":
                    return s.send({"error": "Method not allowed"}, code=405)
                if action == "upload" and request.method != "POST":
                    return s.send({"error": "Method not allowed"}, code=405)
                meta = server_training.load_run_meta(rid)
                rdir = server_training.run_dir_for(rid)
                if action == "corpus":
                    if not server_training.corpus_ready(meta["training"]):
                        return s.send({"error": "Corpus missing"}, code=409)
                    return s.send(server_training.corpus_path(meta["training"]).read_bytes(), "application/octet-stream")
                if action == "trunk":
                    tpath = rdir / "trunk.pt"
                    if not tpath.exists():
                        return s.send({"error": "Trunk missing"}, code=409)
                    return s.send(tpath.read_bytes(), "application/octet-stream")
                if action == "tokenizer":
                    tkpath = rdir / "tokenizer.json"
                    if not tkpath.is_file():
                        return s.send({"error": "Tokenizer missing"}, code=409)
                    return s.send(tkpath.read_bytes(), "application/octet-stream")
                if action == "checkpoint":
                    cname = (q.get("name") or "").strip()
                    if cname not in server_training.allowed_upload_names(meta["training"]):
                        return s.send({"error": f"Invalid checkpoint name: {cname}"}, code=400)
                    ckpath = rdir / f"{cname}.pt"
                    if not ckpath.is_file():
                        return s.send({"error": f"Checkpoint '{cname}.pt' missing"}, code=409)
                    return s.send(ckpath.read_bytes(), "application/octet-stream")
                if action == "upload":
                    if request.path != u.path:
                        return s.send({"error": "Invalid upload path"}, code=400)
                    if q.get("name") in ("posttrain","posttrain-adapter"):
                        import server_posttraining
                        body,code=server_posttraining.upload(rid,q["name"])
                    else:
                        body, code = server_training._handle_upload_stream(rdir, rid, meta["training"], q.get("name", ""))
                    return s.send(body, code=code)
            except (ValueError, KeyError, TypeError) as ex:
                return s.send({"error": str(ex)}, code=400)
            except Exception as ex:
                server_state.event("Coordinator", f"{u.path}: {ex}", "ERROR")
                return s.send({"error": str(ex)}, code=500)

        get_paths = {"/api/logs", "/api/state", "/api/config", "/api/training", "/api/model", "/api/roles", "/api/corpus", "/api/trunk", "/api/schema", "/api/presets", "/api/samples", "/api/hardware", "/api/federation/status", "/api/federation/inference/models", "/api/federation/index"}
        post_paths = {"/api/config", "/api/training", "/api/infer", "/api/roles", "/api/hardware", "/api/remote", "/api/join", "/api/worker", "/api/pair", "/api/poll", "/api/progress", "/api/heartbeat", "/api/job-done", "/api/start", "/api/upload", "/api/corpus-upload", "/api/presets/apply", "/api/corpus/sample", "/api/federation/config", "/api/federation/register", "/api/federation/runs/request"}
        put_paths = {"/api/training"}
        all_paths = get_paths | post_paths | put_paths
        if u.path not in all_paths:
            return s.send({"error": "Unknown endpoint"}, code=404)
        allowed = get_paths if request.method == "GET" else (put_paths if request.method == "PUT" else post_paths)
        if u.path not in allowed:
            return s.send({"error": "Method not allowed"}, code=405)

        try:
            size = request.content_length or 0
            if size < 0:
                raise ValueError("Invalid length")
            if u.path == "/api/upload":
                if request.path != u.path:
                    return s.send({"error": "Invalid upload path"}, code=400)
                limit = server_uploads.checkpoint_limit()
                if size > limit:
                    err = server_uploads.too_large(u.path, size, limit)
                    return s.send(err.body(), code=err.code)
                with server_state.lock:
                    rid, rdir, run_training = server_training.ensure_active_run()
                body, code = server_training._handle_upload_stream(rdir, rid, run_training, q.get("name", ""))
                return s.send(body, code=code)
            if size > 50_000_000:
                server_uploads.too_large(u.path, size, 50_000_000, checkpoint=False)
                return s.send({"error": "Request too large"}, code=413)
            raw = request.get_data(cache=False)
            if u.path == "/api/logs":
                run_q = (q.get("run_id") or "").strip()
                if run_q:
                    if not server_state._run_exists(run_q):
                        return s.send({"error": f"Unknown run: {run_q}"}, code=404)
                    entries = server_state.read_run_logs(run_q)
                    limit_q = q.get("limit")
                    if limit_q:
                        entries = entries[-max(1, min(5000, int(limit_q))):]
                    return s.send({
                        "epoch": server_state.logs.epoch,
                        "events": entries,
                        "entries": entries,
                        "cursor": server_state.logs.seq,
                        "dropped": 0,
                        "reset": False,
                        "latest": server_state.logs.seq,
                        "run_id": run_q,
                        "persisted": True,
                    })
                after = int(q.get("after", 0))
                if q.get("epoch") and q.get("epoch") != server_state.logs.epoch:
                    after = 0
                data = server_state.logs.tail(max(1, min(5000, int(q["tail"])))) if q.get("tail") else server_state.logs.read(after)
                if not data["events"] and after == 0:
                    rid = server_state._log_target_run_id()
                    persisted = server_state.read_run_logs(rid) if rid else []
                    if persisted:
                        data = {**data, "events": persisted[-1000:], "run_id": rid, "persisted": True}
                return s.send(data)
            if u.path == "/api/roles":
                if request.method == "POST":
                    d = json.loads(raw)
                    coordinator = d["coordinator"]
                    worker = d["worker"]
                    broker_role = d.get("broker", server_state.settings["roles"].get("broker", False))
                    target = d.get("worker_target", d.get("target"))
                    device = d.get("device", server_state.settings["hardware"]["device"])
                    if (
                        type(coordinator) is not bool
                        or type(worker) is not bool
                        or type(broker_role) is not bool
                        or target not in ("local", "remote")
                    ):
                        raise ValueError("Invalid instance roles")
                    device = config.validate_device_pref(device, "device")
                    hw_extra = {}
                    if "precision" in d:
                        hw_extra["precision"] = config.validate_precision(d["precision"])
                    if "merge_device" in d:
                        hw_extra["merge_device"] = config.validate_device_pref(d["merge_device"], "merge_device")
                    if isinstance(d.get("hardware"), dict):
                        hw_extra = {**d["hardware"], **hw_extra}
                    if worker and target == "local" and not coordinator:
                        raise ValueError("A local worker requires the coordinator role; alternatively, choose a remote coordinator.")
                    with server_state.lock:
                        old_roles = server_state.settings["roles"]
                        old_dev = server_state.settings["hardware"]["device"]
                        updated_roles = {
                            "coordinator": coordinator,
                            "worker": worker,
                            "broker": broker_role,
                            "worker_target": target,
                        }
                        if old_roles["coordinator"] and not coordinator and (server_state.active or server_state.jobs or server_state.merge_running or (server_state.pipeline or {}).get("status")=="running"):
                            return s.send({"error": "Coordinator still has running or queued jobs"}, code=409)
                        if (
                            old_roles["worker"]
                            and old_roles["worker_target"] == "local"
                            and (not worker or target != "local" or device != old_dev)
                            and (server_state.local_worker_name in server_state.active or server_state.local_worker_name in server_state.jobs)
                        ):
                            return s.send({"error": "Local worker still has a job"}, code=409)
                        updated_hw = config.validate_hardware({"device": device, **hw_extra}, base=server_state.settings["hardware"])
                        updated_instance = dict(server_state.settings.get("instance", {}))
                        if isinstance(d.get("instance_name"), str) and d["instance_name"].strip():
                            updated_instance = config.validate_instance({"name": d["instance_name"].strip()}, base=updated_instance)
                        config.save({**server_state.settings, "roles": updated_roles, "hardware": updated_hw, "instance": updated_instance})
                        server_state.settings["roles"] = updated_roles
                        server_state.settings["hardware"] = updated_hw
                        server_state.settings["instance"] = updated_instance
                        if old_roles != updated_roles or old_dev != device:
                            server_state.event("Instance", f"Roles: Coordinator={coordinator}, Worker={worker}, Target={target}, Device={device}")
                    if not worker or target != "remote":
                        with server_state.pair_lock:
                            server_state.pair_window.clear()
                    if coordinator and worker and target == "local":
                        server_workers.ensure_local_worker_registered()
                return s.send(server_workers.role_status())
            if u.path == "/api/remote":
                d = json.loads(raw)
                host, port = pairing.endpoint(d["address"])
                address = f"{host}:{port}"
                url = "http://" + address
                supplied = d.get("token", "")
                if not isinstance(supplied, str):
                    raise ValueError("Invalid token")
                paired = pairing.load_worker()
                name = (paired or {}).get("name") or socket.gethostname()
                with server_state.lock:
                    role = dict(server_state.settings["roles"])
                    hw_dev = server_state.settings["hardware"]["device"]
                    if not role["worker"] or role["worker_target"] != "remote":
                        return s.send({"error": "Enable the worker role with a remote target"}, code=409)
                tok = supplied or ((paired or {}).get("token") if (paired or {}).get("server") == url else None)
                if tok:
                    if not server_auth.valid_token(tok):
                        raise ValueError("Invalid cluster token")
                    # Confirm membership without polling for a job or starting training.
                    result_join = pairing.request(
                        host, port, "/api/join",
                        {"name": name, "port": server_state.active_address["port"], "device": hw_dev},
                        server_state.active_address["bind_host"], tok,
                    )
                    if not result_join.get("registered"):
                        raise ValueError("Coordinator did not confirm registration")
                    config.write_atomic(pairing.PAIR_FILE, json.dumps({"server": url, "token": tok, "name": name}) + "\n")
                with server_state.lock:
                    config.save({**server_state.settings, "remote_address": address})
                    server_state.settings["remote_address"] = address
                with server_state.pair_lock:
                    server_state.pair_window.clear()
                server_state.event("Instance", f"Remote coordinator {address}: {'Registration confirmed' if tok else 'Target saved'}")
                return s.send(server_workers.role_status())
            if u.path not in {"/api/state", "/api/config", "/api/logs", "/api/training", "/api/schema", "/api/presets", "/api/samples", "/api/hardware", "/api/federation/status", "/api/federation/config", "/api/federation/inference/models", "/api/federation/index"} and not server_state.settings["roles"]["coordinator"]:
                return s.send({"error": "This instance's coordinator role is disabled"}, code=409)
            if u.path == "/api/federation/status":
                with server_state.lock:
                    brk_role = bool(server_state.settings["roles"].get("broker", False))
                    brk_cfg = dict(server_state.settings["broker"])
                out_status = {
                    "broker_role_enabled": brk_role,
                    "broker_config": brk_cfg,
                    "broker_token": server_state.broker_service.token if brk_role else "",
                    "client": server_state.federation.status(),
                    "broker_networks": server_state.broker_service.list_networks() if brk_role else None,
                    "broker_runs": server_state.broker_service.list_runs() if brk_role else None,
                }
                return s.send(out_status)
            if u.path == "/api/federation/index":
                return s.send(server_state.federation.broker_index_for_ui())
            if u.path == "/api/federation/inference/models":
                from server_openai import discover_federated_models
                try:
                    return s.send(discover_federated_models())
                except Exception as ex:
                    return s.send({"error": str(ex)}, code=502)
            if u.path == "/api/federation/config":
                d = json.loads(raw) if raw.strip() else {}
                if not isinstance(d, dict):
                    raise ValueError("Federation config must be a JSON object")
                with server_state.lock:
                    cur_brk = dict(server_state.settings["broker"])
                    if "connect_url" in d:
                        c_url = radar.normalize_target_address(d["connect_url"])
                        urls = list(cur_brk.get("urls") or [])
                        if c_url not in urls:
                            urls.append(c_url)
                        patch = {k: v for k, v in d.items() if k != "connect_url"}
                        patch["urls"] = urls
                        patch["active_index"] = urls.index(c_url)
                        patch.setdefault("enabled", True)
                        updated_brk = config.validate_broker(patch, base=cur_brk)
                    else:
                        updated_brk = config.validate_broker(d, base=cur_brk)
                    config.save({**server_state.settings, "broker": updated_brk})
                    server_state.settings["broker"] = updated_brk
                    server_state.broker_service.configure(
                        heartbeat_interval_s=updated_brk["heartbeat_interval_s"],
                        lease_ttl_s=updated_brk["lease_ttl_s"],
                        offline_timeout_s=updated_brk["offline_timeout_s"],
                    )
                server_state.event("Federation", f"Broker settings updated (enabled={updated_brk['enabled']}, share_capacity={updated_brk['share_capacity']})")
                return s.send({"broker": updated_brk, "client": server_state.federation.status()})
            if u.path == "/api/federation/register":
                try:
                    res = server_state.federation.register()
                    return s.send({"registration": res, "client": server_state.federation.status()})
                except Exception as ex:
                    return s.send({"error": str(ex)}, code=400)
            if u.path == "/api/federation/runs/request":
                d = json.loads(raw) if raw.strip() else {}
                if not isinstance(d, dict):
                    raise ValueError("Run request must be a JSON object")
                try:
                    res = server_state.federation.request_run(
                        training=d.get("training"),
                        requested_slots=d.get("requested_slots"),
                        resource_requirements=d.get("resource_requirements"),
                        artifacts=d.get("artifacts"),
                        include_requester=bool(d.get("include_requester", False)),
                    )
                    return s.send(res, code=201)
                except Exception as ex:
                    return s.send({"error": str(ex)}, code=400)
            if u.path == "/api/hardware":
                if request.method == "POST":
                    d = json.loads(raw) if raw.strip() else {}
                    if not isinstance(d, dict):
                        raise ValueError("Hardware update must be a JSON object")
                    hw_in = d.get("hardware") if isinstance(d.get("hardware"), dict) else {k: v for k, v in d.items() if k != "hardware"}
                    with server_state.lock:
                        updated_hw = config.validate_hardware(hw_in, base=server_state.settings["hardware"])
                        if updated_hw != server_state.settings["hardware"]:
                            config.save({**server_state.settings, "hardware": updated_hw})
                            server_state.settings["hardware"] = updated_hw
                            server_state.event("Instance", f"Hardware: device={updated_hw['device']}, precision={updated_hw['precision']}, merge_device={updated_hw['merge_device']}")
                with server_state.lock:
                    caps = server_workers.own_capabilities()
                    return s.send({
                        "hardware": dict(server_state.settings["hardware"]),
                        "capabilities": caps,
                        "available_backends": caps.get("available_backends", []),
                        "resolved_device": caps.get("device") if not caps.get("device_error") else None,
                        "resolved_merge_device": core.resolve_device_or_cpu(server_state.settings["hardware"].get("merge_device", "auto"), log=lambda m: None),
                    })
            if u.path == "/api/schema":
                with server_state.lock:
                    desc = config.schema_descriptor(server_state.settings)
                    desc["arch_hash"] = config.arch_hash(server_state.settings["training"])
                    return s.send(desc)
            if u.path == "/api/presets":
                with server_state.lock:
                    return s.send({
                        "presets": config.presets_info(),
                        "active": server_state.settings["training"].get("preset"),
                    })
            if u.path == "/api/presets/apply":
                d = json.loads(raw) if raw.strip() else {}
                if not isinstance(d, dict):
                    raise ValueError("Preset request must be a JSON object")
                name = d.get("name", d.get("preset"))
                if not isinstance(name, str) or not name.strip():
                    raise ValueError("Preset name is required")
                with server_state.lock:
                    try:
                        updated = server_training_config.prepare_preset_locked(server_state.settings, name.strip())
                    except server_training_config.ConfigBusy as ex:
                        return s.send({"error": str(ex)}, code=409)
                    t = server_training_config.commit_locked(updated)
                    server_state.event("Coordinator", f"Preset applied: {name.strip()} ({config.arch_summary(t)})")
                    return s.send({
                        **server_training_config.training_response_locked(),
                        "hardware": server_state.settings["hardware"],
                        "summary": config.preset_summary(t),
                    })
            if u.path == "/api/samples":
                with server_state.lock:
                    samples = config.list_samples()
                    min_b = server_state.settings["training"]["corpus"]["min_bytes"]
                    for smp in samples:
                        smp["usable"] = smp["bytes"] >= min_b
                    return s.send({
                        "samples": samples,
                        "corpus_ready": server_training.corpus_ready(),
                        "corpus_source": server_state.settings["training"]["corpus"]["source"],
                    })
            if u.path == "/api/corpus/sample":
                d = json.loads(raw) if raw.strip() else {}
                if not isinstance(d, dict):
                    raise ValueError("Sample request must be a JSON object")
                sample_id = d.get("id", d.get("sample", config.STARTER_SAMPLE))
                src = config.sample_path(sample_id)
                data = src.read_bytes()
                min_b = server_state.settings["training"]["corpus"]["min_bytes"]
                max_b = server_state.settings["training"]["corpus"]["max_bytes"]
                if len(data) < min_b:
                    raise ValueError(f"Sample corpus must be at least {min_b:,} bytes")
                if len(data) > max_b:
                    raise ValueError(f"Sample corpus exceeds maximum size of {max_b:,} bytes")
                data.decode("utf-8")
                replace = q.get("replace") == "yes" or d.get("replace") is True
                with server_state.lock:
                    if server_state.jobs or server_state.active or server_state.merge_running or (server_state.pipeline or {}).get("status")=="running":
                        return s.send({"error": "A job is running"}, code=409)
                    if server_training.corpus_ready() and not replace:
                        return s.send({"error": "Corpus already exists; confirm replacement"}, code=409)
                    rdir = server_training.active_run_dir()
                    if server_training.corpus_ready() and rdir is not None and any(rdir.glob("*.pt")):
                        return s.send({"error": "Weights already exist: do not change the corpus during an experiment"}, code=409)
                    dst = server_training.corpus_path()
                    import server_data
                    if server_data.is_library_path(dst):
                        server_data.bind_locked(f"sample:{sample_id}", {})
                    else:
                        if dst.resolve() != src.resolve():
                            temp = dst.parent / ".corpus-upload.tmp"
                            temp.write_bytes(data)
                            os.replace(temp, dst)
                        training = {**server_state.settings["training"], "corpus": {**server_state.settings["training"]["corpus"], "source": "bundled"}}
                        config.save({**server_state.settings, "training": training})
                        server_state.settings["training"] = training
                        server_training.set_active_corpus_ref(
                            f"sample:{sample_id}", filename=f"{sample_id}.txt",
                            sha256=hashlib.sha256(data).hexdigest(), size=len(data),
                        )
                server_state.event("Coordinator", f"Starter corpus loaded: {sample_id} ({len(data):,} Bytes)")
                return s.send({"bytes": len(data), "sample": sample_id, "corpus_ready": server_training.corpus_ready(), "sha256": server_training.corpus_sha256()})
            if u.path == "/api/training":
                with server_state.lock:
                    if request.method in ("POST", "PUT"):
                        try:
                            t = server_training_config.apply_training_locked(json.loads(raw))
                        except server_training_config.ConfigBusy as ex:
                            return s.send({"error": str(ex)}, code=409)
                        server_state.event("Coordinator", f"Training config updated: {config.arch_summary(t)} (preset={t['preset']})")
                    return s.send(server_training_config.training_response_locked())
            if u.path == "/api/state":
                server_workers._sync_all_approved_radar_workers()
                now = time.time()
                newly_offline = []
                import server_corpus
                with server_state.lock:
                    roster = {}
                    for n, pref in server_state.settings["workers"].items():
                        v = server_state.nodes.get(n, {})
                        if v and now - v.get("seen", 0) >= 15 and not v.get("offline_logged"):
                            v["offline_logged"] = True
                            newly_offline.append(n)
                        roster[n] = {
                            **v,
                            **pref,
                            "online": now - v.get("seen", 0) < 15,
                            "busy": server_state.active.get(n),
                            "corpus_busy":server_corpus.worker_status(n),
                            "error": server_state.worker_errors.get(n, ""),
                        }
                    snap_run_id = server_state.active_run_id
                    include_curves = q.get("include_curves") != "0"
                    snap_curves = {k: list(v) for k, v in server_state.curves.items()} if include_curves else {}
                    snap_result = copy.deepcopy(server_state.result)
                    snap_jobs = copy.deepcopy(server_state.jobs)
                    snap_merge_running = server_state.merge_running
                    snap_roles = config.roles_compat_view(server_state.settings)
                    snap_training = copy.deepcopy(server_state.settings["training"])
                    snap_hardware = dict(server_state.settings["hardware"])
                    snap_pipeline = copy.deepcopy(server_state.pipeline) if isinstance(server_state.pipeline, dict) else None
                for n in newly_offline:
                    job = server_state.active.get(n) or {}
                    server_state.event(n, "Worker is no longer responding; heartbeat expired (job status unchanged)", "WARN",
                                       category="worker", code="heartbeat_expired", run_id=job.get("run_id"), job_id=job.get("job_id"),
                                       details={"last_phase":job.get("phase","unknown"), "job_active":bool(job)})
                try:
                    rdir = server_training.run_dir_for(snap_run_id) if snap_run_id else None
                except ValueError:
                    rdir = None
                files = [f.stem for f in rdir.glob("*.pt")] if rdir is not None and rdir.is_dir() else []
                inf_models = inference.available(rdir) if rdir is not None and rdir.is_dir() else []
                state_curves = snap_curves
                curves_run_id = snap_run_id if snap_curves else None
                if include_curves and not snap_curves:
                    fallback_rid = (
                        snap_run_id
                        if (snap_run_id and rdir is not None and (rdir / server_state.METRICS_FILE).is_file())
                        else server_state.latest_persisted_run_id(server_state.METRICS_FILE)
                    )
                    if fallback_rid:
                        loaded_curves = server_state.load_cached_run_curves(fallback_rid)
                        if loaded_curves:
                            state_curves = loaded_curves
                            curves_run_id = fallback_rid
                import server_preprocessing
                return s.send({
                    "nodes": roster,
                    "curves": state_curves,
                    "curves_run_id": curves_run_id,
                    "result": snap_result,
                    "queued": snap_jobs,
                    "files": files,
                    "corpus_ready": server_training.corpus_ready(snap_training),
                    "preprocessing_required": server_training.requires_preparation(snap_training),
                    "training_data_ready": server_preprocessing.ready_hint(snap_training) if server_training.requires_preparation(snap_training) else server_training.corpus_ready(snap_training),
                    "merge_running": snap_merge_running,
                    "roles": snap_roles,
                    "inference_models": inf_models,
                    "run_id": snap_run_id,
                    "arch_hash": config.arch_hash(snap_training),
                    "training": snap_training,
                    "runs": server_training.list_runs(),
                    "hardware": snap_hardware,
                    "capabilities": server_workers.own_capabilities(),
                    "pipeline": snap_pipeline,
                })
            if u.path == "/api/config":
                if request.method == "POST":
                    payload = json.loads(raw)
                    if not isinstance(payload, dict):
                        raise ValueError("Configuration must be a JSON object")
                    with server_state.lock:
                        updated = {**server_state.settings}
                        hw_in = payload.get("hardware")
                        flat_hw = {k: payload[k] for k in ("precision", "merge_device") if k in payload}
                        brk_in = payload.get("broker")
                        server_uploads.preserve_external_limit(updated)
                        limit_key = "checkpoint_upload_limit_bytes"
                        has_limit = limit_key in payload
                        if has_limit:
                            upload_limit = config.validate_checkpoint_upload_limit(payload[limit_key])
                        has_swarm = "private_swarm" in payload
                        if has_swarm and type(payload["private_swarm"]) is not bool:
                            raise ValueError("private_swarm must be boolean")
                        network_keys = set(payload) - {"hardware", "precision", "merge_device", "broker", limit_key, "private_swarm"}
                        if network_keys or not (hw_in is not None or flat_hw or brk_in is not None or has_limit or has_swarm):
                            config.apply_network(updated, payload)
                        if has_swarm:
                            updated["network"] = {**updated["network"], "private_swarm": payload["private_swarm"]}
                        if has_limit:
                            updated["network"] = {**updated["network"], limit_key: upload_limit}
                        if brk_in is not None:
                            if not isinstance(brk_in, dict):
                                raise ValueError("broker must be a JSON object")
                            updated["broker"] = config.validate_broker(brk_in, base=updated["broker"])
                            server_state.broker_service.configure(
                                heartbeat_interval_s=updated["broker"]["heartbeat_interval_s"],
                                lease_ttl_s=updated["broker"]["lease_ttl_s"],
                                offline_timeout_s=updated["broker"]["offline_timeout_s"],
                            )
                        if hw_in is not None or flat_hw:
                            if hw_in is not None and not isinstance(hw_in, dict):
                                raise ValueError("hardware must be a JSON object")
                            updated["hardware"] = config.validate_hardware({**(hw_in or {}), **flat_hw}, base=server_state.settings["hardware"])
                        config.save(updated)
                        server_state.settings["network"] = updated["network"]
                        if has_swarm and not payload["private_swarm"]:
                            from tensornets.network import server_swarm
                            server_swarm.reset()
                        server_state.settings["broker"] = updated["broker"]
                        if updated["hardware"] != server_state.settings["hardware"]:
                            server_state.event("Instance", f"Hardware: device={updated['hardware']['device']}, precision={updated['hardware']['precision']}, merge_device={updated['hardware']['merge_device']}")
                        server_state.settings["hardware"] = updated["hardware"]
                with server_state.lock:
                    server_uploads.checkpoint_limit()
                    return s.send({
                        "schema_version": config.SCHEMA_VERSION,
                        "network": config.network_compat_view(server_state.settings),
                        "swarm_package_available": importlib.util.find_spec("libtorrent") is not None,
                        "broker": server_state.settings["broker"],
                        "hardware": server_state.settings["hardware"],
                        "active": server_state.active_address,
                        "local_ip": config.lan_ip(),
                        "tailnet_ip": config.tailnet_ip(),
                        "restart_required": any(server_state.settings["network"][k] != server_state.active_address[k] for k in server_state.active_address),
                    })
            if u.path == "/api/join":
                d = json.loads(raw)
                name = server_training.valid_name(d["name"])
                port = d["port"]
                if type(port) is not int or not 1 <= port <= 65535:
                    raise ValueError("Invalid worker port")
                peer = f"{pairing.private_ipv4(request.remote_addr)}:{port}"
                with server_state.lock:
                    old = server_state.settings["workers"].get(name, {"slot": None, "enabled": False})
                    if old.get("endpoint") not in (None, peer):
                        return s.send({"error": "Worker name is already registered for another address"}, code=409)
                    workers = {**server_state.settings["workers"], name: {**old, "endpoint": peer}}
                    config.save({**server_state.settings, "workers": workers})
                    server_state.settings["workers"] = workers
                    server_state.nodes[name] = {**server_state.nodes.get(name, {}), "device": str(d.get("device", "auto"))[:80], "seen": time.time(), "protocol": d.get("protocol", 2)}
                    server_workers.store_capabilities(name, d)
                server_state.event(name, f"Registered · {peer}")
                return s.send({"registered": True, "name": name})
            if u.path == "/api/model":
                rdir = server_training.active_run_dir()
                path = (rdir / "merged.safetensors") if rdir is not None else (server_state.RUN / "merged.safetensors")
                if not path.is_file():
                    return s.send({"error": "Merge the model first"}, code=409)
                response = send_file(path, as_attachment=True, download_name="tensornets-merged.safetensors", mimetype="application/octet-stream", max_age=0)
                response.headers["Cache-Control"] = "no-store"
                return response
            if u.path == "/api/infer":
                with server_state.lock:
                    if server_state.merge_running or server_state.local_worker_name in server_state.active:
                        return s.send({"error": "Coordinator is busy; wait for training or merge to finish"}, code=409)
                    if not server_state.inference_lock.acquire(blocking=False):
                        return s.send({"error": "Inference is already running"}, code=409)
                    rdir = server_training.active_run_dir()
                try:
                    if rdir is None or not rdir.is_dir():
                        raise ValueError("This model variant has not been trained or saved yet")
                    d = json.loads(raw)
                    if d.get("max_tokens") is not None:
                        max_out = int(d["max_tokens"])
                        max_limit = 2048
                    else:
                        max_out = int(d.get("max_bytes", 64))
                        max_limit = 256
                    generated = inference.generate(
                        rdir,
                        d["model"],
                        d["prompt"],
                        max_out,
                        d.get("temperature", 0.8),
                        d.get("top_k", 40),
                        d.get("seed", 42),
                        max_limit=max_limit,
                        stop=d.get("stop"),
                        **inference.sampling_options(d),
                    )
                    server_state.event("Inference", f"{generated['model']}: {generated['generated_bytes']} Bytes in {generated['seconds']} s")
                    return s.send(generated)
                finally:
                    server_state.inference_lock.release()
            if u.path == "/api/pair":
                d = json.loads(raw)
                address = d["address"]
                host, port, info = pairing.inspect(address, server_state.active_address["bind_host"])
                name = server_training.valid_name(info["name"])
                peer = f"{host}:{port}"
                with server_state.lock:
                    old = server_state.settings["workers"].get(name, {})
                    if old.get("endpoint") not in (None, peer):
                        return s.send({"error": "Worker name is already registered for another address"}, code=409)
                ack = pairing.accept(host, port, info["nonce"], server_state.active_address["port"], server_state.TOKEN, server_state.active_address["bind_host"])
                if not ack.get("paired") or ack.get("name") != name:
                    raise ValueError("Pairing not confirmed")
                with server_state.lock:
                    old = server_state.settings["workers"].get(name, {"slot": None, "enabled": False})
                    workers = {**server_state.settings["workers"], name: {**old, "endpoint": peer}}
                    config.save({**server_state.settings, "workers": workers})
                    server_state.settings["workers"] = workers
                server_state.event(name, f"Address registered · {peer}")
                return s.send({"name": name, "endpoint": peer, "paired": True})
            if u.path == "/api/worker":
                try:
                    return s.send(server_workers.update_worker_assignment(json.loads(raw), exact=True))
                except server_workers.WorkerAssignmentError as ex:
                    return s.send({"error": str(ex)}, code=ex.code)
            if u.path == "/api/poll":
                d = json.loads(raw)
                name = server_training.valid_name(d["name"])
                req_peer_id = request.headers.get("X-Peer-Id", "").strip()
                slot = d.get("slot")
                proto = d.get("protocol", 1)
                n_exp = server_training.num_experts()
                if n_exp == 0:
                    # An older worker's retained --slot value is not a dense assignment.
                    slot=None
                elif slot is not None and (type(slot) is not int or not 0 <= slot < n_exp):
                    raise ValueError(f"Invalid slot (expected 0..{n_exp - 1})")
                with server_state.lock:
                    if req_peer_id and name not in server_state.settings["workers"]:
                        matched = next((wn for wn, wp in server_state.settings["workers"].items() if wp.get("peer_id") == req_peer_id), None)
                        if matched is not None:
                            name = matched
                    if name not in server_state.settings["workers"]:
                        # Legacy clients which deliberately set --slot are preselected;
                        # new clients without a slot wait for the operator's panel assignment.
                        workers = {**server_state.settings["workers"], name: {"slot": slot, "enabled": slot is not None}}
                        config.save({**server_state.settings, "workers": workers})
                        server_state.settings["workers"] = workers
                    pref = server_state.settings["workers"][name]
                    became_online = name not in server_state.nodes or time.time() - server_state.nodes[name].get("seen", 0) >= 15
                    if became_online:
                        server_state.event(name, f"Worker online · {d.get('device', '?')}")
                    previous_caps = server_state.nodes.get(name, {}).get("capabilities")
                    server_state.nodes[name] = {
                        "device": str(d.get("device", "?"))[:80],
                        "seen": time.time(),
                        "protocol": proto,
                        "local_worker": d.get("local_worker", False) is True,
                    }
                    caps = server_workers.clean_capabilities(d.get("capabilities"))
                    if caps is None and (not previous_caps or not previous_caps.get("device") or previous_caps.get("device") == d.get("device")):
                        caps = previous_caps
                    if caps is not None:
                        server_state.nodes[name]["capabilities"] = caps
                    import server_corpus
                    # Bind advertised cache listener to the authenticated worker and observed private IP.
                    peer_matches = not req_peer_id or pref.get("peer_id") == req_peer_id
                    if peer_matches and proto>=6:
                        server_corpus.register_peer(name,request.remote_addr,d.get("corpus_peer"),req_peer_id)
                    can_take = (
                        peer_matches and pref["enabled"]
                        and not server_corpus.worker_busy(name)
                        and name not in server_state.active
                        and (name != server_state.local_worker_name or (server_state.settings["roles"]["worker"] and server_state.settings["roles"]["worker_target"] == "local"))
                    )
                    job = None
                    if can_take and name in server_state.jobs:
                        candidate = server_state.jobs[name]
                        reference_error=core.model_backends.worker_error(candidate.get("training") or config.default_training(),server_state.nodes[name])
                        if candidate.get("graph_recipe") and candidate.get("type")=="posttrain" and proto<nodetorch_ops.GRAPH_POSTTRAIN_PROTOCOL:
                            server_state.event(name,"Graph posttraining needs worker protocol 16","WARN")
                        elif candidate.get("graph_recipe",{}).get("flexolmo") and proto<nodetorch_ops.GRAPH_FLEXOLMO_PROTOCOL:
                            server_state.event(name,"Graph FlexOlmo needs worker protocol 17","WARN")
                        elif candidate.get("graph_recipe",{}).get("resume") and proto<nodetorch_ops.GRAPH_RESUME_PROTOCOL:
                            server_state.event(name,"Graph continuation needs worker protocol 15","WARN")
                        elif candidate.get("graph_recipe") and proto<nodetorch_ops.GRAPH_PROTOCOL:
                            server_state.event(name,"Graph training needs worker protocol 14","WARN")
                        elif candidate.get("type")=="posttrain" and proto<13:
                            server_state.event(name,"Posttraining needs worker protocol 13","WARN")
                        elif candidate.get("type")=="posttrain" and candidate.get("posttraining",{}).get("update")=="lora" and server_state.nodes[name].get("capabilities",{}).get("peft_version")!="0.22.0":
                            server_state.event(name,"Posttraining LoRA needs PEFT 0.22.0","WARN")
                        elif reference_error:
                            server_state.event(name,reference_error,"WARN")
                        elif proto<7 and candidate.get("training",{}).get("experts")==[]:
                            server_state.event(name,"Worker must update to protocol 7 for native dense","WARN")
                        elif proto<4 and candidate.get("training",{}).get("model",{}).get("arch_type")=="custom":
                            server_state.event(name,"Worker must update to protocol 4 for custom architecture","WARN")
                        elif proto<server_training.corpus_worker_protocol(candidate.get("training") or config.default_training()):
                            server_state.event(name,"Worker must update for selected corpus format","WARN")
                        elif proto < 3 and candidate.get("arch_hash") != server_state.DEFAULT_ARCH_HASH:
                            server_state.event(name, "Worker protocol 2 cannot run non-default architecture", "WARN")
                        else:
                            job = server_state.jobs.pop(name)
                    if job:
                        server_state.event(name, f"Job started: {job['type']} · Slot {job['slot']} · {job['steps']} steps", category="worker", code="job_started", run_id=job.get("run_id"), job_id=job.get("job_id"))
                        if proto >= 2:
                            server_state.active[name] = job
                    import server_preprocessing
                    prep_job=server_preprocessing.poll(name,req_peer_id) if can_take and not job and name not in server_state.jobs else None
                    corpus_job = server_corpus.poll(name,req_peer_id) if can_take and not job and not prep_job and name not in server_state.jobs and proto>=6 else None
                    return s.send({"job": job, "corpus_job": corpus_job,"preprocessing_job":prep_job, "assignment": pref, "hardware": dict(server_state.settings["hardware"])})
            if u.path == "/api/heartbeat":
                d = json.loads(raw)
                name = server_training.valid_name(d["name"])
                req_peer_id = request.headers.get("X-Peer-Id", "").strip()
                with server_state.lock:
                    if req_peer_id and name not in server_state.nodes:
                        matched = next((wn for wn, wp in server_state.settings["workers"].items() if wp.get("peer_id") == req_peer_id), None)
                        if matched is not None:
                            name = matched
                    if name in server_state.nodes:
                        server_state.nodes[name]["seen"] = time.time()
                        server_workers.store_capabilities(name, d)
                        import server_corpus
                        server_corpus.touch_peer(name,request.remote_addr,req_peer_id)
                        server_state.ingest_worker_diagnostics(name, server_state.active.get(name), d.get("diagnostics"), req_peer_id, request.headers.get("X-Peer-Secret", ""))
                return s.send({})
            if u.path == "/api/progress":
                d = json.loads(raw)
                progress_run = None
                with server_state.lock:
                    name = d.get("name")
                    pj = server_state.active.get(name)
                    peer_id = request.headers.get("X-Peer-Id", "")
                    if peer_id and not pj:
                        name = next((wn for wn, wp in server_state.settings["workers"].items()
                                     if wp.get("peer_id") == peer_id), name)
                        pj = server_state.active.get(name)
                    if d.get("job_id") or d.get("event_id"):
                        if not pj or any(d.get(k) and d[k] != pj.get(k) for k in ("job_id","event_id")):
                            return s.send({})  # late report for a previous execution
                    if pj:
                        if peer_id and server_state.settings["workers"].get(name, {}).get("peer_id") != peer_id:
                            return s.send({"error": "Job progress identity mismatch"}, code=403)
                        label = f"expert{pj.get('slot')}" if pj.get("type") == "expert" else pj.get("type")
                        if d.get("job") != label:
                            return s.send({})
                        progress_run = pj.get("run_id")
                        pj["progress"] = eventlog.safe_details({k:d[k] for k in ("step", "total", "loss", "tokens_s", "elapsed_s", "eta_s", "vram_allocated_bytes", "tokens_processed", "steps_processed", "stage_parameters") if k in d})
                server_training.curve(d["job"], d["step"], d["loss"], run_id=progress_run,
                                      job_id=(pj or {}).get("job_id"), progress=d)
                server_state.event(d["name"], f"{d['job']} · Step {d['step']}{'/' + str(d['total']) if d.get('total') else ''} · Loss {float(d['loss']):.5f}", "TRAIN", category="training", code="step", details={k:d[k] for k in ("step", "total", "loss", "tokens_s", "elapsed_s", "eta_s", "vram_allocated_bytes", "tokens_processed", "steps_processed", "stage_parameters") if k in d}, run_id=progress_run, job_id=(pj or {}).get("job_id"))
                with server_state.lock:
                    if d["name"] in server_state.nodes:
                        server_state.nodes[d["name"]]["seen"] = time.time()
                return s.send({})
            if u.path == "/api/job-done":
                d = json.loads(raw)
                name = server_training.valid_name(d["name"])
                with server_state.lock:
                    peer_id = request.headers.get("X-Peer-Id", "")
                    if peer_id and name not in server_state.active:
                        matched = next((wn for wn, wp in server_state.settings["workers"].items() if wp.get("peer_id") == peer_id), None)
                        if matched is not None:
                            name = matched
                    completed_job = server_state.active.get(name)
                    if not completed_job:
                        return s.send({})  # duplicate completion, or stale completion after restart
                    pref = server_state.settings["workers"].get(name, {})
                    if peer_id and pref.get("peer_id") != peer_id:
                        return s.send({"error": "Job completion identity mismatch"}, code=403)
                    diagnostic = d.get("diagnostics") or {}
                    reported_id = d.get("job_id") or (diagnostic.get("job_id") if isinstance(diagnostic, dict) else None)
                    reported_event = d.get("event_id")
                    if ((reported_id and reported_id != completed_job.get("job_id"))
                            or (reported_event and reported_event != completed_job.get("event_id"))):
                        return s.send({})  # stale delivery must never complete a newer job
                    server_state.ingest_worker_diagnostics(name, completed_job, diagnostic, peer_id, request.headers.get("X-Peer-Secret", ""))
                    error = d.get("error")
                    if not error and reported_event and not completed_job.get("checkpoint_committed"):
                        error = "Worker reported completion before its checkpoint was verified and committed"
                    # Legacy name-only workers are accepted if there is a checkpoint.
                    if not error and not reported_event and completed_job.get("run_id"):
                        label = f"expert{completed_job['slot']}" if completed_job.get("type") == "expert" else completed_job.get("type")
                        if not (server_state.RUN / completed_job["run_id"] / f"{label}.pt").is_file():
                            error = "Worker reported completion without a saved checkpoint"
                    post_results={}
                    if not error and completed_job.get("type")=="posttrain":
                        ev=server_training.load_run_eval(completed_job["run_id"]) or {}
                        post_results={"before_loss":ev.get("before_loss"),"after_loss":(ev.get("val_losses") or {}).get("merged")}
                    job_events.finish(completed_job.get("event_id"), "failed" if error else "completed",
                                      extra_secrets=(request.headers.get("X-Peer-Secret", ""),),
                                      message=str(error) if error else "Checkpoint saved and worker finished",
                                      checkpoint_committed=bool(completed_job.get("checkpoint_committed")) or not bool(error),
                                      **({"checkpoint_sha256":completed_job["checkpoint_sha256"]} if completed_job.get("checkpoint_sha256") else {}),
                                      **post_results, **(completed_job.get("progress") or {}))
                    server_state.active.pop(name, None)
                    if completed_job.get("type")=="posttrain":
                        (server_training.run_dir_for(completed_job["run_id"])/"posttrain-base.safetensors").unlink(missing_ok=True)
                    if error:
                        server_state.worker_errors[name] = str(error)[:500]
                    else:
                        server_state.worker_errors.pop(name, None)
                    if name in server_state.nodes:
                        server_state.nodes[name]["seen"] = time.time()
                    server_state.event(name, str(error) if error else f"Job completed: {completed_job.get('type', 'Training')}", "ERROR" if error else "INFO", category="worker", code="job_failed" if error else "job_completed", run_id=completed_job.get("run_id"), job_id=completed_job.get("job_id"))
                server_training.advance_pipeline(completed_job=completed_job, error=error, worker_name=name)
                return s.send({})
            if u.path == "/api/start":
                d = json.loads(raw)
                body, code = server_training.enqueue_training_job(d)
                return s.send(body, code=code)
            if u.path == "/api/corpus-upload":
                if q.get("store_only") == "yes":
                    if not raw:
                        raise ValueError("Dataset is empty")
                    raw.decode("utf-8")
                    with server_state.lock:
                        managed = server_training.register_upload(raw, q.get("filename") or unquote(request.headers.get("X-Filename") or "") or "corpus.txt")
                    return s.send({"bytes":managed["bytes"], "upload_id":managed["ref"],"filename":managed["filename"],"sha256":managed["sha256"]})
                min_b = server_state.settings["training"]["corpus"]["min_bytes"]
                max_b = server_state.settings["training"]["corpus"]["max_bytes"]
                if len(raw) < min_b:
                    raise ValueError(f"Corpus must be at least {min_b:,} bytes")
                if len(raw) > max_b:
                    raise ValueError(f"Corpus exceeds maximum size of {max_b:,} bytes")
                raw.decode("utf-8")
                with server_state.lock:
                    if server_state.jobs or server_state.active or server_state.merge_running or (server_state.pipeline or {}).get("status")=="running":
                        return s.send({"error": "A job is running"}, code=409)
                    if server_training.corpus_ready() and q.get("replace") != "yes":
                        return s.send({"error": "Corpus already exists; confirm replacement"}, code=409)
                    rdir = server_training.active_run_dir()
                    if server_training.corpus_ready() and rdir is not None and any(rdir.glob("*.pt")):
                        return s.send({"error": "Weights already exist: do not change the corpus during an experiment"}, code=409)
                    dst = server_training.corpus_path()
                    import server_data
                    upload_name = q.get("filename") or unquote(request.headers.get("X-Filename") or "") or "corpus.txt"
                    managed = server_training.register_upload(raw, upload_name)
                    if server_data.is_library_path(dst):
                        server_data.bind_locked(managed["ref"], {})
                    else:
                        temp = dst.parent / ".corpus-upload.tmp"
                        temp.write_bytes(raw)
                        os.replace(temp, dst)
                        server_training.set_active_corpus_ref(
                            managed["ref"], filename=managed["filename"], sha256=managed["sha256"], size=managed["bytes"]
                        )
                server_state.event("Coordinator", f"Corpus saved ({len(raw):,} Bytes, {managed['ref']})")
                return s.send({
                    "bytes": len(raw),
                    "upload_id": managed["ref"],
                    "filename": managed["filename"],
                    "sha256": managed["sha256"],
                })
            if u.path == "/api/corpus":
                if not server_training.corpus_ready():
                    return s.send({"error": "Corpus missing"}, code=409)
                return s.send(server_training.corpus_path().read_bytes(), "application/octet-stream")
            if u.path == "/api/trunk":
                rdir = server_training.active_run_dir()
                if rdir is None or not (rdir / "trunk.pt").exists():
                    return s.send({"error": "Trunk missing"}, code=409)
                return s.send((rdir / "trunk.pt").read_bytes(), "application/octet-stream")
            return s.send({"error": "Unknown endpoint"}, code=404)
        except (ValueError, KeyError, TypeError) as ex:
            return s.send({"error": str(ex)}, code=400)
        except Exception as ex:
            server_state.event("Coordinator", f"{u.path}: {ex}", "ERROR")
            return s.send({"error": str(ex)}, code=500)


def panel_pairing():
    # No separate enable window: a remote-worker role and a specific trusted
    # coordinator address constitute consent to accept enrollment from that peer.
    h = H()
    try:
        peer = pairing.private_ipv4(request.remote_addr)
    except ValueError:
        return h.send({"error": "Only private peers are allowed"}, code=403)
    with server_state.lock:
        roles = dict(server_state.settings["roles"])
        address = server_workers.configured_remote()
    if not roles["worker"] or roles["worker_target"] != "remote" or not address:
        return h.send({"error": "Enable the remote worker role and enter the coordinator address"}, code=403)
    try:
        host, wanted_port = pairing.endpoint(address)
    except ValueError:
        return h.send({"error": "Invalid coordinator address"}, code=403)
    if peer != host:
        return h.send({"error": "Coordinator IP is not authorized"}, code=403)
    with server_state.pair_lock:
        paired = pairing.load_worker()
        name = (paired or {}).get("name") or socket.gethostname()
        if request.method == "GET":
            server_state.pair_window.update({"deadline": time.monotonic() + 30, "nonce": secrets.token_urlsafe(24), "peer": peer})
            return h.send({"protocol": "tensornets-pair-v1", "name": name, "device": server_state.worker_runtime.get("device", "auto"), "nonce": server_state.pair_window["nonce"]})
        try:
            if not 0 < (request.content_length or 0) <= 4096:
                raise ValueError("Length")
            d = json.loads(request.get_data(cache=False))
            nonce = d["nonce"]
            tok = d["token"]
            port = d["port"]
            if time.monotonic() >= server_state.pair_window.get("deadline", 0) or server_state.pair_window.get("peer") != peer or not isinstance(nonce, str) or not secrets.compare_digest(nonce, server_state.pair_window.get("nonce", "")):
                raise ValueError("Nonce")
            if type(port) is not int or port != wanted_port:
                raise ValueError("Port")
            if not server_auth.valid_token(tok):
                raise ValueError("Token")
            url = f"http://{peer}:{port}"
            if paired and paired.get("server") == url and not secrets.compare_digest(tok, paired["token"]):
                return h.send({"error": "Token changed: confirm the new token in the worker panel"}, code=403)
            config.write_atomic(pairing.PAIR_FILE, json.dumps({"server": url, "token": tok, "name": name}) + "\n")
            server_state.pair_window.clear()
            return h.send({"name": name, "device": server_state.worker_runtime.get("device", "auto"), "paired": True})
        except (ValueError, TypeError, KeyError):
            return h.send({"error": "Invalid pairing request"}, code=400)


def _parse_radar_json():
    raw = request.get_data(cache=False)
    if not raw.strip():
        return {}, None
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None, H().send({"error": "Invalid JSON body"}, code=400)
    if not isinstance(data, dict):
        return None, H().send({"error": "JSON body must be an object"}, code=400)
    return data, None


def api_radar_knock():
    """Public peer knock endpoint evaluated by this instance's Firewall policy."""
    d, perr = _parse_radar_json()
    if perr:
        return perr
    remote_ip = request.remote_addr or ""
    with server_state.lock:
        local_roles = dict(server_state.settings["roles"])
    code, body = server_state.radar_manager.evaluate_knock(
        d,
        remote_ip=remote_ip,
        local_roles=local_roles,
        local_capabilities=server_workers.own_capabilities(),
    )
    return H().send(body, code=code)


def api_radar_knock_poll(knock_id):
    """Public one-time secret claim endpoint authenticated by X-Knock-Secret."""
    poll_secret = request.headers.get("X-Knock-Secret", "")
    with server_state.lock:
        local_roles = dict(server_state.settings["roles"])
    code, body = server_state.radar_manager.poll_knock(knock_id, poll_secret, local_roles=local_roles)
    return H().send(body, code=code)


def _radar_public_state(scan=False):
    if scan and server_state.lan_radar.is_running():
        server_state.lan_radar.broadcast_now()
    st = server_state.radar_manager.public_state(discovered=server_state.lan_radar.discovered_peers())
    with server_state.lock:
        bhost = str(server_state.active_address.get("bind_host") or server_state.settings["network"]["bind_host"] or "")
    st["lan_radar"] = server_state.lan_radar.status()
    st["bind_host"] = bhost
    st["loopback_only"] = bhost in ("127.0.0.1", "localhost", "::1")
    st["connections"] = server_workers.list_outbound_connections()
    return st


def api_radar_state():
    err = server_auth._require_api_token()
    if err:
        return err
    scan = str(request.args.get("scan", "")).strip().lower() in ("1", "true", "yes")
    return H().send(_radar_public_state(scan=scan))


def api_radar_firewall():
    err = server_auth._require_api_token()
    if err:
        return err
    d, perr = _parse_radar_json()
    if perr:
        return perr
    try:
        with server_state.lock:
            new_fw = config.validate_firewall(d, base=server_state.settings.get("firewall"))
            updated = {**server_state.settings, "firewall": new_fw}
            if isinstance(d.get("instance"), dict):
                updated["instance"] = config.validate_instance(d["instance"], base=server_state.settings.get("instance"))
            config.save(updated)
            server_state.settings["firewall"] = updated["firewall"]
            if "instance" in updated:
                server_state.settings["instance"] = updated["instance"]
        if os.environ.get("TN_NO_LAN_RADAR") != "1":
            if new_fw["lan_discovery"] and not server_state.lan_radar.is_running() and server_state.active_address.get("port"):
                server_state.lan_radar.start(port=new_fw["lan_discovery_port"])
            elif not new_fw["lan_discovery"] and server_state.lan_radar.is_running():
                server_state.lan_radar.stop()
        server_state.event("Radar", f"Firewall updated: mode={new_fw['mode']}, max_peers={new_fw['max_peers']}")
        return H().send(_radar_public_state())
    except (ValueError, KeyError, TypeError) as ex:
        return H().send({"error": str(ex)}, code=400)


def api_radar_connect():
    err = server_auth._require_api_token()
    if err:
        return err
    d, perr = _parse_radar_json()
    if perr:
        return perr
    target = str(d.get("address") or d.get("target") or "").strip()
    target_role = str(d.get("role") or d.get("target_role") or "auto").strip().lower()
    with server_state.lock:
        local_roles = dict(server_state.settings["roles"])
        adv_host = server_state.settings["network"]["advertise_host"]
        port = int(server_state.active_address.get("port") or server_state.settings["network"]["port"])
    local_addr = f"http://{adv_host}:{port}"
    try:
        link = server_state.radar_manager.connect_to_peer(
            target,
            target_role=target_role,
            local_address=local_addr,
            local_roles=local_roles,
            local_capabilities=server_workers.own_capabilities(),
        )
        return H().send({"link": link, "state": _radar_public_state()})
    except (ValueError, RuntimeError) as ex:
        return H().send({"error": str(ex)}, code=400)


def api_radar_outbound_poll(key):
    err = server_auth._require_api_token()
    if err:
        return err
    fixed_key = re.sub(r"^(https?):/([^/])", r"\1://\2", key)
    try:
        link = server_state.radar_manager.poll_outbound_link(fixed_key)
        return H().send({"link": link, "state": _radar_public_state()})
    except KeyError as ex:
        return H().send({"error": str(ex)}, code=404)
    except (ValueError, RuntimeError) as ex:
        return H().send({"error": str(ex)}, code=400)


def api_radar_peer_action(instance_id, action):
    err = server_auth._require_api_token()
    if err:
        return err
    actions = {
        "approve": server_state.radar_manager.approve_peer,
        "reject": server_state.radar_manager.reject_peer,
        "revoke": server_state.radar_manager.revoke_peer,
        "ban": server_state.radar_manager.ban_peer,
        "unban": server_state.radar_manager.unban_peer,
    }
    fn = actions.get(action)
    if fn is None:
        return H().send({"error": f"Unknown radar peer action: {action}"}, code=404)
    try:
        peer = fn(instance_id)
        return H().send({"peer": peer, "state": _radar_public_state()})
    except KeyError as ex:
        return H().send({"error": str(ex)}, code=404)
    except ValueError as ex:
        return H().send({"error": str(ex)}, code=400)


def api_connections_list():
    err = server_auth._require_api_token()
    if err:
        return err
    return H().send({
        "connections": server_workers.list_outbound_connections(),
        "state": _radar_public_state(),
        "federation": server_state.federation.status(),
    })


def api_connections_activate():
    err = server_auth._require_api_token()
    if err:
        return err
    d, perr = _parse_radar_json()
    if perr:
        return perr
    url = str(d.get("url") or d.get("address") or "").strip()
    role = d.get("role")
    try:
        conns = server_workers.activate_connection(url, role=role)
        return H().send({"connections": conns, "state": _radar_public_state(), "federation": server_state.federation.status()})
    except (ValueError, KeyError) as ex:
        return H().send({"error": str(ex)}, code=400)


def api_connections_switch_role():
    err = server_auth._require_api_token()
    if err:
        return err
    d, perr = _parse_radar_json()
    if perr:
        return perr
    url = str(d.get("url") or d.get("address") or "").strip()
    role = str(d.get("role") or "").strip().lower()
    try:
        conns = server_workers.switch_connection_role(url, role)
        return H().send({"connections": conns, "state": _radar_public_state(), "federation": server_state.federation.status()})
    except (ValueError, KeyError) as ex:
        return H().send({"error": str(ex)}, code=400)


def api_connections_disconnect():
    err = server_auth._require_api_token()
    if err:
        return err
    d, perr = _parse_radar_json()
    if perr:
        return perr
    url = str(d.get("url") or d.get("address") or "").strip()
    remove = bool(d.get("remove", False))
    try:
        conns = server_workers.disconnect_connection(url, remove=remove)
        return H().send({"connections": conns, "state": _radar_public_state(), "federation": server_state.federation.status()})
    except (ValueError, KeyError) as ex:
        return H().send({"error": str(ex)}, code=400)


def api_runs_list():
    err=server_auth._require_api_token()
    if err:return err
    import server_runs
    return H().send(server_runs.inventory())


def api_run_delete(run_id):
    err=server_auth._require_api_token()
    if err:return err
    import server_runs
    try:
        return H().send(server_runs.delete(run_id,request.args.get("revision")))
    except server_runs.RunInUse as ex:
        return H().send({"error":str(ex)},code=409)
    except (ValueError,OSError) as ex:
        return H().send({"error":str(ex)},code=400)


def api_run_metrics(run_id):
    err = server_auth._require_api_token()
    if err:
        return err
    if not server_state._run_exists(run_id):
        return H().send({"error": f"Unknown run: {run_id}"}, code=404)
    return H().send(server_training._run_metrics_payload(run_id))


def api_run_logs(run_id):
    err = server_auth._require_api_token()
    if err:
        return err
    if not server_state._run_exists(run_id):
        return H().send({"error": f"Unknown run: {run_id}"}, code=404)
    entries = server_state.read_run_logs(run_id)
    return H().send({"run_id": run_id, "events": entries, "entries": entries, "total": len(entries)})


def api_hardware_audit():
    err = server_auth._require_api_token()
    if err:
        return err
    import hardware
    report = hardware.audit_hardware(prefix=str(config.ROOT))
    report["runtime_selection"] = server_workers.own_capabilities(refresh=True)
    return H().send(report)


def api_wizard_state():
    err = server_auth._require_api_token()
    if err:
        return err
    import hardware
    with server_state.lock:
        cfg_snap = {
            "setup_completed": bool(server_state.settings.get("setup_completed", False)),
            "instance": dict(server_state.settings.get("instance", {})),
            "roles": dict(server_state.settings.get("roles", {})),
            "hardware": dict(server_state.settings.get("hardware", {})),
            "preset": server_state.settings["training"].get("preset", "default"),
            "firewall": dict(server_state.settings.get("firewall", {})),
            "agent": {
                "default_provider": server_state.settings.get("agent", {}).get("default_provider", ""),
                "autonomy_mode": server_state.settings.get("agent", {}).get("autonomy_mode", "ask"),
                "providers": [p.get("name") for p in server_state.settings.get("providers", [])],
            },
        }
    return H().send({
        **cfg_snap,
        "presets": config.presets_info(),
        "hardware_audit": hardware.audit_hardware(prefix=str(config.ROOT)),
    })


def api_wizard_complete():
    err = server_auth._require_api_token()
    if err:
        return err
    try:
        raw = request.get_data() or b"{}"
        d = json.loads(raw)
        if not isinstance(d, dict):
            raise ValueError("Wizard payload must be a JSON object")
        with server_state.lock:
            updated = copy.deepcopy(server_state.settings)
            if not d.get("skip"):
                # 1. Instance name
                if isinstance(d.get("instance_name"), str) and d["instance_name"].strip():
                    updated["instance"] = config.validate_instance(
                        {"name": d["instance_name"].strip()},
                        base=updated.get("instance"),
                    )
                # 2. Role
                if isinstance(d.get("roles"), dict):
                    r = d["roles"]
                    updated["roles"] = {
                        "coordinator": bool(r.get("coordinator", True)),
                        "worker": bool(r.get("worker", True)),
                        "broker": bool(r.get("broker", False)),
                        "worker_target": r.get("worker_target", "local") if r.get("worker_target") in ("local", "remote") else "local",
                    }
                elif isinstance(d.get("role"), str) and d["role"].strip():
                    role = d["role"].strip().lower()
                    if role == "coordinator":
                        updated["roles"] = {"coordinator": True, "worker": True, "broker": False, "worker_target": "local"}
                    elif role == "worker":
                        updated["roles"] = {"coordinator": False, "worker": True, "broker": False, "worker_target": "remote"}
                    elif role == "broker":
                        updated["roles"] = {"coordinator": False, "worker": False, "broker": True, "worker_target": "local"}
                    else:
                        raise ValueError("role must be one of: coordinator, worker, broker")
                # 3. Preset: the same explicit legacy preset path as the CLI.
                if isinstance(d.get("preset"), str) and d["preset"].strip():
                    try:
                        updated = server_training_config.prepare_preset_locked(updated, d["preset"].strip())
                    except server_training_config.ConfigBusy as ex:
                        return H().send({"error": str(ex)}, code=409)
                # 4. Hardware
                hw_patch = {}
                for k in ("device", "precision", "merge_device"):
                    if k in d and d[k] is not None:
                        hw_patch[k] = d[k]
                if hw_patch:
                    updated["hardware"] = config.validate_hardware(hw_patch, base=updated.get("hardware"))
                # 5. Firewall
                if isinstance(d.get("firewall"), dict):
                    updated["firewall"] = config.validate_firewall(d["firewall"], base=updated.get("firewall"))
                # 6. Optional Agent provider
                ag_in = d.get("agent")
                if isinstance(ag_in, dict) and not ag_in.get("skip"):
                    pname = str(ag_in.get("provider_name") or "").strip()
                    pmodel = str(ag_in.get("model") or "").strip()
                    ptype = str(ag_in.get("provider_type") or "openai_compatible").strip()
                    if pname and pmodel:
                        entry = {
                            "name": pname,
                            "type": ptype,
                            "base_url": str(ag_in.get("base_url") or "").strip(),
                            "model": pmodel,
                            "api_key_env": str(ag_in.get("api_key_env") or "").strip(),
                            "enabled": True,
                        }
                        if ag_in.get("auth_mode"):
                            entry["auth_mode"] = str(ag_in["auth_mode"]).strip()
                        updated = config.add_provider(updated, entry)
                        updated["agent"]["default_provider"] = pname
                    if ag_in.get("autonomy_mode") in config.AGENT_AUTONOMY_MODES:
                        updated["agent"]["autonomy_mode"] = ag_in["autonomy_mode"]

            updated["setup_completed"] = True
            server_training_config.commit_locked(updated)
            server_state.event("Wizard", "First-run setup skipped" if d.get("skip") else f"First-run setup completed (instance={server_state.settings['instance']['name']}, preset={server_state.settings['training']['preset']})")
            resp_payload = {
                "ok": True,
                "setup_completed": True,
                "instance": dict(server_state.settings["instance"]),
                "roles": dict(server_state.settings["roles"]),
                "hardware": dict(server_state.settings["hardware"]),
                "preset": server_state.settings["training"]["preset"],
                "firewall": dict(server_state.settings["firewall"]),
                "agent": dict(server_state.settings["agent"]),
            }
        if server_state.settings["roles"].get("coordinator") and server_state.settings["roles"].get("worker") and server_state.settings["roles"].get("worker_target") == "local":
            server_workers.ensure_local_worker_registered()
        return H().send(resp_payload)
    except (ValueError, KeyError, TypeError) as ex:
        return H().send({"error": str(ex)}, code=400)


def dispatch(unused=None):
    return H().handle_any()


def too_large(_):
    limit = request.max_content_length or 50_000_000
    size = request.content_length or limit + 1
    checkpoint = server_uploads.upload_kind(request.method, request.path) is not None
    err = server_uploads.too_large(request.path, size, limit, checkpoint=checkpoint)
    if checkpoint:
        return H().send(err.body(), code=413)
    return H().send({"error": "Request too large"}, code=413)



_ALLOWED_ASSETS = {
    "app.css": "text/css; charset=utf-8",
    "app.js": "application/javascript; charset=utf-8",
    "nodetorch.js": "application/javascript; charset=utf-8",
    "nodetorch.css": "text/css; charset=utf-8",
}


def serve_asset(name):
    content_type = _ALLOWED_ASSETS.get(name)
    if content_type is None:
        return server_auth.json_response({"error": "Not found"}, code=404)
    path = server_state.ROOT / "assets" / name
    if not path.is_file():
        return server_auth.json_response({"error": "Not found"}, code=404)
    return server_auth.json_response(path.read_bytes(), kind=content_type, code=200)



def api_jobs_list():
    err = server_auth._require_api_token()
    if err is not None:
        return err
    if request.method == "DELETE":
        if request.args.get("finished") != "yes":
            return H().send({"error":"Specify finished=yes to remove finished history"}, code=400)
        return H().send({"removed":job_events.remove_overview()})
    import server_jobs
    try:
        limit = int(request.args.get("limit", 25))
        before = int(request.args["before"]) if "before" in request.args else None
        if not 1 <= limit <= 100 or (before is not None and not 0 < before < 2**63):
            raise ValueError()
    except (ValueError, OverflowError):
        return H().send({"error":"Invalid job history page"}, code=400)
    return H().send(server_jobs.listing(limit, before))


def api_job_detail(event_id):
    err = server_auth._require_api_token()
    if err is not None:
        return err
    if request.method == "DELETE":
        try:
            return H().send({"removed":job_events.remove_overview(event_id)})
        except KeyError:
            return H().send({"error":"Unknown job execution"}, code=404)
        except ValueError as ex:
            return H().send({"error":str(ex)}, code=409)
    import server_jobs
    data = server_jobs.detail(event_id)
    return H().send(data) if data is not None else H().send({"error":"Unknown job execution"}, code=404)


def api_operator_patch():
    err = server_auth._require_api_token()
    if err is not None:
        return err
    try:
        body = request.get_json(force=True)
        with server_state.lock:
            return H().send(server_training_config.apply_operator_patch_locked(body))
    except server_training_config.ConfigBusy as ex:
        return H().send({"error": str(ex)}, code=409)
    except (ValueError, KeyError, TypeError) as ex:
        return H().send({"error": str(ex)}, code=400)


def api_training_preflight():
    err = server_auth._require_api_token()
    if err is not None:
        return err
    return H().send(server_training.training_preflight())


def api_stop_training():
    err = server_auth._require_api_token()
    if err is not None:
        return err
    if not server_state.settings["roles"]["coordinator"]:
        return H().send({"error": "This instance's coordinator role is disabled"}, code=409)
    d = request.get_json(silent=True) or {}
    if not isinstance(d, dict):
        return H().send({"error": "Expected a JSON object"}, code=400)
    try:
        return H().send(server_training.stop_training_jobs(d.get("node", "")))
    except ValueError as ex:
        return H().send({"error": str(ex)}, code=400)
    except RuntimeError as ex:
        return H().send({"error": str(ex)}, code=409)


def api_pipeline_state():
    err = server_auth._require_api_token()
    if err is not None:
        return err
    return H().send({"pipeline": server_training.pipeline_snapshot()})


def api_pipeline_start():
    err = server_auth._require_api_token()
    if err is not None:
        return err
    raw = request.get_data() or b"{}"
    try:
        body = json.loads(raw.decode("utf-8"))
    except Exception:
        return H().send({"error": "Invalid JSON body."}, code=400)
    if not isinstance(body, dict):
        return H().send({"error": "JSON body must be an object."}, code=400)
    try:
        res = server_training.start_pipeline(
            steps=body.get("steps"),
            new_run=bool(body.get("new_run", False)),
            resume=bool(body.get("resume", False)),
            resume_run_id=body.get("resume_run_id"),
            no_merge=bool(body.get("no_merge", False)),
            experts_only=bool(body.get("experts_only", False)),
        )
        return H().send(res)
    except ValueError as ex:
        return H().send({"error": str(ex)}, code=400)
    except RuntimeError as ex:
        return H().send({"error": str(ex)}, code=409)


def api_uploads_list():
    err = server_auth._require_api_token()
    if err:
        return err
    listing = server_training.list_managed_files()
    return H().send({"uploads": listing["uploads"], "active_ref": listing["active_ref"]})


def api_uploads_delete(upload_id):
    err = server_auth._require_api_token()
    if err:
        return err
    uid = upload_id[len("upload:"):] if upload_id.startswith("upload:") else upload_id
    if not server_training.valid_upload_id(uid):
        return H().send({"error": "Invalid upload id"}, code=400)
    from server_data import DatasetInUse
    try:
        with server_state.lock:
            force=request.args.get("force","false")
            if force not in ("true","false"):raise ValueError("force must be true or false")
            server_training.delete_upload(uid,force=force=="true")
    except DatasetInUse as ex:
        return H().send({"error": str(ex)}, code=409)
    except ValueError as ex:
        return H().send({"error": str(ex)}, code=404)
    server_state.event("Coordinator", f"Managed upload deleted: upload:{uid}")
    return H().send({"ok": True, "deleted": f"upload:{uid}"})


def register_routes(app):
    import server_arch
    import server_data
    import server_posttraining
    import server_model_import
    import server_nodetorch
    from tensornets import attention
    from tensornets.extensions import custom_nodes
    from tensornets.extensions import server as custom_node_server
    custom_nodes.refresh(server_state.ROOT)
    app.add_url_rule("/api/custom-nodes",endpoint="custom_nodes",methods=["GET","POST"],view_func=custom_node_server.api)
    app.add_url_rule("/api/attention",endpoint="operator_attention",methods=["GET","POST"],view_func=attention.api)
    app.add_url_rule("/api/operator/custom-node-approval",endpoint="custom_node_approval",methods=["POST"],view_func=custom_node_server.approval_api)
    from tensornets.network import server_board
    app.add_url_rule("/api/network/board",endpoint="network_board",methods=["GET","POST"],view_func=server_board.api)
    app.add_url_rule("/api/graph", endpoint="nodetorch_api", methods=["GET","POST"], view_func=server_nodetorch.api)
    app.add_url_rule("/api/inference/imports",endpoint="model_import_api",methods=["GET","POST"],view_func=server_model_import.api)
    app.add_url_rule("/api/inference/adapters",endpoint="adapter_api",methods=["GET","POST","DELETE"],view_func=server_model_import.adapter_api)
    app.add_url_rule('/api/posttraining',endpoint='posttraining_api',methods=['GET','POST'],view_func=server_posttraining.api)
    app.add_url_rule('/api/data/library', endpoint='dataset_library', methods=['GET','POST','DELETE'], view_func=server_data.api)
    app.add_url_rule('/api/arch',methods=['GET','POST'],view_func=server_arch.api)
    app.add_url_rule('/assets/<name>', methods=['GET'], view_func=serve_asset)
    app.add_url_rule('/pairing/info', methods=['GET'], view_func=panel_pairing)
    app.add_url_rule('/pairing/accept', methods=['POST'], view_func=panel_pairing)
    app.add_url_rule('/api/radar/knock', methods=['POST'], view_func=api_radar_knock)
    app.add_url_rule('/api/radar/knock/<knock_id>', methods=['GET'], view_func=api_radar_knock_poll)
    app.add_url_rule('/api/radar/state', methods=['GET'], view_func=api_radar_state)
    app.add_url_rule('/api/radar/firewall', methods=['POST'], view_func=api_radar_firewall)
    app.add_url_rule('/api/radar/connect', methods=['POST'], view_func=api_radar_connect)
    app.add_url_rule('/api/radar/outbound/<path:key>/poll', methods=['POST'], view_func=api_radar_outbound_poll)
    app.add_url_rule('/api/radar/peers/<instance_id>/<action>', methods=['POST'], view_func=api_radar_peer_action)
    app.add_url_rule('/api/connections', methods=['GET'], view_func=api_connections_list)
    app.add_url_rule('/api/connections/activate', methods=['POST'], view_func=api_connections_activate)
    app.add_url_rule('/api/connections/switch-role', methods=['POST'], view_func=api_connections_switch_role)
    app.add_url_rule('/api/connections/disconnect', methods=['POST'], view_func=api_connections_disconnect)
    app.add_url_rule('/api/jobs', methods=['GET','DELETE'], view_func=api_jobs_list)
    app.add_url_rule('/api/jobs/<event_id>', methods=['GET','DELETE'], view_func=api_job_detail)
    app.add_url_rule('/api/runs', methods=['GET'], view_func=api_runs_list)
    app.add_url_rule('/api/runs/<run_id>', methods=['DELETE'], view_func=api_run_delete)
    app.add_url_rule('/api/config/patch', methods=['POST'], view_func=api_operator_patch)
    app.add_url_rule('/api/training/preflight', methods=['GET'], view_func=api_training_preflight)
    app.add_url_rule('/api/training/stop', methods=['POST'], view_func=api_stop_training)
    app.add_url_rule('/api/pipeline', methods=['GET'], view_func=api_pipeline_state)
    app.add_url_rule('/api/pipeline', methods=['POST'], view_func=api_pipeline_start)
    app.add_url_rule('/api/runs/<run_id>/metrics', methods=['GET'], view_func=api_run_metrics)
    app.add_url_rule('/api/runs/<run_id>/logs', methods=['GET'], view_func=api_run_logs)
    app.add_url_rule('/api/hardware/audit', methods=['GET'], view_func=api_hardware_audit)
    app.add_url_rule('/api/wizard', methods=['GET'], view_func=api_wizard_state)
    app.add_url_rule('/api/wizard/complete', methods=['POST'], view_func=api_wizard_complete)
    app.add_url_rule('/api/uploads', methods=['GET'], view_func=api_uploads_list)
    app.add_url_rule('/api/uploads/<upload_id>', methods=['DELETE'], view_func=api_uploads_delete)
    app.add_url_rule('/', methods=['GET'], view_func=dispatch)
    app.add_url_rule('/api/<path:unused>', methods=['GET', 'POST', 'PUT'], view_func=dispatch)
    app.register_error_handler(413, too_large)

