"""Authenticated named workflow storage, shared by UI, CLI and agent."""
import hashlib
import json
import uuid
from pathlib import Path

from flask import request, send_file
from corpus_builder import atomic_json
import nodetorch
import nodetorch_ops
import server_graph_runtime
import server_auth
import server_state as state

MAX_WORKSPACE_BYTES = 64 * 1024**2


def path():
    return Path(state.ROOT) / ".tensornets" / "nodetorch.json"


def _read():
    p = path()
    if not p.exists():
        return {"enabled": False, "active": "default", "workflows": {"default": nodetorch.empty()}}
    if p.stat().st_size > MAX_WORKSPACE_BYTES:
        raise ValueError("Graph workspace exceeds storage limit")
    doc = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or type(doc.get("enabled")) is not bool:
        raise ValueError("Invalid graph workspace")
    if set(doc) == {"enabled", "graph"}:
        # Migrate the original singleton losslessly on the next write.
        doc = {"enabled": doc["enabled"], "active": "default", "workflows": {"default": nodetorch.validate(doc["graph"])[0]}}
    if set(doc) != {"enabled", "active", "workflows"} or not isinstance(doc["workflows"], dict) or doc["active"] not in doc["workflows"]:
        raise ValueError("Invalid named graph workspace")
    return doc


def _revision(workflow_id, graph):
    # Distinct workflows with identical code must never accept each other's CAS.
    return hashlib.sha256((workflow_id + ":" + nodetorch.revision(graph)).encode()).hexdigest()


def _list(doc):
    return [{"id": wid, "name": g["name"], "node_count": len(g["nodes"]), "edge_count": len(g["edges"])}
            for wid, g in doc["workflows"].items()]


def _legacy(graph):
    result = {}
    for n in graph["nodes"]:
        if n["kind"] in nodetorch.LEGACY_CATALOG and n["kind"] != "python":
            result[n["kind"]] = nodetorch.LEGACY_CATALOG[n["kind"]]
        elif n["kind"] == "subgraph":
            result.update(_legacy(n["graph"]))
    return result


def response(doc, graph, *, view="full", node=None, definition=None, core_operation=None):
    wid = doc["active"]
    info = {"enabled": doc["enabled"], "revision": _revision(wid, graph), "schema": nodetorch.SCHEMA,
            "workflow_id": wid, "workflows": _list(doc),
            "execution_supported": True, "name": graph["name"],
            "node_count": len(graph["nodes"]), "edge_count": len(graph["edges"]), "definition_count": len(graph["library"])}
    if view in ("status", "workflows"):
        return info
    if core_operation is not None:
        spec=nodetorch_ops.catalog().get(core_operation)
        if spec is None:raise ValueError("Unknown native operation")
        return {**info,"operation":core_operation,"contract":spec}
    if definition is not None:
        d=nodetorch.library_catalog(graph).get(definition)
        if d is None:raise ValueError("Unknown definition ID")
        return {**info,"definition":d}
    if node is not None:
        selected = next((n for n in graph["nodes"] if n["id"] == node), None)
        if selected is None:
            raise ValueError("Unknown node ID")
        inputs, outputs = nodetorch.ports(selected)
        return {**info, "node": selected, "ports": {"inputs": inputs, "outputs": outputs},
                "edges": [e for e in graph["edges"] if node in (e["from"]["node"], e["to"]["node"])]}
    if view == "summary":
        return {**info, "nodes": [{k: n[k] for k in ("id", "kind", "label", "x", "y", "operation") if k in n} for n in graph["nodes"]], "edges": graph["edges"], "definitions": [{k:d[k] for k in ("id","label","entrypoint")} for d in graph["library"]],
                "core_operations":list(nodetorch_ops.CORE)}
    if view != "full":
        raise ValueError("Invalid graph view")
    return {**info, "graph": graph, "catalog": nodetorch.library_catalog(graph),"core_catalog":nodetorch_ops.catalog(),
            "legacy_ports": _legacy(graph), "order": nodetorch.validate(graph)[1], "diagnostics": nodetorch.diagnostics(graph)}


def api():
    err = server_auth._require_api_token()
    if err:
        return err
    try:
        if request.method=="GET" and request.args.get("view") in ("run","download"):
            with state.lock:
                doc=_read();wid=request.args.get("workflow",doc["active"])
                if wid not in doc["workflows"]:raise ValueError("Unknown workflow")
            if request.args.get("view")=="run":
                return server_auth.json_response({"run":server_graph_runtime.latest(wid)})
            ref=server_graph_runtime.output_for(wid,request.args.get("event_id"),request.args.get("node"),"download")
            from server_graph_artifacts import bundle
            package,size=bundle(ref)
            try:
                result=send_file(package,as_attachment=True,download_name=ref["run_id"]+"-model.zip",
                                 mimetype="application/zip",max_age=0)
                result.content_length=size
                return result
            except BaseException:
                package.close();raise
        if request.method=="POST":
            if request.content_length is not None and request.content_length > 5 * 1024**2:
                return server_auth.json_response({"error":"Graph request too large"},code=413)
            d=request.get_json(force=True)
            if isinstance(d,dict) and d.get("action")=="playground":
                if set(d)!={"action","workflow","event_id","node","params"} or not isinstance(d["params"],dict):
                    raise ValueError("Playground requires a completed graph node and sampling parameters")
                with state.lock:
                    doc=_read()
                    if not doc["enabled"] or d["workflow"] not in doc["workflows"]:raise ValueError("Enable Graph Mode and select a workflow")
                from server_graph_artifacts import generate
                ref=server_graph_runtime.output_for(d["workflow"],d["event_id"],d["node"],"input_artifact")
                defaults=nodetorch_ops.CORE["tns-inference"]["params"]
                if set(d["params"])-set(defaults):raise ValueError("Unknown playground parameter")
                return server_auth.json_response(generate(ref,{**defaults,**d["params"]}))
            if isinstance(d,dict) and d.get("action") in ("preflight","run"):
                if set(d)-{"action","revision","graph"} or (d["action"]=="run" and "graph" in d):
                    raise ValueError("Run requires a saved workflow revision")
                with state.lock:
                    doc=_read();wid=doc["active"];graph=nodetorch.validate(doc["workflows"][wid])[0]
                    rev=_revision(wid,graph)
                    if d["action"]=="preflight" and not doc["enabled"]:
                        return server_auth.json_response({"ready":False,"errors":[{"node":"","message":"Enable Graph Mode first"}]})
                    if not doc["enabled"] or (d["action"]=="run" and d.get("revision")!=rev) or ("revision" in d and d["revision"]!=rev):
                        return server_auth.json_response({"error":"Enable Graph Mode and reload the saved revision"},code=409)
                if d["action"]=="preflight":
                    result=server_graph_runtime.public_plan(server_graph_runtime.compile_graph(d.get("graph",graph)))
                else:result=server_graph_runtime.start(graph,wid,rev)
                if not result["ready"] and d["action"]=="run":
                    return server_auth.json_response({**result,"error":"Graph blocked: "+"; ".join(x["message"] for x in result["errors"])},code=409)
                return server_auth.json_response(result)
        with state.lock:
            doc = _read()
            graph = nodetorch.validate(doc["workflows"][doc["active"]])[0]
            if request.method == "GET":
                return server_auth.json_response(response(doc, graph, view=request.args.get("view", "full"), node=request.args.get("node"), definition=request.args.get("definition"),core_operation=request.args.get("core")))
            if request.content_length is not None and request.content_length > 5 * 1024**2:
                return server_auth.json_response({"error": "Graph request too large"}, code=413)
            d = request.get_json(force=True)
            if not isinstance(d, dict):
                raise ValueError("Graph request must be an object")
            action = d.get("action")
            if action == "mode" and set(d) == {"action", "enabled"} and type(d["enabled"]) is bool:
                doc["enabled"] = d["enabled"]
            elif not doc["enabled"]:
                return server_auth.json_response({"error": "Enable Graph Mode in Settings first"}, code=409)
            elif action == "generate" and set(d) == {"action", "definition"}:
                return server_auth.json_response({"definition": nodetorch.generate_definition(d["definition"])})
            elif action == "validate" and set(d) == {"action", "graph"}:
                candidate, _ = nodetorch.validate(d["graph"])
                return server_auth.json_response(response(doc, candidate))
            elif action == "transform" and set(d) == {"action", "graph", "operations"}:
                candidate, _ = nodetorch.apply(nodetorch.validate(d["graph"])[0], d["operations"])
                return server_auth.json_response(response(doc, candidate))
            elif action == "apply" and set(d) == {"action", "revision", "operations"}:
                expected = _revision(doc["active"], graph)
                if d["revision"] != expected:
                    return server_auth.json_response({"error": "Workflow changed; reload the current revision before applying", "revision": expected}, code=409)
                graph, _ = nodetorch.apply(graph, d["operations"])
            elif action == "new" and set(d) == {"action", "name"}:
                graph = nodetorch.empty()
                graph["name"] = nodetorch.short_text(d["name"], "workflow name", 120)
                doc["active"] = "workflow-" + uuid.uuid4().hex
            elif action == "save_as" and {"action", "name"} <= set(d) <= {"action", "name", "graph"}:
                graph = nodetorch.validate(d.get("graph", graph))[0]
                graph["name"] = nodetorch.short_text(d["name"], "workflow name", 120)
                doc["active"] = "workflow-" + uuid.uuid4().hex
            elif action == "open" and set(d) == {"action", "id"}:
                if not isinstance(d["id"], str) or d["id"] not in doc["workflows"]:
                    raise ValueError("Unknown workflow ID")
                doc["active"] = d["id"]
                graph = nodetorch.validate(doc["workflows"][d["id"]])[0]
            else:
                raise ValueError("Invalid graph action")
            doc["workflows"][doc["active"]] = graph
            if len(json.dumps(doc, ensure_ascii=False, indent=2).encode()) > MAX_WORKSPACE_BYTES:
                raise ValueError("Graph workspace exceeds storage limit")
            result = response(doc, graph, view=request.args.get("view", "status"))
            atomic_json(path(), doc)
            return server_auth.json_response(result)
    except (ValueError, TypeError, KeyError, OSError, RuntimeError, RecursionError, OverflowError) as ex:
        return server_auth.json_response({"error": str(ex)}, code=400)
