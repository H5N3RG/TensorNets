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


def _list(doc, *, previews=False):
    """Stable per-workflow CAS revisions; geometry only on the explicit gallery view."""
    rows=[]
    for wid,g in doc["workflows"].items():
        # A workflow saved under an older core contract may need normalization
        # (e.g. newly added default parameters). Use the same hash as open/delete.
        g=nodetorch.validate(g)[0]
        row={"id":wid,"name":g["name"],"node_count":len(g["nodes"]),
             "edge_count":len(g["edges"]),"revision":_revision(wid,g)}
        if previews:
            row["preview"]={
                "nodes":[{k:n[k] for k in ("id","kind","x","y","label") if k in n} for n in g["nodes"]],
                "edges":[{"from":e["from"]["node"],"to":e["to"]["node"]} for e in g["edges"]]}
        rows.append(row)
    return rows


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
            "workflow_id": wid, "workflows": _list(doc, previews=view=="workflows"),
            "execution_supported": True, "export_formats":["json","python"], "name": graph["name"],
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


def _delete(d, view):
    """Remove only a saved graph after explicit target revision confirmation."""
    if set(d)!={"action","id","revision","confirm"} or d.get("confirm") is not True:
        raise ValueError("Confirm workflow deletion with its ID and current revision")
    if not isinstance(d["id"],str) or not isinstance(d["revision"],str):
        raise ValueError("Invalid workflow ID or revision")
    wid=d["id"]
    # Run snapshots are taken under the same guard. A concurrently starting
    # run therefore either claims this workflow first or sees it removed.
    with server_graph_runtime.workflow_launch_guard(), state.lock:
        doc=_read()
        if not doc["enabled"]:
            return server_auth.json_response({"error":"Enable Graph Mode in Settings first"},code=409)
        if wid not in doc["workflows"]:
            raise ValueError("Unknown workflow ID")
        target=nodetorch.validate(doc["workflows"][wid])[0]
        rev=_revision(wid,target)
        if d["revision"]!=rev:
            return server_auth.json_response({"error":"Workflow changed; reload its current revision before deleting","revision":rev},code=409)
        if server_graph_runtime.workflow_running(wid):
            return server_auth.json_response({"error":"Wait for this workflow execution to finish before deleting it"},code=409)
        del doc["workflows"][wid]
        if doc["active"]==wid:
            if not doc["workflows"]:
                replacement="workflow-"+uuid.uuid4().hex
                doc["workflows"][replacement]=nodetorch.empty()
            doc["active"]=next(iter(doc["workflows"]))
        graph=nodetorch.validate(doc["workflows"][doc["active"]])[0]
        result=response(doc,graph,view=view)
        # Never touch graph-runs.json, training runs, checkpoints or datasets.
        atomic_json(path(),doc)
        return server_auth.json_response({**result,"deleted":wid})


def _workflow_attachment(graph, format):
    from workflow_export import bundle
    f,name,mime=bundle(graph,format)
    try:
        result=send_file(f,as_attachment=True,download_name=name,mimetype=mime,max_age=0)
        result.headers["Cache-Control"]="no-store"
        if getattr(f,"export_status",None):
            result.headers["X-Workflow-Export-Status"]=f.export_status
        return result
    except BaseException:
        f.close()
        raise


def _saved_export():
    wid=request.args.get("workflow")
    revision=request.args.get("revision")
    format=request.args.get("format")
    if not wid or not revision or not format:
        raise ValueError("Saved export requires the workflow ID, revision and export format")
    # Read a consistent snapshot of this exact saved workflow. Building the
    # attachment outside the lock cannot observe subsequent edits/deletion.
    with state.lock:
        doc=_read()
        if wid not in doc["workflows"]:raise ValueError("Unknown workflow ID")
        graph=nodetorch.validate(doc["workflows"][wid])[0]
        expected=_revision(wid,graph)
        if revision!=expected:
            return server_auth.json_response({"error":"Workflow changed; reload its current revision before exporting","revision":expected},code=409)
    return _workflow_attachment(graph,format)


def _edit_saved(d, view):
    """CAS-safe per-card rename or independent copy of a saved workflow."""
    if set(d)!={"action","id","revision","name"} or not isinstance(d["id"],str) or not isinstance(d["revision"],str):
        raise ValueError("Saved workflow rename/copy requires ID, revision and name")
    wid=d["id"]
    with state.lock:
        doc=_read()
        if not doc["enabled"]:
            return server_auth.json_response({"error":"Enable Graph Mode in Settings first"},code=409)
        if wid not in doc["workflows"]:
            raise ValueError("Unknown workflow ID")
        target=nodetorch.validate(doc["workflows"][wid])[0]
        rev=_revision(wid,target)
        if d["revision"]!=rev:
            return server_auth.json_response({"error":"Workflow changed; reload its current revision before modifying it","revision":rev},code=409)
        changed,_=nodetorch.apply(target,[{"op":"rename","name":d["name"]}])
        if d["action"]=="rename_workflow":
            doc["workflows"][wid]=changed
            extra={"renamed":wid}
        else:
            doc["active"]="workflow-"+uuid.uuid4().hex
            doc["workflows"][doc["active"]]=changed
            extra={"copied_from":wid}
        if len(json.dumps(doc,ensure_ascii=False,indent=2).encode())>MAX_WORKSPACE_BYTES:
            raise ValueError("Graph workspace exceeds storage limit")
        graph=nodetorch.validate(doc["workflows"][doc["active"]])[0]
        result=response(doc,graph,view=view)
        atomic_json(path(),doc)
        return server_auth.json_response({**result,**extra})


def api():
    err = server_auth._require_api_token()
    if err:
        return err
    try:
        if request.method=="GET" and request.args.get("view")=="export":
            return _saved_export()
        if request.method=="GET" and request.args.get("view") in ("run","download","history","node_metrics"):
            with state.lock:
                doc=_read();wid=request.args.get("workflow",doc["active"])
                known=wid in doc["workflows"]
            # Editable definitions and historical receipts have separate
            # lifecycles; deleted workflows remain inspectable by exact ID.
            view=request.args.get("view")
            event_id=request.args.get("event_id")
            if view=="history":
                try:
                    limit=int(request.args.get("limit",20));before=int(request.args["before"]) if "before" in request.args else None
                except (ValueError,TypeError):raise ValueError("Invalid graph history page")
                data=server_graph_runtime.history(wid,limit=limit,before=before)
                if not known and not data["runs"] and not server_graph_runtime.latest(wid):raise ValueError("Unknown workflow")
                return server_auth.json_response({**data,"active":server_graph_runtime.active_summary()})
            if view=="node_metrics":
                if not event_id or not request.args.get("node"):raise ValueError("Select an exact graph execution and node")
                return server_auth.json_response(server_graph_runtime.node_metrics(wid,event_id,request.args["node"]))
            if view=="run":
                receipt=server_graph_runtime.latest(wid,event_id)
                if receipt is None and (event_id or not known):raise ValueError("Unknown graph execution or workflow")
                return server_auth.json_response({"run":receipt,"active":server_graph_runtime.active_summary()})
            if not known and server_graph_runtime.latest(wid,event_id) is None:raise ValueError("Unknown workflow")
            ref=server_graph_runtime.output_for(wid,request.args.get("event_id"),request.args.get("node"),"download")
            if ref.get("kind")=="adapter":
                from graph_posttraining import inspect_adapter
                adapter_file=inspect_adapter(ref)
                return send_file(adapter_file,as_attachment=True,download_name=ref["run_id"]+"-lora.zip",mimetype="application/zip",max_age=0)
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
            if isinstance(d,dict) and d.get("action")=="export":
                if set(d)!={"action","graph","format"}:
                    raise ValueError("Draft export requires graph and export format")
                return _workflow_attachment(d["graph"],d["format"])
            if isinstance(d,dict) and d.get("action") in ("rename_workflow","copy_workflow"):
                return _edit_saved(d,request.args.get("view","status"))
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
            if isinstance(d,dict) and d.get("action")=="stop":
                if set(d)!={"action","workflow","event_id"}:raise ValueError("Stop requires an exact graph execution")
                return server_auth.json_response(server_graph_runtime.stop_execution(d["workflow"],d["event_id"]))
            if isinstance(d,dict) and d.get("action")=="delete":
                return _delete(d,request.args.get("view","status"))
            if isinstance(d,dict) and d.get("action") in ("preflight","run"):
                if set(d)-{"action","revision","graph"} or (d["action"]=="run" and "graph" in d):
                    raise ValueError("Run requires a saved workflow revision")
                # Serialize a run’s revision lookup with deletion and claim of
                # execution (the runtime also takes this re-entrant guard).
                with server_graph_runtime.workflow_launch_guard():
                    with state.lock:
                        doc=_read();wid=doc["active"];graph=nodetorch.validate(doc["workflows"][wid])[0]
                        rev=_revision(wid,graph)
                        if d["action"]=="preflight" and not doc["enabled"]:
                            return server_auth.json_response({"ready":False,"errors":[{"node":"","message":"Enable Graph Mode first"}]})
                        if not doc["enabled"] or (d["action"]=="run" and d.get("revision")!=rev) or ("revision" in d and d["revision"]!=rev):
                            return server_auth.json_response({"error":"Enable Graph Mode and reload the saved revision"},code=409)
                    if d["action"]=="run":
                        result=server_graph_runtime.start(graph,wid,rev)
                if d["action"]=="preflight":
                    result=server_graph_runtime.public_plan(server_graph_runtime.compile_graph(d.get("graph",graph)))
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
