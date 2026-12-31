"""One authenticated, atomic workspace contract for UI, CLI and agent."""
import json
from pathlib import Path

from flask import request
from corpus_builder import atomic_json
import nodetorch
import server_auth
import server_state as state


def path():
    return Path(state.ROOT) / ".tensornets" / "nodetorch.json"


def _read():
    p = path()
    if not p.exists():
        return False, nodetorch.empty()
    if p.stat().st_size > 4 * 1024**2:
        raise ValueError("Graph workspace exceeds storage limit")
    doc = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or set(doc) != {"enabled", "graph"} or type(doc["enabled"]) is not bool:
        raise ValueError("Invalid NodeTorch workspace")
    return doc["enabled"], nodetorch.validate(doc["graph"])[0]


def response(enabled, graph, *, view="full", node=None, definition=None):
    info = {"enabled": enabled, "revision": nodetorch.revision(graph), "schema": nodetorch.SCHEMA,
            "execution_supported": False, "name": graph["name"],
            "node_count": len(graph["nodes"]), "edge_count": len(graph["edges"]), "definition_count": len(graph["library"])}
    if view == "status":
        return info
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
        return {**info, "nodes": [{k: n[k] for k in ("id", "kind", "label", "x", "y")} for n in graph["nodes"]], "edges": graph["edges"], "definitions": [{k:d[k] for k in ("id","label","entrypoint")} for d in graph["library"]]}
    if view != "full":
        raise ValueError("Invalid graph view")
    return {**info, "graph": graph, "catalog": nodetorch.library_catalog(graph),
            "legacy_ports": {n["kind"]: nodetorch.LEGACY_CATALOG[n["kind"]] for n in graph["nodes"] if n["kind"] != "python"},
            "order": nodetorch.validate(graph)[1], "diagnostics": nodetorch.diagnostics(graph)}


def api():
    err = server_auth._require_api_token()
    if err:
        return err
    try:
        with state.lock:
            enabled, graph = _read()
            if request.method == "GET":
                return server_auth.json_response(response(enabled, graph, view=request.args.get("view", "full"), node=request.args.get("node"), definition=request.args.get("definition")))
            if request.content_length is not None and request.content_length > 3 * 1024**2:
                return server_auth.json_response({"error": "Graph request too large"}, code=413)
            d = request.get_json(force=True)
            if not isinstance(d, dict):
                raise ValueError("Graph request must be an object")
            if d.get("action") == "mode" and set(d) == {"action", "enabled"} and type(d["enabled"]) is bool:
                enabled = d["enabled"]
            elif d.get("action") == "generate" and set(d) == {"action", "definition"}:
                if not enabled:
                    return server_auth.json_response({"error": "Enable Graph Mode in Settings first"}, code=409)
                return server_auth.json_response({"definition": nodetorch.generate_definition(d["definition"])})
            elif d.get("action") == "validate" and set(d) == {"action", "graph"}:
                if not enabled:
                    return server_auth.json_response({"error": "Enable Graph Mode in Settings first"}, code=409)
                candidate, _ = nodetorch.validate(d["graph"])
                return server_auth.json_response(response(enabled, candidate))
            elif d.get("action") == "apply" and set(d) == {"action", "revision", "operations"}:
                if not enabled:
                    return server_auth.json_response({"error": "Enable Graph Mode in Settings first"}, code=409)
                if d["revision"] != nodetorch.revision(graph):
                    return server_auth.json_response({"error": "Workflow changed; reload the current revision before applying", "revision": nodetorch.revision(graph)}, code=409)
                graph, _ = nodetorch.apply(graph, d["operations"])
            else:
                raise ValueError("Invalid graph action")
            stored = {"enabled": enabled, "graph": graph}
            if len(json.dumps(stored, ensure_ascii=False, indent=2).encode()) > 4 * 1024**2:
                raise ValueError("Graph workspace exceeds storage limit")
            result = response(enabled, graph, view=request.args.get("view", "status"))
            atomic_json(path(), stored)
            return server_auth.json_response(result)
    except (ValueError, TypeError, KeyError, OSError, RecursionError, OverflowError) as ex:
        return server_auth.json_response({"error": str(ex)}, code=400)
