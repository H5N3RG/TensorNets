"""Node workflow IR: declarative, editable and typed. No custom Python execution.

The same graph document is consumed by the canvas and the agent. Nodes describe
pipeline-level operations rather than individual tensors. Native operations compile into a validated worker pipeline; saving alone does not train.
"""
import ast
import copy
import hashlib
import json
import math
import re
from nodetorch_ops import CORE

SCHEMA = 1
MAX_BYTES = 2 * 1024**2
MAX_NODES = 200
MAX_EDGES = 500
MAX_SUBGRAPH_DEPTH = 4
BOUNDARIES = ("boundary_in", "boundary_out")
IDENT = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}\Z")
PORT = re.compile(r"[A-Za-z][A-Za-z0-9_.-]{0,63}\Z")

LEGACY_CATALOG = {  # Decode existing v0 documents only; never offered as a node library.
    "dataset": {"label": "Dataset", "category": "Data", "inputs": {}, "outputs": {"data": "dataset"},
                "params": {"ref": ""}},
    "tokenizer": {"label": "Tokenizer / preparation", "category": "Data", "inputs": {"data": "dataset"},
                  "outputs": {"tokens": "token_dataset", "tokenizer": "tokenizer"},
                  "params": {"type": "bpe", "vocab_size": 8192, "sequence_length": 256}},
    "model": {"label": "Model architecture", "category": "Model", "inputs": {"tokenizer": "tokenizer"},
              "outputs": {"model": "model"}, "params": {"architecture": "qwen3", "config": {}}},
    "base_model": {"label": "Saved / imported model", "category": "Model", "inputs": {},
                   "outputs": {"model": "model", "tokenizer": "tokenizer"}, "params": {"ref": ""}},
    "trainer": {"label": "Training", "category": "Training", "inputs": {"model": "model", "tokens": "token_dataset"},
                "outputs": {"model": "model", "metrics": "metrics"},
                "params": {"objective": "pretraining", "update": "full", "steps": 100, "lr": 0.0003}},
    "evaluation": {"label": "Evaluation", "category": "Training", "inputs": {"model": "model", "tokens": "token_dataset"},
                   "outputs": {"model": "model", "metrics": "metrics"}, "params": {}},
    "export": {"label": "Export", "category": "Output", "inputs": {"model": "model", "tokenizer": "tokenizer"},
               "outputs": {"artifact": "artifact"}, "params": {"format": "safetensors"}},
    "python": {"label": "Python operation", "category": "Custom", "inputs": {"input": "any"},
               "outputs": {"output": "any"}, "params": {}, "code": "# Custom PyTorch / Transformers operation\n"},
}


def empty():
    return {"schema": SCHEMA, "name": "Untitled workflow", "nodes": [], "edges": [], "library": []}


def canonical(value):
    # Bound nesting independently from byte length; keep parser and storage
    # behavior predictable for arbitrary user/agent JSON parameters.
    stack = [(value, 0)]
    while stack:
        item, depth = stack.pop()
        if depth > 48:
            raise ValueError("Workflow JSON nesting exceeds 48 levels")
        if isinstance(item, dict):
            if any(not isinstance(k, str) for k in item):
                raise ValueError("JSON object keys must be strings")
            stack.extend((v, depth + 1) for v in item.values())
        elif isinstance(item, list):
            stack.extend((v, depth + 1) for v in item)
    try:
        raw = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    except (ValueError, TypeError, RecursionError, UnicodeError) as ex:
        raise ValueError("Invalid JSON document") from ex
    if len(raw) > MAX_BYTES:
        raise ValueError("Workflow exceeds the experimental 2 MiB document limit")
    return raw


def revision(graph):
    return hashlib.sha256(canonical(graph)).hexdigest()


def identifier(value, label="identifier", pattern=IDENT):
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise ValueError("Invalid " + label)
    return value


def short_text(value, label, maxlen):
    if not isinstance(value, str) or not value.strip() or len(value) > maxlen:
        raise ValueError("Invalid " + label)
    return value


def port_map(value):
    if not isinstance(value, dict) or len(value) > 24:
        raise ValueError("Ports must be an object with at most 24 entries")
    return {identifier(k, "port name", PORT): identifier(v, "port type", PORT) for k, v in value.items()}


def _annotation(expr):
    if expr is None:
        return "any"
    text = expr.value if isinstance(expr, ast.Constant) and isinstance(expr.value, str) else ast.unparse(expr)
    return text if PORT.fullmatch(text) else "any"


def generate_definition(spec):
    """Derive a reusable node from arbitrary Python function source, statically.

    Annotation names are port types; literal defaults are configurable parameters.
    Explicit input/output maps support richer pipelines whose signatures alone do
    not expose their data contract. No import, eval, or function call occurs.
    """
    if not isinstance(spec, dict) or set(spec) - {"id", "code", "entrypoint", "label", "category", "inputs", "outputs", "params"}:
        raise ValueError("Invalid generated node definition")
    did = identifier(spec.get("id"), "definition ID")
    code = spec.get("code")
    if not isinstance(code, str) or not code.strip() or len(code) > 256_000 or "\x00" in code:
        raise ValueError("Definition requires Python source")
    try:
        tree = ast.parse(code)
    except (SyntaxError, RecursionError, ValueError) as ex:
        raise ValueError("Python syntax: " + str(ex)[:200]) from ex
    funcs = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    entry = spec.get("entrypoint") or (funcs[0].name if len(funcs) == 1 else None)
    if not isinstance(entry, str) or not entry.isidentifier():
        raise ValueError("Select an entrypoint when source contains multiple functions")
    matches = [f for f in funcs if f.name == entry]
    if len(matches) != 1:
        raise ValueError("Entrypoint must identify one top-level function")
    fn = matches[0]
    positional = fn.args.posonlyargs + fn.args.args
    defaults = [None] * (len(positional) - len(fn.args.defaults)) + fn.args.defaults
    inputs, params = {}, {}
    for arg, default in list(zip(positional, defaults)) + list(zip(fn.args.kwonlyargs, fn.args.kw_defaults)):
        if default is None:
            inputs[arg.arg] = _annotation(arg.annotation)
        else:
            try:
                value = ast.literal_eval(default)
                canonical(value)
                # Round-trip to JSON so tuples and other Python representations
                # cannot leak into the graph IR.
                params[arg.arg] = json.loads(json.dumps(value, allow_nan=False))
            except (ValueError, TypeError, SyntaxError, RecursionError):
                inputs[arg.arg] = _annotation(arg.annotation)
    for arg in (fn.args.vararg, fn.args.kwarg):
        if arg is not None:
            inputs[arg.arg] = _annotation(arg.annotation)
    outputs = {} if isinstance(fn.returns, ast.Constant) and fn.returns.value is None else {"result": _annotation(fn.returns)}
    params = spec.get("params", params)
    if not isinstance(params, dict):
        raise ValueError("Definition parameters must be an object")
    result = {"id": did, "entrypoint": entry, "label": short_text(spec.get("label") or entry.replace("_", " ").title(), "definition label", 120),
              "category": short_text(spec.get("category") or "Generated", "definition category", 80),
              "inputs": port_map(spec.get("inputs", inputs)), "outputs": port_map(spec.get("outputs", outputs)),
              "params": params, "code": code}
    canonical(result)
    return result


def library_catalog(graph):
    return {d["id"]: d for d in graph["library"]}


def instantiate(definition, node_id, x=40, y=40):
    return _node({"id": node_id, "kind": "python", "label": definition["label"], "x": x, "y": y,
                  "params": copy.deepcopy(definition["params"]), "inputs": copy.deepcopy(definition["inputs"]),
                  "outputs": copy.deepcopy(definition["outputs"]), "code": definition["code"],
                  "definition_id": definition["id"], "entrypoint": definition["entrypoint"]})


def ports(node):
    if node["kind"] == "core":
        spec=CORE[node["operation"]]
        return spec["inputs"],spec["outputs"]
    if node["kind"] == "python":
        return node["inputs"], node["outputs"]
    if node["kind"] == "boundary_in":
        return {}, node["ports"]
    if node["kind"] == "boundary_out":
        return node["ports"], {}
    if node["kind"] == "subgraph":
        child = node["graph"]["nodes"]
        return (next(n["ports"] for n in child if n["kind"] == "boundary_in"),
                next(n["ports"] for n in child if n["kind"] == "boundary_out"))
    spec = LEGACY_CATALOG[node["kind"]]
    return spec["inputs"], spec["outputs"]


def optional_inputs(node):
    """Derive optional ports from the operation contract, also across groups."""
    if node["kind"]=="core":
        return set(CORE[node["operation"]].get("optional_inputs",[]))
    if node["kind"]=="subgraph":
        child=node["graph"]
        nodes={n["id"]:n for n in child["nodes"]}
        boundary=next(n for n in nodes.values() if n["kind"]=="boundary_in")
        optional=set()
        for port in boundary["ports"]:
            targets=[e["to"] for e in child["edges"] if e["from"]=={"node":boundary["id"],"port":port}]
            if targets and all(t["port"] in optional_inputs(nodes[t["node"]]) for t in targets):
                optional.add(port)
        return optional
    return set()


def _node(raw, depth=0):
    if not isinstance(raw, dict):
        raise ValueError("Node must be an object")
    kind = raw.get("kind")
    if not isinstance(kind, str) or kind not in (*LEGACY_CATALOG, "core", "subgraph", *BOUNDARIES):
        raise ValueError("Unknown node kind")
    keys = {"id", "kind", "label", "x", "y", "params"}
    if kind == "python":
        keys |= {"inputs", "outputs", "code", "definition_id", "entrypoint"}
    elif kind == "core":
        keys.add("operation")
    elif kind == "subgraph":
        keys.add("graph")
    elif kind in BOUNDARIES:
        keys.add("ports")
        if depth == 0:
            raise ValueError("Interface nodes belong inside a subgraph")
    if set(raw) - keys:
        raise ValueError("Unknown node fields")
    spec = LEGACY_CATALOG.get(kind, {"label": {"subgraph": "Subgraph", "boundary_in": "Inputs", "boundary_out": "Outputs"}.get(kind), "params": {}})
    if kind=="core":
        operation=raw.get("operation")
        if not isinstance(operation,str) or operation not in CORE:raise ValueError("Unknown core operation")
        spec=CORE[operation]
    n = {"id": identifier(raw.get("id"), "node ID"), "kind": kind,
         "label": short_text(raw.get("label", spec["label"]), "node label", 120)}
    for k in ("x", "y"):
        v = raw.get(k, 40)
        if type(v) not in (int, float) or not -100_000 <= v <= 100_000 or not math.isfinite(v):
            raise ValueError("Invalid node position")
        n[k] = round(v, 2)
    params = raw.get("params", copy.deepcopy(spec["params"]))
    if not isinstance(params, dict):
        raise ValueError("Node parameters must be a JSON object")
    n["params"] = params
    if kind == "python":
        n["inputs"] = port_map(raw.get("inputs", spec["inputs"]))
        n["outputs"] = port_map(raw.get("outputs", spec["outputs"]))
        code = raw.get("code", spec["code"])
        if not isinstance(code, str) or len(code) > 256_000 or "\x00" in code:
            raise ValueError("Invalid Python source (maximum 256k characters)")
        n["code"] = code
        if "definition_id" in raw:
            n["definition_id"] = identifier(raw["definition_id"], "definition ID")
        if "entrypoint" in raw:
            if not isinstance(raw["entrypoint"], str) or not raw["entrypoint"].isidentifier():
                raise ValueError("Invalid Python entrypoint")
            n["entrypoint"] = raw["entrypoint"]
    elif kind == "core":
        if operation=="tns-export" and n["label"]=="Model output":n["label"]=spec["label"]
        n["operation"]=operation
        if set(params)-set(spec["params"]):raise ValueError("Unknown core operation parameter")
        n["params"]={**copy.deepcopy(spec["params"]),**params}
    elif kind == "subgraph":
        n["graph"], _ = validate(raw.get("graph"), depth=depth+1)
    elif kind in BOUNDARIES:
        n["ports"] = port_map(raw.get("ports"))
    return n


def _edge(raw):
    if not isinstance(raw, dict) or set(raw) != {"id", "from", "to"}:
        raise ValueError("Invalid edge")
    e = {"id": identifier(raw["id"], "edge ID")}
    for name in ("from", "to"):
        ep = raw[name]
        if not isinstance(ep, dict) or set(ep) != {"node", "port"}:
            raise ValueError("Invalid edge endpoint")
        e[name] = {"node": identifier(ep["node"]), "port": identifier(ep["port"], "port name", PORT)}
    return e


def validate(raw, *, depth=0):
    if depth > MAX_SUBGRAPH_DEPTH:
        raise ValueError("Subgraphs may be nested at most four levels")
    canonical(raw)
    if not isinstance(raw, dict) or set(raw) not in ({"schema", "name", "nodes", "edges"}, {"schema", "name", "nodes", "edges", "library"}) or type(raw.get("schema")) is not int or raw["schema"] != SCHEMA:
        raise ValueError("Unsupported workflow schema")
    name = short_text(raw["name"], "workflow name", 120)
    definitions = raw.get("library", [])
    if not isinstance(definitions, list) or len(definitions) > MAX_NODES:
        raise ValueError("Invalid generated definition library")
    library = [generate_definition(d) for d in definitions]
    if len({d["id"] for d in library}) != len(library):
        raise ValueError("Duplicate definition ID")
    if not isinstance(raw["nodes"], list) or len(raw["nodes"]) > MAX_NODES:
        raise ValueError("Invalid node list")
    if not isinstance(raw["edges"], list) or len(raw["edges"]) > MAX_EDGES:
        raise ValueError("Invalid edge list")
    ordered = [_node(n, depth) for n in raw["nodes"]]
    if depth and any(sum(n["kind"] == k for n in ordered) != 1 for k in BOUNDARIES):
        raise ValueError("A subgraph requires exactly one input and one output interface")
    nodes = {n["id"]: n for n in ordered}
    if len(nodes) != len(ordered):
        raise ValueError("Duplicate node ID")
    occupied, edge_ids, edges = set(), set(), []
    outgoing = {n: [] for n in nodes}
    indegree = {n: 0 for n in nodes}
    for raw_edge in raw["edges"]:
        edge = _edge(raw_edge)
        eid = edge["id"]
        if eid in edge_ids:
            raise ValueError("Duplicate edge ID")
        edge_ids.add(eid)
        endpoints = []
        for field in ("from", "to"):
            ep = edge[field]
            nid, port = ep["node"], ep["port"]
            if nid not in nodes:
                raise ValueError("Edge references unknown node")
            endpoints.append((nid, port))
        (a, ap), (b, bp) = endpoints
        at, bt = ports(nodes[a])[1].get(ap), ports(nodes[b])[0].get(bp)
        if at is None or bt is None:
            raise ValueError("Edge references unknown output or input")
        if at != bt and "any" not in (at, bt):
            raise ValueError(f"Incompatible port types: {at} -> {bt}")
        if (b, bp) in occupied:
            raise ValueError("An input may have only one incoming edge")
        occupied.add((b, bp))
        outgoing[a].append(b)
        indegree[b] += 1
        edges.append({"id": eid, "from": {"node": a, "port": ap}, "to": {"node": b, "port": bp}})
    ready = [n for n, degree in indegree.items() if not degree]
    topological = []
    while ready:
        a = ready.pop(0)
        topological.append(a)
        for b in outgoing[a]:
            indegree[b] -= 1
            if indegree[b] == 0:
                ready.append(b)
    if len(topological) != len(nodes):
        raise ValueError("Workflow must be acyclic; package loops inside an operation")
    graph = {"schema": SCHEMA, "name": name, "nodes": ordered, "edges": edges, "library": library}
    canonical(graph)
    return graph, topological


def diagnostics(graph):
    """Drafts may have missing inputs or incomplete Python; report, never run."""
    connected = {(e["to"]["node"], e["to"]["port"]) for e in graph["edges"]}
    issues = []
    for node in graph["nodes"]:
        for port in ports(node)[0]:
            if (node["id"], port) not in connected and port not in optional_inputs(node):
                issues.append({"node": node["id"], "message": f"Input {port} is not connected"})
        if node["kind"] == "subgraph":
            for issue in diagnostics(node["graph"]):
                issues.append({"node": node["id"], "message": f'{node["label"]} / {issue["node"]}: {issue["message"]}'})
        if node["kind"] == "python":
            try:
                ast.parse(node["code"], mode="exec")
            except (SyntaxError, ValueError, RecursionError) as ex:
                issues.append({"node": node["id"], "message": "Python syntax: " + str(ex)[:200]})
    return issues


def _unique(base, used):
    candidate, i = base[:58], 1
    while candidate in used:
        i += 1
        candidate = f"{base[:58]}-{i}"
    used.add(candidate)
    return candidate


def group_nodes(graph, ids, group_id, label):
    """Collapse a selection without dropping code, edges or external ports.

    All unconnected/externally fed inputs and externally consumed/sink outputs
    become ports of the subgraph; internal boundary nodes carry those ports.
    The final DAG check rejects non-convex groups that would introduce a cycle.
    """
    group_id = identifier(group_id, "subgraph ID")
    label = short_text(label, "subgraph label", 120)
    if not isinstance(ids, list) or not ids or any(not isinstance(i, str) for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("Select distinct nodes to group")
    nodes = {n["id"]: n for n in graph["nodes"]}
    chosen = set(ids)
    if group_id in nodes or not chosen <= nodes.keys() or any(nodes[i]["kind"] in BOUNDARIES for i in chosen):
        raise ValueError("Invalid subgraph selection or duplicate ID")
    inside = [n for n in graph["nodes"] if n["id"] in chosen]
    left = min(n["x"] for n in inside)
    top = min(n["y"] for n in inside)
    right = max(n["x"] for n in inside)
    used_nodes = set(nodes)
    input_id = _unique("group-input", used_nodes)
    output_id = _unique("group-output", used_nodes)
    used_edges = {e["id"] for e in graph["edges"]}
    inner_edges, outer_edges = [], []
    incoming, outgoing = {}, {}
    for e in graph["edges"]:
        a, b = e["from"], e["to"]
        ak, bk = (a["node"], a["port"]), (b["node"], b["port"])
        if a["node"] in chosen and b["node"] in chosen:
            inner_edges.append(e)
        if b["node"] in chosen: incoming[bk] = a["node"] in chosen
        if a["node"] in chosen: outgoing.setdefault(ak, []).append(b["node"] in chosen)
    input_names, output_names = {}, {}
    ins, outs = {}, {}
    used_in, used_out = set(), set()
    for n in inside:
        nid = n["id"]
        for port, typ in ports(n)[0].items():
            if not incoming.get((nid, port), False):
                name = _unique(port, used_in);ins[name] = typ;input_names[nid, port] = name
                inner_edges.append({"id": _unique("input-edge", used_edges), "from": {"node": input_id, "port": name}, "to": {"node": nid, "port": port}})
        for port, typ in ports(n)[1].items():
            targets = outgoing.get((nid, port), [])
            if not targets or not all(targets):
                name = _unique(port, used_out);outs[name] = typ;output_names[nid, port] = name
                inner_edges.append({"id": _unique("output-edge", used_edges), "from": {"node": nid, "port": port}, "to": {"node": output_id, "port": name}})
    for e in graph["edges"]:
        a, b = e["from"], e["to"]
        ain, bin = a["node"] in chosen, b["node"] in chosen
        if ain and bin: continue
        if ain: a = {"node": group_id, "port": output_names[a["node"], a["port"]]}
        if bin: b = {"node": group_id, "port": input_names[b["node"], b["port"]]}
        outer_edges.append({"id": e["id"], "from": a, "to": b})
    # Retain exact coordinates, including when a group is expanded later.
    boundary = [{"id": input_id, "kind": "boundary_in", "label": "Inputs", "x": max(-100000, left-270), "y": top, "ports": ins},
                {"id": output_id, "kind": "boundary_out", "label": "Outputs", "x": min(100000, right+270), "y": top, "ports": outs}]
    child = {"schema": SCHEMA, "name": label, "nodes": boundary[:1]+inside+boundary[1:], "edges": inner_edges, "library": []}
    graph["nodes"] = [n for n in graph["nodes"] if n["id"] not in chosen] + [{"id": group_id, "kind": "subgraph", "label": label, "x": left, "y": top, "graph": child}]
    graph["edges"] = outer_edges


def apply(graph, operations, *, depth=0, inherited=None):
    if not isinstance(operations, list) or not 1 <= len(operations) <= MAX_NODES + MAX_EDGES:
        raise ValueError("Expected a nonempty list of graph operations")
    canonical(operations)
    graph = copy.deepcopy(graph)
    for op in operations:
        if not isinstance(op, dict):
            raise ValueError("Invalid graph operation")
        kind = op.get("op")
        if kind == "replace" and set(op) == {"op", "graph"}:
            graph, _ = validate(op["graph"], depth=depth)
        elif kind == "group" and set(op) == {"op", "ids", "id", "label"}:
            group_nodes(graph, op["ids"], op["id"], op["label"])
            graph, _ = validate(graph, depth=depth)
        elif kind == "edit_subgraph" and set(op) == {"op", "id", "operations"}:
            target = next((n for n in graph["nodes"] if n["id"] == op["id"] and n["kind"] == "subgraph"), None)
            if target is None:
                raise ValueError("Unknown subgraph ID")
            if depth >= MAX_SUBGRAPH_DEPTH:
                raise ValueError("Subgraph nesting limit")
            target["graph"], _ = apply(target["graph"], op["operations"], depth=depth+1,
                                      inherited={**(inherited or {}), **library_catalog(graph)})
        elif kind == "rename" and set(op) == {"op", "name"}:
            graph["name"] = short_text(op["name"], "workflow name", 120)
        elif kind == "define_python" and set(op) == {"op", "definition"}:
            d = generate_definition(op["definition"])
            graph["library"] = [old for old in graph.get("library", []) if old["id"] != d["id"]] + [d]
        elif kind == "remove_definition" and set(op) == {"op", "id"}:
            did = identifier(op["id"])
            if not any(d["id"] == did for d in graph.get("library", [])):
                raise ValueError("Unknown definition ID")
            # Existing instances retain pinned code, ports and parameters.
            graph["library"] = [d for d in graph["library"] if d["id"] != did]
        elif kind == "instantiate_core" and {"op","operation","id"} <= set(op) <= {"op","operation","id","x","y","params"}:
            if any(n["id"]==op["id"] for n in graph["nodes"]):raise ValueError("Duplicate core node instance")
            graph["nodes"].append(_node({"id":op["id"],"kind":"core","operation":op["operation"],"x":op.get("x",40),"y":op.get("y",40),"params":op.get("params",{})},depth))
        elif kind == "instantiate" and set(op) <= {"op", "definition_id", "id", "x", "y"} and {"definition_id", "id"} <= set(op):
            d = next((d for d in graph.get("library", []) if d["id"] == op["definition_id"]), None)
            if d is None:
                d = (inherited or {}).get(op["definition_id"])
            if d is None or any(n["id"] == op["id"] for n in graph["nodes"]):
                raise ValueError("Unknown definition or duplicate node instance")
            graph["nodes"].append(instantiate(d, op["id"], op.get("x", 40), op.get("y", 40)))
        elif kind == "put_node" and set(op) == {"op", "node"}:
            n = _node(op["node"], depth)
            if any(old["id"] == n["id"] for old in graph["nodes"]):
                graph["nodes"] = [n if old["id"] == n["id"] else old for old in graph["nodes"]]
            else:
                graph["nodes"].append(n)
        elif kind == "remove_node" and set(op) == {"op", "id"}:
            nid = identifier(op["id"])
            if not any(n["id"] == nid for n in graph["nodes"]):
                raise ValueError("Unknown node ID")
            graph["nodes"] = [n for n in graph["nodes"] if n["id"] != nid]
            graph["edges"] = [e for e in graph["edges"] if e["from"]["node"] != nid and e["to"]["node"] != nid]
        elif kind == "put_edge" and set(op) == {"op", "edge"}:
            e = _edge(op["edge"])
            eid = e["id"]
            graph["edges"] = [old for old in graph["edges"] if old["id"] != eid] + [e]
        elif kind == "remove_edge" and set(op) == {"op", "id"}:
            eid = identifier(op["id"], "edge ID")
            if not any(e["id"] == eid for e in graph["edges"]):
                raise ValueError("Unknown edge ID")
            graph["edges"] = [e for e in graph["edges"] if e["id"] != eid]
        else:
            raise ValueError("Unknown graph operation")
    return validate(graph, depth=depth)
