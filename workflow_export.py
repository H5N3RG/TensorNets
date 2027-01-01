"""Portable, inert exports of validated NodeTorch workflow IR.

The generated Python is editable builder code, not an arbitrary-source
executor. Native training still needs a compatible TensorNets coordinator and
workers. This module never executes or imports a workflow's custom source.
"""
import io
import json
import pprint
import re
import textwrap
import unicodedata
import zipfile

import nodetorch

# Modular archive when the builder would be unwieldy in one file.
SINGLE_FILE_BYTES = 64 * 1024
SINGLE_FILE_NODES = 24

FORMAT_INFO = {
    "json": "JSON workflow document",
    "python": "Editable Python workflow builder (.py or modular ZIP)",
}

_HEADER = '''# TensorNets NodeTorch workflow export.
# Edit the operation calls, parameters, connections and library below.
# Custom Python source remains inert. This is not a standalone trainer:
# compatible TensorNets workers/coordinator must execute native operations.
# No source is evaluated and no network request is made when imported or
# when invoked without an explicit preflight/import/run command.
from pathlib import Path


def workflow(*, name, nodes, edges, library):
    return {"schema": 1, "name": name, "nodes": nodes,
            "edges": edges, "library": library}


def _node(kind, *, id, label, x, y, params, **fields):
    return {"id": id, "kind": kind, "label": label, "x": x, "y": y,
            "params": params, **fields}


def core_node(*, operation, **fields):
    return _node("core", operation=operation, **fields)


def custom_node(*, code, inputs, outputs, **fields):
    return _node("python", code=code, inputs=inputs, outputs=outputs, **fields)


def subgraph_node(*, graph, **fields):
    return _node("subgraph", graph=graph, **fields)


def interface_node(*, kind, ports, **fields):
    return _node(kind, ports=ports, **fields)


def legacy_node(*, kind, **fields):
    return _node(kind, **fields)


def definition(*, id, label, category, entrypoint, inputs, outputs, params, code):
    return {"id": id, "label": label, "category": category,
            "entrypoint": entrypoint, "inputs": inputs, "outputs": outputs,
            "params": params, "code": code}


def connect(*, id, source, source_port, target, target_port):
    return {"id": id, "from": {"node": source, "port": source_port},
            "to": {"node": target, "port": target_port}}


def source_text(relative_path):
    """Read editable custom source verbatim (including CRLF); never import it."""
    return (Path(__file__).resolve().parent / relative_path).read_bytes().decode("utf-8")


'''

_CLI = '''

def _json_text(graph):
    import json
    return json.dumps(graph, ensure_ascii=False, indent=2, allow_nan=False) + "\\n"


def _request(url, token, payload):
    """Only explicit calls use the supplied endpoint; never follow redirects."""
    import json
    from urllib.parse import urlsplit
    from urllib.request import build_opener, HTTPRedirectHandler, Request

    class NoRedirect(HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            return None

    parts = urlsplit(url)
    if (parts.scheme not in ("http", "https") or not parts.hostname
            or parts.username is not None or parts.password is not None
            or parts.query or parts.fragment):
        raise ValueError("Provide the TNS HTTP(S) base URL, without credentials, query or fragment.")
    req = Request(url.rstrip("/") + "/api/graph",
                  data=json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8"),
                  headers={"Content-Type": "application/json", "X-Token": token},
                  method="POST")
    with build_opener(NoRedirect()).open(req, timeout=180) as response:
        return json.load(response)


def main(argv=None):
    """Default: serialize the local builder to JSON, with no network access."""
    import argparse
    import os
    import sys
    from urllib.error import HTTPError, URLError

    parser = argparse.ArgumentParser(description="Editable TensorNets workflow (requires TNS for execution)")
    parser.add_argument("command", nargs="?", choices=("json", "preflight", "import", "run"), default="json")
    parser.add_argument("--output", type=Path, help="Write local JSON instead of printing it")
    parser.add_argument("--url", help="Explicit compatible TensorNets coordinator base URL")
    parser.add_argument("--confirm", action="store_true", help="Confirm creating a new saved workflow (run also launches it)")
    args = parser.parse_args(argv)
    graph = build_workflow()
    if args.command == "json":
        if args.url or args.confirm:
            parser.error("--url and --confirm are only for explicit TNS API commands")
        value = _json_text(graph)
        if args.output:
            args.output.write_bytes(value.encode("utf-8"))
        else:
            sys.stdout.write(value)
        return 0
    if args.output:
        parser.error("--output is only for local JSON generation")
    token = os.environ.get("TNS_TOKEN")
    if not args.url or not token:
        parser.error("Provide --url and the TNS_TOKEN environment variable for explicit API calls")
    if args.command in ("import", "run") and not args.confirm:
        parser.error("Use --confirm to create a new workflow (run also starts native jobs)")
    try:
        # Validate before launching, without replacing the active graph.
        if args.command in ("preflight", "run"):
            result = _request(args.url, token, {"action": "preflight", "graph": graph})
            if args.command == "preflight" or not result.get("ready"):
                sys.stdout.write(_json_text(result))
                return 0 if result.get("ready") else 1
        # Always import as a separate named workflow, never overwrite a saved one.
        saved = _request(args.url, token, {"action": "save_as", "name": graph["name"], "graph": graph})
        if args.command == "import":
            sys.stdout.write(_json_text(saved))
            return 0
        # CAS protects against another client switching the shared active graph.
        result = _request(args.url, token, {"action": "run", "revision": saved["revision"]})
        sys.stdout.write(_json_text(result))
        return 0 if result.get("ready") else 1
    except HTTPError as exc:
        # Do not echo the credential or arbitrary response headers.
        print("TensorNets rejected the request (HTTP %s)." % exc.code, file=sys.stderr)
        return 1
    except (URLError, OSError, ValueError, KeyError) as exc:
        print("TensorNets request failed: " + type(exc).__name__, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
'''

_ARCHIVE_README = '''# TensorNets workflow export

`workflow.py` is the canonical editable Python builder for this workflow.
It preserves typed nodes, connections, layout, parameters, library definitions
and nested subgraphs. It is not a standalone PyTorch training script.

Custom sources in `custom_nodes/` are separate text files containing the exact
saved source for a library definition or a pinned node instance. Editing a
definition does not silently change existing instances. These files are read as
text, **not imported or executed**. Invalid draft instance code may be included.

From the extracted archive directory:

- `python workflow.py` prints the workflow JSON.
- `python workflow.py json --output my-workflow.json` writes an importable document.
- `python workflow.py preflight --url http://127.0.0.1:8700` checks the draft against
  a compatible running TensorNets instance (with Graph Mode enabled).
- `python workflow.py import --url http://127.0.0.1:8700 --confirm` creates a new
  saved workflow and selects it.
- `python workflow.py run --url http://127.0.0.1:8700 --confirm` preflights,
  imports a new workflow and requests native execution with its saved revision.

Set `TNS_TOKEN` in your environment for explicit API commands only, and use your
actual coordinator URL. No token, endpoint, server settings, dataset contents,
model weights or other TensorNets workspace files are included by the exporter.
The graph itself can contain user-supplied sensitive paths, values or source;
review it before sharing.

TensorNets must provide compatible operation contracts, datasets, model
artifacts and available workers. Custom Python nodes remain design-only; the
native executor rejects unsupported workflows rather than executing arbitrary
source. Importing the script or invoking it with no arguments never contacts
a server or launches training.
'''


def _literal(value):
    # All data has already passed the JSON IR validator. Python repr/pformat
    # emits quoted string literals, never interpolated executable expressions.
    return pprint.pformat(value, sort_dicts=False, width=80)


def _indent(expr, n=4):
    return textwrap.indent(expr, " " * n)


def _call(name, args):
    return name + "(\n" + "".join(_indent(k + "=" + v) + ",\n" for k,v in args) + ")"


def _items(expressions):
    return "[\n" + "".join(_indent(v)+",\n" for v in expressions) + "]" if expressions else "[]"


def _base_fields(row, keys):
    return [(k,_literal(row[k])) for k in keys if k in row]


class _Builder:
    def __init__(self, modular):
        self.modular=modular
        self.sources={}

    def source(self, row, kind):
        if not self.modular:
            return _literal(row["code"])
        # Validation restricts IDs; include independent sequence number so
        # repeated IDs in nested subgraphs, pinned instances and case-folded
        # paths cannot collide, even on a case-insensitive filesystem.
        stem=row["id"][:48]
        name=f"custom_nodes/{len(self.sources)+1:04d}-{kind}-{stem}.py"
        self.sources[name]=row["code"].encode("utf-8")
        return "source_text(" + repr(name) + ")"

    def node(self, row):
        fields=_base_fields(row,("id","label","x","y","params"))
        kind=row["kind"]
        if kind=="core":
            return _call("core_node", fields+_base_fields(row,("operation",)))
        if kind=="python":
            return _call("custom_node", fields+_base_fields(row,("inputs","outputs","definition_id","entrypoint"))+
                         [("code",self.source(row,"instance"))])
        if kind=="subgraph":
            return _call("subgraph_node", fields+[("graph",self.graph(row["graph"]))])
        if kind in nodetorch.BOUNDARIES:
            return _call("interface_node", fields+_base_fields(row,("kind","ports")))
        return _call("legacy_node",fields+_base_fields(row,("kind",)))

    def definition(self,row):
        fields=_base_fields(row,("id","label","category","entrypoint","inputs","outputs","params"))
        return _call("definition",fields+[("code",self.source(row,"definition"))])

    def graph(self, g):
        edges=[]
        for e in g["edges"]:
            edges.append(_call("connect",[
                ("id",_literal(e["id"])),("source",_literal(e["from"]["node"])),
                ("source_port",_literal(e["from"]["port"])),("target",_literal(e["to"]["node"])),
                ("target_port",_literal(e["to"]["port"]))]))
        return _call("workflow",[
            ("name",_literal(g["name"])),("nodes",_items([self.node(n) for n in g["nodes"]])),
            ("edges",_items(edges)),("library",_items([self.definition(d) for d in g["library"]]))])

    def generate(self, graph):
        return (_HEADER+"def build_workflow():\n"+_indent("return "+self.graph(graph))+"\n"+_CLI).encode("utf-8")


def _modular(graph):
    return (len(nodetorch.canonical(graph))>SINGLE_FILE_BYTES
            or len(graph["nodes"])>SINGLE_FILE_NODES
            or any(n["kind"]=="subgraph" for n in graph["nodes"])
            or len(graph["library"])>1
            or sum(n["kind"]=="python" for n in graph["nodes"])>1)


def _filename(name):
    safe=unicodedata.normalize("NFKD",name).encode("ascii","ignore").decode("ascii")
    safe=re.sub(r"[^A-Za-z0-9_-]+","-",safe).strip("-_")[:72]
    return "workflow-"+(safe or "export")


def bundle(graph, format):
    """Validate a snapshot, then return (in-memory file, filename, MIME).

    The graph validator bounds graph size and recursion; no project or
    caller-selected filesystem path is accessed by this exporter.
    """
    if not isinstance(format,str) or format not in FORMAT_INFO:
        raise ValueError("Unknown workflow export format (choose json or python)")
    graph=nodetorch.validate(graph)[0]
    name=_filename(graph["name"])
    if format=="json":
        payload=(json.dumps(graph,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode("utf-8")
        return io.BytesIO(payload),name+".json","application/json"
    modular=_modular(graph)
    builder=_Builder(modular=modular)
    source=builder.generate(graph)
    if not modular:
        return io.BytesIO(source),name+".py","text/x-python"
    output=io.BytesIO()
    with zipfile.ZipFile(output,"w",compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("workflow.py",source)
        z.writestr("README.md",_ARCHIVE_README)
        for path,code in builder.sources.items():
            z.writestr(path,code)
    output.seek(0)
    return output,name+".zip","application/zip"
