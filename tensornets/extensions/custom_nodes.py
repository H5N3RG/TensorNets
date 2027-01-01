"""Local package discovery and trusted execution on the shared graph registry."""
from __future__ import annotations
import ast
from contextlib import contextmanager
import fcntl
import copy
import hashlib
import importlib.metadata
import io
import zipfile
import json
import math
import os
import re
import stat
import shutil
import uuid
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from .sdk import API_VERSION
from . import references

PACKAGE = re.compile(r"[a-z][a-z0-9_-]{0,47}\Z")
IDENT = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,63}\Z")
DIGEST = re.compile(r"[0-9a-f]{64}\Z")
VERSION = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+(?:[-+][A-Za-z0-9.-]+)?\Z")
DIST = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}\Z")
PORT_TYPES = {"Text", "Number", "Integer", "Boolean", "Json"}
MAX_PACKAGE = 4 * 1024**2
MAX_RESULT = 256 * 1024
MAX_PACKAGES = 64
MAX_CONTRACTS = 1024
MAX_FILES = 128
TIMEOUT = 120
_lock = threading.RLock()
_registry_root = None
_registered = set()

def slug(value):
    if not isinstance(value, str) or not PACKAGE.fullmatch(value):
        raise ValueError("Package ID must be a lowercase slug (up to 48 characters)")
    return value

def operation(package, digest):
    return "custom-" + slug(package) + "-" + digest

def _json(value, limit=MAX_RESULT):
    # Reject NaN, non-JSON and hostile excessive nesting/size consistently.
    try:
        raw = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
    except (ValueError, TypeError, RecursionError, UnicodeError) as ex:
        raise ValueError("Invalid JSON value") from ex
    if len(raw) > limit:
        raise ValueError("JSON value exceeds limit")
    return raw

def _load_bytes(raw):
    return json.loads(raw.decode("utf-8"), parse_constant=lambda _: (_ for _ in ()).throw(ValueError("Nonfinite JSON")))

def _atomic(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".custom-node-")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)

def _state(root, name):
    return Path(root) / ".tensornets" / name

def _read_state(root, name):
    path = _state(root, name)
    if not path.exists():
        return {}
    if path.is_symlink() or path.stat().st_size > 8 * 1024**2:
        raise ValueError("Invalid custom-node state file")
    data = _load_bytes(path.read_bytes())
    if not isinstance(data, dict):
        raise ValueError("Invalid custom-node state")
    return data

@contextmanager
def _mutation(root):
    path=_state(root,"custom-node.lock")
    path.parent.mkdir(parents=True,exist_ok=True)
    fd=os.open(path,os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(fd,fcntl.LOCK_UN)
        os.close(fd)

def _directory(root, package=None, create=False):
    base = Path(root) / "custom_nodes"
    if base.is_symlink():
        raise ValueError("custom_nodes must not be a symlink")
    if create:
        base.mkdir(exist_ok=True)
    if package is None:
        return base
    path = base / slug(package)
    if path.is_symlink():
        raise ValueError("Custom node package must not be a symlink")
    return path

def snapshot(root, package, *, require_files=True):
    directory = _directory(root, package)
    if not directory.is_dir():
        raise ValueError("Custom node package is not installed")
    files, total = {}, 0
    for parent, directories, filenames in os.walk(directory, followlinks=False):
        for name in list(directories):
            p = Path(parent) / name
            if p.is_symlink():
                raise ValueError("Symlinks are not allowed in custom node packages")
            if name in (".git", "__pycache__", ".pytest_cache"):
                directories.remove(name)
        for name in filenames:
            p = Path(parent) / name
            mode = p.lstat().st_mode
            if not stat.S_ISREG(mode):
                raise ValueError("Only ordinary files are allowed in custom node packages")
            if name.endswith((".pyc", ".pyo")):
                continue
            if len(files) >= MAX_FILES or p.stat().st_size > MAX_PACKAGE - total:
                raise ValueError("Custom node package exceeds 4 MiB / 128 files")
            data = p.read_bytes()
            total += len(data)
            if total > MAX_PACKAGE:
                raise ValueError("Custom node package exceeds 4 MiB")
            files[p.relative_to(directory).as_posix()] = data
    for required in ("manifest.json", "node.py", "example.json"):
        if require_files and required not in files:
            raise ValueError("Missing required " + required)
    h = hashlib.sha256()
    for name, data in sorted(files.items()):
        encoded = name.encode()
        h.update(len(encoded).to_bytes(4, "big") + encoded + len(data).to_bytes(8, "big") + data)
    return files, h.hexdigest()

def _name(value, label, limit):
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError("Invalid " + label)
    return value

def _ports(raw, inputs=False, version=1):
    if not isinstance(raw, dict) or len(raw)>24:
        raise ValueError("Ports must be maps with at most 24 entries")
    for key, typ in raw.items():
        if not isinstance(key,str) or not IDENT.fullmatch(key) or not isinstance(typ, str):
            raise ValueError("Invalid port")
        if typ not in PORT_TYPES and not (version>=2 and typ in references.REF_TYPES) and not (inputs and typ == "ExecutionContext") and not re.fullmatch(r"Custom\.[A-Za-z][A-Za-z0-9_.]{0,62}", typ):
            raise ValueError("Unsupported SDK port type; use scalar/Custom.* or SDK v2 verified reference ports")
    return raw.copy()

def _typed(value, kind):
    if kind == "Number":
        return type(value) in (float, int) and math.isfinite(value)
    if kind == "Integer":
        return type(value) is int
    if kind == "Boolean":
        return type(value) is bool
    if kind == "Text":
        return isinstance(value, str)
    return True  # Json and Custom.* use bounded JSON values

def _param_value(value, schema):
    kind = schema["type"]
    if kind == "array":
        valid = isinstance(value, list)
    elif kind == "object":
        valid = isinstance(value, dict)
    else:
        valid = _typed(value, {"string":"Text","number":"Number","integer":"Integer","boolean":"Boolean"}[kind])
    if not valid:
        raise ValueError("Parameter does not match type " + kind)
    if "minimum" in schema and value < schema["minimum"] or "maximum" in schema and value > schema["maximum"]:
        raise ValueError("Parameter is outside its declared bounds")
    if "choices" in schema and value not in schema["choices"]:
        raise ValueError("Parameter is not one of its declared choices")
    _json(value)

def _param_schema(raw):
    if not isinstance(raw, dict) or len(raw)>32:
        raise ValueError("Parameters must be a map (maximum 32)")
    for name, spec in raw.items():
        if not isinstance(name,str) or not IDENT.fullmatch(name) or not isinstance(spec, dict) or set(spec)-{"type","default","minimum","maximum","choices"}:
            raise ValueError("Invalid parameter schema")
        if spec.get("type") not in ("string","number","integer","boolean","array","object") or "default" not in spec:
            raise ValueError("Parameter schema requires a supported type and default")
        for bound in ("minimum","maximum"):
            if bound in spec and (spec["type"] not in ("number","integer") or not _typed(spec[bound],"Number")):
                raise ValueError("Invalid numeric parameter bound")
        if "minimum" in spec and "maximum" in spec and spec["minimum"] > spec["maximum"]:
            raise ValueError("Parameter minimum exceeds maximum")
        if "choices" in spec:
            choices=spec["choices"]
            if not isinstance(choices,list) or not 1<=len(choices)<=32:
                raise ValueError("Invalid parameter choices")
            for value in choices:
                _param_value(value,{k:v for k,v in spec.items() if k!="choices"})
        _param_value(spec["default"],spec)
    _json(raw)
    return copy.deepcopy(raw)

def manifest(raw, package):
    if not isinstance(raw,dict) or set(raw)!={"api_version","package","version","label","category","role","inputs","outputs","optional_inputs","parameters","dependencies"}|({"planner"} if raw.get("api_version")==2 else set()):
        raise ValueError("Invalid custom node manifest fields")
    if type(raw["api_version"]) is not int or raw["api_version"] not in (1,API_VERSION) or raw["package"]!=package:
        raise ValueError("Manifest package or SDK API version is incompatible")
    if not isinstance(raw["version"],str) or not VERSION.fullmatch(raw["version"]):
        raise ValueError("Version must be major.minor.patch")
    _name(raw["label"],"label",120);_name(raw["category"],"category",80)
    version=raw["api_version"]
    inputs,outputs=_ports(raw["inputs"],True,version),_ports(raw["outputs"],False,version)
    role=raw["role"]
    if role not in ("init","operation","exit") or (role=="init" and inputs) or (role!="exit" and not outputs):
        raise ValueError("Choose a valid role: init (no inputs), operation, exit")
    optional=raw["optional_inputs"]
    if not isinstance(optional,list) or any(not isinstance(k,str) or k not in inputs for k in optional) or len(set(optional))!=len(optional):
        raise ValueError("Invalid optional inputs")
    deps=raw["dependencies"]
    if not isinstance(deps,list) or len(deps)>32 or any(not isinstance(d,str) or not DIST.fullmatch(d) for d in deps):
        raise ValueError("Dependencies must be installed distribution names")
    params=_param_schema(raw["parameters"])
    spec={**raw,"inputs":inputs,"outputs":outputs,"parameters":params}
    if version==2:spec["planner"]=references.validate_planner(spec,raw["planner"])
    return spec

def validate_source(source):
    try:
        tree=ast.parse(source.decode("utf-8"))
    except (UnicodeError,SyntaxError,RecursionError) as ex:
        raise ValueError("Python syntax: "+str(ex)[:200]) from ex
    classes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="Node"]
    if len(classes)!=1 or not any(isinstance(base,ast.Name) and base.id=="TNSNode" for base in classes[0].bases):
        raise ValueError("node.py must define class Node(TNSNode)")
    methods=[n for n in classes[0].body if isinstance(n,ast.FunctionDef) and n.name=="execute"]
    if len(methods)!=1 or [a.arg for a in methods[0].args.args]!=["self","context","inputs","params"]:
        raise ValueError("Node must implement execute(self, context, inputs, params)")
    # No import or execution at discovery/preflight.

def _dependencies(spec):
    missing=[]
    for dep in spec["dependencies"]:
        try:importlib.metadata.version(dep)
        except importlib.metadata.PackageNotFoundError:missing.append(dep)
    return missing

def _approved(root, package, digest):
    return _read_state(root,"custom-node-trust.json").get(package)==digest

def load_package(root,package):
    files,digest=snapshot(root,package)
    spec=manifest(_load_bytes(files["manifest.json"]),package)
    validate_source(files["node.py"])
    example=_load_bytes(files["example.json"])
    graph_example=bool(spec.get("planner",{}).get("kind")=="service" or any(t in references.REF_TYPES for t in (*spec["inputs"].values(),*spec["outputs"].values())))
    if graph_example:
        if not isinstance(example,dict) or set(example)!={"mode","instructions","params"} or example["mode"]!="graph" or not isinstance(example["instructions"],str) or not example["instructions"].strip():
            raise ValueError("Reference nodes require a real graph example: mode=graph, instructions, params")
        validate_params(spec,example["params"])
    else:
        if not isinstance(example,dict) or set(example)!={"inputs","params","outputs"}:
            raise ValueError("example.json requires inputs, params and outputs")
        _validate_inputs(spec,example["inputs"])
        validate_params(spec,example["params"])
        validate_outputs(spec,example["outputs"])
    return files,digest,spec

def validate_params(spec,params):
    if not isinstance(params,dict) or set(params)-set(spec["parameters"]):
        raise ValueError("Unexpected custom node parameters")
    result={k:copy.deepcopy(v["default"]) for k,v in spec["parameters"].items()}
    result.update(params)
    for k,value in result.items():
        try:_param_value(value,spec["parameters"][k])
        except ValueError as ex:raise ValueError(k+": "+str(ex)) from ex
    _json(result)
    return result

def _validate_inputs(spec,inputs):
    if not isinstance(inputs,dict) or set(inputs)-set(spec["inputs"]) or set(spec["inputs"])-set(spec["optional_inputs"])-set(inputs):
        raise ValueError("Missing or unexpected custom node inputs")
    for k,value in inputs.items():
        if not _typed(value,spec["inputs"][k]):
            raise ValueError("Input "+k+" has the wrong type")
        if spec["inputs"][k] in references.REF_TYPES:references.validate_reference(spec["inputs"][k],value)
        if spec["inputs"][k]=="ExecutionContext" and (not isinstance(value,dict) or value.get("strategy")!="coordinator"):
            raise ValueError("Custom nodes currently run on the Coordinator only; remote worker execution is unsupported")
    _json(inputs)

def validate_outputs(spec,outputs):
    if not isinstance(outputs,dict) or set(outputs)!=set(spec["outputs"]):
        raise ValueError("Custom node output must exactly match declared ports")
    for k,v in outputs.items():
        if not _typed(v,spec["outputs"][k]):
            raise ValueError("Output "+k+" has the wrong type")
    _json(outputs)
    return outputs

def inspect(root,package,*,include_files=False):
    files,digest,spec=load_package(root,slug(package))
    missing=_dependencies(spec)
    trusted=_approved(root,package,digest)
    row={"package":package,"digest":digest,"operation":operation(package,digest),"manifest":spec,"trusted":trusted,"missing_dependencies":missing,"ready":trusted and not missing}
    row["graph_example"]=_load_bytes(files["example.json"]).get("mode")=="graph"
    row["review_declined"]=_declined(root,package,digest)
    if include_files:
        row["files"]={name:files[name].decode("utf-8") for name in ("manifest.json","node.py","example.json")}
    return row

def discover(root):
    base=_directory(root)
    if not base.exists():return []
    rows=[]
    for path in sorted(base.iterdir()):
        if not PACKAGE.fullmatch(path.name):continue
        if len(rows)>=MAX_PACKAGES:break
        try:rows.append(inspect(root,path.name))
        except (ValueError,OSError,TypeError,KeyError,RecursionError,OverflowError) as ex:
            row={"package":path.name,"ready":False,"error":str(ex)[:250]}
            try:row["digest"]=snapshot(root,path.name,require_files=False)[1]
            except (ValueError,OSError):pass
            rows.append(row)
    return rows

def scaffold(root,package,role="operation"):
    with _mutation(root):return _scaffold(root,package,role)

def _scaffold(root,package,role):
    package=slug(package)
    if role not in ("init","operation","exit"):raise ValueError("Invalid custom node role")
    base=_directory(root,create=True);path=base/package
    if len(discover(root))>=MAX_PACKAGES:raise ValueError("Package limit reached")
    path.mkdir(exist_ok=False)
    parameters={"factor":{"type":"number","default":2.0}}
    inputs={"value":"Number"} if role!="init" else {}
    if role=="init":
        parameters={"values":{"type":"array","default":[1,2,3]}}
        logic='        return {"result": torch.tensor(params["values"], dtype=torch.float32).mean().item()}'
        example={"inputs":{},"params":{},"outputs":{"result":2.0}}
    else:
        logic='        return {"result": (torch.tensor(inputs["value"], dtype=torch.float32) * params["factor"]).item()}'
        example={"inputs":{"value":3.0},"params":{},"outputs":{"result":6.0}}
    spec={"api_version":API_VERSION,"package":package,"version":"0.1.0","label":package.replace("-"," ").replace("_"," ").title(),"category":"Custom","role":role,"inputs":inputs,"outputs":{"result":"Number"},"optional_inputs":[],"parameters":parameters,"dependencies":["torch"],"planner":{"kind":"passthrough","outputs":{}}}
    code='from tensornets.extensions.sdk import TNSNode, NodeContext\nimport torch\n\nclass Node(TNSNode):\n    def execute(self, context: NodeContext, inputs: dict, params: dict) -> dict:\n'+logic+'\n'
    _atomic(path/"manifest.json",_json(spec))
    _atomic(path/"node.py",code.encode())
    _atomic(path/"example.json",_json(example))
    _atomic(path/"requirements.txt",b"torch\n")
    (path/"tests").mkdir()
    # The test fixture is exercised through the real runner (not an import-time test).
    _atomic(path/"tests"/"test_node.py",b"""# Run explicitly in a trusted local developer environment.
import json
import runpy
from pathlib import Path
from tensornets.extensions.sdk import NodeContext

def test_example():
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "manifest.json").read_text())
    example = json.loads((root / "example.json").read_text())
    params = {k: v["default"] for k, v in manifest["parameters"].items()}
    params.update(example["params"])
    node = runpy.run_path(str(root / "node.py"))["Node"]()
    context = NodeContext("test", "test", manifest["package"])
    assert node.execute(context, example["inputs"], params) == example["outputs"]
""")
    return inspect(root,package,include_files=True)

def fork(root,package,operation_id,params=None):
    """Create an actual editable SDK service adapter from a supported native contract."""
    package=slug(package)
    service=references.FORKABLE.get(operation_id)
    if service is None:raise ValueError("This native operation is not forkable yet")
    c=references.contract(service)
    if params is not None and not isinstance(params,dict):raise ValueError("Fork parameters must be an object")
    if set(params or {})-set(c["params"]):raise ValueError("Unknown or inactive native fork parameters: "+", ".join(sorted(set(params or {})-set(c["params"]))))
    selected={**c["params"],**(params or {})}
    schema={}
    for k,value in c["params"].items():
        typ={str:"string",bool:"boolean",int:"integer",float:"number",list:"array",dict:"object"}[type(value)]
        spec={"type":typ,"default":selected[k]}
        if k in c.get("choices",{}):spec["choices"]=[i["value"] for i in c["choices"][k]]
        schema[k]=spec
    planner={"kind":"service","service":service,"inputs":{p:p for p in c["inputs"]},
             "parameters":{k:{"parameter":k} for k in schema},"outputs":{p:p for p in c["outputs"]}}
    outputs=dict(c["outputs"])
    if service in ("prepare_dataset","prepared_dataset_library"):outputs["metadata"]="Json"
    spec={"api_version":API_VERSION,"package":package,"version":"0.1.0","label":c["label"]+" · "+package,
          "category":"Custom","role":c["role"],"inputs":c["inputs"],"outputs":outputs,
          "optional_inputs":c.get("optional_inputs",[]),"parameters":schema,"dependencies":[],"planner":planner}
    spec=manifest(spec,package)
    # The recipe mapping is owned by this package and editable in manifest.json.
    # Python can enforce additional conditions, consume outputs and add typed
    # scalar metadata; native services alone mint canonical artifact handles.
    code="""from tensornets.extensions.sdk import TNSNode, NodeContext, prepared_dataset_metadata

class Node(TNSNode):
    def execute(self, context: NodeContext, inputs: dict, params: dict) -> dict:
        # manifest.json maps the graph parameters to the native service recipe.
        # Edit the mapping to change the real preflight and worker job together.
        # Add your own checks here before dispatch, or inspect the verified result.
        recipe = dict(context.planned_parameters)
        service_inputs = {k: inputs[k] for k in %r if k in inputs}
        result = context.call_service(%r, service_inputs, recipe)
""" % (tuple(c["inputs"]),service)
    if service=="prepare_dataset":
        code+="""        # Both handles refer to the same actual token preparation.
        tokens, tokenizer = result["tokens"], result["tokenizer"]
        if tokens["pending"] or tokens["tokenizer_hash"] != tokenizer["tokenizer_hash"]:
            raise ValueError("Preparation did not produce matching verified handles")
        # counts/tokens/shard_count are measured, not inferred document boundaries.
        return {"tokens":tokens,"tokenizer":tokenizer,"metadata":prepared_dataset_metadata(tokens)}
"""
    elif service=="prepared_dataset_library":code+='        return {**result,"metadata":prepared_dataset_metadata(result["tokens"])}\n'
    else:code+='        return result\n'
    instructions="Create a graph with this package; connect "+(", ".join(c["inputs"]) or "its output to a compatible operation")+". Select real data/worker inputs, run and inspect the canonical output handles."
    example={"mode":"graph","instructions":instructions,"params":{}}
    with _mutation(root):
        base=_directory(root,create=True);path=base/package
        if len(discover(root))>=MAX_PACKAGES:raise ValueError("Package limit reached")
        path.mkdir(exist_ok=False)
        _atomic(path/"manifest.json",_json(spec));_atomic(path/"node.py",code.encode());_atomic(path/"example.json",_json(example))
        _atomic(path/"requirements.txt",b"# Shared native services; no extra dependencies.\n")
        (path/"tests").mkdir()
        _atomic(path/"tests"/"test_receipt.py",b"""# Set TNS_FORK_RECEIPT to a completed graph receipt JSON and
# TNS_FORK_NODE to the forked node ID; no synthetic artifacts are minted.
import json
import os
from pathlib import Path
import pytest

def test_real_fork_receipt():
    receipt_path = os.environ.get("TNS_FORK_RECEIPT")
    key = os.environ.get("TNS_FORK_NODE")
    if not receipt_path or not key:
        pytest.skip("Run the actual graph example and supply its receipt")
    receipt = json.loads(Path(receipt_path).read_text())
    row = receipt["node_results"][key]
    assert receipt["status"] == "completed" and row["status"] == "completed"
    manifest = json.loads((Path(__file__).resolve().parents[1]/"manifest.json").read_text())
    for name in manifest["planner"]["outputs"]:
        value = row["outputs"][name]
        assert value["type"] == manifest["outputs"][name] and not value["pending"]
        if value["type"] in ("PreparedDataset", "Tokenizer"):
            assert value["preparation_id"] and value["preparation_sha256"] and value["tokenizer_hash"]
""")
        return inspect(root,package,include_files=True)

def save(root,package,name,content,expected):
    with _mutation(root):return _save(root,package,name,content,expected)

def _save(root,package,name,content,expected):
    if name not in ("manifest.json","node.py","example.json") or not isinstance(content,str) or len(content.encode())>MAX_RESULT:
        raise ValueError("Invalid editable file or file too large")
    path=_directory(root,package)
    if snapshot(root,package)[1]!=expected:
        raise ValueError("Package changed; reload before saving")
    _atomic(path/name,content.encode())
    # Invalid drafts may be saved and corrected; report exact new digest.
    return draft(root,package)

def draft(root,package):
    files,digest=snapshot(root,package,require_files=False)
    try:return inspect(root,package,include_files=True)
    except (ValueError,OSError,TypeError,KeyError,RecursionError,OverflowError) as ex:
        return {"package":package,"digest":digest,"trusted":False,"ready":False,"error":str(ex)[:250],
                "files":{name:files.get(name,b"").decode("utf-8",errors="replace") for name in ("manifest.json","node.py","example.json")}}

def review_package(root,package):
    files,digest,spec=load_package(root,package)
    return {"package":package,"digest":digest,"manifest":spec,"trusted":_approved(root,package,digest),
            "missing_dependencies":_dependencies(spec),"ready":_approved(root,package,digest) and not _dependencies(spec),
            "review_files":[{"path":name,"bytes":len(data),"sha256":hashlib.sha256(data).hexdigest()} for name,data in sorted(files.items())]}

def _declined(root,package,digest):
    try:return _read_state(root,"custom-node-review-declined.json").get(package)==digest
    except (ValueError,OSError):return False


def authorize(root,package,digest):
    with _mutation(root):return _authorize(root,package,digest)

def _authorize(root,package,digest):
    row=inspect(root,package)
    if digest!=row["digest"]:raise ValueError("Digest changed. Review package before trusting")
    entries=_read_state(root,"custom-node-trust.json")
    entries[package]=digest
    _atomic(_state(root,"custom-node-trust.json"),_json(entries))
    try:
        declined=_read_state(root,"custom-node-review-declined.json");declined.pop(package,None)
        _atomic(_state(root,"custom-node-review-declined.json"),_json(declined))
    except (ValueError,OSError):pass
    return inspect(root,package)

def revoke(root,package,expected_digest=None):
    with _mutation(root):return _revoke(root,package,expected_digest)

def _revoke(root,package,expected_digest):
    slug(package)
    entries=_read_state(root,"custom-node-trust.json")
    current=None
    try:current=snapshot(root,package)[1]
    except (ValueError,OSError):pass
    if expected_digest is not None and current!=expected_digest:raise ValueError("Package changed; reload before revoking")
    previous=entries.pop(package,None)
    _atomic(_state(root,"custom-node-trust.json"),_json(entries))
    if current or previous:
        try:
            declined=_read_state(root,"custom-node-review-declined.json")
            declined[package]=current or previous
            _atomic(_state(root,"custom-node-review-declined.json"),_json(declined))
        except (ValueError,OSError):pass

def _verified(root,package,digest):
    files,actual,spec=load_package(root,package)
    if actual!=digest or not _approved(root,package,digest):
        raise ValueError("Exact custom node package digest is not installed and locally trusted")
    missing=_dependencies(spec)
    if missing:raise ValueError("Install missing dependencies manually: "+", ".join(missing))
    return files,spec

@contextmanager
def package_execution_guard(root, package, *, exclusive=False):
    path=_state(root,"custom-node-execution-"+slug(package)+".lock")
    path.parent.mkdir(parents=True,exist_ok=True)
    fd=os.open(path,os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600)
    try:
        try:fcntl.flock(fd,(fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)|fcntl.LOCK_NB)
        except BlockingIOError as ex:raise ValueError("Package is executing or being deleted; retry when it is idle") from ex
        yield
    finally:os.close(fd)


def delete_request(root,package,digest):
    with _mutation(root):
        if snapshot(root,package,require_files=False)[1]!=digest:raise ValueError("Package changed; review its current revision")
        requests=_read_state(root,"custom-node-delete-requests.json")
        if requests.get(package,{}).get("digest")!=digest:
            requests[package]={"digest":digest,"requested_at":time.time()}
            _atomic(_state(root,"custom-node-delete-requests.json"),_json(requests))
    return {"package":package,"digest":digest,"requested":True,"message":"Deletion requested; the panel operator must review and confirm the affected workflows."}


def deletion_digest(root,package):
    return snapshot(root,package,require_files=False)[1]


def delete_package(root,package,digest):
    """Remove only a reviewed local package. Live graph checks belong to the operator API."""
    with _mutation(root),package_execution_guard(root,package,exclusive=True):
        directory=_directory(root,package)
        if not directory.is_dir():raise ValueError("Custom node package is not installed")
        before=directory.lstat()
        if deletion_digest(root,package)!=digest:raise ValueError("Package changed; reload before deleting")
        # Even excluded caches and VCS metadata must be ordinary files/directories.
        for parent,dirs,files in os.walk(directory,followlinks=False):
            for name in dirs+files:
                mode=(Path(parent)/name).lstat().st_mode
                if not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
                    raise ValueError("Unsafe package contents; remove symlinks or special files manually")
        after=directory.lstat()
        if (before.st_dev,before.st_ino)!=(after.st_dev,after.st_ino) or not stat.S_ISDIR(after.st_mode):
            raise ValueError("Package changed; reload before deleting")
        # Preserve its inert type contract before removing the source. Never erase
        # old contracts: saved graphs may still need them to open and be repaired.
        try:
            row=inspect(root,package);history=_archived(root)
            if row["operation"] not in history:
                if len(history)>=MAX_CONTRACTS:raise ValueError("Custom-node history is full; cannot safely archive this contract")
                history[row["operation"]]={"digest":row["digest"],"manifest":row["manifest"]}
                _atomic(_state(root,"custom-node-contracts.json"),_json(history,8*1024**2))
        except (ValueError,TypeError,KeyError) as ex:
            # Invalid drafts have no valid contract to archive; valid packages
            # must not silently lose their history on a storage/limit error.
            try:load_package(root,package)
            except (ValueError,TypeError,KeyError):pass
            else:raise ex
        for name in ("custom-node-trust.json","custom-node-review-declined.json","custom-node-delete-requests.json"):
            entries=_read_state(root,name);entries.pop(package,None)
            _atomic(_state(root,name),_json(entries))
        # Rename out of the discovery namespace before recursive cleanup. The
        # descriptor-based rmtree implementation does not follow symlink races.
        if not shutil.rmtree.avoids_symlink_attacks:raise RuntimeError("Safe recursive deletion is unavailable on this platform")
        staged=directory.with_name(".deleted-"+uuid.uuid4().hex)
        os.rename(directory,staged)
        shutil.rmtree(staged)
    return {"package":package,"digest":digest,"deleted":True}


def execute(root,package,digest,inputs,params,context,check_stop=lambda:None,*,service_callback=None,planned_parameters=None):
    with package_execution_guard(root,package):
        return _execute(root,package,digest,inputs,params,context,check_stop,service_callback=service_callback,planned_parameters=planned_parameters)


def _execute(root,package,digest,inputs,params,context,check_stop=lambda:None,*,service_callback=None,planned_parameters=None):
    check_stop()
    files,spec=_verified(root,package,digest)
    _validate_inputs(spec,inputs)
    params=validate_params(spec,params)
    with tempfile.TemporaryDirectory(prefix="tns-custom-node-") as tmp:
        folder=Path(tmp);src=folder/"package";src.mkdir()
        for name,data in files.items():
            dest=src/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(data)
        (folder/"request.json").write_bytes(_json({"inputs":inputs,"params":params,"context":context,"service_allowed":service_callback is not None,"planned_parameters":planned_parameters or {}}))
        # Do not expose inherited API credential environment variables. This is
        # only hygiene; local user rights still include filesystem access.
        env={k:v for k,v in os.environ.items() if k in ("PATH","HOME","LANG","LC_ALL","LD_LIBRARY_PATH","OMP_NUM_THREADS","MKL_NUM_THREADS","CUDA_VISIBLE_DEVICES")}
        with (folder/"stderr.log").open("wb") as stderr:
            process=subprocess.Popen([sys.executable,"-I","-B",str(Path(__file__).with_name("runner.py")),str(folder)],
                                     cwd=src,stdin=subprocess.DEVNULL,stdout=stderr,stderr=stderr,env=env)
            deadline=time.monotonic()+TIMEOUT
            requested=False
            try:
                while process.poll() is None:
                    check_stop()
                    request=folder/"service-request.json"
                    if request.exists() and not requested:
                        if service_callback is None:raise ValueError("No native service was planned")
                        if request.is_symlink() or not request.is_file() or request.stat().st_size>MAX_RESULT:
                            raise ValueError("Invalid native service request")
                        requested=True
                        response=service_callback(_load_bytes(request.read_bytes()))
                        _atomic(folder/"service-response.json",_json(response))
                        # Time spent in the real worker job is governed by its
                        # native service lifecycle, not the Python-node timeout.
                        deadline=time.monotonic()+TIMEOUT
                    if time.monotonic()>=deadline:raise RuntimeError("Custom node timed out")
                    time.sleep(.05)
                    if stderr.tell()>1024**2:raise RuntimeError("Custom node log exceeds 1 MiB")
            finally:
                if process.poll() is None:
                    process.kill();process.wait()
        if process.returncode:
            raise RuntimeError("Custom node process failed (exit "+str(process.returncode)+"); test locally to debug")
        result=folder/"result.json"
        if not result.is_file() or result.is_symlink() or result.stat().st_size>MAX_RESULT:
            raise RuntimeError("Custom node did not produce bounded JSON output")
        check_stop()
        return validate_outputs(spec,_load_bytes(result.read_bytes()))

def export_package(root,package,expected_digest):
    """Portable inert source snapshot, never a trust grant or application backup."""
    package=slug(package)
    files,digest,spec=load_package(root,package)
    if expected_digest!=digest:raise ValueError("Package changed; reload before exporting")
    target=io.BytesIO()
    with zipfile.ZipFile(target,"w",compression=zipfile.ZIP_DEFLATED) as archive:
        for name,data in sorted(files.items()):
            if "\\" in name:raise ValueError("Nonportable package path; rename before exporting")
            archive.writestr(package+"/"+name,data)
    return target.getvalue(),package+"-"+digest[:12]+".zip"

def test_package(root,package,expected_digest=None):
    row=inspect(root,package)
    if expected_digest is not None and row["digest"]!=expected_digest:raise ValueError("Package changed; reload before testing")
    files,spec=_verified(root,package,row["digest"])
    example=_load_bytes(files["example.json"])
    if example.get("mode")=="graph":raise ValueError("Reference example requires a real Graph with the declared inputs; follow example.json")
    result=execute(root,package,row["digest"],example["inputs"],example["params"],
                   {"workflow_id":"local-test","event_id":"local-test","node_id":package})
    if result!=example["outputs"]:raise ValueError("Example result differs from expected outputs")
    return {"package":package,"digest":row["digest"],"passed":True,"outputs":result}

def _archived(root):
    data=_read_state(root,"custom-node-contracts.json")
    if len(data)>MAX_CONTRACTS:raise ValueError("Custom node contract history exceeds limit")
    out={}
    for op,row in data.items():
        try:
            if set(row)!={"digest","manifest"} or not DIGEST.fullmatch(row["digest"]):continue
            m=manifest(row["manifest"],slug(row["manifest"]["package"]))
            if op!=operation(m["package"],row["digest"]):continue
            out[op]={"digest":row["digest"],"manifest":m}
        except (ValueError,TypeError,KeyError,OverflowError):continue
    return out

def refresh(root):
    """Populate the SAME native graph registry without importing plugins.

    Retain inert schemas of previously discovered revisions so old saved graphs
    can still open and report a missing/changed/trust-revoked revision.
    """
    import nodetorch_ops
    import server_graph_runtime as runtime
    global _registry_root
    with _lock:
        try:rows=discover(root)
        except (ValueError,OSError):rows=[]
        try:history=_archived(root)
        except (ValueError,OSError,KeyError,TypeError,RecursionError):history={}
        old=copy.deepcopy(history)
        current={r["operation"]:r for r in rows if "operation" in r}
        for op,row in current.items():
            if op not in history and len(history)>=MAX_CONTRACTS:continue
            history[op]={"digest":row["digest"],"manifest":row["manifest"]}
        if history!=old:
            try:_atomic(_state(root,"custom-node-contracts.json"),_json(history,8*1024**2))
            except (ValueError,OSError):history=old
        if _registry_root!=Path(root).resolve():
            for op in _registered:
                nodetorch_ops.CORE.pop(op,None);runtime.PLANNERS.pop(op,None);runtime.RUNNERS.pop(op,None)
            _registered.clear();_registry_root=Path(root).resolve()
        for op in _registered-set(history):
            nodetorch_ops.CORE[op].update(hidden=True,custom_ready=False)
        for op,row in history.items():
            m=row["manifest"];installed=current.get(op)
            nodetorch_ops.CORE[op]=dict(label=m["label"],category=m["category"],role=m["role"],inputs=m["inputs"],
                outputs=m["outputs"],optional_inputs=m["optional_inputs"],params={k:v["default"] for k,v in m["parameters"].items()},
                parameter_schema=m["parameters"],
                custom_package=m["package"],custom_version=m["version"],custom_digest=row["digest"],custom_planner=m.get("planner"),
                custom_ready=bool(installed and installed["ready"]),hidden=not bool(installed and installed["ready"]))
            runtime.PLANNERS[op]=plan_node;runtime.RUNNERS[op]=run_node;_registered.add(op)
        return rows

def plan_node(ctx,key,inputs):
    import server_state as state
    import nodetorch_ops
    n=ctx["nodes"][key];contract=nodetorch_ops.CORE[n["operation"]]
    package,digest=contract["custom_package"],contract["custom_digest"]
    _,spec=_verified(state.ROOT,package,digest)
    params=validate_params(spec,n["params"])
    for p,value in inputs.items():
        typ=spec["inputs"][p]
        if typ=="ExecutionContext":_validate_inputs({"inputs":{p:typ},"optional_inputs":[]},{p:value})
        if typ in references.REF_TYPES:references.validate_reference(typ,value,planned=True)
    outputs={p:{"type":t,"pending":True} for p,t in spec["outputs"].items()}
    meta={"package":package,"digest":digest,"params":params}
    plan={"outputs":outputs,"custom":meta,"placement":{"worker":"Coordinator","execution_context":{"strategy":"coordinator","workers":[]}}}
    planner=spec.get("planner")
    if planner:
        if planner["kind"]=="passthrough":
            for port,source in planner["outputs"].items():outputs[port]=copy.deepcopy(inputs[source])
        else:
            service=planner["service"];native_params=references.service_parameters(planner,params)
            native_plan=references.plan_service(service,key,references.service_inputs(planner,inputs),native_params)
            meta.update(service_plan=native_plan,service_parameters=native_params)
            for port,source in planner["outputs"].items():outputs[port]=copy.deepcopy(native_plan["outputs"][source])
            if "placement" in native_plan:plan["placement"]=native_plan["placement"]
        meta["planner"]=planner
        meta["output_types"]=spec["outputs"]
    return plan

def run_node(ex,key,inputs):
    meta=ex.plan["plans"][key]["custom"];planner=meta.get("planner")
    callback=None;service_result=None
    if planner and planner["kind"]=="service":
        def callback(request):
            nonlocal service_result
            if service_result is not None:raise ValueError("Only one pinned native service call is allowed")
            expected={"service":planner["service"],"inputs":references.service_inputs(planner,inputs),"parameters":meta["service_parameters"]}
            if _json(request)!=_json(expected):raise ValueError("Custom native service request differs from the preflight plan")
            service_result=references.run_service(planner["service"],ex,key,expected["inputs"],meta["service_plan"])
            return service_result
    output=execute(ex.root,meta["package"],meta["digest"],inputs,meta["params"],
        {"workflow_id":ex.wid,"event_id":ex.row["event_id"],"node_id":key},ex.check_stop,
        service_callback=callback,planned_parameters=meta.get("service_parameters"))
    if planner:
        if planner["kind"]=="service" and service_result is None:raise ValueError("Custom node did not invoke its pinned native service")
        for port,source in planner["outputs"].items():
            expected=(service_result if planner["kind"]=="service" else inputs)[source]
            if _json(output[port])!=_json(expected):raise ValueError("Native reference output differs from verified service or input reference")
            references.validate_reference(meta["output_types"][port],output[port])
    return output

def cli(args):
    import config
    root=config.ROOT
    from tensornets import operator
    action={"approve":"trust","ls":"list"}.get(args.custom_action,args.custom_action)
    if action=="list":result=discover(root)
    elif action=="scaffold":result=scaffold(root,args.package,args.role)
    elif action=="inspect":result=draft(root,args.package)
    elif action=="fork":result=fork(root,args.package,args.operation,args.params)
    elif action=="save":result=save(root,args.package,args.file,args.content,args.digest)
    elif action=="trust":
        reviewed=review_package(root,args.package)
        if args.sha256 and args.sha256!=reviewed["digest"]:raise ValueError("Package revision changed; review with tns cn inspect "+args.package)
        if reviewed["trusted"]:
            result=inspect(root,args.package)
        else:
            if not args.sha256 and not args.yes:
                if not sys.stdin.isatty():raise ValueError("Use tns approve "+args.package+" --yes for explicit noninteractive approval of this package, or supply its reviewed --sha256")
                import contextlib
                with contextlib.redirect_stdout(sys.stderr):operator.review_summary(reviewed)
                operator.confirm("Approve this exact package revision?")
            result=authorize(root,args.package,reviewed["digest"])
    elif action=="request-delete":result=delete_request(root,args.package,args.digest)
    elif action=="delete":
        import cli as app_cli
        import urllib.error
        cfg=config.load();endpoint=app_cli._live_local_config(cfg)
        if endpoint is None:raise ValueError("Start TensorNets before deleting a package so saved workflows and running jobs can be checked")
        url,token=endpoint;route="/api/operator/custom-node-approval"
        def call(payload):
            try:return app_cli._cli_coord_request(url,token,"POST",route,payload)
            except urllib.error.HTTPError as ex:
                try:message=json.loads(ex.read()).get("error",str(ex))
                except (ValueError,TypeError):message=str(ex)
                raise ValueError(message) from ex
        digest=deletion_digest(root,args.package)
        preview=call({"action":"delete-preview","package":args.package,"digest":digest})
        if preview["blockers"]:raise ValueError("; ".join(preview["blockers"]))
        if not args.yes:
            print("Delete package "+args.package+"? Its source and approval will be removed; models, data and workflows remain.",file=sys.stderr)
            for workflow in preview["workflows"]:print("  Affected workflow: "+workflow["name"]+" ("+str(len(workflow["nodes"]))+" pinned nodes)",file=sys.stderr)
            operator.confirm("Delete the reviewed package revision?")
        result=call({"action":"delete","package":args.package,"digest":digest,"challenge":preview["challenge"],"confirmed":True})
    elif action=="revoke":
        revoke(root,args.package);result={"package":args.package,"trusted":False}
    elif action=="test":result=test_package(root,args.package)
    elif action=="export":
        data,name=export_package(root,args.package,args.digest)
        with open(args.output,"xb") as stream:stream.write(data)
        result={"exported":str(args.output),"filename":name,"digest":args.digest}
    else:raise ValueError("Unknown custom node command")
    operator.emit(result,args,"custom-node",action);return 0

def add_cli(sub):
    parser=sub.add_parser("custom-node",aliases=["cn"],help="Local custom packages: list, inspect, scaffold, fork, approve, revoke, delete and export")
    actions=parser.add_subparsers(dest="custom_action",required=True)
    for command in ("list","scaffold","fork","inspect","save","trust","revoke","delete","request-delete","test","export"):
        p=actions.add_parser(command,aliases={"trust":["approve"],"list":["ls"]}.get(command,[]));p.set_defaults(func=cli)
        mode=p.add_mutually_exclusive_group()
        mode.add_argument("--json",dest="output_mode",action="store_const",const="json",help="Complete JSON")
        mode.add_argument("--light",dest="output_mode",action="store_const",const="light",help="Compact terminal output")
        if command!="list":p.add_argument("package")
        if command=="scaffold":p.add_argument("--role",choices=("init","operation","exit"),default="operation")
        if command=="fork":
            p.add_argument("--operation",required=True)
            p.add_argument("--params",type=json.loads,default={})
        if command=="export":
            p.add_argument("--digest",required=True)
            p.add_argument("--output",required=True,help="New ZIP file (will not overwrite)")
        if command=="save":
            p.add_argument("--file",choices=("node.py","manifest.json","example.json"),required=True)
            p.add_argument("--digest",required=True)
            p.add_argument("--content",required=True)
        if command=="inspect":p.add_argument("--source",action="store_true",help="Show editable source files in light mode")
        if command=="request-delete":p.add_argument("--digest",required=True)
        if command=="delete":p.add_argument("-y","--yes",action="store_true",help="Confirm deletion of this package and its current affected workflow references")
        if command=="trust":
            choice=p.add_mutually_exclusive_group()
            choice.add_argument("--sha256",help="Legacy explicit reviewed digest")
            choice.add_argument("-y","--yes",action="store_true",help="Explicitly approve just the current revision of this package without prompting")
