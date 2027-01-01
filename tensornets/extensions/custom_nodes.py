"""Local package discovery and trusted execution on the shared graph registry."""
from __future__ import annotations
import ast
from contextlib import contextmanager
import fcntl
import copy
import hashlib
import importlib.metadata
import json
import math
import os
import re
import stat
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from .sdk import API_VERSION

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

def snapshot(root, package):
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
        if required not in files:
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

def _ports(raw, inputs=False):
    if not isinstance(raw, dict) or len(raw)>24:
        raise ValueError("Ports must be maps with at most 24 entries")
    for key, typ in raw.items():
        if not isinstance(key,str) or not IDENT.fullmatch(key) or not isinstance(typ, str):
            raise ValueError("Invalid port")
        if typ not in PORT_TYPES and not (inputs and typ == "ExecutionContext") and not re.fullmatch(r"Custom\.[A-Za-z][A-Za-z0-9_.]{0,62}", typ):
            raise ValueError("SDK v1 ports support Text, Number, Integer, Boolean, Json, Custom.* and ExecutionContext (input only)")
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
    if not isinstance(raw,dict) or set(raw)!={"api_version","package","version","label","category","role","inputs","outputs","optional_inputs","parameters","dependencies"}:
        raise ValueError("Invalid custom node manifest fields")
    if type(raw["api_version"]) is not int or raw["api_version"]!=API_VERSION or raw["package"]!=package:
        raise ValueError("Manifest package or SDK API version is incompatible")
    if not isinstance(raw["version"],str) or not VERSION.fullmatch(raw["version"]):
        raise ValueError("Version must be major.minor.patch")
    _name(raw["label"],"label",120);_name(raw["category"],"category",80)
    inputs,outputs=_ports(raw["inputs"],True),_ports(raw["outputs"])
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
    return {**raw,"inputs":inputs,"outputs":outputs,"parameters":params}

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
            rows.append({"package":path.name,"ready":False,"error":str(ex)[:250]})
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
    spec={"api_version":API_VERSION,"package":package,"version":"0.1.0","label":package.replace("-"," ").replace("_"," ").title(),"category":"Custom","role":role,"inputs":inputs,"outputs":{"result":"Number"},"optional_inputs":[],"parameters":parameters,"dependencies":["torch"]}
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
    files,digest=snapshot(root,package)
    try:return inspect(root,package,include_files=True)
    except (ValueError,OSError,TypeError,KeyError,RecursionError,OverflowError) as ex:
        return {"package":package,"digest":digest,"trusted":False,"ready":False,"error":str(ex)[:250],
                "files":{name:files[name].decode("utf-8") for name in ("manifest.json","node.py","example.json")}}

def authorize(root,package,digest):
    with _mutation(root):return _authorize(root,package,digest)

def _authorize(root,package,digest):
    row=inspect(root,package)
    if digest!=row["digest"]:raise ValueError("Digest changed. Review package before trusting")
    entries=_read_state(root,"custom-node-trust.json")
    entries[package]=digest
    _atomic(_state(root,"custom-node-trust.json"),_json(entries))
    return inspect(root,package)

def revoke(root,package):
    with _mutation(root):return _revoke(root,package)

def _revoke(root,package):
    slug(package)
    entries=_read_state(root,"custom-node-trust.json")
    entries.pop(package,None)
    _atomic(_state(root,"custom-node-trust.json"),_json(entries))

def _verified(root,package,digest):
    files,actual,spec=load_package(root,package)
    if actual!=digest or not _approved(root,package,digest):
        raise ValueError("Exact custom node package digest is not installed and locally trusted")
    missing=_dependencies(spec)
    if missing:raise ValueError("Install missing dependencies manually: "+", ".join(missing))
    return files,spec

def execute(root,package,digest,inputs,params,context,check_stop=lambda:None):
    check_stop()
    files,spec=_verified(root,package,digest)
    _validate_inputs(spec,inputs)
    params=validate_params(spec,params)
    with tempfile.TemporaryDirectory(prefix="tns-custom-node-") as tmp:
        folder=Path(tmp);src=folder/"package";src.mkdir()
        for name,data in files.items():
            dest=src/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(data)
        (folder/"request.json").write_bytes(_json({"inputs":inputs,"params":params,"context":context}))
        # Do not expose inherited API credential environment variables. This is
        # only hygiene; local user rights still include filesystem access.
        env={k:v for k,v in os.environ.items() if k in ("PATH","HOME","LANG","LC_ALL","LD_LIBRARY_PATH","OMP_NUM_THREADS","MKL_NUM_THREADS","CUDA_VISIBLE_DEVICES")}
        with (folder/"stderr.log").open("wb") as stderr:
            process=subprocess.Popen([sys.executable,"-I","-B",str(Path(__file__).with_name("runner.py")),str(folder)],
                                     cwd=src,stdin=subprocess.DEVNULL,stdout=stderr,stderr=stderr,env=env)
            deadline=time.monotonic()+TIMEOUT
            try:
                while process.poll() is None:
                    check_stop()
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

def test_package(root,package,expected_digest=None):
    row=inspect(root,package)
    if expected_digest is not None and row["digest"]!=expected_digest:raise ValueError("Package changed; reload before testing")
    files,spec=_verified(root,package,row["digest"])
    example=_load_bytes(files["example.json"])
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
                custom_package=m["package"],custom_version=m["version"],custom_digest=row["digest"],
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
    # Native ExecutionContext is known at planning time. Other downstream
    # custom values are symbolic until execution.
    for p,value in inputs.items():
        if spec["inputs"][p]=="ExecutionContext":
            _validate_inputs({"inputs":{p:"ExecutionContext"},"optional_inputs":[]},{p:value})
    return {"outputs":{p:{"type":t,"pending":True} for p,t in spec["outputs"].items()},
            "custom":{"package":package,"digest":digest,"params":params},"placement":{"worker":"Coordinator","execution_context":{"strategy":"coordinator","workers":[]}}}

def run_node(ex,key,inputs):
    meta=ex.plan["plans"][key]["custom"]
    return execute(ex.root,meta["package"],meta["digest"],inputs,meta["params"],
        {"workflow_id":ex.wid,"event_id":ex.row["event_id"],"node_id":key},ex.check_stop)

def cli(args):
    import config
    root=config.ROOT
    action=args.custom_action
    if action=="list":result=discover(root)
    elif action=="scaffold":result=scaffold(root,args.package,args.role)
    elif action=="inspect":result=draft(root,args.package)
    elif action=="save":result=save(root,args.package,args.file,args.content,args.digest)
    elif action=="trust":result=authorize(root,args.package,args.sha256)
    elif action=="revoke":
        revoke(root,args.package);result={"package":args.package,"trusted":False}
    elif action=="test":result=test_package(root,args.package)
    else:raise ValueError("Unknown custom node command")
    print(json.dumps(result,ensure_ascii=False,indent=2));return 0

def add_cli(sub):
    parser=sub.add_parser("custom-node",help="Develop and explicitly trust local custom node packages")
    actions=parser.add_subparsers(dest="custom_action",required=True)
    for command in ("list","scaffold","inspect","save","trust","revoke","test"):
        p=actions.add_parser(command);p.set_defaults(func=cli)
        if command!="list":p.add_argument("package")
        if command=="scaffold":p.add_argument("--role",choices=("init","operation","exit"),default="operation")
        if command=="save":
            p.add_argument("--file",choices=("node.py","manifest.json","example.json"),required=True)
            p.add_argument("--digest",required=True)
            p.add_argument("--content",required=True)
        if command=="trust":
            p.add_argument("--sha256",required=True,help="Exact reviewed digest; grants normal service-user Python permissions")
