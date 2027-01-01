"""One local, actionable attention view shared by all sidebar workspaces.

No log severity counting, remote polling, or background training/preflight.
Each notice has a concrete local destination; data failures may be dismissed.
"""
import hashlib
import json
import re
import threading
from pathlib import Path
from flask import request
from .extensions import custom_nodes as sdk
import server_auth
import server_state as state

TABS=("graph","network","data","inference","custom-nodes","settings","agent")
_lock=threading.RLock()
_checks={}
_STATIC_GRAPH=re.compile(r"required input|connect |valid source|valid output|same prepared artifact|lineage|context length|specialist count|choose native|invalid (?:graph|node|parameter)|unknown (?:node|parameter)|unsupported (?:optimizer|scheduler)|missing (?:optimizer|scheduler)|source.*design-only|not a valid|only one incoming",re.I)

def _root():return str(Path(state.ROOT).resolve())

def record_graph(workflow,revision,result):
    """Only explicit saved-workflow preflight/run checks; not routine drafts."""
    with _lock:
        key=(_root(),workflow)
        if result.get("ready"):
            _checks.pop(key,None)
        else:
            errors=[e for e in result.get("errors",[]) if isinstance(e,dict) and _STATIC_GRAPH.search(str(e.get("message",""))) and not re.search(r"worker|pending|trust|digest|available|waiting|dependency",str(e.get("message","")),re.I)]
            if errors:_checks[key]=(revision,errors[:50])
            else:_checks.pop(key,None)
        while len(_checks)>64:_checks.pop(next(iter(_checks)))

def _notice(tab,kind,target,message,*,title=None,dismissible=False,attempt=""):
    identity=hashlib.sha256(json.dumps([tab,kind,target,attempt],sort_keys=True).encode()).hexdigest()[:24]
    return {"id":identity,"tab":tab,"kind":kind,"target":str(target),"title":title or str(target),
            "message":str(message)[:350],"dismissible":dismissible}

def _nodes(graph):
    for node in graph.get("nodes",[]):
        if node.get("kind")=="subgraph":yield from _nodes(node.get("graph",{}))
        elif node.get("kind")=="core":yield node

def _graph_packages(packages):
    import server_nodetorch as graph_api
    notices=[];needed=set()
    doc=graph_api._read();wid=doc["active"];graph=doc["workflows"][wid]
    rows={p.get("operation"):p for p in packages if p.get("operation")}
    already=set()
    for node in _nodes(graph):
        op=node.get("operation","")
        match=re.fullmatch(r"custom-([a-z][a-z0-9_-]{0,47})-([a-f0-9]{64})",op)
        if not match:continue
        row=rows.get(op)
        if row and not row.get("ready"):
            needed.add(row["package"])
        elif row is None and op not in already:
            already.add(op)
            notices.append(_notice("graph","missing-custom",node["id"],
                "Pinned custom-node revision is missing or changed; restore it or replace this graph node.",
                title=match[1]+" · "+node.get("label","custom node"),attempt=op))
    with _lock:checked=_checks.get((_root(),wid))
    # Persisted graph is normalized on save. A changed revision invalidates
    # every old static preflight diagnosis.
    if checked and checked[0]==graph_api._revision(wid,graph_api.nodetorch.validate(graph)[0]):
        groups={}
        for error in checked[1]:
            key=error.get("node") or "workflow"
            groups.setdefault(key,[]).append(error["message"])
        for key,errors in groups.items():
            notices.append(_notice("graph","preflight",key,"; ".join(dict.fromkeys(errors)),title="Preflight · "+key,attempt=checked[0]))
    return notices,needed

def _custom(packages,needed):
    out=[]
    try:requests=sdk._read_state(state.ROOT,"custom-node-delete-requests.json")
    except (ValueError,OSError):requests={}
    for row in packages:
        name=row["package"]
        req=requests.get(name,{})
        if isinstance(req,dict) and req.get("digest")==row.get("digest") and row.get("digest"):
            out.append(_notice("custom-nodes","delete-request",name,"Agent requested deletion. Review affected saved workflows before confirming.",title=name,dismissible=True,attempt=str(req.get("requested_at"))+row["digest"]))
            continue
        if row.get("error"):
            # Invalid, intentionally editable drafts are not requests for
            # operator intervention unless referenced by the current graph.
            continue
        if row.get("ready"):continue
        if row.get("review_declined") and name not in needed:continue
        if row.get("missing_dependencies"):
            message="Install required dependencies: "+", ".join(row["missing_dependencies"])
            kind="dependency"
        else:
            message="Review and approve this exact package revision before it can run."
            kind="package-review"
        out.append(_notice("custom-nodes",kind,name,message,title=name,attempt=row["digest"]))
    return out

def _network():
    radar=getattr(state,"radar_manager",None)
    if radar is None:return []
    data=radar.public_state()
    return [_notice("network","peer",p["instance_id"],"Incoming peer request awaits approval.",title=p.get("name") or p["instance_id"]) for p in data.get("pending",[])]

def _data():
    import server_corpus
    import server_preprocessing
    out=[]
    # Only the newest attempt per source/filter, never every historical failed
    # job. A successful/new retry or explicit cancellation replaces it.
    builds=server_corpus.status().get("builds",[])
    seen=set()
    corpus=state.settings.get("training",{}).get("corpus",{})
    for row in builds:
        jid=row.get("id")
        if not jid:continue
        try:spec=server_corpus._read(server_corpus.job_dir(jid)/"spec.json")
        except (ValueError,OSError):spec={}
        key=(row.get("manifest_url"),spec.get("contains",""),spec.get("direct_file",False))
        if key in seen:continue
        seen.add(key)
        status=row.get("status")
        if status not in ("failed","interrupted","underfilled"):continue
        if status=="underfilled" and "prepared:"+jid in json.dumps(corpus):continue
        out.append(_notice("data","acquisition",jid,row.get("message") or "Review saved acquisition and retry.",title="Acquisition · "+status,dismissible=True,attempt=row.get("event_id") or str(row.get("finished_at") or row.get("message") or status)))
    # Preparation job status is local. Do not call status() on every poll:
    # that path may hash source data or resolve workers.
    folders=server_preprocessing.root()
    rows=[]
    if folders.is_dir():
        for p in folders.glob("*/status.json"):
            try:
                if p.is_symlink() or p.parent.is_symlink() or p.stat().st_size>1024*1024:continue
                rows.append((p.stat().st_mtime_ns,json.loads(p.read_text())))
            except (ValueError,OSError):continue
    with server_preprocessing._lock:
        active=set(server_preprocessing._active)
    seen=set()
    for stamp,row in sorted(rows,key=lambda x:x[0],reverse=True)[:100]:
        recipe=row.get("library_recipe") or {}
        pid=row.get("id")
        key=(recipe.get("ref") or pid,recipe.get("objective","pretraining"))
        if not pid or key in seen:continue
        seen.add(key)
        if pid in active:continue
        status=row.get("status")
        if status not in ("failed","interrupted","queued","running"):continue
        label="interrupted" if status in ("queued","running") else status
        out.append(_notice("data","preparation",pid,row.get("message") if label!="interrupted" else "Restart preparation to reuse verified caches.",
                           title="Preparation · "+label,dismissible=True,attempt=row.get("event_id") or str(stamp)))
    return out

def _models():
    import server_model_import
    # A native byte-tokenizer Safetensors asset legitimately has no tokenizer
    # file. Only known external HF format requires an accompanying tokenizer.
    return [_notice("inference","missing-tokenizer",row["folder"],"Add the matching tokenizer.json before importing this staged Hugging Face model.",title=row["folder"])
            for row in server_model_import.folders()["folders"] if row.get("format")=="hf-qwen3" and not row.get("tokenizer")]

def _settings():
    import agent_auth
    with state.lock:
        name=state.settings.get("agent",{}).get("default_provider")
        chosen=next((dict(p) for p in state.settings.get("providers",[]) if p.get("name")==name and p.get("enabled",True)),None)
    if not chosen or chosen.get("auth_mode","none")=="none":return []
    if agent_auth.public_status(name,chosen).get("authenticated"):return []
    return [_notice("settings","provider-auth",name,"The selected default Agent provider needs authentication.",title=name)]

def _agent():
    import server_agent
    return [_notice("agent","approval",row["id"],"Agent is awaiting your decision.",title=row["title"])
            for row in server_agent.agent_harness.list_sessions() if row.get("has_pending_approval")]

def snapshot():
    tabs={tab:[] for tab in TABS}
    def add(rows):
        for row in rows:tabs[row["tab"]].append(row)
    try:packages=sdk.discover(state.ROOT)
    except (ValueError,OSError,TypeError):packages=[]
    try:graph,needed=_graph_packages(packages);add(graph)
    except (ValueError,KeyError,OSError,TypeError,RecursionError):needed=set()
    add(_custom(packages,needed))
    for fn in (_network,_data,_models,_settings,_agent):
        try:add(fn())
        except (ValueError,KeyError,OSError,TypeError,RuntimeError,AttributeError):continue
    try:dismissed=set(sdk._read_state(state.ROOT,"attention-dismissed.json"))
    except (ValueError,OSError):dismissed=set()
    for tab in tabs:
        tabs[tab]=[item for item in tabs[tab] if not item["dismissible"] or item["id"] not in dismissed]
    return {"tabs":tabs,"counts":{k:len(v) for k,v in tabs.items()}}

def api():
    err=server_auth._require_api_token()
    if err:return err
    if request.method=="GET":return server_auth.json_response(snapshot())
    try:
        body=request.get_json(force=True)
        if not isinstance(body,dict) or set(body)!={"action","id"} or body["action"]!="dismiss":
            raise ValueError("Invalid attention action")
        if request.headers.get("X-TNS-Internal-Agent")=="1":raise ValueError("Operator dismissal required")
        notice=next((row for rows in snapshot()["tabs"].values() for row in rows if row["id"]==body["id"]),None)
        if not notice or not notice["dismissible"]:raise ValueError("This notice requires resolving the actual request")
        with sdk._mutation(state.ROOT):
            saved=sdk._read_state(state.ROOT,"attention-dismissed.json")
            saved[notice["id"]]=True
            while len(saved)>1000:saved.pop(next(iter(saved)),None)
            sdk._atomic(sdk._state(state.ROOT,"attention-dismissed.json"),sdk._json(saved))
        return server_auth.json_response(snapshot())
    except (ValueError,OSError,KeyError,TypeError) as ex:return server_auth.json_response({"error":str(ex)[:300]},code=400)
