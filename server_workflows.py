"""Code-first Python projects and approved local executions.

The saved project is ordinary Python files, never a graph or node manifest.
Each requested run has an immutable source snapshot and its own durable event.
Remote peers and the embedded agent cannot approve arbitrary Python execution.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import secrets
import signal
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path, PurePosixPath

from flask import request, send_file

import eventlog
import job_events
from nodetorch_source import Projection, PAGE_SIZE
import server_auth
import server_state as state
from corpus_builder import atomic_json

_LOCK = threading.RLock()
_ACTIVE = {}
_MAX_FILES = 32
_MAX_SOURCE = 512*1024
_PROJECT = re.compile(r"^py-[0-9a-f]{24}$")
_EVENT = re.compile(r"^evt-[0-9a-f]{32}$")
_FILE_PART = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")
_ROOT = Path(__file__).resolve().parent


def root():
    return Path(state.ROOT).resolve()/".tensornets"/"python-workflows"


def _event_folder(eid):
    if not isinstance(eid,str) or not _EVENT.fullmatch(eid):raise ValueError("Invalid execution ID")
    return root()/"executions"/eid


def _project_folder(wid):
    if not isinstance(wid,str) or not _PROJECT.fullmatch(wid):raise ValueError("Invalid Python project")
    return root()/"projects"/wid


def _name(value):
    if not isinstance(value,str) or not value.strip() or len(value)>120 or any(ord(c)<32 for c in value):
        raise ValueError("Project name must be 1–120 printable characters")
    return value.strip()


def _filename(value):
    if not isinstance(value,str) or len(value)>160:raise ValueError("Invalid Python filename")
    p=PurePosixPath(value)
    if p.is_absolute() or p.as_posix()!=value or len(p.parts)>6 or p.suffix!=".py" or any(not _FILE_PART.fullmatch(x) or x in (".","..") for x in p.parts):
        raise ValueError("Use a relative .py filename under the project")
    return value


def _index():
    p=root()/"projects.json"
    if not p.is_file():return {"active":None,"projects":{}}
    value=json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(value,dict) or not isinstance(value.get("projects"),dict):raise ValueError("Invalid Python project index")
    return value


def _write_index(doc):
    root().mkdir(parents=True,exist_ok=True)
    atomic_json(root()/"projects.json",doc)


def _read_sources(folder):
    if not folder.is_dir() or folder.is_symlink():raise ValueError("Python project is missing")
    files={}
    size=0
    for p in sorted(folder.rglob("*.py")):
        if p.is_symlink() or any(parent.is_symlink() for parent in p.parents if parent!=folder and folder in parent.parents):
            raise ValueError("Project sources cannot be symlinks")
        if not p.is_file():continue
        rel=_filename(p.relative_to(folder).as_posix())
        size+=p.stat().st_size
        if size>_MAX_SOURCE or len(files)>=_MAX_FILES:raise ValueError("Project exceeds source size/file limit")
        files[rel]=p.read_bytes().decode("utf-8")
    return files


def revision(files):
    return hashlib.sha256(json.dumps(files,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()


def _write_source(folder,name,text):
    if not isinstance(text,str) or "\x00" in text:raise ValueError("Source must be UTF-8 Python text")
    p=folder/_filename(name)
    if p.is_symlink() or any(a.is_symlink() for a in p.parents if a==folder or folder in a.parents):raise ValueError("Project path is a symlink")
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+"."+secrets.token_hex(6)+".tmp")
    tmp.write_bytes(text.encode("utf-8"))
    os.chmod(tmp,0o600)
    os.replace(tmp,p)


def _create(doc,name,files):
    wid="py-"+secrets.token_hex(12)
    folder=_project_folder(wid)
    folder.mkdir(parents=True,mode=0o700)
    for filename,source in files.items():_write_source(folder,filename,source)
    doc["projects"][wid]={"name":_name(name)}
    doc["active"]=wid
    _write_index(doc)
    return wid


def _ensure(doc):
    if doc.get("active") in doc["projects"]:return doc
    if doc["projects"]:
        doc["active"]=next(iter(doc["projects"]));_write_index(doc)
    else:
        source=(_ROOT/"samples"/"python_workflow.py").read_text(encoding="utf-8")
        _create(doc,"PyTorch example (synthetic data)",{"main.py":source})
    return doc


def _project(doc,wid=None):
    wid=wid or doc["active"]
    if wid not in doc["projects"]:raise ValueError("Unknown Python project")
    files=_read_sources(_project_folder(wid))
    return {"id":wid,"name":doc["projects"][wid]["name"],"revision":revision(files),"files":files}


def _list(doc):
    rows=[]
    for wid,row in doc["projects"].items():
        try:p=_project(doc,wid)
        except (ValueError,OSError):continue
        rows.append({k:p[k] for k in ("id","name","revision")})
    return rows


def preflight(project):
    issues=[]
    files=project["files"]
    if "main.py" not in files:issues.append({"file":"main.py","message":"Missing entrypoint"})
    for name,source in files.items():
        try:compile(source,name,"exec")
        except (SyntaxError,ValueError) as ex:issues.append({"file":name,"line":getattr(ex,"lineno",None),"message":str(ex)[:300]})
    return {"ready":not issues,"errors":issues,"revision":project["revision"],
            "scope":"Python syntax only; dependencies, hardware and runtime behavior are not inferred."}


def _active():
    return _ACTIVE.get(str(root()))


def _prune_pending():
    a=_active()
    if a and a["phase"]=="awaiting_approval" and time.monotonic()>a["expires"]:
        _terminal(a,"cancelled","Code approval expired")


def active_summary():
    with _LOCK:
        _prune_pending()
        a=_active()
        if not a:return None
        return {k:a[k] for k in ("event_id","workflow_id","revision","name","phase")}


def pending_approvals():
    a=active_summary()
    return [a] if a and a["phase"]=="awaiting_approval" else []


def live_receipts():
    a=active_summary()
    if not a:return {}
    return {a["event_id"]:{"status":"queued" if a["phase"]=="awaiting_approval" else "running",
                           "phase":a["phase"],"node":"Coordinator"}}


def _terminal(a,status,message,**fields):
    # Caller holds _LOCK; do not touch an unrelated workspace on root change.
    if _ACTIVE.get(a["root"]) is not a:return
    _ACTIVE.pop(a["root"],None)
    timer=a.get("timer")
    if timer:timer.cancel()
    if str(root())==a["root"]:
        job_events.finish(a["event_id"],status,message=message,**fields)


def _request_run(project):
    _prune_pending()
    if _active():raise ValueError("A Python execution or approval is already active")
    check=preflight(project)
    if not check["ready"]:return check
    if not state.settings["roles"]["coordinator"]:raise ValueError("Coordinator role is disabled")
    eid=job_events.begin("python",workflow_id=project["id"],revision=project["revision"],node="Coordinator",message="Python source awaits operator review")
    folder=_event_folder(eid)
    source=folder/"source";source.mkdir(parents=True)
    (folder/"output").mkdir()
    try:
        for name,code in project["files"].items():_write_source(source,name,code)
    except Exception:
        job_events.finish(eid,"failed",message="Could not snapshot source")
        raise
    a={"root":str(root()),"event_id":eid,"workflow_id":project["id"],"revision":project["revision"],"name":project["name"],
       "phase":"awaiting_approval","expires":time.monotonic()+1800,"folder":folder,"process":None,"stop":False}
    _ACTIVE[a["root"]]=a
    def expire():
        with _LOCK:
            if _ACTIVE.get(a["root"]) is a and a["phase"]=="awaiting_approval":
                _terminal(a,"cancelled","Code approval expired")
    a["timer"]=threading.Timer(1800,expire);a["timer"].daemon=True;a["timer"].start()
    return {"ready":True,"event_id":eid,"revision":a["revision"],"phase":a["phase"],
            "message":"Review exact Python source in the operator panel before local execution."}


def _receipt(eid):
    r=job_events.get(eid)
    if not r or r.get("kind")!="python":raise ValueError("Unknown Python execution")
    return r


def trace(eid):
    _receipt(eid)
    p=_event_folder(eid)/"trace.json"
    if not p.is_file():return None
    if p.is_symlink() or p.stat().st_size>4*1024*1024:raise ValueError("Invalid execution trace")
    value=json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(value,dict) or value.get("source")!="pytorch-runtime":raise ValueError("Invalid execution trace")
    return value


def report(eid):
    try:t=trace(eid)
    except (ValueError,OSError,TypeError):return {"trace_available":False}
    if not t:return {"trace_available":False,"quality_status":"not_assessed"}
    # Agent receives compact numeric summaries, never stdout or tensor values.
    metrics={}
    for key,rows in list(t.get("metrics",{}).items())[:24]:
        if not isinstance(key,str) or not re.fullmatch(r"[a-zA-Z0-9_.-]{1,64}",key) or not isinstance(rows,list):continue
        vals=[row[1] for row in rows[-500:] if isinstance(row,list) and len(row)==2 and type(row[1]) in (int,float) and math.isfinite(row[1])]
        if vals:metrics[key]={"first":vals[0],"last":vals[-1],"points":len(vals)}
    return {"trace_available":True,"quality_status":"not_assessed",
            "total_observed_ops":t.get("total_observed_ops"),"observed_modules":len(t.get("modules",[])),
            "reported_metrics":metrics,"note":"Metrics are supplied by the actual Python program; completion is not a model-quality verdict."}


def outputs(eid):
    _receipt(eid)
    base=_event_folder(eid)/"output"
    rows=[]
    if base.is_dir() and not base.is_symlink():
        for p in base.rglob("*"):
            if len(rows)>=200:break
            if p.is_file() and not p.is_symlink() and base.resolve() in p.resolve().parents:
                rows.append({"name":p.relative_to(base).as_posix(),"bytes":p.stat().st_size})
    return rows


def _run(a):
    p=a["process"]
    try:
        with p.stdout:
            while True:
                raw=p.stdout.readline(4096)
                if not raw:break
                msg=eventlog.clean_text(raw.decode("utf-8","replace"),1000,(state.TOKEN,state.BROKER_TOKEN))
                if msg.strip():state.event("Python",msg,"INFO",category="training",code="python_output",job_id=a["event_id"])
        rc=p.wait()
        with _LOCK:
            _terminal(a,"stopped" if a["stop"] else "completed" if rc==0 else "failed",
                      "Execution stopped" if a["stop"] else "Python exited with code "+str(rc),exit_code=rc)
    except Exception as ex:
        with _LOCK:_terminal(a,"failed","Execution monitor failed: "+type(ex).__name__)


def _approve(body):
    _prune_pending()
    a=_active()
    if not a or a["phase"]!="awaiting_approval" or a["event_id"]!=body.get("event_id") or a["revision"]!=body.get("revision"):
        raise ValueError("Approval no longer matches an exact pending source revision")
    if body.get("approve") is False:
        _terminal(a,"cancelled","Operator declined Python execution")
        return {"ok":True,"status":"cancelled"}
    if body.get("approve") is not True:raise ValueError("Explicit operator approval required")
    if revision(_read_sources(a["folder"]/"source"))!=a["revision"]:
        raise ValueError("Source snapshot changed; request another run")
    if _project(_index(),a["workflow_id"])["revision"]!=a["revision"]:
        _terminal(a,"cancelled","Project changed before approval")
        raise ValueError("Project changed; request review of the new source")
    if not state.settings["roles"]["coordinator"]:raise ValueError("Coordinator role disabled")
    with state.lock:
        if state.active or state.jobs or state.merge_running:
            raise ValueError("Finish current native worker jobs before launching Python")
    env={k:v for k,v in os.environ.items() if not re.search(r"TOKEN|SECRET|PASSWORD|API_KEY|PRIVATE_KEY",k,re.I)}
    env.update(PYTHONUNBUFFERED="1",PYTHONDONTWRITEBYTECODE="1",
               TNS_DATA_ROOT=str(Path(state.ROOT)/"training_data"),
               TNS_MODEL_IMPORTS=str(Path(state.ROOT)/"model_imports"),
               TNS_OUTPUT_DIR=str(a["folder"]/"output"))
    cmd=[sys.executable,"-u",str(_ROOT/"nodetorch_runner.py"),str(a["folder"]/"source"/"main.py"),str(a["folder"]/"trace.json")]
    try:p=subprocess.Popen(cmd,cwd=a["folder"]/"source",env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,start_new_session=True)
    except OSError:
        _terminal(a,"failed","Python process could not start");raise
    if a.get("timer"):a["timer"].cancel()
    a.update(process=p,phase="running")
    threading.Thread(target=_run,args=(a,),daemon=True,name="tns-python-"+a["event_id"][-8:]).start()
    return {"ok":True,"event_id":a["event_id"],"phase":"running"}


def _stop(eid):
    a=_active()
    if not a or a["event_id"]!=eid:raise ValueError("This execution is no longer active")
    if a["phase"]=="awaiting_approval":
        _terminal(a,"cancelled","Python request cancelled")
        return {"ok":True}
    p=a["process"];a["stop"]=True
    try:os.killpg(p.pid,signal.SIGTERM)
    except ProcessLookupError:pass
    def escalate():
        try:p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError:pass
    threading.Thread(target=escalate,daemon=True).start()
    return {"ok":True,"phase":"stopping"}


def _recent(wid=None):
    pending,finished,_=job_events.list_receipts(limit=100)
    return [r for r in pending+finished if r.get("kind")=="python" and (wid is None or r.get("workflow_id")==wid)]


def approval_api():
    err=server_auth._require_api_token()
    if err:return err
    if request.headers.get("X-TNS-Internal-Agent")=="1":return server_auth.json_response({"error":"Only the operator can approve Python execution"},code=403)
    try:
        with _LOCK:
            _prune_pending()
            if request.method=="GET":
                a=_active()
                if not a or a["phase"]!="awaiting_approval" or request.args.get("event_id")!=a["event_id"]:raise ValueError("No matching approval")
                return server_auth.json_response({**active_summary(),"files":_read_sources(a["folder"]/"source"),
                    "warning":"Code runs with the TensorNets user's OS permissions, not inside a security sandbox."})
            body=request.get_json(force=True)
            if not isinstance(body,dict):raise ValueError("Invalid approval")
            return server_auth.json_response(_approve(body))
    except (ValueError,OSError,KeyError,TypeError) as ex:return server_auth.json_response({"error":str(ex)[:500]},code=400)


def api():
    err=server_auth._require_api_token()
    if err:return err
    try:
        with _LOCK:
            _prune_pending()
            doc=_ensure(_index())
            if request.method=="GET":
                view=request.args.get("view","project")
                if view=="list":return server_auth.json_response({"active":doc["active"],"projects":_list(doc)})
                if view=="status":return server_auth.json_response({"active":active_summary(),"executions":_recent(request.args.get("id"))})
                if view=="trace":return server_auth.json_response({"trace":trace(request.args.get("event_id")),"receipt":_receipt(request.args.get("event_id")),"outputs":outputs(request.args.get("event_id"))})
                if view=="output":
                    eid=request.args.get("event_id");name=request.args.get("name")
                    if not any(r["name"]==name for r in outputs(eid)):raise ValueError("Unknown execution output")
                    base=_event_folder(eid)/"output"
                    path=base/name
                    if path.is_symlink() or base.resolve() not in path.resolve().parents:raise ValueError("Invalid execution output")
                    return send_file(path,as_attachment=True,download_name=path.name,max_age=0)
                p=_project(doc,request.args.get("id"))
                if view=="projection":
                    name=_filename(request.args.get("file","main.py"))
                    if name not in p["files"]:raise ValueError("Unknown Python file")
                    if request.args.get("revision")!=p["revision"]:raise ValueError("Project changed; reload exact revision")
                    offset=int(request.args.get("offset",0))
                    query=request.args.get("query","")
                    if offset<0 or len(query)>200:raise ValueError("Invalid projection page")
                    try:
                        result=Projection(p["files"][name]).page(query=query,offset=offset,node=request.args.get("node"))
                    except (SyntaxError,RecursionError) as ex:
                        return server_auth.json_response({"revision":p["revision"],"file":name,"nodes":[],"total":0,
                            "offset":0,"limit":PAGE_SIZE,"error":"Cannot project this source: "+str(ex)[:200]})
                    return server_auth.json_response({**result,"revision":p["revision"],"file":name,
                        "sha256":hashlib.sha256(p["files"][name].encode()).hexdigest()})
                if view=="export":
                    stream=io.BytesIO()
                    with zipfile.ZipFile(stream,"w",compression=zipfile.ZIP_DEFLATED) as z:
                        for name,source in p["files"].items():z.writestr(name,source)
                    stream.seek(0)
                    return send_file(stream,mimetype="application/zip",as_attachment=True,download_name=p["id"]+".zip",max_age=0)
                if view!="project":raise ValueError("Unknown workflow view")
                if request.args.get("file"):
                    name=_filename(request.args["file"])
                    if name not in p["files"]:raise ValueError("Unknown Python file")
                    return server_auth.json_response({"project":{"id":p["id"],"name":p["name"],"revision":p["revision"],"files":{name:p["files"][name]}}})
                return server_auth.json_response({"project":p,"projects":_list(doc),"active":active_summary()})
            if request.content_length and request.content_length>_MAX_SOURCE*3:raise ValueError("Source request exceeds limit")
            body=request.get_json(force=True)
            if not isinstance(body,dict):raise ValueError("Expected workflow object")
            action=body.get("action")
            if action=="new":
                sample=body.get("example")
                if sample not in (None,"qwen3"):raise ValueError("Unknown example")
                source=(_ROOT/"samples"/"python_qwen_pretrain.py").read_text(encoding="utf-8") if sample=="qwen3" else "import torch\n\n# Write ordinary Python here.\n"
                wid=_create(doc,body.get("name"),{"main.py":source})
                return server_auth.json_response({"project":_project(doc,wid)})
            if action=="open":
                p=_project(doc,body.get("id"));doc["active"]=p["id"];_write_index(doc)
                return server_auth.json_response({"project":p})
            if action=="stop":return server_auth.json_response(_stop(body.get("event_id")))
            p=_project(doc,body.get("id"))
            if p["revision"]!=body.get("revision"):raise ValueError("Project changed; reload exact revision")
            if action=="clone":
                wid=_create(doc,body.get("name"),p["files"])
                return server_auth.json_response({"project":_project(doc,wid)})
            if action=="edit_expression":
                filename=_filename(body.get("file"))
                if filename not in p["files"]:raise ValueError("Unknown Python file")
                try:
                    source=Projection(p["files"][filename]).replace(body.get("node"),body.get("field"),
                                                                     body.get("before"),body.get("expression"))
                except (SyntaxError,RecursionError) as ex:
                    raise ValueError("Cannot project this source; edit Python directly") from ex
                files={**p["files"],filename:source}
                if sum(len(s.encode()) for s in files.values())>_MAX_SOURCE:raise ValueError("Project exceeds source size limit")
                if source!=p["files"][filename]:_write_source(_project_folder(p["id"]),filename,source)
                return server_auth.json_response({"project":_project(doc,p["id"])})
            if action=="save":
                filename=_filename(body.get("file"));source=body.get("source")
                if not isinstance(source,str) or "\x00" in source:raise ValueError("Source must be Python text")
                files={**p["files"],filename:source}
                if len(files)>_MAX_FILES or sum(len(s.encode()) for s in files.values())>_MAX_SOURCE:raise ValueError("Project exceeds file or size limit")
                _write_source(_project_folder(p["id"]),filename,source)
                return server_auth.json_response({"project":_project(doc,p["id"])})
            if action=="delete":
                if request.headers.get("X-TNS-Internal-Agent")=="1" or body.get("confirmed") is not True:raise ValueError("Operator confirmation required")
                a=_active()
                if a and a["workflow_id"]==p["id"]:raise ValueError("Stop the active execution before deleting its project")
                # Remove only catalog membership; user source stays on disk.
                doc["projects"].pop(p["id"]);doc["active"]=None;_ensure(doc);_write_index(doc)
                return server_auth.json_response({"ok":True})
            if action=="preflight":return server_auth.json_response(preflight(p))
            if action=="run":return server_auth.json_response(_request_run(p))
            raise ValueError("Unknown workflow action")
    except (ValueError,OSError,TypeError,KeyError) as ex:return server_auth.json_response({"error":str(ex)[:500]},code=400)

def shutdown():
    """Best-effort termination of the local run when the Coordinator stops."""
    with _LOCK:
        a=_active()
        if not a:return
        if a["phase"]=="awaiting_approval":
            _terminal(a,"interrupted","Coordinator shut down before approval")
            return
        p=a["process"];a["stop"]=True
        try:os.killpg(p.pid,signal.SIGTERM)
        except ProcessLookupError:pass
    try:p.wait(timeout=3)
    except subprocess.TimeoutExpired:
        try:os.killpg(p.pid,signal.SIGKILL)
        except ProcessLookupError:pass
    with _LOCK:_terminal(a,"interrupted","Coordinator shut down")
