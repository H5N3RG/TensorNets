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
from corpus_builder import atomic_json
import server_auth
import server_state as state

TABS=("graph","network","data","inference","settings","agent")
_lock=threading.RLock()
_checks={}
def _dismissed_path():return Path(state.ROOT)/".tensornets"/"attention-dismissed.json"

def _read_dismissed():
    p=_dismissed_path()
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}

def _notice(tab,kind,target,message,*,title=None,dismissible=False,attempt=""):
    identity=hashlib.sha256(json.dumps([tab,kind,target,attempt],sort_keys=True).encode()).hexdigest()[:24]
    return {"id":identity,"tab":tab,"kind":kind,"target":str(target),"title":title or str(target),
            "message":str(message)[:350],"dismissible":dismissible}

def _python():
    import server_workflows
    return [_notice("graph","python-approval",r["event_id"],"Review exact Python source before local execution.",title=r["name"],attempt=r["revision"]) for r in server_workflows.pending_approvals()]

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
    for fn in (_python,_network,_data,_models,_settings,_agent):
        try:add(fn())
        except (ValueError,KeyError,OSError,TypeError,RuntimeError,AttributeError):continue
    try:dismissed=set(_read_dismissed())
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
        with _lock:
            saved=_read_dismissed()
            saved[notice["id"]]=True
            while len(saved)>1000:saved.pop(next(iter(saved)))
            _dismissed_path().parent.mkdir(parents=True,exist_ok=True)
            atomic_json(_dismissed_path(),saved)
        return server_auth.json_response(snapshot())
    except (ValueError,OSError,KeyError,TypeError) as ex:return server_auth.json_response({"error":str(ex)[:300]},code=400)
