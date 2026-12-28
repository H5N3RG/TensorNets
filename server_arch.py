"""Authenticated Architecture Studio/CLI/Harness API and revision registry."""
import json
import re
import threading
from pathlib import Path

from flask import request
import architecture
import config
import corpus_builder
import server_auth
import server_state

_lock=threading.RLock()
ID=re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")


def root():return Path(server_state.ROOT)/".tensornets"/"architectures"


def _id(value):
    if not isinstance(value,str) or not ID.fullmatch(value) or value in (".",".."):
        raise ValueError("Architecture ID must be a lowercase slug (1–64 characters)")
    return value


def _revisions(id):
    return sorted((root()/id).glob("rev-*.json"))


def _get(id=None,spec=None):
    if id and spec is not None:raise ValueError("Choose id or spec, not both")
    if spec is not None:return architecture.detail(spec)
    if not id:
        with server_state.lock:t=architecture.from_training(server_state.settings["training"])
        return architecture.detail(t)
    name,sep,revision=id.partition("@") if isinstance(id,str) else ("","","")
    _id(name)
    profiles=architecture.profiles()
    if name in profiles:
        if sep:raise ValueError("Built-in profiles are versioned by schema, not user revision")
        label,s=profiles[name];return {**architecture.detail(s),"id":name,"label":label,"builtin":True}
    with _lock:
        rows=_revisions(name)
        if not rows:raise ValueError("Unknown architecture ID")
        if sep:
            if not re.fullmatch(r"[1-9][0-9]{0,5}",revision):raise ValueError("Invalid architecture revision")
            path=root()/name/f"rev-{int(revision):06d}.json"
            if not path.is_file():raise ValueError("Unknown architecture revision")
        else:path=rows[-1]
        stored=json.loads(path.read_text(encoding="utf-8"))
        info=architecture.detail(stored["spec"])
        if info["manifest"]!=stored["manifest"]:raise ValueError("Stored architecture manifest failed integrity validation")
        return {**info,"id":name,"label":name,"revision":stored["revision"],"builtin":False}


def _row(id,info):
    return {"id":id,"label":info.get("label",id),"backend":info["spec"]["backend"],
            "topology":info["spec"]["topology"],"trainable":info["plan"]["trainable"],
            **({"revision":info["revision"]} if "revision" in info else {})}


def dispatch(payload):
    if not isinstance(payload,dict):raise ValueError("Architecture request must be an object")
    action=payload.get("action","list");id=payload.get("id");spec=payload.get("spec")
    if action=="list":
        profiles=[_row(k,_get(k)) for k in architecture.profiles()]
        with _lock:
            rows=[]
            if root().is_dir():
                for p in sorted(root().iterdir()):
                    if p.is_dir() and ID.fullmatch(p.name) and _revisions(p.name):
                        try:rows.append(_row(p.name,_get(p.name)))
                        except (ValueError,OSError,KeyError):continue
        with server_state.lock:active=architecture.from_training(server_state.settings["training"])
        return {"profiles":profiles,"saved":rows,"components":architecture.component_catalog(),"active":active}
    if action in ("inspect","resolve","validate","estimate","plan","export"):
        return _get(id,spec)
    if action in ("create","import","edit"):
        name=_id(id)
        if name in architecture.profiles():raise ValueError("Built-in profiles are immutable; save a new ID")
        if spec is None:raise ValueError("A specification is required")
        info=architecture.detail(spec)
        with _lock:
            rows=_revisions(name)
            if action=="edit" and not rows:raise ValueError("Unknown architecture ID")
            if action!="edit" and rows:raise ValueError("Architecture ID exists; use edit for a new immutable revision")
            revision=int(rows[-1].stem.split("-")[1])+1 if rows else 1
            if revision>999999:raise ValueError("Revision limit reached")
            corpus_builder.atomic_json(root()/name/f"rev-{revision:06d}.json",{"revision":revision,"spec":info["spec"],"manifest":info["manifest"]})
            return {**info,"id":name,"label":name,"revision":revision,"builtin":False}
    if action=="use":
        if not id and spec is None:raise ValueError("Select an architecture ID or specification")
        info=_get(id,spec)
        if not info["plan"]["trainable"]:raise ValueError(info["plan"]["reason"])
        s=info["spec"]
        with server_state.lock:
            if server_state.jobs or server_state.active or server_state.merge_running or (server_state.pipeline or {}).get("status")=="running" or server_state.inference_lock.locked():
                raise ValueError("Wait until training, pipeline, merge and inference are idle")
            t=config.validate_training({**server_state.settings["training"],"model":s["model"],"tokenizer":s["tokenizer"],"experts":s["experts"]})
            if architecture.manifest_for_training(t)!=info["manifest"]:raise ValueError("Architecture activation would alter its manifest")
            workers={}
            for name,pref in server_state.settings["workers"].items():
                slot=pref.get("slot")
                workers[name]={**pref,**({"slot":None,"enabled":False} if slot is not None and slot>=len(t["experts"]) else {})}
            config.save({**server_state.settings,"training":t,"workers":workers})
            server_state.settings.update(training=t,workers=workers)
            server_state.active_run_id=None;server_state.curves.clear();server_state.result.clear();server_state.result["status"]="Not merged yet."
        server_state.event("Architecture",f"Activated validated architecture {info['manifest']['architecture_hash'][:12]}")
        return {**info,"activated":True}
    raise ValueError("Unknown architecture action")


def api():
    err=server_auth._require_api_token()
    if err:return err
    try:
        if request.method=="GET":body={"action":request.args.get("action","list"),"id":request.args.get("id")}
        else:
            if request.content_length and request.content_length>1_000_000:raise ValueError("Architecture request exceeds 1 MiB")
            body=request.get_json(force=True)
        return server_auth.json_response(dispatch(body))
    except (ValueError,TypeError,KeyError,OSError,AttributeError) as ex:
        return server_auth.json_response({"error":str(ex)},code=400)
