"""Authenticated local operator boundary for the optional broker bulletin board."""
import ipaddress
import json
import os
from pathlib import Path
import tempfile
import threading
import urllib.error
import urllib.request
from urllib.parse import urlsplit

from flask import request
from tensornets.network.broker_board import _url, _roles, _text
import config
import server_auth
import server_state as state
from tensornets.network import server_workers

_lock=threading.RLock()


def _path():
    return Path(state.ROOT)/".tensornets"/"network-board.json"


def _read():
    p=_path()
    if not p.exists():return {}
    if p.is_symlink() or not p.is_file():raise ValueError("Invalid local board configuration")
    return json.loads(p.read_text(encoding="utf-8"))


def _write(doc):
    p=_path()
    p.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix="board-",dir=p.parent)
    try:
        with os.fdopen(fd,"w",encoding="utf-8") as f:
            json.dump(doc,f);f.flush();os.fsync(f.fileno())
        os.replace(tmp,p)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        return None


def _transport_url(value):
    url=_url(value)
    parsed=urlsplit(url)
    if parsed.scheme=="http":
        host=parsed.hostname.lower()
        trusted=host=="localhost" or host.endswith(".ts.net")
        try:
            ip=ipaddress.ip_address(host)
            trusted=trusted or ip.is_loopback or (ip.version==4 and (ip in ipaddress.ip_network("10.0.0.0/8") or ip in ipaddress.ip_network("172.16.0.0/12") or ip in ipaddress.ip_network("192.168.0.0/16") or ip in ipaddress.ip_network("100.64.0.0/10"))) or (ip.version==6 and ip in ipaddress.ip_network("fc00::/7"))
        except ValueError:pass
        if not trusted:raise ValueError("Use HTTPS for public Broker connections; HTTP is only permitted for trusted LAN / Tailnet addresses")
    return url


def _http(url, path, body, headers):
    url=_transport_url(url)
    req=urllib.request.Request(url+path,data=json.dumps(body).encode(),headers={"Content-Type":"application/json",**headers},method="POST")
    try:
        with urllib.request.build_opener(_NoRedirect()).open(req,timeout=4) as resp:
            raw=resp.read(4*1024**2+1)
            if len(raw)>4*1024**2:raise ValueError("Broker response too large")
            return json.loads(raw)
    except urllib.error.HTTPError as ex:
        # Do not echo arbitrary remote error content, potentially private LLM or
        # operator text. The status code is enough to diagnose the failure.
        raise RuntimeError(f"Broker rejected request (HTTP {ex.code})") from None
    except (OSError,ValueError) as ex:
        raise RuntimeError("Broker unavailable or returned invalid metadata") from None


def _allowed():
    return [r for r in ("worker","coordinator") if state.settings["roles"].get(r)]


def _caps():
    caps=server_workers.own_capabilities()
    return {k:caps.get(k) for k in ("backend","ram_gb","vram_gb") if caps.get(k) is not None}


def _contact():
    host=state.settings["network"]["advertise_host"]
    if ":" in host and not host.startswith("["):host="["+host+"]"
    return _url(f"http://{host}:{state.active_address['port']}")


def _local_status(doc):
    return {"enabled":bool(doc),"broker_url":doc.get("url",""),"roles":doc.get("roles",[]),"local_allowed_roles":_allowed(),"local_capabilities":_caps()}


def _remote(doc,body):
    return _http(doc["url"],"/api/broker/v1/board",body,{"X-Board-Member":doc["id"],"X-Board-Key":doc["credential"]})


def heartbeat():
    with _lock:
        doc=_read()
        if not doc:return {"enabled":False}
        allowed=[r for r in doc["roles"] if r in _allowed()]
        return _remote(doc,{"action":"heartbeat","roles":allowed,"capabilities":_caps()})


def run_board_loop(stop):
    while not stop.is_set():
        try:heartbeat()
        except (RuntimeError,ValueError,OSError,KeyError):pass
        stop.wait(10)


def requirements(workflow,revision):
    import server_workflows
    with server_workflows._LOCK:
        project=server_workflows._project(server_workflows._index(),workflow)
        if project["revision"]!=revision:raise ValueError("Python source changed; reload the project")
        if not server_workflows.preflight(project)["ready"]:raise ValueError("Python source has syntax errors")
    # Arbitrary Python cannot have its compute requirements reliably inferred
    # from static source. An offer is coordination metadata, not code dispatch.
    return [{"kind":"python","placement":"operator-managed","requirements":"not-inferred"}]


def api():
    err=server_auth._require_api_token()
    if err:return err
    try:
        with _lock:
            doc=_read()
            if request.method=="GET":
                status=_local_status(doc)
                if state.settings["roles"].get("broker"):
                    status["host"]=state.broker_service.board.admin_snapshot()
                if doc:
                    try:status["board"]=heartbeat()
                    except RuntimeError as ex:status["error"]=str(ex)
                return server_auth.json_response(status)
            body=request.get_json(silent=True)
            if not isinstance(body,dict):raise ValueError("Expected board JSON object")
            action=body.get("action")
            if action=="join":
                if doc:raise ValueError("Leave the current board first")
                if set(body)-{"action","url","roles","token"}:raise ValueError("Invalid board join")
                url=_transport_url(body["url"]);roles=_roles(body["roles"])
                if not set(roles)<=set(_allowed()):raise PermissionError("Enable these roles yourself under Local roles before joining")
                headers={}
                token=body.get("token")
                if token:
                    if not server_auth.valid_token(token):raise ValueError("Invalid Broker token")
                    headers["X-Broker-Token"]=token
                else:
                    peer=state.radar_manager.get_outbound_auth(url)
                    if peer:headers={"X-Peer-Id":peer[0],"X-Peer-Secret":peer[1]}
                    elif config.active_broker_url(state.settings)==url and state.settings["broker"].get("token"):
                        headers["X-Broker-Token"]=state.settings["broker"]["token"]
                    else:raise ValueError("Configure Broker credentials or enter its token in Network")
                resp=_http(url,"/api/broker/v1/board/join",{"name":state.settings["instance"]["name"],"roles":roles,"capabilities":_caps(),"contact_url":_contact() if "coordinator" in roles else ""},headers)
                doc={"url":url,"roles":roles,"id":resp["member"]["id"],"credential":resp["credential"]}
                _write(doc)
                return server_auth.json_response({**_local_status(doc),"board":heartbeat()})
            if action=="preview":
                if not state.settings["roles"].get("coordinator"):raise PermissionError("Coordinator role required")
                return server_auth.json_response({"requirements":requirements(body.get("workflow"),body.get("revision"))})
            if action=="leave":
                # Disable membership locally even when the remote Broker is
                # offline. Existing direct worker permissions are untouched.
                warning=""
                if doc:
                    try:_remote(doc,{"action":"leave"})
                    except RuntimeError:warning="Broker unreachable; its membership expires after its offline timeout"
                    _write({})
                return server_auth.json_response({**_local_status({}),"warning":warning})
            if not doc:raise ValueError("Broker board is disabled")
            local_roles=set(doc["roles"]) & set(_allowed())
            if action in ("publish","decide","withdraw") and "coordinator" not in local_roles:raise PermissionError("Coordinator board membership required")
            if action in ("apply","cancel") and "worker" not in local_roles:raise PermissionError("Worker board membership required")
            if action=="publish":
                if set(body)!={"action","title","workflow","revision","slots","ttl_hours"}:raise ValueError("Invalid publish request")
                payload={"action":"publish","title":_text(body["title"],"Offer title",120),"revision":body["revision"],"requirements":requirements(body["workflow"],body["revision"]),"slots":body["slots"],"ttl_hours":body["ttl_hours"]}
            elif action in ("apply","decide","withdraw","cancel"):
                payload=body
            else:raise ValueError("Unknown board action")
            # Reflect revoked local roles before sending any mutation.
            heartbeat()
            return server_auth.json_response({**_local_status(doc),"board":_remote(doc,payload)})
    except PermissionError as ex:return server_auth.json_response({"error":str(ex)},code=403)
    except (ValueError,TypeError,KeyError,OSError) as ex:return server_auth.json_response({"error":str(ex)},code=400)
    except RuntimeError as ex:return server_auth.json_response({"error":str(ex)},code=502)
