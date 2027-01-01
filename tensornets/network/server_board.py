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
    """Derive a conservative workload description without requiring a currently
    available worker. This is metadata inspection, not execution preflight.
    """
    import nodetorch
    import server_nodetorch
    import server_graph_runtime as runtime
    import graph_data_jobs
    import core
    with state.lock:
        doc=server_nodetorch._read()
        if workflow not in doc["workflows"]:raise ValueError("Unknown saved workflow")
        graph=nodetorch.validate(doc["workflows"][workflow])[0]
        if server_nodetorch._revision(workflow,graph)!=revision:raise ValueError("Workflow revision changed; reload the saved graph")
        precision=state.settings["hardware"]["precision"]
    if nodetorch.diagnostics(graph):raise ValueError("Connect all required graph inputs before publishing")
    nodes,links=runtime._flatten(graph)
    if any(n.get("kind")!="core" or n.get("operation") not in runtime.PLANNERS for n in nodes.values()):
        raise ValueError("Publish only native executable workflows")
    import nodetorch_ops
    used={binding[0] for ports in links.values() for binding in ports.values() if binding}
    if not any(nodetorch_ops.CORE[n["operation"]]["role"]=="init" for n in nodes.values()) or not any(nodetorch_ops.CORE[n["operation"]]["role"]=="exit" for n in nodes.values()):
        raise ValueError("Workflow needs a valid source and output")
    for key,n in nodes.items():
        spec=nodetorch_ops.CORE[n["operation"]]
        if key not in used and spec["role"]!="exit":raise ValueError("Connect all non-terminal operations before publishing")
        if any(binding is None and port not in spec.get("optional_inputs",[]) for port,binding in links[key].items()):raise ValueError("Connect all required leaf inputs before publishing")

    if any(n.get("operation")=="tns-posttrain" for n in nodes.values()):
        raise ValueError("Posttraining workload offers are not yet supported")
    rows=[]
    for key,n in nodes.items():
        if n.get("operation")!="tns-train":continue
        model_link=links[key].get("model"); data_link=links[key].get("tokens")
        if not model_link or not data_link:raise ValueError("Trainer needs a model and prepared tokens")
        model=nodes[model_link[0]]
        provider=nodes[data_link[0]]
        if model.get("operation")!="tns-model" or (links[model_link[0]].get("tokenizer") or ("",))[0]!=data_link[0]:
            raise ValueError("Model/tokenizer lineage differs from the training data")
        opt_link=links[key].get("optimizer");sched_link=links[key].get("scheduler")
        if not opt_link or not sched_link or nodes[opt_link[0]].get("operation")!="torch-optimizer" or nodes[sched_link[0]].get("operation")!="torch-scheduler" or links[opt_link[0]].get("model")!=model_link or links[sched_link[0]].get("optimizer")!=opt_link:
            raise ValueError("Trainer optimizer/scheduler model lineage is inconsistent")
        p=provider["params"]
        operation=provider["operation"]
        if operation=="tns-prepare-data":
            tokenizer_type=p["tokenizer_type"]; vocab=p["vocab_size"] if tokenizer_type=="bpe" else 256
        elif operation=="tns-tokenizer":
            tokenizer_type=p["type"]; vocab=p["vocab_size"] if tokenizer_type=="bpe" else 256
        elif operation=="tns-prepared-dataset":
            artifact=graph_data_jobs.prepared_artifact(p["preparation_id"],p["preparation_sha256"])
            tokenizer_type=artifact["recipe"]["tokenizer_type"]; vocab=artifact["recipe"]["vocab_size"] if tokenizer_type=="bpe" else 256
        else:raise ValueError("Unsupported prepared-token provider")
        m=dict(model["params"]);arch=m.pop("architecture");specialists=m.pop("specialist_count") if arch=="flexolmo" else 0
        m.pop("specialist_count",None);top=m.pop("flex_top_k")
        t=config.operator_default_training()
        t["model"].update(m,arch_type=arch,vocab_size=vocab)
        t["tokenizer"].update(type=tokenizer_type,vocab_size=vocab,path="")
        t["experts"]=[]
        if arch=="flexolmo":
            t["model"]["flex_top_k"]=top
            t["experts"]=[{"name":f"specialist{i}","width":m["d_model"]*m["ffn_mult"]} for i in range(specialists)]
        t=config.validate_training(t)
        count=core.count_parameters(t)["total"]
        p=n["params"]
        # These are descriptive estimates, NOT a GPU fit guarantee. The total
        # parameter footprint is for all model weights, not per FlexOlmo worker.
        # Full forward/backward activations, optimizer and framework overhead
        # are not included. Different workers can use different precisions.
        rows.append({"architecture":arch,"parameters":int(count),"context":int(m["ctx_len"]),"batch_size":max(p["batch_size"],p["expert_batch_size"]) if specialists else p["batch_size"],"steps":max(p["steps"],p["expert_steps"]) if specialists else p["steps"],"precision":precision,"specialists":specialists,"weight_bytes_lower_bound":int(count)*2})
    if not rows:raise ValueError("No supported causal LM trainer in this workflow")
    return rows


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
