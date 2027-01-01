"""Authenticated package development and separate operator approval API."""
import io
from flask import request,send_file
from . import custom_nodes as nodes
import server_auth
import server_state as state

def api():
    err=server_auth._require_api_token()
    if err:return err
    try:
        if request.method=="GET":
            if "export" in request.args:
                if set(request.args)!={"export","package","digest"} or request.args["export"]!="zip":
                    raise ValueError("Export requires exact package and digest")
                data,name=nodes.export_package(state.ROOT,request.args["package"],request.args["digest"])
                result=send_file(io.BytesIO(data),mimetype="application/zip",as_attachment=True,download_name=name,max_age=0)
                result.headers["Cache-Control"]="no-store"
                return result
            if request.args.get("package"):
                return server_auth.json_response(nodes.draft(state.ROOT,request.args["package"]))
            return server_auth.json_response({"packages":nodes.discover(state.ROOT)})
        if request.content_length is not None and request.content_length>512*1024:
            return server_auth.json_response({"error":"Custom node request too large"},code=413)
        body=request.get_json(force=True)
        if not isinstance(body,dict):raise ValueError("Expected object")
        action=body.get("action")
        if action=="scaffold" and set(body)=={"action","package","role"}:
            return server_auth.json_response(nodes.scaffold(state.ROOT,body["package"],body["role"]))
        if action=="fork" and set(body)=={"action","package","operation","params"}:
            return server_auth.json_response(nodes.fork(state.ROOT,body["package"],body["operation"],body["params"]))
        if action=="save" and set(body)=={"action","package","file","content","digest"}:
            return server_auth.json_response(nodes.save(state.ROOT,body["package"],body["file"],body["content"],body["digest"]))
        if action=="request-delete" and set(body)=={"action","package","digest"}:
            return server_auth.json_response(nodes.delete_request(state.ROOT,body["package"],body["digest"]))
        if action=="test" and set(body)=={"action","package","digest"}:
            row=nodes.inspect(state.ROOT,body["package"])
            if row["digest"]!=body["digest"]:raise ValueError("Package changed; reload before testing")
            return server_auth.json_response(nodes.test_package(state.ROOT,body["package"],expected_digest=body["digest"]))
        raise ValueError("Unknown development action; package approval is an operator-only action")
    except (OSError,ValueError,TypeError,KeyError,RuntimeError,RecursionError,OverflowError) as ex:
        return server_auth.json_response({"error":str(ex)[:500]},code=400)

# These challenges bind a panel owner's review to exact package bytes. They are
# not a second authentication factor or a promise to identify a human.
import secrets
import hashlib
import json
import threading
import time
from pathlib import Path
_review_lock=threading.RLock()
_reviews={}
_deletions={}

def _deletion_preview(package,digest):
    import server_nodetorch as graph_api
    import server_graph_runtime as runtime
    if nodes.deletion_digest(state.ROOT,package)!=digest:raise ValueError("Package changed; reload before deleting")
    prefix="custom-"+package+"-"
    def uses(op):return isinstance(op,str) and op.startswith(prefix) and nodes.DIGEST.fullmatch(op[len(prefix):]) is not None
    def walk(graph,path=()):
        for entry in graph.get("nodes",[]):
            key=path+(entry["id"],)
            if entry.get("kind")=="subgraph":yield from walk(entry["graph"],key)
            elif uses(entry.get("operation")):
                yield {"id":"/".join(key),"label":entry.get("label",entry["id"]),"operation":entry["operation"]}
    workflows=[]
    for wid,g in graph_api._read()["workflows"].items():
        refs=list(walk(g))
        if refs:workflows.append({"id":wid,"name":g["name"],"nodes":refs})
    blockers=[]
    ex=runtime._active_for_root()
    if ex:
        live=[k for k,v in ex.row["node_results"].items() if v.get("status") in ("queued","running") and uses(v.get("operation"))]
        if live:blockers.append("Package is used by active or queued nodes in graph "+ex.wid+": "+", ".join(live))
    try:
        with nodes.package_execution_guard(state.ROOT,package,exclusive=True):pass
    except ValueError as ex:blockers.append(str(ex))
    fingerprint=hashlib.sha256(json.dumps(workflows,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    return {"package":package,"digest":digest,"workflows":workflows,"references_sha256":fingerprint,"blockers":blockers}


def _delete_action(body,root):
    import server_graph_runtime as runtime
    package=nodes.slug(body["package"]);digest=body["digest"]
    # Same lock order as launching/saving graphs: no execution can enter
    # between inspection and deletion, nor can a saved graph gain a reference.
    with runtime.workflow_launch_guard(),state.lock:
        preview=_deletion_preview(package,digest)
        if body["action"]=="delete-preview" and set(body)=={"action","package","digest"}:
            now=time.monotonic();challenge=secrets.token_urlsafe(24)
            with _review_lock:
                for key,entry in list(_deletions.items()):
                    if entry[-1]<now:_deletions.pop(key,None)
                if len(_deletions)>=64:_deletions.pop(next(iter(_deletions)))
                _deletions[challenge]=(root,package,digest,preview["references_sha256"],now+300)
            return {**preview,"challenge":challenge}
        if body["action"]!="delete" or set(body)!={"action","package","digest","challenge","confirmed"} or body["confirmed"] is not True:
            raise ValueError("Review and explicit deletion confirmation are required")
        with _review_lock:entry=_deletions.pop(body["challenge"],None)
        if not entry or entry[:4]!=(root,package,digest,preview["references_sha256"]) or entry[-1]<time.monotonic():
            raise ValueError("Package or affected workflows changed; review deletion again")
        if preview["blockers"]:raise ValueError("; ".join(preview["blockers"]))
        result=nodes.delete_package(state.ROOT,package,digest)
        # Invalidate outstanding approval challenges as well as deleted bytes.
        with _review_lock:
            for key,entry in list(_reviews.items()):
                if entry[:2]==(root,package):_reviews.pop(key,None)
            for key,entry in list(_deletions.items()):
                if entry[:2]==(root,package):_deletions.pop(key,None)
        nodes.refresh(state.ROOT)
        return {**result,"workflows":preview["workflows"]}

def approval_api():
    err=server_auth._require_api_token()
    if err:return err
    if request.headers.get("X-TNS-Internal-Agent")=="1":
        return server_auth.json_response({"error":"Agent cannot grant or revoke package trust or delete packages"},code=403)
    try:
        if request.content_length is not None and request.content_length>16384:raise ValueError("Approval request too large")
        body=request.get_json(force=True)
        if not isinstance(body,dict):raise ValueError("Expected object")
        action=body.get("action")
        package=nodes.slug(body.get("package"))
        digest=body.get("digest")
        root=str(Path(state.ROOT).resolve())
        if action in ("delete-preview","delete"):
            return server_auth.json_response(_delete_action(body,root))
        with state.lock:
            if action=="review" and set(body)=={"action","package","digest"}:
                review=nodes.review_package(state.ROOT,package)
                if review["digest"]!=digest:raise ValueError("Package changed; reload the current revision")
                now=time.monotonic();challenge=secrets.token_urlsafe(24)
                with _review_lock:
                    expired=[key for key,entry in _reviews.items() if entry[3]<now]
                    for key in expired:_reviews.pop(key,None)
                    if len(_reviews)>=64:_reviews.pop(next(iter(_reviews)),None)
                    _reviews[challenge]=(root,package,digest,now+300)
                return server_auth.json_response({**review,"challenge":challenge})
            if action=="approve" and set(body)=={"action","package","digest","challenge","reviewed"}:
                if body["reviewed"] is not True:raise ValueError("Explicit package review confirmation is required")
                with _review_lock:entry=_reviews.pop(body["challenge"],None)
                if not entry or entry[:3]!=(root,package,digest) or entry[3]<time.monotonic():
                    raise ValueError("Review expired or changed; review the current package")
                nodes.authorize(state.ROOT,package,digest)
                return server_auth.json_response(nodes.draft(state.ROOT,package))
            if action=="revoke" and set(body)=={"action","package","digest"}:
                nodes.revoke(state.ROOT,package,expected_digest=digest)
                return server_auth.json_response(nodes.draft(state.ROOT,package))
            raise ValueError("Invalid operator approval action")
    except (OSError,ValueError,TypeError,KeyError,RuntimeError,RecursionError,OverflowError) as ex:
        return server_auth.json_response({"error":str(ex)[:500]},code=400)
