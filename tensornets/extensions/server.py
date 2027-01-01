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
import threading
import time
from pathlib import Path
_review_lock=threading.RLock()
_reviews={}

def approval_api():
    err=server_auth._require_api_token()
    if err:return err
    if request.headers.get("X-TNS-Internal-Agent")=="1":
        return server_auth.json_response({"error":"Agent cannot grant or revoke package trust"},code=403)
    try:
        if request.content_length is not None and request.content_length>16384:raise ValueError("Approval request too large")
        body=request.get_json(force=True)
        if not isinstance(body,dict):raise ValueError("Expected object")
        action=body.get("action")
        package=nodes.slug(body.get("package"))
        digest=body.get("digest")
        root=str(Path(state.ROOT).resolve())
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
