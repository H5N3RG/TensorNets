"""Authenticated local package development API. No trust-grant HTTP route."""
from flask import request
from . import custom_nodes as nodes
import server_auth
import server_state as state

def api():
    err=server_auth._require_api_token()
    if err:return err
    try:
        if request.method=="GET":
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
        if action=="save" and set(body)=={"action","package","file","content","digest"}:
            return server_auth.json_response(nodes.save(state.ROOT,body["package"],body["file"],body["content"],body["digest"]))
        if action=="test" and set(body)=={"action","package","digest"}:
            row=nodes.inspect(state.ROOT,body["package"])
            if row["digest"]!=body["digest"]:raise ValueError("Package changed; reload before testing")
            return server_auth.json_response(nodes.test_package(state.ROOT,body["package"],expected_digest=body["digest"]))
        raise ValueError("Unknown action; authorizing Python requires a local terminal")
    except (OSError,ValueError,TypeError,KeyError,RuntimeError,RecursionError,OverflowError) as ex:
        return server_auth.json_response({"error":str(ex)[:500]},code=400)
