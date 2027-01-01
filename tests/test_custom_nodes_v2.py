"""Actual forked preparation, verified reference interchange and native training."""
import copy
import io
import zipfile
import json
import os
import shlex
import time
from pathlib import Path
from urllib.parse import urlparse

import pytest
import node
import nodetorch
import prepared_peer
import server_agent
import server_graph_runtime as runtime
import server_preprocessing
import server_state as state
import server_training
from tensornets.extensions import custom_nodes as sdk
from test_custom_nodes import ROOT
from test_dataset_workspace import finish_preparation
from test_graph_execution import setup_graph,save_graph,start_graph,run_worker_job,wait_graph,add_native
from test_graph_typed_data import typed_graph,protocol18,await_preparation
from test_nodetorch import workspace,edge
from test_network_rework import isolated_net_server

def _edit(root,row,name,content):
    return sdk.save(root,row["package"],name,content,row["digest"])

def make_inspector(root):
    row=sdk.scaffold(root,"reference-inspector","operation")
    m=row["manifest"]
    m.update(inputs={"dataset":"PreparedDataset","tokenizer":"Tokenizer"},
             outputs={"dataset":"PreparedDataset","tokenizer":"Tokenizer","counts":"Json"},
             parameters={},planner={"kind":"passthrough","outputs":{"dataset":"dataset","tokenizer":"tokenizer"}})
    row=_edit(root,row,"manifest.json",json.dumps(m))
    row=_edit(root,row,"example.json",json.dumps({"mode":"graph","instructions":"Connect identical prepared dataset and tokenizer references.","params":{}}))
    code="""from tensornets.extensions.sdk import TNSNode, NodeContext
class Node(TNSNode):
    def execute(self, context, inputs, params):
        d,t=inputs["dataset"],inputs["tokenizer"]
        if d["preparation_sha256"]!=t["preparation_sha256"] or d["tokenizer_hash"]!=t["tokenizer_hash"]:
            raise ValueError("Reference mismatch")
        if sum(sum(s.values()) for s in d["counts"])!=d["tokens"]:
            raise ValueError("Token count mismatch")
        return {"dataset":d,"tokenizer":t,"counts":d["counts"]}
"""
    return _edit(root,row,"node.py",code)

def test_actual_fork_prepares_worker_dataset_and_native_trainer(workspace,tmp_path,monkeypatch):
    client,hdr=setup_graph(workspace,tmp_path,monkeypatch);protocol18()
    g=typed_graph(kind="byte",budget=2048)
    original=next(n for n in g["nodes"] if n["id"]=="tokens")
    source=next(n for n in g["nodes"] if n["id"]=="data")
    raw=sdk.fork(tmp_path,"raw-fork","tns-dataset",{k:source["params"][k] for k in ("ref","allow_partial")})
    source.update(operation=raw["operation"],params={k:source["params"][k] for k in ("ref","allow_partial")})
    command="tns custom-node fork prepare-fork --operation tns-prepare-data --params "+shlex.quote(json.dumps(original["params"]))
    row=server_agent._agent_tool_tns({"command":command})
    assert row["manifest"]["api_version"]==2 and row["graph_example"] and not row["trusted"]
    assert row["manifest"]["parameters"]["token_budget"]["default"]==2048
    # Change the declarative recipe itself, not just the native node's label/defaults.
    m=row["manifest"];m["planner"]["parameters"]["token_budget"]={"value":3072}
    row=_edit(tmp_path,row,"manifest.json",json.dumps(m))
    marker=tmp_path/"executed-after-preflight"
    row=_edit(tmp_path,row,"node.py",row["files"]["node.py"]+f"\nfrom pathlib import Path\nPath({str(marker)!r}).touch()\n")
    inspector=make_inspector(tmp_path)
    assert not row["trusted"] and not inspector["trusted"]
    original.update(operation=row["operation"],params=original["params"])
    add_native(g,"check",inspector["operation"])
    for e in g["edges"]:
        if e["from"]["node"]=="tokens" and e["to"]["node"]=="train":e["from"]={"node":"check","port":"dataset"}
        if e["from"]["node"]=="tokens" and e["to"]["node"]=="model":e["from"]={"node":"check","port":"tokenizer"}
    g["edges"] += [edge("tokens-check","tokens","tokens","check","dataset"),edge("tok-check","tokens","tokenizer","check","tokenizer")]
    # The untrusted draft is visible for existing graphs but cannot run.
    assert not runtime.compile_graph(g)["ready"]
    assert not marker.exists() and not server_preprocessing._active
    for p in (row,inspector,raw):sdk.authorize(tmp_path,p["package"],p["digest"])
    plan=runtime.compile_graph(g);assert plan["ready"],plan
    assert plan["plans"]["tokens"]["outputs"]["tokens"]["recipe"]["token_budget"]==3072
    assert plan["plans"]["train"]["recipe"]["prepared_data"]["producer"]=="tokens"
    assert not marker.exists() and not server_preprocessing._active and not state.jobs
    wrong=copy.deepcopy(g)
    add_native(wrong,"other","tns-prepare-data",original["params"])
    wrong["edges"]=[e for e in wrong["edges"] if e["id"]!="tok-check"]
    wrong["edges"] += [edge("other-data","data","dataset","other","dataset"),
                       edge("other-pool","pool","pool","other","pool"),
                       edge("other-tokenizer","other","tokenizer","check","tokenizer")]
    blocked=runtime.compile_graph(wrong)
    assert not blocked["ready"] and any("same prepared artifact" in e["message"] for e in blocked["errors"])
    peer=prepared_peer.Peer("http://127.0.0.1:8700",tmp_path/".tensornets")
    try:
        start_graph(client,hdr,g);await_preparation()
        assert marker.exists()
        task=finish_preparation(client,hdr,peer)
        monkeypatch.setattr(node,"_prepared_peer",peer)
        job=run_worker_job(client,hdr,monkeypatch,18)
        assert job["token_preparation"]["recipe_id"]==task["id"] and job["token_preparation"]["tokens"]==3072
        receipt=wait_graph(client,hdr);assert receipt["status"]=="completed",receipt
        forked=receipt["node_results"]["tokens"]["outputs"]
        checked=receipt["node_results"]["check"]["outputs"]
        assert checked["dataset"]==forked["tokens"] and checked["tokenizer"]==forked["tokenizer"]
        assert checked["counts"]==forked["tokens"]["counts"]
        assert forked["metadata"]["document_boundaries"]["available"] is False
        assert forked["metadata"]["chunk_boundaries"]["available"] is False
        assert forked["metadata"]["tokens"]==3072 and forked["metadata"]["counts"]==checked["counts"]
        assert forked["tokens"]["preparation_id"]==task["id"]
        assert forked["tokens"]["tokenizer_hash"]==job["token_preparation"]["tokenizer_hash"]==forked["tokenizer"]["tokenizer_hash"]
        assert server_training.load_run_meta(job["run_id"])["graph_run"]["prepared_data"]==forked["tokens"]
        assert (state.RUN/job["run_id"]/"merged.safetensors").is_file()
        library=sdk.fork(tmp_path,"prepared-fork","tns-prepared-dataset",{"preparation_id":task["id"],"preparation_sha256":forked["tokens"]["preparation_sha256"]})
        sdk.authorize(tmp_path,library["package"],library["digest"])
        reuse=copy.deepcopy(g)
        reuse["nodes"]=[n for n in reuse["nodes"] if n["id"] not in ("data","pool")]
        reuse["edges"]=[e for e in reuse["edges"] if e["from"]["node"] not in ("data","pool")]
        next(n for n in reuse["nodes"] if n["id"]=="tokens").update(operation=library["operation"],params={})
        start_graph(client,hdr,reuse)
        second=run_worker_job(client,hdr,monkeypatch,18)
        assert second["token_preparation"]==job["token_preparation"]
        assert wait_graph(client,hdr)["status"]=="completed"
        assert not server_preprocessing._active
        # A reviewed node cannot change the actual service request after preflight.
        modified=_edit(tmp_path,row,"node.py",row["files"]["node.py"].replace('recipe = dict(context.planned_parameters)','recipe = dict(context.planned_parameters); recipe["token_budget"] += 1'))
        assert not modified["trusted"]
        sdk.authorize(tmp_path,modified["package"],modified["digest"])
        changed=copy.deepcopy(g)
        next(n for n in changed["nodes"] if n["id"]=="tokens")["operation"]=modified["operation"]
        assert runtime.compile_graph(changed)["ready"] # preflight remains inert
        start_graph(client,hdr,changed)
        failed=wait_graph(client,hdr)
        assert failed["status"]=="failed" and "differs from the preflight plan" in failed["message"]
        assert not state.jobs and not server_preprocessing._active
        forged=_edit(tmp_path,inspector,"node.py",inspector["files"]["node.py"].replace('return {"dataset":d,','return {"dataset":{**d,"tokens":d["tokens"]+1},'))
        sdk.authorize(tmp_path,forged["package"],forged["digest"])
        next(n for n in reuse["nodes"] if n["id"]=="check")["operation"]=forged["operation"]
        assert runtime.compile_graph(reuse)["ready"]
        start_graph(client,hdr,reuse)
        failed=wait_graph(client,hdr)
        assert failed["status"]=="failed" and "Native reference output differs" in failed["message"]
        assert not state.jobs and not server_preprocessing._active
    finally:
        if runtime._active_for_root():runtime.request_stop()
        peer.close()

def test_fork_source_contracts_and_type_restrictions(workspace,tmp_path,monkeypatch):
    client,hdr=setup_graph(workspace,tmp_path,monkeypatch)
    with pytest.raises(ValueError,match="Unknown or inactive"):
        sdk.fork(tmp_path,"bad-param","tns-dataset",{"ref":"file:graph.txt","token_budget":1})
    a=sdk.fork(tmp_path,"raw-lib","tns-dataset",{"ref":"file:graph.txt"})
    assert set(a["manifest"]["parameters"])=={"ref","allow_partial"}
    sdk.authorize(tmp_path,a["package"],a["digest"])
    url="/api/custom-nodes?export=zip&package=raw-lib&digest="+a["digest"]
    assert client.get(url).status_code==403
    assert client.get(url.replace(a["digest"],"0"*64),headers=hdr).status_code==400
    downloaded=client.get(url,headers=hdr)
    assert downloaded.status_code==200 and downloaded.content_type=="application/zip"
    files,digest=sdk.snapshot(tmp_path,"raw-lib")
    with zipfile.ZipFile(io.BytesIO(downloaded.data)) as archive:
        assert set(archive.namelist())=={"raw-lib/"+name for name in files}
        for name,data in files.items():assert archive.read("raw-lib/"+name)==data

    catalog=client.get("/api/graph",headers=hdr).json["core_catalog"]
    assert catalog["tns-prepare-data"]["forkable"] and catalog["tns-prepared-dataset"]["forkable"]
    assert not catalog["tns-train"].get("forkable")
    with pytest.raises(ValueError,match="not forkable"):
        sdk.fork(tmp_path,"bad","tns-train")
    with pytest.raises(ValueError,match="real Graph"):
        sdk.test_package(tmp_path,a["package"])
    row=sdk.scaffold(tmp_path,"invalid-ref","init")
    m=row["manifest"];m["outputs"]={"dataset":"PreparedDataset"}
    updated=_edit(tmp_path,row,"manifest.json",json.dumps(m))
    assert "planner mapping" in updated["error"]

def test_fork_context_menu_browser(workspace,tmp_path,monkeypatch):
    browser_path=os.environ.get("TNS_UI_BROWSER")
    if not browser_path:pytest.skip("Set TNS_UI_BROWSER")
    from playwright.sync_api import sync_playwright,expect
    client,hdr=setup_graph(workspace,tmp_path,monkeypatch);protocol18()
    g=typed_graph(kind="byte",budget=2048)
    positions={"data":(40,40),"tokens":(300,40),"model":(560,40),"opt":(820,40),
               "sched":(1080,40),"pool":(40,380),"train":(560,380),"out":(820,380),"infer":(1080,380)}
    for entry in g["nodes"]:entry["x"],entry["y"]=positions[entry["id"]]
    save_graph(client,hdr,g)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=browser_path,headless=True,args=["--no-sandbox","--disable-dev-shm-usage","--disable-gpu"])
        try:
            page=browser.new_page(viewport={"width":1920,"height":1080})
            errors=[];page.on("pageerror",lambda e:errors.append(str(e)))
            page.add_init_script("localStorage.setItem('tn','isolated-graph-admin')")
            def serve(route):
                u=urlparse(route.request.url)
                if u.path=="/":return route.fulfill(status=200,content_type="text/html",body=(ROOT/"ui.html").read_bytes())
                if u.path.startswith("/assets/") and (ROOT/u.path.lstrip("/")).is_file():
                    mime="text/css" if u.path.endswith(".css") else "application/javascript" if u.path.endswith(".js") else "image/svg+xml"
                    return route.fulfill(status=200,content_type=mime,body=(ROOT/u.path.lstrip("/")).read_bytes())
                payload=route.request.post_data_json if route.request.method=="POST" else None
                with client.application.test_client() as c:
                    r=c.open(u.path+("?" + u.query if u.query else ""),method=route.request.method,headers=hdr,json=payload)
                    return route.fulfill(status=r.status_code,content_type=r.content_type,body=r.get_data())
            page.route("http://tns.test/**",serve);page.goto("http://tns.test/")
            page.locator("#graph-nav").click()
            expect(page.locator("#graph-node-tokens")).to_be_visible()
            page.locator("#graph-zoom-fit").click()
            head=page.locator("#graph-node-tokens .graph-node-head")
            expect(head).to_be_visible()
            # Focused keyboard context action opens the same accessible menu
            # while avoiding timing-dependent canvas zoom hit-testing.
            head.focus()
            head.press("Shift+F10")
            action=page.get_by_role("menuitem",name="Fork as Custom Node")
            expect(action).to_be_visible()
            page.on("dialog",lambda dialog:dialog.accept("browser-fork"))
            action.click()
            expect(page.locator("#custom-title")).to_have_text("browser-fork",timeout=10000)
            assert "context.call_service" in page.locator("#custom-source").input_value()
            expect(page.locator("#custom-contract-preview")).to_contain_text("PreparedDataset")
            expect(page.locator("#custom-test")).to_be_disabled()
            row=sdk.inspect(tmp_path,"browser-fork")
            assert row["manifest"]["parameters"]["token_budget"]["default"]==2048
            with page.expect_download(timeout=10000) as downloaded:
                page.locator("#custom-export").click()
            file=tmp_path/"fork.zip";downloaded.value.save_as(file)
            with zipfile.ZipFile(file) as archive:
                assert "browser-fork/manifest.json" in archive.namelist()
                assert all("trust.json" not in name for name in archive.namelist())

            assert not errors,errors
        finally:browser.close()


def test_v2_upgrade_preserves_v1_trust_and_cli_fork(tmp_path):
    import shutil
    import subprocess
    import sys
    import cli
    import config
    target=tmp_path/"installed";target.mkdir()
    shutil.copytree(ROOT/"samples"/"custom_nodes"/"text-count",target/"custom_nodes"/"text-count")
    old=sdk.inspect(target,"text-count")
    assert old["manifest"]["api_version"]==1
    sdk.authorize(target,"text-count",old["digest"])
    cli._sync_update_files(ROOT,target)
    assert sdk.inspect(target,"text-count")["trusted"] and sdk.inspect(target,"text-count")["digest"]==old["digest"]
    assert not config.missing_network_layout(target)
    result=subprocess.run([sys.executable,str(target/"cli.py"),"custom-node","fork","local-fork","--operation","tns-prepare-data","--params",'{"token_budget":4096}'],capture_output=True,text=True,timeout=30)
    assert result.returncode==0,result.stderr
    row=json.loads(result.stdout)
    assert row["manifest"]["api_version"]==2 and row["manifest"]["parameters"]["token_budget"]["default"]==4096
    assert not row["trusted"]
    out=tmp_path/"local-fork.zip"
    command=[sys.executable,str(target/"cli.py"),"custom-node","export","local-fork","--digest",row["digest"],"--output",str(out)]
    exported=subprocess.run(command,capture_output=True,text=True,timeout=30)
    assert exported.returncode==0,exported.stderr
    with zipfile.ZipFile(out) as archive:assert "local-fork/node.py" in archive.namelist()
    assert subprocess.run(command,capture_output=True,text=True,timeout=30).returncode!=0
