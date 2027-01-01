"""Installed extensions share the real graph runtime; source discovery is inert."""
import copy
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

import pytest
import cli
import config
import nodetorch
import nodetorch_ops
import server_agent
import server_graph_runtime as runtime
import server_state as state
from tensornets.extensions import custom_nodes as sdk
from test_graph_execution import setup_graph, publish_small_model, add_native, save_graph, wait_graph
from test_nodetorch import workspace,edge
from test_network_rework import isolated_net_server

ROOT=Path(__file__).resolve().parents[1]

def make_text_counter(root):
    import shutil
    shutil.copytree(ROOT/"samples"/"custom_nodes"/"text-count",root/"custom_nodes"/"text-count")
    return sdk.inspect(root,"text-count")


def test_actual_native_inference_flows_into_custom_node(workspace,tmp_path,monkeypatch):
    client,hdr=setup_graph(workspace,tmp_path,monkeypatch)
    ref=publish_small_model()
    state.nodes.clear();state.settings["workers"]={}
    row=make_text_counter(tmp_path)
    op=row["operation"]
    g=nodetorch.empty()
    add_native(g,"load","tns-load-model",{"model_ref":ref})
    add_native(g,"infer","tns-inference",{"prompt":"The sun","max_tokens":3,"temperature":0.0})
    add_native(g,"count",op)
    g["edges"]=[edge("a","load","artifact","infer","artifact"),edge("b","infer","text","count","text")]
    catalog=client.get("/api/graph",headers=hdr).json["core_catalog"]
    assert catalog[op]["hidden"]
    rev=save_graph(client,hdr,g)
    # Imported graph cannot make code executable; trust endpoints do not exist.
    assert client.post("/api/custom-nodes",headers=hdr,json={"action":"trust","package":"text-count","digest":row["digest"]}).status_code==400
    assert client.post("/api/graph",headers=hdr,json={"action":"run","revision":rev}).status_code==409
    with pytest.raises(ValueError,match="Digest changed"):
        sdk.authorize(tmp_path,"text-count","0"*64)
    sdk.authorize(tmp_path,"text-count",row["digest"])
    assert sdk.test_package(tmp_path,"text-count")["passed"]
    assert not client.get("/api/graph",headers=hdr).json["core_catalog"][op]["hidden"]
    assert set(nodetorch_ops.CORE)==set(runtime.PLANNERS)==set(runtime.RUNNERS)
    report=client.post("/api/graph",headers=hdr,json={"action":"preflight","revision":rev}).json
    assert report["ready"],report
    assert report["placements"]["count"]["worker"]=="Coordinator"
    run=client.post("/api/graph",headers=hdr,json={"action":"run","revision":rev})
    assert run.status_code==200,run.data
    done=wait_graph(client,hdr)
    assert done["status"]=="completed",done
    actual=done["node_results"]["infer"]["outputs"]["text"]
    assert done["node_results"]["count"]["outputs"]=={"length":len(actual.encode())}
    assert not state.jobs
    sdk.revoke(tmp_path,"text-count")
    assert not client.post("/api/graph",headers=hdr,json={"action":"preflight","revision":rev}).json["ready"]
    sdk.authorize(tmp_path,"text-count",row["digest"])
    path=tmp_path/"custom_nodes"/"text-count"/"node.py"
    path.write_text(path.read_text()+"\n# edit invalidates exact trust\n")
    stale=client.get("/api/graph",headers=hdr).json
    assert stale["revision"]==rev and stale["core_catalog"][op]["hidden"]
    assert not client.post("/api/graph",headers=hdr,json={"action":"preflight","revision":rev}).json["ready"]
    # Restarted registry restores the older inert schema from persisted history.
    import tensornets.extensions.custom_nodes as registry
    monkeypatch.setattr(registry,"_registry_root",None)
    current=client.get("/api/graph",headers=hdr).json
    assert current["graph"]["nodes"][-1]["operation"]==op
    assert not current["core_catalog"][op]["custom_ready"]

def test_scaffold_agent_edit_and_no_import_until_approval(workspace,tmp_path,monkeypatch):
    client,hdr=setup_graph(workspace,tmp_path,monkeypatch)
    assert client.get("/api/custom-nodes").status_code==403
    row=server_agent._agent_tool_tns({"command":"tns custom-node scaffold alpha --role init"})
    assert row["package"]=="alpha" and not row["trusted"]
    assert (tmp_path/"custom_nodes"/"alpha"/"tests"/"test_node.py").is_file()
    assert server_agent._agent_tool_tns({"command":"tns custom-node list"})["packages"][0]["package"]=="alpha"
    marker=tmp_path/"never-before-execution"
    code=row["files"]["node.py"]+f"\nfrom pathlib import Path\nPath({str(marker)!r}).touch()\n"
    command="tns custom-node save alpha --file node.py --digest "+row["digest"]+" --content "+shlex.quote(code)
    changed=server_agent._agent_tool_tns({"command":command})
    assert not changed["trusted"] and changed["digest"]!=row["digest"]
    assert not marker.exists()
    assert not sdk.inspect(tmp_path,"alpha")["ready"]
    assert client.post("/api/custom-nodes",headers=hdr,json={"action":"test","package":"alpha","digest":changed["digest"]}).status_code==400
    assert not marker.exists()
    with pytest.raises(Exception):
        server_agent._agent_tool_tns({"command":"tns custom-node trust alpha --sha256 "+changed["digest"]})
    sdk.authorize(tmp_path,"alpha",changed["digest"])
    assert sdk.test_package(tmp_path,"alpha")["outputs"]=={"result":2.0}
    assert marker.exists()
    # Broken package is reported locally; native graph catalog is still usable.
    p=tmp_path/"custom_nodes"/"bad";p.mkdir()
    assert any("error" in r for r in sdk.discover(tmp_path))
    assert client.get("/api/graph",headers=hdr).status_code==200
    assert client.post("/api/custom-nodes",headers=hdr,json={"action":"save","package":"alpha","file":"../evil","content":"bad","digest":changed["digest"]}).status_code==400

def test_remote_context_and_parameter_bounds_block_before_execution(workspace,tmp_path,monkeypatch):
    client,hdr=setup_graph(workspace,tmp_path,monkeypatch)
    a=sdk.scaffold(tmp_path,"source","init")
    b=sdk.scaffold(tmp_path,"sink","exit")
    p=tmp_path/"custom_nodes"/"sink"/"manifest.json"
    m=b["manifest"];m["inputs"]["execution"]="ExecutionContext";m["optional_inputs"]=["execution"]
    m["parameters"]["factor"]["minimum"]=0;m["parameters"]["factor"]["maximum"]=8
    p.write_text(json.dumps(m))
    b=sdk.inspect(tmp_path,"sink")
    for row in (a,b):sdk.authorize(tmp_path,row["package"],row["digest"])
    g=nodetorch.empty()
    add_native(g,"source",a["operation"]);add_native(g,"sink",b["operation"])
    add_native(g,"ctx","tns-distribution",{"strategy":"single"})
    g["edges"]=[edge("a","source","result","sink","value"),edge("b","ctx","execution","sink","execution")]
    plan=runtime.compile_graph(g);assert not plan["ready"] and any("Coordinator only" in e["message"] for e in plan["errors"])
    g["nodes"][-1]["params"]["strategy"]="coordinator"
    assert runtime.compile_graph(g)["ready"]
    g["nodes"][1]["params"]["factor"]=99
    assert not runtime.compile_graph(g)["ready"]

def test_trusted_runtime_exception_does_not_break_panel(workspace,tmp_path,monkeypatch):
    client,hdr=setup_graph(workspace,tmp_path,monkeypatch)
    a=sdk.scaffold(tmp_path,"source","init")
    b=sdk.scaffold(tmp_path,"broken","exit")
    path=tmp_path/"custom_nodes"/"broken"/"node.py"
    path.write_text(path.read_text().replace("import torch","raise RuntimeError('import failure in trusted plugin')"))
    b=sdk.inspect(tmp_path,"broken")
    for row in (a,b):sdk.authorize(tmp_path,row["package"],row["digest"])
    g=nodetorch.empty()
    add_native(g,"source",a["operation"]);add_native(g,"broken",b["operation"])
    g["edges"]=[edge("a","source","result","broken","value")]
    rev=save_graph(client,hdr,g)
    assert client.post("/api/graph",headers=hdr,json={"action":"preflight","revision":rev}).json["ready"]
    r=client.post("/api/graph",headers=hdr,json={"action":"run","revision":rev})
    assert r.status_code==200,r.data
    done=wait_graph(client,hdr)
    assert done["status"]=="failed" and done["node_results"]["broken"]["status"]=="failed"
    assert client.get("/api/graph",headers=hdr).status_code==200
    assert not state.jobs

def test_upgrade_preserves_extension_source_and_trust(tmp_path,monkeypatch):
    target=tmp_path/"target";target.mkdir()
    package=sdk.scaffold(target,"kept","init")
    sdk.authorize(target,"kept",package["digest"])
    cli._sync_update_files(ROOT,target)
    assert not config.missing_network_layout(target)
    assert sdk.inspect(target,"kept")["digest"]==package["digest"]
    assert sdk.inspect(target,"kept")["trusted"]
    result=subprocess.run([sys.executable,str(target/"cli.py"),"custom-node","list"],capture_output=True,text=True,timeout=30)
    assert result.returncode==0,result.stderr
    assert json.loads(result.stdout)[0]["ready"]
    (target/"tensornets/extensions/sdk.py").unlink()
    assert "tensornets/extensions/sdk.py" in config.missing_network_layout(target)
    assert "tns update --force" in config.network_layout_error(config.missing_network_layout(target),target)
    missing=subprocess.run([sys.executable,str(target/"cli.py"),"status"],capture_output=True,text=True,timeout=30)
    assert missing.returncode!=0 and "tns update --force" in missing.stderr

def test_custom_node_development_workspace_browser(workspace,tmp_path,monkeypatch):
    executable=os.environ.get("TNS_UI_BROWSER")
    if not executable:pytest.skip("Set TNS_UI_BROWSER")
    from playwright.sync_api import sync_playwright,expect
    client,hdr=setup_graph(workspace,tmp_path,monkeypatch)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=executable,headless=True,args=["--no-sandbox","--disable-dev-shm-usage","--disable-gpu"])
        try:
            page=browser.new_page(viewport={"width":1920,"height":1080})
            errors=[];page.on("pageerror",lambda ex:errors.append(str(ex)))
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
                    return route.fulfill(status=r.status_code,content_type="application/json",body=r.get_data())
            page.route("http://tns.test/**",serve);page.goto("http://tns.test/")
            page.get_by_role("button",name="Custom nodes",exact=True).click()
            page.locator("#custom-package").fill("browser-demo")
            page.locator("#custom-role").select_option("init")
            page.locator("#custom-create").click()
            expect(page.locator("#custom-title")).to_have_text("browser-demo")
            expect(page.locator("#custom-trust-status")).to_have_text("Not trusted")
            expect(page.locator("#custom-contract-preview")).to_contain_text('"Number"')
            expect(page.locator("#custom-test")).to_be_disabled()
            row=sdk.inspect(tmp_path,"browser-demo")
            expect(page.locator('[data-attention-tab="custom-nodes"]')).to_have_text("1")
            page.locator("#custom-approve").click()
            expect(page.locator("#custom-approval-files")).to_contain_text(row["digest"])
            expect(page.locator("#custom-approval-files")).to_contain_text("node.py")
            page.locator("#custom-approval-confirm").click()
            expect(page.locator("#custom-trust-status")).to_have_text("Trusted · ready")
            expect(page.locator('[data-attention-tab="custom-nodes"]')).to_be_hidden()
            page.locator("#custom-test").click()
            expect(page.locator("#custom-test-result")).to_contain_text('"result": 2',timeout=20000)
            page.get_by_role("button",name="Return to Graph").click()
            page.locator("#graph-library-toggle").click()
            expect(page.locator('#graph-palette-list button[data-core="'+row["operation"]+'"]')).to_be_visible(timeout=10000)
            assert not errors,errors
        finally:browser.close()
