"""Code-first observer and exact operator approval through actual HTTP/agent."""
import json
import re
import time
from pathlib import Path
import pytest
import torch

import config
import job_events
import nodetorch
import server_workflows as workflows
import server_state as state
from test_network_rework import isolated_net_server
from test_harness_pipeline_wait import _event_chat,_tc,_agent_status


@pytest.fixture
def workspace(isolated_net_server,tmp_path,monkeypatch):
    import server
    monkeypatch.setattr(config,"ROOT",tmp_path)
    monkeypatch.setattr(state,"ROOT",tmp_path)
    monkeypatch.setattr(state,"RUN",tmp_path/"run");state.RUN.mkdir()
    monkeypatch.setattr(state,"TOKEN","test-python-workflow-token")
    monkeypatch.setattr(state,"active",{})
    monkeypatch.setattr(state,"jobs",{})
    monkeypatch.setattr(state,"merge_running",False)
    state.settings["setup_completed"]=True
    return server.app.test_client(),{"X-Token":state.TOKEN}


def wait(receipt):
    end=time.monotonic()+15
    while time.monotonic()<end:
        r=job_events.get(receipt)
        if r and r["status"]!="pending":return r
        time.sleep(.04)
    pytest.fail("Execution did not terminate")


def create(client,hdr,source):
    p=client.post("/api/workflows",headers=hdr,json={"action":"new","name":"Real source"}).json["project"]
    return client.post("/api/workflows",headers=hdr,json={"action":"save","id":p["id"],"revision":p["revision"],"file":"main.py","source":source}).json["project"]


def test_observer_real_operators_dynamic_branches_and_identical_training():
    class Model(torch.nn.Module):
        def forward(self,x):
            return x.relu() if x.mean().item()>0 else x.sigmoid()
    def run(sign,observe):
        torch.manual_seed(12)
        x=torch.tensor([float(sign)],requires_grad=True);opt=torch.optim.SGD([x],lr=.1)
        snapshots=[]
        def execute():
            y=Model()(x);y.sum().backward();opt.step()
        if observe:
            with nodetorch.Observer(lambda s:snapshots.append(json.loads(json.dumps(s)))):execute()
        else:execute()
        return x.detach(),snapshots
    for sign,op in [(1,"relu"),(-1,"sigmoid")]:
        expected,_=run(sign,False);actual,snapshots=run(sign,True)
        assert torch.equal(actual,expected)
        t=snapshots[-1];assert t["source"]=="pytorch-runtime" and t["dispatch_available"]
        assert any(op in r["op"] for r in t["operations"])
        ids={r["id"] for r in t["operations"]}
        assert t["edges"] and all(a in ids and b in ids for a,b in t["edges"])


def test_real_approved_python_with_source_revision_and_wake(workspace,tmp_path,monkeypatch):
    client,hdr=workspace
    code=Path(__file__).resolve().parents[1].joinpath("samples/python_workflow.py").read_text()
    code+='\nfrom pathlib import Path\nimport os\nPath(os.environ["TNS_OUTPUT_DIR"],"done.txt").write_text("real result")\n'
    p=create(client,hdr,code)
    sid,calls=_event_chat(client,hdr,monkeypatch,[
        _tc("tns workflow run --revision "+p["revision"]),
        {"content":"Real Python completed.","model":"fake","tool_calls":[]}
    ],mode="auto")
    url=f"/api/agent/sessions/{sid}"
    client.post(url+"/message",headers=hdr,json={"content":"Run and inspect ordinary Python."})
    sess=_agent_status(client,hdr,sid,"waiting_for_jobs")
    watch=sess["job_wake"]["pending"][0]
    eid=watch["event_id"]
    assert watch["kind"]=="python"
    assert not (workflows._event_folder(eid)/"output"/"done.txt").exists()
    assert client.post("/api/operator/workflow-approval",headers={**hdr,"X-TNS-Internal-Agent":"1"},json={"event_id":eid,"revision":p["revision"],"approve":True}).status_code==403
    review=client.get("/api/operator/workflow-approval?event_id="+eid,headers=hdr).json
    assert review["files"]["main.py"]==code
    assert client.post("/api/operator/workflow-approval",headers=hdr,json={"event_id":eid,"revision":"wrong","approve":True}).status_code==400
    assert client.post("/api/operator/workflow-approval",headers=hdr,json={"event_id":eid,"revision":p["revision"],"approve":True}).status_code==200
    receipt=wait(eid);assert receipt["status"]=="completed",receipt
    t=client.get("/api/workflows?view=trace&event_id="+eid,headers=hdr).json
    assert t["trace"]["operations"] and t["trace"]["edges"] and t["trace"]["modules"]
    assert t["trace"]["metrics"]["step"][-1][1]==20
    assert t["outputs"]==[{"name":"done.txt","bytes":11}]
    final=_agent_status(client,hdr,sid,"idle")
    assert len(calls)==2
    event=[m["content"] for m in final["messages"] if m["role"]=="event"][-1]
    assert '"reported_metrics"' in event and '"quality_status": "not_assessed"' in event
    assert client.get("/api/graph",headers=hdr).status_code!=200
    assert client.get("/api/custom-nodes",headers=hdr).status_code!=200


def test_preflight_is_inert_and_changes_invalidate_exact_review(workspace,tmp_path):
    client,hdr=workspace
    p=create(client,hdr,"raise RuntimeError('must never execute in preflight')\n")
    path="/api/workflows"
    r=client.post(path,headers=hdr,json={"action":"preflight","id":p["id"],"revision":p["revision"]})
    assert r.json["ready"] is True
    r=client.post(path,headers=hdr,json={"action":"run","id":p["id"],"revision":p["revision"]})
    eid=r.json["event_id"]
    q=client.post(path,headers=hdr,json={"action":"save","id":p["id"],"revision":p["revision"],"file":"main.py","source":"print('changed')"}).json["project"]
    assert q["revision"]!=p["revision"]
    assert client.post("/api/operator/workflow-approval",headers=hdr,json={"event_id":eid,"revision":p["revision"],"approve":True}).status_code==400
    assert job_events.get(eid)["status"]=="cancelled"
    assert client.post(path,headers=hdr,json={"action":"save","id":p["id"],"revision":q["revision"],"file":"../escape.py","source":"pass"}).status_code==400


def test_browser_code_editor_live_trace_and_exact_review(workspace):
    import os
    from urllib.parse import urlparse
    browser_path=os.environ.get("TNS_UI_BROWSER")
    if not browser_path:pytest.skip("Set TNS_UI_BROWSER")
    from playwright.sync_api import sync_playwright,expect
    client,hdr=workspace
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=browser_path,headless=True,args=["--no-sandbox","--disable-dev-shm-usage","--disable-gpu"])
        try:
            page=browser.new_page(viewport={"width":1550,"height":920})
            errors=[];page.on("pageerror",lambda e:errors.append(str(e)))
            page.on("dialog",lambda d:d.accept())
            page.add_init_script("localStorage.setItem('tn','test-python-workflow-token')")
            def serve(route):
                u=urlparse(route.request.url)
                root=Path(__file__).resolve().parents[1]
                if u.path=="/":return route.fulfill(status=200,content_type="text/html",body=(root/"ui.html").read_bytes())
                if u.path.startswith("/assets/") and (root/u.path.lstrip("/")).is_file():
                    mime="text/css" if u.path.endswith(".css") else "application/javascript" if u.path.endswith(".js") else "image/svg+xml"
                    return route.fulfill(status=200,content_type=mime,body=(root/u.path.lstrip("/")).read_bytes())
                payload=route.request.post_data_json if route.request.method=="POST" else None
                with client.application.test_client() as c:
                    r=c.open(u.path+("?" + u.query if u.query else ""),method=route.request.method,headers=hdr,json=payload)
                    route.fulfill(status=r.status_code,content_type=r.content_type,body=r.get_data())
                    r.close()
            page.route("http://tns.test/**",serve)
            page.goto("http://tns.test/")
            page.locator("#graph-nav").click()
            expect(page.locator("#python-editor")).to_have_attribute("aria-hidden", "true")
            page.locator("#python-editor-toggle").click()
            expect(page.locator("#python-editor")).to_have_attribute("aria-hidden", "false")
            expect(page.locator("#python-source")).not_to_have_value("",timeout=10000)
            assert "import torch" in page.locator("#python-source").input_value()
            page.locator("#python-editor-close").click()
            expect(page.locator("#python-editor")).to_have_attribute("aria-hidden", "true")
            # No execution is necessary to project ordinary source.
            original=client.get("/api/workflows",headers=hdr).json["project"]
            page.locator("#python-mode").select_option("source")
            page.locator("#python-projection-query").fill("AdamW")
            optimizer=page.locator("#python-nodes .graph-node").filter(has_text="torch.optim.AdamW")
            expect(optimizer).to_have_count(1,timeout=5000)
            optimizer.locator(".graph-node-summary").click()
            detail=page.locator("#python-detail")
            expect(detail.get_by_role("textbox",name="lr",exact=True)).to_have_value("0.01")
            detail.get_by_role("textbox",name="lr",exact=True).fill("0.02")
            detail.locator(".graph-source-field").filter(has=page.get_by_role("textbox",name="lr",exact=True)).get_by_role("button",name="Apply").click()
            expect(page.locator("#graph-status")).to_contain_text("Python source updated",timeout=5000)
            q=client.get("/api/workflows",headers=hdr).json["project"]
            assert q["files"]["main.py"]==original["files"]["main.py"].replace("lr=0.01","lr=0.02")
            page.locator("#python-editor-toggle").click()
            expect(page.locator("#python-source")).to_have_value(q["files"]["main.py"])
            edited=q["files"]["main.py"].replace("lr=0.02","lr=0.03")
            page.locator("#python-source").fill(edited)
            page.locator("#python-save").click()
            expect(page.locator("#python-source-state")).to_contain_text("Saved revision")
            page.locator("#python-editor-close").click()
            optimizer.locator(".graph-node-summary").click()
            expect(detail.get_by_role("textbox",name="lr",exact=True)).to_have_value("0.03")
            page.locator("#python-mode").select_option("modules")
            page.locator("#python-preflight").click()
            expect(page.locator("#python-preflight-message")).to_contain_text("Syntax valid")
            page.locator("#python-preflight-close").click()
            expect(page.locator("#python-run")).to_be_enabled()
            page.locator("#python-run").click()
            expect(page.locator("#python-review-dialog")).to_be_visible(timeout=5000)
            expect(page.locator("#python-review-source")).to_contain_text("import torch")
            page.locator("#python-review-close").click()
            page.locator("#python-jobs").click()
            expect(page.locator("#python-job-list")).to_contain_text("queued")
            expect(page.locator("#python-stop")).to_be_visible()
            page.locator("#python-jobs-close").click()
            page.locator("#python-review").click()
            page.locator("#python-review-confirm").click()
            expect(page.locator("#python-live")).to_contain_text("completed",timeout=20000)
            expect(page.locator("#python-nodes .graph-node").first).to_be_visible()
            expect(page.locator("#python-map")).to_be_visible()
            expect(page.locator("#python-svg path.containment").first).to_be_attached()
            first=page.locator("#python-nodes .graph-node").first
            first.locator(".graph-node-summary").click()
            expect(page.locator("#python-detail")).to_be_visible()
            expect(page.locator("#python-detail")).to_contain_text("Direct parameters")
            expect(page.locator("#python-detail")).to_contain_text("Observed constructor")
            expect(page.locator("#python-detail")).to_contain_text("Edit Python source")
            first.locator(".graph-node-toggle").click()
            expect(first).to_have_class(re.compile(r"expanded"))
            expect(page.locator("#python-detail")).to_be_hidden()
            first.locator(".graph-node-toggle").click()
            page.get_by_role("button",name="Close node details").click()
            before=page.locator("#python-surface").evaluate("e=>e.style.transform")
            box=page.locator("#python-canvas").bounding_box()
            page.mouse.move(box["x"]+box["width"]-50,box["y"]+box["height"]-160)
            page.mouse.down();page.mouse.move(box["x"]+box["width"]-170,box["y"]+box["height"]-260,steps=6);page.mouse.up()
            after=page.locator("#python-surface").evaluate("e=>e.style.transform")
            assert before!=after
            page.locator("#python-fit").click()
            # Moving a node changes its visual location and observed edge paths only.
            source_before=client.get("/api/workflows",headers=hdr).json["project"]["revision"]
            card=first.locator(".graph-node-head").bounding_box()
            edge_before=page.locator("#python-svg path").first.get_attribute("d")
            left_before=first.evaluate("e=>e.style.left")
            page.mouse.move(card["x"]+12,card["y"]+12);page.mouse.down()
            page.mouse.move(card["x"]+100,card["y"]+70,steps=6);page.mouse.up()
            assert first.evaluate("e=>e.style.left")!=left_before
            assert page.locator("#python-svg path").first.get_attribute("d")!=edge_before
            assert client.get("/api/workflows",headers=hdr).json["project"]["revision"]==source_before
            page.locator("#python-fit").click()
            page.locator("#python-workflows-toggle").click()
            expect(page.locator("#python-workflow-list .graph-workflow-preview svg").first).to_be_visible(timeout=5000)
            page.locator("#python-workflows-close").click()
            page.locator("#python-monitor-toggle").click()
            expect(page.locator("#python-metrics")).to_contain_text("loss")
            page.locator("#python-monitor-close").click()
            page.locator("#python-jobs").click()
            expect(page.locator("#python-job-list")).to_contain_text("Finished")
            page.locator("#python-jobs-close").click()
            if os.environ.get("TNS_WORKFLOW_SCREENSHOT"):
                page.locator("#python-editor-toggle").click()
                page.wait_for_timeout(250)
                page.locator("#python-fit").click()
                page.screenshot(path=os.environ["TNS_WORKFLOW_SCREENSHOT"])
                page.locator("#python-editor-close").click()
            page.locator("#python-mode").select_option("operators")
            expect(page.locator("#python-svg path").first).to_be_attached()
            assert page.locator("#python-svg path.containment").count()==0
            page.locator("#python-nodes .graph-node").first.locator(".graph-node-summary").click()
            expect(page.locator("#python-detail")).to_be_visible()
            expect(page.locator("#python-detail")).to_contain_text("Host dispatch time")
            # Edit a constructor on the actual observed module, not a surrogate node.
            page.locator("#python-mode").select_option("modules")
            page.locator("#python-fit").click()
            linear=page.locator("#python-nodes .graph-node").filter(has_text="Linear · 0")
            expect(linear).to_have_count(1)
            linear.locator(".graph-node-summary").click()
            expect(detail.get_by_role("textbox",name="in_features",exact=True)).to_have_value("4")
            expect(detail.get_by_role("textbox",name="bias",exact=True)).to_have_value("True")
            if os.environ.get("TNS_BIDIR_SCREENSHOT"):
                page.locator("#python-editor-toggle").click()
                page.wait_for_timeout(250)
                page.screenshot(path=os.environ["TNS_BIDIR_SCREENSHOT"])
                page.locator("#python-editor-close").click()
            detail.get_by_role("textbox",name="bias",exact=True).fill("False")
            detail.locator(".graph-source-field").filter(has=page.get_by_role("textbox",name="bias",exact=True)).get_by_role("button",name="Apply").click()
            expect(page.locator("#graph-status")).to_contain_text("Python source updated")
            expect(detail).to_contain_text("different source revision")
            assert "nn.Linear(4,16,bias=False)" in client.get("/api/workflows",headers=hdr).json["project"]["files"]["main.py"]
            page.locator("#python-run").click()
            expect(page.locator("#python-review-source")).to_contain_text("nn.Linear(4,16,bias=False)")
            page.locator("#python-review-confirm").click()
            expect(page.locator("#python-live")).to_contain_text("completed",timeout=20000)
            latest=workflows._recent()[0]
            assert next(m for m in workflows.trace(latest["event_id"])["modules"] if m["class"]=="Linear")["parameters"]==64
            # Agent/API edits refresh a clean editor, but never overwrite an unsaved draft.
            p=client.get("/api/workflows",headers=hdr).json["project"]
            edited=p["files"]["main.py"]+"\n# Agent supplied comment\n"
            q=client.post("/api/workflows",headers=hdr,json={"action":"save","id":p["id"],"revision":p["revision"],"file":"main.py","source":edited}).json["project"]
            page.locator("#python-editor-toggle").click()
            expect(page.locator("#python-source")).to_have_value(edited,timeout=10000)
            draft=edited+"# Unsaved local draft\n"
            page.locator("#python-source").fill(draft)
            client.post("/api/workflows",headers=hdr,json={"action":"save","id":q["id"],"revision":q["revision"],"file":"main.py","source":edited+"# New agent change\n"})
            page.wait_for_timeout(5000)
            expect(page.locator("#python-source")).to_have_value(draft)
            page.locator("nav [data-page=network]").click()
            expect(page.locator("#python-editor-toggle")).to_be_hidden()
            assert not errors,errors
        finally:browser.close()


def test_real_qwen_export_and_existing_gallery_loader(workspace,tmp_path):
    import server_model_import
    client,hdr=workspace
    p=client.post("/api/workflows",headers=hdr,json={"action":"new","name":"Real Qwen","example":"qwen3"}).json["project"]
    r=client.post("/api/workflows",headers=hdr,json={"action":"run","id":p["id"],"revision":p["revision"]}).json
    eid=r["event_id"]
    assert client.get("/api/attention",headers=hdr).json["counts"]["graph"]==1
    assert client.post("/api/operator/workflow-approval",headers=hdr,json={"event_id":eid,"revision":p["revision"],"approve":True}).status_code==200
    assert wait(eid)["status"]=="completed"
    artifact=workflows._event_folder(eid)/"output"/"qwen3-demo"
    assert (artifact/"model.safetensors").is_file()
    loaded,_,tokenizer,_=server_model_import.load_hf(artifact)
    trace=workflows.trace(eid)
    assert trace["metrics"]["parameters"][-1][1]==sum(x.numel() for x in loaded.parameters())
    assert trace["metrics"]["tokens_processed"][-1][1]==1280
    assert trace["metrics"]["validation_loss"][-1][1]>0
    assert tokenizer.vocab_size>256
    assert client.get("/api/workflows?view=output&event_id="+eid+"&name=qwen3-demo/config.json",headers=hdr).status_code==200
    assert client.get("/api/workflows?view=output&event_id="+eid+"&name=../source/main.py",headers=hdr).status_code==400


def test_cli_and_agent_share_source_contract(workspace,monkeypatch,capsys):
    import cli,server_agent,agent_tns
    client,hdr=workspace
    def transport(url,token,method,path,payload=None):
        r=client.open(path,method=method,headers=hdr,json=payload)
        assert r.status_code==200,r.data
        return r.json
    monkeypatch.setattr(cli,"_cli_coord_request",transport)
    assert cli.main(["--json","workflow","new","CLI source"])==0
    p=json.loads(capsys.readouterr().out)["project"]
    code="print('ordinary Python source')"
    assert cli.main(["--json","workflow","save","--file","main.py","--source",code])==0
    q=json.loads(capsys.readouterr().out)["project"]
    assert q["revision"]!=p["revision"]
    assert server_agent._agent_tool_tns({"command":"tns workflow get --file main.py"})["project"]["files"]=={"main.py":code}
    assert not agent_tns.classify_tns_command("tns workflow approve evt-test")["valid"]
    assert not agent_tns.classify_tns_command("tns graph get")["valid"]
    assert cli.main(["--json","workflow","run"])==0
    eid=json.loads(capsys.readouterr().out)["event_id"]
    assert cli.main(["workflow","approve",eid,"--revision",q["revision"],"--yes"])==0
    assert wait(eid)["status"]=="completed"


def test_copied_install_retires_only_old_application_sources(tmp_path):
    import cli
    root=Path(__file__).resolve().parents[1]
    dst=tmp_path/"installation"
    (dst/"tensornets"/"extensions").mkdir(parents=True)
    (dst/"tensornets"/"extensions"/"sdk.py").write_text("old SDK")
    (dst/"server_graph_runtime.py").write_text("old graph runtime")
    (dst/"training_data").mkdir()
    (dst/"training_data"/"keep.txt").write_text("user corpus")
    (dst/"custom_nodes").mkdir()
    (dst/"custom_nodes"/"keep.py").write_text("user source")
    cli._sync_update_files(root,dst)
    assert (dst/"server_workflows.py").is_file()
    assert not (dst/"server_graph_runtime.py").exists()
    assert not (dst/"tensornets"/"extensions"/"sdk.py").exists()
    assert (dst/".tensornets"/"retired_source"/"server_graph_runtime.py").read_text()=="old graph runtime"
    assert (dst/"training_data"/"keep.txt").read_text()=="user corpus"
    assert (dst/"custom_nodes"/"keep.py").read_text()=="user source"


def test_source_projection_lossless_and_not_a_language():
    from nodetorch_source import Projection
    source = (
        "# Grüße and formatting\r\n"
        "learning_rate = 0.01  # comment\r\n"
        "def train(*, steps=20):\r\n"
        "    a = custom('💡', lr=learning_rate); b = custom(3, lr=0.1)\r\n"
        "    return a, b\r\n"
        "raise RuntimeError('must never execute in projection')\r\n"
    )
    p=Projection(source)
    calls=[r for r in p.rows if r["name"]=="custom"]
    assert len(calls)==2 and calls[0]["id"]!=calls[1]["id"]
    assert p.replace(calls[1]["id"],"kw:0","0.1","0.002")==source.replace("lr=0.1","lr=0.002")
    assert p.replace(calls[0]["id"],"kw:0","learning_rate","learning_rate * 2")==source.replace("lr=learning_rate","lr=learning_rate * 2")
    assign=next(r for r in p.rows if r["name"]=="learning_rate")
    assert p.replace(assign["id"],"value","0.01","0.03")==source.replace("0.01","0.03")
    defaults=next(r for r in p.rows if r["kind"]=="defaults")
    assert p.replace(defaults["id"],"kwdefault:0","20","25")==source.replace("steps=20","steps=25")
    with pytest.raises(ValueError):p.replace(calls[0]["id"],"kw:0","wrong","0.2")
    with pytest.raises(ValueError):p.replace(calls[0]["id"],"kw:0","learning_rate","0.2); print('oops')")
    with pytest.raises(ValueError):p.replace(calls[0]["id"],"kw:0","learning_rate","0.2, extra=5")
    # Arbitrary expressions remain Python, even where precedence needs fixing.
    assert p.replace(calls[0]["id"],"callable","custom","lambda *a, **k: 1")==source.replace("custom('💡'","(lambda *a, **k: 1)('💡'")
    assert Projection("x=1\ry=2\r").rows[1]["line"]==2


def test_projection_api_real_bidirectional_training(workspace):
    client,hdr=workspace
    code=(
        "import torch\nfrom torch import nn\nfrom nodetorch import metric\n"
        "# keep this exact\n"
        "torch.manual_seed(7)\n"
        "model = nn.Linear(3, 2)\n"
        "opt = torch.optim.AdamW(model.parameters(), lr=0.01)  # rationale\n"
        "for step in range(2):\n"
        "    opt.zero_grad()\n"
        "    y = model(torch.ones(1, 3)).square().mean()\n"
        "    y.backward(); opt.step()\n"
        "    metric(loss=y.item(), lr=opt.param_groups[0]['lr'])\n"
    )
    p=create(client,hdr,code)
    path="/api/workflows"
    def project(p,**params):
        return client.get(path,headers=hdr,query_string={"view":"projection","id":p["id"],"revision":p["revision"],**params}).json
    def run(p):
        response=client.post(path,headers=hdr,json={"action":"run","id":p["id"],"revision":p["revision"]})
        assert response.status_code==200,response.data
        eid=response.json["event_id"]
        assert client.post("/api/operator/workflow-approval",headers=hdr,json={"event_id":eid,"revision":p["revision"],"approve":True}).status_code==200
        assert wait(eid)["status"]=="completed"
        return eid,workflows.trace(eid)
    rows=project(p)["nodes"]
    optimizer=next(r for r in rows if r["name"]=="torch.optim.AdamW")
    field=next(f for f in optimizer["fields"] if f["label"]=="lr")
    assert field["source"]=="0.01"
    eid,t=run(p)
    assert t["metrics"]["lr"][-1][1]==0.01
    linear=next(r for r in t["modules"] if r["class"]=="Linear")
    ref=linear["constructor_source"]
    assert ref["sha256"]==project(p)["sha256"]
    assert project(p,node=ref["node"])["nodes"][0]["name"]=="nn.Linear"
    assert any(o.get("invocation_source") for o in t["operations"])
    edit={"action":"edit_expression","id":p["id"],"revision":p["revision"],"file":"main.py","node":optimizer["id"],
          "field":field["id"],"before":"0.01","expression":"0.025"}
    q=client.post(path,headers=hdr,json=edit).json["project"]
    assert q["files"]["main.py"]==code.replace("0.01","0.025")
    assert p["revision"]!=q["revision"]
    assert client.post(path,headers=hdr,json=edit).status_code==400
    assert client.get(path,headers=hdr,query_string={"view":"projection","id":p["id"],"revision":p["revision"]}).status_code==400
    # Saved editor / agent changes flow back into the projection, not a second schema.
    q=client.post(path,headers=hdr,json={"action":"save","id":q["id"],"revision":q["revision"],"file":"main.py",
        "source":q["files"]["main.py"].replace("0.025","0.04")}).json["project"]
    assert next(f for r in project(q,query="AdamW")["nodes"] for f in r["fields"] if f["label"]=="lr")["source"]=="0.04"
    _,t2=run(q)
    assert t2["metrics"]["lr"][-1][1]==0.04
    assert t2["metrics"]["loss"][-1][1]!=t["metrics"]["loss"][-1][1]
    assert workflows.trace(eid)["metrics"]["lr"][-1][1]==0.01
    assert workflows._read_sources(workflows._event_folder(eid)/"source")["main.py"]==code
