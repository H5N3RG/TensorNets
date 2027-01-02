"""Code-first observer and exact operator approval through actual HTTP/agent."""
import json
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
            expect(page.locator("#python-source")).not_to_have_value("",timeout=10000)
            assert "import torch" in page.locator("#python-source").input_value()
            expect(page.locator("#python-run")).to_be_enabled()
            page.locator("#python-run").click()
            expect(page.locator("#python-review-dialog")).to_be_visible(timeout=5000)
            expect(page.locator("#python-review-source")).to_contain_text("import torch")
            page.locator("#python-review-confirm").click()
            expect(page.locator("#python-live")).to_contain_text("completed",timeout=20000)
            expect(page.locator("#python-svg g[role=button]").first).to_be_visible()
            if os.environ.get("TNS_WORKFLOW_SCREENSHOT"):
                page.screenshot(path=os.environ["TNS_WORKFLOW_SCREENSHOT"])
            page.locator("#python-mode").select_option("operators")
            expect(page.locator("#python-svg path").first).to_be_attached()
            page.locator("#python-svg g[role=button]").first.click()
            expect(page.locator("#python-detail")).to_be_visible()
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
