"""Real Graph training through the existing coordinator and protocol-14 worker."""
import copy
import json
import time
from types import SimpleNamespace
import pytest
import torch

import config
import core
import node
import nodetorch
import nodetorch_ops as ops
import server_agent
import server_graph_runtime as runtime
import server_state as state
import server_training
from test_nodetorch import workspace,edge  # pytest fixture
from test_network_rework import isolated_net_server  # pytest fixture


def graph(format="safetensors"):
    g=nodetorch.empty()
    g["name"]="Graph experiment"
    specs=[
        ("data","tns-dataset",{"ref":"file:graph.txt","validation_fraction":0.1}),
        ("tokens","tns-tokenizer",{}),
        ("model","tns-model",{"architecture":"modern","d_model":32,"n_layers":1,"n_heads":2,"n_kv_heads":1,"ctx_len":32,"ffn_mult":2}),
        ("opt","torch-optimizer",{"implementation":"SGD","options":{"lr":0.01,"momentum":0.9}}),
        ("sched","torch-scheduler",{"implementation":"StepLR","options":{"step_size":1,"gamma":0.5}}),
        ("worker","tns-worker",{"worker":"graph-worker"}),
        ("train","tns-train",{"steps":2,"batch_size":2,"eval_rounds":2,"eval_batch_size":2}),
        ("out","tns-export",{"format":format}),
    ]
    g["nodes"]=[{"id":nid,"kind":"core","operation":operation,"params":params,"x":i*250,"y":100} for i,(nid,operation,params) in enumerate(specs)]
    g["edges"]=[edge("e"+str(i),*item) for i,item in enumerate([
        ("data","dataset","tokens","dataset"),("tokens","tokenizer","model","tokenizer"),("model","model","opt","model"),
        ("opt","optimizer","sched","optimizer"),("tokens","tokens","train","tokens"),("model","model","train","model"),
        ("opt","optimizer","train","optimizer"),("sched","scheduler","train","scheduler"),("worker","worker","train","worker"),
        ("train","checkpoint","out","checkpoint")])]
    return nodetorch.validate(g)[0]


def setup_graph(workspace,tmp_path,monkeypatch):
    client,hdr=workspace
    import server_data,server_corpus,server_preprocessing
    monkeypatch.setattr(config,"ROOT",tmp_path)
    for k,v in {"pipeline":None,"active_run_id":None,"merge_running":False,"preparing_jobs":{},"result":{},"curves":{},"worker_errors":{}}.items():monkeypatch.setattr(state,k,v)
    monkeypatch.setattr(server_corpus,"_peers",{})
    monkeypatch.setattr(server_preprocessing,"_active",{})
    state.settings["workers"]={"graph-worker":{"enabled":True,"slot":None}}
    state.settings["hardware"].update(device="cpu",merge_device="cpu",precision="fp32")
    state.nodes["graph-worker"]={"device":"cpu","protocol":14,"seen":time.time()+10000,"capabilities":{"backend":"cpu","protocol":14,"transformers_version":"5.27.1"}}
    library=server_data.root();library.mkdir(exist_ok=True,parents=True)
    (library/"graph.txt").write_text("Tiny reproducible graph training corpus. The sun rises. The birds sing. " * 420)
    client.post("/api/graph",headers=hdr,json={"action":"mode","enabled":True})
    return client,hdr


@pytest.mark.parametrize("fmt",["safetensors","checkpoint"])
def test_real_graph_worker_roundtrip(workspace,tmp_path,monkeypatch,fmt):
    client,hdr=setup_graph(workspace,tmp_path,monkeypatch)
    g=graph(fmt)
    if fmt=="safetensors":
        next(n for n in g["nodes"] if n["id"]=="model")["params"]["architecture"]="qwen3"
        # Actual nested interface resolution, not just flat renderer wires.
        g,_=nodetorch.apply(g,[{"op":"group","ids":["opt","sched"],"id":"optimisation","label":"Optimization"}])
    before=copy.deepcopy(state.settings)
    result=runtime.compile_graph(g);assert result["ready"],result
    missing=copy.deepcopy(g);missing["edges"]=[e for e in missing["edges"] if e["to"]["port"]!="tokens"]
    assert not runtime.compile_graph(missing)["ready"]
    state.nodes["graph-worker"]["protocol"]=13;assert not runtime.compile_graph(g)["ready"]
    state.nodes["graph-worker"]["protocol"]=14
    r=client.get("/api/graph",headers=hdr).json
    saved=client.post("/api/graph",headers=hdr,json={"action":"apply","revision":r["revision"],"operations":[{"op":"replace","graph":g}]})
    assert saved.status_code==200,saved.data
    rev=saved.json["revision"]
    assert server_agent._agent_tool_tns({"command":"tns graph preflight --revision "+rev})["ready"]
    assert "SGD" in server_agent._agent_tool_tns({"command":"tns graph get --core torch-optimizer"})["contract"]["variants"]
    run=server_agent._agent_tool_tns({"command":"tns graph run --revision "+rev})
    assert run["ready"],run
    assert state.settings==before
    # Older protocol must not claim a graph job.
    poll=lambda proto:client.post("/api/poll",headers=hdr,json={"name":"graph-worker","protocol":proto,"device":"cpu","capabilities":{"backend":"cpu","protocol":proto,"transformers_version":"5.27.1"}}).json
    assert poll(13)["job"] is None
    job=poll(14)["job"];assert job and job["graph_recipe"]["optimizer"]["implementation"]=="SGD"
    monkeypatch.setattr(node,"a",SimpleNamespace(name="graph-worker",server="http://local",precision="fp32"))
    monkeypatch.setattr(node,"dev","cpu")
    monkeypatch.setattr(node,"worker_swarm",lambda _:None)
    def worker_call(route,body=None,*args,**kwargs):
        headers={**hdr,"X-TNS-Job-Id":job["job_id"],"X-TNS-Event-Id":job["event_id"],**kwargs.get("headers",{})}
        with client.application.test_client() as c:
            r=c.get(route,headers=headers) if body is None else c.post(route,json=body,headers=headers) if isinstance(body,dict) else c.post(route,data=body,headers=headers)
            assert r.status_code==200,(route,r.data)
            return r.data
    monkeypatch.setattr(node,"call",worker_call)
    node.run(job)
    folder=state.RUN/job["run_id"]
    meta,weights=core.inspect_checkpoint((folder/"trunk.pt").read_bytes())
    # Proof that the graph-selected optimizer and step scheduler really ran.
    group=meta["optimizer_state_dict"]["param_groups"][0]
    assert group["momentum"]==0.9 and group["lr"]==pytest.approx(0.0025)
    assert all(torch.isfinite(w).all() for w in weights.values())
    done=client.post("/api/job-done",json={"name":"graph-worker","job_id":job["job_id"],"event_id":job["event_id"]},headers=hdr)
    assert done.status_code==200,done.data
    for _ in range(300):
        receipt=client.get("/api/graph?view=run",headers=hdr).json["run"]
        if receipt["status"]!="pending":break
        time.sleep(0.02)
    assert receipt["status"]=="completed",receipt
    assert (folder/"graph-workflow.json").is_file()
    assert (folder/"merged.safetensors").exists()==(fmt=="safetensors")
    if fmt=="safetensors":
        import inference
        model=inference.load_merged(folder/"merged.safetensors",expected_training=job["training"])[0]
        assert torch.isfinite(core.logits(model,torch.tensor([[1,2,3]]))).all()
    assert state.settings["training"]==before["training"]
    assert server_training.load_run_meta(job["run_id"])["graph_run"]["revision"]==rev


def test_dynamic_family_and_preflight_rejects_python(workspace,tmp_path,monkeypatch):
    client,hdr=setup_graph(workspace,tmp_path,monkeypatch)
    catalog=client.get("/api/graph",headers=hdr).json["core_catalog"]
    assert {"SGD","AdamW","RMSprop"}<=catalog["torch-optimizer"]["variants"].keys()
    assert {"StepLR","CosineAnnealingLR"}<=catalog["torch-scheduler"]["variants"].keys()
    from pathlib import Path
    example=json.loads((Path(__file__).resolve().parents[1]/"samples"/"graph-dense.json").read_text())
    assert runtime.compile_graph(example)["ready"]
    g=graph();g["nodes"].append({"id":"danger","kind":"python","x":0,"y":0,"inputs":{},"outputs":{},"code":"raise RuntimeError('must never execute')"})
    report=runtime.compile_graph(g)
    assert not report["ready"] and any(e["node"]=="danger" for e in report["errors"])
    assert not state.jobs


def test_canvas_run_button_preflight_and_rewire(workspace,tmp_path,monkeypatch):
    import os
    from urllib.parse import urlparse
    from pathlib import Path
    if not os.environ.get("TNS_UI_BROWSER"):pytest.skip("Set TNS_UI_BROWSER")
    from playwright.sync_api import sync_playwright,expect
    client,hdr=setup_graph(workspace,tmp_path,monkeypatch)
    g=graph()
    # Compact position grid so the actual ports are visible in the viewport.
    positions={"data":(40,40),"tokens":(285,40),"model":(530,40),"opt":(775,40),"sched":(1020,40),
               "worker":(40,400),"train":(530,400),"out":(775,400)}
    for n in g["nodes"]:n["x"],n["y"]=positions[n["id"]]
    g["edges"]=[e for e in g["edges"] if not(e["to"]["node"]=="train" and e["to"]["port"]=="tokens")]
    r=client.get("/api/graph",headers=hdr).json
    client.post("/api/graph",headers=hdr,json={"action":"apply","revision":r["revision"],"operations":[{"op":"replace","graph":g}]})
    root=Path(__file__).resolve().parents[1]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=os.environ["TNS_UI_BROWSER"],headless=True,args=["--no-sandbox","--disable-dev-shm-usage","--disable-gpu"])
        try:
            page=browser.new_page(viewport={"width":1920,"height":1080})
            errors=[];page.on("pageerror",lambda e:errors.append(str(e)))
            page.add_init_script("localStorage.setItem('tn','isolated-graph-admin')")
            def serve(route):
                u=urlparse(route.request.url)
                if u.path=="/":return route.fulfill(status=200,content_type="text/html",body=(root/"ui.html").read_bytes())
                if u.path.startswith("/assets/") and (root/u.path.lstrip("/")).is_file():
                    mime="text/css" if u.path.endswith(".css") else "application/javascript"
                    return route.fulfill(status=200,content_type=mime,body=(root/u.path.lstrip("/")).read_bytes())
                payload=route.request.post_data_json if route.request.method=="POST" else None
                with client.application.test_client() as c:
                    r=c.open(u.path+("?"+u.query if u.query else ""),method=route.request.method,headers=hdr,json=payload)
                    return route.fulfill(status=r.status_code,content_type="application/json",body=r.get_data())
            page.route("http://tns.test/**",serve);page.goto("http://tns.test/")
            expect(page.locator("#graph-nav")).to_be_visible();page.locator("#graph-nav").click()
            expect(page.locator(".graph-node.core")).to_have_count(8)
            page.locator("#graph-plus").click()
            expect(page.locator("#graph-palette-list button[data-core]")).to_have_count(8)
            page.locator("#graph-palette-close").click()
            page.locator("#graph-run").click()
            expect(page.locator("#graph-status")).to_contain_text("Required input is not connected")
            expect(page.locator("#graph-node-train")).to_have_class(__import__("re").compile("invalid"))
            assert not state.jobs
            page.locator("#graph-node-opt .graph-node-head").click()
            expect(page.get_by_label("Implementation")).to_have_value("SGD")
            page.get_by_label("Implementation").select_option("AdamW")
            expect(page.get_by_label("lr",exact=True)).to_be_visible()
            page.get_by_label("Implementation").select_option("SGD")
            page.get_by_label("lr",exact=True).fill("0.01")
            page.get_by_label("lr",exact=True).press("Tab")
            page.keyboard.press("Escape")
            page.locator("#graph-zoom-fit").click()
            page.locator('#graph-node-tokens [data-direction=out][data-port=tokens]').click()
            page.locator('#graph-node-train [data-direction=in][data-port=tokens]').click()
            expect(page.locator(".graph-edge")).to_have_count(10)
            page.keyboard.press("Escape")
            page.locator("#graph-run").click()
            expect(page.locator("#graph-status")).to_contain_text("queued on graph-worker",timeout=12000)
            assert state.jobs["graph-worker"]["graph_recipe"]["optimizer"]["implementation"]=="SGD"
            page.screenshot(path=str(tmp_path/"graph-execution.png"))
            assert not errors,errors
            server_training.stop_training_jobs()
        finally:browser.close()
