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
        ("train","tns-train",{"steps":2,"batch_size":2,"eval_rounds":2,"eval_batch_size":2}),
        ("out","tns-save-model",{"format":format}),
    ]
    g["nodes"]=[{"id":nid,"kind":"core","operation":operation,"params":params,"x":i*250,"y":100} for i,(nid,operation,params) in enumerate(specs)]
    g["edges"]=[edge("e"+str(i),*item) for i,item in enumerate([
        ("data","dataset","tokens","dataset"),("tokens","tokenizer","model","tokenizer"),("model","model","opt","model"),
        ("opt","optimizer","sched","optimizer"),("tokens","tokens","train","tokens"),("model","model","train","model"),
        ("opt","optimizer","train","optimizer"),("sched","scheduler","train","scheduler"),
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
        from server_graph_runtime import node_metrics
        metrics=node_metrics(receipt["workflow_id"],receipt["event_id"],"train")
        assert metrics["validation"] and metrics["validation"][-1][0]==2
        assert metrics["validation"][-1][1]==pytest.approx(server_training.load_run_eval(job["run_id"])["val_losses"]["merged"])
        assert metrics["memory"]==[]  # CPU has no accelerator allocation.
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
    state.nodes['graph-worker'].update(protocol=18);state.nodes['graph-worker']['capabilities']['protocol']=18
    example=json.loads((Path(__file__).resolve().parents[1]/"samples"/"graph-dense.json").read_text())
    assert runtime.compile_graph(example)["ready"]
    artifact_example=json.loads((Path(__file__).resolve().parents[1]/"samples"/"graph-artifacts.json").read_text())
    assert runtime.compile_graph(artifact_example)["ready"]
    assert set(ops.CORE)==set(runtime.PLANNERS)==set(runtime.RUNNERS)
    no_classic=graph();next(n for n in no_classic["nodes"] if n["id"]=="data")["params"]["ref"]="current"
    assert not runtime.compile_graph(no_classic)["ready"]
    report=runtime.public_plan(runtime.compile_graph(graph()))
    assert report["ready"] and "training" not in report and "roles" not in report and "format" not in report
    assert report["placements"]["train"]["worker"]=="graph-worker"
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
               "train":(530,400),"out":(775,400)}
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
            expect(page.locator(".graph-node.core")).to_have_count(7)
            page.locator("#graph-library-toggle").click()
            expect(page.locator("#graph-palette-list button[data-core]")).to_have_count(sum(not v.get('hidden') and not v.get('legacy') for v in ops.CORE.values()))
            expect(page.locator("#graph-palette-list button[data-core=tns-inference]")).to_be_visible()
            expect(page.locator("#graph-node-out [data-direction=out][data-port=artifact]")).to_be_visible()
            page.locator("#graph-palette-close").click()
            before=client.get("/api/graph",headers=hdr).json["revision"]
            page.locator("#graph-preflight").click()
            expect(page.locator("#graph-preflight-report")).to_be_visible()
            expect(page.locator("#graph-diag-count")).to_have_text("Blocked")
            expect(page.locator("#graph-status")).to_contain_text("Required input is not connected")
            assert client.get("/api/graph",headers=hdr).json["revision"]==before
            page.locator("#graph-preflight-close").click()
            expect(page.locator("#graph-node-train")).to_have_class(__import__("re").compile("invalid"))
            assert not state.jobs
            page.locator("#graph-node-opt .graph-node-head strong").click()
            expect(page.locator("#graph-inspector")).to_be_visible()
            expect(page.get_by_label("Implementation")).to_have_value("SGD")
            page.get_by_label("Implementation").select_option("AdamW")
            expect(page.get_by_label("lr",exact=True)).to_be_visible()
            page.locator("#graph-node-opt .graph-node-toggle").click()
            expect(page.locator("#graph-inspector")).to_be_hidden()
            expect(page.get_by_label("Implementation")).to_have_value("AdamW")
            page.get_by_label("Implementation").select_option("SGD")
            page.get_by_label("lr",exact=True).fill("0.01")
            page.get_by_label("lr",exact=True).press("Tab")
            page.locator("#graph-node-opt .graph-node-toggle").click()
            page.keyboard.press("Escape")
            page.locator("#graph-zoom-fit").click()
            page.locator('#graph-node-tokens [data-direction=out][data-port=tokens]').click()
            page.locator('#graph-node-train [data-direction=in][data-port=tokens]').click()
            expect(page.locator(".graph-edge")).to_have_count(9)
            page.keyboard.press("Escape")
            page.locator("#graph-preflight").click()
            expect(page.locator("#graph-diag-count")).to_have_text("Ready")
            assert not state.jobs
            assert client.get("/api/graph",headers=hdr).json["revision"]==before
            page.locator("#graph-preflight-close").click()
            page.locator("#graph-run").click()
            expect(page.locator("#graph-status")).to_contain_text("graph-worker",timeout=12000)
            assert state.jobs["graph-worker"]["graph_recipe"]["optimizer"]["implementation"]=="SGD"
            page.screenshot(path=str(tmp_path/"graph-execution.png"))
            assert not errors,errors
            server_training.stop_training_jobs()
        finally:browser.close()


def add_native(g,nid,operation,params=None):
    g["nodes"].append({"id":nid,"kind":"core","operation":operation,"params":params or {},"x":100,"y":100})


def run_worker_job(client,hdr,monkeypatch,protocol=14):
    deadline=time.monotonic()+15
    job=None
    while time.monotonic()<deadline:
        job=client.post("/api/poll",headers=hdr,json={"name":"graph-worker","protocol":protocol,"device":"cpu",
            "capabilities":{"backend":"cpu","protocol":protocol,"transformers_version":"5.27.1"}}).json["job"]
        if job:break
        time.sleep(.05)
    assert job,"graph failed to queue next trainer"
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
    done=client.post("/api/job-done",json={"name":"graph-worker","job_id":job["job_id"],"event_id":job["event_id"]},headers=hdr)
    assert done.status_code==200,done.data
    return job


def wait_graph(client,hdr):
    deadline=time.monotonic()+20
    while time.monotonic()<deadline:
        r=client.get("/api/graph?view=run",headers=hdr).json["run"]
        if r["status"]!="pending":return r
        time.sleep(.05)
    pytest.fail(f"Graph result timed out: {r}")


def save_graph(client,hdr,g):
    r=client.get("/api/graph",headers=hdr).json
    r=client.post("/api/graph",headers=hdr,json={"action":"apply","revision":r["revision"],"operations":[{"op":"replace","graph":g}]})
    assert r.status_code==200,r.data
    return r.json["revision"]


def start_graph(client,hdr,g):
    rev=save_graph(client,hdr,g)
    r=client.post("/api/graph",headers=hdr,json={"action":"run","revision":rev})
    assert r.status_code==200,r.data
    return r.json


def test_native_dag_trains_two_models_merges_and_branches(workspace,tmp_path,monkeypatch):
    import io,zipfile,job_events
    from safetensors.torch import load_file
    client,hdr=setup_graph(workspace,tmp_path,monkeypatch)
    g=graph()
    add_native(g,"train2","tns-train",{"steps":3,"batch_size":2,"eval_rounds":2,"eval_batch_size":2})
    add_native(g,"save2","tns-save-model")
    add_native(g,"merge","tns-merge-models",{"weight_b":.25})
    add_native(g,"infer","tns-inference",{"prompt":"The sun","max_tokens":3,"temperature":0.0})
    add_native(g,"download","tns-download-model")
    add_native(g,"direct","tns-inference",{"prompt":"The birds","max_tokens":3,"temperature":0.0})
    g["edges"] += [edge("t2-"+e["id"],e["from"]["node"],e["from"]["port"],"train2",e["to"]["port"])
                    for e in g["edges"] if e["to"]["node"]=="train"]
    g["edges"] += [edge("extra"+str(i),*v) for i,v in enumerate([
        ("train2","checkpoint","save2","checkpoint"),("out","artifact","merge","a"),
        ("save2","artifact","merge","b"),("merge","artifact","infer","artifact"),
        ("merge","artifact","download","artifact"),("out","artifact","direct","artifact")])]
    g=nodetorch.validate(g)[0]
    assert runtime.compile_graph(g)["train_count"]==2
    before=copy.deepcopy(state.settings)
    result=start_graph(client,hdr,g)
    eid=result["event_id"]
    a=run_worker_job(client,hdr,monkeypatch)
    assert job_events.get(eid)["status"]=="pending"
    b=run_worker_job(client,hdr,monkeypatch)
    assert a["run_id"]!=b["run_id"]
    r=wait_graph(client,hdr)
    assert r["status"]=="completed",r
    assert job_events.get(eid)["kind"]=="graph"
    assert job_events.get(eid)["completed_stages"]==len(g["nodes"])
    nodes=r["node_results"]
    assert all(v["status"]=="completed" for v in nodes.values())
    ar=nodes["out"]["outputs"]["artifact"];br=nodes["save2"]["outputs"]["artifact"];mr=nodes["merge"]["outputs"]["artifact"]
    assert {ar["run_id"],br["run_id"]}=={a["run_id"],b["run_id"]}
    assert mr["run_id"] not in (ar["run_id"],br["run_id"])
    paths=[state.RUN/ref["run_id"]/"merged.safetensors" for ref in (ar,br,mr)]
    at,bt,mt=map(load_file,paths)
    assert any(not torch.equal(at[k],bt[k]) for k in at)
    for k in at:
        assert torch.allclose(mt[k],torch.lerp(at[k],bt[k],.25)) if at[k].is_floating_point() else torch.equal(mt[k],at[k])
    assert nodes["direct"]["input_artifact"]==ar and nodes["infer"]["input_artifact"]==mr
    assert nodes["infer"]["inference"]["generated_tokens"]==3
    assert nodes["download"]["download"]==mr
    assert state.settings==before
    query=f"/api/graph?view=download&event_id={eid}&node=download"
    assert client.get(query).status_code==403
    response=client.get(query,headers=hdr)
    assert response.status_code==200,response.data[:200]
    with zipfile.ZipFile(io.BytesIO(response.data)) as z:
        assert z.read("merged.safetensors")==paths[-1].read_bytes()
        assert json.loads(z.read("artifact.json"))["arch_hash"]==mr["arch_hash"]
    response.close()
    assert client.get(query.replace(eid,"stale"),headers=hdr).status_code==400
    again=client.post("/api/graph",headers=hdr,json={"action":"playground","workflow":r["workflow_id"],
        "event_id":eid,"node":"infer","params":{"prompt":"Another prompt","max_tokens":2,"temperature":0.0}})
    assert again.status_code==200,again.data
    assert again.json["generated_tokens"]==2 and not state.jobs
    assert server_agent._agent_tool_tns({"command":"tns graph status"})["run"]["event_id"]==eid


def publish_small_model(arch="modern",width=32):
    import server_model_import,tokenizer
    t=config.operator_default_training()
    t["model"].update(arch_type=arch,d_model=width,n_layers=1,n_heads=2,n_kv_heads=1,ctx_len=32,ffn_mult=2,vocab_size=256)
    t["experts"]=[];t["tokenizer"].update(type="byte",vocab_size=256,path="")
    t=config.validate_training(t)
    rid="saved-model-"+str(width)
    stage=state.RUN/("."+rid);stage.mkdir()
    server_model_import.publish(stage,state.RUN/rid,rid,core.ModelFactory(t).create("trunk"),t,
        tokenizer.ByteTokenizer(),{"kind":"test"})
    return rid+":merged"


def test_artifact_only_graph_and_incompatible_merge(workspace,tmp_path,monkeypatch):
    client,hdr=setup_graph(workspace,tmp_path,monkeypatch)
    ref=publish_small_model();other=publish_small_model(width=64)
    state.nodes.clear();state.settings["workers"]={}
    g=nodetorch.empty()
    add_native(g,"load","tns-load-model",{"model_ref":ref})
    add_native(g,"infer","tns-inference",{"max_tokens":2,"temperature":0})
    g["edges"]=[edge("a","load","artifact","infer","artifact")]
    assert runtime.compile_graph(g)["ready"]
    bad=copy.deepcopy(g);add_native(bad,"other","tns-load-model",{"model_ref":other})
    add_native(bad,"merge","tns-merge-models")
    bad["edges"] += [edge("b","load","artifact","merge","a"),edge("c","other","artifact","merge","b")]
    assert any("same architecture" in e["message"] for e in runtime.compile_graph(bad)["errors"])
    result=start_graph(client,hdr,g);r=wait_graph(client,hdr)
    assert r["status"]=="completed",r
    assert r["node_results"]["infer"]["input_artifact"]["model_ref"]==ref
    assert not state.jobs and not state.active
    assert r["node_results"]["infer"]["inference"]["generated_tokens"]==2
