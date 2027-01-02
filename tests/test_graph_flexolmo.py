"""Genuine graph-dispatched FlexOlmo workers and sealed-reference assembly."""
import copy
import time
from types import SimpleNamespace
import pytest
import torch

import architecture
import core
import node
import nodetorch
import server_graph_runtime as runtime
import server_state as state
import server_training
from corpus_store import hash_file
from test_network_rework import isolated_net_server
from test_nodetorch import workspace,edge
from test_graph_execution import add_native,graph,setup_graph,start_graph,wait_graph,run_worker_job

def flex_graph():
    g=graph()
    next(n for n in g["nodes"] if n["id"]=="model")["params"].update(
        architecture="flexolmo",specialist_count=2,flex_top_k=2)
    next(n for n in g["nodes"] if n["id"]=="train")["params"].update(steps=2,expert_steps=3,expert_batch_size=2)
    add_native(g,"pool","tns-worker-pool",{"workers":["graph-worker","second"]})
    add_native(g,"strategy","tns-distribution",{"strategy":"flexolmo","reference_worker":"graph-worker",
                                                "expert_workers":["graph-worker","second"]})
    add_native(g,"infer","tns-inference",{"max_tokens":3,"temperature":0})
    g["edges"] += [edge("pool-strategy","pool","pool","strategy","pool"),
                   edge("strategy-trainer","strategy","execution","train","execution"),
                   edge("infer-model","out","artifact","infer","artifact")]
    return nodetorch.validate(g)[0]

def setup_flex(workspace,tmp_path,monkeypatch):
    client,hdr=setup_graph(workspace,tmp_path,monkeypatch)
    state.nodes["graph-worker"]["protocol"]=17
    state.nodes["graph-worker"]["capabilities"]["protocol"]=17
    state.settings["workers"]["second"]={"enabled":True,"slot":None}
    state.nodes["second"]=copy.deepcopy(state.nodes["graph-worker"])
    return client,hdr

def poll(client,hdr,name,protocol=17):
    return client.post("/api/poll",headers=hdr,json={"name":name,"protocol":protocol,"device":"cpu",
        "capabilities":{"backend":"cpu","protocol":protocol,"transformers_version":architecture.TRANSFORMERS_VERSION}}).json["job"]

def execute_job(client,hdr,monkeypatch,name,job):
    monkeypatch.setattr(node,"a",SimpleNamespace(name=name,server="http://local",precision="fp32"))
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
    done=client.post("/api/job-done",json={"name":name,"job_id":job["job_id"],"event_id":job["event_id"]},headers=hdr)
    assert done.status_code==200,done.data

def test_real_flexolmo_graph(workspace,tmp_path,monkeypatch):
    client,hdr=setup_flex(workspace,tmp_path,monkeypatch)
    g=flex_graph()
    before=copy.deepcopy(state.settings)
    plan=runtime.compile_graph(g);assert plan["ready"],plan
    assert plan["placements"]["train"]["assignment"]=={"reference":"graph-worker","experts":["graph-worker","second"]}
    start_graph(client,hdr,g)
    # No protocol-16 worker may silently ignore the specialist recipe.
    assert poll(client,hdr,"graph-worker",16) is None
    trunk=poll(client,hdr,"graph-worker");assert trunk["type"]=="trunk"
    execute_job(client,hdr,monkeypatch,"graph-worker",trunk)
    rid=trunk["run_id"];folder=state.RUN/rid
    anchor_hash=hash_file(folder/"trunk.pt")[0]
    stale=client.post(f"/api/runs/{rid}/upload?name=trunk",headers=hdr,data=(folder/"trunk.pt").read_bytes())
    assert stale.status_code==409
    assert hash_file(folder/"trunk.pt")[0]==anchor_hash
    assert set(state.jobs)=={"graph-worker","second"}
    for i,name in enumerate(("graph-worker","second")):
        j=poll(client,hdr,name)
        assert j["type"]=="expert" and j["slot"]==i and j["shard"]=={"index":i+1,"count":3}
        assert j["run_id"]==rid and j["steps"]==3
        assert j["graph_recipe"]["anchor_sha256"]==anchor_hash
        execute_job(client,hdr,monkeypatch,name,j)
        meta,_=core.inspect_checkpoint((folder/f"expert{i}.pt").read_bytes())
        assert meta["optimizer_state_dict"]["param_groups"][0]["momentum"]==0.9
        assert meta["optimizer_state_dict"]["param_groups"][0]["lr"]==pytest.approx(.00125)
    result=wait_graph(client,hdr)
    assert result["status"]=="completed",result
    assert hash_file(folder/"trunk.pt")[0]==anchor_hash
    assert (folder/"merged.safetensors").exists()
    assert result["node_results"]["infer"]["inference"]["generated_tokens"]==3
    assert len(server_training.load_run_eval(rid)["gate"])==2
    metrics=runtime.node_metrics(result["workflow_id"],result["event_id"],"train")
    assert [m["label"] for m in metrics["stages"]]==["Public reference","Specialist 0","Specialist 1"]
    assert [m["job"]["node"] for m in metrics["stages"]]==["graph-worker","graph-worker","second"]
    assert all(m["loss"] for m in metrics["stages"])
    import job_reports, job_events
    report=job_reports.report_for(job_events.get(result["event_id"]))
    assert [t["type"] for t in report["training_reports"]]==["trunk","expert","expert"]
    assert all(t["stage_parameters"]>0 and t["tokens_processed_this_execution"]>0 for t in report["training_reports"])
    assert report["evaluation_reports"][0]["evaluated_experts"]==2
    assert report["evaluation_reports"][0]["validation_perplexity"] is None

    assert state.settings==before

def test_flexolmo_graph_assignment_preflight(workspace,tmp_path,monkeypatch):
    setup_flex(workspace,tmp_path,monkeypatch)
    g=flex_graph()
    strategy=next(n for n in g["nodes"] if n["id"]=="strategy")
    strategy["params"]["expert_workers"]=["graph-worker"]
    assert not runtime.compile_graph(g)["ready"]
    strategy["params"]["expert_workers"]=["graph-worker","unlisted"]
    assert not runtime.compile_graph(g)["ready"]
    strategy["params"]["expert_workers"]=["graph-worker","second"]
    state.nodes["second"]["protocol"]=16
    assert not runtime.compile_graph(g)["ready"]
    state.nodes["second"]["protocol"]=17
    strategy["params"]["expert_workers"]=["graph-worker","graph-worker"]
    assert runtime.compile_graph(g)["ready"]
    strategy["params"]["expert_workers"]=["graph-worker","second"]
    next(n for n in g["nodes"] if n["id"]=="out")["params"]["format"]="checkpoint"
    assert not runtime.compile_graph(g)["ready"]
    assert not state.jobs

def test_flexolmo_graph_missing_assigned_worker_fails_without_fallback(workspace,tmp_path,monkeypatch):
    client,hdr=setup_flex(workspace,tmp_path,monkeypatch)
    start_graph(client,hdr,flex_graph())
    j=poll(client,hdr,"graph-worker")
    state.nodes["second"]["seen"]=0
    execute_job(client,hdr,monkeypatch,"graph-worker",j)
    result=wait_graph(client,hdr)
    assert result["status"]=="failed",result
    assert "second" in result["message"] and "substitution" in result["message"]
    assert not state.jobs and not (state.RUN/j["run_id"]/"merged.safetensors").exists()


def test_flexolmo_repeated_worker_runs_slots_sequentially(workspace,tmp_path,monkeypatch):
    client,hdr=setup_flex(workspace,tmp_path,monkeypatch)
    g=flex_graph()
    next(n for n in g["nodes"] if n["id"]=="strategy")["params"]["expert_workers"]=["graph-worker","graph-worker"]
    start_graph(client,hdr,g)
    j=poll(client,hdr,"graph-worker");execute_job(client,hdr,monkeypatch,"graph-worker",j)
    for i in range(2):
        assert set(state.jobs)=={"graph-worker"}
        j=poll(client,hdr,"graph-worker");assert j["slot"]==i
        execute_job(client,hdr,monkeypatch,"graph-worker",j)
    result=wait_graph(client,hdr);assert result["status"]=="completed",result
    assert not state.jobs

def test_flexolmo_uses_explicit_three_shard_bpe_preparation(workspace,tmp_path,monkeypatch):
    import config,preprocessing,server_preprocessing,corpus_builder
    from test_preprocessing import Peer
    client,hdr=setup_flex(workspace,tmp_path,monkeypatch)
    g=flex_graph()
    next(n for n in g["nodes"] if n["id"]=="tokens")["params"].update(type="bpe",vocab_size=512)
    next(n for n in g["nodes"] if n["id"]=="data")["params"]["token_budget"]=2000
    data=next(n for n in g["nodes"] if n["id"]=="data")
    t=config.operator_default_training()
    runtime._dataset(t,data["params"])
    t["tokenizer"].update(type="bpe",vocab_size=512,path="")
    model=dict(next(n for n in g["nodes"] if n["id"]=="model")["params"])
    arch=model.pop("architecture");count=model.pop("specialist_count")
    t["model"].update(model,arch_type=arch,vocab_size=512)
    t["experts"]=[{"name":f"specialist{i}","width":model["d_model"]*model["ffn_mult"]} for i in range(count)]
    t=config.validate_training(t)
    spec,local,tok=server_preprocessing.snapshot(t)
    assert spec["shard_count"]==3
    peer=Peer(tmp_path/".tensornets")
    tile=spec["source"]["tile"]
    (peer.cache/tile["sha256"]).write_bytes(local.read_bytes())
    product=preprocessing.prepare(spec,t,peer,lambda *a:pytest.fail("Unexpected data download"),tokenizer_json=tok)
    corpus_builder.atomic_json(server_preprocessing.directory(preprocessing.identity(spec))/"result.json",product)
    assert runtime.compile_graph(g)["ready"]
    start_graph(client,hdr,g)
    j=poll(client,hdr,"graph-worker");execute_job(client,hdr,monkeypatch,"graph-worker",j)
    for i,name in enumerate(("graph-worker","second")):
        expert=poll(client,hdr,name)
        assert expert["shard"]["index"]==i+1
        assert expert["token_preparation"]==j["token_preparation"]
        execute_job(client,hdr,monkeypatch,name,expert)
    result=wait_graph(client,hdr);assert result["status"]=="completed",result


def test_flexolmo_browser_assignment_controls(workspace,tmp_path,monkeypatch):
    import os
    from pathlib import Path
    from urllib.parse import urlparse
    if not os.environ.get("TNS_UI_BROWSER"):pytest.skip("Set TNS_UI_BROWSER")
    from playwright.sync_api import sync_playwright,expect
    from test_graph_execution import save_graph
    client,hdr=setup_flex(workspace,tmp_path,monkeypatch)
    g=flex_graph()
    pos={"data":(40,40),"tokens":(285,40),"model":(530,40),"opt":(775,40),"sched":(1020,40),
         "pool":(40,350),"strategy":(285,350),"train":(530,350),"out":(775,350),"infer":(1020,350)}
    for n in g["nodes"]:
        n["x"],n["y"]=pos[n["id"]]
    next(n for n in g["nodes"] if n["id"]=="strategy")["params"].update(reference_worker="",expert_workers=[])
    save_graph(client,hdr,g)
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
            page.locator("#graph-node-strategy .graph-node-head strong").click()
            ref=page.get_by_label("Public reference worker",exact=True)
            expect(ref).to_be_visible();ref.select_option("graph-worker")
            page.get_by_role("button",name="Add specialist assignment").click()
            page.get_by_label("Specialist 0 worker").select_option("graph-worker")
            page.get_by_role("button",name="Add specialist assignment").click()
            page.get_by_label("Specialist 1 worker").select_option("second")
            page.locator("#graph-preflight").click()
            expect(page.locator("#graph-diag-count")).to_have_text("Ready")
            expect(page.locator("#graph-diagnostic-list")).to_contain_text("Specialist 1 → second")
            assert not state.jobs and not errors
        finally:browser.close()
