"""Actual data operations in the Graph, using the existing worker job path."""
import hashlib
import json
import time

import pytest

import corpus_worker
import nodetorch
import prepared_peer
import server_corpus
import server_graph_runtime as runtime
import server_sources
import server_state as state
from test_corpus_builder import factory, make_origin
from test_dataset_workspace import RECIPE, finish_preparation, make_peer
from test_graph_execution import setup_graph, start_graph, save_graph, wait_graph
from test_nodetorch import workspace, node, edge
from test_network_rework import isolated_net_server  # noqa: F401
from test_preparation_worker_pool import register


def acquire_graph(source="test-corpus",resume_id=""):
    g=nodetorch.empty()
    g["nodes"]=[node("pool","core",operation="tns-worker-pool",params={"workers":["graph-worker","second-worker"]}),
                node("get","core",operation="tns-acquire-data",params={"source_id":source,"unlimited":True,"resume_id":resume_id})]
    g["edges"]=[edge("pool-to-data","pool","pool","get","pool")]
    return nodetorch.validate(g)[0]


def prep_graph(ref="file:graph.txt"):
    g=nodetorch.empty()
    data={k:v for k,v in RECIPE.items() if k in ("ref","allow_partial")}
    g["nodes"]=[node("pool","core",operation="tns-worker-pool",params={"workers":["graph-worker","second-worker"]}),
                node("data","core",operation="tns-dataset",params={**data,"ref":ref}),
                node("prep","core",operation="tns-prepare-data",params={"vocab_size":512,"context_length":32,"specialist_count":2,"token_budget":2048,"validation_fraction":.1,"seed":0})]
    g["edges"]=[edge("pool-to-prep","pool","pool","prep","pool"),
                edge("data-to-prep","data","dataset","prep","dataset")]
    return nodetorch.validate(g)[0]


def test_acquisition_graph_two_workers_and_exact_library_result(workspace,tmp_path,monkeypatch):
    client,hdr=setup_graph(workspace,tmp_path,monkeypatch)
    register("second-worker")
    register("outside-worker")
    origin,spec,raw=make_origin(monkeypatch)
    first=next(url for url in origin.objects if url.endswith(".jsonl.gz"))
    other=first.replace("data.jsonl.gz","other.txt")
    second=b"Independent source file of original training data.\n"*100
    origin.objects[other]=second
    origin.objects[spec["manifest_url"]]+=(other+" "+hashlib.sha256(second).hexdigest()+" "+str(len(second))+"\n").encode()
    server_sources.save({"id":"test-corpus","manifest_url":spec["manifest_url"]})
    discover=server_corpus.discover_plan
    monkeypatch.setattr(server_corpus,"discover_plan",lambda spec:discover(spec,fetcher_factory=factory(origin)))
    g=acquire_graph()
    assert runtime.compile_graph(g)["ready"]
    assert not origin.calls
    start=start_graph(client,hdr,g)
    began=time.monotonic()
    while not server_corpus._active and time.monotonic()-began<5:time.sleep(.02)
    jid=next(iter(server_corpus._active))
    peers={name:prepared_peer.Peer("http://127.0.0.1:8700",tmp_path/name/".tensornets")
           for name in ("graph-worker","second-worker","outside-worker")}
    def call(path,body):
        with client.application.test_client() as c:
            r=c.post(path,headers=hdr,json=body)
            assert r.status_code==200,r.data
            return r.data
    def poll(name):
        return json.loads(call("/api/poll",{"name":name,"protocol":16,"device":"cpu",
            "capabilities":{"backend":"cpu","protocol":16},"corpus_peer":peers[name].advertise()}))["corpus_job"]
    try:
        until=time.monotonic()+10
        tasks={}
        while len(tasks)<2 and time.monotonic()<until:
            assert poll("outside-worker") is None
            for name in ("graph-worker","second-worker"):
                if name not in tasks:
                    task=poll(name)
                    if task:tasks[name]=task
            time.sleep(.02)
        assert len(tasks)==2
        for name,task in tasks.items():corpus_worker.run(task,peers[name],call,fetcher_factory=factory(origin))
        receipt=wait_graph(client,hdr)
        assert receipt["status"]=="completed",receipt
        r=receipt["node_results"]["get"]
        assert r["dataset_ref"]=="prepared:"+jid and r["acquisition"]["files_done"]==2
        assert {t["worker"] for t in r["acquisition"]["tasks"]}==set(tasks)
        assert any(row["ref"]==r["dataset_ref"] for row in client.get("/api/data/library",headers=hdr).json["files"])
        assert server_corpus.result(jid)["stored_bytes"]==len(raw)+len(second)
    finally:
        if jid in server_corpus._active:server_corpus.cancel(jid)
        for peer in peers.values():peer.close()


def test_graph_preparation_executes_on_pool_and_pins_specialist_shards(workspace,tmp_path,monkeypatch):
    client,hdr=setup_graph(workspace,tmp_path,monkeypatch)
    register("second-worker")
    g=prep_graph()
    result=runtime.compile_graph(g)
    assert result["ready"],result
    start_graph(client,hdr,g)
    deadline=time.monotonic()+10
    while not server_preprocessing_pending() and time.monotonic()<deadline:time.sleep(.02)
    peer=make_peer(tmp_path)
    try:
        task=finish_preparation(client,hdr,peer,worker="second-worker")
        assert task["spec"]["shard_count"]==3
        receipt=wait_graph(client,hdr)
        assert receipt["status"]=="completed",receipt
        r=receipt["node_results"]["prep"]
        assert r["preparation"]["status"]=="complete" and r["preparation"]["worker"]=="second-worker"
    finally:peer.close()


def server_preprocessing_pending():
    import server_preprocessing
    return bool(server_preprocessing._active)


def test_graph_acquisition_stop_cancels_exact_job(workspace,tmp_path,monkeypatch):
    client,hdr=setup_graph(workspace,tmp_path,monkeypatch)
    register("second-worker")
    origin,spec,_=make_origin(monkeypatch)
    server_sources.save({"id":"test-corpus","manifest_url":spec["manifest_url"]})
    discover=server_corpus.discover_plan
    monkeypatch.setattr(server_corpus,"discover_plan",lambda spec:discover(spec,fetcher_factory=factory(origin)))
    launched=start_graph(client,hdr,acquire_graph())
    deadline=time.monotonic()+5
    while not server_corpus._active and time.monotonic()<deadline:time.sleep(.02)
    jid=next(iter(server_corpus._active))
    runtime.stop_execution(launched["run"]["workflow_id"],launched["event_id"])
    row=wait_graph(client,hdr)
    assert row["status"]=="stopped"
    assert server_corpus.status(jid)["status"]=="cancelled"


def test_data_nodes_browser_source_and_preflight(workspace,tmp_path,monkeypatch):
    import os
    from pathlib import Path
    from urllib.parse import urlparse
    if not os.environ.get("TNS_UI_BROWSER"):pytest.skip("Set TNS_UI_BROWSER")
    from playwright.sync_api import sync_playwright,expect
    client,hdr=setup_graph(workspace,tmp_path,monkeypatch)
    register("second-worker")
    server_sources.save({"id":"test-corpus","name":"Verified test source","manifest_url":"https://catalog.example.org/urls.txt"})
    g=acquire_graph(source="")
    g["nodes"][0].update(x=100,y=150)
    g["nodes"][1].update(x=410,y=150)
    save_graph(client,hdr,g)
    root=Path(__file__).resolve().parents[1]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=os.environ["TNS_UI_BROWSER"],headless=True,args=["--no-sandbox","--disable-dev-shm-usage","--disable-gpu"])
        try:
            page=browser.new_page(viewport={"width":1700,"height":1000},reduced_motion="reduce")
            errors=[]
            page.on("pageerror",lambda e:errors.append(str(e)))
            page.add_init_script("localStorage.setItem('tn','isolated-graph-admin')")
            def serve(route):
                u=urlparse(route.request.url)
                if u.path=="/":return route.fulfill(status=200,content_type="text/html",body=(root/"ui.html").read_bytes())
                if u.path.startswith("/assets/") and (root/u.path.lstrip("/")).is_file():
                    mime="text/css" if u.path.endswith(".css") else "application/javascript" if u.path.endswith(".js") else "image/svg+xml"
                    return route.fulfill(status=200,content_type=mime,body=(root/u.path.lstrip("/")).read_bytes())
                payload=route.request.post_data_json if route.request.method=="POST" else None
                with client.application.test_client() as c:
                    r=c.open(u.path+("?" + u.query if u.query else ""),method=route.request.method,headers=hdr,json=payload)
                    route.fulfill(status=r.status_code,content_type=r.content_type,body=r.get_data())
            page.route("http://tns.test/**",serve)
            page.goto("http://tns.test/")
            page.locator("#graph-nav").click()
            expect(page.locator("#graph-node-get")).to_be_visible()
            page.locator("#graph-node-get .graph-node-head").click()
            select=page.get_by_label("Saved dataset source")
            expect(select.locator("option[value=test-corpus]")).to_have_count(1)
            select.select_option("test-corpus")
            page.keyboard.press("Control+s")
            expect(page.locator("#graph-status")).to_contain_text("Saved revision")
            saved=client.get("/api/graph",headers=hdr).json
            assert next(n for n in saved["graph"]["nodes"] if n["id"]=="get")["params"]["source_id"]=="test-corpus"
            report=client.post("/api/graph",headers=hdr,json={"action":"preflight","revision":saved["revision"]}).json
            assert report["ready"] and report["placements"]["get"]["execution_context"]["workers"]==["graph-worker","second-worker"]
            assert not server_corpus._active and not errors
        finally:browser.close()
