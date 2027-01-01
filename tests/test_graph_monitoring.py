"""One durable graph execution history, using actual training-job metrics."""
import json
import time

import job_events
import server_graph_runtime as runtime
import server_agent
import server_state as state
from test_nodetorch import workspace
from test_network_rework import isolated_net_server
from test_graph_execution import setup_graph,graph,start_graph,run_worker_job,wait_graph,save_graph


def wait_idle():
    deadline=time.monotonic()+5
    while runtime._active_for_root() and time.monotonic()<deadline:time.sleep(.02)
    assert not runtime._active_for_root()


def test_history_metrics_and_exact_stop(workspace,tmp_path,monkeypatch):
    client,hdr=setup_graph(workspace,tmp_path,monkeypatch)
    g=graph("checkpoint")
    a=start_graph(client,hdr,g)
    j1=run_worker_job(client,hdr,monkeypatch)
    first=wait_graph(client,hdr);wait_idle()
    assert first["status"]=="completed"
    b=start_graph(client,hdr,g)
    j2=run_worker_job(client,hdr,monkeypatch)
    second=wait_graph(client,hdr);wait_idle()
    assert second["status"]=="completed"
    wid=first["workflow_id"]
    assert j1["run_id"]!=j2["run_id"]
    listing=client.get("/api/graph",headers=hdr,query_string={"view":"history","workflow":wid,"limit":1}).json
    assert listing["runs"][0]["event_id"]==second["event_id"] and listing["next_cursor"]
    older=client.get("/api/graph",headers=hdr,query_string={"view":"history","workflow":wid,"limit":1,"before":listing["next_cursor"]}).json
    assert older["runs"][0]["event_id"]==first["event_id"]
    historical=client.get("/api/graph",headers=hdr,query_string={"view":"run","workflow":wid,"event_id":first["event_id"]}).json["run"]
    assert historical["run_id"]==j1["run_id"] and historical["node_results"]["train"]["status"]=="completed"
    for r,j in ((first,j1),(second,j2)):
        q={"view":"node_metrics","workflow":wid,"event_id":r["event_id"],"node":"train"}
        m=client.get("/api/graph",headers=hdr,query_string=q).json
        assert m["available"] and m["job"]["run_id"]==j["run_id"]
        assert m["job"]["job_id"]==j["job_id"] and m["loss"]
        assert client.get("/api/graph",query_string=q).status_code==403
    result=server_agent._agent_tool_tns({"command":"tns graph status --history --limit 1"})
    assert result["runs"][0]["event_id"]==second["event_id"]
    # New active run must not be stopped by a stale old receipt.
    third=start_graph(client,hdr,g)
    assert client.post("/api/graph",headers=hdr,json={"action":"stop","workflow":wid,"event_id":first["event_id"]}).status_code==400
    assert state.jobs
    response=client.post("/api/graph",headers=hdr,json={"action":"stop","workflow":wid,"event_id":third["event_id"]})
    assert response.status_code==200 and response.json["graph_stopped"]
    stopped=wait_graph(client,hdr);wait_idle()
    assert stopped["status"]=="stopped"
    assert not state.jobs
    assert len(client.get("/api/graph?view=history",headers=hdr).json["runs"])==3


def test_legacy_latest_only_migrates_losslessly(workspace,tmp_path,monkeypatch):
    client,hdr=setup_graph(workspace,tmp_path,monkeypatch)
    active=client.get("/api/graph?view=status",headers=hdr).json
    wid=active["workflow_id"];eid=job_events.begin("graph",workflow_id=wid)
    old={"workflow_id":wid,"event_id":eid,"revision":active["revision"],"run_id":None,
         "format":"checkpoint","node_results":{"a":{"operation":"tns-train","status":"failed"}}}
    p=state.ROOT/".tensornets"/"graph-runs.json";p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps({wid:old}),encoding="utf-8")
    before=p.read_bytes()
    job_events.finish(eid,"failed",message="test")
    r=client.get("/api/graph?view=history",headers=hdr).json
    assert r["runs"][0]["event_id"]==eid
    assert runtime.latest(wid)["node_results"]==old["node_results"]
    assert p.read_bytes()==before
    assert len(runtime.history(wid)["runs"])==1


def test_history_browser(workspace,tmp_path,monkeypatch):
    import os
    from pathlib import Path
    from urllib.parse import urlparse
    import pytest
    browser_path=os.environ.get('TNS_UI_BROWSER')
    if not browser_path:pytest.skip('Set TNS_UI_BROWSER')
    from playwright.sync_api import sync_playwright,expect
    client,hdr=setup_graph(workspace,tmp_path,monkeypatch)
    g=graph('checkpoint')
    runs=[]
    for _ in range(2):
        start_graph(client,hdr,g)
        run_worker_job(client,hdr,monkeypatch)
        runs.append(wait_graph(client,hdr));wait_idle()
    root=Path(__file__).resolve().parents[1]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=browser_path,headless=True,args=['--no-sandbox','--disable-dev-shm-usage','--disable-gpu'])
        try:
            page=browser.new_page(viewport={'width':1800,'height':1080},reduced_motion='reduce')
            failures=[];page.on('pageerror',lambda e:failures.append(str(e)))
            page.add_init_script("localStorage.setItem('tn','isolated-graph-admin')")
            def serve(route):
                u=urlparse(route.request.url)
                if u.path=='/':return route.fulfill(status=200,content_type='text/html',body=(root/'ui.html').read_bytes())
                if u.path.startswith('/assets/') and (root/u.path.lstrip('/')).is_file():
                    mime='text/css' if u.path.endswith('.css') else 'application/javascript' if u.path.endswith('.js') else 'image/svg+xml'
                    return route.fulfill(status=200,content_type=mime,body=(root/u.path.lstrip('/')).read_bytes())
                payload=route.request.post_data_json if route.request.method=='POST' else None
                with client.application.test_client() as c:
                    r=c.open(u.path+('?' + u.query if u.query else ''),method=route.request.method,headers=hdr,json=payload)
                    route.fulfill(status=r.status_code,content_type=r.content_type,body=r.get_data());r.close()
            page.route('http://tns.test/**',serve);page.goto('http://tns.test/')
            page.locator('#graph-nav').click()
            page.locator('#graph-workflows-toggle').click()
            page.get_by_role('button',name='Actions for Graph experiment').click()
            page.get_by_role('menuitem',name='Run history').click()
            expect(page.locator('#graph-history-list button')).to_have_count(2)
            row=page.locator('#graph-history-list button[data-event-id="'+runs[0]['event_id']+'"]')
            row.click();expect(row).to_have_attribute('aria-current','true')
            details=page.locator('#graph-history-details')
            expect(details).to_contain_text('completed')
            details.get_by_role('button',name='Loss & throughput').click()
            expect(details.get_by_role('img',name='Training loss curve')).to_be_visible()
            assert not failures,failures
        finally:browser.close()
