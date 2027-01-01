"""Canvas progress, multi-worker monitor, and exact durable metric provenance."""
import os
from pathlib import Path
from urllib.parse import urlparse
import pytest

import job_events
import server_graph_runtime as runtime
import server_jobs
import server_state as state
from test_graph_flexolmo import setup_flex,flex_graph,poll,execute_job
from test_graph_execution import start_graph
from test_nodetorch import workspace
from test_network_rework import isolated_net_server


def test_metric_series_are_measured_and_optional():
    data=server_jobs._summarize([
        {"code":"train_start","details":{"base_validation_loss":4.5}},
        {"code":"step","details":{"step":1,"total":2,"loss":4.0,"tokens_s":100,"vram_allocated_bytes":2**30}},
        {"code":"step","details":{"step":2,"total":2,"loss":3.0,"tokens_s":120}},
        {"code":"post_export","details":{"after_loss":3.8}},
    ])
    assert data["loss"]==[[1,4.0],[2,3.0]]
    assert data["speed"]==[[1,100],[2,120]]
    assert data["memory"]==[[1,2**30]]
    assert data["validation"]==[[0,4.5],[2,3.8]]
    empty=server_jobs._summarize([{"code":"step","details":{"step":1,"loss":4.0}}])
    assert empty["validation"]==empty["memory"]==empty["speed"]==[]


def test_live_monitor_flex_workers(workspace,tmp_path,monkeypatch):
    browser_path=os.environ.get("TNS_UI_BROWSER")
    if not browser_path:pytest.skip("Set TNS_UI_BROWSER")
    from playwright.sync_api import sync_playwright,expect
    client,hdr=setup_flex(workspace,tmp_path,monkeypatch)
    start_graph(client,hdr,flex_graph())
    initial=client.get("/api/graph?view=run",headers=hdr).json
    eid,wid=initial["active"]["event_id"],initial["active"]["workflow_id"]
    trunk=poll(client,hdr,"graph-worker")
    execute_job(client,hdr,monkeypatch,"graph-worker",trunk)
    for i,name in enumerate(("graph-worker","second")):
        j=poll(client,hdr,name)
        for step in (1,2):
            r=client.post("/api/progress",headers=hdr,json={"name":name,"job":f"expert{i}","job_id":j["job_id"],"event_id":j["event_id"],"step":step,"total":3,"loss":5-i-step/2,
                        "tokens_s":80+i*20+step,"eta_s":3,"vram_allocated_bytes":(i+1)*2**30})
            assert r.status_code==200,r.data
    report=runtime.node_metrics(wid,eid,"train")
    assert len(report["stages"])==3
    assert report["stages"][-1]["memory"]==[[1,2**31],[2,2**31]]
    assert report["stages"][-1]["job"]["progress"]["step"]==2
    root=Path(__file__).resolve().parents[1]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=browser_path,headless=True,args=["--no-sandbox","--disable-dev-shm-usage","--disable-gpu"])
        try:
            page=browser.new_page(viewport={"width":1600,"height":920})
            errors=[];page.on("pageerror",lambda e:errors.append(str(e)))
            page.add_init_script("localStorage.setItem('tn','isolated-graph-admin')")
            def serve(route):
                u=urlparse(route.request.url)
                if u.path=="/":return route.fulfill(status=200,content_type="text/html",body=(root/"ui.html").read_bytes())
                if u.path.startswith("/assets/") and (root/u.path.lstrip("/")).is_file():
                    mime="text/css" if u.path.endswith(".css") else "application/javascript" if u.path.endswith(".js") else "image/svg+xml"
                    return route.fulfill(status=200,content_type=mime,body=(root/u.path.lstrip("/")).read_bytes())
                payload=route.request.post_data_json if route.request.method=="POST" else None
                with client.application.test_client() as c:
                    res=c.open(u.path+("?" + u.query if u.query else ""),method=route.request.method,headers=hdr,json=payload)
                    route.fulfill(status=res.status_code,content_type=res.content_type,body=res.get_data())
                    res.close()
            page.route("http://tns.test/**",serve);page.goto("http://tns.test/")
            toggle=page.locator("#graph-monitor-toggle");monitor=page.locator("#graph-monitor")
            expect(toggle).to_be_visible();expect(monitor).to_be_hidden()
            expect(toggle.locator("svg")).to_be_visible(timeout=12000)
            expect(page.locator("#graph-node-train progress[value='2']")).to_have_count(2)
            assert all(p.get_attribute("max")=="3" for p in page.locator("#graph-node-train progress[value='2']").all())
            assert toggle.bounding_box()["x"]<page.locator("#graph-jobs-toggle").bounding_box()["x"]
            toggle.click();expect(monitor).to_be_visible()
            loss=monitor.locator(".graph-monitor-chart").nth(0)
            expect(loss.locator("polyline")).to_have_count(2)
            # The public reference has only one actual sample, drawn as a point.
            expect(loss.locator("circle")).to_have_count(1)
            assert len(set(loss.locator("polyline,circle").evaluate_all("els=>els.map(e=>e.getAttribute(e.tagName==='circle'?'fill':'stroke'))")))==3
            legend=loss.get_by_role("button",name="Specialist 1 · second · Train loss",exact=False)
            expect(legend).to_have_attribute("aria-pressed","true")
            legend.click();expect(loss.locator("polyline")).to_have_count(1)
            expect(legend).to_have_attribute("aria-pressed","false")
            legend.click();expect(loss.locator("polyline")).to_have_count(2)
            expect(monitor.get_by_role("heading",name="Throughput · tokens/s")).to_be_visible()
            expect(monitor.get_by_role("heading",name="Torch accelerator allocation · GiB")).to_be_visible()
            expect(monitor).to_contain_text("Held-out validation appears only after a measured evaluation.")
            # Monitor follows active graph by execution ID even when a different workflow is opened.
            created=client.post("/api/graph",headers=hdr,json={"action":"new","name":"Different workflow"})
            assert created.status_code==200
            expect(page.locator("#graph-status")).to_contain_text("Different workflow",timeout=12000)
            expect(monitor).to_contain_text("Specialist 1",timeout=12000)
            page.screenshot(path=str(tmp_path/"live-monitor.png"))
            assert not errors,errors
        finally:
            browser.close()
            runtime.stop_execution(wid,eid)
