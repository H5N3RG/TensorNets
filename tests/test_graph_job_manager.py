"""Canvas manager projects the real coordinator scheduler and exact graph abort."""
import os
from pathlib import Path
from urllib.parse import urlparse
import pytest

import job_events
import agent_tns
import server_agent
import server_state as state
from test_graph_execution import setup_graph,graph,save_graph
from test_nodetorch import workspace
from test_network_rework import isolated_net_server


def test_canvas_job_manager(workspace,tmp_path,monkeypatch):
    browser_path=os.environ.get("TNS_UI_BROWSER")
    if not browser_path:pytest.skip("Set TNS_UI_BROWSER")
    from playwright.sync_api import sync_playwright,expect
    client,hdr=setup_graph(workspace,tmp_path,monkeypatch)
    save_graph(client,hdr,graph())
    r=client.get("/api/graph",headers=hdr).json
    prior=job_events.begin("merge",node="Coordinator",dense=True)
    job_events.finish(prior,"completed",message="Previous export completed")
    started=client.post("/api/graph",headers=hdr,json={"action":"run","revision":r["revision"]})
    assert started.status_code==200,started.data
    eid=started.json["event_id"]
    row=client.get("/api/graph?view=run",headers=hdr).json
    assert row["active"]["event_id"]==eid
    assert any(n["id"]=="out" for n in row["active"]["queued_nodes"])
    listing=client.get("/api/jobs",headers=hdr).json
    assert any(j["event_id"]==eid and j["workflow_id"]==row["active"]["workflow_id"] for j in listing["active"])
    assert state.jobs
    harness=server_agent._agent_tool_tns({"command":"tns graph status --jobs --limit 15"})
    assert {j["event_id"] for j in harness["active"]}=={j["event_id"] for j in listing["active"]}
    assert not agent_tns.classify_tns_command("tns graph status --jobs --event "+eid)["valid"]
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
            toggle=page.locator("#graph-jobs-toggle");manager=page.locator("#graph-jobs")
            expect(toggle).to_be_visible();expect(manager).to_be_hidden()
            canvas=page.locator(".graph-canvas").bounding_box();b=toggle.bounding_box()
            assert abs(canvas["x"]+canvas["width"]-b["x"]-b["width"]-17)<3
            toggle.click();expect(manager).to_be_visible()
            expect(manager.locator(f'[data-event-id="{eid}"]')).to_contain_text("Running")
            expect(manager.locator(f'[data-event-id="{prior}"]')).to_contain_text("Completed")
            expect(manager).to_contain_text("Remaining workflow stages")
            expect(manager).to_contain_text("Queued")
            expect(page.locator("#graph-stop")).to_be_visible()
            dialogs=[]
            def dismiss(d):dialogs.append(d.message);d.dismiss()
            page.once("dialog",dismiss);page.locator("#graph-stop").click()
            assert dialogs and "running worker" in dialogs[0]
            assert job_events.get(eid)["status"]=="pending"
            page.once("dialog",lambda d:d.accept());page.locator("#graph-stop").click()
            expect(manager.locator(f'[data-event-id="{eid}"]')).to_contain_text("Stopped",timeout=12000)
            expect(page.locator("#graph-stop")).to_be_hidden()
            assert job_events.get(eid)["status"]=="stopped"
            assert not state.jobs
            manager.locator(f'[data-event-id="{eid}"]').click()
            expect(manager).to_be_hidden()
            expect(page.locator("#graph-history")).to_be_visible()
            expect(page.locator("#graph-history-details")).to_contain_text("stopped")
            assert not errors,errors
        finally:browser.close()
