"""Workflow gallery: real saved graph previews, tabs, creation and guarded deletion."""
import os
import json
from pathlib import Path
from urllib.parse import urlparse

import pytest
import nodetorch
from test_nodetorch import workspace,edge
from test_network_rework import isolated_net_server
from test_graph_execution import add_native,save_graph


def test_workflow_gallery_preview_switch_create_and_delete(workspace,tmp_path):
    browser_path=os.environ.get("TNS_UI_BROWSER")
    if not browser_path:pytest.skip("Set TNS_UI_BROWSER")
    from playwright.sync_api import sync_playwright,expect
    client,hdr=workspace
    client.post("/api/graph",headers=hdr,json={"action":"mode","enabled":True})
    g=nodetorch.empty();g["name"]="Network training"
    add_native(g,"pool","tns-worker-pool");add_native(g,"strategy","tns-distribution")
    g["nodes"][0].update(x=-170,y=50);g["nodes"][1].update(x=180,y=-100)
    g["edges"]=[edge("context","pool","pool","strategy","pool")]
    save_graph(client,hdr,g)
    first=client.get("/api/graph",headers=hdr).json["workflow_id"]
    response=client.post("/api/graph?view=full",headers=hdr,json={"action":"new","name":"Experiment B"})
    second=response.json["workflow_id"]
    h=nodetorch.empty();h["name"]="Experiment B"
    add_native(h,"load","tns-load-model")
    save_graph(client,hdr,h)
    root=Path(__file__).resolve().parents[1]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=browser_path,headless=True,args=["--no-sandbox","--disable-dev-shm-usage","--disable-gpu"])
        try:
            page=browser.new_page(viewport={"width":1800,"height":1080},reduced_motion="reduce")
            failures=[];page.on("pageerror",lambda e:failures.append(str(e)))
            page.add_init_script("localStorage.setItem('tn','isolated-graph-admin')")
            def serve(route):
                u=urlparse(route.request.url)
                if u.path=="/":return route.fulfill(status=200,content_type="text/html",body=(root/"ui.html").read_bytes())
                if u.path.startswith("/assets/") and (root/u.path.lstrip("/")).is_file():
                    mime="text/css" if u.path.endswith(".css") else "application/javascript" if u.path.endswith(".js") else "image/svg+xml"
                    return route.fulfill(status=200,content_type=mime,body=(root/u.path.lstrip("/")).read_bytes())
                payload=route.request.post_data_json if route.request.method=="POST" else None
                with client.application.test_client() as c:
                    r=c.open(u.path+("?"+u.query if u.query else ""),method=route.request.method,headers=hdr,json=payload)
                    route.fulfill(status=r.status_code,content_type=r.content_type,headers={k:v for k,v in r.headers.items() if k.lower()=="content-disposition"},body=r.get_data())
                    r.close()
            page.route("http://tns.test/**",serve);page.goto("http://tns.test/")
            toggle=page.locator("#graph-workflows-toggle");lib=page.locator("#graph-library-toggle")
            drawer=page.locator("#graph-workflow-drawer")
            expect(page.locator("#graph-nav")).to_be_visible();expect(toggle).to_be_hidden()
            page.locator("#graph-nav").click();expect(toggle).to_be_visible()
            assert toggle.evaluate("e=>e.previousElementSibling.id")=="graph-library-toggle"
            lib.click();expect(page.locator("#graph-palette")).to_be_visible()
            assert page.locator(".graph-actions").count()==0
            toggle.click();expect(drawer).to_be_visible();expect(page.locator("#graph-palette")).to_be_hidden()
            a=page.get_by_role("button",name="Open workflow Network training")
            b=page.get_by_role("button",name="Open workflow Experiment B")
            expect(a).to_be_visible();expect(b).to_have_attribute("aria-current","true")
            expect(a.locator("svg path")).to_have_count(1)
            expect(a.locator("svg rect")).to_have_count(4)
            expect(b.locator("svg rect")).to_have_count(2)
            assert a.bounding_box()["y"]<b.bounding_box()["y"]
            box=drawer.bounding_box();sidebar=page.locator(".sidebar").bounding_box()
            assert abs(box["x"]-sidebar["x"]-sidebar["width"])<2
            page.screenshot(path=str(tmp_path/"workflow-gallery.png"))
            # Export the saved inactive workflow without opening or changing it.
            menu=page.locator("#graph-workflow-menu")
            page.get_by_role("button",name="Actions for Network training").click()
            expect(menu).to_be_visible()
            with page.expect_download() as downloaded:
                menu.get_by_role("menuitem",name="Export JSON").click()
            exported=tmp_path/"network.json";downloaded.value.save_as(exported)
            assert json.loads(exported.read_text())["edges"]==g["edges"]
            assert client.get("/api/graph",headers=hdr).json["workflow_id"]==second
            page.get_by_role("button",name="Actions for Experiment B").click()
            with page.expect_download() as downloaded:
                menu.get_by_role("menuitem",name="Export Python").click()
            assert downloaded.value.suggested_filename.endswith(".py")
            script=tmp_path/"workflow.py";downloaded.value.save_as(script)
            assert "def run_workflow(" in script.read_text() and "/api/graph" not in script.read_text()
            a.click();expect(a).to_have_attribute("aria-current","true")
            expect(page.locator(".graph-node")).to_have_count(2)
            expect(drawer).to_be_visible()
            # New workflow button, name and a real unique saved empty graph.
            page.locator("#graph-add-workflow").click();page.locator("#graph-new-name").fill("Fresh canvas")
            page.locator("#graph-new-workflow").click()
            fresh=page.get_by_role("button",name="Open workflow Fresh canvas")
            expect(fresh).to_have_attribute("aria-current","true")
            expect(fresh.locator("svg")).to_contain_text("Empty workflow")
            expect(page.locator(".graph-node")).to_have_count(0)
            fresh_id=fresh.get_attribute("data-workflow-id")
            assert fresh_id not in (first,second)
            # Guard against accidental deletion: dismiss native confirmation.
            decisions=[]
            def reject(dialog):
                decisions.append(dialog.message);dialog.dismiss()
            page.once("dialog",reject)
            page.get_by_role("button",name="Delete workflow Experiment B").click()
            expect(b).to_be_visible()
            assert "Models, checkpoints, training data" in decisions[-1]
            # Create an unsaved draft, then delete a different workflow.
            lib.click();page.locator("#graph-palette-list button[data-core=tns-worker-pool]").click()
            expect(page.locator(".graph-node")).to_have_count(1)
            toggle.click()
            page.once("dialog",lambda d:d.accept())
            page.get_by_role("button",name="Delete workflow Experiment B").click()
            expect(b).to_have_count(0)
            expect(page.locator(".graph-node")).to_have_count(1)
            expect(fresh.locator("[data-workflow-meta]")).to_contain_text("Unsaved draft")
            page.get_by_role("button",name="Actions for Fresh canvas").click()
            with page.expect_download() as downloaded:
                menu.get_by_role("menuitem",name="Export JSON").click()
            draftfile=tmp_path/"draft.json";downloaded.value.save_as(draftfile)
            assert len(json.loads(draftfile.read_text())["nodes"])==1
            assert client.get("/api/graph",headers=hdr).json["node_count"]==0
            # Explicit confirmation of active draft deletion switches to A.
            page.once("dialog",lambda d:(decisions.append(d.message),d.accept()))
            page.get_by_role("button",name="Delete workflow Fresh canvas").click()
            expect(fresh).to_have_count(0)
            expect(a).to_have_attribute("aria-current","true")
            expect(page.locator(".graph-node")).to_have_count(2)
            assert "unsaved draft" in decisions[-1]
            # Last deletion initializes a new empty workflow, never reuses IDs.
            page.once("dialog",lambda d:d.accept())
            page.get_by_role("button",name="Delete workflow Network training").click()
            expect(a).to_have_count(0)
            expect(page.locator(".graph-workflow-tab")).to_have_count(1)
            result=client.get("/api/graph",headers=hdr).json
            assert result["workflow_id"] not in (first,second,fresh_id) and result["node_count"]==0
            # Header import creates another saved workflow instead of replacing.
            with page.expect_file_chooser() as picker:page.get_by_role("button",name="Import workflow JSON").click()
            picker.value.set_files(exported)
            expect(page.get_by_role("button",name="Open workflow Network training")).to_have_attribute("aria-current","true")
            expect(page.locator(".graph-node")).to_have_count(2)
            result=client.get("/api/graph",headers=hdr).json
            assert len(result["workflows"])==2 and result["workflow_id"]!=first
            # Rename a different saved card without switching the active graph;
            # copying a different card creates a new, distinct active graph.
            imported_id=result["workflow_id"]
            blank=next(w for w in result["workflows"] if w["id"]!=imported_id)
            page.once("dialog",lambda d:d.accept("Renamed empty"))
            page.get_by_role("button",name="Actions for "+blank["name"]).click()
            menu.get_by_role("menuitem",name="Rename").click()
            expect(page.get_by_role("button",name="Open workflow Renamed empty")).to_be_visible()
            assert client.get("/api/graph",headers=hdr).json["workflow_id"]==imported_id
            page.once("dialog",lambda d:d.accept("Copied empty"))
            page.get_by_role("button",name="Actions for Renamed empty").click()
            menu.get_by_role("menuitem",name="Save as copy").click()
            expect(page.get_by_role("button",name="Open workflow Copied empty")).to_have_attribute("aria-current","true")
            result=client.get("/api/graph",headers=hdr).json
            assert len(result["workflows"])==3 and result["node_count"]==0 and result["workflow_id"] not in (blank["id"],imported_id)
            page.locator("nav [data-page=settings]").click();expect(toggle).to_be_hidden()
            assert not failures,failures
        finally:browser.close()
