"""Graph-only sidebar subnavigation and real left drawer geometry."""
import os
from pathlib import Path
from urllib.parse import urlparse

import pytest
import nodetorch
from test_nodetorch import workspace
from test_network_rework import isolated_net_server
from test_graph_execution import save_graph


def test_graph_library_drawer_navigation_and_geometry(workspace,tmp_path):
    browser_path=os.environ.get("TNS_UI_BROWSER")
    if not browser_path:pytest.skip("Set TNS_UI_BROWSER")
    from playwright.sync_api import sync_playwright,expect
    client,hdr=workspace
    client.post("/api/graph",headers=hdr,json={"action":"mode","enabled":True})
    save_graph(client,hdr,nodetorch.empty())
    root=Path(__file__).resolve().parents[1]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=browser_path,headless=True,args=["--no-sandbox","--disable-dev-shm-usage","--disable-gpu"])
        try:
            page=browser.new_page(viewport={"width":2100,"height":1080})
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
                    route.fulfill(status=r.status_code,content_type=r.content_type,body=r.get_data())
                    r.close()
            page.route("http://tns.test/**",serve);page.goto("http://tns.test/")
            graph=page.locator("#graph-nav")
            toggle=page.locator("#graph-library-toggle")
            drawer=page.locator("#graph-palette")
            canvas=page.locator(".graph-canvas")
            def box(x):
                b=page.locator(x).bounding_box();assert b is not None,x;return b
            def near(a,b):assert abs(a-b)<3,(a,b)
            expect(graph).to_be_visible()
            expect(toggle).to_be_hidden()
            assert page.locator("#graph-plus").count()==0
            graph.click();expect(toggle).to_be_visible()
            assert toggle.evaluate("e=>e.previousElementSibling.id")=="graph-nav"
            assert box("#graph-library-toggle")["height"]<box("#graph-nav")["height"]
            assert box("#graph-library-toggle")["x"]>box("#graph-nav")["x"]
            expect(drawer).to_be_hidden()
            toggle.click()
            expect(toggle).to_have_attribute("aria-expanded","true")
            expect(drawer).to_have_attribute("aria-hidden","false")
            expect(page.locator("#graph-search")).to_be_focused()
            # Wait for the actual slide. It must start from the left boundary,
            # and reserve only its own width in the available graph workspace.
            page.wait_for_function("getComputedStyle(document.getElementById('graph-palette')).transform==='matrix(1, 0, 0, 1, 0, 0)'")
            page.wait_for_function("Math.abs(document.querySelector('.graph-canvas').getBoundingClientRect().left-document.getElementById('graph-palette').getBoundingClientRect().right)<2")
            left=box(".sidebar");d=box("#graph-palette");c=box(".graph-canvas")
            near(d["x"],left["x"]+left["width"]);near(c["x"],d["x"]+d["width"]);near(d["y"],c["y"]);near(d["height"],c["height"])
            expect(page.locator("#graph-run")).to_be_visible()
            assert float(drawer.evaluate("e=>parseFloat(getComputedStyle(e).transitionDuration)"))>0
            page.screenshot(path=str(tmp_path/"library-left-drawer.png"))
            # The compact sidebar is still a narrow rail; library follows its edge.
            page.locator("#sidebar-toggle").click()
            near(box(".sidebar")["width"],64)
            near(box("#graph-palette")["x"],64)
            expect(toggle).to_be_visible()
            assert box("#graph-library-toggle")["height"]<box("#graph-nav")["height"]
            # Independently toggle two right-side workbench drawers.
            page.locator("#agent-toggle").click()
            page.locator("#log-toggle").click()
            expect(page.locator("#agent-drawer")).to_have_attribute("aria-hidden","false")
            expect(page.locator("#log-drawer")).to_have_attribute("aria-hidden","false")
            expect(drawer).to_have_attribute("aria-hidden","false")
            page.wait_for_function("document.getElementById('graph-palette').getBoundingClientRect().right <= document.getElementById('agent-drawer').getBoundingClientRect().left+2")
            assert box("#graph-palette")["x"]+box("#graph-palette")["width"]<=box("#agent-drawer")["x"]+2
            page.locator("#graph-palette-close").click()
            expect(toggle).to_have_attribute("aria-expanded","false")
            expect(drawer).to_be_hidden()
            expect(page.locator("#agent-drawer")).to_have_attribute("aria-hidden","false")
            expect(page.locator("#log-drawer")).to_have_attribute("aria-hidden","false")
            page.locator("#agent-close").click();page.locator("#log-close").click()
            toggle.click();expect(drawer).to_be_visible()
            page.locator("#graph-search").press("Escape")
            expect(drawer).to_be_hidden();expect(toggle).to_be_focused()
            toggle.click()
            page.locator("nav [data-page=settings]").click()
            expect(toggle).to_be_hidden();expect(drawer).to_have_attribute("aria-hidden","true")
            graph.click();expect(toggle).to_be_visible();expect(drawer).to_be_hidden()
            # Narrow graph uses overlay instead of shrinking the canvas to zero.
            page.set_viewport_size({"width":550,"height":830})
            toggle.click();expect(drawer).to_be_visible()
            page.wait_for_function("getComputedStyle(document.getElementById('graph-palette')).transform==='matrix(1, 0, 0, 1, 0, 0)'")
            near(box(".graph-canvas")["x"],box(".sidebar")["width"])
            assert box(".graph-canvas")["width"]>400
            page.locator("#graph-search").fill("Worker Pool")
            expect(page.locator("#graph-palette-list button[data-core=tns-worker-pool]")).to_be_visible()
            page.locator("#graph-palette-list button[data-core=tns-worker-pool]").click()
            expect(drawer).to_be_hidden()
            expect(page.locator(".graph-node.core")).to_have_count(1)
            # Dragging a port must keep the left drawer in place and position
            # the autocomplete overlay relative to the remaining canvas.
            page.set_viewport_size({"width":2100,"height":1080})
            toggle.click()
            page.wait_for_function("Math.abs(document.querySelector('.graph-canvas').getBoundingClientRect().left-document.getElementById('graph-palette').getBoundingClientRect().right)<2")
            page.locator("#graph-zoom-fit").click()
            port=box(".graph-node [data-port=pool][data-direction=out]")
            c=box(".graph-canvas")
            dest=(c["x"]+c["width"]*.8,c["y"]+c["height"]*.2)
            page.mouse.move(port["x"]+port["width"]/2,port["y"]+port["height"]/2)
            page.mouse.down();page.mouse.move(*dest,steps=12);page.mouse.up()
            menu=page.locator("#graph-wire-menu")
            expect(menu).to_be_visible()
            expect(drawer).to_have_attribute("aria-hidden","false")
            assert box("#graph-wire-menu")["x"]>=c["x"]-1
            menu.locator("button[data-kind=tns-distribution]").click()
            expect(page.locator(".graph-edge")).to_have_count(1)
            expect(drawer).to_have_attribute("aria-hidden","false")
            assert not failures,failures
        finally:browser.close()
