"""Real graph editor: expandable nodes preserve the shared draft and typed wiring."""
import os
from pathlib import Path
from urllib.parse import urlparse

import pytest
import nodetorch
from test_nodetorch import workspace,edge
from test_network_rework import isolated_net_server
from test_graph_execution import add_native,save_graph


def test_inline_editors_and_persistence(workspace,tmp_path):
    browser_path=os.environ.get("TNS_UI_BROWSER")
    if not browser_path:pytest.skip("Set TNS_UI_BROWSER")
    from playwright.sync_api import sync_playwright,expect
    client,hdr=workspace
    client.post("/api/graph",headers=hdr,json={"action":"mode","enabled":True})
    g=nodetorch.empty()
    definition=nodetorch.generate_definition({"id":"relay","code":"def relay(value: ModelArtifact, count=1) -> ModelArtifact:\n    return value"})
    g["library"]=[definition]
    g["nodes"]=[nodetorch.instantiate(definition,"left",80,80),nodetorch.instantiate(definition,"right",580,80)]
    g["edges"]=[edge("link","left","result","right","value")]
    g=nodetorch.validate(g)[0];save_graph(client,hdr,g)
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
                    route.fulfill(status=r.status_code,content_type=r.content_type,body=r.get_data())
                    r.close()
            page.route("http://tns.test/**",serve);page.goto("http://tns.test/")
            expect(page.locator("#graph-nav")).to_be_visible();page.locator("#graph-nav").click()
            left=page.locator("#graph-node-left");right=page.locator("#graph-node-right")
            inspector=page.locator("#graph-inspector")
            expect(left).to_be_visible()
            # A compact node uses the right-hand editor; an expanded one
            # never duplicates it.
            left.locator(".graph-node-head strong").click()
            expect(inspector).to_be_visible()
            expect(inspector.get_by_label("Label",exact=True)).to_have_value("Relay")
            expect(inspector.get_by_label("Parameters (JSON)")).to_be_visible()
            expect(left.locator(".graph-inline-editor")).to_have_count(0)
            compact=left.bounding_box()
            before=page.locator(".graph-edge").get_attribute("d")
            original=client.get("/api/graph",headers=hdr).json
            left.locator(".graph-node-toggle").click()
            expect(left.locator(".graph-node-toggle")).to_have_attribute("aria-expanded","true")
            expect(left.locator(".graph-inline-editor")).to_be_visible()
            expect(inspector).to_be_hidden()
            assert left.bounding_box()["width"]>compact["width"]
            assert left.bounding_box()["height"]>compact["height"]
            assert page.locator(".graph-edge").get_attribute("d")!=before
            assert client.get("/api/graph",headers=hdr).json["revision"]==original["revision"]
            right.locator(".graph-node-toggle").click()
            expect(page.locator(".graph-inline-editor")).to_have_count(2)
            expect(inspector).to_be_hidden()
            # Native editing and input focus work within both independently.
            label=left.get_by_label("Label",exact=True)
            label.fill("Relay ");label.press_sequentially("Edited")
            expect(label).to_have_value("Relay Edited")
            expect(left.locator(".graph-node-head strong")).to_have_text("Relay Edited")
            expect(label).to_be_focused()
            params=right.get_by_label("Parameters (JSON)")
            params.fill("{bad");expect(params).to_have_attribute("aria-invalid","true")
            right.locator(".graph-node-toggle").click()
            expect(right.locator(".graph-inline-editor")).to_have_count(0)
            expect(inspector).to_be_visible()
            expect(inspector.get_by_label("Parameters (JSON)")).to_have_value("{bad")
            right.locator(".graph-node-toggle").click()
            expect(inspector).to_be_hidden()
            expect(right.get_by_label("Parameters (JSON)")).to_have_value("{bad")
            right.get_by_label("Parameters (JSON)").fill('{"count": 4}')
            expect(right.get_by_label("Parameters (JSON)")).to_have_attribute("aria-invalid","false")
            page.screenshot(path=str(tmp_path/"two-inline-editors.png"))
            # UI collapse state survives page reload, independent of graph revision.
            left.locator(".graph-node-toggle").click()
            expect(left.locator(".graph-inline-editor")).to_have_count(0)
            expect(inspector).to_be_visible()
            expect(inspector.get_by_label("Label",exact=True)).to_have_value("Relay Edited")
            page.keyboard.press("Control+s")
            expect(page.locator("#graph-status")).to_contain_text("Saved revision")
            saved=client.get("/api/graph",headers=hdr).json["graph"]
            assert saved["nodes"][0]["label"]=="Relay Edited"
            assert saved["nodes"][1]["params"]=={"count":4}
            assert saved["edges"]==g["edges"]
            page.reload();expect(page.locator("#graph-nav")).to_be_visible();page.locator("#graph-nav").click()
            expect(left.locator(".graph-inline-editor")).to_have_count(0)
            expect(right.locator(".graph-inline-editor")).to_be_visible()
            expect(right.get_by_label("Parameters (JSON)")).to_have_value('{\n  "count": 4\n}')
            expect(inspector).to_be_hidden()
            assert not failures,failures
        finally:browser.close()


def test_worker_context_inline_fields(workspace,tmp_path,monkeypatch):
    browser=os.environ.get("TNS_UI_BROWSER")
    if not browser:pytest.skip("Set TNS_UI_BROWSER")
    from playwright.sync_api import sync_playwright,expect
    from test_graph_execution import setup_graph
    client,hdr=setup_graph(workspace,tmp_path,monkeypatch)
    g=nodetorch.empty()
    add_native(g,"pool","tns-worker-pool")
    add_native(g,"strategy","tns-distribution")
    add_native(g,"trainer","tns-train")
    g["nodes"][0].update(x=100,y=100)
    g["nodes"][1].update(x=650,y=100)
    g["nodes"][2].update(x=1080,y=100)
    save_graph(client,hdr,g)
    root=Path(__file__).resolve().parents[1]
    with sync_playwright() as pw:
        app=pw.chromium.launch(executable_path=browser,headless=True,args=["--no-sandbox","--disable-dev-shm-usage","--disable-gpu"])
        try:
            page=app.new_page(viewport={"width":1920,"height":1080})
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
            expect(page.locator("#graph-nav")).to_be_visible();page.locator("#graph-nav").click()
            pool=page.locator("#graph-node-pool")
            strategy=page.locator("#graph-node-strategy")
            trainer=page.locator("#graph-node-trainer")
            expect(pool).to_be_visible()
            # Optional execution inputs are represented as a native typed wire.
            expect(trainer.locator("[data-port=execution]")).to_have_class(__import__("re").compile(r"\boptional\b"))
            pool.locator("[data-port=pool]").click();strategy.locator("[data-port=pool]").click()
            strategy.locator("[data-port=execution]").click();trainer.locator("[data-port=execution]").click()
            expect(page.locator(".graph-edge")).to_have_count(2)
            page.keyboard.press("Escape");pool.locator(".graph-node-toggle").click()
            expect(pool.get_by_text("Automatic: use an eligible worker")).to_be_visible()
            choose=pool.get_by_label("Available worker")
            expect(choose.locator("option[value=graph-worker]")).to_have_count(1)
            choose.select_option("graph-worker");pool.get_by_role("button",name="Add worker").click()
            choose.select_option("local");pool.get_by_role("button",name="Add worker").click()
            pool.get_by_role("button",name="Move local up").click()
            pool.get_by_role("button",name="Remove local").click()
            expect(pool.get_by_role("button",name="Remove graph-worker")).to_be_visible()
            strategy.locator(".graph-node-toggle").click()
            select=strategy.get_by_label("strategy",exact=True)
            expect(select).to_have_value("single")
            select.select_option("coordinator");select.select_option("single")
            expect(page.locator("#graph-inspector")).to_be_hidden()
            page.screenshot(path=str(tmp_path/"worker-pool-inline.png"))
            page.keyboard.press("Control+s");expect(page.locator("#graph-status")).to_contain_text("Saved revision")
            saved=client.get("/api/graph",headers=hdr).json["graph"]
            assert saved["nodes"][0]["params"]["workers"]==["graph-worker"]
            assert saved["nodes"][1]["params"]["strategy"]=="single"
            assert len(saved["edges"])==2 and not failures,failures
        finally:app.close()
