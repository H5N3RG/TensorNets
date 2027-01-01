"""Real browser exercise of a saved-model graph, inference and portable download."""
import os
import zipfile
from pathlib import Path
from urllib.parse import urlparse

import pytest

from test_graph_execution import setup_graph, publish_small_model, add_native, save_graph
from test_nodetorch import workspace,edge
from test_network_rework import isolated_net_server
import nodetorch
import server_state as state


def test_graph_playground_and_download_without_training(workspace,tmp_path,monkeypatch):
    browser_path=os.environ.get("TNS_UI_BROWSER")
    if not browser_path:pytest.skip("Set TNS_UI_BROWSER")
    from playwright.sync_api import sync_playwright,expect
    client,hdr=setup_graph(workspace,tmp_path,monkeypatch)
    ref=publish_small_model()
    state.nodes.clear();state.settings["workers"]={}
    g=nodetorch.empty()
    add_native(g,"source","tns-load-model",{"model_ref":ref})
    add_native(g,"infer","tns-inference",{"prompt":"The sun","max_tokens":3,"temperature":0.0})
    add_native(g,"download","tns-download-model")
    g["nodes"][0].update(x=80,y=80)
    g["nodes"][1].update(x=400,y=80)
    g["nodes"][2].update(x=400,y=360)
    g["edges"]=[edge("a","source","artifact","infer","artifact"),edge("b","source","artifact","download","artifact")]
    save_graph(client,hdr,g)
    root=Path(__file__).resolve().parents[1]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=browser_path,headless=True,args=["--no-sandbox","--disable-dev-shm-usage","--disable-gpu"])
        try:
            page=browser.new_page(viewport={"width":1600,"height":960},accept_downloads=True)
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
                    r=c.open(u.path+("?"+u.query if u.query else ""),method=route.request.method,headers=hdr,json=payload)
                    route.fulfill(status=r.status_code,content_type=r.content_type,body=r.get_data())
                    r.close()
            page.route("http://tns.test/**",serve);page.goto("http://tns.test/")
            expect(page.locator("#graph-nav")).to_be_visible();page.locator("#graph-nav").click()
            expect(page.locator(".graph-node.core")).to_have_count(3)
            page.locator("#graph-run").click()
            expect(page.locator("#graph-status")).to_contain_text("completed",timeout=15000)
            expect(page.locator("#graph-node-infer .graph-playground-result")).to_be_visible()
            page.locator("#graph-node-infer .graph-node-toggle").click()
            expect(page.locator("#graph-inspector")).to_be_hidden()
            expect(page.get_by_text("Saved artifact: "+ref)).to_be_visible()
            page.get_by_label("Try another prompt").fill("A bird flies")
            page.get_by_role("button",name="Generate from saved model").click()
            expect(page.locator("#graph-node-infer .graph-inline-editor .graph-playground-result")).not_to_have_text("Generating…",timeout=10000)
            page.locator("#graph-node-infer .graph-node-toggle").click()
            page.keyboard.press("Escape")
            page.locator("#graph-zoom-fit").click()
            download=page.get_by_role("button",name="Download model ZIP")
            expect(download).to_be_visible()
            with page.expect_download(timeout=15000) as event:download.click()
            path=tmp_path/"received.zip";event.value.save_as(path)
            with zipfile.ZipFile(path) as z:
                assert z.read("merged.safetensors")== (state.RUN/ref.split(":")[0]/"merged.safetensors").read_bytes()
            assert not state.jobs and not errors,errors
            page.screenshot(path=str(tmp_path/"graph-artifact-playground.png"))
        finally:browser.close()
