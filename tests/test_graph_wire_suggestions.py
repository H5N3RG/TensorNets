"""Actual pointer drags, typed autocomplete, reverse wiring and draft persistence."""
import os
from pathlib import Path
from urllib.parse import urlparse

import pytest

import nodetorch
from test_nodetorch import workspace,edge
from test_network_rework import isolated_net_server
from test_graph_execution import add_native,save_graph


def test_drag_wire_and_contextual_node_completion(workspace,tmp_path):
    browser_path=os.environ.get("TNS_UI_BROWSER")
    if not browser_path:pytest.skip("Set TNS_UI_BROWSER")
    from playwright.sync_api import sync_playwright,expect
    client,hdr=workspace
    client.post("/api/graph",headers=hdr,json={"action":"mode","enabled":True})
    g=nodetorch.empty()
    add_native(g,"source","tns-load-model")
    add_native(g,"consumer","tns-inference")
    add_native(g,"wrong","tns-model")
    d=nodetorch.generate_definition({"id":"relay","code":"def relay(artifact: ModelArtifact) -> ModelArtifact:\n    return artifact"})
    g["library"]=[d]
    g["nodes"] += [nodetorch.instantiate(d,"relay1",500,410),nodetorch.instantiate(d,"relay2",830,410)]
    for nid,x,y in [("source",80,80),("consumer",800,80),("wrong",80,410)]:
        next(n for n in g["nodes"] if n["id"]==nid).update(x=x,y=y)
    g=nodetorch.validate(g)[0]
    save_graph(client,hdr,g)
    root=Path(__file__).resolve().parents[1]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=browser_path,headless=True,args=["--no-sandbox","--disable-dev-shm-usage","--disable-gpu"])
        try:
            page=browser.new_page(viewport={"width":1920,"height":1080},reduced_motion="reduce")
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
            expect(page.locator(".graph-node")).to_have_count(5)
            page.locator("#graph-zoom-out").click()
            assert int(page.locator("#graph-zoom-label").inner_text().rstrip("%"))<100
            menu=page.locator("#graph-wire-menu");preview=page.locator("#graph-wire-preview")
            def port(node,direction,name):
                return page.locator(f'#graph-node-{node} [data-direction={direction}][data-port={name}]')
            def center(locator):
                b=locator.bounding_box();assert b
                return b["x"]+b["width"]/2,b["y"]+b["height"]/2
            def empty():
                b=page.locator("#graph-scroll").bounding_box()
                for fx,fy in [(.74,.24),(.64,.25),(.9,.65),(.75,.8),(.46,.22),(.54,.82),(.9,.18)]:
                    p=(b["x"]+b["width"]*fx,b["y"]+b["height"]*fy)
                    if page.evaluate("([x,y])=>{const e=document.elementFromPoint(x,y);return !!e?.closest('#graph-scroll')&&!e.closest('.graph-node,.graph-edge-hit')}",list(p)):
                        return p
                raise AssertionError("Could not find empty canvas point")
            def begin(src,dst):
                x,y=center(src);page.mouse.move(x,y);page.mouse.down()
                page.mouse.move((x+dst[0])/2,(y+dst[1])/2,steps=6)
                expect(preview).to_have_count(1)
                before=preview.get_attribute("d")
                page.mouse.move(*dst,steps=8)
                assert preview.get_attribute("d")!=before
            def drag(src,dest):
                begin(src,dest);page.mouse.up()
            def close_editor():
                if page.locator("#graph-inspector").is_visible():page.locator("#graph-inspector-close").click()
            # Forward auto-completion includes native and dynamically generated
            # matching types, including both compatible inputs of a merge.
            drop=empty();drag(port("source","out","artifact"),drop)
            expect(menu).to_be_visible();expect(preview).to_have_count(1)
            expect(menu.locator('[data-kind=tns-merge-models]')).to_have_count(2)
            expect(menu.locator('[data-kind=tns-inference]')).to_have_count(1)
            expect(menu.locator('[data-kind=relay][data-port=artifact]')).to_have_count(1)
            expect(menu.locator('[data-kind=tns-model]')).to_have_count(0)
            bounds=page.locator(".graph-editor").bounding_box();box=menu.bounding_box()
            assert bounds["x"]<=box["x"]<=box["x"]+box["width"]<=bounds["x"]+bounds["width"]+1
            assert bounds["y"]<=box["y"]<=box["y"]+box["height"]<=bounds["y"]+bounds["height"]+1
            page.screenshot(path=str(tmp_path/"wire-compatible-menu.png"))
            menu.get_by_role("searchbox").fill("merge")
            expect(menu.locator("#graph-wire-options button")).to_have_count(2)
            menu.locator('[data-kind=tns-merge-models][data-port=a]').click()
            expect(menu).to_be_hidden();expect(preview).to_have_count(0)
            expect(page.locator(".graph-node")).to_have_count(6)
            expect(page.locator(".graph-edge")).to_have_count(1)
            merge=page.locator(".graph-node").filter(has=page.get_by_text("Merge Models (linear)",exact=True))
            merge_id=merge.get_attribute("data-node")
            # Reverse drag from an input, then use the search keyboard.
            drag(port(merge_id,"in","b"),empty())
            expect(menu).to_be_visible()
            expect(menu.locator('[data-kind=tns-load-model]')).to_have_count(1)
            expect(menu.locator('[data-kind=tns-inference]')).to_have_count(0)
            menu.get_by_role("searchbox").fill("load saved")
            menu.get_by_role("searchbox").press("Enter")
            expect(page.locator(".graph-node")).to_have_count(7)
            expect(page.locator(".graph-edge")).to_have_count(2)
            newsource=page.locator(".graph-node").filter(has=page.get_by_text("Load Saved Model",exact=True)).last
            new_id=newsource.get_attribute("data-node")
            # Existing compatible ports connect directly; a reverse drag can
            # rewire an occupied input without creating duplicate input edges.
            page.locator("#graph-zoom-fit").click()
            drag(port("source","out","artifact"),center(port("consumer","in","artifact")))
            expect(menu).to_be_hidden();expect(page.locator(".graph-edge")).to_have_count(3)
            close_editor()
            drag(port("consumer","in","artifact"),center(port(new_id,"out","artifact")))
            expect(page.locator(".graph-edge")).to_have_count(3)
            close_editor()
            # Invalid type and directed cycle never remove old connections.
            drag(port("source","out","artifact"),center(port("wrong","in","tokenizer")))
            expect(menu).to_be_hidden();expect(page.locator("#graph-status")).to_contain_text("Incompatible port types")
            expect(page.locator(".graph-edge")).to_have_count(3)
            drag(port("relay1","out","result"),center(port("relay2","in","artifact")))
            expect(page.locator(".graph-edge")).to_have_count(4);close_editor()
            drag(port("relay2","out","result"),center(port("relay1","in","artifact")))
            expect(page.locator("#graph-status")).to_contain_text("cycle")
            expect(page.locator(".graph-edge")).to_have_count(4)
            # Escape during a live drag and after a blank drop never inserts.
            begin(port("source","out","artifact"),empty())
            page.keyboard.press("Escape");page.mouse.up()
            expect(preview).to_have_count(0);expect(menu).to_be_hidden()
            drag(port("source","out","artifact"),empty())
            expect(menu).to_be_visible();page.keyboard.press("Escape")
            expect(menu).to_be_hidden();expect(preview).to_have_count(0)
            expect(page.locator(".graph-node")).to_have_count(7)
            page.keyboard.press("Control+s")
            expect(page.locator("#graph-status")).to_contain_text("Saved revision")
            saved=client.get("/api/graph",headers=hdr).json["graph"]
            assert len(saved["nodes"])==7 and len(saved["edges"])==4
            links={(e["to"]["node"],e["to"]["port"]):(e["from"]["node"],e["from"]["port"]) for e in saved["edges"]}
            assert links[merge_id,"a"]==("source","artifact")
            assert links[merge_id,"b"]==(new_id,"artifact")
            assert links["consumer","artifact"]==(new_id,"artifact")
            assert links["relay2","artifact"]==("relay1","result")
            assert not failures,failures
        finally:browser.close()
