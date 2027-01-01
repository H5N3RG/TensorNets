"""One Settings workspace with actual provider and harness APIs."""
import os
from pathlib import Path
from urllib.parse import urlparse
import pytest

from test_nodetorch import workspace
from test_network_rework import isolated_net_server


def test_settings_monolithic_workspace(workspace,tmp_path):
    browser=os.environ.get("TNS_UI_BROWSER")
    if not browser:pytest.skip("Set TNS_UI_BROWSER")
    from playwright.sync_api import sync_playwright,expect
    client,hdr=workspace
    root=Path(__file__).resolve().parents[1]
    with sync_playwright() as pw:
        b=pw.chromium.launch(executable_path=browser,headless=True,args=["--no-sandbox","--disable-dev-shm-usage","--disable-gpu"])
        try:
            page=b.new_page(viewport={"width":1600,"height":920})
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
            page.locator("nav [data-page=settings]").click()
            settings=page.locator("#page-settings")
            expect(settings.locator(".settings-workspace")).to_be_visible()
            assert settings.locator(".card,.card-grid,.collapsible-card").count()==0
            expect(settings.locator("[data-settings-panel=providers]")).to_be_visible()
            expect(settings.locator("[data-settings-panel=harness]")).to_be_hidden()
            page.locator("#ap-name").fill("local-test")
            page.locator("#ap-base-url").fill("http://127.0.0.1:29999/v1")
            page.locator("#ap-model").fill("test-model")
            page.locator("#agent-provider-form").get_by_role("button",name="Save provider").click()
            expect(page.locator("#agent-provider-list")).to_contain_text("local-test")
            assert any(p["name"]=="local-test" and p["model"]=="test-model" for p in client.get("/api/agent/config",headers=hdr).json["providers"])
            page.locator("[data-p-edit=local-test]").click()
            expect(page.locator("#provider-editor-title")).to_contain_text("local-test")
            page.locator("#ap-model").fill("updated-model")
            page.locator("[data-settings-view=harness]").click()
            expect(page.locator("#agent-config-form")).to_be_visible()
            expect(page.locator("#agent-provider-form")).to_be_hidden()
            expect(page.locator("#agent-tools-grid [data-tool-name]").first).to_be_visible()
            page.locator("#ac-max-steps").fill("12")
            page.locator("#agent-config-form").get_by_role("button",name="Save agent settings").click()
            expect(page.locator("#ac-msg")).to_contain_text("Saved")
            assert client.get("/api/agent/config",headers=hdr).json["agent"]["max_steps"]==12
            page.locator("[data-settings-view=providers]").click()
            expect(page.locator("#ap-model")).to_have_value("updated-model")
            page.locator("#agent-provider-form").get_by_role("button",name="Save provider").click()
            expect(page.locator("#agent-provider-list")).to_contain_text("updated-model")
            page.locator("[data-settings-view=mcp]").click()
            expect(page.locator("#agent-mcp-snippet")).to_contain_text("<your-coordinator-token>")
            assert "isolated-graph-admin" not in page.locator("#agent-mcp-snippet").inner_text()
            page.locator("[data-settings-view=workspace]").click()
            expect(page.locator("#workspace-tools-card [data-page=overview]")).to_be_visible()
            expect(page.locator("#classic-training-tools [data-page=training]")).to_be_hidden()
            page.locator("#classic-training-tools summary").click()
            expect(page.locator("#classic-training-tools [data-page=training]")).to_be_visible()
            page.locator("#workspace-tools-card [data-page=overview]").click()
            expect(page.locator("#page-overview")).to_be_visible()
            page.locator("#legacy-page-notice [data-page=settings]").click()
            expect(page.locator("[data-settings-panel=workspace]")).to_be_visible()
            page.locator("[data-settings-view=providers]").click()
            page.screenshot(path=str(tmp_path/"settings-workspace-desktop.png"))
            page.set_viewport_size({"width":600,"height":850})
            panels=page.locator("[data-settings-panel=providers] > .dataset-pane")
            first,second=[p.bounding_box() for p in panels.all()]
            assert second["y"]>=first["y"]+first["height"]-2
            assert not errors,errors
            page.screenshot(path=str(tmp_path/"settings-workspace.png"),full_page=True)
        finally:b.close()
