"""Optional actual-browser regression for the workspace drawer UI.

Run with TNS_UI_BROWSER=/path/to/chromium pytest -q tests/test_ui_drawers_browser.py.
Playwright is only a development dependency; the app itself does not need it.
"""
import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BROWSER = os.environ.get("TNS_UI_BROWSER")
pytestmark = pytest.mark.skipif(not BROWSER, reason="Set TNS_UI_BROWSER to a compatible Chromium executable")


def test_drawers_drag_to_workspace_edge_without_overlap():
    playwright = pytest.importorskip("playwright.sync_api")
    with playwright.sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=BROWSER, headless=True,
            args=["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu"],
        )
        try:
            page = browser.new_page(viewport={"width": 1600, "height": 900}, reduced_motion="reduce")
            failures = []
            page.on("pageerror", lambda exc: failures.append(str(exc)))
            page.add_init_script("localStorage.setItem('tn','browser-test-token')")

            def serve(route):
                request_path = route.request.url.split("tns.test", 1)[-1].split("?", 1)[0]
                if request_path == "/":
                    route.fulfill(status=200, content_type="text/html", body=(ROOT / "ui.html").read_bytes())
                elif request_path.startswith("/assets/") and (ROOT / request_path.lstrip("/")).is_file():
                    mime = "text/css" if request_path.endswith(".css") else "application/javascript" if request_path.endswith(".js") else "image/svg+xml"
                    route.fulfill(status=200, content_type=mime, body=(ROOT / request_path.lstrip("/")).read_bytes())
                else:
                    # No training/agent activity. Test the shipped HTML/CSS/JS
                    # independently of network, model and provider readiness.
                    route.fulfill(status=503, content_type="application/json", body=json.dumps({"error": "UI test backend offline"}))

            page.route("http://tns.test/**", serve)
            page.goto("http://tns.test/")
            page.wait_for_function("typeof drawerGeometry==='object' && drawerGeometry!==null")

            def box(selector):
                data = page.locator(selector).bounding_box()
                assert data is not None, selector
                return data

            def assert_near(left, right):
                assert abs(left-right) <= 2, (left,right)

            def open_drawer(kind):
                page.locator(f"#{kind}-toggle").click()
                page.wait_for_function(f"document.getElementById('{kind}-drawer').getAttribute('aria-hidden') === 'false'")

            def close_drawer(kind):
                page.locator(f"#{kind}-close").click()
                page.wait_for_function(f"document.getElementById('{kind}-drawer').getAttribute('aria-hidden') === 'true'")

            def drag(kind, x=None, y=None):
                handle = box(f"#{kind}-resize")
                sx, sy = handle["x"]+handle["width"]/2, handle["y"]+handle["height"]/2
                page.mouse.move(sx,sy)
                page.mouse.down()
                page.mouse.move(sx if x is None else x, sy if y is None else y, steps=12)
                page.mouse.up()

            main = box("main")
            assert page.locator(".workspace-dock").count()==0
            assert_near(main["y"],0)
            expanded=box(".sidebar")
            toggle=page.locator(".brand > #sidebar-toggle")
            assert toggle.count()==1
            assert toggle.inner_text()=="«"
            brand_label, chevrons=box(".brand-label"), box("#sidebar-toggle")
            assert chevrons["x"] >= brand_label["x"]+brand_label["width"]-1
            assert_near(chevrons["y"]+chevrons["height"]/2, brand_label["y"]+brand_label["height"]/2)
            toggle.click()
            assert_near(box(".sidebar")["width"],64)
            assert toggle.inner_text()=="»"
            assert toggle.get_attribute("aria-label")=="Expand navigation"
            logo, chevrons=box(".brand .logo"), box("#sidebar-toggle")
            assert chevrons["x"] >= logo["x"]+logo["width"]-1
            assert chevrons["x"]+chevrons["width"]<=64
            assert_near(logo["y"]+logo["height"]/2, chevrons["y"]+chevrons["height"]/2)
            assert box("main")["width"]>main["width"]+150
            assert page.locator("#agent-toggle").is_visible() and page.locator("#log-toggle").is_visible()
            assert page.locator('nav [data-page=network] .nav-icon').is_visible()
            assert not page.locator('nav [data-page=network] .nav-label').is_visible()
            page.locator("#sidebar-toggle").click()
            assert_near(box(".sidebar")["width"],expanded["width"])
            assert_near(box("main")["width"],main["width"])
            open_drawer("agent")
            drag("agent", x=main["x"])
            agent = box("#agent-drawer")
            assert_near(agent["x"], main["x"])
            assert_near(agent["width"], main["width"])
            assert_near(agent["y"], main["y"])
            assert page.locator("#log-toggle").is_visible()
            # Open log without closing the agent; two adjacent panes, still
            # bounded to the actual workspace, not the sidebar or page dock.
            open_drawer("log")
            agent, log = box("#agent-drawer"), box("#log-drawer")
            assert page.locator("#agent-drawer").get_attribute("aria-hidden") == "false"
            assert_near(agent["x"]+agent["width"], log["x"])
            assert agent["x"] >= main["x"]-2
            assert_near(log["x"]+log["width"], main["x"]+main["width"])
            drag("log", x=main["x"])
            agent, log = box("#agent-drawer"), box("#log-drawer")
            assert agent["width"] >= 278
            assert_near(agent["x"]+agent["width"], log["x"])
            # The compact icon rail remains reachable with both panes open.
            page.locator("#sidebar-toggle").click()
            assert_near(box(".sidebar")["width"],64)
            assert box("#agent-drawer")["x"]>=box("main")["x"]-2
            assert_near(box("#agent-drawer")["x"]+box("#agent-drawer")["width"],box("#log-drawer")["x"])
            page.locator("#sidebar-toggle").click()
            close_drawer("agent")
            assert page.locator("#log-drawer").get_attribute("aria-hidden") == "false"
            drag("log", x=main["x"])
            log = box("#log-drawer")
            assert_near(log["x"], main["x"])
            assert_near(log["width"], main["width"])
            close_drawer("log")
            # Sizes survive closing and are restored on reopening; keyboard
            # resize uses the same sizing rules as pointer movement.
            open_drawer("log")
            assert_near(box("#log-drawer")["width"], main["width"])
            page.locator("#log-resize").focus()
            page.keyboard.press("Home")
            assert_near(box("#log-drawer")["width"], 280)
            page.keyboard.press("End")
            assert_near(box("#log-drawer")["width"], main["width"])
            open_drawer("agent")
            # Narrow view stacks both panes vertically, with a working split.
            page.set_viewport_size({"width": 480, "height": 860})
            page.wait_for_function("document.body.classList.contains('drawers-stacked')")
            agent, log = box("#agent-drawer"), box("#log-drawer")
            assert_near(agent["x"],log["x"])
            assert_near(agent["width"],log["width"])
            assert_near(agent["y"]+agent["height"],log["y"])
            old_height = log["height"]
            drag("log", y=log["y"]-55)
            assert box("#log-drawer")["height"] > old_height+10
            assert_near(box("#agent-drawer")["y"]+box("#agent-drawer")["height"],box("#log-drawer")["y"])
            # Actual focused-panel Escape leaves the other pane open.
            page.locator("#log-close").focus()
            page.keyboard.press("Escape")
            assert page.locator("#log-drawer").get_attribute("aria-hidden") == "true"
            assert page.locator("#agent-drawer").get_attribute("aria-hidden") == "false"
            # Persist an explicit compact preference, then reopen after reload.
            page.locator("#sidebar-toggle").click()
            assert_near(box(".sidebar")["width"],64)
            page.reload()
            page.wait_for_function("document.querySelector('.layout').classList.contains('sidebar-compact')")
            assert_near(box(".sidebar")["width"],64)
            assert page.locator("#agent-toggle").is_visible()
            assert not failures, failures
        finally:
            browser.close()
