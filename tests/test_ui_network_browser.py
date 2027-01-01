"""Network workspace role gating, real configuration writes, and responsive layout."""
import os
from pathlib import Path
from urllib.parse import urlparse

import pytest

import server
import server_state
from test_network_rework import isolated_net_server  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
BROWSER = os.environ.get("TNS_UI_BROWSER")


@pytest.mark.skipif(not BROWSER, reason="Set TNS_UI_BROWSER to Chromium")
def test_network_workspace_combined_roles_and_connections(isolated_net_server, monkeypatch, tmp_path):
    import time
    from tensornets.network import server_workers
    _, manager, _, _ = isolated_net_server
    manager._on_inbound_changed = server_workers._sync_radar_peer_worker
    from playwright.sync_api import sync_playwright, expect
    monkeypatch.setattr(server_state, "ROOT", ROOT)
    monkeypatch.setattr(server_state, "RUN", tmp_path / "run")
    server_state.RUN.mkdir()
    monkeypatch.setattr(server_state, "nodes", {"remote-test": {"device": "cpu", "seen": time.time(), "protocol": 9}})
    monkeypatch.setattr(server_state, "active", {})
    monkeypatch.setattr(server_state, "jobs", {})
    monkeypatch.setattr(server_state, "merge_running", False)
    monkeypatch.setattr(server_state, "pipeline", None)
    monkeypatch.setattr(server_state, "active_run_id", None)
    server_state.settings["workers"] = {"remote-test": {"slot": 0, "enabled": False}}
    server_state.settings["setup_completed"] = True
    client = server.app.test_client()
    headers = {"X-Token": server_state.TOKEN}
    writes = []
    errors = []

    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=BROWSER, headless=True,
                                      args=["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu"])
        try:
            page = browser.new_page(viewport={"width": 1560, "height": 950})
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.add_init_script("localStorage.setItem('tn','browser-test-token')")
            def serve(route):
                u = urlparse(route.request.url)
                if u.path == "/":
                    return route.fulfill(status=200, content_type="text/html", body=(ROOT / "ui.html").read_bytes())
                if u.path.startswith("/assets/") and (ROOT / u.path.lstrip("/")).is_file():
                    mime = "text/css" if u.path.endswith(".css") else "application/javascript"
                    return route.fulfill(status=200, content_type=mime, body=(ROOT / u.path.lstrip("/")).read_bytes())
                payload = route.request.post_data_json if route.request.method == "POST" else None
                if route.request.method == "POST":
                    writes.append((u.path, payload))
                # Don't make a real outbound connection in the UI test. All
                # role/worker/firewall/federation reads and writes use Flask.
                if u.path == "/api/radar/connect":
                    return route.fulfill(status=200, content_type="application/json",
                                         body='{"link":{"status":"pending"}}')
                r = client.open(u.path + ("?" + u.query if u.query else ""),
                                method=route.request.method, headers=headers, json=payload)
                return route.fulfill(status=r.status_code, content_type="application/json", body=r.data)
            page.route("http://tns.test/**", serve)
            page.goto("http://tns.test/")
            page.locator("nav [data-page=network]").click()
            expect(page.locator("#role-worker")).to_be_checked()
            expect(page.locator("#role-coordinator")).to_be_checked()
            expect(page.locator("#network-worker-roster")).to_be_visible()
            expect(page.locator("#network-broker-fields")).to_be_hidden()
            expect(page.locator("#fed-broker-card")).to_be_hidden()
            assert {"graph","network","data","settings"} <= set(page.locator("nav [data-page]:visible").evaluate_all("els=>els.map(e=>e.dataset.page)"))
            assert page.locator("nav [data-page=instance],nav [data-page=workers],#page-workers,#page-instance").count() == 0
            assert page.locator("#page-network .net-split > .card").count() == 2

            # Independent role switches update the draft, not the live registry.
            page.locator("#role-broker").check()
            expect(page.locator("#network-worker-fields")).to_be_visible()
            expect(page.locator("#network-coordinator-fields")).to_be_visible()
            expect(page.locator("#network-broker-fields")).to_be_visible()
            expect(page.locator("#fed-broker-card")).to_be_hidden()
            page.locator("#roles-form button[type=submit]").click()
            expect(page.locator("#role-message")).to_have_text("Applied")
            expect(page.locator("#fed-broker-card")).to_be_visible()
            assert all(server_state.settings["roles"][k] for k in ("worker", "coordinator", "broker"))
            # Worker settings still write through their original API.
            row = page.locator('[data-name="remote-test"]')
            expect(row).to_be_visible()
            row.locator("input").check()
            row.get_by_role("button", name="Save").click()
            page.wait_for_function("document.querySelector('[data-name=remote-test]').innerText.includes('Enabled')")
            assert server_state.settings["workers"]["remote-test"]["enabled"] is True

            # Approval and compute authorization remain distinct, and a
            # Radar-approved worker gets one roster entry with credential actions.
            knock = client.post("/api/radar/knock", json={
                "instance_id":"tns-uiworker123", "name":"new-peer",
                "address":"http://192.168.8.170:8700",
                "roles":{"worker":True}, "requested_role":"worker",
                "capabilities":{"backend":"cpu","ram_gb":16}},
                environ_base={"REMOTE_ADDR":"192.168.8.170"})
            assert knock.status_code == 202
            pending=page.locator('#radar-pending-list [data-peer-id="tns-uiworker123"][data-radar-act="approve"]')
            expect(pending).to_be_visible(timeout=10000)
            pending.click()
            peer_row=page.locator('[data-name="new-peer"]')
            expect(peer_row).to_be_visible(timeout=10000)
            page.locator("#network-approved > summary").click()
            expect(page.locator("#radar-approved-list")).not_to_contain_text("new-peer")
            expect(peer_row.get_by_role("button", name="Revoke")).to_be_visible()
            peer_row.get_by_role("button", name="Revoke").click()
            expect(peer_row).to_have_count(0, timeout=10000)
            page.locator("#network-approved > summary").click()

            # Unified connect form retains explicit target roles.
            for role in ("coordinator", "broker", "auto"):
                page.locator("#node-connect-role").select_option(role)
                page.locator("#node-connect-target").fill("192.168.8.165:8700")
                with page.expect_response(lambda r: "/api/radar/connect" in r.url):
                    page.locator("#node-connect-form button").click()
                expect(page.locator("#node-connect-msg")).to_contain_text("awaiting approval")
                assert next(p for path,p in reversed(writes) if path=="/api/radar/connect") == {
                    "address":"192.168.8.165:8700","role":role}
            # Narrow view stacks instead of overflowing the workspace.
            desktop = page.locator(".net-split > .card").all()
            assert abs(desktop[0].bounding_box()["y"] - desktop[1].bounding_box()["y"]) < 5
            page.screenshot(path=str(tmp_path / "network-desktop.png"), full_page=True)
            page.set_viewport_size({"width":420,"height":920})
            assert page.locator(".net-split > .card").nth(1).bounding_box()["y"] > page.locator(".net-split > .card").nth(0).bounding_box()["y"]
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 2")
            page.screenshot(path=str(tmp_path / "network-mobile.png"), full_page=True)
            page.set_viewport_size({"width":1560,"height":950})
            # A worker-only draft is forced to a remote Coordinator, safely.
            page.locator("#role-coordinator").uncheck()
            page.locator("#role-broker").uncheck()
            expect(page.locator("#role-target")).to_have_value("remote")
            expect(page.locator("#network-coordinator-fields")).to_be_hidden()
            expect(page.locator("#network-worker-roster")).to_be_visible()
            page.locator("#roles-form button[type=submit]").click()
            expect(page.locator("#network-worker-roster")).to_be_hidden()
            assert server_state.settings["roles"]["worker_target"]=="remote"
            expect(page.locator("#fed-settings-details")).to_be_hidden()
            expect(page.locator("#remote-status")).to_be_visible()
            # Broker-only survives reload and always lands in Network.
            page.locator("#role-worker").uncheck()
            page.locator("#role-broker").check()
            page.locator("#roles-form button[type=submit]").click()
            expect(page.locator("#fed-broker-card")).to_be_visible()
            page.reload()
            expect(page.locator("#page-network")).to_be_visible()
            expect(page.locator("#network-worker-fields")).to_be_hidden()
            expect(page.locator("#network-broker-fields")).to_be_visible()
            expect(page.locator("#network-worker-roster")).to_be_hidden()
            # Advanced settings and both drawers remain reachable.
            page.locator("#network-advanced summary").click()
            page.locator("#open-firewall-btn").click()
            expect(page.locator("#dialog-firewall")).to_be_visible()
            page.locator('[data-close-dialog="dialog-firewall"]').click()
            page.locator("#open-address-btn").click()
            expect(page.locator("#dialog-address")).to_be_visible()
            page.locator('[data-close-dialog="dialog-address"]').click()
            assert not errors, errors
        finally:
            browser.close()
