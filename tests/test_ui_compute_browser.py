"""Verify the panel distinguishes selected compute, usable backends and audit."""
import os
from pathlib import Path
from urllib.parse import urlparse

import pytest
import server_state
import hardware
import core
from test_harness_pipeline_wait import isolated  # pytest fixture

ROOT = Path(__file__).resolve().parents[1]
BROWSER = os.environ.get("TNS_UI_BROWSER")


@pytest.mark.skipif(not BROWSER, reason="Set TNS_UI_BROWSER to Chromium")
def test_compute_panel_reports_vulkan_not_cpu_wheel(isolated, monkeypatch):
    client, headers = isolated
    caps = {"backend": "vulkan", "device": "vulkan:0", "device_preference": "auto",
            "device_name": "Radeon 780M", "torch_version": "2.16.0+cpu",
            "available_backends": ["vulkan", "cpu"], "precision_supported": ["fp32"]}
    monkeypatch.setattr(server_state, "coordinator_capabilities", caps)
    monkeypatch.setattr(core, "collect_capabilities", lambda *a, **kw: dict(caps))
    monkeypatch.setitem(server_state.settings, "setup_completed", True)
    report = {"recommendation": {"backend": "vulkan", "vulkan_available": True},
              "gpus": {"intel_vulkan": {"vulkan_training_candidate": True,
                        "vulkan_details": [{"name": "Radeon 780M", "training_candidate": True,
                                            "api_version": "1.3"}]}}}
    monkeypatch.setattr(hardware, "audit_hardware", lambda **kw: dict(report))
    response = client.post("/api/poll", headers=headers, json={"name":"worker-a", "device":"vulkan:0",
                           "protocol":7, "capabilities":caps})
    assert response.status_code == 200
    pwmod = pytest.importorskip("playwright.sync_api")
    with pwmod.sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=BROWSER, headless=True,
                                      args=["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu"])
        try:
            page = browser.new_page(viewport={"width":1360,"height":920})
            page.add_init_script("localStorage.setItem('tn','browser-test-token')")
            def serve(route):
                u = urlparse(route.request.url)
                if u.path == "/":
                    return route.fulfill(status=200, content_type="text/html", body=(ROOT/"ui.html").read_bytes())
                if u.path.startswith("/assets/") and (ROOT/u.path.lstrip("/")).is_file():
                    return route.fulfill(status=200, content_type="text/css" if u.path.endswith(".css") else "application/javascript",
                                         body=(ROOT/u.path.lstrip("/")).read_bytes())
                if route.request.method == "GET" and u.path in ("/api/state","/api/roles","/api/hardware/audit","/api/jobs"):
                    r = client.get(u.path+("?"+u.query if u.query else ""), headers=headers)
                    return route.fulfill(status=r.status_code, content_type="application/json", body=r.data)
                return route.fulfill(status=503, content_type="application/json", body='{"error":"unrelated endpoint"}')
            page.route("http://tns.test/**", serve)
            page.goto("http://tns.test/")
            page.locator('nav [data-page="network"]').click()
            page.wait_for_function("document.querySelector('#coordinator-hardware').textContent.includes('VULKAN (vulkan:0)')")
            assert "Usable: VULKAN, CPU" in page.locator("#coordinator-hardware").inner_text()
            page.locator("#hardware-audit-card summary").click()
            page.locator("#hw-audit-refresh").click()
            page.wait_for_function("document.querySelector('#hw-audit-grid').innerText.includes('Physical GPU detected')")
            assert "Radeon 780M" in page.locator("#hw-audit-grid").inner_text()
            row = page.locator('[data-name="worker-a"]')
            row.wait_for()
            assert row.locator(".hw-backend").inner_text() == "VULKAN"
            assert "Usable: VULKAN, CPU" in row.inner_text()
        finally:
            browser.close()
