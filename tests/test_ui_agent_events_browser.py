"""Optional actual-browser checks for event-waiting agent sessions.

The browser uses the shipped UI and a deterministic API stub; provider/socket
and job event behavior are covered by the backend integration tests.
"""
import json
import os
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BROWSER = os.environ.get("TNS_UI_BROWSER")
pytestmark = pytest.mark.skipif(not BROWSER, reason="Set TNS_UI_BROWSER to a compatible Chromium executable")


def test_waiting_agent_wakes_in_drawer_and_can_be_stopped():
    playwright = pytest.importorskip("playwright.sync_api")
    import config
    sid = "ag-browser-events"
    cfg = config.default_agent()
    provider = {"name":"mock","type":"openai_compatible","auth_mode":"none","enabled":True,
                "base_url":"http://localhost:9000/v1","model":"test","auth":{}}
    session = {"id":sid,"title":"Training","created_at":time.time(),"updated_at":time.time(),
               "provider":"mock","autonomy_mode":"ask","status":"waiting_for_jobs","error":None,
               "messages":[{"role":"user","content":"Train and report on completion","tool_calls":[]},
                           {"role":"assistant","content":"","tool_calls":[
                               {"id":"tc-1","name":"tns","args":{"command":"tns status"},"mode":"read","status":"done","duration_ms":9,"result":{"ok":True}},
                               {"id":"tc-2","name":"tns","args":{"command":"tns workflow status"},"mode":"read","status":"done","duration_ms":7,"result":{"ready":True}}]}],
               "pending_approval":None,
               "job_wake":{"enabled":True,"suspended":False,"auto_turns":0,
                            "pending":[{"event_id":"training-42","kind":"training","job_id":"j-42","run_id":"run-42",
                                        "node":"Mintference","type":"trunk","slot":0,"status":"pending"}]}}
    requests = []
    with playwright.sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=BROWSER,headless=True,
                                     args=["--no-sandbox","--disable-dev-shm-usage","--disable-gpu"])
        try:
            page=browser.new_page(viewport={"width":1500,"height":920},reduced_motion="reduce")
            failures=[]
            page.on("pageerror",lambda exc:failures.append(str(exc)))
            page.add_init_script("localStorage.setItem('tn','browser-test-token')")
            def json_reply(route,data,status=200):
                route.fulfill(status=status,content_type="application/json",body=json.dumps(data))
            def serve(route):
                path=route.request.url.split("tns.test",1)[-1].split("?",1)[0]
                method=route.request.method
                if path=="/":
                    return route.fulfill(status=200,content_type="text/html",body=(ROOT/"ui.html").read_bytes())
                if path.startswith("/assets/") and (ROOT/path.lstrip("/")).is_file():
                    mime="text/css" if path.endswith(".css") else "application/javascript" if path.endswith(".js") else "image/svg+xml"
                    return route.fulfill(status=200,content_type=mime,body=(ROOT/path.lstrip("/")).read_bytes())
                if path=="/api/agent/config":
                    return json_reply(route,{"agent":cfg,"providers":[provider],"mcp_command":{"command":"python","args":["mcp_server.py"]}})
                if path=="/api/agent/tools":
                    return json_reply(route,{"tools":[]})
                if path=="/api/agent/sessions":
                    return json_reply(route,{"sessions":[{**session,"message_count":len(session["messages"])}]})
                if path=="/api/agent/sessions/"+sid:
                    return json_reply(route,{"session":session})
                if path.startswith("/api/agent/sessions/"+sid+"/"):
                    requests.append((path,method,route.request.post_data_json))
                    if path.endswith("/stop"):
                        session.update(status="stopped",updated_at=time.time())
                        session["job_wake"]["suspended"]=True
                    elif path.endswith("/job-wake"):
                        session["job_wake"]["enabled"]=bool(route.request.post_data_json["enabled"])
                        session["updated_at"]=time.time()
                    elif path.endswith("/message"):
                        session.update(status="waiting_for_jobs",updated_at=time.time())
                        session["job_wake"]["suspended"]=False
                    return json_reply(route,{"session":session})
                return json_reply(route,{"error":"unrelated UI endpoint offline"},503)
            page.route("http://tns.test/**",serve)
            page.goto("http://tns.test/")
            page.locator("#agent-toggle").click()
            page.wait_for_function("document.getElementById('agent-turn-state').textContent.toLowerCase().includes('wait')")
            assert page.locator("#agent-stop").is_visible()
            # Only the count is exposed until the operator explicitly expands.
            trajectory=page.locator("details.tool-trajectory")
            summary=trajectory.locator(":scope > summary")
            assert summary.inner_text()=="2 Tool calls"
            assert not trajectory.locator(".tool-card").first.is_visible()
            assert not trajectory.evaluate("el => el.open")
            summary.click()
            assert trajectory.locator(".tool-card").count()==2
            assert trajectory.locator(".tool-card").first.is_visible()
            trajectory.locator(".tool-card summary").first.click()
            assert trajectory.locator(".tool-card-body").first.is_visible()
            # Live polling must keep the group and detailed result open, while
            # updating the count when another actual call arrives.
            session["messages"][-1]["tool_calls"].append(
                {"id":"tc-3","name":"tns","args":{"command":"tns metrics"},"mode":"read","status":"running"})
            session["updated_at"]=time.time()
            page.wait_for_function("document.querySelector('.tool-trajectory > summary').textContent === '3 Tool calls'")
            assert trajectory.locator(".tool-card").first.is_visible()
            assert trajectory.locator(".tool-card-body").first.is_visible()
            summary.click()
            assert not trajectory.locator(".tool-card").first.is_visible()
            session["messages"][-1]["tool_calls"][-1].update(status="done",result={"ok":True})
            session["updated_at"]=time.time()
            page.wait_for_function("document.querySelectorAll('.tool-trajectory .badge.done').length === 3")
            assert not trajectory.locator(".tool-card").first.is_visible()
            # No manual refresh/new prompt: a terminal status and assistant reply
            # arrive via the session polling already started in waiting state.
            session.update(status="idle",updated_at=time.time())
            session["job_wake"]["pending"]=[]
            session["messages"].append({"role":"assistant","content":"Checkpoint verified. Training completed.","tool_calls":[]})
            page.get_by_text("Checkpoint verified. Training completed.",exact=True).wait_for(timeout=15000)
            # Sending again creates a fresh wait. Stop must disable automatic
            # continuation, not leave the operator blocked in an active turn.
            page.locator("#agent-input").fill("Wait for the next job.")
            page.locator("#agent-send").click()
            page.wait_for_function("document.getElementById('agent-turn-state').textContent.toLowerCase().includes('wait')")
            page.locator("#agent-stop").click()
            page.wait_for_function("document.getElementById('agent-turn-state').textContent.toLowerCase().includes('stop')")
            assert any(path.endswith("/stop") and method=="POST" for path,method,_ in requests)
            assert page.locator("#agent-send").is_visible()
            wake=page.locator("#agent-job-wake")
            assert wake.is_checked()
            wake.uncheck()
            page.wait_for_function("document.getElementById('agent-job-wake').checked === false")
            # Toggle is persisted by the API rather than a local-only UI preference.
            page.wait_for_timeout(200)
            assert any(path.endswith("/job-wake") and body=={"enabled":False} for path,method,body in requests)
            wake.check()
            page.wait_for_timeout(200)
            assert any(path.endswith("/job-wake") and body=={"enabled":True} for path,method,body in requests)
            assert not failures,failures
        finally:
            browser.close()
