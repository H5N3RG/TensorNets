"""Job console: authenticated execution history, live phases and isolated metrics."""
import os
from pathlib import Path
from urllib.parse import urlparse
import time

import pytest

import core
import job_events
import server_state
import server_training
from test_harness_pipeline_wait import isolated  # pytest fixture
from ui_navigation import open_compatibility_tool

ROOT = Path(__file__).resolve().parents[1]
BROWSER = os.environ.get("TNS_UI_BROWSER")


def start(client, headers, **options):
    r = client.post("/api/start", headers=headers, json={"type":"trunk","node":"worker-a","steps":2, **options})
    assert r.status_code == 200, r.get_json()
    return r.get_json()


def poll(client, headers):
    return client.post("/api/poll", headers=headers, json={"name":"worker-a","device":"cpu","protocol":7}).get_json()["job"]


def progress(client, headers, job, loss, step=2):
    return client.post("/api/progress", headers=headers, json={"name":"worker-a","job":"trunk",
        "job_id":job["job_id"],"event_id":job["event_id"],"step":step,"total":2,"loss":loss,"tokens_s":123.4})


def finish(client, headers, job):
    t = job["training"]
    raw = core.pack(core.Trunk(t), kind="trunk",run_id=job["run_id"],training=t)
    assert client.post(job["artifacts"]["upload"],headers={**headers,"X-TNS-Event-Id":job["event_id"]},data=raw).status_code==200
    assert client.post("/api/job-done",headers=headers,json={"name":"worker-a","job_id":job["job_id"],"event_id":job["event_id"]}).status_code==200


def details(client, headers, eid):
    r = client.get("/api/jobs/"+eid,headers=headers)
    assert r.status_code==200, r.get_json()
    return r.get_json()


def test_training_job_lifecycle_and_repeated_run_isolation(isolated):
    client,h=isolated
    queued=start(client,h)
    eid=queued["event_id"]
    assert client.get("/api/jobs",headers=h).get_json()["active"][0]["status"]=="queued"
    assert details(client,h,eid)["loss"]==[]
    job=poll(client,h)
    assert job["event_id"]==eid
    assert progress(client,h,job,4.0,1).status_code==200
    assert progress(client,h,job,3.0).status_code==200
    running=details(client,h,eid)
    assert running["job"]["status"]=="running"
    assert running["job"]["progress"]["step"]==2
    assert running["job"]["progress"]["total"]==2
    assert running["loss"]==[[1,4.0],[2,3.0]]
    assert running["speed"]==[[1,123.4],[2,123.4]]
    # 2/2 training steps is not a completed execution.
    assert "finished_at" not in running["job"]
    server_state.event("worker-a","Checkpoint upload started",category="transfer",code="upload_sent",
                       run_id=job["run_id"],job_id=job["job_id"],details={"bytes_done":50,"bytes_total":100})
    assert details(client,h,eid)["transfer"]["bytes_done"]==50
    finish(client,h,job)
    complete=details(client,h,eid)
    assert complete["job"]["status"]=="completed"
    assert complete["job"]["checkpoint_committed"]
    assert complete["loss"]==running["loss"]
    second=start(client,h,resume=True)
    job2=poll(client,h)
    assert second["run_id"]==queued["run_id"]
    assert second["event_id"]!=eid
    # Delayed old progress must not mutate a resumed job.
    assert progress(client,h,job,999).status_code==200
    assert details(client,h,job2["event_id"])["loss"]==[]
    progress(client,h,job2,2.0)
    assert details(client,h,job2["event_id"])["loss"]==[[2,2.0]]
    assert details(client,h,eid)["loss"]==[[1,4.0],[2,3.0]]
    # UI can omit the unused global curves without breaking other clients.
    state=client.get("/api/state?include_curves=0",headers=h).get_json()
    assert state["curves"]=={}
    assert client.get("/api/state",headers=h).get_json()["curves"]


def test_history_auth_pagination_and_old_result_isolation(isolated, monkeypatch):
    client,h=isolated
    assert client.get("/api/jobs").status_code==403
    assert client.get("/api/jobs/evt-"+"1"*32).status_code==403
    assert client.get("/api/jobs?limit=101",headers=h).status_code==400
    assert client.get("/api/jobs/evt-"+"1"*32,headers=h).status_code==404
    rid,_,_=server_training.ensure_active_run(fresh=True)
    eids=[]
    for i in range(4):
        eid=job_events.begin("merge", run_id=rid, type="merge", dense=True)
        job_events.finish(eid,"completed",merged_loss=float(i))
        eids.append(eid)
    older=job_events.begin("merge",run_id=rid)
    job_events.finish(older,"completed",message="Legacy result")
    p1=client.get("/api/jobs?limit=2",headers=h).get_json()
    p2=client.get("/api/jobs?limit=2&before="+str(p1["next_cursor"]),headers=h).get_json()
    assert set(r["event_id"] for r in p1["finished"]).isdisjoint(r["event_id"] for r in p2["finished"])
    server_state.result.update(merged=123.45)
    assert details(client,h,eids[0])["job"]["merged_loss"]==0.0
    assert "merged_loss" not in details(client,h,older)["job"]


def test_remove_overview_history_filters_before_pagination_and_keeps_receipts(isolated):
    client,h=isolated
    queued=start(client,h)
    job=poll(client,h)
    eid=job["event_id"]
    assert client.delete("/api/jobs/"+eid,headers=h).status_code==409
    assert client.delete("/api/jobs/"+eid).status_code==403
    progress(client,h,job,3.0)
    finish(client,h,job)
    run=server_training.run_dir_for(job["run_id"])
    checkpoint=(run/"trunk.pt").read_bytes()
    log=(run/server_state.LOGS_FILE).read_bytes()
    old=[]
    for i in range(5):
        e=job_events.begin("merge", run_id=job["run_id"])
        job_events.finish(e,"completed")
        old.append(e)
    assert client.delete("/api/jobs/"+old[-1],headers=h).get_json()["removed"]==1
    assert client.get("/api/jobs/"+old[-1],headers=h).status_code==404
    assert job_events.get(old[-1])["status"]=="completed"
    p1=client.get("/api/jobs?limit=2",headers=h).get_json()
    p2=client.get("/api/jobs?limit=2&before="+str(p1["next_cursor"]),headers=h).get_json()
    assert [r["event_id"] for r in p1["finished"]]==list(reversed(old[:-1]))[:2]
    assert [r["event_id"] for r in p2["finished"]]==list(reversed(old[:-1]))[2:]
    pending=job_events.begin("corpus",corpus_id="corpus-"+"0"*16)
    assert client.delete("/api/jobs",headers=h).status_code==400
    assert client.delete("/api/jobs?finished=yes",headers=h).get_json()["removed"]==5
    view=client.get("/api/jobs",headers=h).get_json()
    assert not view["finished"] and [r["event_id"] for r in view["active"]]==[pending]
    assert job_events.get(eid)["status"]=="completed"
    assert (run/"trunk.pt").read_bytes()==checkpoint
    assert (run/server_state.LOGS_FILE).read_bytes()==log
    job_events.finish(pending,"cancelled")
    assert client.get("/api/jobs",headers=h).get_json()["finished"][0]["event_id"]==pending


def test_corpus_resumed_attempt_does_not_inherit_new_status(isolated, monkeypatch):
    import server_corpus
    client,h=isolated
    cid="corpus-"+"0"*16
    old=job_events.begin("corpus",corpus_id=cid,job_id=cid)
    job_events.finish(old,"cancelled",clean_bytes=123)
    new=job_events.begin("corpus",corpus_id=cid,job_id=cid)
    monkeypatch.setattr(server_corpus,"status",lambda *_:{"event_id":new,"phase":"acquiring","clean_bytes":999,"target_bytes":1000,"tasks":[]})
    assert details(client,h,old)["job"]["clean_bytes"]==123
    assert details(client,h,new)["job"]["clean_bytes"]==999
    assert details(client,h,new)["job"]["status"]=="running"


@pytest.mark.skipif(not BROWSER,reason="Set TNS_UI_BROWSER to Chromium")
def test_overview_browser_keeps_selection_during_live_transition(isolated, tmp_path):
    pwmod=pytest.importorskip("playwright.sync_api")
    client,h=isolated
    queued=start(client,h)
    eid=queued["event_id"]
    other=job_events.begin("merge",run_id=queued["run_id"],dense=True,type="merge")
    job_events.finish(other,"completed",merged_loss=2.345,trunk_loss=2.345)
    errors=[]
    with pwmod.sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=BROWSER,headless=True,args=["--no-sandbox","--disable-dev-shm-usage","--disable-gpu"])
        try:
            page=browser.new_page(viewport={"width":1360,"height":920})
            page.on("pageerror",lambda e: errors.append(str(e)))
            page.on("dialog",lambda d:d.accept())
            page.add_init_script("localStorage.setItem('tn','browser-test-token')")
            def serve(route):
                u=urlparse(route.request.url)
                if u.path=="/":return route.fulfill(status=200,content_type="text/html",body=(ROOT/"ui.html").read_bytes())
                if u.path.startswith("/assets/") and (ROOT/u.path.lstrip("/")).is_file():
                    return route.fulfill(status=200,content_type="text/css" if u.path.endswith(".css") else "application/javascript",body=(ROOT/u.path.lstrip("/")).read_bytes())
                if u.path in ("/api/state","/api/jobs") or u.path.startswith("/api/jobs/"):
                    r=client.open(u.path+("?"+u.query if u.query else ""),headers=h,method=route.request.method)
                    return route.fulfill(status=r.status_code,content_type="application/json",body=r.data)
                return route.fulfill(status=503,content_type="application/json",body='{"error":"unrelated endpoint"}')
            page.route("http://tns.test/**",serve)
            page.goto("http://tns.test/")
            open_compatibility_tool(page, "overview")
            row=page.locator(f'[data-job-id="{eid}"]')
            row.wait_for()
            assert "Queued" in row.inner_text()
            assert page.locator("#job-detail-card").is_hidden()
            assert page.locator("#page-overview .card").count()==2
            row.click()
            page.wait_for_function("document.querySelector('#job-detail-content .job-process')!==null")
            assert "Train trunk" in page.locator("#job-detail-title").inner_text()
            assert page.locator("#job-detail-remove").is_hidden()
            job=poll(client,h)
            progress(client,h,job,3.25,1)
            progress(client,h,job,2.75,2)
            page.locator("#job-refresh").click()
            page.wait_for_function("document.querySelector('.job-chart-line')!==null")
            assert "Running" in row.inner_text()
            assert "2.75" in page.locator("#job-detail-content").inner_text()
            assert "Training steps" in page.locator("#job-detail-content").inner_text()
            finish(client,h,job)
            page.locator("#job-refresh").click()
            page.wait_for_function(f"document.querySelector('[data-job-id=\"{eid}\"]').innerText.includes('Completed')")
            assert row.get_attribute("aria-expanded")=="true"
            page.locator(f'[data-job-id="{other}"]').click()
            page.wait_for_function("document.querySelector('#job-detail-content').innerText.includes('2.345')")
            assert page.locator(".job-chart-line").count()==0
            assert "Validation loss" in page.locator("#job-detail-content").inner_text()
            page.set_viewport_size({"width":420,"height":900})
            page.screenshot(path=str(tmp_path/"overview-mobile.png"),full_page=True)
            page.locator("#job-detail-remove").click()
            page.locator(f'[data-job-id="{other}"]').wait_for(state="detached")
            assert page.locator("#job-detail-card").is_hidden()
            assert job_events.get(other)["status"]=="completed"
            page.locator("#job-clear-history").click()
            page.wait_for_function("document.querySelectorAll('#job-list [data-job-id]').length===0")
            assert (server_training.run_dir_for(job["run_id"])/"trunk.pt").is_file()
            assert job_events.get(eid)["status"]=="completed"
            assert not errors,errors
        finally:
            browser.close()
