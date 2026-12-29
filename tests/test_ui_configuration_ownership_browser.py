"""One owner per data/training control, through the real coordinator API."""
import copy
import json
import os
from pathlib import Path
import time

import pytest

ROOT = Path(__file__).resolve().parents[1]
BROWSER = os.environ.get("TNS_UI_BROWSER")


@pytest.mark.skipif(not BROWSER, reason="Set TNS_UI_BROWSER to a compatible Chromium executable")
def test_data_patch_and_single_run_controls(tmp_path, monkeypatch):
    playwright = pytest.importorskip("playwright.sync_api")
    import config
    import server
    import server_state

    state_dir = tmp_path / ".tensornets"
    state_dir.mkdir()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    for key, value in {
        "ROOT": tmp_path, "STATE": state_dir, "CONFIG": state_dir / "config.json",
        "CONFIG_V1_BAK": state_dir / "config.json.v1.bak", "PRESETS_DIR": state_dir / "presets",
    }.items():
        monkeypatch.setattr(config, key, value)
    cfg = config.defaults()
    cfg["training"]["model"].update(d_model=32, n_layers=1, n_heads=4, ctx_len=32)
    cfg["training"]["experts"] = [{"name": "one", "width": 16}]
    cfg["training"]["corpus"].update(source="path", path=str(tmp_path / "corpus.txt"))
    cfg["training"] = config.validate_training(cfg["training"])
    (tmp_path / "corpus.txt").write_text("TensorNets trains a small language model. " * 1200)
    cfg["workers"] = {"test-worker": {"slot": 0, "enabled": True}}
    cfg["setup_completed"] = True
    for key, value in {
        "ROOT": tmp_path, "RUN": run_dir, "settings": cfg, "active": {}, "jobs": {},
        "nodes": {"test-worker": {"seen": time.time(), "device": "cpu", "protocol": 7}},
        "pipeline": None, "merge_running": False, "active_run_id": None, "curves": {},
        "result": {"status": "Ready"}, "worker_errors": {}, "event": lambda *a, **kw: None,
    }.items():
        monkeypatch.setattr(server_state, key, value)
    hdr = {"X-Token": server_state.TOKEN}
    client = server.app.test_client()
    requests, errors = [], []
    original_model = copy.deepcopy(cfg["training"]["model"])

    def snapshot():
        t = server_state.settings["training"]
        return {
            "run_id": server_state.active_run_id, "roles": {"coordinator": True},
            "training": t, "arch_hash": config.arch_hash(t), "result": {"status": "Ready"},
            "nodes": {"test-worker": {"online": True, "enabled": True, "slot": server_state.settings["workers"]["test-worker"]["slot"], "device": "cpu"}},
            "queued": server_state.jobs, "curves": {}, "files": [], "inference_models": [],
            "runs": [], "corpus_ready": t["corpus"]["source"] != "prepared", "merge_running": False,
        }

    with playwright.sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=BROWSER, headless=True,
                                     args=["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu"])
        try:
            page = browser.new_page(viewport={"width": 1500, "height": 940})
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on("dialog", lambda d: d.accept())
            page.add_init_script("localStorage.setItem('tn','browser-test-token')")

            def send(route, data):
                route.fulfill(status=200, content_type="application/json", body=json.dumps(data))

            def serve(route):
                path = route.request.url.split("tns.test", 1)[-1].split("?", 1)[0]
                if path == "/":
                    return route.fulfill(status=200, content_type="text/html", body=(ROOT / "ui.html").read_bytes())
                if path.startswith("/assets/") and (ROOT/path.lstrip("/")).is_file():
                    mime = "text/css" if path.endswith(".css") else "application/javascript"
                    return route.fulfill(status=200, content_type=mime, body=(ROOT/path.lstrip("/")).read_bytes())
                if path == "/api/state":
                    return send(route, snapshot())
                if path == "/api/data/builder":
                    if route.request.method=="POST":
                        payload=route.request.post_data_json
                        requests.append((path,copy.deepcopy(payload)))
                        if payload.get("action")=="inspect":
                            r=client.post(path,headers=hdr,json=payload)
                            return route.fulfill(status=r.status_code,content_type="application/json",body=r.data)
                        return send(route,{"id":"corpus-browser"})
                    return send(route, {"builds": []})
                if path in {"/api/training", "/api/presets", "/api/schema", "/api/arch",
                            "/api/start"}:
                    payload = route.request.post_data_json if route.request.method == "POST" else None
                    requests.append((path, copy.deepcopy(payload)))
                    r = client.open(path, headers=hdr, method=route.request.method, json=payload)
                    return route.fulfill(status=r.status_code, content_type="application/json", body=r.data)
                return route.fulfill(status=503, content_type="application/json", body='{"error":"unrelated UI endpoint offline"}')

            page.route("http://tns.test/**", serve)
            page.goto("http://tns.test/")
            assert page.locator("nav button[data-page]").count() == 8
            assert page.locator("#steps-override").count() == 1
            assert page.locator("#page-overview #merge, #page-workers [data-training-stage], #steps-override-workers").count() == 0
            assert page.locator("#page-training #merge").count() == 1

            page.locator("nav [data-page=data]").click()
            page.wait_for_function("dataPanelState.loaded")
            assert page.locator("#corpus-budget-m").count() == page.locator("#data-val-ratio").count() == 1
            assert page.locator("#corpus-builder-card").is_hidden()
            page.locator("#data-val-ratio").fill("0.12")
            page.locator("#data-save-btn").click()
            page.wait_for_function("document.getElementById('data-save-status').textContent.includes('Saved data configuration')")
            patch = [p for path,p in requests if path=="/api/training" and p][-1]
            assert patch == {"training": {"hyperparameters": {"train_val_split": 0.88}}}
            assert server_state.settings["training"]["model"] == original_model

            page.locator("#dp-tab-prepared").click()
            assert page.locator("#corpus-builder-card").is_visible()
            page.wait_for_function("document.getElementById('cb-manifest').value.endsWith('common-pile.urls.txt')")
            page.locator("#cb-contains").fill("/arxiv_abstracts_filtered/")
            page.locator("#cb-unlimited").check()
            page.locator("#cb-start").click()
            page.wait_for_function("document.getElementById('cb-details').textContent !== 'Submitting start…'")
            spec=[p["spec"] for path,p in requests if path=="/api/data/builder" and p.get("action")=="start"][-1]
            assert spec["contains"]=="/arxiv_abstracts_filtered/" and spec["target_bytes"] is None and spec["max_download_bytes"] is None
            page.locator("#corpus-budget-m").fill("2")
            page.locator("#data-val-ratio").fill("0.15")
            page.locator("#data-seed").fill("1337")
            page.locator("#data-save-btn").click()
            page.wait_for_function("document.getElementById('data-save-status').textContent.includes('Saved data configuration')")
            patch = [p for path,p in requests if path=="/api/training" and p][-1]
            assert patch == {"training": {"corpus": {"source":"prepared", "token_budget":2000000}, "hyperparameters":{"train_val_split":0.85,"seed":1337}}}
            assert server_state.settings["training"]["hyperparameters"]["train_val_split"] == 0.85
            assert server_state.settings["training"]["model"] == original_model

            page.locator("#dp-tab-local").click()
            assert float(page.locator("#data-val-ratio").input_value()) == 0.15
            page.locator("#data-save-btn").click()
            page.wait_for_function("document.getElementById('data-save-status').textContent.includes('Saved data configuration')")
            assert server_state.settings["training"]["corpus"]["token_budget"] == 2000000

            # Data drafts survive tab navigation and block launching jobs.
            page.locator("#data-val-ratio").fill("0.13")
            page.locator("nav [data-page=training]").click()
            page.wait_for_function("document.getElementById('run-worker').value === 'test-worker' && !archStudio.busy")
            page.locator("#steps-override").fill("2")
            page.locator('[data-training-stage="trunk"]').click()
            page.wait_for_function("document.getElementById('run-status').textContent.includes('data configuration')")
            assert not server_state.jobs
            page.locator("nav [data-page=data]").click()
            assert float(page.locator("#data-val-ratio").input_value()) == 0.13
            page.locator("#data-discard").click()
            page.wait_for_function("document.getElementById('data-save-status').textContent.includes('discarded')")
            page.locator("nav [data-page=training]").click()
            page.wait_for_function("!archStudio.busy && !dataPanelState.dirty")
            page.locator('[data-training-stage="trunk"]').click()
            page.wait_for_function("document.getElementById('run-status').textContent.includes('Submitted trunk')")
            job = server_state.jobs["test-worker"]
            assert job["steps"] == 2 and job["training"]["hyperparameters"]["train_val_split"] == 0.85
            assert (run_dir/job["run_id"]/"architecture-manifest.json").exists()
            # Switch topology using the real unified editor; clear the queued
            # test job without pretending it trained.
            server_state.jobs.clear()
            page.wait_for_function("!archStudio.busy")
            page.locator("#arch-topology").select_option("dense")
            page.locator("#arch-analyze").click()
            page.wait_for_function("archStudio.analysis?.plan?.strategy === 'tns-native-dense-v1' && !archStudio.busy")
            assert page.locator("#arch-add-expert").is_disabled()
            page.locator("#arch-use").click()
            page.wait_for_function("lastState?.training?.experts?.length === 0 && !archStudio.busy")
            assert server_state.settings["workers"]["test-worker"]=={"slot":None,"enabled":True}
            assert page.locator('[data-training-stage="expert"]').is_hidden()
            assert page.locator('[data-training-stage="baseline"]').is_hidden()
            assert page.locator("#training-stage-fields fieldset").count()==1
            assert page.locator("#run-worker").input_value()=="test-worker"
            page.locator('[data-training-stage="trunk"]').click()
            page.wait_for_function("document.getElementById('run-status').textContent.includes('Submitted dense')")
            dense_job=server_state.jobs["test-worker"]
            assert dense_job["slot"] is None and dense_job["training"]["experts"]==[]
            assert dense_job["architecture_manifest"]["plan"]["strategy"]=="tns-native-dense-v1"
            assert not errors, errors
        finally:
            browser.close()
