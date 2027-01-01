"""One owner per data/training control, through the real coordinator API."""
from ui_navigation import open_compatibility_tool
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
    import server_corpus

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
    library=tmp_path/"training_data";library.mkdir()
    (library/"chapter.txt").write_text("A second training dataset. " * 1500)
    cfg["workers"] = {"test-worker": {"slot": 0, "enabled": True}}
    cfg["setup_completed"] = True
    for key, value in {
        "ROOT": tmp_path, "RUN": run_dir, "settings": cfg, "active": {}, "jobs": {},
        "nodes": {"test-worker": {"seen": time.time(), "device": "cpu", "protocol": 18, "capabilities":{"protocol":18,"transformers_version":"5.27.1"}}},
        "pipeline": None, "merge_running": False, "active_run_id": None, "curves": {},
        "result": {"status": "Ready"}, "worker_errors": {}, "event": lambda *a, **kw: None,
    }.items():
        monkeypatch.setattr(server_state, key, value)
    # A previous underfilled acquisition is independently stored and only
    # becomes usable after explicit partial activation from Training Configuration.
    prepared_id="corpus-"+"e"*16
    pd=server_corpus.job_dir(prepared_id);pd.mkdir(parents=True)
    digest="a"*64
    (pd/"result.json").write_text(json.dumps({"tiles":[{"sha256":digest,"url":"tns://prepared/"+digest,
                                                        "size_bytes":100,"format":"jsonl.gz"}],
        "complete":False,"clean_bytes":30000,"documents":12,"manifest_url":"https://example.org/urls.txt"}))
    monkeypatch.setattr(server_corpus,"tile_ready",lambda _:True)
    hdr = {"X-Token": server_state.TOKEN}
    client = server.app.test_client()
    requests, errors = [], []
    original_model = copy.deepcopy(cfg["training"]["model"])

    def snapshot():
        # Browser mock represents a continuously heartbeating worker.
        server_state.nodes["test-worker"]["seen"]=time.time()
        t = server_state.settings["training"]
        return {
            "run_id": server_state.active_run_id, "roles": {"coordinator": True},
            "training": t, "arch_hash": config.arch_hash(t), "result": {"status": "Ready"},
            "nodes": {"test-worker": {"online": True, "enabled": server_state.settings["workers"]["test-worker"]["enabled"], "slot": server_state.settings["workers"]["test-worker"]["slot"], "device": "cpu","protocol":18,"capabilities":{"protocol":18,"transformers_version":"5.27.1"}}},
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
                        if payload.get("action") in ("inspect","activate"):
                            r=client.post(path,headers=hdr,json=payload)
                            return route.fulfill(status=r.status_code,content_type="application/json",body=r.data)
                        return send(route,{"id":"corpus-browser"})
                    return send(route, {"builds": []})
                if path == "/api/corpus-upload":
                    r=client.post(route.request.url.split("tns.test",1)[-1],headers={**hdr,"X-Filename":route.request.headers.get("x-filename","")},data=route.request.post_data_buffer)
                    return route.fulfill(status=r.status_code,content_type="application/json",body=r.data)
                if path in {"/api/training", "/api/presets", "/api/schema", "/api/arch",
                            "/api/start","/api/data/library","/api/data/sources","/api/data/preprocessing","/api/runs","/api/jobs"} or path.startswith("/api/runs/"):
                    payload = route.request.post_data_json if route.request.method == "POST" else None
                    requests.append((path, copy.deepcopy(payload)))
                    r = client.open(route.request.url.split("tns.test",1)[-1], headers=hdr, method=route.request.method, json=payload)
                    return route.fulfill(status=r.status_code, content_type="application/json", body=r.data)
                return route.fulfill(status=503, content_type="application/json", body='{"error":"unrelated UI endpoint offline"}')

            page.route("http://tns.test/**", serve)
            page.goto("http://tns.test/")
            assert page.locator("nav button[data-page]:visible").count() == 4
            assert page.locator("#steps-override").count() == 1
            assert page.locator("#page-overview #merge, #page-network [data-training-stage], #steps-override-workers").count() == 0
            assert page.locator("#page-training #merge").count() == 1

            page.locator("nav [data-page=data]").click()
            page.wait_for_function("document.querySelector('#data-library-list').innerText.includes('chapter.txt')")
            assert page.locator("#page-data #data-val-ratio,#page-data #data-save-btn,#page-data #cb-progress").count()==0
            assert page.locator("#page-data .card").count()==0
            assert page.locator("#page-data .dataset-workspace").count()==1
            page.screenshot(path=str(tmp_path/"data-desktop.png"),full_page=True)
            page.set_viewport_size({"width":420,"height":920})
            page.screenshot(path=str(tmp_path/"data-mobile.png"),full_page=True)
            page.set_viewport_size({"width":1500,"height":940})
            page.locator('[data-library-ref="file:chapter.txt"]').click()
            page.wait_for_function("document.querySelector('#data-library-preview').textContent.includes('A second training dataset')")
            page.locator("#corpus-file").set_input_files({"name":"third.txt","mimeType":"text/plain","buffer":b"Third dataset "*3000})
            page.wait_for_function("document.querySelector('#data-library-list').innerText.includes('third.txt')")
            page.locator("#data-library-list button").filter(has_text="third.txt").click()
            assert page.locator("#data-library-delete").is_visible()
            page.locator("#data-library-delete").click()
            page.wait_for_function("document.querySelector('#data-library-message').textContent.includes('Dataset deleted')")
            assert page.locator("#data-library-list button").filter(has_text="third.txt").count()==0
            # Historical references display a Force delete action rather than
            # disabling the button. The run can then be removed independently.
            obsolete=library/"obsolete.txt";obsolete.write_text("Old source material. "*1500)
            historical=run_dir/"historical-run";historical.mkdir()
            pinned=copy.deepcopy(server_state.settings["training"])
            pinned["corpus"].update(source="path",path="training_data/obsolete.txt")
            (historical/"run.json").write_text(json.dumps({"training":pinned,"run_id":"historical-run"}))
            (historical/"trunk.pt").write_bytes(b"old weights")
            page.locator("#data-library-refresh").click()
            page.locator('[data-library-ref="file:obsolete.txt"]').click()
            assert page.locator("#data-library-delete").inner_text()=="Force delete"
            assert "historical-run" in page.locator("#data-library-delete-note").inner_text()
            page.locator("#data-library-delete").click()
            page.wait_for_function("document.querySelector('#data-library-message').textContent.includes('Dataset deleted')")
            assert not obsolete.exists() and (historical/"trunk.pt").exists()
            open_compatibility_tool(page, 'overview')
            page.locator("#saved-runs summary").click()
            page.locator("#saved-run-select").select_option("historical-run")
            page.locator("#saved-run-delete").click()
            page.wait_for_function("!Array.from(document.querySelector('#saved-run-select').options).some(o=>o.value==='historical-run')")
            assert not historical.exists()
            page.locator('nav [data-page="data"]').click()
            assert server_state.settings["training"]["corpus"]["path"]==str(tmp_path/"corpus.txt")
            page.locator('[data-data-view="sources"]').click()
            page.wait_for_function("document.getElementById('cb-manifest').value.endsWith('common-pile.urls.txt')")
            page.locator('[data-filter="/arxiv_abstracts_filtered/"]').click()
            page.locator("#cb-unlimited").check()
            page.locator("#cb-start").click()
            page.wait_for_function("document.getElementById('cb-details').textContent.includes('Acquisition scheduled')")
            payload=[p for path,p in requests if path=="/api/data/builder" and p.get("action")=="start"][-1]
            assert payload["source_id"]=="arxiv" and payload["spec"]["target_bytes"] is None and payload["spec"]["max_download_bytes"] is None
            from server_sources import snapshot as source_snapshot
            assert source_snapshot(payload["source_id"],payload["spec"],payload["source_revision"])["contains"]=="/arxiv_abstracts_filtered/"
            page.locator('[data-data-view="sources"]').click()
            for source,filename in (("code","common-pile-code.urls.txt"),("full-code","common-pile-code-full.urls.txt"),("dev","common-pile-dev.urls.txt")):
                page.locator(f'[data-source="{source}"]').click()
                assert page.locator("#cb-manifest").input_value().endswith(filename)
                assert page.locator("#cb-contains").input_value()==""
            page.locator('[data-source="custom"]').click()
            assert page.locator("#cb-manifest").input_value()==""
            page.locator("#source-id").fill("demo")
            page.locator("#source-name").fill("Demo source")
            page.locator("#cb-manifest").fill("https://example.org/data.txt")
            page.locator("#source-direct").check()
            page.locator("#source-save").click()
            page.wait_for_function("document.getElementById('source-message').textContent.includes('Source saved')")
            import server_sources
            assert server_sources.get("demo")["direct_file"]
            page.locator("#source-name").fill("Edited demo")
            page.locator("#source-save").click()
            page.wait_for_function("document.querySelector('[data-source=demo]').innerText.includes('Edited demo')")
            assert server_sources.get("demo")["name"]=="Edited demo"
            page.locator("#source-delete").click()
            page.wait_for_function("document.getElementById('source-message').textContent.includes('Source removed')")
            assert not any(x["id"]=="demo" for x in server_sources.inventory()["sources"])


            open_compatibility_tool(page, 'training')
            page.wait_for_function("dataPanelState.loaded && !archStudio.busy")
            assert page.locator("#page-training #corpus-budget-m").count()==page.locator("#page-training #data-val-ratio").count()==1
            page.locator("#data-val-ratio").fill("0.12")
            page.locator("#data-save-btn").click()
            page.wait_for_function("document.getElementById('data-save-status').textContent.includes('Saved data configuration')")
            patch=[p for path,p in requests if path=="/api/training" and p][-1]
            assert patch=={"training":{"hyperparameters":{"train_val_split":0.88}}}
            assert server_state.settings["training"]["model"]==original_model
            page.locator("#data-dataset").select_option("prepared:"+prepared_id)
            assert page.locator("#cb-partial").is_visible()
            page.locator("#cb-partial").check()
            page.locator("#corpus-budget-m").fill("2")
            page.locator("#data-save-btn").click()
            page.wait_for_function("document.getElementById('data-save-status').textContent.includes('Saved data configuration')")
            assert server_state.settings["training"]["corpus"]["source"]=="prepared"
            assert server_state.settings["training"]["corpus"]["token_budget"]==2000000
            page.locator("nav [data-page=data]").click()
            page.locator('[data-data-view="preparation"]').click()
            page.locator("#prep-pipeline").select_option("pretraining")
            page.wait_for_function("document.getElementById('prep-status').textContent.includes('not_prepared')")
            assert not page.locator("#prep-dedup").is_checked()
            page.locator("#prep-start").click()
            page.wait_for_function("document.getElementById('prep-status').textContent.includes('queued')")
            assert not server_state.jobs
            page.locator("#prep-cancel").click()
            page.wait_for_function("document.getElementById('prep-status').textContent.includes('cancelled')")
            assert [p for path,p in requests if path=="/api/data/preprocessing" and p and p.get("action")=="prepare"][-1]["deduplicate"] is False
            open_compatibility_tool(page, 'training')
            page.wait_for_function("dataPanelState.loaded && !archStudio.busy")
            page.locator("#data-dataset").select_option("file:chapter.txt")
            page.locator("#data-val-ratio").fill("0.15")
            page.locator("#data-seed").fill("1337")
            page.locator("#data-save-btn").click()
            page.wait_for_function("document.getElementById('data-save-status').textContent.includes('Saved data configuration')")
            assert server_state.settings["training"]["corpus"]["path"]=="training_data/chapter.txt"
            assert server_state.settings["training"]["hyperparameters"]["train_val_split"]==0.85
            assert server_state.settings["training"]["hyperparameters"]["seed"]==1337
            assert server_state.settings["training"]["model"]==original_model
            assert server_state.settings["training"]["corpus"]["token_budget"]==2000000

            # Data drafts survive tab navigation and block launching jobs.
            page.locator("#data-val-ratio").fill("0.13")
            page.locator("nav [data-page=data]").click()
            open_compatibility_tool(page, 'training')
            page.wait_for_function("document.getElementById('run-worker').value === 'test-worker' && !archStudio.busy")
            page.locator("#steps-override").fill("2")
            page.locator('[data-training-stage="trunk"]').click()
            page.wait_for_function("document.getElementById('run-status').textContent.includes('data configuration')")
            assert not server_state.jobs
            assert float(page.locator("#data-val-ratio").input_value())==0.13
            page.locator("#data-discard").click()
            page.wait_for_function("document.getElementById('data-save-status').textContent.includes('discarded')")
            page.wait_for_function("!archStudio.busy && !dataPanelState.dirty")
            page.locator('[data-training-stage="trunk"]').click()
            page.wait_for_function("document.getElementById('run-status').textContent.includes('Submitted trunk')")
            job = server_state.jobs["test-worker"]
            assert job["steps"] == 2 and job["training"]["hyperparameters"]["train_val_split"]==0.85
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
            # New reference profile: real API, live FlexOlmo diagram, no
            # extra router/baseline training controls.
            server_state.jobs.clear()
            page.locator('[data-arch-profile="flexolmo-coordinated"]').click()
            page.wait_for_function("archStudio.analysis?.plan?.strategy === 'tns-flexolmo-coordinated-v1' && !archStudio.busy")
            assert page.locator("#arch-topology").input_value()=="layer-moe"
            assert page.locator("#arch-add-expert").is_enabled()
            assert page.locator("#training-stage-fields fieldset").count()==2
            assert "FlexOlmo · coordinated layer MoE" in page.locator("#arch-model-diagram svg").text_content()
            page.locator("#arch-add-expert").click()
            page.wait_for_function("document.querySelector('#arch-model-diagram svg')?.textContent.includes('3 specialist FFNs')")
            assert page.locator("#arch-use").is_disabled()
            page.locator("#arch-analyze").click()
            page.wait_for_function("archStudio.analysis?.spec?.experts?.length===3 && !archStudio.busy")
            page.locator("#arch-use").click()
            page.wait_for_function("lastState?.training?.model?.arch_type==='flexolmo' && !archStudio.busy")
            assert len(server_state.settings["training"]["experts"])==3
            assert page.locator('[data-training-stage="baseline"]').is_hidden()
            # Switch to an actual upstream Qwen profile through the same editor.
            server_state.jobs.clear()
            page.locator('[data-arch-profile="qwen3-dense-20m"]').click()
            page.wait_for_function("archStudio.analysis?.plan?.strategy === 'tns-transformers-dense-v1' && !archStudio.busy")
            assert page.locator("#arch-backend").input_value()=="transformers"
            assert page.locator("#arch-topology").input_value()=="dense"
            assert page.locator("#arch-add-expert").is_hidden()
            svg=page.locator("#arch-model-diagram svg")
            assert svg.count()==1 and "Q/K headwise RMSNorm" in svg.text_content()
            assert "GQA" not in svg.text_content() or "Grouped-query" in svg.text_content()
            assert "Untied LM head" in svg.text_content()
            assert "Layer 1–8" in svg.text_content()
            with page.expect_download() as downloaded:
                page.locator("#arch-download-svg").click()
            assert downloaded.value.suggested_filename.endswith(".svg")
            assert b"Q/K headwise RMSNorm" in downloaded.value.path().read_bytes()
            # Live resolver does not require blur or an explicit Analyze click.
            assert page.locator(".arch-results > .card").first.locator("#arch-model-diagram").count()==1
            layers=page.locator('[data-arch-path="model.n_layers"]')
            # Deliberately delay one valid resolver response; the next edit
            # must win even if the earlier response completes later.
            page.evaluate("""() => {
              const original=window.fetch.bind(window);
              window.fetch=async (url,options)=>{
                const response=await original(url,options);
                if(String(url).includes('/api/arch') && options?.body){
                  const body=JSON.parse(options.body);
                  if(body.action==='validate' && body.spec?.model?.n_layers===7){
                    window.delayedSvgStarted=true;
                    await new Promise(resolve=>setTimeout(resolve,900));
                    window.delayedSvgFinished=true;
                  }
                }
                return response;
              };
            }""")
            layers.fill("7")
            page.wait_for_function("window.delayedSvgStarted===true")
            layers.fill("3")
            page.wait_for_function("document.querySelector('#arch-model-diagram svg')?.textContent.includes('Layer 1–3') && !document.querySelector('#arch-download-svg').disabled")
            assert layers.evaluate("el => el === document.activeElement")
            page.wait_for_function("window.delayedSvgFinished===true")
            assert "Layer 1–3" in svg.text_content()
            assert "Layer 1–7" not in svg.text_content()
            assert page.locator("#arch-use").is_disabled()
            assert server_state.settings["training"]["model"]["arch_type"]!="qwen3"
            # Invalid widths must clear the old SVG and prevent exporting it.
            width=page.locator('[data-arch-path="model.d_model"]')
            width.fill("385")
            page.wait_for_function("document.querySelector('#arch-diagram-note').textContent.includes('No valid live diagram')")
            assert svg.count()==0
            assert page.locator("#arch-download-svg").is_disabled()
            width.fill("384")
            page.wait_for_function("document.querySelector('#arch-model-diagram svg')?.textContent.includes('Layer 1–3')")
            assert page.locator("#arch-download-svg").is_enabled()
            with page.expect_download() as downloaded_live:
                page.locator("#arch-download-svg").click()
            assert "Layer 1–3" in downloaded_live.value.path().read_text()
            # Source JSON is also live. A malformed edit must not leave the
            # last good SVG looking current; repairing the draft redraws it.
            page.locator("#arch-json-details summary").click()
            source=page.locator("#arch-json")
            original=source.input_value()
            source.fill("{")
            page.wait_for_function("document.querySelector('#arch-diagram-note').textContent.includes('No valid live diagram')")
            assert svg.count()==0 and page.locator("#arch-download-svg").is_disabled()
            draft=json.loads(original)
            draft["model"]["n_layers"]=4
            source.fill(json.dumps(draft))
            page.wait_for_function("document.querySelector('#arch-model-diagram svg')?.textContent.includes('Layer 1–4')")
            source.fill(original)
            page.wait_for_function("document.querySelector('#arch-model-diagram svg')?.textContent.includes('Layer 1–3')")
            assert page.locator("#arch-use").is_disabled()
            # Manual validation remains separate from the read-only preview.
            page.locator("#arch-analyze").click()
            page.wait_for_function("archStudio.analysis?.spec?.model?.n_layers === 3 && !archStudio.busy")
            assert "Layer 1–3" in svg.text_content()
            page.locator("#arch-use").click()
            page.wait_for_function("lastState?.training?.model?.arch_type === 'qwen3' && !archStudio.busy")
            assert server_state.settings["training"]["experts"]==[]
            # Switching to the expert shape clears incompatible dense slots.
            # Explicitly release the worker for the new Qwen run.
            assert client.post("/api/worker",headers=hdr,json={"name":"test-worker","slot":None,"enabled":True}).status_code==200
            page.wait_for_function("document.getElementById('run-worker').value==='test-worker'")
            # New BPE profile requires a separate data job, including for
            # local text sources. Run that job on a real private data peer.
            import prepared_peer,preprocessing_worker
            peer=prepared_peer.Peer("http://127.0.0.1:8700",tmp_path/"prep-worker"/".tensornets")
            try:
                page.locator("nav [data-page=data]").click()
                page.locator('[data-data-view="preparation"]').click()
                page.locator("#prep-pipeline").select_option("pretraining")
                page.wait_for_function("document.getElementById('prep-status').textContent.includes('not_prepared')")
                page.locator("#prep-start").click()
                page.wait_for_function("document.getElementById('prep-status').textContent.includes('queued')")
                poll=client.post("/api/poll",headers=hdr,json={"name":"test-worker","protocol":18,"device":"cpu","capabilities":{"protocol":18,"transformers_version":"5.27.1"},"corpus_peer":peer.advertise()})
                assert poll.status_code==200,poll.data
                def call_data(p,body=None):
                    r=client.get(p,headers=hdr) if body is None else client.post(p,headers=hdr,json=body)
                    assert r.status_code==200,r.data
                    return r.data
                preprocessing_worker.run(poll.json["preprocessing_job"],peer,call_data,lambda p,out,size:out.write(call_data(p)))
                page.locator("#prep-refresh").click()
                page.wait_for_function("document.getElementById('prep-status').textContent.includes('complete')")
                open_compatibility_tool(page, 'training')
                page.wait_for_function("document.getElementById('run-worker').value==='test-worker' && !archStudio.busy")
                with page.expect_response("**/api/start") as submitted:
                    page.locator('[data-training-stage="trunk"]').click()
                assert submitted.value.status==200,submitted.value.text()
                assert "token_preparation" in server_state.jobs["test-worker"]
            finally:peer.close()
            page.wait_for_function("document.getElementById('run-status').textContent.includes('Submitted dense')")
            assert server_state.jobs["test-worker"]["architecture_manifest"]["implementation"]["class"]=="transformers.Qwen3ForCausalLM"

            assert not errors, errors
        finally:
            browser.close()
