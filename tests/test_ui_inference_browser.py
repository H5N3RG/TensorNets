"""One authoritative inference model selector, exercised against actual checkpoints."""
from ui_navigation import open_compatibility_tool
import json
import os
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BROWSER = os.environ.get("TNS_UI_BROWSER")


@pytest.mark.skipif(not BROWSER, reason="Set TNS_UI_BROWSER to a compatible Chromium executable")
def test_single_model_selector_actual_inference_and_remote_api(tmp_path, monkeypatch):
    playwright = pytest.importorskip("playwright.sync_api")
    import config
    import inference
    import server
    import server_state
    from test_phase6_openai_mcp import _build_trained_modern_tiny_run

    run_root = tmp_path / "run"
    active, historical = "active-demo", "historical-demo"
    training, _ = _build_trained_modern_tiny_run(run_root / active, active)
    _build_trained_modern_tiny_run(run_root / historical, historical)
    # Catalog metadata is independent of extension. Mark the historical fixture
    # as imported, and store a separate adapter-only run with its missing base.
    historical_meta=json.loads((run_root/historical/"run.json").read_text())
    historical_meta["imported"]={"source":"fixture"}
    (run_root/historical/"run.json").write_text(json.dumps(historical_meta))
    adapter_run="adapter-only-demo"
    adapter_dir=run_root/adapter_run
    adapter_dir.mkdir()
    adapter_meta={**historical_meta,"run_id":adapter_run,"imported":None,
                  "posttraining":{"update":"lora","objective":"sft","base_run":"missing-base"}}
    (adapter_dir/"run.json").write_text(json.dumps(adapter_meta))
    from safetensors.torch import save
    import torch
    with zipfile.ZipFile(adapter_dir/"adapter.zip","w") as archive:
        archive.writestr("adapter_config.json",json.dumps({"peft_type":"LORA","r":1}))
        archive.writestr("adapter_model.safetensors",save({"lora_A":torch.zeros((1,2))}))
    monkeypatch.setattr(config, "STATE", tmp_path / "state")
    monkeypatch.setattr(config, "CONFIG", tmp_path / "state" / "config.json")
    monkeypatch.setattr(config, "CONFIG_V1_BAK", tmp_path / "state" / "config-v1.json")
    cfg = config.defaults()
    cfg["training"] = training
    cfg["roles"]["coordinator"] = True
    for key, value in {
        "RUN": run_root, "active_run_id": active, "TOKEN": "inference-browser-test",
        "settings": cfg, "merge_running": False, "active": {}, "jobs": {}, "pipeline": None,
        "event": lambda *args, **kwargs: None,
    }.items():
        monkeypatch.setattr(server_state, key, value)
    state = {
        "run_id": active, "runs": [{"run_id": active}, {"run_id": historical}, {"run_id": adapter_run}],
        "roles": {"coordinator": True}, "merge_running": False,
        "inference_models": inference.available(run_root / active, training=training),
        "training": training, "arch_hash": config.arch_hash(training),
        "result": {"status": "Ready"}, "nodes": {}, "queued": {}, "curves": {},
        "files": ["trunk", "expert0", "expert1", "merged"], "corpus_ready": True,
    }
    # Discovery advertises endpoints, not shared generation credentials. Two
    # networks may publish the same model identifier as this local Coordinator.
    federated = {"networks": [
        {"network_id": "alpha", "network_name": "Alpha", "base_url": "https://alpha.test/v1",
         "models": [{"id": "tensornets:merged", "variant": "merged", "run_id": "alpha-run"}]},
        {"network_id": "beta", "network_name": "Beta", "base_url": "https://beta.test/v1",
         "models": [{"id": "tensornets:merged", "variant": "merged", "run_id": "beta-run"}]},
        {"network_id": "invalid", "network_name": "Invalid", "base_url": "javascript:alert(1)",
         "models": ["malicious"]},
    ]}
    # Historical loss history must come from the selected run, not the current configuration.
    (run_root / historical / "metrics.jsonl").write_text(json.dumps({"name":"trunk","step":3,"loss":1.25})+"\n")
    import server_openai
    monkeypatch.setattr(server_openai,"discover_federated_models",lambda: federated)
    client = server.app.test_client()
    admin={"X-Token":server_state.TOKEN}
    assert client.get("/api/inference/catalog").status_code==403
    catalog=client.get("/api/inference/catalog",headers=admin).json
    assert {m["asset"]["format"] for m in catalog["local_models"]}=={"safetensors","checkpoint"}
    assert all(m["id"]==m["run_id"]+":"+m["variant"] for m in catalog["local_models"])
    assert {m["asset"]["origin"] for m in catalog["local_models"] if m["run_id"]==historical}=={"imported"}
    assert catalog["adapters"][0]["asset"]["format"]=="adapter"
    assert catalog["adapters"][0]["base_available"] is False
    assert catalog["federated"]==federated
    assert all("asset" not in m for m in client.get("/v1/models",headers=admin).json["data"])
    # Both operator frontends consume this same exact read-only catalog.
    import server_agent,agent_tns,cli,io
    from contextlib import redirect_stdout
    assert agent_tns.parse_tns_command("tns models")["command_id"]=="model list"
    assert server_agent._agent_tool_tns({"command":"tns model list"})==catalog
    assert server_agent._agent_tool_tns({"command":"tns models"})==catalog
    def shell_request(url,token,method,path,payload=None):
        assert (method,path)==("GET","/api/inference/catalog")
        return client.open(path,method=method,headers=admin,json=payload).json
    monkeypatch.setattr(cli,"_cli_coord_request",shell_request)
    monkeypatch.setattr(config,"token",lambda:server_state.TOKEN)
    output=io.StringIO()
    with redirect_stdout(output):
        assert cli.main(["model","list"])==0
    assert json.loads(output.getvalue())==catalog
    requests=[]
    errors = []

    with playwright.sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=BROWSER, headless=True,
                                     args=["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu"])
        try:
            page = browser.new_page(viewport={"width": 1500, "height": 940}, accept_downloads=True)
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            page.add_init_script("localStorage.setItem('tn','inference-browser-test')")
            def reply(route, data):
                route.fulfill(status=200, content_type="application/json", body=json.dumps(data))
            def serve(route):
                url = route.request.url.split("tns.test", 1)[-1]
                path = url.split("?", 1)[0]
                if path == "/":
                    return route.fulfill(status=200, content_type="text/html", body=(ROOT / "ui.html").read_bytes())
                if path.startswith("/assets/") and (ROOT / path.lstrip("/")).is_file():
                    mime = "text/css" if path.endswith(".css") else "application/javascript" if path.endswith(".js") else "image/svg+xml"
                    return route.fulfill(status=200, content_type=mime, body=(ROOT / path.lstrip("/")).read_bytes())
                if path == "/api/state":
                    return reply(route, state)
                if path == "/api/federation/inference/models":
                    requests.append((path, None))
                    return reply(route, federated)
                if path.startswith("/api/inference/") or path in ("/v1/models", "/v1/chat/completions", "/api/infer", "/api/model"):
                    method = route.request.method
                    payload = route.request.post_data_json if method in ("POST", "DELETE") else None
                    requests.append((path, payload))
                    res = client.open(url, method=method, headers={"X-Token": server_state.TOKEN}, json=payload)
                    return route.fulfill(status=res.status_code, headers=dict(res.headers), body=res.get_data())
                return route.fulfill(status=503, content_type="application/json", body='{"error":"unrelated UI endpoint offline"}')
            page.route("http://tns.test/**", serve)
            page.goto("http://tns.test/")
            open_compatibility_tool(page, 'inference')
            page.wait_for_function("document.querySelector('#infer-model').options.length >= 10")
            selector = page.locator("#infer-model")
            def show(view):
                page.locator(f'[data-gallery-view={view}]').click()
                assert page.locator(f'[data-gallery-panel={view}]').is_visible()
            def select_model(model_id):
                show('library')
                rows=page.locator('#gallery-list button')
                for candidate in rows.all():
                    if candidate.get_attribute('data-gallery-asset')==model_id:
                        candidate.click();break
                else: raise AssertionError(f'Asset {model_id} is absent')
                assert selector.input_value()==model_id
            assert page.locator('#primary-navigation [data-page=inference]').get_attribute('aria-current')=='page'
            assert page.locator('#legacy-page-notice').is_hidden()
            assert page.locator('.gallery-workspace').count()==1
            assert page.locator('.gallery-workspace article.card').count()==0
            assert page.locator('[data-gallery-panel=library]').is_visible()
            assert page.locator('[data-gallery-panel=inference]').is_hidden()
            assert page.locator('#infer-model').count()==1
            assert page.locator('#infer-play-model, #infer-model-cards, #infer-api-curl, #infer-api-copy').count()==0
            assert not page.locator("#infer-history").evaluate("el => el.open")
            values=selector.locator("option").evaluate_all("opts => opts.map(o => o.value)")
            assert len(values)==len(set(values))
            assert f"{active}:trunk" in values and f"{active}:merged" in values
            assert f"{historical}:merged" in values
            assert "tensornets:merged" not in values
            assert all("malicious" not in v for v in values)
            assert 'Safetensors (.safetensors)' in page.locator('#gallery-list').inner_text()
            assert 'Checkpoints (.pt)' in page.locator('#gallery-list').inner_text()
            assert 'Remote / unspecified' in page.locator('#gallery-list').inner_text()
            assert 'LoRA adapters (.zip)' in page.locator('#gallery-list').inner_text()
            page.locator('#gallery-format').select_option('safetensors')
            assert page.locator('#gallery-list button').count()==2
            assert all(x.endswith(':merged') for x in page.locator('#gallery-list button').evaluate_all("els=>els.map(e=>e.dataset.galleryAsset)"))
            page.locator('#gallery-format').select_option('checkpoint')
            assert page.locator('#gallery-list button').count()==6
            page.locator('#gallery-format').select_option('adapter')
            assert page.locator('#gallery-list button').count()==1
            page.locator('#gallery-list button').click()
            assert page.locator('#adapter-panel').is_visible()
            assert page.locator('#adapter-compose').is_disabled()
            assert page.locator('#gallery-model-detail').is_hidden()
            assert not page.locator('#adapter-download').is_disabled()
            with page.expect_download() as downloaded_adapter:
                page.locator('#adapter-download').click()
            assert downloaded_adapter.value.path().read_bytes()==(adapter_dir/"adapter.zip").read_bytes()
            page.once("dialog",lambda dialog:dialog.dismiss())
            page.locator('#adapter-delete').click()
            assert (adapter_dir/"adapter.zip").is_file()
            page.once("dialog",lambda dialog:dialog.accept())
            page.locator('#adapter-delete').click()
            page.wait_for_function("document.querySelector('#gallery-list button')===null")
            assert not (adapter_dir/"adapter.zip").exists()
            page.locator('#gallery-format').select_option('')
            page.locator('#gallery-origin').select_option('imported')
            assert page.locator('#gallery-list button').count()==4
            page.locator('#gallery-origin').select_option('')
            page.locator('#gallery-family').select_option('unknown')
            assert page.locator('#gallery-list button').count()==2
            page.locator('#gallery-family').select_option('')
            page.locator('#gallery-search').fill('historical-demo')
            assert page.locator('#gallery-list button').count()==4
            page.locator('#gallery-search').fill('')
            # A historical run variant is the sole selected model, and the same
            # exact model ID and parameters reach the actual local /v1 endpoint.
            page.locator("#infer-run-select").select_option(historical)
            select_model(f"{historical}:merged")
            page.wait_for_function("document.querySelector('#infer-model-details').textContent.includes('Architecture')")
            page.locator("#infer-history summary").click()
            assert page.locator("#infer-history-content").is_visible()
            assert "1.2500" in page.locator("#infer-history-content").inner_text()
            assert "Model parameters" in page.locator("#infer-model-details").inner_text()
            page.locator('#gallery-test-model').click()
            assert page.locator('[data-gallery-panel=inference]').is_visible()
            page.locator("#infer-length").fill("3")
            page.locator("#infer-temp").fill("0")
            page.locator("#infer-topk").fill("4")
            page.locator("#infer-seed").fill("17")
            page.locator("#infer-system").fill("Jan's $test system")
            page.locator("#infer-topp").fill("0.75")
            page.locator("#infer-minp").fill("0.1")
            page.locator("#infer-repeat").fill("1.2")
            page.locator("#infer-frequency").fill("0.2")
            page.locator("#infer-presence").fill("0.3")
            page.locator("#infer-stop").fill("END\nSTOP")
            show('api')
            assert page.locator('#gallery-api-model').input_value()==f"{historical}:merged"
            assert page.locator('#gallery-chat-url').inner_text()=='http://tns.test/v1/chat/completions'
            # Turning the external API off must not remove historical models or break chat.
            page.locator("#infer-api-enabled").uncheck()
            page.wait_for_function("document.querySelector('#infer-api-status').textContent === 'Off'")
            admin = {"X-Token": server_state.TOKEN}
            assert client.get("/v1/models", headers=admin).status_code == 503
            assert client.post("/v1/completions", headers=admin, json={"prompt":"Hello"}).status_code == 503
            assert client.post("/v1/chat/completions", headers=admin, json={"messages":[{"role":"user","content":"Hello"}]}).status_code == 503
            assert client.post("/api/inference/settings", json={"enabled":True}).status_code == 403
            assert client.post("/api/inference/settings", headers=admin, json={"enabled":"true"}).status_code == 400
            import server_openai
            assert server_openai.advertised_inference_models() == []
            assert client.get("/api/inference/models", headers={"X-Token": server_state.TOKEN}).status_code == 200
            assert config.load()["inference_api_enabled"] is False
            show('inference')
            page.locator("#infer-prompt").fill("Hello TensorNets")
            page.locator("#infer-button").click()
            page.wait_for_function("document.getElementById('infer-status').textContent === 'Done.'")
            sent = [p for path, p in requests if path == "/api/inference/chat"][-1]
            assert sent["model"] == f"{historical}:merged"
            assert {k: sent[k] for k in ("temperature", "max_tokens", "top_k", "seed")} == {
                "temperature": 0, "max_tokens": 3, "top_k": 4, "seed": 17,
            }
            assert sent["messages"][0]["role"] == "system"
            assert {k:sent[k] for k in ("top_p","min_p","repetition_penalty","frequency_penalty","presence_penalty","stop")} == {
                "top_p":0.75,"min_p":0.1,"repetition_penalty":1.2,"frequency_penalty":0.2,"presence_penalty":0.3,"stop":["END","STOP"]}
            show('api')
            page.locator("#infer-api-enabled").check()
            page.wait_for_function("document.querySelector('#infer-api-status').textContent === 'On'")
            assert client.get("/v1/models", headers={"X-Token": server_state.TOKEN}).status_code == 200
            assert page.locator(".infer-msg.assistant").count() == 1

            # Compare remains an explicit raw-prompt comparison of the active run.
            show('inference')
            page.locator("#infer-prompt").fill("Compare me")
            page.locator("#compare-button").click()
            page.wait_for_function("document.getElementById('infer-status').textContent === 'Done.'")
            compare = [p for path, p in requests if path == "/api/infer"]
            assert [p["model"] for p in compare] == ["trunk", "merged"]
            assert all(p["max_tokens"] == 3 and p["prompt"] == "Compare me" for p in compare)
            show('library')
            with page.expect_download() as downloaded:
                page.locator("#download-model").click()
            assert downloaded.value.suggested_filename == "tensornets-merged.safetensors"
            assert downloaded.value.path().read_bytes() == (run_root / historical / "merged.safetensors").read_bytes()

            # Federated IDs cannot collide with local aliases or another network.
            # Discover/select them locally, show a direct endpoint and remote token
            # placeholder, and never send a local secret or prompt to that endpoint.
            page.locator("#infer-run-select").select_option("all")
            alpha='remote:'+json.dumps(["alpha","tensornets:merged"],separators=(',',':'))
            beta='remote:'+json.dumps(["beta","tensornets:merged"],separators=(',',':'))
            select_model(alpha)
            assert page.locator('#gallery-test-model').is_disabled()
            assert "https://alpha.test/v1" in page.locator("#infer-model-details").inner_text()
            assert "inference-browser-test" not in page.locator("#infer-model-details").inner_text()
            show('inference')
            assert page.locator("#infer-button").is_disabled()
            count = len([p for path, p in requests if path == "/api/inference/chat"])
            page.locator("#infer-prompt").fill("must not be forwarded")
            page.locator("#infer-prompt").press("Enter")
            assert len([p for path, p in requests if path == "/api/inference/chat"]) == count
            select_model(beta)
            assert "https://beta.test/v1" in page.locator("#infer-model-details").inner_text()
            select_model(f"{active}:trunk")
            show('api')
            assert page.locator("#infer-api-url").inner_text() == "http://tns.test/v1"
            show('inference')
            assert page.locator("#infer-button").is_enabled()
            page.locator("#infer-cfg-reset").click()
            assert page.locator("#infer-topp").input_value() == "1"
            assert page.locator("#infer-repeat").input_value() == "1"
            assert page.locator("#infer-stop").input_value() == ""
            page.set_viewport_size({"width":390,"height":844})
            page.wait_for_timeout(200)
            boxes=[page.locator(c).bounding_box() for c in (".infer-playground-card",".infer-config-card")]
            assert boxes[0]["y"] < boxes[1]["y"]
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
            show('library')
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
            assert any(path == "/api/inference/catalog" for path, _ in requests)
            # A local variant is deletable only after its exact metadata is loaded.
            page.set_viewport_size({"width":1500,"height":940})
            page.locator("#infer-run-select").select_option(historical)
            select_model(f"{historical}:merged")
            page.wait_for_function("!document.querySelector('#infer-model-delete').disabled")
            page.once("dialog", lambda dialog: dialog.dismiss())
            page.locator("#infer-model-delete").click()
            assert (run_root / historical / "merged.safetensors").is_file()
            page.once("dialog", lambda dialog: dialog.accept())
            page.locator("#infer-model-delete").click()
            page.wait_for_function("document.querySelector('#infer-model-delete-status').textContent.includes('Deleted')")
            assert not (run_root / historical / "merged.safetensors").exists()
            assert (run_root / historical / "run.json").is_file()
            assert (run_root / historical / "trunk.pt").is_file()
            assert (run_root / active / "merged.safetensors").is_file()
            assert f"{historical}:merged" not in selector.locator("option").evaluate_all("opts => opts.map(o => o.value)")
            select_model(f"{historical}:trunk")
            page.wait_for_function("document.querySelector('#infer-model-delete-reason').textContent.includes('dependent expert')")
            assert page.locator("#infer-model-delete").is_disabled()
            page.locator("#infer-run-select").select_option("all")
            select_model(alpha)
            assert page.locator("#infer-model-delete").is_hidden()
            assert not errors, errors
        finally:
            browser.close()
