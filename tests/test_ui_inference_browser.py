"""One authoritative inference model selector, exercised against actual checkpoints."""
from ui_navigation import open_compatibility_tool
import json
import os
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
        "run_id": active, "runs": [{"run_id": active}, {"run_id": historical}],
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
    client = server.app.test_client()
    requests = []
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
            page.wait_for_function("document.querySelector('#infer-model').options.length >= 5")
            selector = page.locator("#infer-model")
            # Only one inference selector and run filter; import/adapter controls
            # select artifacts, never a competing inference model.
            assert sorted(page.locator("#page-inference select").evaluate_all("els => els.map(el => el.id)")) == [
                "adapter-select", "infer-model", "infer-run-select", "model-import-folder",
            ]
            assert page.locator("#infer-play-model, #infer-model-cards, #infer-api-curl, #infer-api-copy").count() == 0
            cards = [page.locator(c).bounding_box() for c in (".infer-playground-card", ".infer-config-card", ".infer-manager-card", ".infer-api-bar")]
            assert cards[0]["x"] < cards[1]["x"] < cards[2]["x"]
            assert abs(cards[0]["y"] - cards[2]["y"]) < 3
            assert cards[3]["y"] >= cards[2]["y"] + cards[2]["height"]
            assert not page.locator("#infer-history").evaluate("el => el.open")
            values = selector.locator("option").evaluate_all("opts => opts.map(o => o.value)")
            assert len(values) == len(set(values))
            assert f"{active}:trunk" in values and f"{active}:merged" in values
            assert f"{historical}:merged" not in values
            assert "tensornets:merged" not in values  # no duplicate active alias
            assert all("malicious" not in v for v in values)

            # A historical run variant is the sole selected model, and the same
            # exact model ID and parameters reach the actual local /v1 endpoint.
            page.locator("#infer-run-select").select_option(historical)
            selector.select_option(f"{historical}:merged")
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
            page.wait_for_function("document.querySelector('#infer-model-details').textContent.includes('Architecture')")
            page.locator("#infer-history summary").click()
            assert page.locator("#infer-history-content").is_visible()
            assert "1.2500" in page.locator("#infer-history-content").inner_text()
            assert "Model parameters" in page.locator("#infer-model-details").inner_text()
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
            page.locator("#infer-api-enabled").check()
            page.wait_for_function("document.querySelector('#infer-api-status').textContent === 'On'")
            assert client.get("/v1/models", headers={"X-Token": server_state.TOKEN}).status_code == 200
            assert page.locator(".infer-msg.assistant").count() == 1

            # Compare remains an explicit raw-prompt comparison of the active run.
            page.locator("#infer-prompt").fill("Compare me")
            page.locator("#compare-button").click()
            page.wait_for_function("document.getElementById('infer-status').textContent === 'Done.'")
            compare = [p for path, p in requests if path == "/api/infer"]
            assert [p["model"] for p in compare] == ["trunk", "merged"]
            assert all(p["max_tokens"] == 3 and p["prompt"] == "Compare me" for p in compare)
            with page.expect_download() as downloaded:
                page.locator("#download-model").click()
            assert downloaded.value.suggested_filename == "tensornets-merged.safetensors"
            assert downloaded.value.path().read_bytes() == (run_root / historical / "merged.safetensors").read_bytes()

            # Federated IDs cannot collide with local aliases or another network.
            # Discover/select them locally, show a direct endpoint and remote token
            # placeholder, and never send a local secret or prompt to that endpoint.
            page.locator("#infer-run-select").select_option("all")
            selector.select_option(label="tensornets:merged · Alpha (remote)")
            assert page.locator("#infer-button").is_disabled()
            assert "https://alpha.test/v1" in page.locator("#infer-model-details").inner_text()
            assert "inference-browser-test" not in page.locator("#infer-model-details").inner_text()
            count = len([p for path, p in requests if path == "/api/inference/chat"])
            page.locator("#infer-prompt").fill("must not be forwarded")
            page.locator("#infer-prompt").press("Enter")
            assert len([p for path, p in requests if path == "/api/inference/chat"]) == count
            selector.select_option(label="tensornets:merged · Beta (remote)")
            assert "https://beta.test/v1" in page.locator("#infer-model-details").inner_text()
            selector.select_option(f"{active}:trunk")
            assert page.locator("#infer-button").is_enabled()
            assert page.locator("#infer-api-url").inner_text() == "http://tns.test/v1"
            page.locator("#infer-cfg-reset").click()
            assert page.locator("#infer-topp").input_value() == "1"
            assert page.locator("#infer-repeat").input_value() == "1"
            assert page.locator("#infer-stop").input_value() == ""
            page.set_viewport_size({"width":390,"height":844})
            page.wait_for_timeout(200)
            boxes=[page.locator(c).bounding_box() for c in (".infer-playground-card",".infer-config-card",".infer-manager-card",".infer-api-bar")]
            assert boxes[0]["y"] < boxes[1]["y"] < boxes[2]["y"] < boxes[3]["y"]
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
            assert any(path == "/api/federation/inference/models" for path, _ in requests)
            # A local variant is deletable only after its exact metadata is loaded.
            page.set_viewport_size({"width":1500,"height":940})
            page.locator("#infer-run-select").select_option(historical)
            selector.select_option(f"{historical}:merged")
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
            selector.select_option(f"{historical}:trunk")
            page.wait_for_function("document.querySelector('#infer-model-delete-reason').textContent.includes('dependent expert')")
            assert page.locator("#infer-model-delete").is_disabled()
            page.locator("#infer-run-select").select_option("all")
            selector.select_option(label="tensornets:merged · Alpha (remote)")
            assert page.locator("#infer-model-delete").is_hidden()
            assert not errors, errors
        finally:
            browser.close()
