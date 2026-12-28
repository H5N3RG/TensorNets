"""One authoritative inference model selector, exercised against actual checkpoints."""
import json
import os
import shlex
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
                path = route.request.url.split("tns.test", 1)[-1].split("?", 1)[0]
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
                if path in ("/v1/models", "/v1/chat/completions", "/api/infer", "/api/model"):
                    method = route.request.method
                    payload = route.request.post_data_json if method == "POST" else None
                    requests.append((path, payload))
                    res = client.open(path, method=method, headers={"X-Token": server_state.TOKEN}, json=payload)
                    return route.fulfill(status=res.status_code, headers=dict(res.headers), body=res.get_data())
                return route.fulfill(status=503, content_type="application/json", body='{"error":"unrelated UI endpoint offline"}')
            page.route("http://tns.test/**", serve)
            page.goto("http://tns.test/")
            page.locator("nav [data-page=inference]").click()
            page.wait_for_function("document.querySelector('#infer-model').options.length >= 5")
            selector = page.locator("#infer-model")
            assert page.locator("#page-inference select").count() == 2  # model and run filter
            assert page.locator("#infer-play-model, #infer-model-cards, #infer-topp").count() == 0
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
            snippet = page.locator("#infer-api-curl").inner_text()
            args = shlex.split(snippet.replace("\\\n", ""))
            example = json.loads(args[args.index("-d") + 1])
            assert example["model"] == f"{historical}:merged"
            assert example["messages"][0]["content"] == "Jan's $test system"
            assert example["max_tokens"] == 3 and example["top_k"] == 4
            assert "top_p" not in example
            page.locator("#infer-prompt").fill("Hello TensorNets")
            page.locator("#infer-button").click()
            page.wait_for_function("document.getElementById('infer-status').textContent === 'Done.'")
            sent = [p for path, p in requests if path == "/v1/chat/completions"][-1]
            assert sent["model"] == f"{historical}:merged"
            assert {k: sent[k] for k in ("temperature", "max_tokens", "top_k", "seed")} == {
                "temperature": 0, "max_tokens": 3, "top_k": 4, "seed": 17,
            }
            assert sent["messages"][0]["role"] == "system"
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
            assert downloaded.value.path().read_bytes() == (run_root / active / "merged.safetensors").read_bytes()

            # Federated IDs cannot collide with local aliases or another network.
            # Discover/select them locally, show a direct endpoint and remote token
            # placeholder, and never send a local secret or prompt to that endpoint.
            page.locator("#infer-run-select").select_option("all")
            selector.select_option(label="tensornets:merged · Alpha (remote)")
            assert page.locator("#infer-button").is_disabled()
            assert page.locator("#infer-api-url").inner_text() == "https://alpha.test/v1/chat/completions"
            assert "$REMOTE_TENSORNETS_TOKEN" in page.locator("#infer-api-curl").inner_text()
            assert "inference-browser-test" not in page.locator("#infer-api-curl").inner_text()
            count = len([p for path, p in requests if path == "/v1/chat/completions"])
            page.locator("#infer-prompt").fill("must not be forwarded")
            page.locator("#infer-prompt").press("Enter")
            assert len([p for path, p in requests if path == "/v1/chat/completions"]) == count
            selector.select_option(label="tensornets:merged · Beta (remote)")
            assert page.locator("#infer-api-url").inner_text() == "https://beta.test/v1/chat/completions"
            selector.select_option(f"{active}:trunk")
            assert page.locator("#infer-button").is_enabled()
            assert "$TENSORNETS_TOKEN" in page.locator("#infer-api-curl").inner_text()
            assert any(path == "/api/federation/inference/models" for path, _ in requests)
            assert not errors, errors
        finally:
            browser.close()
