"""Browser regression for unified Training Configuration and its shared APIs."""
from ui_navigation import open_compatibility_tool
import copy
import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BROWSER = os.environ.get("TNS_UI_BROWSER")
pytestmark = pytest.mark.skipif(not BROWSER, reason="Set TNS_UI_BROWSER to a compatible Chromium executable")


def test_studio_profiles_components_validation_registry_and_preview_only():
    playwright = pytest.importorskip("playwright.sync_api")
    import config
    spec = {
        "schema_version": 1, "backend": "tns-native", "topology": "trunk-expert",
        "model": {"arch_type": "classic", "d_model": 128, "n_layers": 2, "n_heads": 4,
                  "n_kv_heads": None, "ctx_len": 128, "ffn_mult": 4, "vocab_size": 256,
                  "grad_checkpointing": False},
        "tokenizer": {"type": "byte", "vocab_size": 256, "path": ""},
        "experts": [{"name": "small", "width": 64}, {"name": "large", "width": 128}],
    }
    effective = {"normalization": "layernorm", "activation": "gelu", "position_encoding": "learned",
                 "attention": "fused_qkv", "ffn_hidden": 512, "attention_bias": True,
                 "ffn_bias": True, "norm_eps": 1e-5, "embedding_std": .02,
                 "expert_normalization": "layernorm", "expert_activation": "gelu",
                 "expert_bias": True, "expert_zero_init": True, "router_bias": True}
    hf = {"schema_version": 1, "backend": "huggingface", "topology": "dense",
          "model": {"arch_type": "llama", "d_model": 4096}, "tokenizer": {}, "experts": []}
    profiles = [
        {"id": "native-classic", "label": "Native Classic", "backend": "tns-native",
         "topology": "trunk-expert", "trainable": True},
        {"id": "hf-llama", "label": "Llama Preview", "backend": "huggingface",
         "topology": "dense", "trainable": False},
    ]
    saved = {}
    revisions = {}
    requests = []
    applies = []
    errors = []
    training = config.default_training()
    for key in ("model", "tokenizer", "experts"):
        training[key] = copy.deepcopy(spec[key])
    training["tokenizer"]["path"] = "active-tokenizer.json"
    training["hyperparameters"]["train_val_split"] = .73
    preset = copy.deepcopy(training)
    preset["hyperparameters"]["steps"]["trunk"] = 17
    preset["hyperparameters"]["train_val_split"] = .95
    preset["model"]["grad_checkpointing"] = True
    preset["tokenizer"]["path"] = "preset-tokenizer.json"
    preset["corpus"]["source"] = "bundled"
    preset["preset"] = "sample-preset"
    preset_registry = [{"name": "sample-preset", "valid": True, "description": "Mock training preset", "training": preset}]

    def result(draft):
        trainable = draft.get("backend") == "tns-native" and draft.get("topology") == "trunk-expert"
        return {"spec": draft, "valid": True,
                "manifest": {"manifest_sha256": "a" * 64, "architecture_hash": "b" * 64,
                             "resolved_components": draft.get("model", {}).get("components", effective)},
                "estimate": {"trunk": 100000 if trainable else None, "experts": [1000, 2000] if trainable else [],
                             "router": 256 if trainable else None, "total": 103256 if trainable else None,
                             "fp32_bytes": 413024 if trainable else None, "adamw_fp32_bytes": 1239072 if trainable else None},
                "plan": {"trainable": trainable, "strategy": "trunk-expert-v1" if trainable else None,
                         "reason": "Supported" if trainable else "No compatible strategy registered",
                         "stages": [{"id": "trunk", "type": "train", "depends_on": []},
                                    {"id": "expert0", "type": "train", "depends_on": ["trunk"]},
                                    {"id": "expert1", "type": "train", "depends_on": ["trunk"]},
                                    {"id": "router", "type": "merge", "depends_on": ["expert0", "expert1"]}] if trainable else []}}

    with playwright.sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=BROWSER, headless=True,
                                     args=["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu"])
        try:
            page = browser.new_page(viewport={"width": 1500, "height": 940}, accept_downloads=True)
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            page.on("dialog", lambda dialog: dialog.accept())
            page.add_init_script("localStorage.setItem('tn','browser-test-token')")

            def send(route, data, status=200):
                route.fulfill(status=status, content_type="application/json", body=json.dumps(data, ensure_ascii=False))

            def serve(route):
                path = route.request.url.split("tns.test", 1)[-1].split("?", 1)[0]
                if path == "/":
                    return route.fulfill(status=200, content_type="text/html", body=(ROOT / "ui.html").read_bytes())
                if path.startswith("/assets/") and (ROOT / path.lstrip("/")).is_file():
                    mime = "text/css" if path.endswith(".css") else "application/javascript"
                    return route.fulfill(status=200, content_type=mime, body=(ROOT / path.lstrip("/")).read_bytes())
                if path == "/api/schema":
                    return send(route, config.schema_descriptor())
                if path == "/api/presets":
                    return send(route, {"presets": preset_registry})
                if path == "/api/training":
                    if route.request.method != "GET":
                        payload = route.request.post_data_json
                        applies.append(copy.deepcopy(payload))
                        for part in ("model", "tokenizer", "experts"):
                            if part == "experts":
                                training[part] = copy.deepcopy(payload["architecture"][part])
                            else:
                                training[part].update(payload["architecture"][part])
                        training["model"].update(payload["training"]["model"])
                        training["hyperparameters"].update(payload["training"]["hyperparameters"])
                        if "preset" in payload["training"]:
                            training["preset"] = payload["training"]["preset"]
                    return send(route, {"training": training, "arch_hash": "b" * 64})
                if path != "/api/arch":
                    return send(route, {"error": "unrelated UI endpoint offline"}, 503)
                data = route.request.post_data_json
                requests.append(copy.deepcopy(data))
                action, identifier = data["action"], data.get("id")
                if action == "list":
                    return send(route, {"profiles": profiles, "active": spec,
                                        "components": {"normalization": ["layernorm", "rmsnorm"], "activation": ["gelu", "swiglu"], "ffn_hidden": {"min": 4, "max": 262144}},
                                        "saved": [{"id": key, "label": key, "backend": val["spec"].get("backend"),
                                                   "revision": val["revision"], "trainable": result(val["spec"])["plan"]["trainable"]}
                                                  for key, val in saved.items()]})
                revision = None
                if action == "inspect":
                    if identifier and "@" in identifier:
                        profile, rev = identifier.split("@", 1)
                        revision = int(rev)
                        draft = revisions[profile][revision - 1]
                    elif identifier in saved:
                        draft = saved[identifier]["spec"]
                        revision = saved[identifier]["revision"]
                    else:
                        draft = hf if identifier == "hf-llama" else spec
                else:
                    draft = data.get("spec")
                if action == "validate" and draft.get("model", {}).get("d_model") == 127:
                    return send(route, {"error": "Embedding dimension must divide attention heads"}, 400)
                if action in ("create", "edit", "import"):
                    if "model_type" in draft:
                        draft = hf
                    revisions.setdefault(identifier, []).append(copy.deepcopy(draft))
                    revision = len(revisions[identifier])
                    saved[identifier] = {"spec": draft, "revision": revision}
                if action == "use" and not result(draft)["plan"]["trainable"]:
                    return send(route, {"error": "No compatible strategy"}, 400)
                info = result(draft)
                if revision is not None:
                    info["revision"] = revision
                return send(route, info)

            page.route("http://tns.test/**", serve)
            page.goto("http://tns.test/")
            open_compatibility_tool(page, 'training')
            page.wait_for_function("document.getElementById('arch-compatible').textContent === 'Trainable'")
            assert page.locator("#arch-estimates").get_by_text("103,256", exact=True).count() == 1
            assert "expert0 + expert1" in page.locator("#arch-topology-graph").inner_text()
            assert page.locator("#arch-use").is_enabled()
            assert page.locator("nav [data-page=architecture]").count() == 0
            assert page.locator("nav [data-page]:visible").count() == 5
            assert page.locator('[data-arch-path="model.vocab_size"]').count() == 0
            assert page.locator('[data-key="training.hyperparameters.train_val_split"]').count() == 0
            assert page.locator('[data-arch-path="tokenizer.path"]').count() == 0
            page.locator("#training-preset").select_option("sample-preset")
            page.wait_for_function("document.getElementById('arch-status').textContent.includes('into the draft')")
            assert page.locator("#training-dirty").is_visible()
            assert page.locator('[data-key="training.hyperparameters.steps.trunk"]').input_value() == "17"
            assert not applies
            assert training["tokenizer"]["path"] == "active-tokenizer.json"
            # One vocabulary editor keeps model and tokenizer dimensions synchronized.
            page.locator('[data-arch-path="tokenizer.type"]').select_option("bpe")
            vocab = page.locator('[data-arch-path="tokenizer.vocab_size"]')
            vocab.fill("1024")
            vocab.press("Tab")
            draft = json.loads(page.locator("#arch-json").input_value())
            assert draft["model"]["vocab_size"] == draft["tokenizer"]["vocab_size"] == 1024
            page.locator('[data-arch-path="tokenizer.type"]').select_option("byte")
            assert vocab.input_value() == "256"
            assert vocab.is_disabled()

            # Invalid dimensions are rejected by the shared API, never guessed in JS.
            dimension = page.locator('[data-arch-path="model.d_model"]')
            dimension.fill("127")
            dimension.press("Tab")
            assert page.locator("#arch-use").is_disabled()
            page.locator("#arch-analyze").click()
            page.wait_for_function("document.getElementById('arch-status').textContent.includes('divide')")
            assert page.locator("#arch-use").is_disabled()

            dimension.fill("128")
            dimension.press("Tab")
            page.locator("#arch-model-type").select_option("custom")
            page.wait_for_function("document.getElementById('arch-status').textContent.includes('components preserved')")
            draft = json.loads(page.locator("#arch-json").input_value())
            assert draft["model"]["components"]["normalization"] == "layernorm"
            assert draft["model"]["components"]["ffn_hidden"] == 512
            page.locator("#arch-component-details summary").click()
            page.locator('[data-arch-path="model.components.activation"]').select_option("swiglu")
            page.locator("#arch-analyze").click()
            page.wait_for_function("document.getElementById('arch-compatible').textContent === 'Trainable'")
            assert requests[-1]["spec"]["model"]["components"]["activation"] == "swiglu"
            page.locator("#arch-save-id").fill("jan-model")
            page.locator("#arch-create").click()
            page.wait_for_function("document.getElementById('arch-status').textContent === 'Saved jan-model.'")
            assert "jan-model" in saved
            page.locator("#arch-add-expert").click()
            page.locator("#arch-edit").click()
            page.wait_for_function("document.getElementById('arch-status').textContent.includes('new revision')")
            assert saved["jan-model"]["revision"] == 2
            assert len(saved["jan-model"]["spec"]["experts"]) == 3
            page.locator("#arch-revision").fill("1")
            page.locator("#arch-load-revision").click()
            page.wait_for_function("document.getElementById('arch-status').textContent === 'Loaded jan-model@1.'")
            assert len(json.loads(page.locator("#arch-json").input_value())["experts"]) == 2
            assert any(r.get("id") == "jan-model@1" for r in requests)
            page.locator("#arch-use").click()
            page.wait_for_function("document.getElementById('arch-status').textContent.includes('No job started')")
            assert len(applies) == 1
            assert applies[0]["training"]["hyperparameters"]["steps"]["trunk"] == 17
            assert applies[0]["training"]["model"]["grad_checkpointing"] is True
            assert "train_val_split" not in applies[0]["training"]["hyperparameters"]
            assert "path" not in applies[0]["architecture"]["tokenizer"]
            assert "grad_checkpointing" not in applies[0]["architecture"]["model"]
            assert training["hyperparameters"]["train_val_split"] == .73
            assert training["tokenizer"]["path"] == "active-tokenizer.json"
            assert not page.locator("#training-dirty").is_visible()
            with page.expect_download() as downloaded:
                page.locator("#arch-export").click()
            assert downloaded.value.suggested_filename == "jan-model.json"

            page.locator('[data-arch-profile="hf-llama"]').click()
            page.wait_for_function("document.getElementById('arch-compatible').textContent === 'Preview only'")
            assert page.locator("#arch-use").is_disabled()
            assert "Not estimated" in page.locator("#arch-estimates").inner_text()
            assert "No compatible strategy registered" in page.locator("#arch-plan-reason").inner_text()
            assert "No executable stages" in page.locator("#arch-topology-graph").inner_text()
            # Import ordinary Hugging Face config JSON into the shared architecture
            # draft, save using the same profile action; still preview-only.
            page.locator("#arch-json-details summary").click()
            page.locator("#arch-import-file").set_input_files({
                "name": "config.json", "mimeType": "application/json",
                "buffer": b'{"model_type":"llama","hidden_size":4096,"num_attention_heads":32,"num_hidden_layers":32,"max_position_embeddings":2048,"vocab_size":32000}',
            })
            page.wait_for_function("document.getElementById('arch-status').textContent.includes('Local JSON loaded')")
            page.locator("#arch-save-id").fill("imported-llama")
            page.locator("#arch-create").click()
            page.wait_for_function("document.getElementById('arch-status').textContent === 'Saved imported-llama.'")
            assert saved["imported-llama"]["spec"]["backend"] == "huggingface"
            assert page.locator("#arch-use").is_disabled()
            # Navigation does not discard draft or fake compatibility.
            open_compatibility_tool(page, 'overview')
            open_compatibility_tool(page, 'training')
            assert page.locator("#arch-use").is_disabled()
            page.set_viewport_size({"width": 900, "height": 900})
            page.wait_for_function("document.querySelector('.arch-studio').scrollWidth <= document.querySelector('#page-training').clientWidth + 2")
            assert not errors, errors
        finally:
            browser.close()


def test_studio_actual_coordinator_api(tmp_path,monkeypatch):
    playwright=pytest.importorskip("playwright.sync_api")
    import config,server,server_state,architecture
    state=tmp_path/".tensornets";state.mkdir()
    for k,v in {"ROOT":tmp_path,"STATE":state,"CONFIG":state/"config.json","CONFIG_V1_BAK":state/"config.json.v1.bak","PRESETS_DIR":state/"presets"}.items():
        monkeypatch.setattr(config,k,v)
    cfg=config.defaults();cfg["training"]["model"].update(d_model=32,n_layers=2,n_heads=4,ctx_len=32)
    cfg["training"]["hyperparameters"]["train_val_split"]=.83
    cfg["training"]["tokenizer"]["path"]="active-tokenizer.json"
    cfg["training"]=config.validate_training(cfg["training"])
    for k,v in {"ROOT":tmp_path,"RUN":tmp_path/"run","settings":cfg,"active":{},"jobs":{},"pipeline":None,"merge_running":False,"active_run_id":None}.items():
        monkeypatch.setattr(server_state,k,v)
    (tmp_path/"run").mkdir()
    hdr={"X-Token":server_state.TOKEN};client=server.app.test_client();errors=[]
    with playwright.sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=BROWSER,headless=True,args=["--no-sandbox","--disable-dev-shm-usage","--disable-gpu"])
        try:
            page=browser.new_page(viewport={"width":1500,"height":920})
            page.on("pageerror",lambda e:errors.append(str(e)))
            page.on("dialog",lambda d:d.accept())
            page.add_init_script("localStorage.setItem('tn','browser-test-token')")
            def serve(route):
                path=route.request.url.split("tns.test",1)[-1].split("?",1)[0]
                if path=="/":
                    return route.fulfill(status=200,content_type="text/html",body=(ROOT/"ui.html").read_bytes())
                if path.startswith("/assets/") and (ROOT/path.lstrip("/")).is_file():
                    mime="text/css" if path.endswith(".css") else "application/javascript" if path.endswith(".js") else "image/svg+xml"
                    return route.fulfill(status=200,content_type=mime,body=(ROOT/path.lstrip("/")).read_bytes())
                if path in ("/api/arch", "/api/training", "/api/presets", "/api/schema"):
                    reply=client.get(path,headers=hdr) if route.request.method=="GET" else client.post(path,headers=hdr,json=route.request.post_data_json)
                    return route.fulfill(status=reply.status_code,content_type="application/json",body=reply.data)
                return route.fulfill(status=503,content_type="application/json",body='{"error":"unrelated UI endpoint offline"}')
            page.route("http://tns.test/**",serve);page.goto("http://tns.test/")
            open_compatibility_tool(page, 'training')
            page.wait_for_function("document.getElementById('arch-compatible').textContent === 'Trainable'")
            page.locator("#arch-model-type").select_option("custom")
            page.wait_for_function("document.getElementById('arch-status').textContent.includes('components preserved')")
            page.locator("#arch-component-details summary").click()
            page.locator('[data-arch-path="model.components.activation"]').select_option("swiglu")
            page.locator("#arch-analyze").click()
            page.wait_for_function("document.getElementById('arch-compatible').textContent === 'Trainable'")
            page.locator("#arch-save-id").fill("real-browser-design")
            page.locator("#arch-create").click()
            page.wait_for_function("document.getElementById('arch-status').textContent === 'Saved real-browser-design.'")
            page.locator('[data-key="training.hyperparameters.steps.trunk"]').fill("21")
            page.locator("nav [data-page=data]").click()
            open_compatibility_tool(page, 'training')
            page.wait_for_function("document.getElementById('arch-use').disabled === false")
            assert page.locator('[data-key="training.hyperparameters.steps.trunk"]').input_value()=="21"
            assert page.locator("#training-dirty").is_visible()
            page.locator("#arch-use").click()
            page.wait_for_function("document.getElementById('arch-status').textContent.includes('No job started')")
            actual=architecture.from_training(server_state.settings["training"])
            assert actual["model"]["arch_type"]=="custom"
            assert actual["model"]["components"]["activation"]=="swiglu"
            assert server_state.settings["training"]["hyperparameters"]["steps"]["trunk"]==21
            assert server_state.settings["training"]["hyperparameters"]["train_val_split"]==.83
            assert server_state.settings["training"]["tokenizer"]["path"]=="active-tokenizer.json"
            saved_spec=client.post("/api/arch",headers=hdr,json={"action":"inspect","id":"real-browser-design@1"}).get_json()["spec"]
            assert architecture.manifest(saved_spec)==architecture.manifest(actual)
            assert not server_state.jobs and not errors
        finally:browser.close()
