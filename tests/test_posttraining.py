"""Real tiny CPU posttraining jobs through the coordinator and worker contracts."""
from ui_navigation import open_compatibility_tool
import copy
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pytest
import torch

import config
import core
import inference
import tokenizer
import architecture
import posttraining_data


def setup(tmp_path,monkeypatch):
    import server,server_state as state,server_corpus,server_preprocessing
    coord=tmp_path/"coord";coord.mkdir();run=coord/"run";run.mkdir();s=coord/".tensornets";s.mkdir()
    for k,v in {"ROOT":coord,"STATE":s,"CONFIG":s/"config.json","PRESETS_DIR":s/"presets"}.items():monkeypatch.setattr(config,k,v)
    cfg=config.defaults();cfg["roles"]["coordinator"]=True
    cfg["workers"]={"worker":{"enabled":True,"slot":None}}
    for k,v in {"ROOT":coord,"RUN":run,"settings":cfg,"active":{},"jobs":{},"preparing_jobs":{},"pipeline":None,
                "merge_running":False,"active_run_id":None,"nodes":{"worker":{"seen":time.time(),"protocol":13,"device":"cpu",
                "capabilities":{"protocol":13,"transformers_version":"5.27.1","peft_version":"0.22.0","backend":"cpu"}}}}.items():
        monkeypatch.setattr(state,k,v)
    config.save(cfg)
    monkeypatch.setattr(server_corpus,"_peers",{})
    monkeypatch.setattr(server_preprocessing,"_active",{})
    t=config.operator_default_training();t["model"].update(arch_type="qwen3",d_model=32,n_layers=1,n_heads=2,n_kv_heads=1,ctx_len=32,ffn_mult=2,vocab_size=512)
    t["tokenizer"].update(type="bpe",vocab_size=512,path="")
    t=config.validate_training(t)
    tok=tokenizer.BPETokenizer.train_texts(["Question: number of apples. User: How many? Assistant: two. "+str(i) for i in range(120)],vocab_size=512)
    parent=run/"base";parent.mkdir();tok.save(parent/"tokenizer.json");model=core.ModelFactory(t).create("trunk")
    pin=architecture.manifest_for_training(t);(parent/"architecture-manifest.json").write_text(json.dumps(pin))
    (parent/"run.json").write_text(json.dumps({"run_id":"base","training":t,"architecture_manifest_sha256":pin["manifest_sha256"],"created_at":"20261231T000000Z"}))
    inference.export_merged(parent/"merged.safetensors",model,[],[],None,training=t,run_id="base",tokenizer_sha256=tok.sha256())
    library=coord/"training_data";library.mkdir()
    rows=[{"prompt":f"How many apples number {i}?","completion":"Two."} for i in range(200)]
    (library/"dialogues.jsonl").write_text("".join(json.dumps(x)+"\n" for x in rows))
    (library/"text.txt").write_text("The child ate two apples. Every day there is new fruit. "*500)
    return server,state,parent,tok,t


def test_mask():
    tok=tokenizer.BPETokenizer.train_texts(["User: Count the apples\nAssistant: Two."]*20,vocab_size=512)
    row={"prompt":"Count the apples","completion":"Two."}
    prompt,arr,n=posttraining_data.encode_row(row,tok,32,512)
    assert prompt=="User: Count the apples\nAssistant:"
    x,y=arr
    start=len(tok.encode(prompt))-1
    assert (y[:start]==-100).all()
    assert tok.decode(y[start:n]) .strip()=="Two."
    assert y[n-1]==tok.eos_id and (y[n:]==-100).all()
    assert len(x)==32


@pytest.mark.parametrize("objective,update",[("sft","full"),("sft","lora"),("continued","full"),("continued","lora")])
def test_real_posttraining(tmp_path,monkeypatch,objective,update):
    server,state,parent,tok,t=setup(tmp_path,monkeypatch)
    import server_posttraining as post,server_preprocessing,prepared_peer,preprocessing_worker,posttraining_worker,server_agent
    original=(parent/"merged.safetensors").read_bytes()
    peer=prepared_peer.Peer("http://127.0.0.1:8700",tmp_path/"worker"/".tensornets")
    client=server.app.test_client();hdr={"X-Token":state.TOKEN}
    caps=state.nodes["worker"]["capabilities"]
    protocol=18 if objective=="continued" else 13
    state.nodes["worker"]["protocol"]=protocol;caps["protocol"]=protocol
    def invoke(path,body=None):
        with server.app.test_client() as c:
            r=c.get(path,headers=hdr) if body is None else c.post(path,headers=hdr,json=body)
            assert r.status_code==200,(path,r.data)
            return r.data
    def download(path,out,size):
        raw=invoke(path);assert len(raw)==size;out.write(raw)
    def poll():
        return json.loads(invoke("/api/poll",{"name":"worker","protocol":protocol,"capabilities":caps,"device":"cpu","corpus_peer":peer.advertise()}))
    try:
        # Only the shared central dataset library; no second upload path.
        assert any(x["ref"]=="file:dialogues.jsonl" for x in client.get("/api/data/library",headers=hdr).json["files"])
        cfg=post.save({"base_model":"base:merged","dataset":"file:dialogues.jsonl" if objective=="sft" else "file:text.txt",
                "objective":objective,"update":update,"steps":2,"batch_size":2,"rank":2,"alpha":4,
                "lr":.003,"val_ratio":.2,"token_budget":2048,"eval_rounds":2,"eval_batch_size":2,"worker":"worker"})
        assert state.active_run_id is None
        before=copy.deepcopy(state.settings["training"])
        assert not post.preflight()["ready"]
        receipt=client.post("/api/posttraining",headers=hdr,json={"action":"prepare"})
        assert receipt.status_code==200,receipt.data
        task=poll()["preprocessing_job"];assert task
        preprocessing_worker.run(task,peer,invoke,download)
        assert post.preflight()["ready"],post.preflight()
        start=client.post("/api/posttraining",headers=hdr,json={"action":"start"})
        assert start.status_code==200,start.data
        job=poll()["job"];assert job["type"]=="posttrain"
        def upload(path,file):
            r=client.post(path,headers={**hdr,"X-TNS-Event-Id":job["event_id"]},data=file.read_bytes())
            assert r.status_code==200,(path,r.data)
        if update=="lora":
            import node,threading
            from types import SimpleNamespace
            from werkzeug.serving import make_server
            http=make_server("127.0.0.1",0,server.app,threaded=True)
            th=threading.Thread(target=http.serve_forever,daemon=True);th.start()
            monkeypatch.setattr(node,"a",SimpleNamespace(server="http://127.0.0.1:"+str(http.server_port),name="worker",precision="fp32"))
            monkeypatch.setattr(node,"dev","cpu");monkeypatch.setattr(node,"_prepared_peer",peer)
            monkeypatch.setenv("TN_TOKEN",state.TOKEN)
            monkeypatch.delenv("TN_PEER_ID",raising=False);monkeypatch.delenv("TN_PEER_SECRET",raising=False)
            try:r=node.run(job)
            finally:http.shutdown();th.join(timeout=3)
        else:
            r=posttraining_worker.run(job,peer,invoke,download,"cpu","worker","fp32",upload)
        child=state.RUN/job["run_id"]
        invoke("/api/job-done",{"name":"worker","job_id":job["job_id"],"event_id":job["event_id"]})
        assert (child/"merged.safetensors").is_file()
        assert (parent/"merged.safetensors").read_bytes()==original
        assert state.active_run_id is None and state.settings["training"]==before
        assert not (child/"posttrain-base.safetensors").exists()
        assert (child/"adapter.zip").is_file()==(update=="lora")
        if update=="lora":assert r["trainable_parameters"]<core.count_parameters(t)["total"]
        assert (child/"tokenizer.json").read_bytes()==(parent/"tokenizer.json").read_bytes()
        result=inference.generate(child,"merged","User: How many?\nAssistant:",max_bytes=3,temperature=0)
        assert result["generated_tokens"]>=0
        import job_events
        assert job_events.get(job["event_id"])["status"]=="completed"
        assert json.loads((child/"eval.json").read_text())["before_loss"]==r["before_loss"]
        if update=="lora":
            adapter=client.get("/api/inference/adapters",headers=hdr).json["adapters"][0]
            assert adapter["base_available"] and adapter["merged_available"]
            compose=client.post("/api/inference/adapters",headers=hdr,json={"run_id":job["run_id"]})
            assert compose.status_code==200,compose.data
            terminal=_wait_job(compose.json["event_id"])
            assert terminal["status"]=="completed",terminal
            composed=state.RUN/compose.json["run_id"]
            cm,*_=inference.load_merged_with_meta(composed/"merged.safetensors")
            trained,*_=inference.load_merged_with_meta(child/"merged.safetensors")
            x=torch.tensor([[2,3,4]])
            torch.testing.assert_close(cm(x),trained(x))
            r=client.delete("/api/inference/adapters",headers=hdr,json={"run_id":job["run_id"],"revision":adapter["revision"]})
            assert r.status_code==200 and (child/"merged.safetensors").is_file()

    finally:peer.close()


def _wait_job(eid,timeout=15):
    import job_events
    end=time.monotonic()+timeout
    while time.monotonic()<end:
        row=job_events.get(eid)
        if row and row["status"] in ("completed","failed"):return row
        time.sleep(.05)
    raise AssertionError("Job did not reach terminal state")


def test_external_imports(tmp_path,monkeypatch):
    server,state,parent,tok,t=setup(tmp_path,monkeypatch)
    import server_model_import as mi
    from safetensors.torch import save_file
    import shutil
    client=server.app.test_client();hdr={"X-Token":state.TOKEN}
    imports=mi.root();imports.mkdir()
    folder=imports/"tns-export";folder.mkdir()
    shutil.copyfile(parent/"merged.safetensors",folder/"external.safetensors")
    shutil.copyfile(parent/"tokenizer.json",folder/"tokenizer.json")
    assert client.get("/api/inference/imports",headers=hdr).json["folders"][0]["folder"]=="tns-export"
    assert client.post("/api/inference/imports",headers=hdr,json={"folder":"../base"}).status_code==400
    r=client.post("/api/inference/imports",headers=hdr,json={"folder":"tns-export"})
    assert r.status_code==200,r.data
    done=_wait_job(r.json["event_id"]);assert done["status"]=="completed",done
    assert (state.RUN/r.json["run_id"]/"merged.safetensors").exists()
    # Actual HF Qwen3 with independent attention head dimension and tied embeddings,
    # strict load and exact logits after the TNS conversion.
    t=copy.deepcopy(t)
    t["model"]["qwen3"]={"head_dim":24,"intermediate_size":72,"rope_theta":1000000.0,"rms_norm_eps":1e-6,"tie_word_embeddings":True}
    t=config.validate_training(t)
    m=core.ModelFactory(t).create("trunk").eval()
    folder=imports/"hf";folder.mkdir()
    m.model.config.eos_token_id=tok.eos_id
    m.model.save_pretrained(folder,safe_serialization=True,max_shard_size="20KB")
    assert (folder/"model.safetensors.index.json").exists()
    tok.save(folder/"tokenizer.json")
    r=client.post("/api/inference/imports",headers=hdr,json={"folder":"hf"})
    assert r.status_code==200,r.data
    done=_wait_job(r.json["event_id"]);assert done["status"]=="completed",done
    child=state.RUN/r.json["run_id"]
    loaded,_,_,_,resolved,_=inference.load_merged_with_meta(child/"merged.safetensors")
    x=torch.tensor([[3,4,5]])
    torch.testing.assert_close(m(x),loaded(x),rtol=0,atol=0)
    assert sum(p.numel() for p in loaded.parameters())==core.count_parameters(resolved)["total"]
    assert state.active_run_id is None
    # Incompatible EOS is rejected as a failed job without publishing a model.
    bad=imports/"bad-eos";shutil.copytree(folder,bad)
    cfg=json.loads((bad/"config.json").read_text())
    cfg["eos_token_id"]=1+tok.eos_id
    (bad/"config.json").write_text(json.dumps(cfg))
    r=client.post("/api/inference/imports",headers=hdr,json={"folder":"bad-eos"})
    done=_wait_job(r.json["event_id"])
    assert done["status"]=="failed" and "EOS" in done["message"]
    assert not (state.RUN/r.json["run_id"]).exists()


def test_harness_actions(tmp_path,monkeypatch):
    server,state,parent,tok,t=setup(tmp_path,monkeypatch)
    import server_agent,agent_tns
    call=lambda c:server_agent._agent_tool_tns({"command":c})
    res=call("""tns posttrain config --json '{"base_model":"base:merged","dataset":"file:dialogues.jsonl","steps":2}'""")
    assert res["base_model"]=="base:merged"
    assert call("tns posttrain get")["config"]["steps"]==2
    assert call("tns posttrain preflight")["ready"] is False
    assert call("tns model imports")["folders"]==[]
    assert call("tns model adapters")["adapters"]==[]
    assert agent_tns.classify_tns_command("tns posttrain start")["mode"]=="write"
    assert agent_tns.classify_tns_command("tns model compose base")["mode"]=="write"


def test_posttraining_browser(tmp_path,monkeypatch):
    import os
    BROWSER=os.environ.get("TNS_UI_BROWSER")
    if not BROWSER:pytest.skip("Set TNS_UI_BROWSER")
    playwright=pytest.importorskip("playwright.sync_api")
    import server_posttraining as post
    server,state,parent,tok,t=setup(tmp_path,monkeypatch)
    # This fixture represents an already configured instance. The first-run
    # wizard is tested separately and must not race the posttraining controls.
    state.settings["setup_completed"]=True
    config.save(state.settings)
    client=server.app.test_client();hdr={"X-Token":state.TOKEN}
    root=Path(__file__).resolve().parents[1]
    errors=[]
    with playwright.sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=BROWSER,headless=True,args=["--no-sandbox","--disable-dev-shm-usage","--disable-gpu"])
        try:
            page=browser.new_page(viewport={"width":1500,"height":920})
            page.on("pageerror",lambda e:errors.append(str(e)))
            page.add_init_script("localStorage.setItem('tn','browser-test-token')")
            def route(r):
                from urllib.parse import urlsplit
                url=urlsplit(r.request.url)
                if url.path=="/":return r.fulfill(status=200,content_type="text/html",body=(root/"ui.html").read_bytes())
                if url.path.startswith("/assets/") and (root/url.path.lstrip("/")).is_file():
                    mime="application/javascript" if url.path.endswith(".js") else "text/css" if url.path.endswith(".css") else "image/svg+xml"
                    return r.fulfill(status=200,content_type=mime,body=(root/url.path.lstrip("/")).read_bytes())
                if url.path=="/api/state":state.nodes["worker"]["seen"]=time.time()
                full=url.path+("?"+url.query if url.query else "")
                kwargs={}
                if r.request.method in ("POST","PUT","DELETE"):
                    try:kwargs["json"]=r.request.post_data_json
                    except Exception:pass
                res=client.open(full,method=r.request.method,headers=hdr,**kwargs)
                return r.fulfill(status=res.status_code,content_type=res.content_type,body=res.data)
            page.route("http://tns.test/**",route)
            page.goto("http://tns.test")
            open_compatibility_tool(page, 'posttraining')
            page.wait_for_function("document.querySelector('#post-base_model option[value=\"base:merged\"]')")
            page.locator("#post-base_model").select_option("base:merged")
            page.locator("#post-dataset").select_option("file:dialogues.jsonl")
            page.locator("#post-update").select_option("lora")
            assert page.locator("#post-lora").is_visible()
            page.locator("#post-steps").fill("3")
            page.locator("#post-save").click()
            page.wait_for_function("document.getElementById('post-status').textContent.includes('saved')")
            assert post.load()["steps"]==3 and post.load()["update"]=="lora"
            page.locator("#post-preflight").click()
            page.wait_for_function("document.getElementById('post-status').textContent.includes('preparation')")
            page.locator("#post-to-prep").click()
            assert page.locator("#prep-pipeline").input_value()=="posttraining"
            page.locator("#prep-start").click()
            page.wait_for_function("document.getElementById('prep-status').textContent.includes('queued')")
            assert post.prep_status()["status"]=="queued"
            page.locator("#prep-cancel").click()
            page.wait_for_function("document.getElementById('prep-status').textContent.includes('cancelled')")
            assert not errors,errors
        finally:browser.close()
