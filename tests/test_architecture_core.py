"""Contract, immutable registry, real custom pipeline and legacy compatibility."""
import copy
import io
import json
import time
from types import SimpleNamespace
from pathlib import Path

import pytest
import torch

import architecture
import config
import core
import inference
import node
import server_agent
import server_state
import server_training
from test_harness_pipeline_wait import isolated  # pytest fixture


def tiny(profile="custom"):
    t=config.default_training()
    t["model"].update(arch_type=profile,d_model=32,n_layers=2,n_heads=4,n_kv_heads=2 if profile!="classic" else None,ctx_len=16)
    t["experts"]=[{"name":"one","width":24},{"name":"two","width":40}]
    if profile=="custom":
        t["model"]["components"]={"normalization":"layernorm","activation":"relu","position_encoding":"rope",
           "attention":"gqa","norm_eps":1e-4,"ffn_hidden":47,"attention_bias":True,"ffn_bias":False,
           "rope_theta":500000,"rope_scale":2,"embedding_std":.03,"expert_normalization":"rmsnorm",
           "expert_activation":"swiglu","expert_bias":True,"router_bias":False,
           "layer_overrides":{"1":{"activation":"silu","ffn_hidden":29,"normalization":"rmsnorm"}}}
    return config.validate_training(t)


@pytest.mark.parametrize("profile",["classic","modern","custom"])
def test_factory_count_and_hash(profile):
    t=tiny(profile); m=architecture.manifest_for_training(t);f=core.ModelFactory(t,m)
    baseline=f.create("baseline")
    trunk,experts,router=f.parts(baseline)
    est=architecture.estimate(architecture.from_training(t))
    assert est["total"]==sum(p.numel() for p in baseline.parameters())
    assert est["trunk"]==sum(p.numel() for p in trunk.parameters())
    assert est["experts"]==[sum(p.numel() for p in e.parameters()) for e in experts]
    assert est["router"]==sum(p.numel() for p in router.parameters())
    x=torch.randint(0,256,(1,8));y=f.forward(trunk,x,experts,router)
    assert y.shape==(1,8,256) and torch.isfinite(y).all()
    y.mean().backward()
    assert trunk.tok.weight.grad is not None
    changed=copy.deepcopy(t);changed["model"]["grad_checkpointing"]=True;changed["tokenizer"]["path"]="somewhere.json"
    assert architecture.manifest_for_training(changed)==m
    if profile=="custom":
        altered=copy.deepcopy(t);altered["model"]["components"]["rope_theta"]*=2
        assert config.arch_hash(altered)!=config.arch_hash(t)
        with pytest.raises(ValueError):architecture.verify_manifest(altered,m)


def test_legacy_checkpoint_keeps_state_layout_and_old_hash(tmp_path):
    for profile in ("classic","modern"):
        t=tiny(profile);m=core.Trunk(t);spec=config.arch_spec(t)
        assert "components" not in spec["model"]
        b=io.BytesIO()
        torch.save({"format":core.CHECKPOINT_FORMAT,"kind":"trunk","slot":None,"run_id":"legacy-test",
                    "arch_hash":config.arch_hash(t),"training":spec,"state_dict":m.state_dict()},b)
        restored=core.unpack(core.ModelFactory(t).create("trunk"),b.getvalue(),expected_training=t)
        x=torch.tensor([[1,2,3]])
        torch.testing.assert_close(core.logits(m,x),core.logits(restored,x))


def test_custom_shape_validation_and_no_allocation(monkeypatch):
    s=architecture.from_training(tiny())
    bad=copy.deepcopy(s);bad["model"]["components"]["attention"]="fused_qkv"
    with pytest.raises(ValueError,match="Fused QKV"):architecture.detail(bad)
    bad=copy.deepcopy(s);bad["model"]["components"]["layer_overrides"]={"9":{"activation":"relu"}}
    with pytest.raises(ValueError,match="index"):architecture.detail(bad)
    bad=copy.deepcopy(s);bad["model"]["components"]["arbitrary_plugin"]="os.system"
    with pytest.raises(ValueError,match="Unknown"):architecture.detail(bad)
    # Large architecture estimate is pure arithmetic, never materializes weights.
    s["model"].update(d_model=4096,n_heads=32,n_kv_heads=8,n_layers=32,ctx_len=2048)
    s["model"]["components"]["ffn_hidden"]=11008
    monkeypatch.setattr(core,"Trunk",lambda *_:pytest.fail("Unexpected tensor allocation"))
    report=architecture.detail(s)
    assert report["estimate"]["total"]>1_000_000_000
    assert report["plan"]["stages"][1]["depends_on"]==["trunk"]


def _temp_registry(tmp_path,monkeypatch):
    monkeypatch.setattr(server_state,"ROOT",tmp_path)
    state=tmp_path/".tensornets";state.mkdir(exist_ok=True)
    for k,v in {"ROOT":tmp_path,"STATE":state,"CONFIG":state/"config.json","CONFIG_V1_BAK":state/"config.json.v1.bak","PRESETS_DIR":state/"presets"}.items():
        monkeypatch.setattr(config,k,v)


def test_registry_api_versions_hf_preview_and_harness(isolated,tmp_path,monkeypatch):
    client,h=isolated;_temp_registry(tmp_path,monkeypatch)
    def call(action,**kw):
        r=client.post("/api/arch",headers=h,json={"action":action,**kw})
        assert r.status_code==200,r.get_json()
        return r.get_json()
    assert client.post("/api/arch",json={"action":"list"}).status_code==403
    listing=call("list");assert {"native-dense","qwen3-dense-20m","qwen3-dense-95m","flexolmo-coordinated","hf-llama"}<={r["id"] for r in listing["profiles"]}
    assert all(r["topology"]!="trunk-expert" for r in listing["profiles"])
    for retired in ("native-classic","native-modern","native-custom"):
        assert client.post("/api/arch",headers=h,json={"action":"inspect","id":retired}).status_code==400
    spec=architecture.from_training(tiny())
    a=call("create",id="my-design",spec=spec);assert a["revision"]==1
    modified=copy.deepcopy(spec);modified["model"]["components"]["ffn_hidden"]=67
    b=call("edit",id="my-design",spec=modified);assert b["revision"]==2
    assert call("inspect",id="my-design@1")["manifest"]==a["manifest"]
    assert call("inspect",id="my-design")["manifest"]==b["manifest"]
    assert call("export",id="my-design")["spec"]==b["spec"]
    assert client.post("/api/arch",headers=h,json={"action":"create","id":"my-design","spec":spec}).status_code==400
    assert client.post("/api/arch",headers=h,json={"action":"create","id":"../../bad","spec":spec}).status_code==400
    hf=call("import",id="llama-example",spec={"model_type":"llama","hidden_size":512,"num_hidden_layers":6,"num_attention_heads":8,
             "num_key_value_heads":2,"max_position_embeddings":2048,"vocab_size":32000,"auto_map":{"AutoModel":"evil.py"}})
    assert not hf["plan"]["trainable"] and hf["estimate"]["total"] is None
    assert "auto_map" not in hf["spec"]["hf_config"]
    assert client.post("/api/arch",headers=h,json={"action":"use","id":"llama-example"}).status_code==400
    corpus=copy.deepcopy(server_state.settings["training"]["corpus"]);hp=copy.deepcopy(server_state.settings["training"]["hyperparameters"])
    active=call("use",id="my-design")
    assert active["activated"] and architecture.manifest_for_training(server_state.settings["training"])==b["manifest"]
    assert server_state.settings["training"]["corpus"]==corpus and server_state.settings["training"]["hyperparameters"]==hp
    # Harness runs exactly the same API validator and gets the same manifest.
    got=server_agent._agent_tool_tns({"command":"tns arch inspect my-design"})
    assert got["manifest"]==b["manifest"]


def test_custom_real_pipeline_checkpoint_manifest_and_inference(isolated,tmp_path,monkeypatch):
    client,h=isolated;_temp_registry(tmp_path,monkeypatch)
    spec=architecture.from_training(tiny())
    result=client.post("/api/arch",headers=h,json={"action":"use","spec":spec})
    assert result.status_code==200,result.get_json()
    bad=client.post("/api/start",headers=h,json={"type":"trunk","node":"worker-a","steps":2})
    assert bad.status_code==409 and "protocol 4" in bad.get_json()["error"]
    client.post("/api/poll",headers=h,json={"name":"worker-a","protocol":4,"device":"cpu"})
    started=server_training.start_pipeline(steps=2)
    rid=started["run_id"];rdir=server_state.RUN/rid
    assert (rdir/"architecture-manifest.json").is_file()
    pinned=json.loads((rdir/"architecture-manifest.json").read_text())
    assert pinned==result.get_json()["manifest"]
    monkeypatch.setattr(node,"a",SimpleNamespace(name="worker-a",server="http://local",precision="fp32"))
    monkeypatch.setattr(node,"dev","cpu");monkeypatch.setattr(node,"worker_swarm",lambda _:None)
    def worker_call(route,body=None):
        headers=dict(h)
        if node._upload_event.get():headers["X-TNS-Event-Id"]=node._upload_event.get()
        if body is None:r=client.get(route,headers=headers)
        elif isinstance(body,dict):r=client.post(route,json=body,headers=headers)
        else:r=client.post(route,data=body,headers=headers)
        assert r.status_code==200,r.data
        return r.data
    monkeypatch.setattr(node,"call",worker_call)
    for label in ("trunk","expert0","expert1"):
        job=client.post("/api/poll",headers=h,json={"name":"worker-a","protocol":4,"device":"cpu"}).get_json()["job"]
        assert job and job["architecture_manifest"]==pinned
        assert (f"expert{job['slot']}" if job["type"]=="expert" else job["type"])==label
        if label=="trunk":
            invalid={**job,"architecture_manifest":{**pinned,"manifest_sha256":"0"*64}}
            with pytest.raises(ValueError,match="manifest"):node.run(invalid)
        node.run(job)
        meta,_=core.inspect_checkpoint_file(rdir/(label+".pt"))
        assert meta["architecture_manifest_sha256"]==pinned["manifest_sha256"]
        d=client.post("/api/job-done",headers=h,json={"name":"worker-a","job_id":job["job_id"],"event_id":job["event_id"]})
        assert d.status_code==200
    end=time.monotonic()+20
    while time.monotonic()<end and server_training.pipeline_snapshot()["status"]=="running":time.sleep(.03)
    assert server_training.pipeline_snapshot()["status"]=="completed",server_training.pipeline_snapshot()
    tr,experts,rtr,slots=inference.load_variant(rdir,"merged")
    assert torch.isfinite(core.logits(tr,torch.tensor([[1,2,3]]),experts,rtr)).all()
    # Full custom assembly with two accepted experts exercises configured router.
    t=server_training.load_run_meta(rid)["training"];factory=core.ModelFactory(t,pinned);m=factory.create("baseline")
    tr,ex,rtr=factory.parts(m);snap=rdir/"manual.safetensors"
    inference.export_merged(snap,tr,[0,1],ex,rtr,training=t,run_id=rid)
    tr2,ex2,rtr2,_=inference.load_merged(snap,expected_training=t)
    assert rtr2.bias is None
    x=torch.tensor([[4,5,6]])
    torch.testing.assert_close(core.logits(tr,x,ex,rtr),core.logits(tr2,x,ex2,rtr2))
    # No silent recomputation on tampered manifest.
    pinned["manifest_sha256"]="f"*64
    (rdir/"architecture-manifest.json").write_text(json.dumps(pinned))
    with pytest.raises(ValueError,match="manifest"):server_training.load_run_meta(rid)
    with pytest.raises(ValueError,match="manifest"):inference.load_variant(rdir,"merged")
