"""Actual offline upstream model, independent local training, and merge."""
import copy
import pytest
import torch

import architecture
import config
import core
import flexolmo_backend as flex
import inference


def tiny():
    spec=copy.deepcopy(architecture.profiles()["flexolmo-coordinated"][1])
    spec["model"].update(d_model=32,n_layers=2,n_heads=4,n_kv_heads=2,
                         ctx_len=16,vocab_size=256,ffn_mult=2,flex_top_k=2)
    spec["tokenizer"].update(type="byte",vocab_size=256)
    for expert in spec["experts"]:expert["width"]=64
    return config.validate_training(spec)


def test_coordinated_flexolmo_weights_and_snapshot(tmp_path):
    from transformers import FlexOlmoForCausalLM
    t=tiny()
    factory=core.ModelFactory(t)
    info=architecture.detail(architecture.from_training(t))
    assert info["plan"]["strategy"]=="tns-flexolmo-coordinated-v1"
    assert [s["data_shard"] for s in info["plan"]["stages"] if s["type"]!="merge"]==[0,1,2]
    assert info["plan"]["stages"][-1]["trainable_modules"]==[]
    assert architecture.data_shard_count(t)==3
    assert architecture.specialist_shard(t,0)==1
    assert architecture.specialist_shard(t,1)==2
    core.seed_all(72)
    anchor=factory.create("trunk")
    assert isinstance(anchor.model,FlexOlmoForCausalLM)
    assert sum(p.numel() for p in anchor.parameters())==info["estimate"]["trunk"]
    data=b"Public words about ordinary language. "*200
    core.train(anchor.parameters(),anchor,data,5,"cpu",lambda *a:None,size=2,ctx_len=16)
    anchor.seal(flex.calibration_batches(data,16,"cpu",123))
    anchor.verify_identity()
    anchor.requires_grad_(False)
    before={k:v.clone() for k,v in anchor.state_dict().items()}
    experts=[]
    for i,domain in enumerate((b"xxxxxxxxx abc abc arithmetic algebra 12345 "*200,b"zzzzzzzz tree garden green botany "*200)):
        # Different isolated worker obtains the exact same public seed.
        worker=core.unpack(factory.create("trunk"),core.pack(anchor,training=t,kind="trunk"),expected_training=t).requires_grad_(False)
        exp=factory.create("expert",i)
        assert sum(p.numel() for p in exp.parameters())==info["estimate"]["experts"][i]
        exp.initialize(worker,flex.calibration_batches(domain,16,"cpu",i))
        original={k:v.clone() for k,v in exp.state_dict().items()}
        core.train(exp.parameters(),lambda x:worker(x,[exp],train_pair=True),domain,10,"cpu",lambda *a:None,lr=.003,size=2,ctx_len=16)
        assert any(not torch.equal(p,original[k]) for k,p in exp.state_dict().items() if k.endswith("route"))
        assert any(not torch.equal(p,original[k]) for k,p in exp.state_dict().items() if k.endswith("gate_up"))
        for k,v in worker.state_dict().items():torch.testing.assert_close(v,before[k],rtol=0,atol=0)
        experts.append(exp)
    assert sum(p.numel() for p in anchor.parameters())+sum(p.numel() for e in experts for p in e.parameters())==info["estimate"]["total"]
    x=torch.tensor([[1,2,3,4]])
    pred=core.logits(anchor.eval(),x,experts)
    path=tmp_path/"merged.safetensors"
    result=inference.export_merged(path,anchor,[0,1],experts,None,training=t)
    assert result["parameters"]==info["estimate"]["total"]
    tr,ex,router,slots=inference.load_merged(path,expected_training=t)
    assert slots==[0,1] and router is None
    torch.testing.assert_close(core.logits(tr,x,ex),pred,rtol=0,atol=0)
    # Removing a specialist doesn't modify reference or other specialist tensors.
    assert core.logits(tr,x,[ex[1]]).shape==pred.shape
    ex[0].anchor_id[0]^=1
    with pytest.raises(ValueError,match="different"):core.logits(tr,x,ex)
    with pytest.raises(ValueError,match="different"):inference.export_merged(path,tr,[0,1],ex,None,training=t)
    assert not core.model_backends.worker_error(t,{"protocol":9,"device":"cpu","capabilities":{"transformers_version":architecture.TRANSFORMERS_VERSION}})
    assert core.model_backends.worker_error(t,{"protocol":8,"device":"cpu","capabilities":{"transformers_version":architecture.TRANSFORMERS_VERSION}})


def test_dispatch_equivalent_to_official_merged_model_without_bias():
    from transformers import FlexOlmoConfig, FlexOlmoForCausalLM
    t=tiny();factory=core.ModelFactory(t);anchor=factory.create("trunk")
    x=torch.randint(0,256,(2,16));anchor.seal([x])
    experts=[factory.create("expert",i) for i in (0,1)]
    for i,e in enumerate(experts):
        e.initialize(anchor,[torch.randint(0,256,(2,16))])
        with torch.no_grad():
            for layer in e.layers:
                layer.gate_up.add_(torch.randn_like(layer.gate_up)*.01)
                layer.route.add_(torch.randn_like(layer.route)*.01)
                layer.bias.zero_()
    conf=architecture.flexolmo_config(t["model"])
    conf.update(num_experts=3,num_experts_per_tok=2)
    upstream=FlexOlmoForCausalLM(FlexOlmoConfig(**conf))
    weights=anchor.model.state_dict()
    for i in range(t["model"]["n_layers"]):
        prefix=f"model.layers.{i}.mlp."
        weights[prefix+"experts.gate_up_proj"]=torch.cat([weights[prefix+"experts.gate_up_proj"],*[e.layers[i].gate_up[None] for e in experts]],0)
        weights[prefix+"experts.down_proj"]=torch.cat([weights[prefix+"experts.down_proj"],*[e.layers[i].down[None] for e in experts]],0)
        weights[prefix+"gate.weight"]=torch.cat([weights[prefix+"gate.weight"],*[e.layers[i].route[None] for e in experts]],0)
    upstream.load_state_dict(weights)
    with torch.no_grad():
        torch.testing.assert_close(anchor.eval()(x,experts),upstream.eval()(input_ids=x,use_cache=False).logits,rtol=1e-5,atol=1e-6)
