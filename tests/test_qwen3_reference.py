import copy
import pytest
import torch

import architecture
import config
import core
import inference
from model_backends import ReferenceCausalLM


def test_qwen3_reference_count_and_offline_upstream_model(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE","1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE","1")
    from transformers import Qwen3ForCausalLM
    for ident, expected in (("qwen3-dense-20m",20061568),("qwen3-dense-95m",95179008)):
        info=architecture.detail(architecture.profiles()[ident][1])
        assert info["spec"]["experts"]==[]
        assert info["plan"]["strategy"]=="tns-transformers-dense-v1"
        assert info["estimate"]["total"]==expected
    info=architecture.detail(architecture.profiles()["qwen3-dense-20m"][1])
    spec=copy.deepcopy(info["spec"])
    spec["model"].update(d_model=32,n_layers=2,n_heads=4,n_kv_heads=2,ctx_len=32,ffn_mult=3,vocab_size=256)
    spec["tokenizer"].update(type="byte",vocab_size=256)
    detail=architecture.detail(spec)
    training=config.validate_training(detail["spec"])
    factory=core.ModelFactory(training,detail["manifest"])
    model=factory.create("trunk")
    assert type(model) is ReferenceCausalLM and isinstance(model.model,Qwen3ForCausalLM)
    assert sum(p.numel() for p in model.parameters())==detail["estimate"]["total"]
    x=torch.tensor([[1,2,3,4]])
    torch.testing.assert_close(core.logits(model,x),model.model(input_ids=x,use_cache=False).logits)
    bad=copy.deepcopy(spec);bad["experts"]=[{"name":"expert0","width":32}]
    with pytest.raises(ValueError):architecture.detail(bad)
    with pytest.raises(ValueError):factory.create("expert",0)
    core.train(model.parameters(),lambda x:factory.forward(model,x),b"Qwen local reference training. "*80,
               2,"cpu",lambda *a:None,size=2,ctx_len=32)
    path=tmp_path/"merged.safetensors"
    inference.export_merged(path,model,[],[],None,training=training)
    restored=inference.load_merged(path,expected_training=training)[0]
    torch.testing.assert_close(core.logits(model.eval(),x),core.logits(restored,x),rtol=0,atol=0)
