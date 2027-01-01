"""Graph artifact identity and failure propagation."""
import zipfile
import pytest
import config
import core
import tokenizer
import nodetorch
import server_graph_artifacts as artifacts
import server_model_import
import server_state as state
from test_graph_execution import setup_graph,add_native,publish_small_model,start_graph,wait_graph
from test_nodetorch import workspace,edge
from test_network_rework import isolated_net_server


def test_bpe_portable_bundle_and_changed_artifact(workspace,tmp_path,monkeypatch):
    setup_graph(workspace,tmp_path,monkeypatch)
    tok=tokenizer.BPETokenizer.train_texts(["A tiny BPE tokenizer. The sun rises."]*20,vocab_size=320)
    t=config.operator_default_training()
    t["model"].update(arch_type="modern",d_model=32,n_layers=1,n_heads=2,n_kv_heads=1,ctx_len=32,ffn_mult=2,vocab_size=tok.vocab_size)
    t["experts"]=[];t["tokenizer"].update(type="bpe",vocab_size=tok.vocab_size,path="")
    t=config.validate_training(t)
    rid="bpe-test";stage=state.RUN/("."+rid);stage.mkdir()
    folder=state.RUN/rid
    server_model_import.publish(stage,folder,rid,core.ModelFactory(t).create("trunk"),t,tok,{"kind":"test"})
    ref=artifacts.resolve(rid+":merged")[0]
    f,size=artifacts.bundle(ref)
    with f:
        assert size>0
        with zipfile.ZipFile(f) as z:
            assert z.read("tokenizer.json")== (folder/"tokenizer.json").read_bytes()
            assert z.read("merged.safetensors")== (folder/"merged.safetensors").read_bytes()
    # Do not silently use the current tokenizer, a replacement, or a stale pin.
    (folder/"tokenizer.json").unlink()
    with pytest.raises(ValueError,match="original run-local tokenizer"):artifacts.inspect_artifact(ref)


def test_failed_node_stops_downstream_operations(workspace,tmp_path,monkeypatch):
    client,hdr=setup_graph(workspace,tmp_path,monkeypatch)
    ref=publish_small_model()
    g=nodetorch.empty()
    add_native(g,"load","tns-load-model",{"model_ref":ref})
    add_native(g,"infer","tns-inference")
    add_native(g,"download","tns-download-model")
    g["edges"]=[edge("a","load","artifact","infer","artifact"),edge("b","load","artifact","download","artifact")]
    def fail(*a,**kw):raise RuntimeError("deliberate inference defect")
    monkeypatch.setattr(artifacts,"generate",fail)
    start_graph(client,hdr,g)
    result=wait_graph(client,hdr)
    assert result["status"]=="failed" and "deliberate inference defect" in result["message"]
    assert result["node_results"]["infer"]["status"]=="failed"
    assert result["node_results"]["download"]["status"]=="skipped"
    assert not state.jobs
