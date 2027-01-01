"""One real typed data graph: original acquisition -> prepared artifact -> model."""
import copy
import json
import time
from pathlib import Path

import pytest

import corpus_worker
import graph_data_jobs
import node
import nodetorch
import prepared_peer
import server_corpus
import server_graph_runtime as runtime
import server_preprocessing
import server_sources
import server_state as state
import server_training
from test_corpus_builder import factory,make_origin
from test_dataset_workspace import finish_preparation
from test_graph_execution import graph,setup_graph,start_graph,run_worker_job,wait_graph,add_native
from test_nodetorch import workspace,edge
from test_network_rework import isolated_net_server


def typed_graph(*,acquire=False,kind="bpe",budget=4096):
    g=graph()
    next(n for n in g["nodes"] if n["id"]=="tokens").update(
        operation="tns-prepare-data",label="Prepare Dataset",params={
            "tokenizer_type":kind,"vocab_size":512 if kind=="bpe" else 256,
            "context_length":32,"specialist_count":0,"token_budget":budget,
            "token_budget_mode":"up_to","validation_fraction":.1})
    add_native(g,"pool","tns-worker-pool",{"workers":["graph-worker"]})
    g["edges"].append(edge("pool-prepare","pool","pool","tokens","pool"))
    if acquire:
        next(n for n in g["nodes"] if n["id"]=="data").update(operation="tns-acquire-data",label="Acquire Dataset",params={
            "source_id":"typed-corpus","unlimited":True,"allow_partial":False})
        g["edges"].append(edge("pool-acquire","pool","pool","data","pool"))
    add_native(g,"infer","tns-inference",{"prompt":"The sun","max_tokens":3,"temperature":0.0})
    g["edges"].append(edge("infer-model","out","artifact","infer","artifact"))
    return nodetorch.validate(g)[0]


def protocol18():
    state.nodes["graph-worker"]["protocol"]=18
    state.nodes["graph-worker"]["capabilities"]["protocol"]=18


def do_acquire(client,hdr,peer,origin):
    def call(path,body):
        with client.application.test_client() as c:
            r=c.post(path,headers=hdr,json=body)
            assert r.status_code==200,r.data
            return r.data
    deadline=time.monotonic()+15
    while time.monotonic()<deadline:
        r=json.loads(call("/api/poll",{"name":"graph-worker","protocol":18,"device":"cpu",
            "capabilities":{"backend":"cpu","protocol":18,"transformers_version":"5.27.1"},
            "corpus_peer":peer.advertise()}))
        assert not r["job"]
        if r["corpus_job"]:
            task=r["corpus_job"]
            corpus_worker.run(task,peer,call,fetcher_factory=factory(origin))
            return task
        time.sleep(.04)
    pytest.fail("Graph never queued acquisition")


def await_preparation():
    deadline=time.monotonic()+15
    while time.monotonic()<deadline:
        if server_preprocessing._active:return
        time.sleep(.04)
    pytest.fail("Graph never queued preparation")


def test_true_acquisition_to_inference_and_library_reuse(workspace,tmp_path,monkeypatch):
    client,hdr=setup_graph(workspace,tmp_path,monkeypatch);protocol18()
    origin,spec,_=make_origin(monkeypatch)
    server_sources.save({"id":"typed-corpus","manifest_url":spec["manifest_url"]})
    discover=server_corpus.discover_plan
    monkeypatch.setattr(server_corpus,"discover_plan",lambda spec:discover(spec,fetcher_factory=factory(origin)))
    g=typed_graph(acquire=True)
    plan=runtime.compile_graph(g);assert plan["ready"],plan
    assert plan["plans"]["data"]["outputs"]["dataset"]["pending"]
    assert plan["plans"]["tokens"]["outputs"]["tokens"]["pending"]
    assert not origin.calls and not state.jobs and not server_preprocessing._active
    peer=prepared_peer.Peer("http://127.0.0.1:8700",tmp_path/".tensornets")
    try:
        start_graph(client,hdr,g)
        task=do_acquire(client,hdr,peer,origin)
        await_preparation()
        assert not state.jobs
        prep=finish_preparation(client,hdr,peer)
        monkeypatch.setattr(node,"_prepared_peer",peer)
        job=run_worker_job(client,hdr,monkeypatch,18)
        assert job["token_preparation"]["recipe_id"]==prep["id"]
        receipt=wait_graph(client,hdr);assert receipt["status"]=="completed",receipt
        outputs=receipt["node_results"]["tokens"]["outputs"]
        prepared=outputs["tokens"]
        assert prepared["type"]=="PreparedDataset" and not prepared["pending"]
        assert prepared["preparation_id"]==prep["id"]
        assert prepared["recipe"]["ref"]=="prepared:"+task["build_id"]
        assert prepared["tokenizer_hash"]==job["token_preparation"]["tokenizer_hash"]==outputs["tokenizer"]["tokenizer_hash"]
        assert receipt["node_results"]["infer"]["inference"]["generated_tokens"]==3
        meta=server_training.load_run_meta(job["run_id"])
        assert meta["graph_run"]["prepared_data"]==prepared
        assert (state.RUN/job["run_id"]/"merged.safetensors").is_file()
        # The same verified library product is usable without re-running either preparation or acquisition.
        library=copy.deepcopy(g)
        library["nodes"]=[n for n in library["nodes"] if n["id"] not in ("data","pool")]
        library["edges"]=[e for e in library["edges"] if e["from"]["node"] not in ("data","pool")]
        next(n for n in library["nodes"] if n["id"]=="tokens").update(operation="tns-prepared-dataset",
            params={"preparation_id":prepared["preparation_id"],"preparation_sha256":prepared["preparation_sha256"]})
        assert runtime.compile_graph(library)["ready"]
        altered=copy.deepcopy(library)
        next(n for n in altered["nodes"] if n["id"]=="tokens")["params"]["preparation_sha256"]="0"*64
        assert not runtime.compile_graph(altered)["ready"]
        start_graph(client,hdr,library)
        assert not server_preprocessing._active and not server_corpus._active
        second=run_worker_job(client,hdr,monkeypatch,18)
        assert second["token_preparation"]==job["token_preparation"]
        assert wait_graph(client,hdr)["status"]=="completed"
    finally:
        if runtime._active_for_root():runtime.request_stop()
        peer.close()


def test_local_byte_prepare_forces_verified_token_artifact(workspace,tmp_path,monkeypatch):
    client,hdr=setup_graph(workspace,tmp_path,monkeypatch);protocol18()
    g=typed_graph(kind="byte",budget=2048)
    peer=prepared_peer.Peer("http://127.0.0.1:8700",tmp_path/".tensornets")
    try:
        start_graph(client,hdr,g);await_preparation()
        task=finish_preparation(client,hdr,peer)
        monkeypatch.setattr(node,"_prepared_peer",peer)
        job=run_worker_job(client,hdr,monkeypatch,18)
        assert job["token_preparation"]["recipe_id"]==task["id"]
        assert job["token_preparation"]["tokens"]==2048
        assert (state.RUN/job["run_id"]/"token-preparation.json").is_file()
        assert wait_graph(client,hdr)["status"]=="completed"
    finally:
        if runtime._active_for_root():runtime.request_stop()
        peer.close()


def test_lineage_and_incompatible_types_preflight(workspace,tmp_path,monkeypatch):
    setup_graph(workspace,tmp_path,monkeypatch);protocol18()
    g=typed_graph()
    broken=copy.deepcopy(g)
    next(n for n in broken["nodes"] if n["id"]=="model")["params"]["ctx_len"]=64
    report=runtime.compile_graph(broken);assert not report["ready"] and any("context" in e["message"] for e in report["errors"])
    broken=copy.deepcopy(g)
    broken["edges"]=[e for e in broken["edges"] if e["to"]!={"node":"train","port":"tokens"}]
    broken["edges"].append(edge("bad-data","data","dataset","train","tokens"))
    with pytest.raises(ValueError,match="Incompatible port types"):
        nodetorch.validate(broken)
    broken=graph()
    add_native(broken,"extra","tns-prepare-data",{"vocab_size":8192,"context_length":32})
    broken["edges"].append(edge("old-duplicate","data","dataset","extra","dataset"))
    report=runtime.compile_graph(broken)
    assert not report["ready"] and any("duplicates Prepare Dataset" in e["message"] for e in report["errors"])
    assert not state.jobs and not server_preprocessing._active


def test_portable_local_preparation(tmp_path):
    from test_workflow_export import _write_bundle,_script
    g=typed_graph(kind="bpe",budget=2048)
    p,z=_write_bundle(tmp_path,g)
    assert p.suffix==".py" and z is None
    text=tmp_path/"train.txt";text.write_text("A real standalone model can learn patterns. "*1000)
    out=tmp_path/"output"
    r=_script(p,"--data","data="+str(text),"--device","cpu","--output",str(out))
    assert r.returncode==0,r.stderr+r.stdout
    folder=next(out.iterdir());meta=json.loads((folder/"portable.json").read_text())
    assert meta["metrics"]["steps"]==2
    assert (folder/"tokenizer.json").exists() and meta["actual_vocab_size"]<=meta["vocab_size"]


def test_typed_preparation_for_flexolmo_specialists(workspace,tmp_path,monkeypatch):
    from test_graph_flexolmo import flex_graph,setup_flex,poll,execute_job
    client,hdr=setup_flex(workspace,tmp_path,monkeypatch);protocol18()
    state.nodes['second']['protocol']=18
    state.nodes['second']['capabilities']['protocol']=18
    g=flex_graph()
    next(n for n in g['nodes'] if n['id']=='tokens').update(operation='tns-prepare-data',params={
        'tokenizer_type':'bpe','vocab_size':512,'context_length':32,'specialist_count':2,
        'token_budget':4096,'token_budget_mode':'up_to','validation_fraction':.1})
    g['edges'].append(edge('pool-prepare','pool','pool','tokens','pool'))
    g=nodetorch.validate(g)[0]
    peer=prepared_peer.Peer('http://127.0.0.1:8700',tmp_path/'.tensornets')
    try:
        start_graph(client,hdr,g);await_preparation()
        task=finish_preparation(client,hdr,peer)
        monkeypatch.setattr(node,'_prepared_peer',peer)
        j=run_worker_job(client,hdr,monkeypatch,18);assert j['type']=='trunk'
        assert j['token_preparation']['recipe_id']==task['id']
        for i,name in enumerate(('graph-worker','second')):
            expert=poll(client,hdr,name,18)
            assert expert['shard']=={'index':i+1,'count':3}
            assert expert['token_preparation']==j['token_preparation']
            execute_job(client,hdr,monkeypatch,name,expert)
        receipt=wait_graph(client,hdr)
        assert receipt['status']=='completed',receipt
        assert receipt['node_results']['infer']['inference']['generated_tokens']==3
    finally:
        if runtime._active_for_root():runtime.request_stop()
        peer.close()
