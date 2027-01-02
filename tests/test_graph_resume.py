"""Real graph checkpoint continuation, with optimizer/scheduler state and immutable parent."""
import copy
import time

import torch

import core
import graph_resume
import nodetorch
import server_graph_runtime as runtime
import server_state as state
import server_training
from test_graph_execution import graph, setup_graph, save_graph, run_worker_job, wait_graph, add_native
from test_nodetorch import workspace,edge
from test_network_rework import isolated_net_server


def _poll(client,hdr,protocol):
    return client.post("/api/poll",headers=hdr,json={"name":"graph-worker","protocol":protocol,"device":"cpu",
        "capabilities":{"backend":"cpu","protocol":protocol,"torch_version":str(torch.__version__),"transformers_version":"5.27.1"}})


def _idle():
    until=time.monotonic()+3
    while runtime._active_for_root() and time.monotonic()<until:time.sleep(.02)
    assert not runtime._active_for_root()


def _run(client,hdr,g,monkeypatch,protocol=15):
    rev=save_graph(client,hdr,g)
    r=client.post("/api/graph",headers=hdr,json={"action":"run","revision":rev})
    assert r.status_code==200,r.data
    job=run_worker_job(client,hdr,monkeypatch,protocol)
    receipt=wait_graph(client,hdr)
    assert receipt["status"]=="completed",receipt
    _idle()
    return job


def test_graph_continuation_matches_uninterrupted_cpu_training(workspace,tmp_path,monkeypatch):
    client,hdr=setup_graph(workspace,tmp_path,monkeypatch)
    _poll(client,hdr,15)
    g=graph("checkpoint")
    parent_job=_run(client,hdr,g,monkeypatch)
    parent=state.RUN/parent_job["run_id"]/"trunk.pt"
    before=parent.read_bytes()
    meta,weights=core.inspect_checkpoint(before)
    assert meta["step"]==2
    assert meta["graph_state"]["scheduler_state_dict"]["last_epoch"]==2
    ref=parent_job["run_id"]+":trunk"
    source=graph_resume.inspect_source(ref)
    assert source["step"]==2 and source["data_identity"]["kind"]=="raw-byte"

    resumed=copy.deepcopy(g)
    add_native(resumed,"resume","tns-load-training-checkpoint",{"model_ref":ref})
    resumed["edges"].append(edge("resume-link","resume","checkpoint","train","resume"))
    train=next(n for n in resumed["nodes"] if n["id"]=="train")
    train["params"]["steps"]=3
    bad=copy.deepcopy(resumed)
    next(n for n in bad["nodes"] if n["id"]=="opt")["params"]["options"]["lr"]=.02
    assert not runtime.compile_graph(bad)["ready"]
    state.nodes["graph-worker"]["protocol"]=14
    assert not runtime.compile_graph(resumed)["ready"]
    state.nodes["graph-worker"]["protocol"]=15
    ready=runtime.compile_graph(resumed);assert ready["ready"],ready
    rev=save_graph(client,hdr,resumed)
    start=client.post("/api/graph",headers=hdr,json={"action":"run","revision":rev})
    assert start.status_code==200,start.data
    assert _poll(client,hdr,14).json["job"] is None
    job=run_worker_job(client,hdr,monkeypatch,15)
    assert job["resume"] and job["graph_recipe"]["resume"]["step"]==2
    receipt=wait_graph(client,hdr);assert receipt["status"]=="completed",receipt
    _idle()
    child=state.RUN/job["run_id"]/"trunk.pt"
    child_meta,child_weights=core.inspect_checkpoint(child.read_bytes())
    assert job["run_id"]!=parent_job["run_id"] and parent.read_bytes()==before
    assert child_meta["step"]==5
    import job_reports, job_events
    report=job_reports.report_for(job_events.get(receipt["event_id"]))["training_reports"][0]
    assert report["last_reported_step"]==5
    assert report["steps_processed_this_execution"]==3
    assert report["tokens_processed_this_execution"]==3*train["params"]["batch_size"]*job["training"]["model"]["ctx_len"]*train["params"].get("grad_accum_steps",1)

    assert child_meta["graph_state"]["scheduler_state_dict"]["last_epoch"]==5
    assert child_meta["optimizer_state_dict"]["param_groups"][0]["lr"]==.01*(.5**5)
    assert not (child.parent/"resume-source.pt").exists()
    assert server_training.load_run_meta(job["run_id"])["graph_run"]["resume"]["artifact"]["run_id"]==parent_job["run_id"]

    full=copy.deepcopy(g)
    next(n for n in full["nodes"] if n["id"]=="train")["params"]["steps"]=5
    control=_run(client,hdr,full,monkeypatch)
    control_meta,control_weights=core.inspect_checkpoint((state.RUN/control["run_id"]/"trunk.pt").read_bytes())
    assert control_meta["step"]==5
    assert all(torch.equal(child_weights[k],control_weights[k]) for k in child_weights), "Resume must match uninterrupted CPU training"
    assert all(torch.equal(child_meta["optimizer_state_dict"]["state"][p]["momentum_buffer"],
                           control_meta["optimizer_state_dict"]["state"][p]["momentum_buffer"])
               for p in child_meta["optimizer_state_dict"]["state"])

    # Mutating data after verified training must never silently resume using it.
    import server_data
    (server_data.root()/"graph.txt").write_text("different bytes "*400)
    assert not runtime.compile_graph(resumed)["ready"]


def test_prepared_token_checkpoint_can_resume_without_retokenizing(workspace,tmp_path,monkeypatch):
    import config,preprocessing,server_preprocessing,server_corpus,corpus_builder
    from test_preprocessing import Peer
    client,hdr=setup_graph(workspace,tmp_path,monkeypatch)
    _poll(client,hdr,15)
    g=graph("checkpoint")
    tokens=next(n for n in g["nodes"] if n["id"]=="tokens")
    tokens["params"].update(type="bpe",vocab_size=512)
    data=next(n for n in g["nodes"] if n["id"]=="data")
    t=config.operator_default_training()
    runtime._dataset(t,data["params"])
    t["tokenizer"].update(type="bpe",vocab_size=512,path="")
    model=dict(next(n for n in g["nodes"] if n["id"]=="model")["params"])
    arch=model.pop("architecture")
    t["model"].update(model,arch_type=arch,vocab_size=512)
    t["experts"]=[]
    t=config.validate_training(t)
    spec,local,tok=server_preprocessing.snapshot(t)
    peer=Peer(tmp_path/".tensornets")
    tile=spec["source"]["tile"]
    (peer.cache/tile["sha256"]).write_bytes(local.read_bytes())
    product=preprocessing.prepare(spec,t,peer,lambda *a:None,tokenizer_json=tok)
    corpus_builder.atomic_json(server_preprocessing.directory(preprocessing.identity(spec))/"result.json",product)
    first=_run(client,hdr,g,monkeypatch)
    ref=first["run_id"]+":trunk"
    source=graph_resume.inspect_source(ref)
    assert source["data_identity"]["kind"]=="prepared-tokens"
    folder=state.RUN/first["run_id"]
    pinned=(folder/"token-preparation.json").read_bytes()
    tokenizer_bytes=(folder/"tokenizer.json").read_bytes()
    parent=(folder/"trunk.pt").read_bytes()
    resumed=copy.deepcopy(g)
    add_native(resumed,"resume","tns-load-training-checkpoint",{"model_ref":ref})
    resumed["edges"].append(edge("resume-link","resume","checkpoint","train","resume"))
    second=_run(client,hdr,resumed,monkeypatch)
    child=state.RUN/second["run_id"]
    assert (child/"token-preparation.json").read_bytes()==pinned
    assert (child/"tokenizer.json").read_bytes()==tokenizer_bytes
    assert (folder/"trunk.pt").read_bytes()==parent
    child_meta,_=core.inspect_checkpoint_file(child/"trunk.pt")
    assert child_meta["step"]==4


def test_unsupported_checkpoint_and_standalone_export_block():
    import pytest
    import workflow_export
    g=graph("checkpoint")
    add_native(g,"resume","tns-load-training-checkpoint",{"model_ref":"old-run:trunk"})
    g["edges"].append(edge("resume-link","resume","checkpoint","train","resume"))
    exported,name,mime=workflow_export.bundle(g,"python")
    assert exported.export_status=="source-only"
    with pytest.raises(ValueError,match="protocol-15"):
        core.graph_checkpoint_state({"step":2,"optimizer_state_dict":{}})
    with pytest.raises(ValueError,match="not Safetensors"):
        graph_resume.inspect_source("old-run:merged")
