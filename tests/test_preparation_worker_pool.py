"""One prepared tokenizer/partition recipe, strict worker-pool placement."""
import copy
import json
import shlex
import time

import pytest

import architecture
import prepared_peer
import server_agent
import server_data
import server_preprocessing
import server_state as state
from test_dataset_workspace import RECIPE, finish_preparation, make_peer
from workspace_fixtures import setup_workspace as setup_graph
from test_nodetorch import workspace
from test_network_rework import isolated_net_server  # noqa: F401


def register(name):
    state.settings["workers"][name]={"enabled":True,"slot":None}
    state.nodes[name]={"device":"cpu","protocol":18,"seen":time.time()+10000,
                       "capabilities":{"backend":"cpu","protocol":18,"transformers_version":"5.27.1"}}


def test_preparation_pool_and_flex_shards(workspace,tmp_path,monkeypatch):
    client,hdr=setup_graph(workspace,tmp_path,monkeypatch)
    register("second-worker")
    register("outside-worker")
    state.nodes["graph-worker"]["protocol"]=18
    recipe=RECIPE|{"specialist_count":2}
    d,t,objective,seq=server_data.preparation_recipe(recipe)
    assert d["specialist_count"]==2 and architecture.data_shard_count(t)==3 and objective is None
    spec,_,_=server_preprocessing.snapshot(t)
    assert spec["shard_count"]==3
    assert server_preprocessing.snapshot(server_data.preparation_recipe(RECIPE)[1])[0]["shard_count"]==1
    before=copy.deepcopy(state.settings["training"])
    for patch in ({"specialist_count":-1},{"specialist_count":True},{"specialist_count":65},{"objective":"sft","specialist_count":1}):
        r=client.post("/api/data/preprocessing",headers=hdr,json={"action":"prepare","recipe":recipe|patch})
        assert r.status_code==400,r.data
    for patch in ({"workers":["unknown"]},{"workers":["graph-worker","graph-worker"]},{"workers":["graph-worker"],"worker":"second-worker"}):
        r=client.post("/api/data/preprocessing",headers=hdr,json={"action":"prepare","recipe":recipe,**patch})
        assert r.status_code==400,r.data
    command="tns corpus prepare --workers graph-worker second-worker --recipe "+shlex.quote(json.dumps(recipe))
    queued=server_agent._agent_tool_tns({"command":command})
    assert queued["status"]=="queued" and queued["workers"]==["graph-worker","second-worker"]
    conflict=client.post("/api/data/preprocessing",headers=hdr,json={"action":"prepare","recipe":recipe,"worker":"outside-worker"})
    assert conflict.status_code==400,conflict.data
    outside=prepared_peer.Peer("http://127.0.0.1:8700",tmp_path/"outside"/".tensornets")
    selected=make_peer(tmp_path)
    try:
        polled=client.post("/api/poll",headers=hdr,json={"name":"outside-worker","protocol":18,"device":"cpu","capabilities":{"backend":"cpu","protocol":18},"corpus_peer":outside.advertise()})
        assert polled.status_code==200 and polled.json["preprocessing_job"] is None,polled.data
        task=finish_preparation(client,hdr,selected,worker="second-worker")
        status=client.post("/api/data/preprocessing",headers=hdr,json={"action":"status","recipe":recipe}).json
        assert status["status"]=="complete" and status["worker"]=="second-worker" and status["workers"]==queued["workers"]
        assert task["spec"]["shard_count"]==3
        result=server_preprocessing.lookup(t)
        assert len(result["shards"])==3
        assert state.settings["training"]==before
    finally:
        outside.close()
        selected.close()


def test_preparation_pool_cli_request():
    import argparse
    import agent_tns
    parser=argparse.ArgumentParser()
    agent_tns.add_operator_arguments(parser,"corpus prepare")
    args=vars(parser.parse_args(["--workers","A","B","--recipe",json.dumps(RECIPE)]))
    method,path,body=agent_tns.corpus_preparation_request("prepare",args)
    assert (method,path)==("POST","/api/data/preprocessing")
    assert body["worker"] is None and body["workers"]==["A","B"]
