"""One real BPE preparation feeds independent, worker-assigned FlexOlmo jobs."""
import time

import config
import node
import prepared_peer
import server_graph_runtime as runtime
import server_preprocessing
import server_state as state
from test_dataset_workspace import RECIPE,finish_preparation
from test_graph_data_jobs import prep_graph
from test_graph_execution import start_graph,wait_graph
from test_graph_flexolmo import flex_graph,setup_flex,poll,execute_job
from test_nodetorch import workspace
from test_network_rework import isolated_net_server  # noqa:F401


def test_graph_prepared_bpe_flexolmo(workspace,tmp_path,monkeypatch):
    client,hdr=setup_flex(workspace,tmp_path,monkeypatch)
    for worker in ("graph-worker","second"):
        state.nodes[worker].update(protocol=18);state.nodes[worker]["capabilities"]["protocol"]=18
    g=prep_graph()
    next(n for n in g["nodes"] if n["id"]=="pool")["params"]["workers"]=["graph-worker","second"]
    peer=prepared_peer.Peer("http://127.0.0.1:8700",tmp_path/"worker-a"/".tensornets")
    other=prepared_peer.Peer("http://127.0.0.1:8700",tmp_path/"worker-b"/".tensornets")
    try:
        # Prepare from the same graph recipe, with independent partitions.
        start_graph(client,hdr,g)
        until=time.monotonic()+10
        while not server_preprocessing._active and time.monotonic()<until:time.sleep(.02)
        task=finish_preparation(client,hdr,peer)
        receipt=wait_graph(client,hdr)
        assert receipt["status"]=="completed",receipt
        assert task["spec"]["shard_count"]==3
        state.nodes["graph-worker"]["protocol"]=17
        state.nodes["graph-worker"]["capabilities"]["protocol"]=17
        flex=flex_graph()
        next(n for n in flex["nodes"] if n["id"]=="data")["params"].update(token_budget=2048,seed=0,validation_fraction=.1)
        next(n for n in flex["nodes"] if n["id"]=="tokens")["params"].update(type="bpe",vocab_size=512)
        ready=runtime.compile_graph(flex)
        assert ready["ready"],ready
        start_graph(client,hdr,flex)
        train_peer=peer
        def run(worker,j,local_peer):
            monkeypatch.setattr(node,"_prepared_peer",local_peer)
            with monkeypatch.context() as local:
                local.setattr(config,"ROOT",local_peer.root.parent)
                execute_job(client,hdr,monkeypatch,worker,j)
        ref=poll(client,hdr,"graph-worker")
        assert ref["token_preparation"]["recipe_id"]==task["id"] and ref.get("shard") in (None,{"count":3,"index":0})
        run("graph-worker",ref,peer)
        for i,(worker,local_peer) in enumerate((("graph-worker",peer),("second",other))):
            j=poll(client,hdr,worker)
            assert j["token_preparation"]["recipe_id"]==task["id"]
            assert j["shard"]=={"count":3,"index":i+1}
            expected=j["token_preparation"]["shards"][i+1]
            run(worker,j,local_peer)
            assert all((local_peer.cache/expected[part]["sha256"]).is_file() for part in ("train","val"))
        result=wait_graph(client,hdr)
        assert result["status"]=="completed",result
        assert (state.RUN/ref["run_id"]/"merged.safetensors").exists()
        assert result["node_results"]["infer"]["inference"]["generated_tokens"]==3
    finally:
        peer.close()
        other.close()
