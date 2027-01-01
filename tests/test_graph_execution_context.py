"""Execution placement stays a typed graph value, separate from model recipes."""
import copy

import nodetorch
import server_graph_runtime as runtime
import server_state as state
from test_nodetorch import workspace,edge
from test_network_rework import isolated_net_server
from test_graph_execution import (add_native,graph,setup_graph,start_graph,run_worker_job,wait_graph,publish_small_model)


def with_context(g,workers=None,strategy="single"):
    g=copy.deepcopy(g)
    g["nodes"]=[n for n in g["nodes"] if n["id"]!="worker"]
    g["edges"]=[e for e in g["edges"] if e["from"]["node"]!="worker"]
    add_native(g,"strategy","tns-distribution",{"strategy":strategy})
    if workers is not None:
        add_native(g,"pool","tns-worker-pool",{"workers":workers})
        g["edges"].append(edge("pool-strategy","pool","pool","strategy","pool"))
    g["edges"].append(edge("strategy-trainer","strategy","execution","train","execution"))
    return nodetorch.validate(g)[0]


def test_pool_strategy_delegates_real_job(workspace,tmp_path,monkeypatch):
    client,hdr=setup_graph(workspace,tmp_path,monkeypatch)
    g=with_context(graph("checkpoint"),["offline","graph-worker"])
    pre=runtime.compile_graph(g)
    assert pre["ready"],pre
    assert pre["worker"]=="graph-worker"
    assert pre["placements"]["train"]["worker"]=="graph-worker"
    assert pre["placements"]["out"]["worker"]=="Coordinator"
    assert pre["execution_context"]=={"strategy":"single","workers":["offline","graph-worker"]}
    before=copy.deepcopy(state.settings)
    start_graph(client,hdr,g)
    j=run_worker_job(client,hdr,monkeypatch)
    result=wait_graph(client,hdr)
    assert result["status"]=="completed",result
    assert result["node_results"]["train"]["worker"]=="graph-worker"
    assert result["node_results"]["train"]["execution_context"]==pre["execution_context"]
    assert state.settings==before
    import server_training
    assert server_training.load_run_meta(j["run_id"])["graph_run"]["execution_context"]==pre["execution_context"]


def test_context_auto_priority_compatibility_and_optional(workspace,tmp_path,monkeypatch):
    setup_graph(workspace,tmp_path,monkeypatch)
    base=graph("checkpoint")
    ordinary=copy.deepcopy(base)
    ordinary["nodes"]=[n for n in ordinary["nodes"] if n["id"]!="worker"]
    ordinary["edges"]=[e for e in ordinary["edges"] if e["from"]["node"]!="worker"]
    assert runtime.compile_graph(ordinary)["ready"]
    state.settings["workers"]["second"]={"enabled":True,"slot":None}
    state.nodes["second"]=copy.deepcopy(state.nodes["graph-worker"])
    preferred=with_context(base,["second","graph-worker"])
    assert runtime.compile_graph(preferred)["worker"]=="second"
    state.nodes["second"]["protocol"]=13
    assert runtime.compile_graph(preferred)["worker"]=="graph-worker"
    assert not runtime.compile_graph(with_context(base,["second"]))["ready"]
    assert not runtime.compile_graph(with_context(base,["graph-worker","graph-worker"]))["ready"]
    assert not runtime.compile_graph(with_context(base,["graph-worker"],"ddp"))["ready"]
    assert not runtime.compile_graph(with_context(base,["graph-worker"],"coordinator"))["ready"]
    assert not runtime.compile_graph(with_context(base,None,"coordinator"))["ready"]
    add_native(preferred,"old","tns-worker",{"worker":"graph-worker"})
    preferred["edges"].append(edge("old-new","old","worker","train","worker"))
    assert any("not both" in e["message"] for e in runtime.compile_graph(preferred)["errors"])
    assert not state.jobs


def test_artifact_context_is_explicitly_coordinator_only(workspace,tmp_path,monkeypatch):
    client,hdr=setup_graph(workspace,tmp_path,monkeypatch)
    ref=publish_small_model()
    state.nodes.clear();state.settings["workers"]={}
    g=nodetorch.empty()
    add_native(g,"load","tns-load-model",{"model_ref":ref})
    add_native(g,"strategy","tns-distribution",{"strategy":"coordinator"})
    add_native(g,"infer","tns-inference",{"max_tokens":2,"temperature":0})
    g["edges"]=[edge("model","load","artifact","infer","artifact"),
                edge("context","strategy","execution","infer","execution")]
    assert runtime.compile_graph(g)["ready"]
    bad=copy.deepcopy(g)
    next(n for n in bad["nodes"] if n["id"]=="strategy")["params"]["strategy"]="single"
    assert any("Coordinator" in e["message"] for e in runtime.compile_graph(bad)["errors"])
    start_graph(client,hdr,g)
    r=wait_graph(client,hdr)
    assert r["status"]=="completed",r
    assert r["node_results"]["infer"]["inference"]["generated_tokens"]==2
    assert r["node_results"]["infer"]["worker"]=="Coordinator"


def test_optional_inputs_survive_grouping(workspace,tmp_path,monkeypatch):
    setup_graph(workspace,tmp_path,monkeypatch)
    g=with_context(graph("checkpoint"),["graph-worker"])
    assert not nodetorch.diagnostics(g)
    grouped,_=nodetorch.apply(g,[{"op":"group","ids":["train"],"id":"train-group","label":"Training"}])
    assert not nodetorch.diagnostics(grouped)
    assert runtime.compile_graph(grouped)["ready"]
    cut=copy.deepcopy(grouped)
    cut["edges"]=[e for e in cut["edges"] if e["from"]["node"]!="strategy"]
    # Optional port still resolves to automatic placement; disconnected source
    # is itself an invalid workflow sink until removed.
    cut["nodes"]=[n for n in cut["nodes"] if n["id"] not in ("strategy","pool")]
    cut["edges"]=[e for e in cut["edges"] if e["from"]["node"]!="pool"]
    assert not nodetorch.diagnostics(cut)
    assert runtime.compile_graph(cut)["ready"]
