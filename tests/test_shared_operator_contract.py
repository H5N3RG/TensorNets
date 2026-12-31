"""Regression probes for the formerly divergent CLI, harness and MCP paths."""
import copy
import threading
import time

import pytest
from werkzeug.serving import make_server

import agent_tns
import cli
import config
import mcp_server
import server
import server_agent
import server_corpus
import server_state
from test_harness_pipeline_wait import isolated  # pytest fixture


@pytest.fixture
def shared(isolated, tmp_path, monkeypatch):
    state = tmp_path / "cfg"
    state.mkdir()
    for key, path in {"STATE":state,"CONFIG":state/"config.json",
                      "TOKEN_FILE":state/"token","BROKER_TOKEN_FILE":state/"broker_token",
                      "PRESETS_DIR":state/"presets"}.items():
        monkeypatch.setattr(config, key, path)
    config.TOKEN_FILE.write_text(server_state.TOKEN)
    cfg = server_state.settings
    cfg["network"]["bind_host"]="127.0.0.1"
    cfg["network"]["advertise_host"]="127.0.0.1"
    cfg["roles"]["coordinator"]=True
    config.save(cfg)
    return isolated


def call(text):
    return server_agent._agent_tool_tns({"command": text})


def test_atomic_patch_no_partial_save_and_coupled_dimensions(shared):
    before=copy.deepcopy(server_state.settings)
    raw=config.CONFIG.read_bytes()
    with pytest.raises(RuntimeError, match="Unsupported key"):
        call("tns config set n_layers=2 impossible_key=1")
    assert server_state.settings==before
    assert config.CONFIG.read_bytes()==raw
    with pytest.raises(RuntimeError, match="Unknown configuration key"):
        call("""tns config set --json '{"model":{"n_layers":2,"typo":1}}'""")
    assert config.CONFIG.read_bytes()==raw
    # Neither invalid intermediate shape is committed.
    call("tns config set n_heads=3 d_model=48")
    assert server_state.settings["training"]["model"]["d_model"]==48
    assert server_state.settings["training"]["model"]["n_heads"]==3
    assert config.load()["training"]==server_state.settings["training"]


def test_role_and_corpus_busy_safety_shared(shared, monkeypatch):
    c,h=shared
    before=copy.deepcopy(server_state.settings["workers"])
    server_state.settings["roles"]["coordinator"]=False
    assert c.post("/api/worker",headers=h,json={"name":"worker-a","enabled":False,"slot":0}).status_code==409
    with pytest.raises(RuntimeError,match="coordinator role is disabled"):
        call("tns worker set worker-a --disabled")
    with pytest.raises(RuntimeError,match="coordinator role is disabled"):
        call("tns pipeline --steps 1")
    assert c.post("/api/pipeline",headers=h,json={"steps":1}).status_code==409
    assert not server_state.jobs
    server_state.settings["roles"]["coordinator"]=True
    monkeypatch.setattr(server_corpus,"worker_busy",lambda name:True)
    with pytest.raises(RuntimeError,match="preparing a corpus"):
        call("tns worker set worker-a --disabled")
    assert c.post("/api/worker",headers=h,json={"name":"worker-a","enabled":False,"slot":0}).status_code==409
    assert server_state.settings["workers"]==before


def test_cli_mcp_and_harness_share_live_config_and_scheduler(shared, capsys):
    http=make_server("127.0.0.1",0,server.app,threaded=True)
    thread=threading.Thread(target=http.serve_forever,daemon=True)
    thread.start()
    try:
        server_state.settings["network"]["port"]=http.server_port
        config.save(server_state.settings)
        url=f"http://127.0.0.1:{http.server_port}"
        m=mcp_server.TensorNetsMCPServer(coordinator_url=url,token=server_state.TOKEN)
        assert cli.main(["config","set","training.model.n_layers","2"])==0
        assert server_state.settings["training"]["model"]["n_layers"]==2
        m.call_tool("tensornets_set_config",{"training":{"model":{"n_layers":3}},"hardware":{"precision":"fp32"}})
        assert server_state.settings["training"]["model"]["n_layers"]==3
        assert config.load()["training"]["model"]["n_layers"]==3
        # Both entry points agree on offline-worker readiness.
        server_state.nodes["worker-a"]["seen"]=0
        assert cli.main(["train","preflight","--url",url,"--json"])==1
        assert call("tns preflight")["ready"] is False
        # First enabled worker offline; scheduler must select the other.
        server_state.settings["workers"]["worker-b"]={"slot":0,"enabled":True}
        server_state.nodes["worker-b"]={"seen":time.time(),"protocol":9,"device":"cpu"}
        assert cli.main(["train","start","trunk","--steps","1","--url",url])==0
        assert list(server_state.jobs)==["worker-b"]
        assert cli.main(["train","stop","--url",url])==0
        assert not server_state.jobs
        result=m.call_tool("tensornets_start_job",{"job":"trunk","steps":1})
        assert result["run_id"] and list(server_state.jobs)==["worker-b"]
        call("tns stop")
        result=call("tns start --steps 1")
        assert result["run_id"] and list(server_state.jobs)==["worker-b"]
        call("tns stop")
        # No live worker process is started by these tests.
        server_state.active["worker-b"]={"type":"trunk","slot":0}
        result=call("tns stop --node worker-b")
        assert result["active_jobs_running"]==["worker-b"]
        assert "remain running" in result["message"]
        assert "worker-b" in server_state.active
    finally:
        http.shutdown()
        thread.join(timeout=3)


def test_stale_pipeline_dispatch_is_rejected(shared):
    import server_training
    server_state.pipeline={"id":"old-pipeline","status":"stopped"}
    body,code=server_training.enqueue_training_job(
        {"type":"trunk","node":"worker-a","steps":1},pipeline_id="old-pipeline")
    assert code==409 and "no longer running" in body["error"]
    assert not server_state.jobs


def test_run_qualified_local_models_remain_read_and_unknown_ids_write():
    assert agent_tns.classify_tns_command("tns infer hello --model 20261230T180000Z-12345678:trunk")["mode"]=="read"
    assert agent_tns.classify_tns_command("tns infer hello --model other-coord:trunk")["mode"]=="write"


def test_cli_source_and_web_share_live_harness(shared, capsys, monkeypatch):
    import web_research
    http=make_server("127.0.0.1",0,server.app,threaded=True)
    thread=threading.Thread(target=http.serve_forever,daemon=True);thread.start()
    try:
        server_state.settings["network"]["port"]=http.server_port
        config.save(server_state.settings)
        assert cli.main(["sources","set","live","https://example.org/corpus.txt","--direct"])==0
        row=next(r for r in call("tns sources list")["sources"] if r["id"]=="live")
        assert row["direct_file"]
        capsys.readouterr()
        monkeypatch.setattr(web_research,"search",lambda q,p,l:{"query":q,"provider":p,"limit":l})
        assert cli.main(["web","search","dataset","--limit","2"])==0
        import json
        assert json.loads(capsys.readouterr().out)["query"]=="dataset"
        assert cli.main(["sources","delete","live","--revision",row["revision"]])==0
        assert not any(r["id"]=="live" for r in call("tns sources list")["sources"])
    finally:
        http.shutdown();thread.join(timeout=3)
