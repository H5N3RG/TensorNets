"""Named workflow gallery, deletion CAS and scheduler interlock."""
import copy
import json
import threading
import time
from types import SimpleNamespace

import agent_tns
import config
import nodetorch
import server
import server_agent
import server_graph_runtime as runtime
import server_nodetorch
import server_state as state
from test_nodetorch import workspace, node, edge
from test_network_rework import isolated_net_server
from test_graph_execution import graph, setup_graph, save_graph, run_worker_job, wait_graph


def test_preview_only_geometry_and_delete_cas(workspace):
    client,hdr=workspace
    get=lambda view="full":client.get("/api/graph?view="+view,headers=hdr).json
    def post(**d):return client.post("/api/graph?view=full",headers=hdr,json=d)
    post(action="mode",enabled=True)
    source=nodetorch.empty()
    source.update(name="Preview source",nodes=[
        node("feed","core",operation="tns-dataset",label="Data title"),
        node("custom","python",code="secret_source_text = 12345",params={"not_previewed":"secret_params"},inputs={"data":"DatasetRef"},outputs={})
    ],edges=[edge("link","feed","dataset","custom","data")])
    source["nodes"][0].update(x=-200,y=321)
    rev=save_graph(client,hdr,source)
    orig=get();wid=orig["workflow_id"]
    newer=post(action="new",name="Next").json
    assert newer["workflow_id"]!=wid
    status=get("status")
    assert all("revision" in row and "preview" not in row for row in status["workflows"])
    rows={r["id"]:r for r in get("workflows")["workflows"]}
    assert rows[wid]["revision"]==rev
    assert rows[wid]["preview"]=={"nodes":[{"id":"feed","kind":"core","x":-200,"y":321,"label":"Data title"},
        {"id":"custom","kind":"python","x":20,"y":20,"label":"Python operation"}],
        "edges":[{"from":"feed","to":"custom"}]}
    assert rows[newer["workflow_id"]]["preview"]=={"nodes":[],"edges":[]}
    assert "secret_source_text" not in json.dumps(rows) and "secret_params" not in json.dumps(rows)
    before=server_nodetorch.path().read_bytes()
    assert client.post("/api/graph",json={"action":"delete","id":wid,"revision":rev,"confirm":True}).status_code==403
    assert post(action="delete",id=wid,revision=rev).status_code==400
    assert post(action="delete",id=wid,revision=rev,confirm=False).status_code==400
    assert post(action="delete",id=wid,revision=rev,confirm="true").status_code==400
    assert post(action="delete",id=wid,revision=newer["revision"],confirm=True).status_code==409
    assert before==server_nodetorch.path().read_bytes()
    post(action="open",id=wid)
    edited=post(action="apply",revision=rev,operations=[{"op":"rename","name":"Edited"}]).json
    post(action="open",id=newer["workflow_id"])
    assert post(action="delete",id=wid,revision=rev,confirm=True).status_code==409
    deleted=post(action="delete",id=wid,revision=edited["revision"],confirm=True)
    assert deleted.status_code==200,deleted.data
    assert deleted.json["deleted"]==wid and deleted.json["workflow_id"]==newer["workflow_id"]
    assert deleted.json["graph"]==newer["graph"]
    assert post(action="open",id=wid).status_code==400
    # Deleting the last saved workflow creates an independent empty workspace.
    result=post(action="delete",id=newer["workflow_id"],revision=newer["revision"],confirm=True).json
    assert result["workflow_id"] not in (wid,newer["workflow_id"])
    assert result["graph"]==nodetorch.empty()
    assert result["revision"]!=newer["revision"] and len(result["workflows"])==1
    assert get()["workflow_id"]==result["workflow_id"]
    assert post(action="open",id=newer["workflow_id"]).status_code==400
    extra=post(action="new",name="Temporary").json
    selected=post(action="delete",id=extra["workflow_id"],revision=extra["revision"],confirm=True).json
    assert selected["workflow_id"]==result["workflow_id"] and selected["graph"]==result["graph"]


def test_workflow_delete_cli_harness(workspace,monkeypatch,capsys):
    import cli
    from werkzeug.serving import make_server
    _,hdr=workspace
    call=lambda cmd:server_agent._agent_tool_tns({"command":cmd})
    call("tns graph mode on")
    first=call("tns graph new Delete-me")
    cmd=f"tns graph delete {first['workflow_id']} --revision {first['revision']}"
    assert agent_tns.classify_tns_command(cmd)["valid"] is False
    command=cmd+" --confirm"
    assert agent_tns.classify_tns_command(command)["mode"]=="write"
    assert call(command)["deleted"]==first["workflow_id"]
    other=call("tns graph new Shell-delete")
    listed=call("tns graph list")
    assert {row["id"]:row["revision"] for row in listed["workflows"]}[other["workflow_id"]]==other["revision"]
    assert all("preview" not in row for row in listed["workflows"])
    assert all("preview" in row for row in call("tns graph list --previews")["workflows"])
    http=make_server("127.0.0.1",0,server.app,threaded=True)
    thread=threading.Thread(target=http.serve_forever,daemon=True);thread.start()
    original=copy.deepcopy(state.settings)
    monkeypatch.setattr(config,"load",lambda:{**original,"network":{**original["network"],"port":http.server_port}})
    monkeypatch.setattr(config,"token",lambda:hdr["X-Token"])
    try:
        capsys.readouterr()
        assert cli.main(["graph","list"])==0
        assert other["workflow_id"] in capsys.readouterr().out
        args=["graph","delete",other["workflow_id"],"--revision",other["revision"],"--confirm"]
        assert cli.main(args)==0
        assert json.loads(capsys.readouterr().out)["deleted"]==other["workflow_id"]
        assert all(r["id"]!=other["workflow_id"] for r in call("tns graph list")["workflows"])
    finally:
        http.shutdown();thread.join(timeout=3)


def test_running_graph_cannot_be_deleted_and_history_preserved(workspace,tmp_path,monkeypatch):
    client,hdr=setup_graph(workspace,tmp_path,monkeypatch)
    g=graph("checkpoint")
    rev=save_graph(client,hdr,g)
    active=client.get("/api/graph?view=status",headers=hdr).json["workflow_id"]
    r=client.post("/api/graph",headers=hdr,json={"action":"run","revision":rev})
    assert r.status_code==200,r.data
    payload={"action":"delete","id":active,"revision":rev,"confirm":True}
    blocked=client.post("/api/graph",headers=hdr,json=payload)
    assert blocked.status_code==409 and "execution" in blocked.json["error"]
    # Delete still must be refused when the running workflow is not selected.
    extra=client.post("/api/graph",headers=hdr,json={"action":"new","name":"Unrelated"}).json
    assert extra["workflow_id"]!=active
    assert client.post("/api/graph",headers=hdr,json=payload).status_code==409
    client.post("/api/graph",headers=hdr,json={"action":"open","id":active})
    job=run_worker_job(client,hdr,monkeypatch)
    receipt=wait_graph(client,hdr)
    assert receipt["status"]=="completed",receipt
    deadline=time.monotonic()+3
    while runtime.workflow_running(active) and time.monotonic()<deadline:time.sleep(.01)
    assert not runtime.workflow_running(active)
    folder=state.RUN/job["run_id"]
    checkpoint=folder/"trunk.pt";snapshot=folder/"graph-workflow.json"
    assert checkpoint.is_file() and snapshot.is_file()
    import job_events
    before=checkpoint.read_bytes(),snapshot.read_bytes(),job_events.graph_snapshot(active)
    deleted=client.post("/api/graph",headers=hdr,json=payload)
    assert deleted.status_code==200,deleted.data
    assert deleted.json["workflow_id"]==extra["workflow_id"]
    assert (checkpoint.read_bytes(),snapshot.read_bytes(),job_events.graph_snapshot(active))==before
    assert runtime.latest(active)["status"]=="completed"
    historic=client.get("/api/graph?view=run&workflow="+active,headers=hdr)
    assert historic.status_code==200 and historic.json["run"]["status"]=="completed"
    assert client.get("/api/graph?view=run&workflow=nonexistent",headers=hdr).status_code==400


def test_delete_serializes_against_run_snapshot(workspace,monkeypatch):
    client,hdr=workspace
    enabled=client.post("/api/graph",headers=hdr,json={"action":"mode","enabled":True}).json
    wid,rev=enabled["workflow_id"],enabled["revision"]
    entered,release,delete_entered,done=threading.Event(),threading.Event(),threading.Event(),threading.Event()
    results={}
    key=runtime._root_key()
    def start(graph,workflow_id,revision):
        entered.set()
        assert release.wait(5)
        with runtime._journal_lock:runtime._active[key]=SimpleNamespace(wid=workflow_id)
        return {"ready":True}
    monkeypatch.setattr(runtime,"start",start)
    def run():
        with server.app.test_client() as c:
            results["run"]=c.post("/api/graph",headers=hdr,json={"action":"run","revision":rev}).status_code
    def delete():
        delete_entered.set()
        with server.app.test_client() as c:
            results["delete"]=c.post("/api/graph",headers=hdr,json={"action":"delete","id":wid,"revision":rev,"confirm":True}).status_code
        done.set()
    rt=threading.Thread(target=run);dt=threading.Thread(target=delete)
    try:
        rt.start();assert entered.wait(5)
        dt.start();assert delete_entered.wait(5)
        assert not done.wait(.1),"Delete bypassed the run claim guard"
        release.set();rt.join(5);dt.join(5)
        assert results=={"run":200,"delete":409}
        assert client.get("/api/graph?view=status",headers=hdr).json["workflow_id"]==wid
    finally:
        release.set();rt.join(5)
        if dt.ident is not None:dt.join(5)
        with runtime._journal_lock:runtime._active.pop(key,None)
