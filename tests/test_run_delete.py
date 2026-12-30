import json
import pytest
import server_state as state
import server_training as training
import server_runs
import server_agent
import job_events
from test_managed_uploads import isolated,_client,CORPUS_A


def test_run_inventory_and_delete_preserves_other_runs_and_dataset(isolated):
    client,h=_client()
    source=isolated/"corpus.txt";source.write_bytes(CORPUS_A)
    rid,rdir,_=training.ensure_active_run(fresh=True)
    (rdir/"trunk.pt").write_bytes(b"weights")
    (rdir/state.METRICS_FILE).write_text("{}\n")
    event=job_events.begin("training",run_id=rid);job_events.finish(event,"completed")
    rid2,rdir2,_=training.ensure_active_run(fresh=True)
    (rdir2/"trunk.pt").write_bytes(b"other weights")
    ev2=job_events.begin("training",run_id=rid2);job_events.finish(ev2,"completed")
    row=next(x for x in client.get("/api/runs",headers=h).json["runs"] if x["run_id"]==rid)
    rev=row["delete_revision"]
    assert client.delete("/api/runs/"+rid,query_string={"revision":rev}).status_code==403
    assert client.delete("/api/runs/"+rid,headers=h,query_string={"revision":"0"*64}).status_code==409
    state.preparing_jobs["test"]={"node":"test","run_id":rid,"training":training.load_run_meta(rid)["training"]}
    try:
        assert client.delete("/api/runs/"+rid,headers=h,query_string={"revision":rev}).status_code==409
    finally:
        state.preparing_jobs.pop("test")
    r=client.delete("/api/runs/"+rid,headers=h,query_string={"revision":rev})
    assert r.status_code==200,r.json
    assert r.json["deleted"]==rid and not rdir.exists()
    assert rdir2.exists() and source.read_bytes()==CORPUS_A
    assert job_events.get(event) and not job_events.get(event,overview=True)
    assert job_events.get(ev2,overview=True)
    state.event("test","late event",run_id=rid)
    training.curve("trunk",1,2.0,run_id=rid)
    assert not rdir.exists()


def test_empty_saved_run_deletable_and_active_pointer_detached(isolated):
    rid,rdir,_=training.ensure_active_run(fresh=True)
    with pytest.raises(ValueError,match="--confirm"):
        server_agent._agent_tool_tns({"command":"tns run delete "+rid})
    out=server_agent._agent_tool_tns({"command":"tns run delete "+rid+" --confirm"})
    assert out["deleted"]==rid and state.active_run_id is None and not rdir.exists()


@pytest.mark.parametrize("run_id",["..",".","legacy","uploads"])
def test_delete_refuses_reserved_runs(isolated,run_id):
    with pytest.raises(ValueError):
        server_runs.delete(run_id,"0"*64)


def test_terminal_cli_passes_force_and_revision_to_live_api(isolated,monkeypatch):
    import cli
    client,h=_client()
    old=isolated/"training_data"/"old.txt";old.parent.mkdir(exist_ok=True);old.write_bytes(CORPUS_A)
    assert client.post("/api/data/library",headers=h,json={"ref":"file:old.txt"}).status_code==200
    rid,rdir,_=training.ensure_active_run(fresh=True);(rdir/"trunk.pt").write_bytes(b"old weights")
    training.activate_corpus_ref("bundled")
    calls=[]
    def request(url,token,method,path,payload=None):
        calls.append((method,path))
        r=client.open(path,method=method,headers=h,json=payload)
        assert r.status_code==200,r.json
        return r.json
    monkeypatch.setattr(cli,"_cli_coord_request",request)
    monkeypatch.setattr(cli.config,"load",lambda:state.settings)
    monkeypatch.setattr(cli.config,"token",lambda:state.TOKEN)
    assert cli.main(["files","delete","file:old.txt","--force"])==0
    assert "force=true" in calls[-1][1] and not old.exists()
    assert cli.main(["run","delete",rid,"--confirm"])==0
    assert calls[-1][0]=="DELETE" and "revision=" in calls[-1][1] and not rdir.exists()


def test_run_lease_blocker_visible_and_enforced(isolated,monkeypatch):
    import threading
    from types import SimpleNamespace
    rid,rdir,_=training.ensure_active_run(fresh=True)
    fed=SimpleNamespace(_lock=threading.RLock(),active_leases={"lease":{"run_id":rid}},pending_leases={},lease_tokens={})
    monkeypatch.setattr(state,"federation",fed)
    row=next(x for x in server_runs.inventory()["runs"] if x["run_id"]==rid)
    assert "federated lease" in row["delete_blocker"]
    with pytest.raises(server_runs.RunInUse,match="federated lease"):
        server_runs.delete(rid,row["delete_revision"])
    assert rdir.exists()


def test_evaluation_reservation_protects_run_and_data(isolated,monkeypatch):
    client,h=_client()
    file=isolated/"training_data"/"validation.txt";file.parent.mkdir(exist_ok=True);file.write_bytes(CORPUS_A)
    assert client.post("/api/data/library",headers=h,json={"ref":"file:validation.txt"}).status_code==200
    rid,rdir,_=training.ensure_active_run(fresh=True);(rdir/"trunk.pt").write_bytes(b"weights")
    training.activate_corpus_ref("bundled")
    def during_eval(run_id,**_):
        row=next(x for x in server_runs.inventory()["runs"] if x["run_id"]==rid)
        assert "evaluated" in row["delete_blocker"]
        with pytest.raises(server_runs.RunInUse):server_runs.delete(rid,row["delete_revision"])
        assert client.delete("/api/data/library",headers=h,query_string={"ref":"file:validation.txt","force":"true"}).status_code==409
        return {}
    monkeypatch.setattr(training,"_evaluate_run_variants",during_eval)
    training.evaluate_run_variants(rid)
    assert not state.evaluating_runs
