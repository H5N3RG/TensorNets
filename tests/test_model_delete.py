"""Authenticated, exact checkpoint deletion without cascading through a run."""


def test_delete_protects_dependencies_and_preserves_history(tmp_path, monkeypatch):
    import config, server, server_state, server_openai
    from test_phase6_openai_mcp import _build_trained_modern_tiny_run
    run_root=tmp_path/"run"; rid="delete-demo"; folder=run_root/rid
    training,_=_build_trained_modern_tiny_run(folder,rid)
    cfg=config.defaults();cfg["training"]=training
    cfg["roles"]["coordinator"]=True
    for k,v in {"RUN":run_root,"settings":cfg,"TOKEN":"delete-test",
                "active_run_id":rid,"active":{},"jobs":{},"pipeline":None,
                "merge_running":False,"result":{}, "event":lambda *a,**kw:None}.items():
        monkeypatch.setattr(server_state,k,v)
    preserved={p.name:p.read_bytes() for p in (folder/"run.json",folder/"tokenizer.json",folder/"corpus_src.txt")}
    (folder/"metrics.jsonl").write_text('{"name":"trunk","step":3,"loss":1.25}\n')
    (folder/"logs.jsonl").write_text('{"message":"training finished"}\n')
    preserved.update({name:(folder/name).read_bytes() for name in ("metrics.jsonl","logs.jsonl")})
    headers={"X-Token":server_state.TOKEN}
    c=server.app.test_client()
    def details(variant):
        r=c.get("/api/inference/details",query_string={"model":rid+":"+variant},headers=headers)
        assert r.status_code==200,r.data
        return r.json
    def delete(variant,rev=None,**kw):
        return c.delete("/api/inference/models",headers=kw.get("headers",headers),
                        json={"model":kw.get("ref",rid+":"+variant),
                              "revision":rev or server_openai.artifact_revision(server_openai.model_artifact(folder,variant))})
    rev=details("merged")["delete_revision"]
    assert delete("merged",rev,headers={}).status_code==403
    assert delete("merged",rev,ref="tensornets:merged").status_code==400
    assert delete("merged",rev,ref="../escape:merged").status_code==400
    assert delete("merged","stale").status_code==409
    server_state.jobs["worker"]={}
    assert delete("merged",rev).status_code==409
    server_state.jobs.clear()
    server_state.active["worker"]={}
    assert delete("merged",rev).status_code==409
    server_state.active.clear()
    server_state.pipeline={"status":"running"}
    assert delete("merged",rev).status_code==409
    server_state.pipeline=None
    with server_state.inference_lock:
        assert delete("merged",rev).status_code==409
    federation=server_state.federation
    monkeypatch.setattr(federation,"pending_leases",{"lease":{"run_id":rid}})
    assert delete("merged",rev).status_code==409
    federation.pending_leases.clear()
    # Protect a trunk which is part of expert variants.
    assert "dependent expert" in details("trunk")["delete_blocked"]
    assert delete("trunk").status_code==409
    assert (folder/"trunk.pt").is_file()
    # Symlink targets may never be removed through the model manager.
    expert=folder/"expert0.pt"; original=expert.read_bytes()
    outside=tmp_path/"outside.pt"; outside.write_bytes(original)
    expert.unlink();expert.symlink_to(outside)
    assert delete("expert0","irrelevant").status_code==409
    assert outside.read_bytes()==original and expert.is_symlink()
    expert.unlink();expert.write_bytes(original)
    # A new replacement must not be deleted with a revision from before the replacement.
    old=details("expert0")["delete_revision"]
    replacement=folder/"replacement.pt";replacement.write_bytes(original);replacement.replace(expert)
    assert delete("expert0",old).status_code==409
    assert delete("expert0").status_code==200
    assert not expert.exists() and (folder/"expert1.pt").exists()
    assert delete("expert1").status_code==200
    assert delete("trunk").status_code==200
    assert not (folder/"trunk.pt").exists()
    # Independent merged file is still usable after all underlying checkpoints are removed.
    res=c.post("/api/inference/chat",headers=headers,json={"model":rid+":merged",
        "messages":[{"role":"user","content":"Test"}],"max_tokens":2,"temperature":0})
    assert res.status_code==200,res.data
    assert delete("merged",rev).status_code==200
    assert delete("merged",rev).status_code==404
    assert not (folder/"merged.safetensors").exists()
    assert c.get("/api/inference/models",headers=headers).json["data"]==[]
    assert all((folder/name).read_bytes()==data for name,data in preserved.items())
    assert server_state.active_run_id==rid
