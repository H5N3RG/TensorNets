"""Non-activating imports, persistent store and bounded browsing."""
import json
from pathlib import Path

import pytest

import server_data
import server_training
import server_state
import server_corpus
import config
from test_managed_uploads import isolated, _client, CORPUS_A, CORPUS_B


def test_import_during_job_and_bind_separately(isolated):
    client,h=_client()
    before=json.dumps(server_state.settings["training"],sort_keys=True)
    server_state.jobs["test"]={"type":"trunk"}
    r=client.post("/api/corpus-upload?store_only=yes",headers={**h,"X-Filename":"my.txt"},data=CORPUS_A)
    assert r.status_code==200,r.get_json()
    ref=r.get_json()["upload_id"]
    fp=server_training.upload_file_path(ref.split(":")[1])
    assert fp.parent.parent==isolated/"training_data"
    assert fp.read_bytes()==CORPUS_A
    assert json.dumps(server_state.settings["training"],sort_keys=True)==before
    assert not (isolated/"corpus.txt").exists()
    assert client.post("/api/data/library",headers=h,json={"ref":ref}).status_code==409
    server_state.jobs.clear()
    r=client.get("/api/data/library",headers=h)
    assert r.status_code==200,r.get_json()
    assert any(x["ref"]==ref for x in r.get_json()["files"])
    assert client.get("/api/data/library").status_code==403
    r=client.get("/api/data/library",headers=h,query_string={"ref":ref})
    assert r.get_json()["truncated"] and len(r.get_json()["text"])==8192
    r=client.post("/api/data/library",headers=h,json={"ref":ref,"training":{"hyperparameters":{"train_val_split":0.85}}})
    assert r.status_code==200,r.get_json()
    assert server_training.corpus_path()==fp
    assert server_training.corpus_ready()
    assert server_state.settings["training"]["hyperparameters"]["train_val_split"]==0.85
    assert client.get("/api/data/library",headers=h).get_json()["active_ref"]==ref
    assert client.delete("/api/data/library",headers=h,query_string={"ref":ref}).status_code==409
    rid,rdir,_=server_training.ensure_active_run(fresh=True)
    (rdir/"trunk.pt").write_bytes(b"existing run")
    r=client.post("/api/corpus-upload?store_only=yes",headers=h,data=CORPUS_B)
    ref2=r.get_json()["upload_id"]
    import server_agent
    assert server_agent._agent_tool_tns({"command":"tns corpus use "+ref2})["ok"]
    assert server_state.active_run_id is None
    assert server_training.load_run_meta(rid)["training"]["corpus"]["path"]=="training_data/uploads/"+ref.split(":")[1]+".txt"
    assert (rdir/"trunk.pt").read_bytes()==b"existing run"
    assert fp.read_bytes()==CORPUS_A
    assert server_training.corpus_path().read_bytes()==CORPUS_B
    assert client.delete("/api/data/library",headers=h,query_string={"ref":ref}).status_code==409
    assert fp.read_bytes()==CORPUS_A
    ref3=client.post("/api/corpus-upload?store_only=yes",headers=h,data=CORPUS_A).get_json()["upload_id"]
    fp3=server_training.upload_file_path(ref3.split(":")[1])
    assert client.delete("/api/data/library",query_string={"ref":ref3}).status_code==403
    assert client.delete("/api/data/library",headers=h,query_string={"ref":ref3}).get_json()["removed"]==ref3
    assert not fp3.exists()


def test_legacy_and_manual_inventory_and_traversal(isolated):
    client,h=_client()
    legacy=server_state.RUN/"uploads"
    legacy.mkdir()
    (legacy/"old.txt").write_bytes(CORPUS_A)
    (legacy/"index.json").write_text(json.dumps({"uploads":[{"id":"old","filename":"Old corpus.txt","bytes":len(CORPUS_A)}]}))
    folder=isolated/"training_data"/"books"
    folder.mkdir(parents=True)
    (folder/"one.txt").write_bytes(CORPUS_B)
    (folder/"outside.txt").symlink_to(isolated/"secret.txt")
    (isolated/"secret.txt").write_text("not a dataset")
    refs={x["ref"] for x in client.get("/api/data/library",headers=h).get_json()["files"]}
    assert {"file:books/one.txt","upload:old"}.issubset(refs)
    assert "sample:common-pile.urls" not in refs
    assert "file:books/outside.txt" not in refs
    for bad in ("file:../secret.txt","file:books/../../secret.txt","file:books/outside.txt","file:/etc/passwd"):
        assert client.get("/api/data/library",headers=h,query_string={"ref":bad}).status_code==400
        assert client.post("/api/data/library",headers=h,json={"ref":bad}).status_code==400
        assert client.delete("/api/data/library",headers=h,query_string={"ref":bad}).status_code==400
    assert client.post("/api/data/library",headers=h,json={"ref":"file:books/one.txt"}).status_code==200
    assert server_training.corpus_path().read_bytes()==CORPUS_B
    import server_agent
    out=server_agent._agent_tool_tns({"command":"tns files list"})
    assert {"file:books/one.txt","upload:old"}.issubset({x["ref"] for x in out["files"]})
    assert server_agent._agent_tool_tns({"command":"tns corpus use file:books/one.txt"})["ok"]
    assert client.post("/api/data/library",headers=h,json={"ref":"upload:old"}).status_code==200
    assert (legacy/"old.txt").read_bytes()==CORPUS_A
    assert server_training.corpus_path()==legacy/"old.txt"
    assert client.delete("/api/data/library",headers=h,query_string={"ref":"file:books/one.txt"}).get_json()["removed"]=="file:books/one.txt"
    assert not (folder/"one.txt").exists()
    assert (isolated/"secret.txt").read_text()=="not a dataset"
    assert client.delete("/api/data/library",headers=h,query_string={"ref":"sample:starter_corpus"}).status_code==400


def test_prepared_manifest_inventory_does_not_activate(isolated):
    client,h=_client()
    jid="corpus-"+"0"*16
    folder=server_corpus.job_dir(jid)
    folder.mkdir(parents=True)
    (folder/"result.json").write_text(json.dumps({"tiles":[{"sha256":"0"*64}],"complete":False,
                                                 "clean_bytes":100000,"documents":12,
                                                 "manifest_url":"https://example.org/urls.txt"}))
    rows=client.get("/api/data/library",headers=h).get_json()["files"]
    item=next(x for x in rows if x["ref"]=="prepared:"+jid)
    assert item["complete"] is False and item["tiles"]==1
    assert server_state.settings["training"]["corpus"]["source"]!="prepared"


def test_remove_native_shards_only_manifest_members(isolated):
    import dataset
    client,h=_client()
    folder=isolated/"training_data"/"tokens"
    folder.mkdir(parents=True)
    (folder/"shard_00000.bin").write_bytes(b"\x00"*16)
    (folder/"keep.txt").write_text("unrelated note")
    manifest={"format":dataset.MANIFEST_FORMAT,"total_tokens":8,
              "shards":[{"file":"shard_00000.bin","tokens":8}]}
    (folder/"manifest.json").write_text(json.dumps({**manifest,"shards":[{"file":"keep.txt","tokens":8}]}))
    assert client.delete("/api/data/library",headers=h,query_string={"ref":"shards:tokens"}).status_code==400
    assert (folder/"keep.txt").read_text()=="unrelated note"
    (folder/"manifest.json").write_text(json.dumps(manifest))
    assert client.delete("/api/data/library",headers=h,query_string={"ref":"shards:tokens"}).get_json()["removed"]=="shards:tokens"
    assert not (folder/"manifest.json").exists() and not (folder/"shard_00000.bin").exists()
    assert (folder/"keep.txt").read_text()=="unrelated note"


def test_remove_prepared_manifest_protects_active_and_saved_runs_and_keeps_cache(isolated,monkeypatch):
    import job_events
    client,h=_client()
    jid="corpus-"+"1"*16
    folder=server_corpus.job_dir(jid)
    folder.mkdir(parents=True)
    digest="a"*64
    tile={"sha256":digest,"url":"tns://prepared/"+digest,"size_bytes":4,"format":"jsonl.gz"}
    (folder/"result.json").write_text(json.dumps({"tiles":[tile],"complete":True,"clean_bytes":100000,
                                                  "documents":12,"manifest_url":"https://example.org/urls.txt"}))
    cache=server_corpus.cache_dir();cache.mkdir(parents=True)
    (cache/digest).write_bytes(b"tile")
    eid=job_events.begin("corpus",corpus_id=jid)
    job_events.finish(eid,"completed")
    ref="prepared:"+jid
    monkeypatch.setitem(server_corpus._active,jid,{"test":True})
    assert client.delete("/api/data/library",headers=h,query_string={"ref":ref}).status_code==409
    server_corpus._active.pop(jid)
    c=server_state.settings["training"]["corpus"]
    original=dict(c)
    c.update(source="prepared",build_id=jid,tiles=[tile])
    assert client.delete("/api/data/library",headers=h,query_string={"ref":ref}).status_code==409
    frozen=server_state.RUN/"saved"
    frozen.mkdir()
    (frozen/"run.json").write_text(json.dumps({"training":server_state.settings["training"]}))
    c.clear();c.update(original)
    (frozen/"trunk.pt").write_bytes(b"checkpoint")
    rows=client.get("/api/data/library",headers=h).get_json()["files"]
    item=next(x for x in rows if x["ref"]==ref)
    assert not item["delete_blockers"]
    assert any("saved" in x and "trunk.pt" in x for x in item["delete_warnings"])
    assert client.delete("/api/data/library",headers=h,query_string={"ref":ref}).status_code==409
    (frozen/"trunk.pt").unlink()
    # Metrics and metadata left after Model Manager deletion must not be ghost blockers.
    (frozen/server_state.METRICS_FILE).write_text("{}")
    rows=client.get("/api/data/library",headers=h).get_json()["files"]
    assert not next(x for x in rows if x["ref"]==ref)["delete_blockers"]
    assert not next(x for x in rows if x["ref"]==ref)["delete_warnings"]
    r=client.delete("/api/data/library",headers=h,query_string={"ref":ref})
    assert r.get_json()=={"removed":ref,"cache_retained":True},r.get_json()
    assert not folder.exists() and (cache/digest).read_bytes()==b"tile"
    assert (frozen/"run.json").exists() and (frozen/server_state.METRICS_FILE).exists()
    assert client.get("/api/jobs/"+eid,headers=h).status_code==200
    assert not any(x["ref"]==ref for x in client.get("/api/data/library",headers=h).get_json()["files"])


def test_dormant_text_path_does_not_block_deletion_when_shards_selected(isolated):
    client,h=_client()
    import dataset
    folder=isolated/"training_data";folder.mkdir(exist_ok=True)
    file=folder/"old.txt";file.write_bytes(CORPUS_A)
    shards=folder/"shards";shards.mkdir()
    (shards/"shard_00000.bin").write_bytes(b"\x00"*16)
    (shards/"manifest.json").write_text(json.dumps({"format":dataset.MANIFEST_FORMAT,"total_tokens":8,
        "shards":[{"file":"shard_00000.bin","tokens":8}]}))
    c=server_state.settings["training"]["corpus"]
    c.update(source="path",path="training_data/old.txt",shards_dir="training_data/shards")
    rows=client.get("/api/data/library",headers=h).get_json()["files"]
    assert not next(x for x in rows if x["ref"]=="file:old.txt")["delete_blockers"]
    assert next(x for x in rows if x["ref"]=="shards:shards")["delete_blockers"]
    assert client.delete("/api/data/library",headers=h,query_string={"ref":"file:old.txt"}).status_code==200


def test_identical_upload_content_not_same_selected_file(isolated):
    client,h=_client()
    def upload():
        return client.post("/api/corpus-upload?store_only=yes",headers=h,data=CORPUS_A).get_json()["upload_id"]
    a,b=upload(),upload()
    assert a!=b
    assert client.post("/api/data/library",headers=h,json={"ref":a}).status_code==200
    # Deliberately leave stale managed-upload receipt while changing the actual path.
    server_state.settings["training"]["corpus"]["path"]="training_data/uploads/"+b.split(":")[1]+".txt"
    assert server_training.active_managed_corpus() is None
    rows=client.get("/api/data/library",headers=h).get_json()["files"]
    assert not next(x for x in rows if x["ref"]==a)["delete_blockers"]
    assert next(x for x in rows if x["ref"]==b)["delete_blockers"]
    assert client.delete("/api/data/library",headers=h,query_string={"ref":a}).status_code==200

def test_force_only_overrides_historical_dependencies(isolated):
    client,h=_client()
    folder=isolated/"training_data";folder.mkdir(exist_ok=True)
    file=folder/"historical.txt";file.write_bytes(CORPUS_A)
    ref="file:historical.txt"
    assert client.post("/api/data/library",headers=h,json={"ref":ref}).status_code==200
    rid,rdir,_=server_training.ensure_active_run(fresh=True)
    (rdir/"trunk.pt").write_bytes(b"checkpoint")
    assert client.delete("/api/data/library",headers=h,query_string={"ref":ref,"force":"true"}).status_code==409
    server_training.activate_corpus_ref("bundled")
    item=next(x for x in client.get("/api/data/library",headers=h).json["files"] if x["ref"]==ref)
    assert not item["delete_blockers"] and any(rid in w for w in item["delete_warnings"])
    assert client.delete("/api/data/library",headers=h,query_string={"ref":ref}).status_code==409
    pinned=server_training.load_run_meta(rid)["training"]
    server_state.preparing_jobs["test"]={"node":"test","run_id":rid,"training":pinned}
    try:
        assert client.delete("/api/data/library",headers=h,query_string={"ref":ref,"force":"true"}).status_code==409
    finally:
        server_state.preparing_jobs.pop("test")
    import server_agent
    out=server_agent._agent_tool_tns({"command":"tns files delete file:historical.txt --force"})
    assert out["deleted"]==ref and not file.exists()
    assert (rdir/"trunk.pt").read_bytes()==b"checkpoint" and (rdir/"run.json").is_file()
    with pytest.raises(ValueError,match="different pinned corpus"):
        server_training.ensure_active_run(resume_run_id=rid)


def test_force_prepared_history_removes_only_library_manifest(isolated):
    client,h=_client()
    jid="corpus-"+"2"*16;ref="prepared:"+jid
    folder=server_corpus.job_dir(jid);folder.mkdir(parents=True)
    digest="b"*64
    tile={"sha256":digest,"url":"tns://prepared/"+digest,"size_bytes":10,"format":"original-v1","origin_url":"https://example.org/data.jsonl"}
    (folder/"result.json").write_text(json.dumps({"tiles":[tile],"stored_bytes":10,"complete":True,"text_mode":"original-v1","manifest_url":"https://example.org/list.txt"}))
    cache=server_corpus.cache_dir();cache.mkdir(parents=True)
    (cache/digest).write_bytes(b"0123456789")
    original=dict(server_state.settings["training"]["corpus"])
    server_state.settings["training"]["corpus"].update(source="prepared",build_id=jid,tiles=[tile])
    rid,rdir,_=server_training.ensure_active_run(fresh=True);(rdir/"trunk.pt").write_bytes(b"keep")
    server_state.settings["training"]["corpus"]=original
    server_state.active_run_id=None
    assert client.delete("/api/data/library",headers=h,query_string={"ref":ref}).status_code==409
    out=client.delete("/api/data/library",headers=h,query_string={"ref":ref,"force":"true"})
    assert out.status_code==200 and out.json["cache_retained"]
    assert not folder.exists() and (cache/digest).read_bytes()==b"0123456789" and (rdir/"trunk.pt").read_bytes()==b"keep"
