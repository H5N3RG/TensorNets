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
    assert client.post("/api/data/library",headers=h,json={"ref":"file:books/one.txt"}).status_code==200
    assert server_training.corpus_path().read_bytes()==CORPUS_B
    import server_agent
    out=server_agent._agent_tool_tns({"command":"tns files list"})
    assert {"file:books/one.txt","upload:old"}.issubset({x["ref"] for x in out["files"]})
    assert server_agent._agent_tool_tns({"command":"tns corpus use file:books/one.txt"})["ok"]
    assert client.post("/api/data/library",headers=h,json={"ref":"upload:old"}).status_code==200
    assert (legacy/"old.txt").read_bytes()==CORPUS_A
    assert server_training.corpus_path()==legacy/"old.txt"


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
