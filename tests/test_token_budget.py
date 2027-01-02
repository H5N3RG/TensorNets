"""Schema-2 causal preparation: a budget is a cap, not generated padding."""
import copy
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import config
import corpus_store
import corpus_tokens
import preprocessing
import tokenizer
from test_preprocessing import Peer
from test_nodetorch import workspace
from test_network_rework import isolated_net_server  # noqa: F401


def _tile(peer,raw,suffix="jsonl.gz",name="data"):
    digest=hashlib.sha256(raw).hexdigest()
    tile={"sha256":digest,"size_bytes":len(raw),"url":"tns://prepared/"+digest,
          "origin_url":f"https://example.org/{name}.{suffix}","format":"original-v1"}
    (peer.cache/digest).write_bytes(raw)
    return tile


def _training(budget,mode="up_to",specialists=0,kind="byte"):
    t=config.default_training()
    t["experts"]=[{"name":f"specialist{i}","width":32} for i in range(specialists)]
    t["model"].update(ctx_len=16,vocab_size=256 if kind=="byte" else 258)
    if specialists:t["model"]["arch_type"]="flexolmo"
    t["tokenizer"].update(type=kind,vocab_size=256 if kind=="byte" else 258)
    t["corpus"].update(token_budget=budget,token_budget_mode=mode)
    t["hyperparameters"].update(train_val_split=.8)
    return t


def _acquired(peer,t):
    # Several separate original files, each containing unique text.
    docs=[f"document number {i:04d} data piece " + chr(65+i%26)*80 for i in range(600)]
    tiles=[_tile(peer,gzip.compress("".join(json.dumps({"text":d})+"\n" for d in docs[k::3]).encode()),name=f"data{k}") for k in range(3)]
    t["corpus"].update(source="prepared",tiles=tiles)
    return docs,tiles


def _no_fetch(*a):pytest.fail("Unexpected external data download")


def test_up_to_acquired_keeps_underfill_and_all_shards_one_pass(tmp_path,monkeypatch):
    peer=Peer(tmp_path)
    t=_training(250_000,specialists=2)
    docs,tiles=_acquired(peer,t)
    spec=preprocessing.recipe(t,{"kind":"prepared","tiles":tiles})
    original=tokenizer.ByteTokenizer.encode
    calls=[]
    def measured(self,text):calls.append(text);return original(self,text)
    monkeypatch.setattr(tokenizer.ByteTokenizer,"encode",measured)
    result=preprocessing.prepare(spec,t,peer,_no_fetch)
    assert result["schema"]==2 and result["underfilled"]
    assert result["tokens"]==sum(len(d.encode()) for d in docs)
    assert len(result["shards"])==3 and len(calls)==len(docs) and set(calls)==set(docs)
    digests=set()
    for i,shard in enumerate(result["shards"]):
        tr,va=preprocessing.read_shards(result,peer.cache,lambda q,c:corpus_store.fetch_tile(q,c),[i])[0]
        assert shard["counts"]=={"train":len(tr),"val":len(va)}
        assert min(shard["counts"].values())>=18
        ledger=next(p for p in (peer.root/"token_cache").rglob("provenance.jsonl")
                    if corpus_store.hash_file(p)[0]==shard["provenance_sha256"])
        for line in ledger.read_text().splitlines():
            entry=json.loads(line);digest=entry["text_sha256"]
            assert digest not in digests and int(digest[:16],16)%3==i
            digests.add(digest)
    assert len(digests)==len(docs)
    # Verified partial product is retained and a repeated request does not
    # tokenize or read the original records again.
    monkeypatch.setattr(tokenizer.ByteTokenizer,"encode",lambda *a:pytest.fail("Re-encoded cached product"))
    assert preprocessing.prepare(spec,t,peer,_no_fetch)==result


def test_exact_acquired_refuses_underfill_but_retains_verified_cache(tmp_path,monkeypatch):
    peer=Peer(tmp_path)
    t=_training(250_000,"exact",specialists=2)
    _,tiles=_acquired(peer,t)
    spec=preprocessing.recipe(t,{"kind":"prepared","tiles":tiles})
    with pytest.raises(ValueError,match="underfilled.*exact"):
        preprocessing.prepare(spec,t,peer,_no_fetch)
    manifests=list((peer.root/"token_cache").rglob("complete.json"))
    assert len(manifests)==1
    receipt=json.loads(manifests[0].read_text())
    assert sum(sum(row.values()) for row in receipt["counts"])<spec["token_budget"]
    assert all(min(row.values())>=18 for row in receipt["counts"])
    monkeypatch.setattr(corpus_tokens,"iter_records",lambda *a:pytest.fail("Discarded verified partial cache"))
    with pytest.raises(ValueError,match="underfilled.*exact"):
        preprocessing.prepare(spec,t,peer,_no_fetch)


@pytest.mark.parametrize("kind",["byte","bpe"])
def test_local_tokens_obey_cap_and_remainders(tmp_path,kind):
    peer=Peer(tmp_path)
    raw=("éine Zeile mit Testdaten. " * 1200).encode()
    tile=_tile(peer,raw,suffix="txt")
    t=_training(1025,"exact",specialists=2,kind=kind)
    spec=preprocessing.recipe(t,{"kind":"local","tile":tile})
    result=preprocessing.prepare(spec,t,peer,_no_fetch)
    assert result["tokens"]==1025 and not result["underfilled"]
    assert result["token_budget_mode"]=="exact"
    assert sum(sum(row["counts"].values()) for row in result["shards"])==1025
    assert [sum(row["counts"].values()) for row in result["shards"]]==[342,342,341]
    if kind=="byte":
        actual=[]
        for tr,va in preprocessing.read_shards(result,peer.cache,lambda q,c:corpus_store.fetch_tile(q,c)):
            actual.extend(tr.tolist()+va.tolist())
        assert bytes(actual)==raw[:1025]
    assert (peer.cache/tile["sha256"]).read_bytes()==raw


def test_local_underfilled_mode_and_tamper_validation(tmp_path):
    peer=Peer(tmp_path)
    raw=(b"abcd "*300)
    tile=_tile(peer,raw,suffix="txt")
    t=_training(2000)
    spec=preprocessing.recipe(t,{"kind":"local","tile":tile})
    result=preprocessing.prepare(spec,t,peer,_no_fetch)
    assert result["tokens"]==len(raw) and result["underfilled"]
    for change in ({"tokens":result["tokens"]+1},{"underfilled":False},{"token_budget_mode":"exact"},{"deduplicate_requested":True}):
        with pytest.raises(ValueError):preprocessing.validate_result(result|change,spec)
    bad=copy.deepcopy(result);bad["shards"][0]["counts"]["val"]+=1
    with pytest.raises(ValueError):preprocessing.validate_result(bad,spec)
    t["corpus"]["token_budget_mode"]="exact"
    strict=preprocessing.recipe(t,{"kind":"local","tile":tile})
    assert preprocessing.identity(strict)!=preprocessing.identity(spec)
    with pytest.raises(ValueError,match="underfilled.*exact"):
        preprocessing.prepare(strict,t,peer,_no_fetch)
    product=peer.root/"preprocessing"/(preprocessing.identity(strict)+"-verbatim")/"prepared-product.json"
    assert product.is_file() and json.loads(product.read_text())["tokens"]==len(raw)


def test_dedup_selection_and_old_recipe_identity_are_distinct(tmp_path):
    peer=Peer(tmp_path)
    t=_training(250_000)
    text=[f"individual record {i:04d} "+("y"*50) for i in range(300)]
    raw=gzip.compress("".join(json.dumps({"text":d})+"\n" for d in text*2).encode())
    tile=_tile(peer,raw);t["corpus"].update(source="prepared",tiles=[tile])
    src={"kind":"prepared","tiles":[tile]}
    a=preprocessing.recipe(t,src);b=preprocessing.recipe(t,src,deduplicate=True)
    old={k:v for k,v in a.items() if k not in ("token_budget_mode","deduplicate")};old["schema"]=1
    assert len({preprocessing.identity(x) for x in (a,b,old)})==3
    plain=preprocessing.prepare(a,t,peer,_no_fetch)
    dedup=preprocessing.prepare(b,t,peer,_no_fetch,deduplicate=True)
    assert plain["tokens"]==2*dedup["tokens"]
    with pytest.raises(ValueError):preprocessing.validate_result(plain,b)
    with pytest.raises(ValueError):preprocessing.prepare(a,t,peer,_no_fetch,deduplicate=True)


def test_force_local_byte_preparation_protocol_and_pinned_spec(workspace,tmp_path,monkeypatch):
    import server_preprocessing as sp
    import server_state as state
    import server_data
    import prepared_peer
    import preprocessing_worker
    from workspace_fixtures import setup_workspace as setup_graph
    client,hdr=setup_graph(workspace,tmp_path,monkeypatch)
    # Existing direct-byte training still works without preparation, but
    # explicit graph preparation must actually publish an immutable product.
    t=_training(80_000)
    t["corpus"].update(source="path",path=str(server_data.root()/"graph.txt"))
    t=config.validate_training(t)
    state.nodes["graph-worker"]["protocol"]=17
    with pytest.raises(ValueError,match="protocol 18"):
        sp.start("graph-worker",training=t,force=True)
    state.nodes["graph-worker"]["protocol"]=18
    start=sp.start("graph-worker",training=t,force=True)
    assert start["status"]=="queued" and start["token_budget"]==80_000
    folder=sp.directory(start["id"])
    spec=json.loads((folder/"spec.json").read_text())
    assert preprocessing.identity(spec)==start["id"] and spec["schema"]==2
    peer=prepared_peer.Peer("http://127.0.0.1:8700",tmp_path/"budget-worker"/".tensornets")
    def poll(protocol):
        r=client.post("/api/poll",headers=hdr,json={"name":"graph-worker","protocol":protocol,"device":"cpu",
              "capabilities":{"backend":"cpu","protocol":protocol},"corpus_peer":peer.advertise()})
        assert r.status_code==200,r.data
        return r.json["preprocessing_job"]
    def invoke(path,body=None):
        with client.application.test_client() as c:
            r=c.get(path,headers=hdr) if body is None else c.post(path,headers=hdr,json=body)
            assert r.status_code==200,(path,r.data)
            return r.data
    def download(path,out,size):
        raw=invoke(path);assert len(raw)==size;out.write(raw)
    try:
        assert poll(17) is None
        packet=poll(18);assert packet and packet["spec"]==spec
        preprocessing_worker.run(packet,peer,invoke,download)
        status=sp.status(t,force=True)
        assert status["status"]=="complete" and status["underfilled"]
        assert status["tokens"]==(server_data.root()/"graph.txt").stat().st_size
        assert status["shard_counts"]==[sp.lookup(t,spec=spec)["shards"][0]["counts"]]
        assert sp.start("graph-worker",training=t,force=True)["id"]==start["id"]
    finally:peer.close()
