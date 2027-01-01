"""Explicit preparation preserves original bytes and is independent of model jobs."""
import gzip
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import config
import corpus_store
import preprocessing
import tokenizer

class Peer:
    def __init__(self,root):
        self.root=root
        self.cache=root/"dataset_cache"
        self.cache.mkdir(parents=True)
    def publish(self,tile):
        assert corpus_store._verify_file(self.cache/tile["sha256"],tile)

def source(peer,filtered):
    raw=gzip.compress("".join(json.dumps({"text":f"doc {i} " + chr(65+i%26)*160,"id":str(i)})+"\n"
                 for i in range(500) for _ in range(3)).encode())
    import hashlib
    sha=hashlib.sha256(raw).hexdigest()
    d={"sha256":sha,"size_bytes":len(raw),"url":"tns://prepared/"+sha,"format":"original-v1",
       "origin_url":"https://modelscope.cn/datasets/common-pile/"+("stackv2_edu_filtered" if filtered else "stackv2")+"/resolve/"+"a"*40+"/data.json.gz"}
    (peer.cache/sha).write_bytes(raw)
    return d,raw

def test_optional_dedup_skips_provider_curated_sources(tmp_path):
    peer=Peer(tmp_path)
    for filtered in (True,False):
        tile,raw=source(peer,filtered)
        t=config.default_training()
        t["experts"]=[]
        t["model"]["ctx_len"]=16
        t["corpus"].update(source="prepared",tiles=[tile],token_budget=6000)
        t["hyperparameters"]["train_val_split"]=.8
        spec=preprocessing.recipe(t,{"kind":"prepared","tiles":[tile]},deduplicate=True)
        assert preprocessing.known_curation(tile)==filtered
        def no_fetch(*a):pytest.fail("Source already in verified local cache")
        out=preprocessing.prepare(spec,t,peer,no_fetch,deduplicate=True)
        assert out["curation"]==("already-provider-filtered" if filtered else "exact-dedup")
        assert (peer.cache/tile["sha256"]).read_bytes()==raw
        tr,va=preprocessing.read_shards(out,peer.cache,lambda t,c:corpus_store.fetch_tile(t,c))[0]
        assert len(tr)+len(va)==6000
        assert tr.dtype==np.dtype("<u4")
        assert (tr<256).all() and (va<256).all()
        if not filtered:
            ledgers=list((peer.root/"token_cache").rglob("provenance.jsonl"))
            ledger=next(p for p in ledgers if corpus_store.hash_file(p)[0]==out["shards"][0]["provenance_sha256"])
            hashes=[json.loads(line)["text_sha256"] for line in ledger.read_text().splitlines()]
            assert len(hashes)==len(set(hashes))

def test_local_bpe_preparation_without_model(tmp_path):
    peer=Peer(tmp_path)
    raw=("Some useful training corpus. A number of distinct examples.\n"*1500).encode()
    import hashlib
    sha=hashlib.sha256(raw).hexdigest()
    tile={"sha256":sha,"size_bytes":len(raw),"url":"tns://prepared/"+sha,"format":"original-v1","origin_url":"https://local.invalid/corpus.txt"}
    (peer.cache/sha).write_bytes(raw)
    t=config.default_training()
    t["experts"]=[]
    t["tokenizer"].update(type="bpe",vocab_size=512)
    t["model"].update(ctx_len=16,vocab_size=512)
    spec=preprocessing.recipe(t,{"kind":"local","tile":tile})
    result=preprocessing.prepare(spec,t,peer,lambda *a:pytest.fail("No network needed"))
    assert result["curation"]=="skipped"
    assert tokenizer.BPETokenizer.from_json(result["tokenizer_json"]).sha256()==result["tokenizer_hash"]
    assert (peer.cache/sha).read_bytes()==raw
    tr,va=preprocessing.read_shards(result,peer.cache,lambda t,c:corpus_store.fetch_tile(t,c))[0]
    assert len(tr)>16 and len(va)>16
    assert (tr<512).all() and (va<512).all()
