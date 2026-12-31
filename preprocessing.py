"""Explicit, immutable data-preparation products. No model or optimizer is involved."""
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import corpus_tokens
import corpus_store as store
import dataset
import tokenizer
import core

PROTOCOL = 12
TOKEN_FORMAT = "tokens-u32-v1"

def identity(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",",":")).encode()).hexdigest()

def known_curation(tile):
    # A provider claim, not a local content-quality certification. Unknown
    # providers and raw Stack v2 intentionally never get this classification.
    p = urlsplit(tile.get("origin_url", ""))
    parts = p.path.split("/")
    return (p.hostname == "modelscope.cn" and len(parts) >= 7 and
            parts[1:3] == ["datasets", "common-pile"] and parts[3].endswith("_filtered") and
            parts[4] == "resolve" and len(parts[5]) == 40)

def recipe(training, source, explicit_hash=""):
    import architecture
    return {"schema":1,"source":source,"tokenizer_type":training["tokenizer"]["type"],
            "vocab_size":training["tokenizer"]["vocab_size"],
            "explicit_tokenizer_sha256":explicit_hash,
            "token_budget":training["corpus"]["token_budget"],
            "shard_count":architecture.data_shard_count(training),
            "ctx_len":training["model"]["ctx_len"],
            "seed":training["hyperparameters"]["seed"],
            "val_ratio":1-training["hyperparameters"]["train_val_split"]}

def token_descriptor(path, cache, *, format=TOKEN_FORMAT):
    digest,n=store.hash_file(path)
    tile={"sha256":digest,"size_bytes":n,"url":"tns://prepared/"+digest,"format":format}
    tile=store.validate_tile(tile)
    dst=Path(cache)/digest
    dst.parent.mkdir(parents=True,exist_ok=True)
    if not store._verify_file(dst,tile):
        with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
            stage=Path(tmp)/"blob"
            try:os.link(path,stage)
            except OSError:shutil.copyfile(path,stage)
            os.replace(stage,dst)
    return tile

def descriptors(result):
    return [tile for row in result["shards"] for tile in (row["train"],row["val"])]

def validate_result(result, spec):
    if not isinstance(result,dict) or result.get("recipe_id")!=identity(spec):
        raise ValueError("Preparation recipe mismatch")
    tok=tokenizer.ByteTokenizer() if spec["tokenizer_type"]=="byte" else tokenizer.BPETokenizer.from_json(result["tokenizer_json"])
    if tok.sha256()!=result.get("tokenizer_hash") or tok.vocab_size>spec["vocab_size"]:
        raise ValueError("Invalid prepared tokenizer")
    if spec["explicit_tokenizer_sha256"] and tok.sha256()!=spec["explicit_tokenizer_sha256"]:
        raise ValueError("Prepared tokenizer differs from the requested tokenizer")
    rows=result.get("shards")
    if not isinstance(rows,list) or len(rows)!=spec["shard_count"]:raise ValueError("Invalid prepared shard count")
    if spec.get("post_objective")=="sft":
        from posttraining_data import FORMAT,TEMPLATE
        if result.get("objective")!="sft" or result.get("template")!=TEMPLATE or len(rows)!=1:
            raise ValueError("Invalid SFT preparation")
        counts=result.get("examples",{})
        if not isinstance(counts,dict) or set(counts)!={"train","val"}:raise ValueError("Missing SFT split counts")
        for split in ("train","val"):
            tile=store.validate_tile(rows[0][split])
            if type(counts[split]) is not int or counts[split]<1 or tile["format"]!=FORMAT or tile["size_bytes"]!=counts[split]*spec["ctx_len"]*8:
                raise ValueError("Invalid SFT artifact shape")
        if type(result.get("tokens")) is not int or not 1<=result["tokens"]<=spec["token_budget"]:
            raise ValueError("Invalid SFT token budget")
        return result
    for i,row in enumerate(rows):
        if not isinstance(row,dict):raise ValueError("Invalid prepared shard")
        if spec["source"]["kind"]=="prepared":
            base,extra=divmod(spec["token_budget"],spec["shard_count"])
            budget=base+(i<extra);val=max(spec["ctx_len"]+2,int(budget*spec["val_ratio"]))
            if row["train"]["size_bytes"]!=4*(budget-val) or row["val"]["size_bytes"]!=4*val:
                raise ValueError("Prepared artifact does not satisfy the pinned token budget")
        for split in ("train","val"):
            t=store.validate_tile(row[split])
            if t["format"]!=TOKEN_FORMAT or t["size_bytes"]//4<spec["ctx_len"]+2:
                raise ValueError("Invalid prepared token shard")
    return result

def read_shards(result, cache, acquire, indices=None):
    rows=result["shards"]
    selected=range(len(rows)) if indices is None else indices
    return [tuple(np.memmap(acquire(rows[i][split],cache),dtype="<u4",mode="r") for split in ("train","val")) for i in selected]


def prepare(spec, training, peer, fetch, *, tokenizer_json=None, deduplicate=False, progress=lambda **kw:None):
    """Run on a data worker; original file bytes are never rewritten."""
    if spec.get("post_objective")=="sft":
        import posttraining_data
        if deduplicate or not tokenizer_json:raise ValueError("SFT requires explicit pinned BPE tokenizer and no implicit curation")
        return posttraining_data.prepare(spec,peer,fetch,tokenizer.BPETokenizer.from_json(tokenizer_json),progress)
    source=spec["source"]
    root=peer.root/"preprocessing"/(identity(spec)+("-dedup" if deduplicate else "-verbatim"))
    root.mkdir(parents=True,exist_ok=True)
    auto_tokenizer=root/"tokenizer.json"
    if not tokenizer_json and spec["tokenizer_type"]=="bpe" and auto_tokenizer.is_file():
        tokenizer_json=tokenizer.BPETokenizer.from_file(auto_tokenizer).to_json()
    def acquire(tile,cache,fallback=None):
        return store.fetch_tile(tile,cache,prepared_fetch=fetch)
    curation="skipped" if not deduplicate else "exact-dedup"
    if source["kind"]=="prepared":
        tiles=source["tiles"]
        if deduplicate and all(known_curation(x) for x in tiles):curation="already-provider-filtered"
        tok=tokenizer.ByteTokenizer()
        if spec["tokenizer_type"]=="bpe":
            if tokenizer_json:tok=tokenizer.BPETokenizer.from_json(tokenizer_json)
            else:
                progress(phase="tokenizer")
                m=corpus_tokens.build_manifest(training,"pending",0,spec["shard_count"],deduplicate=curation=="exact-dedup")
                samples=corpus_tokens.samples(m,peer.cache,acquire=acquire)
                if not samples:raise ValueError("No training documents for BPE tokenizer")
                tok=tokenizer.BPETokenizer.train_texts(samples,vocab_size=spec["vocab_size"]);tok.save(auto_tokenizer)
        rows=[]
        for i in range(spec["shard_count"]):
            progress(phase="tokenization",shards_done=i,shards_total=spec["shard_count"])
            m=corpus_tokens.build_manifest(training,tok.sha256(),i,spec["shard_count"],deduplicate=curation=="exact-dedup")
            streamer=corpus_tokens.CorpusTokens(m,tok,cache_dir=peer.root/"token_cache",bulk_cache_dir=peer.cache,bulk_fetch=acquire)
            a,b=streamer.materialize_tokens(ctx_len=spec["ctx_len"],progress=lambda:progress(phase="tokenization",shards_done=i,shards_total=spec["shard_count"]))
            rows.append({"train":token_descriptor(Path(a.filename),peer.cache),"val":token_descriptor(Path(b.filename),peer.cache),"provenance_sha256":store.hash_file(Path(a.filename).parent/"provenance.jsonl")[0]})
    else:
        # Plain local text has no documented curation. Preserve the byte
        # stream by default; optional document dedup on plain text is undefined.
        if deduplicate:raise ValueError("Exact document dedup requires a structured acquired corpus")
        path=acquire(source["tile"],peer.cache)
        structured=source["tile"].get("origin_url","").endswith(".jsonl")
        if structured:
            alias=root/"source.jsonl"
            if not store._verify_file(alias,source["tile"]):
                alias.unlink(missing_ok=True)
                try:os.link(path,alias)
                except OSError:shutil.copyfile(path,alias)
            path=alias
        if spec["tokenizer_type"]=="byte":
            tok=tokenizer.ByteTokenizer()
        elif tokenizer_json:
            tok=tokenizer.BPETokenizer.from_json(tokenizer_json)
        else:
            progress(phase="tokenizer")
            tok=tokenizer.BPETokenizer.train([path],vocab_size=spec["vocab_size"]);tok.save(auto_tokenizer)
        progress(phase="tokenization",shards_done=0,shards_total=spec["shard_count"])
        # Preserve the legacy local text split and token IDs, without holding
        # an entire multi-GB corpus in Python lists or RAM.
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            tmp=Path(tmp)
            if tok.type=="byte" and not structured:
                arr=np.memmap(path,dtype=np.uint8,mode="r")
                if spec.get("post_objective")=="continued":arr=arr[:spec["token_budget"]]
                splits=core.split(arr,n=spec["shard_count"],train_val_split=1-spec["val_ratio"],ctx_len=spec["ctx_len"])
            else:
                dataset.tokenize_to_shards(path,tok,tmp/"encoded",append_eos=False,
                    max_tokens=spec["token_budget"] if spec.get("post_objective")=="continued" else None)
                ds=dataset.ShardDataset(tmp/"encoded")
                splits=ds.split(n=spec["shard_count"],train_val_split=1-spec["val_ratio"],ctx_len=spec["ctx_len"])
            rows=[]
            for i,(tr,va) in enumerate(splits):
                row={}
                for name,part in (("train",tr),("val",va)):
                    dest=tmp/f"{i}-{name}.u32"
                    with dest.open("wb") as out:
                        for off in range(0,len(part),1_000_000):
                            length=min(1_000_000,len(part)-off)
                            v=part.read_window(off,length) if hasattr(part,"read_window") else part[off:off+length]
                            np.asarray(v,dtype="<u4").tofile(out)
                    row[name]=token_descriptor(dest,peer.cache)
                rows.append(row)
    result={"schema":1,"recipe_id":identity(spec),"tokenizer_hash":tok.sha256(),
            "tokenizer_json":tok.to_json() if tok.type=="bpe" else None,
            "curation":curation,"shards":rows}
    validate_result(result,spec)
    for tile in descriptors(result):peer.publish(tile)
    progress(phase="verified",shards_done=len(rows),shards_total=len(rows))
    return result
