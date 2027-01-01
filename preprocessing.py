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

PROTOCOL = 12  # Historical token descriptor format / training minimum.
BUDGET_PROTOCOL = 18  # Schema-2 causal preparation budget policy.
TOKEN_FORMAT = "tokens-u32-v1"

def required_protocol(spec):
    return BUDGET_PROTOCOL if spec.get("schema")==2 else 13 if spec.get("post_objective") else PROTOCOL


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

def recipe(training, source, explicit_hash="", *, deduplicate=False):
    import architecture
    if type(deduplicate) is not bool:raise ValueError("Deduplicate must be boolean")
    return {"schema":2,"deduplicate":deduplicate,"source":source,"tokenizer_type":training["tokenizer"]["type"],
            "vocab_size":training["tokenizer"]["vocab_size"],
            "explicit_tokenizer_sha256":explicit_hash,
            "token_budget":training["corpus"]["token_budget"],
            "token_budget_mode":training["corpus"].get("token_budget_mode","up_to"),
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
    amount=0
    schema2=spec.get("schema")==2
    mode=spec.get("token_budget_mode","up_to")
    if schema2:
        if (result.get("schema")!=2 or result.get("token_budget")!=spec["token_budget"] or result.get("token_budget_mode")!=mode
                or result.get("deduplicate_requested")!=spec["deduplicate"]):
            raise ValueError("Prepared artifact budget policy differs from its pinned recipe")
        if mode not in ("up_to","exact"):raise ValueError("Invalid token budget mode")
    quotas=corpus_tokens.token_quotas(spec["token_budget"],spec["shard_count"],spec["val_ratio"],spec["ctx_len"]) if schema2 else None
    for i,row in enumerate(rows):
        if not isinstance(row,dict):raise ValueError("Invalid prepared shard")
        counts={}
        for split in ("train","val"):
            t=store.validate_tile(row[split])
            count=t["size_bytes"]//4
            if t["format"]!=TOKEN_FORMAT or count<spec["ctx_len"]+2:
                raise ValueError("Invalid prepared token shard")
            counts[split]=count
        if schema2:
            q=quotas[i]
            if row.get("counts")!=counts or any(counts[s]>q[s] for s in counts):
                raise ValueError("Prepared artifact token counts exceed or differ from the pinned budget")
            if mode=="exact" and counts!=q:
                raise ValueError(f"Corpus token shard {i} underfilled: {counts} / {q}; exact budget required. Verified partial cache retained; acquire more or use up_to")
        elif spec["source"]["kind"]=="prepared":
            base,extra=divmod(spec["token_budget"],spec["shard_count"])
            budget=base+(i<extra);val=max(spec["ctx_len"]+2,int(budget*spec["val_ratio"]))
            if counts!={"train":budget-val,"val":val}:
                raise ValueError("Prepared artifact does not satisfy the pinned token budget")
        amount+=sum(counts.values())
    if schema2 and (type(result.get("tokens")) is not int or result["tokens"]!=amount or amount>spec["token_budget"] or
                    type(result.get("underfilled")) is not bool or result["underfilled"]!=(amount<spec["token_budget"])):
        raise ValueError("Prepared artifact summary differs from verified token counts")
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
    schema2=spec.get("schema")==2
    budget_mode=spec.get("token_budget_mode","up_to") if schema2 else None
    if schema2 and deduplicate!=spec["deduplicate"]:raise ValueError("Deduplication does not match the pinned recipe")
    cached=root/"prepared-product.json"
    if schema2 and cached.is_file():
        try:
            result=json.loads(cached.read_text())
            if not all(store._verify_file(peer.cache/t["sha256"],t) for t in descriptors(result)):
                raise ValueError("Prepared byte cache damaged")
        except (OSError,ValueError,TypeError,KeyError):
            cached.unlink(missing_ok=True)
        else:
            progress(phase="tokenization",shards_done=len(result["shards"]),shards_total=spec["shard_count"],
                     tokens=result["tokens"],shard_counts=[r["counts"] for r in result["shards"]])
            validate_result(result,spec)
            for tile in descriptors(result):peer.publish(tile)
            progress(phase="verified",shards_done=len(result["shards"]),shards_total=len(result["shards"]),tokens=result["tokens"])
            return result
    auto_tokenizer=root/"tokenizer.json"
    if not tokenizer_json and spec["tokenizer_type"]=="bpe" and auto_tokenizer.is_file():
        tokenizer_json=tokenizer.BPETokenizer.from_file(auto_tokenizer).to_json()
    def acquire(tile,cache,fallback=None):
        return store.fetch_tile(tile,cache,prepared_fetch=fetch)
    curation="skipped" if not deduplicate else "exact-dedup"
    structured_local=(source["kind"]=="local" and source["tile"].get("origin_url","").endswith(".jsonl"))
    if source["kind"]=="prepared" or (schema2 and structured_local):
        tiles=source["tiles"] if source["kind"]=="prepared" else [source["tile"]]
        manifest_training=training
        if structured_local:
            # Local structured data uses the identical document partitioning
            # as acquired JSONL, including hash-based train/val assignment.
            import copy
            manifest_training=copy.deepcopy(training);manifest_training["corpus"]["tiles"]=tiles
        if deduplicate and all(known_curation(x) for x in tiles):curation="already-provider-filtered"
        tok=tokenizer.ByteTokenizer()
        if spec["tokenizer_type"]=="bpe":
            if tokenizer_json:tok=tokenizer.BPETokenizer.from_json(tokenizer_json)
            else:
                progress(phase="tokenizer")
                m=corpus_tokens.build_manifest(manifest_training,"pending",0,spec["shard_count"],deduplicate=curation=="exact-dedup",budget_mode=budget_mode)
                samples=corpus_tokens.samples(m,peer.cache,acquire=acquire)
                if not samples:raise ValueError("No training documents for BPE tokenizer")
                tok=tokenizer.BPETokenizer.train_texts(samples,vocab_size=spec["vocab_size"]);tok.save(auto_tokenizer)
        rows=[]
        if schema2:
            m=corpus_tokens.build_manifest(manifest_training,tok.sha256(),0,spec["shard_count"],deduplicate=curation=="exact-dedup",budget_mode=budget_mode)
            pairs=corpus_tokens.materialize_all(m,tok,cache_dir=peer.root/"token_cache",bulk_cache_dir=peer.cache,bulk_fetch=acquire,
                                               ctx_len=spec["ctx_len"],progress=progress)
            for a,b in pairs:
                rows.append({"train":token_descriptor(Path(a.filename),peer.cache),"val":token_descriptor(Path(b.filename),peer.cache),
                             "counts":{"train":len(a),"val":len(b)},
                             "provenance_sha256":store.hash_file(Path(a.filename).parent/"provenance.jsonl")[0]})
        else:
            # Old in-flight schema-1 jobs retain their precise old behavior.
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
            cap=spec["token_budget"] if schema2 or spec.get("post_objective")=="continued" else None
            if tok.type=="byte" and not structured:
                arr=np.memmap(path,dtype=np.uint8,mode="r")[:cap]
                def piece(a,b):return arr[a:b]
                amount=len(arr)
                if not schema2:splits=core.split(arr,n=spec["shard_count"],train_val_split=1-spec["val_ratio"],ctx_len=spec["ctx_len"])
            else:
                dataset.tokenize_to_shards(path,tok,tmp/"encoded",append_eos=False,max_tokens=cap)
                ds=dataset.ShardDataset(tmp/"encoded")
                def piece(a,b):return dataset.ShardSlice(ds,a,b)
                amount=len(ds)
                if not schema2:splits=ds.split(n=spec["shard_count"],train_val_split=1-spec["val_ratio"],ctx_len=spec["ctx_len"])
            if schema2:
                progress(phase="tokenization",shards_done=0,shards_total=spec["shard_count"],tokens=amount)
                # Balance contiguous, disjoint slices of actual available data;
                # use all the counted tokens, including the partition remainder.
                splits=[];offset=0
                for q in corpus_tokens.token_quotas(amount,spec["shard_count"],spec["val_ratio"],spec["ctx_len"]):
                    cut=offset+q["train"];end=cut+q["val"]
                    splits.append((piece(offset,cut),piece(cut,end)));offset=end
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
                if schema2:row["counts"]={"train":len(tr),"val":len(va)}
                rows.append(row)
    result={"schema":2 if schema2 else 1,"recipe_id":identity(spec),"tokenizer_hash":tok.sha256(),
            "tokenizer_json":tok.to_json() if tok.type=="bpe" else None,
            "curation":curation,"shards":rows}
    if schema2:
        amount=sum(sum(r["counts"].values()) for r in rows)
        result.update(tokens=amount,token_budget=spec["token_budget"],token_budget_mode=budget_mode,underfilled=amount<spec["token_budget"],deduplicate_requested=deduplicate)
        from corpus_builder import atomic_json
        atomic_json(cached,result)
        progress(phase="tokenization",shards_done=len(rows),shards_total=len(rows),tokens=amount,
                 shard_counts=[r["counts"] for r in rows])
    validate_result(result,spec)
    for tile in descriptors(result):peer.publish(tile)
    progress(phase="verified",shards_done=len(rows),shards_total=len(rows),**({"tokens":result["tokens"]} if schema2 else {}))
    return result
