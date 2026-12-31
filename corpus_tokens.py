"""One pinned corpus manifest and deterministic, disk-backed tokenization."""
import hashlib
import json
import tempfile
import os
import time
from pathlib import Path
import numpy as np
from corpus_store import validate_tiles, fetch_tile, iter_records, hash_file, ORIGINAL_FORMAT
import eventlog

def estimate_token_budget(params,tokens_per_param=20):
    n=max(1024,int(params)*tokens_per_param)
    return {"recommended_tokens":n,"tokens_per_param":tokens_per_param}

def build_manifest(training,tokenizer_hash,shard_index=0,shard_count=1,*,deduplicate=False):
    c=training["corpus"]
    tiles=validate_tiles(c.get("tiles",[]))
    if not tiles:raise ValueError("Prepare and activate a corpus first")
    if len(tiles)<shard_count and not all(t["format"]==ORIGINAL_FORMAT for t in tiles):raise ValueError("Prepared corpus has fewer tiles than expert slots; acquire more tiles")
    if not 0<=shard_index<shard_count:raise ValueError("Invalid corpus shard")
    hp=training["hyperparameters"]
    payload={"schema":1,"tiles":tiles,"token_budget":c["token_budget"],"seed":hp["seed"],
             "val_ratio":1-hp["train_val_split"],"tokenizer_hash":tokenizer_hash,"shard_count":shard_count}
    if deduplicate:payload["deduplicate"]=True
    mid=hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    return {**payload,"manifest_id":mid,"shard_index":shard_index}

def _fetch(tile,cache,acquire,prepared_fetch):
    fallback=lambda t,c:fetch_tile(t,c,prepared_fetch=prepared_fetch)
    return acquire(tile,cache,fallback) if acquire else fallback(tile,cache)

def _split(text,seed,ratio):
    digest=hashlib.sha256(text.encode("utf-8")).hexdigest()
    bucket=int(hashlib.sha256(f"{seed}:{digest}".encode()).hexdigest()[:16],16)%10000
    return digest,"val" if bucket<int(round(ratio*10000)) else "train"

def samples(manifest,cache,*,acquire=None,max_bytes=8*1024**2):
    out=[];n=0;seen=set()
    for tile in manifest["tiles"]:
        path=_fetch(tile,cache,acquire,None)
        for row in iter_records(path,tile):
            text=row["text"]
            digest,split=_split(text,manifest["seed"],manifest["val_ratio"])
            if split!="train":continue
            if manifest.get("deduplicate"):
                if digest in seen:continue
                seen.add(digest)
            chunk=text.encode("utf-8")[:max_bytes-n].decode("utf-8",errors="ignore")
            if chunk:out.append(chunk);n+=len(chunk.encode())
            if n>=max_bytes-4 or len(out)>=4096:return out
    return out

class CorpusTokens:
    def __init__(self,manifest,tok,*,cache_dir,bulk_cache_dir,bulk_fetch=None,prepared_fetch=None,provenance_dir=None):
        self.m=manifest;self.tok=tok;self.cache=Path(cache_dir);self.tiles=Path(bulk_cache_dir)
        self.acquire=bulk_fetch;self.prepared_fetch=prepared_fetch;self.provenance_dir=provenance_dir
        if manifest["tokenizer_hash"]!=tok.sha256():raise ValueError("Corpus tokenizer hash mismatch")
        if manifest["schema"]!=1:raise ValueError("Unsupported corpus manifest")
        validate_tiles(manifest["tiles"])
        self.index=int(manifest["shard_index"]);self.count=int(manifest["shard_count"])
        if not 0<=self.index<self.count:raise ValueError("Invalid shard")
        self.record_sharding=bool(manifest.get("deduplicate")) or (len(manifest["tiles"])<self.count and all(t["format"]==ORIGINAL_FORMAT for t in manifest["tiles"]))
        self.backend="prepared"

    def materialize_tokens(self,*,ctx_len,progress=None):
        m=self.m;idx=self.index;n=self.count
        q,r=divmod(m["token_budget"],n);budget=q+(idx<r)
        va=max(ctx_len+2,int(budget*m["val_ratio"]));quotas={"train":budget-va,"val":va}
        if min(quotas.values())<ctx_len+2:raise ValueError("Token budget too small")
        self.cache.mkdir(parents=True,exist_ok=True)
        final=self.cache/f"kiss-{m['manifest_id']}_s{idx}of{n}_c{ctx_len}"
        def read(root):
            try:
                meta=json.loads((root/"complete.json").read_text())
                if meta["manifest_id"]!=m["manifest_id"] or meta["counts"]!=quotas:return None
                if hash_file(root/"provenance.jsonl")[0]!=meta["provenance_sha256"]:return None
                files=[]
                for split in ("train","val"):
                    p=root/(split+".u32")
                    if hash_file(p)!=(meta[split+"_sha256"],4*quotas[split]):return None
                    files.append(np.memmap(p,dtype=np.uint32,mode="r"))
                return tuple(files)
            except (OSError,ValueError,KeyError):return None
        if progress:progress()
        existing=read(final)
        if existing:return existing
        if final.exists():raise ValueError(f"Invalid token cache {final.name}; move it aside and retry")
        with tempfile.TemporaryDirectory(dir=self.cache,prefix=".tokens-") as work:
            root=Path(work);counts={"train":0,"val":0}
            import sqlite3
            seen=sqlite3.connect(root/"dedup.sqlite") if m.get("deduplicate") else None
            if seen:seen.execute("CREATE TABLE seen (digest TEXT PRIMARY KEY)")
            with (root/"train.u32").open("wb") as tr,(root/"val.u32").open("wb") as val,(root/"provenance.jsonl").open("w",encoding="utf-8") as ledger:
                for i,tile in enumerate(m["tiles"]):
                    if not self.record_sharding and i%n!=idx:continue
                    path=_fetch(tile,self.tiles,self.acquire,self.prepared_fetch)
                    next_progress=time.monotonic()
                    for row in iter_records(path,tile):
                        if progress and time.monotonic()>=next_progress:
                            progress();next_progress=time.monotonic()+3
                        text=row["text"];digest,split=_split(text,m["seed"],m["val_ratio"])
                        if self.record_sharding and int(digest[:16],16)%n!=idx:continue
                        if counts[split]>=quotas[split]:continue
                        if seen and not seen.execute("INSERT OR IGNORE INTO seen VALUES (?)",(digest,)).rowcount:continue
                        ids=self.tok.encode(text)
                        if self.tok.eos_id is not None:ids.append(int(self.tok.eos_id))
                        ids=ids[:quotas[split]-counts[split]]
                        if ids:
                            np.asarray(ids,dtype=np.uint32).tofile(tr if split=="train" else val)
                            counts[split]+=len(ids)
                            ledger.write(json.dumps({k:v for k,v in row.items() if k!="text"},ensure_ascii=False)[:-1]+f',"text_sha256":"{digest}","split":"{split}","tokens":{len(ids)}}}\n')
                        if counts==quotas:break
                    if counts==quotas:break
            if progress:progress()
            if seen:
                seen.close();(root/"dedup.sqlite").unlink()
            if counts!=quotas:raise ValueError(f"Corpus token shard {idx} underfilled: {counts} / {quotas}; acquire more or lower token budget")
            (root/"complete.json").write_text(json.dumps({"manifest_id":m["manifest_id"],"counts":counts,"provenance_sha256":hash_file(root/"provenance.jsonl")[0],**{s+"_sha256":hash_file(root/(s+".u32"))[0] for s in quotas}}))
            try:os.rename(root,final)
            except OSError:
                if not read(final):raise
        eventlog.emit("dataset","token_cache_ready","Verified token shard materialized",shard=idx,train_tokens=quotas["train"],val_tokens=quotas["val"])
        return read(final)
