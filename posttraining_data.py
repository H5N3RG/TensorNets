"""Explicit SFT preparation: structured examples, causal shift, assistant-only labels."""
import bz2
import gzip
import hashlib
import io
import json
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import torch

import corpus_store as store

FORMAT = "sft-i32-v1"
TEMPLATE = "tns-role-lines-v1"
MAX_RECORD = 16 * 1024**2


def prompt_completion(row):
    """Use exactly the existing inference chat template; only final answer gets loss."""
    import inference
    if not isinstance(row, dict):
        raise ValueError("SFT record must be a JSON object")
    if "messages" in row:
        messages = row["messages"]
        if not isinstance(messages, list) or len(messages) < 2:
            raise ValueError("SFT messages require a prompt and an assistant response")
        if any(not isinstance(m,dict) or m.get("role") not in ("system","user","assistant")
               or not isinstance(m.get("content"),str) for m in messages):
            raise ValueError("SFT currently supports text system/user/assistant messages")
        if messages[-1]["role"]!="assistant" or messages[-2]["role"]!="user":
            raise ValueError("SFT conversation must end in user/assistant turns")
        return inference.format_chat_messages(messages[:-1]), messages[-1]["content"]
    if isinstance(row.get("prompt"),str) and isinstance(row.get("completion"),str):
        return inference.format_chat_messages([{"role":"user","content":row["prompt"]}]),row["completion"]
    if isinstance(row.get("instruction"),str) and isinstance(row.get("output"),str):
        extra=row.get("input","")
        if not isinstance(extra,str):raise ValueError("SFT input must be text")
        text=row["instruction"]+("\n"+extra if extra else "")
        return inference.format_chat_messages([{"role":"user","content":text}]),row["output"]
    raise ValueError("SFT JSONL needs messages, prompt/completion or instruction/input/output")


def encode_row(row,tok,ctx, vocab_size):
    prompt, completion=prompt_completion(row)
    if not completion.strip():
        return None
    if tok.eos_id is None:
        raise ValueError("SFT requires the base model's BPE tokenizer with EOS")
    p=tok.encode(prompt)
    a=tok.encode(" "+completion)+[tok.eos_id]
    ids=p+a
    if not p or len(ids)>ctx+1:
        return None
    if not all(0<=v<vocab_size for v in ids):
        raise ValueError("Tokenizer emitted a token outside the model vocabulary")
    # x[t] predicts ids[t+1]. The first completion token's target starts
    # at index len(prefix)-1. Right padding never contributes to the loss.
    x=np.full(ctx,tok.pad_id if tok.pad_id is not None else tok.eos_id,dtype="<i4")
    y=np.full(ctx,-100,dtype="<i4")
    x[:len(ids)-1]=ids[:-1]
    y[len(p)-1:len(ids)-1]=a
    return prompt,np.stack((x,y)),len(ids)-1


def records(path,tile):
    name=urlsplit(tile.get("origin_url","")).path.lower()
    if not name.endswith((".jsonl",".jsonl.gz",".json.gz",".jsonl.bz2",".jsonl.zst")):
        raise ValueError("SFT datasets must contain original JSONL conversation records")
    def read(f):
        while True:
            line=f.readline(MAX_RECORD+1)
            if not line:break
            if len(line)>MAX_RECORD:raise ValueError("SFT record too large")
            if line.strip():yield json.loads(line)
    if name.endswith(".zst"):
        import zstandard
        with open(path,"rb") as src,zstandard.ZstdDecompressor().stream_reader(src) as z,io.TextIOWrapper(z,encoding="utf-8") as f:
            yield from read(f)
    else:
        op=gzip.open if name.endswith(".gz") else bz2.open if name.endswith(".bz2") else open
        with op(path,"rt",encoding="utf-8") as f:yield from read(f)


def prepare(spec,peer,fetch,tok,progress):
    import preprocessing as prep
    ctx=spec["ctx_len"]
    source=spec["source"]
    tiles=source["tiles"] if source["kind"]=="prepared" else [source["tile"]]
    if tok.sha256()!=spec["explicit_tokenizer_sha256"]:
        raise ValueError("Posttraining must reuse the base tokenizer")
    counts={"train":0,"val":0}
    tokens=skipped=0
    root=peer.root/"preprocessing";root.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as folder:
        paths={s:Path(folder)/(s+".i32") for s in counts}
        with paths["train"].open("wb") as tr,paths["val"].open("wb") as va:
            files={"train":tr,"val":va}
            budget=spec["token_budget"]
            for tile in tiles:
                if tokens>=budget:break
                p=store.fetch_tile(tile,peer.cache,prepared_fetch=fetch)
                for row in records(p,tile):
                    if tokens>=budget:break
                    encoded=encode_row(row,tok,ctx,spec["vocab_size"])
                    if encoded is None:skipped+=1;continue
                    prompt,arr,n=encoded
                    if tokens+n>budget:break
                    # Repeated prompts stay on the same side of the split.
                    h=hashlib.sha256((str(spec["seed"])+":"+prompt).encode()).digest()
                    split="val" if int.from_bytes(h[:8],"big")/2**64<spec["val_ratio"] else "train"
                    arr.tofile(files[split])
                    counts[split]+=1;tokens+=n
                    if sum(counts.values())%256==0:progress(phase="sft_masking",examples=sum(counts.values()))
        if not all(counts.values()):
            raise ValueError("SFT needs nonempty disjoint train and validation splits; use more distinct examples or adjust validation fraction/budget")
        row={s:prep.token_descriptor(paths[s],peer.cache,format=FORMAT) for s in counts}
    result={"schema":1,"recipe_id":prep.identity(spec),"tokenizer_hash":tok.sha256(),
            "tokenizer_json":tok.to_json(),"curation":"skipped","shards":[row],
            "objective":"sft","template":TEMPLATE,"examples":counts,"tokens":tokens,"skipped":skipped}
    prep.validate_result(result,spec)
    for tile in prep.descriptors(result):peer.publish(tile)
    progress(phase="verified",shards_done=1,shards_total=1,examples=sum(counts.values()))
    return result


class MaskedRows:
    def __init__(self,path,ctx,vocab):
        raw=np.memmap(path,dtype="<i4",mode="r")
        if len(raw)==0 or len(raw)%(2*ctx):raise ValueError("Invalid SFT artifact")
        self.arr=raw.reshape(-1,2,ctx);self.ctx=ctx
        # Verify the full immutable artifact in bounded chunks before training.
        for off in range(0,len(self.arr),4096):
            rows=self.arr[off:off+4096];x=rows[:,0];y=rows[:,1]
            if x.min()<0 or x.max()>=vocab or ((y!=-100)&((y<0)|(y>=vocab))).any() or not (y!=-100).any(axis=1).all():
                raise ValueError("Invalid SFT token or label")
    def __len__(self):return len(self.arr)
    def sample_batch(self,size,rng,dev,ctx_len):
        if ctx_len!=self.ctx:raise ValueError("SFT context mismatch")
        idx=[rng.randrange(len(self.arr)) for _ in range(size)]
        b=torch.from_numpy(np.array(self.arr[idx],dtype=np.int64)).to(dev)
        return b[:,0],b[:,1]
