"""Portable PyTorch helpers. This exact source is copied into exported programs.

No TensorNets imports, server, worker registry, network calls or graph interpreter.
The generated workflow.py contains the model/optimizer/scheduler/training calls.
"""
import argparse
import hashlib
import json
import random
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import torch.utils.checkpoint as _ckpt


class TextTokenizer:
    def __init__(self, kind, vocab_size, path=None, *, allow_vocab_subset=False):
        self.kind, self.vocab_size = kind, vocab_size
        self.hf = None
        self.eos_id = None
        if kind == "byte":
            if vocab_size != 256:
                raise ValueError("Byte tokenizer requires vocab_size=256")
            self.digest = hashlib.sha256(b"tensornets-byte-tokenizer-v1").hexdigest()
        elif kind == "bpe":
            if path is None:
                raise ValueError("Supply the original tokenizer.json using --tokenizer NODE=PATH")
            from tokenizers import Tokenizer
            self.hf = Tokenizer.from_file(str(path))
            actual=self.hf.get_vocab_size()
            if actual != vocab_size and not (allow_vocab_subset and 258<=actual<=vocab_size):
                raise ValueError("Tokenizer vocabulary does not match the model")
            self.eos_id = self.hf.token_to_id("<|endoftext|>")
            self.digest = hashlib.sha256(self.hf.to_str().encode()).hexdigest()
        else:
            raise ValueError("Unsupported tokenizer type: "+str(kind))
        self.actual_vocab_size=self.hf.get_vocab_size() if self.hf is not None else vocab_size

    def encode(self, text):
        return list(text.encode("utf-8") if isinstance(text,str) else text) if self.hf is None else self.hf.encode(text).ids

    def decode(self, ids):
        return bytes(ids).decode("utf-8", errors="replace") if self.hf is None else self.hf.decode(ids,skip_special_tokens=True)

    def save(self, folder):
        if self.hf is not None:
            (folder/"tokenizer.json").write_text(self.hf.to_str(),encoding="utf-8")


class TokenData:
    """Bounded-memory token source, backed by ordinary NumPy memmaps."""
    def __init__(self, arrays, limit, validation_fraction, seed):
        self.arrays = arrays
        self.length = min(sum(len(a) for a in arrays), limit)
        self.offsets = [0]
        for a in arrays:
            self.offsets.append(self.offsets[-1]+len(a))
        if not 0 < validation_fraction < 1:
            raise ValueError("Validation fraction must be strictly between zero and one")
        self.cut = int(self.length*(1-validation_fraction))
        self.seed = seed

    def batch(self, rng, ctx, size, device, val=False):
        start,end = (self.cut,self.length) if val else (0,self.cut)
        if end-start < ctx+1:
            raise ValueError("Dataset split is too small for the configured context length")
        arr=np.empty((size,ctx+1),dtype=np.int64)
        for i in range(size):
            off=rng.randrange(start,end-ctx)
            idx=int(np.searchsorted(self.offsets,off,side="right"))-1
            j=0
            while j<ctx+1:
                local=off-self.offsets[idx]
                count=min(ctx+1-j,len(self.arrays[idx])-local)
                arr[i,j:j+count]=self.arrays[idx][local:local+count]
                off+=count;j+=count;idx+=1
        t=torch.from_numpy(arr).to(device)
        return t[:,:-1],t[:,1:]


def _records(path):
    if path.suffix.lower()==".jsonl":
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():continue
                doc=json.loads(line)
                if isinstance(doc,dict) and isinstance(doc.get("text"),str):
                    yield doc["text"],True
    else:
        with path.open(encoding="utf-8",newline="") as f:
            while True:
                text=f.read(1024*1024)
                if not text:break
                yield text,False


def prepare_tokens(path,kind,vocab_size,tokenizer_path,token_budget,validation_fraction,seed,scratch,key):
    """Prepare input explicitly before training; reuse an original shard manifest if supplied."""
    path=Path(path)
    if type(token_budget) is not int or token_budget<=0:raise ValueError("Token budget must be positive")
    manifest_path=path/"manifest.json" if path.is_dir() else path if path.name=="manifest.json" else None
    if manifest_path is not None:
        folder=manifest_path.parent
        manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("format")!="tensornets-shards-v1":
            raise ValueError("Supply a raw .txt/.jsonl file or a compatible token-shard manifest")
        if kind=="bpe" and tokenizer_path is None:
            tokenizer_path=folder/"tokenizer.json"
        tok=TextTokenizer(kind,vocab_size,tokenizer_path)
        if manifest.get("tokenizer_sha256")!=tok.digest or manifest.get("vocab_size")!=vocab_size:
            raise ValueError("Prepared shards use a different tokenizer")
        dtype=np.dtype(manifest["dtype"])
        if dtype not in (np.dtype("uint16"),np.dtype("uint32")):raise ValueError("Unsupported token shard dtype")
        arrays=[]
        for entry in manifest["shards"]:
            file=folder/entry["file"]
            if file.resolve().parent!=folder.resolve():raise ValueError("Shard path escapes its manifest directory")
            arr=np.memmap(file,dtype=dtype,mode="r")
            if len(arr)!=entry["tokens"]:raise ValueError("Token shard length mismatch")
            arrays.append(arr)
        return TokenData(arrays,token_budget,validation_fraction,seed),tok
    tok=TextTokenizer(kind,vocab_size,tokenizer_path)
    dest=Path(scratch)/(key+".bin")
    count=0;dtype=np.uint16 if vocab_size<=65535 else np.uint32
    with dest.open("wb") as out:
        for text,doc_end in _records(path):
            ids=tok.encode(text)
            if doc_end and tok.eos_id is not None:ids.append(tok.eos_id)
            ids=ids[:token_budget-count]
            if ids:np.asarray(ids,dtype=dtype).tofile(out);count+=len(ids)
            if count>=token_budget:break
    if not count:raise ValueError("Dataset produced no tokens")
    return TokenData([np.memmap(dest,dtype=dtype,mode="r")],token_budget,validation_fraction,seed),tok


def prepare_local_tokens(path,kind,vocab_size,tokenizer_path,token_budget,validation_fraction,seed,scratch,key,ctx_len,budget_mode):
    """Portable explicit dense/plain-text preparation; no data-worker simulation."""
    path=Path(path)
    if not path.is_file() or path.suffix.lower() not in (".txt",""):
        raise ValueError("Portable Prepare Dataset requires an original plain-text file")
    if type(token_budget) is not int or token_budget<1024 or budget_mode not in ("up_to","exact"):
        raise ValueError("Invalid token budget or budget mode")
    if kind=="bpe" and tokenizer_path is None:
        import tokenizers as tk
        if vocab_size<258:raise ValueError("BPE vocabulary must be at least 258")
        hf=tk.Tokenizer(tk.models.BPE())
        hf.pre_tokenizer=tk.pre_tokenizers.ByteLevel(add_prefix_space=False)
        hf.decoder=tk.decoders.ByteLevel()
        trainer=tk.trainers.BpeTrainer(vocab_size=vocab_size,min_frequency=2,
            special_tokens=["<|endoftext|>","<|pad|>"],initial_alphabet=tk.pre_tokenizers.ByteLevel.alphabet())
        hf.train_from_iterator((text for text,_ in _records(path)),trainer=trainer)
        tokenizer_path=Path(scratch)/(key+"-tokenizer.json");hf.save(str(tokenizer_path))
    tok=TextTokenizer(kind,vocab_size,tokenizer_path,allow_vocab_subset=True)
    if kind=="byte":
        if not path.stat().st_size:raise ValueError("Dataset produced no tokens")
        arr=np.memmap(path,dtype=np.uint8,mode="r")[:token_budget]
    else:
        dest=Path(scratch)/(key+".bin");dtype=np.uint16 if vocab_size<=65535 else np.uint32
        count=0
        with dest.open("wb") as out:
            for text,_ in _records(path):
                ids=tok.encode(text)[:token_budget-count]
                if ids:np.asarray(ids,dtype=dtype).tofile(out);count+=len(ids)
                if count>=token_budget:break
        if not count:raise ValueError("Dataset produced no tokens")
        arr=np.memmap(dest,dtype=dtype,mode="r")
    data=TokenData([arr],token_budget,validation_fraction,seed)
    if budget_mode=="exact" and data.length!=token_budget:raise ValueError("Exact token budget was not reached")
    val=max(ctx_len+2,int(data.length*validation_fraction));data.cut=data.length-val
    if min(data.cut,val)<ctx_len+2:
        raise ValueError("Prepared train/validation splits each need at least context_length + 2 tokens")
    return data,tok


def seed_all(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


def make_model(spec,device):
    if spec["architecture"]=="qwen3":
        from transformers import Qwen3Config,Qwen3ForCausalLM
        model=Qwen3ForCausalLM(Qwen3Config(**spec["config"]))
        if spec["grad_checkpointing"]:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    elif spec["architecture"]=="modern":
        model=NativeDense(**spec["config"])
    else:raise ValueError("Unsupported portable architecture")
    return model.to(device)


def logits(model,x):
    if isinstance(model,NativeDense):return model(x)
    return model(input_ids=x,use_cache=False).logits


def train(model,data,optimizer,scheduler,*,ctx_len,steps,batch_size,grad_accum_steps,grad_clip,eval_rounds,eval_batch_size,device):
    """The actual next-token PyTorch training loop, not an orchestration call."""
    if min(steps,batch_size,grad_accum_steps,eval_rounds,eval_batch_size)<1:
        raise ValueError("Training sizes/steps must be positive")
    model.train()
    rng=random.Random(data.seed)
    for step in range(1,steps+1):
        optimizer.zero_grad(set_to_none=True)
        mean=0.
        for _ in range(grad_accum_steps):
            x,y=data.batch(rng,ctx_len,batch_size,device)
            output=logits(model,x)
            loss=F.cross_entropy(output.reshape(-1,output.shape[-1]),y.reshape(-1))
            (loss/grad_accum_steps).backward()
            mean+=loss.item()/grad_accum_steps
        if grad_clip>0:torch.nn.utils.clip_grad_norm_(model.parameters(),grad_clip)
        optimizer.step()
        if scheduler is not None:scheduler.step()
        if step==steps or step%10==0:print(f"step={step}/{steps} loss={mean:.6f}",flush=True)
    model.eval()
    rng=random.Random(data.seed+1)
    with torch.no_grad():
        vals=[]
        for _ in range(eval_rounds):
            x,y=data.batch(rng,ctx_len,eval_batch_size,device,val=True)
            out=logits(model,x)
            vals.append(F.cross_entropy(out.reshape(-1,out.shape[-1]),y.reshape(-1)).item())
    metrics={"steps":steps,"train_loss":mean,"val_loss":sum(vals)/len(vals),"learning_rate":float(optimizer.param_groups[0]["lr"])}
    print(json.dumps(metrics),flush=True)
    return metrics


def save_model(model,spec,tok,metrics,optimizer,scheduler,folder,format):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    weights={k:v.detach().cpu().contiguous().clone() for k,v in model.state_dict().items()}
    if not all(torch.isfinite(v).all() for v in weights.values() if v.is_floating_point()):
        raise ValueError("Model contains non-finite weights")
    if format=="safetensors":
        from safetensors.torch import save_file
        filename="model.safetensors";save_file(weights,str(folder/filename),metadata={"format":"pt"})
    elif format=="checkpoint":
        filename="checkpoint.pt"
        torch.save({"model_state_dict":weights,"optimizer_state_dict":None if optimizer is None else optimizer.state_dict(),
                    "scheduler_state_dict":None if scheduler is None else scheduler.state_dict(),"metrics":metrics},folder/filename)
    else:raise ValueError("Unsupported model output format")
    tok.save(folder)
    if spec["architecture"]=="qwen3":model.config.save_pretrained(folder)
    (folder/"portable.json").write_text(json.dumps({"format":"portable-torch-v1","model":spec,"tokenizer_type":tok.kind,
        "vocab_size":tok.vocab_size,"actual_vocab_size":tok.actual_vocab_size,"tokenizer_sha256":tok.digest,"weights":filename,"metrics":metrics},indent=2),encoding="utf-8")
    print("Saved "+str(folder/filename),flush=True)
    return {"model":model,"spec":spec,"tokenizer":tok,"folder":folder}


def load_model(folder,device):
    """Load a portable exported artifact or a local HF Qwen3 Safetensors folder."""
    folder=Path(folder)
    meta=folder/"portable.json"
    if meta.is_file():
        cfg=json.loads(meta.read_text(encoding="utf-8"))
        if cfg.get("format")!="portable-torch-v1":raise ValueError("Unknown portable artifact format")
        spec=cfg["model"];tok=TextTokenizer(cfg["tokenizer_type"],cfg["vocab_size"],folder/"tokenizer.json",allow_vocab_subset="actual_vocab_size" in cfg)
        if cfg.get("actual_vocab_size",tok.actual_vocab_size)!=tok.actual_vocab_size:raise ValueError("Tokenizer vocabulary differs from saved model")
        if tok.digest!=cfg["tokenizer_sha256"]:raise ValueError("Tokenizer differs from saved model")
        model=make_model(spec,device)
        name=cfg["weights"]
        if name=="model.safetensors":
            from safetensors.torch import load_file
            weights=load_file(str(folder/name))
        elif name=="checkpoint.pt":weights=torch.load(folder/name,map_location="cpu",weights_only=True)["model_state_dict"]
        else:raise ValueError("Unknown weight format")
        model.load_state_dict(weights,strict=True)
    else:
        from transformers import Qwen3Config,Qwen3ForCausalLM
        raw=json.loads((folder/"config.json").read_text(encoding="utf-8"))
        if raw.get("model_type")!="qwen3":raise ValueError("External model must be local Qwen3 or a portable exported artifact")
        cfg=Qwen3Config.from_pretrained(folder,local_files_only=True)
        tok=TextTokenizer("bpe",cfg.vocab_size,folder/"tokenizer.json")
        model=Qwen3ForCausalLM.from_pretrained(folder,local_files_only=True,use_safetensors=True).to(device)
        spec={"architecture":"qwen3","config":cfg.to_dict(),"ctx_len":cfg.max_position_embeddings,"grad_checkpointing":False}
    model.eval()
    return {"model":model,"spec":spec,"tokenizer":tok,"folder":folder}


def merge_models(a,b,weight_b,folder,device):
    if a["spec"]!=b["spec"] or a["tokenizer"].digest!=b["tokenizer"].digest or not 0<=weight_b<=1:
        raise ValueError("Merge requires identical architecture/tokenizer and a weight between 0 and 1")
    model=make_model(a["spec"],device)
    av,bv=a["model"].state_dict(),b["model"].state_dict()
    if av.keys()!=bv.keys():raise ValueError("Model tensor keys differ")
    merged={}
    for k,x in av.items():
        y=bv[k]
        if x.shape!=y.shape or x.dtype!=y.dtype:raise ValueError("Incompatible tensor "+k)
        if x.is_floating_point():merged[k]=torch.lerp(x,y,weight_b)
        elif torch.equal(x,y):merged[k]=x
        else:raise ValueError("Nonfloating buffers differ")
    model.load_state_dict(merged,strict=True)
    return save_model(model,a["spec"],a["tokenizer"],{"merge_weight_b":weight_b},None,None,folder,"safetensors")


def inference(artifact,prompt,max_tokens,temperature,top_k,top_p,seed):
    model,tok=artifact["model"],artifact["tokenizer"]
    ids=tok.encode(prompt)
    if not ids:raise ValueError("Prompt has no tokens")
    device=next(model.parameters()).device
    rng=torch.Generator(device=device);rng.manual_seed(seed)
    generated=[];model.eval()
    with torch.no_grad():
        for _ in range(max_tokens):
            x=torch.tensor([ids[-artifact["spec"]["ctx_len"]:]],device=device)
            z=logits(model,x)[0,-1].float()
            if tok.actual_vocab_size<len(z):z[tok.actual_vocab_size:]=float("-inf")
            if temperature==0:n=int(z.argmax())
            else:
                z/=temperature
                if top_k>0:
                    cutoff=z.topk(min(top_k,len(z))).values[-1];z=z.masked_fill(z<cutoff,float("-inf"))
                if top_p<1:
                    ordered,index=z.sort(descending=True)
                    mask=ordered.softmax(-1).cumsum(-1)>top_p
                    mask[1:]=mask[:-1].clone();mask[0]=False
                    z[index[mask]]=float("-inf")
                n=int(torch.multinomial(z.softmax(-1),1,generator=rng))
            if n==tok.eos_id:break
            ids.append(n);generated.append(n)
    out=tok.decode(generated);print(out,flush=True)
    return out


def package_model(artifact,destination):
    folder=artifact["folder"]
    path=Path(destination)
    if path.with_suffix(".zip").exists():raise FileExistsError(path)
    return shutil.make_archive(str(path),"zip",folder)


def parse_mappings(items):
    result={}
    for item in items:
        key,sep,path=item.partition("=")
        if not sep or not key or not path or key in result:raise ValueError("Use unique NODE=PATH arguments")
        result[key]=Path(path)
    return result


def require(mapping,key,flag):
    if key not in mapping:raise ValueError(f"Provide {flag} {key}=PATH")
    return mapping[key]


def main_args():
    parser=argparse.ArgumentParser(description="Standalone PyTorch workflow. No coordinator or network required.")
    parser.add_argument("--data",action="append",default=[],metavar="NODE=PATH",help="Dataset .txt/.jsonl or prepared shard manifest")
    parser.add_argument("--tokenizer",action="append",default=[],metavar="NODE=PATH",help="Original BPE tokenizer.json")
    parser.add_argument("--model",action="append",default=[],metavar="NODE=PATH",help="Portable model or local HF Qwen3 directory")
    parser.add_argument("--output",type=Path,default=Path("output"))
    parser.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    args=parser.parse_args()
    args.data=parse_mappings(args.data);args.tokenizer=parse_mappings(args.tokenizer);args.model=parse_mappings(args.model)
    return args
