"""One-worker posttraining strategy using the shared core.train and private artifacts."""
import hashlib
import json
import math
import tempfile
import time
import zipfile
from pathlib import Path

import config
import core
import corpus_store
import inference
import eventlog
import preprocessing
import prepared_peer
import tokenizer
import posttraining_data


def run(job,peer,call,download,dev,name,precision,upload):
    """Fetch immutable input artifacts, train, evaluate, export; no tokenization."""
    if peer is None:raise ValueError("Posttraining needs a private prepared-data peer")
    if str(dev).startswith("vulkan"):raise ValueError("Posttraining supports CPU and standard Torch accelerators")
    rid=job["run_id"];lineage=job["posttraining"];d=lineage["config"]
    t=config.validate_training(job["training"])
    if job["arch_hash"]!=config.arch_hash(t):raise ValueError("Posttraining architecture mismatch")
    ctx=lineage["sequence_length"]
    if not 8<=ctx<=t["model"]["ctx_len"]:raise ValueError("Invalid posttraining sequence length")
    product=job["token_preparation"]
    root=peer.root/"posttraining";root.mkdir(parents=True,exist_ok=True)
    eventlog.emit("worker","job_config","Loading pinned base, tokenizer and prepared data",objective=d["objective"],update=d["update"],sequence_length=ctx)
    with tempfile.TemporaryDirectory(dir=root) as work:
        work=Path(work)
        path=work/"base.safetensors"
        with path.open("wb") as out:download(job["artifacts"]["base"],out,job["base"]["size_bytes"])
        if corpus_store.hash_file(path)!=(job["base"]["sha256"],job["base"]["size_bytes"]):
            raise ValueError("Pinned base checkpoint mismatch")
        wrapper,experts,router,slots,_,meta=inference.load_merged_with_meta(path,expected_training=t)
        if experts or router or slots:raise ValueError("Posttraining supports dense weights")
        if t["tokenizer"]["type"]=="bpe":
            tok=tokenizer.BPETokenizer.from_json(call(job["artifacts"]["tokenizer"]))
        else:tok=tokenizer.ByteTokenizer()
        if tok.sha256()!=product["tokenizer_hash"] or (meta.get("tokenizer_sha256") and tok.sha256()!=meta["tokenizer_sha256"]):
            raise ValueError("Prepared data tokenizer differs from base")
        def fetch(tile,out):
            base=f"/api/runs/{rid}/prepared/{tile['sha256']}"
            try:locs=json.loads(call(base+"/locations"))["locations"]
            except Exception:locs=[]
            for loc in locs:
                try:prepared_peer.fetch(tile,out,loc,use_swarm=peer.private_swarm,directory=peer.cache);return
                except Exception:out.seek(0);out.truncate()
            download(base,out,tile["size_bytes"])
        def acquire(tile,cache):
            p=corpus_store.fetch_tile(tile,cache,prepared_fetch=fetch)
            try:
                peer.publish(tile);call(f"/api/runs/{rid}/prepared/{tile['sha256']}/replica",{"name":name})
            except Exception:pass
            return p
        if d["objective"]=="sft":
            if product.get("objective")!="sft" or product.get("template")!=posttraining_data.TEMPLATE:
                raise ValueError("SFT masked preparation required")
            row=product["shards"][0]
            train,val=[posttraining_data.MaskedRows(acquire(row[k],peer.cache),ctx,t["model"]["vocab_size"]) for k in ("train","val")]
        else:
            if product.get("objective")=="sft":raise ValueError("Continued pretraining needs causal token shards")
            pairs=preprocessing.read_shards(product,peer.cache,acquire)
            train=core.join_shards(x for x,_ in pairs);val=core.join_shards(y for _,y in pairs)
        wrapper=wrapper.to(dev)
        core.seed_all(d["seed"])
        # Evaluate the immutable base on the same held-out split and seed.
        hp=t["hyperparameters"]
        def fwd(x):return core.logits(wrapper,x,[],None)
        def evaluate():
            wrapper.eval()
            value=core.evaluate(fwd,val,dev,n=d["eval_rounds"],batch_size=d["eval_batch_size"],
                              ctx_len=ctx,seed=d["seed"],precision=precision)
            if not math.isfinite(value):raise ValueError("Non-finite posttraining validation loss")
            return value
        eventlog.emit("training","post_baseline","Evaluating immutable base on held-out data")
        before=evaluate()
        if d["update"]=="lora":
            if t["model"]["arch_type"]!="qwen3":raise ValueError("LoRA requires Qwen3")
            from peft import get_peft_model,LoraConfig
            wrapper.model=get_peft_model(wrapper.model,LoraConfig(task_type="CAUSAL_LM",
                r=d["rank"],lora_alpha=d["alpha"],lora_dropout=d["dropout"],target_modules=d["target_modules"],
                bias="none"))
        else:wrapper.requires_grad_(True)
        wrapper.train()
        params=[p for p in wrapper.parameters() if p.requires_grad]
        ntrain=sum(p.numel() for p in params)
        stage_parameters=sum(p.numel() for p in wrapper.parameters())
        if not ntrain:raise ValueError("No trainable parameters")
        started=time.monotonic()
        def report(step,total,loss):
            if not math.isfinite(loss):raise ValueError("Non-finite posttraining loss")
            elapsed=max(.001,time.monotonic()-started)
            call("/api/progress",{"name":name,"job":"posttrain","job_id":job["job_id"],"event_id":job["event_id"],
                "step":step,"total":total,"loss":loss,"elapsed_s":round(elapsed,2),
                "steps_processed":step,"tokens_processed":step*d["batch_size"]*ctx*d["grad_accum_steps"],
                "stage_parameters":stage_parameters,
                "tokens_s":round(step*d["batch_size"]*ctx*d["grad_accum_steps"]/elapsed,1),
                "eta_s":round((total-step)*elapsed/step,1), **core.training_memory_allocated(dev)})
        eventlog.emit("training","train_start","Posttraining started",trainable_parameters=ntrain,base_validation_loss=before)
        core.train(params,fwd,train,d["steps"],dev,report,lr=d["lr"],size=d["batch_size"],
                   ctx_len=ctx,grad_clip=d["grad_clip"],weight_decay=d["weight_decay"],seed=d["seed"],
                   precision=precision,grad_accum_steps=d["grad_accum_steps"],warmup_steps=d["warmup_steps"],
                   min_lr_ratio=d["min_lr_ratio"],graph_recipe=job.get("graph_recipe"))
        eventlog.emit("training","post_validation","Evaluating adapted model on matched held-out data")
        after=evaluate()
        eventlog.emit("checkpoint","post_export","Exporting posttraining artifacts",before_loss=before,after_loss=after)
        if d["update"]=="lora":
            adapter=work/"adapter";wrapper.model.save_pretrained(adapter,safe_serialization=True)
            package=work/"adapter.zip"
            with zipfile.ZipFile(package,"w",compression=zipfile.ZIP_STORED) as z:
                for f in ("adapter_config.json","adapter_model.safetensors"):z.write(adapter/f,f)
                z.writestr("tns_base.json",json.dumps({"base_run":lineage["base_run"],"base_sha256":job["base"]["sha256"],"tokenizer_sha256":tok.sha256(),"arch_hash":job["arch_hash"]},sort_keys=True))
            # PEFT merges into the worker's private instance, not the pinned base.
            wrapper.model=wrapper.model.merge_and_unload(safe_merge=True)
            upload(job["artifacts"]["adapter"],package)
        wrapper.eval()
        result={"base_sha256":job["base"]["sha256"],"base_run":lineage["base_run"],"objective":d["objective"],
                "update":d["update"],"before_loss":before,"after_loss":after,"trainable_parameters":ntrain}
        out=work/"merged.safetensors"
        inference.export_merged(out,wrapper,[],[],None,training=t,run_id=rid,
            corpus_sha256=product["recipe_id"],tokenizer_sha256=tok.sha256(),posttraining=result)
        upload(job["artifacts"]["upload"],out)
        return result
