"""Pure, versioned architecture contracts. No torch or remote-code execution.

Native classic/modern retain their original numerical semantics and checkpoint
hashes. Custom composes only registered implementations. Unsupported backends
and topologies are inspectable, never silently executable.
"""
import copy
import hashlib
import json
import math
import re

VERSION=1
NATIVE="tns-native"
TRANSFORMERS="transformers"
TRANSFORMERS_VERSION="5.27.1"
TOPOLOGIES=("trunk-expert","dense","layer-moe","hybrid")
BACKENDS=(NATIVE,TRANSFORMERS,"huggingface")
ENUMS={
    "normalization":["layernorm","rmsnorm"],
    "activation":["gelu","swiglu","relu","silu"],
    "position_encoding":["learned","rope","none"],
    "attention":["fused_qkv","gqa"],
    "expert_normalization":["layernorm","rmsnorm"],
    "expert_activation":["gelu","swiglu","relu","silu"],
}
BOOL_FIELDS=("attention_bias","ffn_bias","expert_bias","router_bias","expert_zero_init")
RANGES={"norm_eps":[1e-12,.1],"ffn_hidden":[4,262144],"rope_theta":[1,1e9],
        "rope_scale":[1,128],"embedding_std":[1e-6,1]}
BLOCK_FIELDS={"normalization","activation","attention","norm_eps","ffn_hidden","attention_bias","ffn_bias"}
HF_FAMILIES={"qwen2","qwen3","llama","mistral","gpt2","mixtral"}


def digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def swiglu_hidden(d,mult):
    raw=int(mult*d*2/3);align=64 if d>=256 else 8
    return max(align,((raw+align-1)//align)*align)


def component_catalog():
    return {**copy.deepcopy(ENUMS),**{k:[False,True] for k in BOOL_FIELDS},
            **{k:{"min":v[0],"max":v[1]} for k,v in RANGES.items()},
            "layer_overrides":{"description":"Optional object per layer index (0-based): "+", ".join(sorted(BLOCK_FIELDS))}}


def _number(key,value):
    lo,hi=RANGES[key]
    if type(value) not in (int,float) or not math.isfinite(value) or not lo<=value<=hi:
        raise ValueError(f"components.{key} must be between {lo} and {hi}")
    if key=="ffn_hidden":
        if type(value) is not int:raise ValueError("components.ffn_hidden must be an integer")
        return value
    return float(value)


def _values(raw,fields):
    if not isinstance(raw,dict):raise ValueError("Architecture components must be an object")
    if set(raw)-set(fields):raise ValueError("Unknown architecture component(s): "+", ".join(sorted(set(raw)-set(fields))))
    clean={}
    for k,v in raw.items():
        if k in ENUMS:
            if v not in ENUMS[k]:raise ValueError(f"Unsupported components.{k}: {v!r}")
            clean[k]=v
        elif k in BOOL_FIELDS:
            if type(v) is not bool:raise ValueError(f"components.{k} must be boolean")
            clean[k]=v
        elif k in RANGES:clean[k]=_number(k,v)
    return clean


def resolve_components(model,raw=None):
    """Return explicit component defaults; validate shape relationships."""
    arch=model.get("arch_type","classic");d=model["d_model"];h=model["n_heads"];kv=model.get("n_kv_heads") or h
    legacy_classic=arch=="classic"
    if arch not in ("classic","modern","custom"):raise ValueError("Unknown native profile")
    if raw is not None and not isinstance(raw,dict):raise ValueError("Architecture components must be an object")
    if arch!="custom" and raw:
        raise ValueError("Select architecture type custom before overriding components")
    raw=raw or {}
    fields=set(ENUMS)|set(BOOL_FIELDS)|set(RANGES)|{"layer_overrides"}
    clean=_values({k:v for k,v in raw.items() if k!="layer_overrides"},fields)
    norm=clean.get("normalization","layernorm" if legacy_classic else "rmsnorm")
    activation=clean.get("activation","gelu" if legacy_classic else "swiglu")
    position=clean.get("position_encoding","learned" if legacy_classic else "rope")
    attention=clean.get("attention","fused_qkv" if legacy_classic else "gqa")
    bias=clean.get("ffn_bias",legacy_classic)
    result={"normalization":norm,"activation":activation,"position_encoding":position,"attention":attention,
        "norm_eps":1e-5 if norm=="layernorm" else 1e-6,
        "ffn_hidden":swiglu_hidden(d,model.get("ffn_mult",4)) if activation=="swiglu" else model.get("ffn_mult",4)*d,
        "attention_bias":legacy_classic,"ffn_bias":bias,"rope_theta":10000.0,"rope_scale":1.0,
        "embedding_std":.02,"expert_normalization":norm,"expert_activation":activation,"expert_bias":bias,
        "router_bias":True,"expert_zero_init":True,**clean}
    if result["position_encoding"]=="rope" and (d//h)%2:raise ValueError("RoPE requires even attention head dimensions")
    if arch=="custom" and result["attention"]=="fused_qkv" and kv!=h:
        raise ValueError("Fused QKV requires n_kv_heads == n_heads; use GQA for grouped heads")
    layers=raw.get("layer_overrides",{})
    if not isinstance(layers,dict) or len(layers)>model["n_layers"]:raise ValueError("layer_overrides must be keyed by layer index")
    overrides={}
    for idx,override in layers.items():
        if not isinstance(idx,str) or not re.fullmatch(r"0|[1-9][0-9]*",idx) or int(idx)>=model["n_layers"]:
            raise ValueError("Layer override index out of range")
        v=_values(override,BLOCK_FIELDS)
        if v.get("attention")=="fused_qkv" and kv!=h:raise ValueError("Fused QKV layer requires equal KV/query head counts")
        overrides[idx]=v
    result["layer_overrides"]=overrides
    return result


def layer_components(comp,index):
    return {**comp,**comp.get("layer_overrides",{}).get(str(index),{})}


def from_training(training):
    import config
    t=config.validate_training(training)
    return {"schema_version":VERSION,"backend":TRANSFORMERS if t["model"]["arch_type"] in ("qwen3","flexolmo") else NATIVE,"topology":"layer-moe" if t["model"]["arch_type"]=="flexolmo" else "trunk-expert" if t["experts"] else "dense",
            "model":copy.deepcopy(t["model"]),"tokenizer":copy.deepcopy(t["tokenizer"]),"experts":copy.deepcopy(t["experts"])}


def import_hf(raw):
    """Inspect an allowlisted HF config as data. Never AutoModel/remote code."""
    if not isinstance(raw,dict) or raw.get("model_type") not in HF_FAMILIES:
        raise ValueError("Import a TNS specification or a supported HF model_type config")
    fam=raw["model_type"]
    def pick(*keys,default=None):
        return next((raw[k] for k in keys if k in raw and raw[k] is not None),default)
    d=pick("hidden_size","n_embd");heads=pick("num_attention_heads","n_head")
    layers=pick("num_hidden_layers","n_layer");ctx=pick("max_position_embeddings","n_positions","n_ctx",default=2048)
    vocab=pick("vocab_size")
    if any(type(x) is not int for x in (d,heads,layers,ctx,vocab)):
        raise ValueError("HF config needs explicit hidden size, layers, heads, context and vocabulary")
    keep={k:copy.deepcopy(raw[k]) for k in (
        "model_type","hidden_size","n_embd","num_attention_heads","n_head","num_key_value_heads",
        "num_hidden_layers","n_layer","max_position_embeddings","n_positions","n_ctx","vocab_size",
        "intermediate_size","n_inner","rms_norm_eps","layer_norm_epsilon","rope_theta","hidden_act",
        "attention_bias","mlp_bias","tie_word_embeddings","num_local_experts","num_experts_per_tok")
        if k in raw and isinstance(raw[k],(str,int,float,bool,type(None)))}
    model={"arch_type":"custom","d_model":d,"n_layers":layers,"n_heads":heads,
           "n_kv_heads":pick("num_key_value_heads"),"ctx_len":ctx,"ffn_mult":4,"vocab_size":vocab,
           "grad_checkpointing":False}
    # These are descriptive shape hints, not a reconstruction of HF semantics.
    return {"schema_version":VERSION,"backend":"huggingface","topology":"layer-moe" if fam=="mixtral" else "dense",
            "model":model,"tokenizer":{"type":"bpe" if vocab!=256 else "byte","vocab_size":vocab,"path":""},
            "experts":[],"hf_config":keep,"family":fam}


def resolve(raw):
    import config
    if not isinstance(raw,dict):raise ValueError("Architecture specification must be a JSON object")
    if "model_type" in raw and "schema_version" not in raw:raw=import_hf(raw)
    if type(raw.get("schema_version",1)) is not int or raw.get("schema_version",1)!=VERSION:
        raise ValueError("Unsupported architecture schema version")
    allowed={"schema_version","backend","topology","model","tokenizer","experts","hf_config","family"}
    if set(raw)-allowed:raise ValueError("Unknown architecture fields: "+", ".join(sorted(set(raw)-allowed)))
    backend=raw.get("backend",NATIVE);topology=raw.get("topology","trunk-expert")
    if backend not in BACKENDS or topology not in TOPOLOGIES:raise ValueError("Unknown architecture backend/topology")
    for section in ("model","tokenizer"):
        if section in raw and not isinstance(raw[section],dict):raise ValueError(f"{section} must be an object")
    model=copy.deepcopy(raw.get("model",{}))
    unknown=set(model)-{"arch_type","d_model","n_layers","n_heads","n_kv_heads","ctx_len","ffn_mult","vocab_size","grad_checkpointing","components","flex_top_k"}
    if unknown:raise ValueError("Unknown model fields: "+", ".join(sorted(unknown)))
    if set(raw.get("tokenizer",{}))-{"type","vocab_size","path"}:raise ValueError("Unknown tokenizer field")
    experts=raw.get("experts",config.default_training()["experts"] if topology=="trunk-expert" else [])
    if not isinstance(experts,list):raise ValueError("experts must be an array")
    if any(not isinstance(e,dict) or set(e)-{"name","width"} for e in experts):raise ValueError("Unsupported expert definition")
    # Unsupported topology can still be inspected with zero experts. Use a
    # temporary validator placeholder, never a fake runnable configuration.
    if not experts and topology=="trunk-expert":raise ValueError("Trunk-expert requires at least one expert")
    if topology=="dense" and experts:raise ValueError("Dense architecture must have zero experts")
    if backend=="huggingface":
        family=raw.get("family") or (raw.get("hf_config") or {}).get("model_type")
        if family not in HF_FAMILIES:raise ValueError("Unsupported Hugging Face model family")
        hf=raw.get("hf_config",{})
        if not isinstance(hf,dict) or len(hf)>128 or any(not isinstance(k,str) or not isinstance(v,(str,int,float,bool,type(None))) for k,v in hf.items()):
            raise ValueError("HF preview metadata must contain only scalar config data")
        if any(k in hf for k in ("auto_map","trust_remote_code","custom_code")):raise ValueError("Remote code is not supported")
        # HF shape validation independent of native RoPE/head constraints.
        model={**config.default_training()["model"],**model}
        for k,lo,hi in (("d_model",8,16384),("n_layers",1,128),("n_heads",1,256),("ctx_len",8,1048576),("vocab_size",1,1000000)):
            v=model[k]
            if type(v) is not int or not lo<=v<=hi:raise ValueError(f"Invalid HF {k}")
        if model["d_model"]%model["n_heads"]:raise ValueError("Invalid HF attention shape")
        kv=model.get("n_kv_heads")
        if kv is not None and (type(kv) is not int or not 1<=kv<=model["n_heads"] or model["n_heads"]%kv):
            raise ValueError("Invalid HF grouped attention shape")
        tok={**config.default_training()["tokenizer"],**raw.get("tokenizer",{})}
        if tok["vocab_size"]!=model["vocab_size"]:raise ValueError("HF tokenizer vocabulary and embedding size differ")
        return {"schema_version":VERSION,"backend":backend,"topology":topology,"model":model,
                "tokenizer":tok,"experts":copy.deepcopy(experts),"family":family,"hf_config":copy.deepcopy(hf)}
    if backend==TRANSFORMERS and ("hf_config" in raw or "family" in raw):
        raise ValueError("Reference adapter accepts only the registered local configuration")
    if backend==TRANSFORMERS and not ((topology=="dense" and model.get("arch_type")=="qwen3" and not experts) or (topology=="layer-moe" and model.get("arch_type")=="flexolmo" and experts)):
        raise ValueError("Registered reference profiles are Qwen3 Dense and FlexOlmo layer-MoE")
    if backend==NATIVE and model.get("arch_type") in ("qwen3","flexolmo"):
        raise ValueError("Select the Transformers backend for reference models")
    training=config.validate_training({"model":model,"tokenizer":raw.get("tokenizer",{}),
                      "experts":experts})
    spec=from_training(training);spec["topology"]=topology
    if not experts:spec["experts"]=[]
    return spec


def qwen3_config(model):
    """Pinned, locally constructed upstream Qwen3 text-only configuration."""
    d=model["d_model"];h=model["n_heads"]
    cfg = {
        "vocab_size":model["vocab_size"],"hidden_size":d,"intermediate_size":d*model["ffn_mult"],
        "num_hidden_layers":model["n_layers"],"num_attention_heads":h,
        "num_key_value_heads":model.get("n_kv_heads") or h,"head_dim":d//h,
        "max_position_embeddings":model["ctx_len"],"hidden_act":"silu",
        "rms_norm_eps":1e-6,"initializer_range":.02,
        "rope_parameters":{"rope_type":"default","rope_theta":1000000.0},
        "attention_bias":False,"attention_dropout":0.0,"tie_word_embeddings":False,
        "use_cache":False,"bos_token_id":None,"eos_token_id":None,"pad_token_id":None,
        "attn_implementation":"sdpa",
    }

    if "qwen3" in model:
        q=model["qwen3"]
        cfg.update(head_dim=q["head_dim"],intermediate_size=q["intermediate_size"],rms_norm_eps=q["rms_norm_eps"],
                   tie_word_embeddings=q["tie_word_embeddings"],
                   rope_parameters={"rope_type":"default","rope_theta":q["rope_theta"]})
    return cfg


def flexolmo_config(model):
    """Official FlexOlmo decoder with one public FFN as the seed."""
    q=qwen3_config(model)
    q.pop("head_dim")
    q["rope_parameters"]["rope_theta"]=500000.0
    q.update(num_experts=1,num_experts_per_tok=1,norm_topk_prob=False,
             output_router_logits=False,router_aux_loss_coef=0.0,experts_implementation="eager")
    return q


def data_shard_count(training):
    return len(training["experts"])+1 if training["model"]["arch_type"]=="flexolmo" else max(1,len(training["experts"]))


def specialist_shard(training,slot):
    return slot+1 if training["model"]["arch_type"]=="flexolmo" else slot


def _flexolmo_estimate(spec):
    m=spec["model"];d=m["d_model"];l=m["n_layers"];kv=(m.get("n_kv_heads") or m["n_heads"])*(d//m["n_heads"])
    f=d*m["ffn_mult"]
    ff=3*d*f
    anchor=2*d*m["vocab_size"]+d+l*(2*d*d+2*d*kv+d+kv+2*d+ff+d)
    specialists=[l*(ff+d+1) for _ in spec["experts"]]
    total=anchor+sum(specialists)
    return {"trunk":anchor,"experts":specialists,"router":0,"total":total,
            "active_per_token":anchor-l*ff+min(m["flex_top_k"],len(specialists)+1)*l*ff+len(specialists)*l*(d+1),
            "fp32_bytes":total*4,"adamw_fp32_bytes":max(anchor*16,anchor*4+specialists[0]*16),
            "resource_note":"Exact parameter counts (router components inside specialists). AdamW estimate for one independent worker, excludes activations."}


def _qwen3_estimate(spec):
    m=qwen3_config(spec["model"]);d=m["hidden_size"];hd=m["head_dim"]
    q=m["num_attention_heads"]*hd;kv=m["num_key_value_heads"]*hd
    # Upstream Q/K RMSNorm, GQA projections, gated MLP, two block norms,
    # separate input embedding and output projection, final RMSNorm.
    per_layer=2*d*q+2*d*kv+2*hd+3*d*m["intermediate_size"]+2*d
    total=(1 if m["tie_word_embeddings"] else 2)*d*m["vocab_size"]+m["num_hidden_layers"]*per_layer+d
    gb=1024**3
    return {"trunk":total,"experts":[],"router":0,"total":total,"active_per_token":total,
            "fp32_bytes":total*4,"adamw_fp32_bytes":total*16,
            "vram_estimate_gb":{"trunk_fp16_train":round(total*16/gb+.8,2),
                                "trunk_fp32_train":round(total*16/gb+1.4,2),
                                "total_fp16_train":round(total*16/gb+1,2),
                                "total_fp16_infer":round(total*2/gb+.25,2)},
            "resource_note":"Qwen3 exact parameter count; approximate optimizer/weight memory excludes activations."}


def estimate(spec):
    """Analytic exact counts for executable native shapes, no allocation."""
    m=spec["model"];d=m["d_model"];h=m["n_heads"];kv=m.get("n_kv_heads") or h
    if spec["backend"]==TRANSFORMERS and spec["topology"]=="dense":return _qwen3_estimate(spec)
    if spec["backend"]==TRANSFORMERS and spec["model"]["arch_type"]=="flexolmo":return _flexolmo_estimate(spec)
    if spec["backend"]!=NATIVE or spec["topology"] in ("layer-moe","hybrid"):
        return {"trunk":None,"experts":[],"router":None,"total":None,"fp32_bytes":None,"adamw_fp32_bytes":None,
                "reason":"No executable factory for this topology/backend; exact count unavailable"}
    c=resolve_components(m,m.get("components"))
    def norm(n):return d*(2 if n=="layernorm" else 1)
    def ff(width,activation,bias):
        return (3 if activation=="swiglu" else 2)*d*width + ((2 if activation=="swiglu" else 1)*width+d if bias else 0)
    blocks=0
    for i in range(m["n_layers"]):
        layer=layer_components(c,i)
        kdim=d if layer["attention"]=="fused_qkv" else kv*(d//h)
        attn=2*d*d+2*d*kdim+(2*d+2*kdim if layer["attention_bias"] else 0)
        blocks+=2*norm(layer["normalization"])+attn+ff(layer["ffn_hidden"],layer["activation"],layer["ffn_bias"])
    trunk=m["vocab_size"]*d+(m["ctx_len"]*d if c["position_encoding"]=="learned" else 0)+blocks+norm(c["normalization"])
    experts=[norm(c["expert_normalization"])+ff(e["width"],c["expert_activation"],c["expert_bias"]) for e in spec["experts"]] if spec["topology"]=="trunk-expert" else []
    router=(d+int(c["router_bias"]))*len(experts) if len(experts)>1 else 0
    total=trunk+sum(experts)+router;gb=1024**3
    return {"trunk":trunk,"experts":experts,"router":router,"total":total,"active_per_token":total,
            "fp32_bytes":total*4,"adamw_fp32_bytes":total*16,
            "vram_estimate_gb":{"trunk_fp16_train":round(trunk*16/gb+.8,2),"trunk_fp32_train":round(trunk*16/gb+1.4,2),
                                "total_fp16_train":round(total*16/gb+1,2),"total_fp16_infer":round(total*2/gb+.25,2)},
            "resource_note":"Exact parameter counts; FP32 AdamW weights/gradients/moments estimate excludes activations and allocator overhead."}


def plan(spec):
    reference=spec["backend"]==TRANSFORMERS and spec["topology"]=="dense" and spec["model"]["arch_type"]=="qwen3"
    flex=spec["backend"]==TRANSFORMERS and spec["topology"]=="layer-moe" and spec["model"]["arch_type"]=="flexolmo"
    compatible=flex or reference or spec["backend"]==NATIVE and spec["topology"] in ("trunk-expert","dense")
    if not compatible:
        return {"trainable":False,"strategy":None,"stages":[],"reason":"No verified partition/training strategy for this backend/topology. Preview only."}
    e=estimate(spec)
    if spec["topology"]=="dense":
        # Reuse the exact checkpoint-compatible dense backbone and the existing
        # worker/artifact transport. The plan has no expert/router/baseline jobs.
        return {"trainable":True,"strategy":"tns-transformers-dense-v1" if reference else "tns-native-dense-v1","reason":"","stages":[
            {"id":"trunk","type":"trunk","label":"Dense pretraining","operation":"fit_dense",
             "depends_on":[],"trainable_modules":["trunk"],"frozen_modules":[],"parameters":e["total"],"artifact":"trunk",
             "artifact_contract":{"weights":{"module":"trunk","kind":"model-weights","digest":"sha256-at-publication"},
                 "optimizer":{"module":"trunk","kind":"training-state","required_for":"resume","currently":"checkpoint-envelope"},"dependencies":[]}},
            {"id":"merge","type":"merge","label":"Evaluate and export dense weights","operation":"export_dense",
             "depends_on":["trunk"],"trainable_modules":[],"frozen_modules":["trunk"],"parameters":0,
             "artifact":"merged","placement":"coordinator","optional":True,
             "artifact_contract":{"weights":{"module":"merged","kind":"model-weights","digest":"sha256-at-publication"},
                 "optimizer":None,"dependencies":["trunk"]}}],
             "transfer_contract":{"version":1,"weights":"module-scoped","optimizer":"separate-future","identity":"sha256-content-addressing-future",
                                  "transport":"existing checkpoints, safetensors export and private swarm"}}
    if flex:
        stages=[{"id":"trunk","type":"trunk","label":"Pretrain public reference and seal router","operation":"fit_public_reference","depends_on":[],"trainable_modules":["trunk"],"frozen_modules":[],"parameters":e["trunk"],"artifact":"trunk","data_shard":0}]
        for i,p in enumerate(e["experts"]):
            stages.append({"id":f"expert{i}","type":"expert","label":f"Coordinated specialist {i}","operation":"fit_independent_pair","slot":i,"depends_on":["trunk"],"trainable_modules":[f"expert{i}",f"router_row{i}"],"frozen_modules":["trunk","public_router"],"parameters":p,"artifact":f"expert{i}","data_shard":i+1})
        stages.append({"id":"merge","type":"merge","label":"Assemble router rows and specialists; evaluate","operation":"merge_without_training","depends_on":["trunk",*[f"expert{i}" for i in range(len(e["experts"]))]],"trainable_modules":[],"frozen_modules":["trunk",*[f"expert{i}" for i in range(len(e["experts"]))]],"parameters":0,"artifact":"merged","placement":"coordinator","optional":True})
        return {"trainable":True,"strategy":"tns-flexolmo-coordinated-v1","stages":stages,"reason":"",
                "transfer_contract":{"version":1,"weights":"public-anchor-plus-private-ffn-and-router","identity":"sha256-public-anchor","transport":"existing checkpoints, safetensors export and private swarm"}}
    stages=[{"id":"trunk","type":"trunk","depends_on":[],"trainable_modules":["trunk"],
                             "frozen_modules":[],"parameters":e["trunk"],"artifact":"trunk"}]
    for i,p in enumerate(e["experts"]):
        stages.append({"id":f"expert{i}","type":"expert","slot":i,"depends_on":["trunk"],"trainable_modules":[f"expert{i}"],
                       "frozen_modules":["trunk"],"parameters":p,"artifact":f"expert{i}"})
    stages.append({"id":"merge","type":"merge","depends_on":["trunk",*[f"expert{i}" for i in range(len(e["experts"]))]],
                   "trainable_modules":["router"] if e["router"] else [],"frozen_modules":["trunk",*[f"expert{i}" for i in range(len(e["experts"]))]],
                   "parameters":e["router"],"artifact":"merged","placement":"coordinator","optional":True})
    stages.append({"id":"baseline","type":"baseline","depends_on":[],"trainable_modules":["trunk",*[f"expert{i}" for i in range(len(e["experts"]))],*(["router"] if e["router"] else [])],
                   "frozen_modules":[],"parameters":e["total"],"artifact":"baseline","optional":True,"comparison":True})
    for stage in stages:
        stage["artifact_contract"]={"weights":{"module":stage["artifact"],"kind":"model-weights","digest":"sha256-at-publication"},
                                    "optimizer":{"module":stage["artifact"],"kind":"training-state","required_for":"resume","currently":"checkpoint-envelope"} if stage["type"]!="merge" else None,
                                    "dependencies":list(stage["depends_on"])}
    return {"trainable":True,"strategy":"tns-frozen-trunk-experts-v1","stages":stages,"reason":"",
            "transfer_contract":{"version":1,"weights":"module-scoped","optimizer":"separate-future","identity":"sha256-content-addressing-future",
                                 "transport":"existing checkpoints, safetensors export and private swarm"}}


def manifest(spec):
    import config
    s=copy.deepcopy(spec)
    s["tokenizer"].pop("path",None)
    s["model"].pop("grad_checkpointing",None)
    if s["model"].get("n_kv_heads")==s["model"]["n_heads"]:s["model"]["n_kv_heads"]=None
    p=plan(spec)
    ah=config.arch_hash({"model":spec["model"],"tokenizer":spec["tokenizer"],"experts":spec["experts"]}) if p["trainable"] else digest(s)
    out={"manifest_version":VERSION,"component_registry_version":VERSION,"architecture_hash":ah,"spec":s,"plan":p}
    if s["backend"]==NATIVE:
        out["resolved_components"]=resolve_components(s["model"],s["model"].get("components"))
    elif s["backend"]==TRANSFORMERS:
        if s["model"]["arch_type"]=="flexolmo":
            out["implementation"]={"class":"transformers.FlexOlmoForCausalLM","version":TRANSFORMERS_VERSION,
                                   "config":flexolmo_config(s["model"]),"coordination":{"method":"FlexOlmo-paper-3.3-adapted","reference":"one-expert-public-seed","router_init":"local-layer-activation-centroids","local_top_k":1,"merged_top_k":s["model"]["flex_top_k"],"negative_bias":True,"local_aux_balance":.01,"local_aux_z":.001,"adamw_betas":[.9,.95],"post_merge_training":False}}
        else:out["implementation"]={"class":"transformers.Qwen3ForCausalLM","version":TRANSFORMERS_VERSION,"config":qwen3_config(s["model"])}
    return {**out,"manifest_sha256":digest(out)}


def manifest_for_training(training):return manifest(from_training(training))


def verify_manifest(training,stored):
    expected=manifest_for_training(training)
    if not isinstance(stored,dict) or stored!=expected:
        raise ValueError("Architecture manifest differs from pinned training architecture/strategy")
    return expected


def detail(raw):
    s=resolve(raw);m=manifest(s)
    return {"valid":True,"spec":s,"manifest":m,"estimate":estimate(s),"plan":m["plan"]}


def profiles():
    import config
    base=from_training(config.default_training())
    modern=copy.deepcopy(base);modern["model"]["arch_type"]="modern"
    # Native trunk/expert implementations remain available for saved model
    # compatibility but are no longer offered as built-in profiles.
    out={}
    for fam in sorted(HF_FAMILIES):
        hf={"model_type":fam,"hidden_size":512,"num_attention_heads":8,"num_hidden_layers":6,"max_position_embeddings":2048,"vocab_size":32000}
        out[f"hf-{fam}"]=(f"{fam} configuration template (preview)",import_hf(hf))
    dense=copy.deepcopy(modern);dense["topology"]="dense";dense["experts"]=[]
    dense["tokenizer"].update(type="bpe",vocab_size=8192);dense["model"]["vocab_size"]=8192
    out["native-dense"]=("Native Dense Transformer",dense)
    for ident,label,width,layers,heads,kv in (
        ("qwen3-dense-20m","Qwen3 Dense · 20M reference",384,8,6,2),
        ("qwen3-dense-95m","Qwen3 Dense · 95M reference",768,12,12,4),
    ):
        q=copy.deepcopy(dense);q["backend"]=TRANSFORMERS
        q["model"].update(arch_type="qwen3",d_model=width,n_layers=layers,n_heads=heads,
                          n_kv_heads=kv,ctx_len=512,ffn_mult=3,vocab_size=8192)
        out[ident]=(label,q)
    flex=copy.deepcopy(dense);flex["backend"]=TRANSFORMERS;flex["topology"]="layer-moe"
    flex["model"].update(arch_type="flexolmo",d_model=256,n_layers=6,n_heads=4,n_kv_heads=2,
                         ctx_len=256,ffn_mult=3,vocab_size=8192,flex_top_k=2)
    flex["experts"]=[{"name":"specialist0","width":768},{"name":"specialist1","width":768}]
    out["flexolmo-coordinated"] = ("FlexOlmo · decentralized reference",flex)
    return out
