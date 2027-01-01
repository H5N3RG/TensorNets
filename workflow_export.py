"""Generate independent executable PyTorch programs from validated workflow IR.

JSON remains the lossless editor interchange format. Python is a lowerer, not
a second graph builder or client of TensorNets. Never execute custom source
during export. Unsupported design-only operations are explicitly identified.
"""
import io
import inspect
import json
import pprint
import re
import unicodedata
import zipfile
from pathlib import Path

import architecture
import config
import core
import nodetorch
import nodetorch_ops as ops

SINGLE_FILE_BYTES = 64 * 1024
SINGLE_FILE_NODES = 24
FORMAT_INFO={"json":"JSON workflow document","python":"Standalone PyTorch / Transformers program (.py or modular ZIP)"}

# The native dense export uses the actual Torch layer implementations, not a
# second speculative Transformer. Only the modern dense wrapper below is
# specialized: it returns tied-embedding logits directly.
_NATIVE_WRAPPER='''
class NativeDense(nn.Module):
    def __init__(self, d_model, n_layers, n_heads, n_kv_heads, ctx_len, ffn_mult, vocab_size, grad_checkpointing):
        super().__init__()
        self.ctx_len=ctx_len
        self.grad_checkpointing=grad_checkpointing
        self.tok=nn.Embedding(vocab_size,d_model)
        nn.init.normal_(self.tok.weight,std=.02)
        cos,sin=_build_rope_cache(ctx_len,d_model//n_heads)
        self.register_buffer("rope_cos",cos,persistent=False)
        self.register_buffer("rope_sin",sin,persistent=False)
        self.blocks=nn.ModuleList(ModernBlock(d_model,n_heads,n_kv_heads,ffn_mult) for _ in range(n_layers))
        self.norm=RMSNorm(d_model)

    def forward(self,x):
        h=self.tok(x)
        for block in self.blocks:
            if self.grad_checkpointing and self.training and h.requires_grad:
                h=_ckpt.checkpoint(block,h,self.rope_cos,self.rope_sin,use_reentrant=False)
            else:
                h=block(h,self.rope_cos,self.rope_sin)
        return self.norm(h) @ self.tok.weight.T
'''

def _runtime_source():
    source=Path(__file__).with_name("torch_export_runtime.py").read_text(encoding="utf-8")
    components=[core.RMSNorm,architecture.swiglu_hidden,core.SwiGLU,core._build_rope_cache,core._apply_rope,core.ModernBlock]
    return source+"\n\n"+"\n\n".join(inspect.getsource(x) for x in components)+"\n_swiglu_hidden=swiglu_hidden\n"+_NATIVE_WRAPPER


def _filename(name):
    safe=unicodedata.normalize("NFKD",name).encode("ascii","ignore").decode("ascii")
    safe=re.sub(r"[^A-Za-z0-9_-]+","-",safe).strip("-_")[:72]
    return "workflow-"+(safe or "export")


def _literal(obj):
    return pprint.pformat(obj,width=100,sort_dicts=False,compact=True)


def _model_spec(p,tok):
    t=config.operator_default_training()
    m=dict(p);arch=m.pop("architecture")
    m.pop("specialist_count",None);m.pop("flex_top_k",None)
    if arch not in ("modern","qwen3"):raise ValueError("Portable export supports Native Dense and Qwen3")
    t["tokenizer"].update(type=tok["type"],vocab_size=tok["vocab_size"],path="")
    t["model"].update(m,arch_type=arch,vocab_size=tok["vocab_size"])
    t["experts"]=[]
    t=config.validate_training(t);m=t["model"]
    fields=("d_model","n_layers","n_heads","n_kv_heads","ctx_len","ffn_mult","vocab_size","grad_checkpointing")
    return {"architecture":arch,"config":architecture.qwen3_config(m) if arch=="qwen3" else {k:m[k] for k in fields},
            "ctx_len":m["ctx_len"],"grad_checkpointing":m["grad_checkpointing"]}


def _custom_sources(graph):
    """Preserve raw pinned/library files separately, without ever importing them."""
    out={}
    def add(source,kind,label):
        stem=_filename(label)[9:]
        out[f"custom_nodes/{len(out)+1:04d}-{kind}-{stem}.py"]=source.encode("utf-8")
    def visit(g):
        for d in g["library"]:add(d["code"],"definition",d["id"])
        for n in g["nodes"]:
            if n["kind"]=="python":add(n["code"],"instance",n["id"])
            elif n["kind"]=="subgraph":visit(n["graph"])
    visit(graph)
    return out


class Lowerer:
    def __init__(self,g):
        # Reuse the same boundary resolution and topological order as the
        # native graph runtime, without calling its planners or scheduler.
        from server_graph_runtime import _flatten,_order
        self.nodes,self.links=_flatten(g)
        self.order=_order(self.nodes,self.links)
        self.vars={key:f"n{i}" for i,key in enumerate(self.order)}
        self.lines=[]
        self.errors=[]
        used={src[0] for ports in self.links.values() for src in ports.values() if src}
        if not any(n.get("operation") in ops.CORE and ops.CORE[n["operation"]]["role"]=="exit" for n in self.nodes.values()):
            self.errors.append("Connect the workflow to an executable output (Save Model, Inference, Merge or Download).")
        for key,node in self.nodes.items():
            op=node.get("operation")
            if node["kind"]!="core" or op not in ops.CORE:
                self.errors.append(f"{key}: {node['kind']} operation has no portable execution contract; custom code is included separately.")
                continue
            if key not in used and ops.CORE[op]["role"]!="exit":
                self.errors.append(f"{key}: operation is not connected to a workflow output")
            for port,src in self.links[key].items():
                if src is None and port not in ops.CORE[op].get("optional_inputs",[]):
                    self.errors.append(f"{key}: connect required input {port}")
        if not self.nodes:self.errors.append("Empty workflow: add executable operations first.")
    def emit(self,s):self.lines.append(s)
    def dependency(self,k,p,op,source_port):
        src=self.links[k].get(p)
        if not src or self.nodes[src[0]].get("operation")!=op or src[1]!=source_port:
            raise ValueError(f"{k}: {p} requires {ops.CORE[op]['label']}")
        return src[0]
    def source(self,k,p,expected=None):
        src=self.links[k].get(p)
        if not src:raise ValueError(f"{k}: missing {p}")
        if expected and self.nodes[src[0]].get("operation") not in expected:
            raise ValueError(f"{k}: unsupported source operation for {p}")
        return self.vars[src[0]]
    def placement(self,k):
        context=self.links[k].get("execution")
        if context:
            op=self.nodes[context[0]]
            if op.get("operation")!="tns-distribution" or op["params"]["strategy"] not in ("single","coordinator"):
                raise ValueError(f"{k}: only single-process placement can be exported")
            if self.nodes[k]["operation"]!="tns-train" and op["params"]["strategy"]!="coordinator":
                raise ValueError(f"{k}: remote artifact operations cannot be exported")
    def train(self,k):
        p=dict(self.nodes[k]["params"]);v=self.vars[k]
        # Portable trainers are dense; specialist-only controls belong to
        # the distributed FlexOlmo runtime, not the standalone train() call.
        p.pop("expert_steps",None);p.pop("expert_batch_size",None)
        self.placement(k)
        if self.links[k].get("resume"):
            raise ValueError("Saved graph checkpoint continuation currently requires the TensorNets worker runtime")
        binding=self.links[k].get("tokens")
        if not binding or binding[1]!="tokens" or self.nodes[binding[0]].get("operation") not in ("tns-tokenizer","tns-prepare-data"):
            raise ValueError(f"{k}: standalone training needs an explicit local Prepare Dataset; remote prepared library artifacts require TensorNets")
        token=binding[0];token_op=self.nodes[token]["operation"]
        model=self.dependency(k,"model","tns-model","model")
        opt=self.dependency(k,"optimizer","torch-optimizer","optimizer")
        sched=self.dependency(k,"scheduler","torch-scheduler","scheduler")
        if self.dependency(model,"tokenizer",token_op,"tokenizer")!=token or self.dependency(opt,"model","tns-model","model")!=model or self.dependency(sched,"optimizer","torch-optimizer","optimizer")!=opt:
            raise ValueError(f"{k}: incompatible model/tokenizer/optimizer lineage")
        tp=self.nodes[token]["params"]
        if token_op=="tns-prepare-data":
            if tp["context_length"]!=self.nodes[model]["params"]["ctx_len"]:raise ValueError("Model context differs from data preparation")
            token_spec={"type":tp["tokenizer_type"],"vocab_size":tp["vocab_size"]}
        else:token_spec=tp
        spec=_model_spec(self.nodes[model]["params"],token_spec)
        optspec=self.nodes[opt]["params"];schedspec=self.nodes[sched]["params"]
        for family,s in (("optimizer",optspec),("scheduler",schedspec)):
            row=ops.family(family).get(s["implementation"])
            if row is None or not isinstance(s["options"],dict) or set(s["options"])-set(row["parameters"]):
                raise ValueError(f"{k}: unsupported {family} or options")
        tvar=self.vars[token]
        self.emit(f"    # Fresh independent model for trainer {k!r}.")
        self.emit(f"    {v}_spec = {_literal(spec)}")
        self.emit(f"    seed_all({tvar}.seed)")
        # Native construction is explicit, editable Python, not a graph runtime.
        if spec["architecture"]=="qwen3":
            self.emit("    from transformers import Qwen3Config, Qwen3ForCausalLM")
            self.emit(f"    {v}_model = Qwen3ForCausalLM(Qwen3Config(**{v}_spec['config'])).to(device)")
            if spec["grad_checkpointing"]:self.emit(f"    {v}_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={{'use_reentrant': False}})")
        else:self.emit(f"    {v}_model = NativeDense(**{v}_spec['config']).to(device)")
        self.emit(f"    {v}_optimizer = torch.optim.{optspec['implementation']}({v}_model.parameters(), **{_literal(optspec['options'])})")
        options=dict(schedspec["options"])
        if schedspec["implementation"]=="OneCycleLR":options.setdefault("total_steps",p["steps"])
        if schedspec["implementation"]=="None":self.emit(f"    {v}_scheduler = None")
        else:self.emit(f"    {v}_scheduler = torch.optim.lr_scheduler.{schedspec['implementation']}({v}_optimizer, **{_literal(options)})")
        self.emit(f"    {v}_metrics = train({v}_model, {tvar}, {v}_optimizer, {v}_scheduler, ctx_len={v}_spec['ctx_len'], device=device, **{_literal(p)})")
        self.emit(f"    {v}_tokenizer = {tvar}_tokenizer")
    def lower(self):
        if self.errors:return
        for k in self.order:
            n=self.nodes[k];p=n["params"];op=n["operation"];v=self.vars[k]
            try:
                self.emit(f"    # {n['label']!r} ({k!r})")
                if op=="tns-dataset":
                    self.emit(f"    {v} = require(args.data, {k!r}, '--data')  # provide the source on this computer")
                elif op=="tns-tokenizer":
                    d=self.dependency(k,"dataset","tns-dataset","dataset")
                    dp=self.nodes[d]["params"]
                    self.emit(f"    {v}, {v}_tokenizer = prepare_tokens({self.vars[d]}, {p['type']!r}, {p['vocab_size']!r}, args.tokenizer.get({k!r}), {dp['token_budget']!r}, {dp['validation_fraction']!r}, {dp['seed']!r}, scratch, {v!r})")
                elif op=="tns-prepare-data":
                    d=self.dependency(k,"dataset","tns-dataset","dataset")
                    ref=self.nodes[d]["params"]["ref"]
                    if ref.startswith(("prepared:","shards:")) or ref.lower().endswith(".jsonl") or p["deduplicate"] or p["specialist_count"]:
                        raise ValueError("Portable Prepare Dataset supports plain local text and dense training only; acquisition, structured curation and specialist partitioning need the data worker runtime")
                    self.emit(f"    {v}, {v}_tokenizer = prepare_local_tokens({self.vars[d]}, {p['tokenizer_type']!r}, {p['vocab_size']!r}, args.tokenizer.get({k!r}), {p['token_budget']!r}, {p['validation_fraction']!r}, {p['seed']!r}, scratch, {v!r}, {p['context_length']!r}, {p['token_budget_mode']!r})")
                elif op in ("tns-model","torch-optimizer","torch-scheduler"):
                    self.emit("    # Constructor is expanded directly into its trainer below.")
                elif op in ("tns-worker-pool","tns-distribution"):
                    if op=="tns-distribution" and p["strategy"] not in ("single","coordinator"):
                        raise ValueError("Unsupported distribution strategy; portable export is process-local")
                    self.emit("    # TNS worker placement is replaced by this process's --device; no remote dispatch.")
                elif op=="tns-train":self.train(k)
                elif op=="tns-save-model":
                    self.placement(k)
                    src=self.source(k,"checkpoint",{"tns-train"})
                    self.emit(f"    {v} = save_model({src}_model, {src}_spec, {src}_tokenizer, {src}_metrics, {src}_optimizer, {src}_scheduler, args.output / {v!r}, {p['format']!r})")
                elif op in ("tns-posttrain-data","tns-posttrain-update","tns-posttrain","tns-lora-adapter","tns-load-adapter","tns-compose-lora","tns-download-adapter"):
                    raise ValueError("Posttraining graph currently requires the TensorNets preparation and worker runtime")
                elif op in ("tns-acquire-data","tns-prepared-dataset"):
                    raise ValueError("Manifest acquisition and library preparation require the TensorNets data worker runtime")
                elif op=="tns-load-training-checkpoint":
                    raise ValueError("Saved graph checkpoint continuation currently requires the TensorNets worker runtime")
                elif op=="tns-load-model":
                    self.emit(f"    {v} = load_model(require(args.model, {k!r}, '--model'), device)")
                elif op=="tns-merge-models":
                    self.placement(k)
                    a=self.source(k,"a",{"tns-save-model","tns-load-model","tns-merge-models"});b=self.source(k,"b",{"tns-save-model","tns-load-model","tns-merge-models"})
                    self.emit(f"    {v} = merge_models({a}, {b}, {p['weight_b']!r}, args.output / {v!r}, device)")
                elif op=="tns-inference":
                    self.placement(k)
                    src=self.source(k,"artifact",{"tns-save-model","tns-load-model","tns-merge-models"})
                    self.emit(f"    {v} = inference({src}, **{_literal(p)})")
                elif op=="tns-download-model":
                    src=self.source(k,"artifact",{"tns-save-model","tns-load-model","tns-merge-models"})
                    self.emit(f"    {v} = package_model({src}, args.output / {v!r})")
                else:raise ValueError("No portable implementation")
            except (ValueError,TypeError,KeyError) as ex:self.errors.append(f"{k}: {ex}")
    def program(self,modular):
        self.lower()
        prefix="# Standalone PyTorch / Transformers workflow. No TensorNets installation or API required.\n"
        prefix+= "from torch_runtime import *\n" if modular else _runtime_source()+"\n\n"
        if self.errors:
            return prefix+"\n# Exported design source; resolve these unsupported operations before executing.\n"+f"BLOCKERS = {_literal(self.errors)}\n\ndef run_workflow(args, scratch):\n    raise SystemExit('Not executable:\\n'+'\\n'.join(BLOCKERS))\n\nif __name__ == '__main__':\n    run_workflow(None, None)\n"
        prefix+="\ndef run_workflow(args, scratch):\n    device=torch.device(args.device)\n    args.output.mkdir(parents=True,exist_ok=True)\n    print('Running locally on '+str(device)+'; original worker placement is not dispatched.',flush=True)\n"
        prefix+="\n".join(self.lines)+"\n"
        prefix+="\nif __name__ == '__main__':\n    args=main_args()\n    with tempfile.TemporaryDirectory(prefix='torch-workflow-') as scratch:\n        run_workflow(args, scratch)\n"
        return prefix


_README="""# Standalone PyTorch workflow

No TensorNets installation, server, token, or API is used. Use a normal Python
environment with PyTorch, NumPy, safetensors, and (for Qwen3 or BPE) transformers
and tokenizers. The workflow.py entrypoint contains real Python statements for
model construction, optimizer, scheduler, training and export. The helper
module contains the Torch training loop and native dense model.

Example (substitute the actual node IDs and your local files):
```bash
python workflow.py --data data=corpus.txt --device cpu --output results
# BPE: provide the original matching tokenizer JSON:
python workflow.py --data data=corpus.txt --tokenizer tokens=tokenizer.json --device cuda --output results
```

Dataset references are resolved explicitly using --data NODE=PATH; raw text,
JSONL with a text field, or compatible prepared token shards are supported.
--model NODE=PATH supplies a portable artifact directory or a local HF Qwen3
Safetensors directory for Load Saved Model. Save Model writes independent
Safetensors or a PyTorch checkpoint; Qwen3 also writes the upstream model config.
Existing output model directories are never overwritten. Use a new --output
for repeated runs. Worker Pool and single/coordinator placement become one
local Torch process, not remote TNS delegation.

The export contains no source code execution for graph custom nodes: their
actual source is included in custom_nodes/ for manual integration. Workflows
with an unsupported/incomplete operation explicitly stop before executing any
node, rather than silently ignoring it. The original graph remains available
through JSON export.
"""


def bundle(graph,format):
    if not isinstance(format,str) or format not in FORMAT_INFO:raise ValueError("Unknown workflow export format (choose json or python)")
    graph=nodetorch.validate(graph)[0];name=_filename(graph["name"])
    if format=="json":
        return io.BytesIO((json.dumps(graph,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode()),name+".json","application/json"
    sources=_custom_sources(graph)
    modular=bool(sources or len(nodetorch.canonical(graph))>SINGLE_FILE_BYTES or len(graph["nodes"])>SINGLE_FILE_NODES or any(n["kind"]=="subgraph" for n in graph["nodes"]))
    lowerer=Lowerer(graph)
    source=lowerer.program(modular).encode("utf-8")
    if not modular and len(source)<=SINGLE_FILE_BYTES:
        output=io.BytesIO(source)
        output.export_status="source-only" if lowerer.errors else "standalone"
        return output,name+".py","text/x-python"
    if not modular:
        lowerer=Lowerer(graph)
        source=lowerer.program(True).encode("utf-8")
    output=io.BytesIO()
    output.export_status="source-only" if lowerer.errors else "standalone"
    with zipfile.ZipFile(output,"w",compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("workflow.py",source)
        z.writestr("torch_runtime.py",_runtime_source())
        z.writestr("README.md",_README)
        z.writestr("requirements.txt","torch\nnumpy\nsafetensors\ntransformers=="+architecture.TRANSFORMERS_VERSION+"\ntokenizers>=0.15,<1\n")
        for path,code in sources.items():z.writestr(path,code)
    output.seek(0)
    return output,name+".zip","application/zip"
