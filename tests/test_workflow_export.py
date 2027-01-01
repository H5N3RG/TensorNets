"""Native standalone Torch exports, safe source preservation and API contracts."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import nodetorch
import server_nodetorch
import server_state as state
import workflow_export
from test_nodetorch import workspace, node, edge
from test_network_rework import isolated_net_server
from test_graph_execution import graph, save_graph


def _write_bundle(tmp_path,g):
    f,name,mime=workflow_export.bundle(g,"python")
    if mime=="application/zip":
        z=zipfile.ZipFile(f)
        assert all(not Path(n).is_absolute() and ".." not in Path(n).parts for n in z.namelist())
        z.extractall(tmp_path)
        return tmp_path/"workflow.py",z
    path=tmp_path/name
    path.write_bytes(f.read())
    return path,None


def _script(path,*args,env=None):
    return subprocess.run([sys.executable,str(path),*args],check=False,capture_output=True,encoding="utf-8",cwd=path.parent,env={**os.environ,**(env or {}),"PYTHONPATH":"","HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1"},timeout=120)


def test_native_python_export_runs_without_tns(tmp_path):
    import math
    import torch
    from safetensors.torch import load_file
    g=graph("safetensors")
    p,z=_write_bundle(tmp_path,g)
    assert p.suffix==".py" and z is None
    source=p.read_text()
    assert "torch.optim.SGD(" in source and "torch.optim.lr_scheduler.StepLR(" in source
    assert "loss/grad_accum_steps).backward()" in source and "NativeDense(" in source
    assert "def build_workflow" not in source and "/api/graph" not in source
    text=tmp_path/"train.txt";text.write_text("A real standalone model can learn patterns. " * 400)
    out=tmp_path/"output"
    r=_script(p,"--data","data="+str(text),"--device","cpu","--output",str(out))
    assert r.returncode==0,r.stderr+r.stdout
    folder=next(out.iterdir());meta=json.loads((folder/"portable.json").read_text())
    weights=load_file(folder/"model.safetensors")
    assert meta["metrics"]["steps"]==2
    assert meta["metrics"]["learning_rate"]==0.0025
    assert math.isfinite(meta["metrics"]["val_loss"]) and all(torch.isfinite(t).all() for t in weights.values())
    assert len(weights)>1
    # Compare parameter geometry and actual weight update against the original
    # native dense implementation, not a shape-compatible fake model.
    import core,config
    training=config.operator_default_training()
    spec=meta["model"]["config"]
    training["model"].update(spec,arch_type="modern")
    training["experts"]=[];training["tokenizer"].update(type="byte",vocab_size=256,path="")
    torch.manual_seed(0)
    init=core.ModelFactory(training).create("trunk").state_dict()
    assert weights.keys()==init.keys()
    assert all(weights[k].shape==init[k].shape for k in init)
    assert any(not torch.equal(weights[k],init[k]) for k in init)
    # Editable direct Torch setup; no server or graph interpreter required.
    p.write_text(source.replace("'lr': 0.01","'lr': 0.02"))
    another=tmp_path/"edited"
    rr=_script(p,"--data","data="+str(text),"--device","cpu","--output",str(another))
    assert rr.returncode==0,rr.stderr
    assert json.loads((next(another.iterdir())/"portable.json").read_text())["metrics"]["learning_rate"]==0.005


def test_custom_source_export_never_executes(tmp_path):
    g=nodetorch.empty()
    marker=tmp_path/"never-executed"
    code=f"open({str(marker)!r},'w').write('BAD')\r\ndef sample() -> Model:\r\n    return 'Ä😀'\r\n"
    d=nodetorch.generate_definition({"id":"custom","code":code})
    g["library"]=[d];g["nodes"]=[nodetorch.instantiate(d,"custom_instance",x=-23.75,y=10)]
    p,z=_write_bundle(tmp_path,g)
    assert z is not None
    raw=[z.read(n) for n in z.namelist() if n.startswith("custom_nodes/")]
    assert raw==[code.encode(),code.encode()]
    result=_script(p)
    assert result.returncode!=0 and "no portable execution contract" in result.stderr
    assert not marker.exists()


def test_modular_zip_nested_preserves_pinned_and_library_source(tmp_path):
    g=nodetorch.empty();g["name"]="nested / example"
    marker=tmp_path/"never-ran"
    a=nodetorch.generate_definition({"id":"Custom","code":f"open({str(marker)!r}, 'w').write('A')\r\ndef produce() -> Model:\r\n    return 'Ü'\r\n"})
    b=nodetorch.generate_definition({"id":"custom","code":f"open({str(marker)!r}, 'w').write('B')\ndef consume(model: Model):\n    return model\n"})
    g["library"]=[a,b];g["nodes"]=[nodetorch.instantiate(a,"Source"),nodetorch.instantiate(b,"source")]
    g["nodes"][0]["code"]="# Incomplete pinned code\r\nif:\r\n"
    g["edges"]=[edge("link","Source","result","source","model")]
    g=nodetorch.validate(g)[0]
    g,_=nodetorch.apply(g,[{"op":"group","ids":["Source","source"],"id":"Group","label":"Nested Group"}])
    p,z=_write_bundle(tmp_path,g)
    assert z and "README.md" in z.namelist()
    paths=[n for n in z.namelist() if n.startswith("custom_nodes/")]
    assert len(paths)==4 and len(set(n.casefold() for n in paths))==4
    sources=[z.read(n) for n in paths]
    assert a["code"].encode("utf-8") in sources and b["code"].encode("utf-8") in sources
    assert b"# Incomplete pinned code\r\nif:\r\n" in sources
    assert _script(p).returncode!=0 and not marker.exists()


def test_large_workflow_becomes_zip(tmp_path):
    g=nodetorch.empty()
    g["nodes"]=[node("n"+str(i),"core",operation="tns-dataset",x=i*80,y=20) for i in range(workflow_export.SINGLE_FILE_NODES+1)]
    p,z=_write_bundle(tmp_path,g)
    assert z is not None and "torch_runtime.py" in z.namelist()
    assert _script(p).returncode!=0  # legacy nodes are design-only, never fake successful jobs


def test_saved_and_draft_export_api_read_only(workspace):
    client,hdr=workspace
    client.post("/api/graph",headers=hdr,json={"action":"mode","enabled":True})
    g=nodetorch.validate({**nodetorch.empty(),"name":"../Sicher \r\n name: ü","nodes":[node("data","core",operation="tns-dataset")]})[0]
    rev=save_graph(client,hdr,g)
    wid=client.get("/api/graph?view=status",headers=hdr).json["workflow_id"]
    next_graph=client.post("/api/graph",headers=hdr,json={"action":"new","name":"Other"}).json
    before=server_nodetorch.path().read_bytes();settings=copy.deepcopy(state.settings)
    query={"view":"export","workflow":wid,"revision":rev,"format":"json"}
    assert client.get("/api/graph",query_string=query).status_code==403
    response=client.get("/api/graph",headers=hdr,query_string=query)
    assert response.status_code==200,response.data
    assert response.json==g and response.headers["Cache-Control"]=="no-store"
    assert response.headers["Content-Disposition"].startswith("attachment;")
    assert ".." not in response.headers["Content-Disposition"] and ".json" in response.headers["Content-Disposition"]
    response.close()
    r=client.get("/api/graph",headers=hdr,query_string={**query,"format":"python"})
    assert r.status_code==200 and ".py" in r.headers["Content-Disposition"]
    assert r.headers["X-Workflow-Export-Status"]=="source-only"
    assert hdr["X-Token"].encode() not in r.data
    assert b"def run_workflow" in r.data and b"/api/graph" not in r.data
    compile(r.data,"generated.py","exec")
    r.close()
    assert client.get("/api/graph",headers=hdr,query_string={**query,"revision":next_graph["revision"]}).status_code==409
    assert client.get("/api/graph",headers=hdr,query_string={**query,"revision":""}).status_code==400
    assert client.get("/api/graph",headers=hdr,query_string={**query,"workflow":"unknown"}).status_code==400
    assert client.get("/api/graph",headers=hdr,query_string={**query,"format":"invalid"}).status_code==400
    draft={**g,"name":"Unsaved"}
    payload={"action":"export","graph":draft,"format":"json"}
    assert client.post("/api/graph",json=payload).status_code==403
    assert client.post("/api/graph",headers=hdr,json=payload).json==draft
    assert client.post("/api/graph",headers=hdr,json={**payload,"format":"unknown"}).status_code==400
    assert client.post("/api/graph",headers=hdr,json={**payload,"graph":{"schema":0}}).status_code==400
    assert server_nodetorch.path().read_bytes()==before and state.settings==settings


def test_card_rename_and_copy_exact_saved_workflow(workspace):
    client,hdr=workspace
    def post(**d):return client.post("/api/graph?view=full",headers=hdr,json=d)
    enabled=post(action="mode",enabled=True).json
    g=nodetorch.validate({**nodetorch.empty(),"name":"First","nodes":[node("n","core",operation="tns-dataset")]})[0]
    rev=save_graph(client,hdr,g)
    initial=enabled["workflow_id"]
    active=post(action="new",name="Other").json
    before=server_nodetorch.path().read_bytes()
    assert post(action="rename_workflow",id=initial,revision=active["revision"],name="Bad").status_code==409
    assert post(action="copy_workflow",id=initial,revision=active["revision"],name="Bad").status_code==409
    assert post(action="rename_workflow",id=initial,revision=rev,name="").status_code==400
    assert server_nodetorch.path().read_bytes()==before
    renamed=post(action="rename_workflow",id=initial,revision=rev,name="Renamed")
    assert renamed.status_code==200,renamed.data
    data=renamed.json
    assert data["renamed"]==initial and data["workflow_id"]==active["workflow_id"] and data["graph"]==active["graph"]
    newrev=next(row["revision"] for row in data["workflows"] if row["id"]==initial)
    assert newrev!=rev
    assert post(action="copy_workflow",id=initial,revision=rev,name="Stale").status_code==409
    copied=post(action="copy_workflow",id=initial,revision=newrev,name="Independent").json
    assert copied["copied_from"]==initial and copied["workflow_id"] not in (initial,active["workflow_id"])
    assert copied["graph"]=={**g,"name":"Independent"}
    assert post(action="open",id=initial).json["graph"]=={**g,"name":"Renamed"}


def test_qwen3_nested_export_load_merge_and_inference(tmp_path):
    import torch
    from safetensors.torch import load_file
    from transformers import Qwen3ForCausalLM
    from test_graph_execution import add_native
    g=graph("safetensors")
    next(n for n in g["nodes"] if n["operation"]=="tns-model")["params"]["architecture"]="qwen3"
    add_native(g,"train2","tns-train",{"steps":3,"batch_size":2,"eval_rounds":2,"eval_batch_size":2})
    add_native(g,"save2","tns-save-model")
    add_native(g,"merge","tns-merge-models",{"weight_b":.25})
    add_native(g,"infer","tns-inference",{"prompt":"The sun","max_tokens":3,"temperature":0.0})
    add_native(g,"download","tns-download-model")
    g["edges"] += [edge("t2-"+e["id"],e["from"]["node"],e["from"]["port"],"train2",e["to"]["port"]) for e in g["edges"] if e["to"]["node"]=="train"]
    g["edges"] += [edge("x"+str(i),*v) for i,v in enumerate([
        ("train2","checkpoint","save2","checkpoint"),("out","artifact","merge","a"),
        ("save2","artifact","merge","b"),("merge","artifact","infer","artifact"),("merge","artifact","download","artifact")])]
    g=nodetorch.validate(g)[0]
    g,_=nodetorch.apply(g,[{"op":"group","ids":["opt","sched"],"id":"optimisation","label":"Optimization"}])
    p,z=_write_bundle(tmp_path,g)
    assert z and "torch_runtime.py" in z.namelist()
    assert "Qwen3ForCausalLM(Qwen3Config(" in p.read_text()
    text=tmp_path/"data.txt";text.write_text("The sun rises. The birds sing. Standalone training. "*500)
    output=tmp_path/"trained"
    r=_script(p,"--data","data="+str(text),"--device","cpu","--output",str(output))
    assert r.returncode==0,r.stderr+r.stdout
    folders=[f for f in output.iterdir() if f.is_dir()]
    assert len(folders)==3 and len(list(output.glob("*.zip")))==1
    by_metric={json.loads((f/"portable.json").read_text())["metrics"].get("steps","merge"):f for f in folders}
    a,b,m=[load_file(by_metric[k]/"model.safetensors") for k in (2,3,"merge")]
    assert any(not torch.equal(a[k],b[k]) for k in a)
    assert all(torch.allclose(m[k],torch.lerp(a[k],b[k],.25)) for k in a)
    # Standard Hugging Face loader can consume the exported weights/config,
    # directly, from disk, with no TensorNets code at all.
    model=Qwen3ForCausalLM.from_pretrained(by_metric["merge"],local_files_only=True,use_safetensors=True)
    assert torch.isfinite(model(input_ids=torch.tensor([[1,2,3]])).logits).all()
    # Independently export and load the saved portable artifact.
    load=nodetorch.empty();add_native(load,"model","tns-load-model",{"model_ref":"old:merged"})
    add_native(load,"infer","tns-inference",{"max_tokens":2,"temperature":0})
    load["edges"]=[edge("link","model","artifact","infer","artifact")]
    file,name,mime=workflow_export.bundle(load,"python")
    script=tmp_path/name;script.write_bytes(file.read())
    again=_script(script,"--model","model="+str(by_metric["merge"]),"--device","cpu","--output",str(tmp_path/"infer"))
    assert again.returncode==0,again.stderr


def test_bpe_prepared_manifest_standalone(tmp_path):
    import dataset,tokenizer
    g=graph("checkpoint")
    t=next(n for n in g["nodes"] if n["operation"]=="tns-tokenizer")
    t["params"].update(type="bpe",vocab_size=258)
    text=tmp_path/"data.txt";text.write_text("The quick brown fox jumps across a field. "*500)
    tok=tokenizer.BPETokenizer.train(text,vocab_size=258)
    folder=tmp_path/"shards";dataset.tokenize_to_shards(text,tok,folder,shard_tokens=512)
    p,z=_write_bundle(tmp_path,g)
    r=_script(p,"--data","data="+str(folder),"--device","cpu","--output",str(tmp_path/"out"))
    assert r.returncode==0,r.stderr+r.stdout
    import torch
    output=next((tmp_path/"out").iterdir())
    saved=torch.load(output/"checkpoint.pt",map_location="cpu",weights_only=True)
    assert saved["metrics"]["steps"]==2 and saved["optimizer_state_dict"] and saved["scheduler_state_dict"]
    assert (output/"tokenizer.json").exists()
