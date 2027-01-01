"""Portable workflow exports are editable builders, never arbitrary execution."""
import copy
import io
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import threading
import zipfile

import nodetorch
import server
import server_nodetorch
import server_state as state
import workflow_export
from test_nodetorch import workspace, node, edge
from test_network_rework import isolated_net_server
from test_graph_execution import graph, setup_graph, save_graph, run_worker_job, wait_graph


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
    return subprocess.run([sys.executable,str(path),*args],check=False,capture_output=True,encoding="utf-8",env=env,timeout=60)


def test_native_python_export_is_editable_and_roundtrips(tmp_path,monkeypatch):
    g=nodetorch.validate(json.loads((Path(__file__).resolve().parents[1]/"samples"/"graph-dense.json").read_text()))[0]
    p,z=_write_bundle(tmp_path,g)
    assert p.suffix==".py" and z is None
    source=p.read_text()
    assert "def build_workflow()" in source and "core_node(" in source and "connect(" in source
    # The generated module is import-safe even if no coordinator or libraries
    # are installed. This blocker would fail if default import contacted one.
    import urllib.request
    monkeypatch.setattr(urllib.request,"build_opener",lambda *a,**k:(_ for _ in ()).throw(AssertionError("network")))
    mod=runpy.run_path(str(p))
    assert mod["build_workflow"]()==g
    out=_script(p)
    assert out.returncode==0,out.stderr
    assert json.loads(out.stdout)==g
    target=tmp_path/"reimport.json"
    assert _script(p,"json","--output",str(target)).returncode==0
    assert json.loads(target.read_text())==g
    # Edit the actual Python source, not a JSON string inside the export.
    assert "'d_model': 64" in source
    p.write_text(source.replace("'d_model': 64","'d_model': 96"))
    edited=runpy.run_path(str(p))["build_workflow"]()
    assert next(n for n in edited["nodes"] if n["operation"]=="tns-model")["params"]["d_model"]==96
    assert nodetorch.validate(edited)[0]==edited


def test_custom_source_inert_simple_builder(tmp_path):
    g=nodetorch.empty()
    marker=tmp_path/"never-executed"
    code=f"open({str(marker)!r},'w').write('BAD')\r\ndef sample() -> Model:\r\n    return 'Ä😀'\r\n"
    d=nodetorch.generate_definition({"id":"custom","code":code})
    g["library"]=[d]
    g["nodes"]=[nodetorch.instantiate(d,"custom_instance",x=-23.75,y=10)]
    g["nodes"][0]["label"]="tricky ' \" \\ ☃"
    g=nodetorch.validate(g)[0]
    p,z=_write_bundle(tmp_path,g)
    assert not z and p.suffix==".py"
    assert runpy.run_path(str(p))["build_workflow"]()==g
    result=_script(p)
    assert result.returncode==0,result.stderr
    assert json.loads(result.stdout)==g
    assert not marker.exists()


def test_modular_zip_nested_preserves_pinned_and_library_source(tmp_path):
    g=nodetorch.empty();g["name"]="nested / example"
    marker=tmp_path/"never-ran"
    a=nodetorch.generate_definition({"id":"Custom","code":f"open({str(marker)!r}, 'w').write('A')\r\ndef produce() -> Model:\r\n    return 'Ü'\r\n"})
    b=nodetorch.generate_definition({"id":"custom","code":f"open({str(marker)!r}, 'w').write('B')\ndef consume(model: Model):\n    return model\n"})
    g["library"]=[a,b]
    g["nodes"]=[nodetorch.instantiate(a,"Source"),nodetorch.instantiate(b,"source")]
    # Pinned instance source is independent of its reusable definition, and
    # an incomplete custom draft must remain an exact source string.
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
    assert runpy.run_path(str(p))["build_workflow"]()==g
    result=_script(p)
    assert result.returncode==0,result.stderr
    assert json.loads(result.stdout)==g
    assert not marker.exists()
    # Editing one instance source file changes exactly that node, not its
    # library definition or the other pinned source.
    path=tmp_path/next(n for n in paths if z.read(n)==b"# Incomplete pinned code\r\nif:\r\n")
    path.write_bytes(b"# edited\r\n")
    rebuilt=runpy.run_path(str(p))["build_workflow"]()
    assert next(n for n in rebuilt["nodes"][0]["graph"]["nodes"] if n["id"]=="Source")["code"]=="# edited\r\n"
    assert rebuilt["library"]==g["library"]


def test_large_workflow_becomes_zip(tmp_path):
    g=nodetorch.empty()
    g["nodes"]=[node("n"+str(i),"dataset",x=i*80,y=20) for i in range(workflow_export.SINGLE_FILE_NODES+1)]
    norm=nodetorch.validate(g)[0]
    p,z=_write_bundle(tmp_path,norm)
    assert z is not None and runpy.run_path(str(p))["build_workflow"]()==norm


def test_saved_and_draft_export_api_read_only(workspace):
    client,hdr=workspace
    client.post("/api/graph",headers=hdr,json={"action":"mode","enabled":True})
    g=nodetorch.validate({**nodetorch.empty(),"name":"../Sicher \r\n name: ü","nodes":[node("data","dataset")]})[0]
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
    assert hdr["X-Token"].encode() not in r.data
    namespace={"__name__":"test_module"};exec(compile(r.data,"generated.py","exec"),namespace)
    assert namespace["build_workflow"]()==g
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
    g=nodetorch.validate({**nodetorch.empty(),"name":"First","nodes":[node("n","dataset")]})[0]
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


def test_python_explicit_api_preflight_import_run(workspace,tmp_path,monkeypatch):
    from werkzeug.serving import make_server
    client,hdr=setup_graph(workspace,tmp_path,monkeypatch)
    g=graph("checkpoint")
    p,z=_write_bundle(tmp_path,g)
    assert z is None
    initial=client.get("/api/graph?view=status",headers=hdr).json
    http=make_server("127.0.0.1",0,server.app,threaded=True)
    thread=threading.Thread(target=http.serve_forever,daemon=True);thread.start()
    env={**os.environ,"TNS_TOKEN":hdr["X-Token"]}
    url="http://127.0.0.1:"+str(http.server_port)
    try:
        # Running the default export, even with access credentials present,
        # is offline and does not create workflows or enqueue anything.
        out=_script(p,env=env)
        assert out.returncode==0 and json.loads(out.stdout)==g
        assert client.get("/api/graph?view=status",headers=hdr).json==initial
        preflight=_script(p,"preflight","--url",url,env=env)
        assert preflight.returncode==0,preflight.stderr+preflight.stdout
        assert json.loads(preflight.stdout)["ready"]
        assert client.get("/api/graph?view=status",headers=hdr).json==initial
        assert _script(p,"import","--url",url,env=env).returncode!=0
        imported=_script(p,"import","--url",url,"--confirm",env=env)
        assert imported.returncode==0,imported.stderr
        assert len(json.loads(imported.stdout)["workflows"])==2 and not state.jobs
        launched=_script(p,"run","--url",url,"--confirm",env=env)
        assert launched.returncode==0,launched.stderr+launched.stdout
        assert json.loads(launched.stdout)["ready"]
        job=run_worker_job(client,hdr,monkeypatch)
        assert wait_graph(client,hdr)["status"]=="completed"
        assert (state.RUN/job["run_id"]/"trunk.pt").is_file()
    finally:
        http.shutdown();thread.join(timeout=3)
