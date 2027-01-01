"""Catalog discovery, resumable origins, prepared corpus API and training."""
import bz2
import gzip
import hashlib
import io
import json
import socket
from pathlib import Path
from types import SimpleNamespace
import pytest

import corpus_builder as cb
import corpus_store as reg


class Response(io.BytesIO):
    def __init__(self,data,status=200,headers=None):
        super().__init__(data); self.status=status
        self.headers={"Content-Length":str(len(data)),**(headers or {})}


class Origin:
    def __init__(self,objects):
        self.objects=objects;self.calls=[];self.interrupt=False
    def open(self,req,timeout=60):
        url=req.full_url;data=self.objects[url];rng=req.get_header("Range")
        self.calls.append((url,rng))
        if rng:
            offset=int(rng.split("=")[1].split("-")[0])
            return Response(data[offset:],206,{"Content-Range":f"bytes {offset}-{len(data)-1}/{len(data)}","ETag":'"fixed"'})
        if self.interrupt and url.endswith(".jsonl.gz"):
            self.interrupt=False
            return Response(data[:len(data)//2],200,{"Content-Length":str(len(data)),"ETag":'"fixed"'})
        return Response(data,headers={"ETag":'"fixed"'})



def make_origin(monkeypatch):
    monkeypatch.setenv("TN_CORPUS_ALLOWED_HOSTS","catalog.example.org")
    root="https://catalog.example.org"
    content=[{"text":f"Dokument {i}. "+("Dies ist ein sauberer deutscher Trainingstext über Wissenschaft und Geschichte. "*15),"license":"cc0","id":str(i)} for i in range(2400)]
    raw=gzip.compress("".join(json.dumps(x)+"\n" for x in content).encode())
    url=root+"/data.jsonl.gz"
    listing=(url+" "+hashlib.sha256(raw).hexdigest()+" "+str(len(raw))+"\n").encode()
    origin=Origin({root+"/urls.txt":listing,url:raw})
    spec=cb.validate_spec({"manifest_url":root+"/urls.txt","target_bytes":len(raw)})
    return origin,spec,raw


def factory(origin):
    return lambda hosts: cb.Fetcher(hosts,opener=origin,resolver=lambda *a,**k:[(socket.AF_INET,socket.SOCK_STREAM,6,"",("93.184.216.34",443))])


def test_generic_list_resume_and_verify(tmp_path,monkeypatch):
    origin,spec,raw=make_origin(monkeypatch)
    items=cb.decode_list(origin.objects[spec["manifest_url"]],spec)
    origin.interrupt=True
    with pytest.raises(cb.SourceDeferred):
        cb.build(spec,tmp_path/"job",tmp_path/"cas",items=items,fetcher_factory=factory(origin))
    r=cb.build(spec,tmp_path/"job",tmp_path/"cas",items=items,fetcher_factory=factory(origin))
    assert r["complete"] and r["stored_bytes"]==len(raw) and len(r["tiles"])==1
    assert any(rng for _,rng in origin.calls)
    assert r["origins"][0]["publisher_verified"]
    for tile in r["tiles"]:
        path=reg.fetch_tile(tile,tmp_path/"cas")
        assert reg._verify_file(path,tile)
        assert all(row["source_sha256"]==hashlib.sha256(raw).hexdigest() for row in reg.iter_records(path,tile))


def test_unbounded_persisted_file_cursor(tmp_path,monkeypatch):
    import config
    origin,spec,raw=make_origin(monkeypatch)
    spec=cb.validate_spec({**spec,"target_bytes":None,"max_download_bytes":None})
    url=spec["manifest_url"].replace("urls.txt","second.jsonl.gz")
    origin.objects[url]=raw
    items=cb.decode_list(origin.objects[spec["manifest_url"]]+(url+"\n").encode(),spec)
    original=origin.open
    import urllib.error
    def flaky(req,timeout=60):
        if req.full_url==url:raise urllib.error.HTTPError(url,429,"rate",{"Retry-After":"120"},None)
        return original(req,timeout)
    origin.open=flaky
    with pytest.raises(cb.SourceDeferred,match="429") as ex:
        cb.build(spec,tmp_path/"job",tmp_path/"cas",items=items,fetcher_factory=factory(origin))
    assert ex.value.delay==120
    assert json.loads((tmp_path/"job"/"progress.json").read_text())["cursor"]==1
    count=len(origin.calls)
    origin.open=original
    r=cb.build(spec,tmp_path/"job",tmp_path/"cas",items=items,fetcher_factory=factory(origin))
    assert r["complete"] and len(r["origins"])==2 and len(origin.calls)==count+1
    t=config.default_training();t["corpus"]["token_budget"]=20_000_000_000
    assert config.validate_training(t)["corpus"]["token_budget"]==20_000_000_000


@pytest.mark.parametrize("dense",[False,True,"qwen3","flexolmo"])
def test_api_builder_activation_and_prepared_tile_execution(tmp_path,monkeypatch,dense):
    import time
    import os
    import config
    import core
    import server
    import server_state
    import server_corpus
    import server_training
    import corpus_tokens
    import tokenizer
    import node
    import architecture
    qwen=dense=="qwen3"
    flex=dense=="flexolmo"
    dense=bool(dense) and not flex
    legacy_proto=9 if flex else 8 if qwen else 7 if dense else 6
    proto=18
    caps={"protocol":proto,"transformers_version":core.model_backends.transformers_version()}
    coord=tmp_path/"coord";coord.mkdir()
    run=coord/"run";run.mkdir()
    state=coord/".tensornets";state.mkdir()
    for attr,path in {"ROOT":coord,"STATE":state,"CONFIG":state/"config.json","CONFIG_V1_BAK":state/"config.json.v1.bak","PRESETS_DIR":state/"presets"}.items():
        monkeypatch.setattr(config,attr,path)
    cfg=config.defaults();cfg["training"]["model"].update(d_model=32,n_layers=1,n_heads=2,ctx_len=16,vocab_size=512)
    cfg["training"]["tokenizer"].update(type="bpe",vocab_size=512)
    cfg["training"]["experts"]=[{"name":"expert0","width":32},{"name":"expert1","width":32}]
    cfg["training"]["hyperparameters"]["batch_size"].update(trunk=2,expert=2)
    if dense:
        cfg["training"]["experts"]=[]
        cfg["training"]["model"]["arch_type"]="qwen3" if qwen else "modern"
    if flex:
        cfg["training"]["model"].update(arch_type="flexolmo",flex_top_k=2)
        for exp in cfg["training"]["experts"]:exp["width"]=128
    cfg["workers"]={"worker":{"enabled":True,"slot":None if dense else 0}}
    cfg["roles"]["coordinator"]=True
    cfg["training"]=config.validate_training(cfg["training"])
    config.save(cfg)
    monkeypatch.setattr(server_state,"ROOT",coord)
    monkeypatch.setattr(server_state,"RUN",run)
    monkeypatch.setattr(server_state,"settings",cfg)
    monkeypatch.setattr(server_state,"active",{})
    monkeypatch.setattr(server_state,"jobs",{})
    monkeypatch.setattr(server_state,"nodes",{"worker":{"seen":time.time(),"protocol":proto,"capabilities":caps,"device":"cpu"}})
    monkeypatch.setattr(server_state,"active_run_id",None)
    monkeypatch.setattr(server_state,"merge_running",False)
    monkeypatch.setattr(server_state,"pipeline",None)
    origin,spec,raw=make_origin(monkeypatch)
    import prepared_peer, corpus_worker
    real_plan=server_corpus.discover_plan
    monkeypatch.setattr(server_corpus,"discover_plan",lambda spec,**kw:real_plan(spec,fetcher_factory=factory(origin),**kw))
    monkeypatch.setattr(server_corpus,"_peers",{})
    peer=prepared_peer.Peer("http://127.0.0.1:8700",tmp_path/"builder-worker"/".tensornets")
    client=server.app.test_client();headers={"X-Token":server_state.TOKEN}
    assert client.post("/api/data/builder",json={"action":"start"}).status_code==403
    if dense and not qwen:
        import server_sources
        url=next(u for u in origin.objects if u.endswith(".jsonl.gz"))
        row=server_sources.save({"id":"discovered","manifest_url":url,"direct_file":True})
        response=client.post("/api/data/builder",headers=headers,json={"action":"start","source_id":row["id"],"source_revision":row["revision"],"spec":{"target_bytes":len(raw)}})
        # Registry changes after scheduling cannot affect the pinned acquisition.
        server_sources.delete(row["id"],row["revision"])
    else:
        response=client.post("/api/data/builder",headers=headers,json={"action":"start","spec":spec})
    assert response.status_code==200,response.data
    jid=response.json["id"]
    deadline=time.monotonic()+15
    def call_worker(p,body=None):
        with server.app.test_client() as c:
            response=c.post(p,json=body,headers=headers)
            assert response.status_code==200,response.data
            return response.data
    # The new plan is pinned to verbatim mode and an old acquisition worker
    # cannot get a lease, even though its training protocol remains supported.
    while time.monotonic()<deadline:
        st=client.get("/api/data/builder?id="+jid,headers=headers).json
        if st["phase"]=="waiting_workers":break
        time.sleep(.05)
    assert st["text_mode"]==cb.ORIGINAL_MODE
    legacy_poll=json.loads(call_worker("/api/poll",{"name":"worker","protocol":legacy_proto,"capabilities":{**caps,"protocol":legacy_proto},"device":"cpu","corpus_peer":peer.advertise()}))
    assert legacy_poll.get("corpus_job") is None
    while time.monotonic()<deadline:
        poll=json.loads(call_worker("/api/poll",{"name":"worker","protocol":reg.ORIGINAL_PROTOCOL,"capabilities":{**caps,"protocol":reg.ORIGINAL_PROTOCOL},"device":"cpu","corpus_peer":peer.advertise()}))
        if poll.get("corpus_job"):
            corpus_worker.run(poll["corpus_job"],peer,call_worker,fetcher_factory=factory(origin))
        state_now=client.get("/api/data/builder?id="+jid,headers=headers).json
        if state_now["status"]!="running":break
        time.sleep(.05)
    assert state_now["status"]=="complete",state_now
    assert server_corpus.result(jid)["text_mode"]==cb.ORIGINAL_MODE
    server_state.nodes["worker"]["protocol"]=proto
    assert not server_corpus.cache_dir().exists()
    assert len(list(peer.cache.iterdir()))==1
    assert (peer.cache/hashlib.sha256(raw).hexdigest()).read_bytes()==raw
    assert not (server_corpus.job_dir(jid).parent/"raw").exists()
    import agent_tns
    import server_agent
    assert agent_tns.classify_tns_command("tns corpus build --target-gb 4")["mode"]=="write"
    assert agent_tns.classify_tns_command("tns corpus status")["mode"]=="read"
    harness=server_agent._agent_tool_tns({"command":"tns corpus status --id "+jid})
    assert "complete" in json.dumps(harness)
    response=client.post("/api/data/builder",json={"action":"activate","id":jid,"token_budget":8000,"val_ratio":0.1,"seed":27},headers=headers)
    assert response.status_code==200,response.data
    assert server_training.corpus_ready()
    training=server_state.settings["training"]
    assert abs(training["hyperparameters"]["train_val_split"]-.9)<1e-8 and training["hyperparameters"]["seed"]==27
    assert training["corpus"]["source"]=="prepared"
    server_state.nodes["worker"]["protocol"]=legacy_proto
    assert not server_training.training_preflight()["ready"]
    blocked=client.post("/api/start",headers=headers,json={"type":"dense" if dense else "trunk","node":"worker","steps":1})
    assert blocked.status_code==409 and "protocol 12" in blocked.json["error"]
    server_state.nodes["worker"]["protocol"]=proto
    import preprocessing_worker
    assert not server_training.training_preflight()["ready"]
    r=client.post("/api/data/preprocessing",headers=headers,json={"action":"prepare","worker":"worker"})
    assert r.status_code==200,r.data
    packet=client.post("/api/poll",headers=headers,json={"name":"worker","protocol":proto,"capabilities":caps,"device":"cpu","corpus_peer":peer.advertise()}).json["preprocessing_job"]
    def preparation_call(p,body=None):
        with server.app.test_client() as c:
            response=c.get(p,headers=headers) if body is None else c.post(p,json=body,headers=headers)
            assert response.status_code==200,response.data
            return response.data
    def download(p,out,size):
        out.write(preparation_call(p))
    preprocessing_worker.run(packet,peer,preparation_call,download)
    assert client.get("/api/data/preprocessing",headers=headers).json["status"]=="complete"
    token=tokenizer.ByteTokenizer()
    manifest=corpus_tokens.build_manifest(training,token.sha256(),0,architecture.data_shard_count(training))
    # Start/dispatch creates the canonical run manifest authorizing internal tile requests.
    if dense:
        if qwen:
            server_state.nodes["worker"]["protocol"]=7
            assert not server_agent._agent_tool_training_preflight({})["ready"]
            blocked=client.post("/api/start",headers=headers,json={"type":"dense","node":"worker","steps":1})
            assert blocked.status_code==409 and ("Qwen3" in blocked.json["error"] or "protocol 12" in blocked.json["error"])
            server_state.nodes["worker"]["protocol"]=proto
        assert server_agent._agent_tool_training_preflight({})["ready"]
        assert server_agent._agent_tool_training_preflight({})["required_slots"]==["dense"]
        assert agent_tns.classify_tns_command("tns start --type dense --steps 2")["mode"]=="write"
        assert client.post("/api/start",headers=headers,json={"type":"expert","node":"worker","steps":2}).status_code==400
        assert client.post("/api/worker",headers=headers,json={"name":"worker","slot":None,"enabled":True}).status_code==200
        result=server_training.start_pipeline(steps=2)
    else:
        result,code=server_training.enqueue_training_job({"type":"trunk","node":"worker","steps":2})
        assert code==200,result
    rid=result["run_id"]
    assert (run/rid/"tokenizer.json").is_file()
    assert "tokenizer_json" not in json.loads((run/rid/"token-preparation.json").read_text())
    assert json.loads((run/rid/"run.json").read_text())["token_preparation_id"]
    assert json.loads((run/rid/"run.json").read_text())["tokenizer_source"]=="explicit-data-preparation"
    job=client.post("/api/poll",json={"name":"worker","protocol":proto,"capabilities":caps,"device":"cpu"},headers=headers).json["job"]
    if dense:
        assert job["slot"] is None and job["dataset_manifest"]["shard_count"]==1
        assert job["architecture_manifest"]["plan"]["strategy"]==("tns-transformers-dense-v1" if qwen else "tns-native-dense-v1")
    digest=manifest["tiles"][0]["sha256"]
    path=f"/api/runs/{rid}/prepared/{digest}"
    assert client.get(path).status_code==403
    assert client.get(f"/api/runs/{rid}/prepared/"+"0"*64,headers=headers).status_code==404
    assert client.get(path,headers=headers).status_code==200
    worker=tmp_path/"worker";worker.mkdir()
    monkeypatch.setattr(config,"ROOT",worker)
    monkeypatch.setattr(node,"a",SimpleNamespace(name="worker",server="http://local",precision="fp32"))
    monkeypatch.setattr(node,"dev","cpu")
    monkeypatch.setattr(node,"_swarm_cache",None)
    monkeypatch.setattr(node,"_swarm_key",None)
    paths=[]
    class PreparedOpener:
        def open(self,req,timeout=60):
            from urllib.parse import urlsplit
            p=urlsplit(req.full_url).path;paths.append(p)
            res=client.get(p,headers=headers)
            assert res.status_code==200,res.data
            return Response(res.data)
    monkeypatch.setattr(node,"opener",PreparedOpener())
    monkeypatch.setenv("TN_TOKEN",server_state.TOKEN)
    def call(p,body=None):
        res=client.get(p,headers=headers) if body is None else client.post(p,data=json.dumps(body).encode() if isinstance(body,dict) else body,headers=headers)
        assert res.status_code==200,res.data
        return res.data
    monkeypatch.setattr(node,"call",call)
    monkeypatch.setattr(corpus_tokens.CorpusTokens,"materialize_tokens",lambda *a,**k:pytest.fail("Training must not tokenize the raw corpus"))
    node.run(job)
    assert all("/prepared/" in p for p in paths)
    if dense:
        import inference,torch
        # The worker upload must be committed before pipeline export.
        done=client.post("/api/job-done",headers=headers,json={"name":"worker","job_id":job["job_id"],"event_id":job["event_id"]})
        assert done.status_code==200,done.data
        until=time.monotonic()+25
        while time.monotonic()<until and server_training.pipeline_snapshot()["status"]=="running":time.sleep(.03)
        assert server_training.pipeline_snapshot()["status"]=="completed",server_training.pipeline_snapshot()
        rdir=run/rid
        assert (rdir/"merged.safetensors").is_file()
        assert not list(rdir.glob("expert*.pt")) and not (rdir/"baseline.pt").exists()
        tr,ex,router,slots=inference.load_variant(rdir,"merged")
        assert ex==slots==[] and router is None
        torch.testing.assert_close(core.logits(tr,torch.tensor([[1,2,3]])),core.logits(inference.load_variant(rdir,"trunk")[0],torch.tensor([[1,2,3]])))
        assert server_training.load_run_eval(rid)["val_losses"]["merged"]>0
        generated=inference.generate(rdir,"merged","Test",max_bytes=4,temperature=0)
        assert generated["tokenizer_type"]=="bpe" and generated["generated_tokens"]>0 and generated["expert_slots"]==[]
        # Resume without requiring a slot or a fake expert.
        res=client.post("/api/start",headers=headers,json={"type":"dense","node":"worker","steps":1,"resume_run_id":rid})
        assert res.status_code==200,res.data
        resumed=client.post("/api/poll",headers=headers,json={"name":"worker","protocol":proto,"capabilities":caps,"device":"cpu"}).json["job"]
        assert resumed["resume"] and resumed["slot"] is None
        node.run(resumed)
    if flex:
        import inference,torch
        assert job["dataset_manifest"]["shard_index"]==0 and job["dataset_manifest"]["shard_count"]==3
        done=client.post("/api/job-done",headers=headers,json={"name":"worker","job_id":job["job_id"],"event_id":job["event_id"]})
        assert done.status_code==200,done.data
        anchor=run/rid/"trunk.pt"
        original=anchor.read_bytes()
        for slot in (0,1):
            result,code=server_training.enqueue_training_job({"type":"expert","node":"worker","slot":slot,"steps":3})
            assert code==200,result
            exp_job=client.post("/api/poll",json={"name":"worker","protocol":proto,"capabilities":caps,"device":"cpu"},headers=headers).json["job"]
            assert exp_job["dataset_manifest"]["shard_index"]==slot+1 and exp_job["dataset_manifest"]["shard_count"]==3
            node.run(exp_job)
            done=client.post("/api/job-done",headers=headers,json={"name":"worker","job_id":exp_job["job_id"],"event_id":exp_job["event_id"]})
            assert done.status_code==200,done.data
            assert anchor.read_bytes()==original
            assert (run/rid/f"expert{slot}.pt").is_file()
        # Merge via real coordinator, including Safetensors + evaluation.
        def forbidden_train(*args,**kwargs):raise AssertionError("FlexOlmo merge attempted post-training")
        monkeypatch.setattr(core,"train",forbidden_train)
        res=client.post("/api/start",headers=headers,json={"type":"merge"})
        assert res.status_code==200,res.data
        until=time.monotonic()+30
        while time.monotonic()<until and server_state.merge_running:time.sleep(.03)
        assert not server_state.merge_running
        assert (run/rid/"merged.safetensors").is_file(),server_state.result
        assert server_training.load_run_eval(rid)["val_losses"]["merged"]>0
        tr,ex,router,slots=inference.load_variant(run/rid,"merged")
        assert router is None
        assert core.logits(tr,torch.tensor([[1,2,3]]),ex).shape==(1,3,512)
        assert inference.generate(run/rid,"merged","Test",max_bytes=4,temperature=0)["generated_tokens"]>0
        assert client.post("/api/start",headers=headers,json={"type":"baseline","node":"worker","steps":1}).status_code==400
        assert client.post("/api/start",headers=headers,json={"type":"trunk","node":"worker","resume_run_id":rid,"steps":1}).status_code==400
    peer.close()
    checkpoint=run/rid/"trunk.pt"
    assert checkpoint.is_file()
    core.verify_checkpoint_arch(core.inspect_checkpoint_file(checkpoint)[0],training)
    assert any((worker/".tensornets"/"dataset_cache").iterdir())
    # Prepared provenance contains original publisher record ID/hash.
    ledgers=list(((peer.root)/"token_cache").rglob("provenance.jsonl"))
    assert ledgers and "source_sha256" in ledgers[0].read_text()


def test_static_list_refuses_private_hosts_and_bad_checksum(tmp_path,monkeypatch):
    origin,spec,raw=make_origin(monkeypatch)
    with pytest.raises(ValueError,match="Unapproved"):
        cb.decode_list(b"https://127.0.0.1/a.txt\n",spec)
    f=cb.Fetcher({"catalog.example.org"},resolver=lambda *a,**k:[(socket.AF_INET,socket.SOCK_STREAM,6,"",("127.0.0.1",443))])
    with pytest.raises(ValueError,match="Non-public"):
        f.check(spec["manifest_url"])
    items=cb.decode_list(origin.objects[spec["manifest_url"]],spec)
    items[0]["sha256"]="0"*64
    with pytest.raises(ValueError,match="SHA-256 mismatch"):
        cb.build(spec,tmp_path/"job",tmp_path/"cas",items=items,fetcher_factory=factory(origin))


def test_unbounded_raw_only_budget_cannot_claim_full_dataset(tmp_path,monkeypatch):
    origin,spec,raw=make_origin(monkeypatch)
    spec=cb.validate_spec({**spec,"target_bytes":None,"max_download_bytes":1024**2})
    items=cb.decode_list(origin.objects[spec["manifest_url"]],spec)
    items.append({"url":spec["manifest_url"].replace("urls.txt","large.jsonl"),"sha256":"","size_bytes":2*1024**2})
    r=cb.build(spec,tmp_path/"job",tmp_path/"cas",items=items,fetcher_factory=factory(origin))
    assert r["tiles"] and not r["complete"]


def test_reference_manifest_is_pinned_and_hosts_scoped(monkeypatch):
    monkeypatch.delenv("TN_CORPUS_ALLOWED_HOSTS",raising=False)
    spec=cb.validate_spec({})
    assert spec["manifest_url"]==cb.DEFAULT_LIST
    assert set(spec["download_hosts"])==set(cb.DEFAULT_DOWNLOAD_HOSTS)
    listing=Path(__file__).resolve().parents[1]/"samples"/"common-pile.urls.txt"
    items=cb.decode_list(listing.read_bytes(),spec)
    assert len(items)==98 and sum(i["size_bytes"] for i in items)>50_000_000_000
    assert items[0]["size_bytes"]==17_028_282
    assert all(i["sha256"] and i["size_bytes"] for i in items)
    assert [i["size_bytes"] for i in items]==sorted(i["size_bytes"] for i in items)
    custom=cb.validate_spec({"manifest_url":"https://custom.example/list.txt"})
    assert cb.allowed_hosts(custom)=={"custom.example"}
    with pytest.raises(ValueError,match="Unapproved"):
        cb.decode_list(listing.read_bytes(),custom)


def test_generic_nested_metadata_preserves_attribution(tmp_path):
    path=tmp_path/"raw"
    data={"id":"record-1","source":"source-label","text":"Example text",
          "metadata":{"author":"Author","title":"Title","license":"CC BY 4.0",
                      "url":"https://example.org/article?token=secret",
                      "provenance":"https://example.org/archive?key=secret"}}
    path.write_bytes(gzip.compress((json.dumps(data)+"\n").encode()))
    item={"url":"https://example.org/example.json.gz"}
    row=next(cb.records(path,item))
    assert row["id"]=="record-1" and row["author"]=="Author" and row["title"]=="Title"
    assert row["license"]=="CC BY 4.0" and row["source"]=="source-label"
    assert row["source_url"]=="https://example.org/article"
    assert row["provenance"]=="https://example.org/archive"


def test_approved_cdn_redirect_keeps_resume_headers():
    import urllib.request
    f=cb.Fetcher({"origin.example","cdn.example"},resolver=lambda *a,**k:[(socket.AF_INET,socket.SOCK_STREAM,6,"",("93.184.216.34",443))])
    req=urllib.request.Request("https://origin.example/file",headers={"Range":"bytes=100-","If-Range":'"etag"',"Authorization":"Bearer secret"})
    redirected=cb._Redirect(f).redirect_request(req,None,302,"Found",{},"https://cdn.example/file")
    assert redirected.get_header("Range")=="bytes=100-"
    assert redirected.get_header("If-range")=='"etag"'
    assert redirected.get_header("Authorization") is None


def test_original_code_no_processing_and_legacy_read(tmp_path,monkeypatch):
    code='def example():\r\n\tvalue = "two  spaces"\r\n    # e\u0301\r\n\r\n\r\n    return value  \r\n'
    root="https://catalog.example.org"
    url=root+"/code.jsonl.gz"
    raw=gzip.compress((json.dumps({"text":code,"metadata":{"license":"MIT"}})+"\n").encode())
    manifest=root+"/urls.txt"
    listing=(url+" "+hashlib.sha256(raw).hexdigest()+" "+str(len(raw))+"\n").encode()
    origin=Origin({manifest:listing,url:raw})
    spec=cb.validate_spec({"manifest_url":manifest,"target_bytes":None})
    items=cb.decode_list(listing,spec)
    parser=cb.records
    def forbidden(*args,**kwargs):raise AssertionError("Acquisition decoded source")
    monkeypatch.setattr(cb,"records",forbidden)
    report=cb.build(spec,tmp_path/"job",tmp_path/"cas",items=items,fetcher_factory=factory(origin))
    assert report["text_mode"]==cb.ORIGINAL_MODE and report["stored_bytes"]==len(raw)
    assert "documents" not in report and "clean_bytes" not in report
    tile=report["tiles"][0]
    path=tmp_path/"cas"/tile["sha256"]
    assert path.read_bytes()==raw and tile["sha256"]==hashlib.sha256(raw).hexdigest()
    assert path.stat().st_ino==(tmp_path/"raw"/cb.raw_key(items[0])).stat().st_ino
    monkeypatch.setattr(cb,"records",parser)
    records=list(reg.iter_records(path,tile))
    assert records[0]["text"]==code and records[0]["license"]=="MIT"
    assert records[0]["source_sha256"]==tile["sha256"]
    import tokenizer
    tok=tokenizer.BPETokenizer.train_texts([code]*20,vocab_size=512)
    assert tok.decode(tok.encode(records[0]["text"]))==code
    # Old immutable tiles still decode unchanged; only the old writer is removed.
    old=tmp_path/"old.gz"
    old.write_bytes(gzip.compress((json.dumps({"text":"old retained text"})+"\n").encode()))
    old_digest,old_size=reg.hash_file(old)
    legacy={"url":"tns://prepared/"+old_digest,"sha256":old_digest,"size_bytes":old_size,"format":"jsonl.gz"}
    assert list(reg.iter_records(old,reg.validate_tile(legacy)))==[{"text":"old retained text"}]
    with pytest.raises(ValueError,match="Old acquisition plan"):
        cb.validate_spec({**spec,"text_mode":"verbatim-v1"})
    plain=tmp_path/"code.txt";plain.write_bytes(code.encode())
    assert next(cb.records(plain,{"url":root+"/code.txt"}))["text"]==code


def test_reuse_verified_raw_from_older_job_without_origin_request(tmp_path,monkeypatch):
    origin,spec,raw=make_origin(monkeypatch)
    items=cb.decode_list(origin.objects[spec["manifest_url"]],spec)
    old=tmp_path/"jobs"/"corpus-0000000000000000"/"raw";old.mkdir(parents=True)
    file=old/cb.raw_key(items[0]);file.write_bytes(raw)
    new=tmp_path/"jobs"/"corpus-1111111111111111"/"part-000"
    report=cb.build(spec,new,tmp_path/"cas",items=items,fetcher_factory=factory(origin))
    assert report["complete"] and not origin.calls
    assert (tmp_path/"cas"/report["tiles"][0]["sha256"]).read_bytes()==raw


def test_original_descriptor_accepts_large_files_without_tile_ceiling():
    digest="a"*64
    tile={"url":"tns://prepared/"+digest,"sha256":digest,"size_bytes":100_000_000_000,
          "format":reg.ORIGINAL_FORMAT,"origin_url":"https://example.org/corpus.jsonl.zst"}
    assert reg.validate_tile(tile)==tile
    from tensornets.network import swarm
    assert not swarm.shareable_tile(tile) # HTTP fallback, not an acquisition cap.
    with pytest.raises(ValueError):
        reg.validate_tile({**tile,"format":"jsonl.gz"})


@pytest.mark.parametrize("url,filename,min_size",[
    (cb.CODE_LIST,"common-pile-code.urls.txt",80_000_000_000),
    (cb.FULL_CODE_LIST,"common-pile-code-full.urls.txt",1_000_000_000_000),
    (cb.DEV_LIST,"common-pile-dev.urls.txt",50_000_000_000),
])
def test_new_references_are_pinned_and_scoped(url,filename,min_size):
    listing=Path(__file__).resolve().parents[1]/"samples"/filename
    spec=cb.validate_spec({"manifest_url":url})
    items=cb.decode_list(listing.read_bytes(),spec)
    assert sum(i["size_bytes"] for i in items)>min_size
    assert all(i["sha256"] and i["size_bytes"] for i in items)
    assert [i["size_bytes"] for i in items]==sorted(i["size_bytes"] for i in items)
    assert set(spec["download_hosts"])==set(cb.DEFAULT_DOWNLOAD_HOSTS)
    assert all(__import__("re").search(r"/resolve/[a-f0-9]{40}/",i["url"]) for i in items)
    assert all(url.startswith("https://modelscope.cn/") for url in [i["url"] for i in items])
