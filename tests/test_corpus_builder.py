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
import dataset_registry as reg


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


def make_origin(rows=2000):
    root="https://catalog.example.org"
    content=[]
    for i in range(rows):
        content.append({"text":f"Dokument Nummer {i}. "+("Dies ist ein sauberer deutscher Trainingstext über Wissenschaft und Geschichte. "*15),
                        "language":"de","license":"cc0","id":str(i)})
    content += content[:15]
    raw=gzip.compress("".join(json.dumps(x)+"\n" for x in content).encode())
    item={"download":{"href":"/data.jsonl.gz","sha":hashlib.sha256(raw).hexdigest(),"size":len(raw)},"lang":"de","lic":"cc0"}
    origin=Origin({root+"/index.json":json.dumps({"data":{"records":[item],"next":"/next.json"}}).encode(),
                   root+"/next.json":json.dumps({"data":{"records":[]}}).encode(),
                   root+"/data.jsonl.gz":raw})
    src={"kind":"json","index_url":root+"/index.json","items_path":"/data/records","next_path":"/data/next",
         "fields":{"url":"/download/href","size_bytes":"/download/size","sha256":"/download/sha","language":"lang","license":"lic"},
         "defaults":{"format":"jsonl.gz"}}
    return origin,src,raw


def factory(origin):
    return lambda hosts: cb.Fetcher(hosts,opener=origin,resolver=lambda *a,**k:[(socket.AF_INET,socket.SOCK_STREAM,6,"",("93.184.216.34",443))],sleep=lambda *_:None)


def test_generic_json_index_resume_clean_and_verified_tiles(tmp_path):
    origin,src,raw=make_origin()
    origin.interrupt=True
    spec={"target_bytes":2_000_000,"tile_bytes":1024*1024,"language":"de","sources":[src]}
    report=cb.build(spec,tmp_path/"corpus-test",tmp_path/"cas",fetcher_factory=factory(origin))
    assert report["complete"] and report["clean_bytes"]>=2_000_000 and report["tiles"]>=2
    assert any(rng for _,rng in origin.calls)
    assert report["origins"][0]["publisher_verified"]
    ids=set();measured=0
    for tile in report["source"]["tiles"]:
        assert tile["url"]=="tns://prepared/"+tile["sha256"]
        path=reg.fetch_tile(tile,tmp_path/"cas")
        assert reg._verify_file(path,tile)
        for row,text in reg.iter_tile_records(path,tile,"text"):
            assert row["document_id"] not in ids
            ids.add(row["document_id"])
            measured+=len(text.encode())
            assert row["source_sha256"]==hashlib.sha256(raw).hexdigest()
    assert measured==report["clean_bytes"]
    assert reg.validate_source(report["source"])["provider"]=="bulk"
    with pytest.raises(ValueError):
        reg.validate_tile({**report["source"]["tiles"][0],"url":"tns://prepared/other"})


def test_catalog_pagination_license_and_private_host_refused(tmp_path):
    origin,src,_=make_origin(3)
    spec=cb.validate_spec({"target_bytes":1024,"sources":[src]})
    items=list(cb.discover_catalog(spec["sources"][0],factory(origin)({"catalog.example.org"})))
    assert len(items)==1 and len(origin.calls)==2
    f=cb.Fetcher({"catalog.example.org"},resolver=lambda *a,**k:[(socket.AF_INET,socket.SOCK_STREAM,6,"",("127.0.0.1",443))])
    with pytest.raises(ValueError,match="Non-public"):
        f.check("https://catalog.example.org/index.json")
    with pytest.raises(ValueError,match="Undeclared"):
        f.check("https://other.example.org/text.txt")


def test_wikimedia_v2_discovers_completed_snapshot_and_strips_wikitext(tmp_path):
    root=cb.WIKI_ROOT+"dewiki/"
    date=root+"2026-12-01/xml/bzip2/"
    xml=b"""<mediawiki xmlns="http://www.mediawiki.org/xml/export-0.11/"><siteinfo><base>https://de.wikipedia.org/wiki/Wikipedia:Hauptseite</base></siteinfo>
    <page><title>Test</title><ns>0</ns><id>1</id><revision><id>42</id><text>{{Infobox}}Ein [[Wort|Begriff]] im Text. &lt;ref&gt;Quelle&lt;/ref&gt; Mehr Kontext.</text></revision></page>
    <page><title>Talk</title><ns>1</ns><id>2</id><revision><text>do not train</text></revision></page>
    </mediawiki>"""
    data=bz2.compress(xml);name="dewiki-2026-12-01-p1p2.xml.bz2"
    sha=hashlib.sha256(data).hexdigest()
    origin=Origin({root:b'<a href="2026-12-01/">date</a>',
                   date+"SHA256SUMS":(sha+"  "+name+"\n").encode(),
                   date:('<a href="'+name+'">'+name+'</a> 01-Dec-2026 13:15 '+str(len(data))+'\n').encode(),
                   date+name:data})
    f=factory(origin)({"dumps.wikimedia.org"})
    items=list(cb.discover_wikimedia({"wiki":"dewiki","date":"latest","language":"de"},f))
    assert items[0]["size_bytes"]==len(data) and items[0]["sha256"]==sha
    path,_=cb.download(items[0],tmp_path,f)
    out=list(cb.records(path,items[0]))
    assert len(out)==1 and "Begriff" in out[0]["text"] and "Infobox" not in out[0]["text"] and "Quelle" not in out[0]["text"]
    assert out[0]["source_url"]=="https://de.wikipedia.org/w/index.php?oldid=42"


@pytest.mark.parametrize("open_source",[False,True,"german"])
def test_api_builder_activation_and_prepared_tile_execution(tmp_path,monkeypatch,open_source):
    import time
    import os
    import config
    import core
    import server
    import server_state
    import server_corpus
    import server_training
    import data_providers
    import tokenizer
    import node
    coord=tmp_path/"coord";coord.mkdir()
    run=coord/"run";run.mkdir()
    state=coord/".tensornets";state.mkdir()
    for attr,path in {"ROOT":coord,"STATE":state,"CONFIG":state/"config.json","CONFIG_V1_BAK":state/"config.json.v1.bak","PRESETS_DIR":state/"presets"}.items():
        monkeypatch.setattr(config,attr,path)
    cfg=config.defaults();cfg["training"]["model"].update(d_model=32,n_layers=1,n_heads=2,ctx_len=16,vocab_size=512)
    cfg["training"]["tokenizer"].update(type="bpe",vocab_size=512)
    cfg["training"]["experts"]=[{"name":"expert0","width":32},{"name":"expert1","width":32}]
    cfg["training"]["hyperparameters"]["batch_size"].update(trunk=2,expert=2)
    cfg["workers"]={"worker":{"enabled":True,"slot":0}}
    cfg["roles"]["coordinator"]=True
    cfg["training"]=config.validate_training(cfg["training"])
    config.save(cfg)
    monkeypatch.setattr(server_state,"ROOT",coord)
    monkeypatch.setattr(server_state,"RUN",run)
    monkeypatch.setattr(server_state,"settings",cfg)
    monkeypatch.setattr(server_state,"active",{})
    monkeypatch.setattr(server_state,"jobs",{})
    monkeypatch.setattr(server_state,"nodes",{"worker":{"seen":time.time(),"protocol":5 if open_source else 3,"device":"cpu"}})
    monkeypatch.setattr(server_state,"active_run_id",None)
    monkeypatch.setattr(server_state,"merge_running",False)
    origin,src,_=make_origin()
    if open_source=="german":
        import german_commons as gc
        import pyarrow as pa, pyarrow.parquet as pq, urllib.error
        from io import BytesIO
        rawpath="subset=Legal/source=Deutsches Bundesrecht/part-0001.parquet"
        stream=BytesIO()
        rows=[f"Dokument {i}. "+"Dies ist ein deutscher wissenschaftlicher Text über viele Themen. "*20 for i in range(2600)]
        pq.write_table(pa.table({"id":[str(i) for i in range(len(rows))],
                    "source":["Deutsches Bundesrecht"]*len(rows),"subset":["Legal"]*len(rows),
                    "text":rows,"license":[["https://spdx.org/licenses/CC0-1.0"]]*len(rows)}),stream)
        raw=stream.getvalue()
        if os.environ.get("TNS_GC_LIVE_FILE"):
            raw=Path(os.environ["TNS_GC_LIVE_FILE"]).read_bytes()
            expected=next(gc.files({"domain":"legal"}))
            assert hashlib.sha256(raw).hexdigest()==expected["sha256"]
        monkeypatch.setattr(gc,"_inventory",lambda:({"path":rawpath,"bytes":len(raw),"sha256":hashlib.sha256(raw).hexdigest(),"domain":"legal","source":"Deutsches Bundesrecht"},))
        item=next(gc.files({"domain":"legal"}))
        class RateOnce(Origin):
            limited=True
            def open(self,req,timeout=60):
                if self.limited:
                    self.limited=False
                    raise urllib.error.HTTPError(req.full_url,429,"Too Many Requests",{"Retry-After":"600"},None)
                return super().open(req,timeout)
        origin=RateOnce({item["url"]:raw})
        src={"kind":"german-commons","domain":"legal"}
    elif open_source:
        import open_catalog
        root="https://catalog.example.org"
        raw=origin.objects[root+"/data.jsonl.gz"]
        desc={"@context":{},"name":"Fixture","inLanguage":"de","license":"cc0","distribution":[{"@type":"cr:FileObject","@id":"data","contentUrl":root+"/data.jsonl.gz","sha256":hashlib.sha256(raw).hexdigest(),"contentSize":len(raw)}]}
        url=root+"/croissant.json";origin.objects[url]=json.dumps(desc).encode()
        f=open_catalog.preview(url,fetcher=factory(origin)({"catalog.example.org"}))["files"][0]
        src={"kind":"open","index_url":url,"selection":{"data":f["pin"]},"download_hosts":["catalog.example.org"]}
    import prepared_peer, corpus_worker
    real_plan=server_corpus.discover_plan
    monkeypatch.setattr(server_corpus,"discover_plan",lambda spec,**kw:real_plan(spec,fetcher_factory=factory(origin),**kw))
    monkeypatch.setattr(server_corpus,"_peers",{})
    peer=prepared_peer.Peer("http://127.0.0.1:8700",tmp_path/"builder-worker"/".tensornets")
    client=server.app.test_client();headers={"X-Token":server_state.TOKEN}
    assert client.post("/api/data/builder",json={"action":"start"}).status_code==403
    response=client.post("/api/data/builder",headers=headers,json={"action":"start","spec":{"target_bytes":2_000_000,"tile_bytes":1024*1024,"language":"de","sources":[src],**({"preserve_mix":True,"max_download_bytes":8*1024**2 if open_source=="german" else 1024**2} if open_source else {})}})
    assert response.status_code==200,response.data
    jid=response.json["id"]
    deadline=time.monotonic()+15
    def call_worker(p,body=None):
        with server.app.test_client() as c:
            response=c.post(p,json=body,headers=headers)
            assert response.status_code==200,response.data
            return response.data
    while time.monotonic()<deadline:
        if open_source=="german":
            assert json.loads(call_worker("/api/poll",{"name":"worker","protocol":5,"device":"cpu","corpus_protocol":3,"corpus_peer":peer.advertise()})).get("corpus_job") is None
        poll=json.loads(call_worker("/api/poll",{"name":"worker","protocol":5 if open_source else 3,"device":"cpu","corpus_protocol":4 if open_source=="german" else 3 if open_source else 1,"corpus_peer":peer.advertise()}))
        if poll.get("corpus_job"):
            if open_source=="german" and origin.limited:
                with pytest.raises(cb.SourceDeferred):
                    corpus_worker.run(poll["corpus_job"],peer,call_worker,fetcher_factory=factory(origin))
                paused=client.get("/api/data/builder?id="+jid,headers=headers).json
                assert paused["status"]=="running" and paused["phase"]=="retry_wait"
                assert paused["tasks"][0]["http_status"]==429 and paused["tasks"][0]["retry_at"]>=time.time()+590
                assert client.post("/api/poll",json={"name":"worker","protocol":5,"device":"cpu","corpus_protocol":4,"corpus_peer":peer.advertise()},headers=headers).json.get("corpus_job") is None
                # Cancel/resume may not bypass the publisher minimum wait.
                old_retry=paused["tasks"][0]["retry_at"]
                assert client.post("/api/data/builder",headers=headers,json={"action":"cancel","id":jid}).status_code==200
                assert client.post("/api/data/builder",headers=headers,json={"action":"resume","id":jid}).status_code==200
                resumed=client.get("/api/data/builder?id="+jid,headers=headers).json
                assert resumed["tasks"][0]["retry_at"]==old_retry and resumed["origin_retry_at"]==old_retry
                assert client.post("/api/poll",json={"name":"worker","protocol":5,"device":"cpu","corpus_protocol":4,"corpus_peer":peer.advertise()},headers=headers).json.get("corpus_job") is None
                # Simulate passage of time without sleeping real minutes.
                with server_corpus._lock:
                    job=server_corpus._active[jid]
                    job["state"]["origin_retry_at"]=time.time()-1
                    job["tasks"][0]["retry_at"]=time.time()-1
            else:
                corpus_worker.run(poll["corpus_job"],peer,call_worker,fetcher_factory=factory(origin))
        state_now=client.get("/api/data/builder?id="+jid,headers=headers).json
        if state_now["status"]!="running":break
        time.sleep(.05)
    assert state_now["status"]=="complete",state_now
    assert not server_corpus.cache_dir().exists()
    assert len(list(peer.cache.iterdir()))>=2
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
    if open_source:
        with monkeypatch.context() as m:
            m.setattr(server_corpus,"start",lambda spec:spec)
            rep=server_corpus.prepare_configured(target_bytes=2_000_000,max_download_bytes=1024**2)
            if open_source=="german":assert rep["sources"][0]["kind"]=="german-commons" and rep["sources"][0]["revision"]==gc.REVISION
            else:assert rep["sources"][0]["kind"]=="open" and rep["sources"][0]["selection"]==src["selection"]
    assert training["hf_dataset"]["val_ratio"]==0.1 and training["hf_dataset"]["seed"]==27
    token=tokenizer.ByteTokenizer()
    manifest=data_providers.build_dataset_manifest(training,token.sha256(),0,2)
    # Start/dispatch creates the canonical run manifest authorizing internal tile requests.
    result,code=server_training.enqueue_training_job({"type":"trunk","node":"worker","steps":2})
    assert code==200,result
    rid=result["run_id"]
    assert (run/rid/"tokenizer.json").is_file()
    assert json.loads((run/rid/"run.json").read_text())["tokenizer_source"]=="prepared-corpus-sample"
    job=client.post("/api/poll",json={"name":"worker","protocol":5 if open_source else 3,"device":"cpu"},headers=headers).json["job"]
    digest=manifest["sources"][0]["tiles"][0]["sha256"]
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
    node.run(job)
    assert all("/prepared/" in p for p in paths)
    peer.close()
    checkpoint=run/rid/"trunk.pt"
    assert checkpoint.is_file()
    core.verify_checkpoint_arch(core.inspect_checkpoint_file(checkpoint)[0],training)
    assert any((worker/".tensornets"/"dataset_cache").iterdir())
    # Prepared provenance contains original publisher record ID/hash.
    ledgers=list((worker/"run"/rid/"dataset_provenance").glob("*.provenance.jsonl")) if open_source else list((worker/"run"/rid/"hf_cache").rglob("provenance.jsonl"))
    assert ledgers and "source_sha256" in ledgers[0].read_text()


def test_inline_csv_index_and_exact_duplicate_dedup(tmp_path):
    url="https://catalog.example.org/records.csv"
    a="Eine wissenschaftliche Beobachtung. "*50
    b="Ein technisches Verfahren liefert neue Erkenntnisse. "*50
    data=("text,lang,license\n"+a+",de,cc0\n"+a+",de,cc0\n"+b+",de,cc0\n").encode()
    origin=Origin({url:data})
    src={"kind":"csv","index_url":url,"fields":{"text":"text","language":"lang","license":"license"}}
    r=cb.build({"target_bytes":10240,"tile_bytes":1024*1024,"language":"de","sources":[src]},tmp_path/"job",tmp_path/"cas",fetcher_factory=factory(origin))
    assert not r["complete"]
    assert r["documents"]==2 and r["duplicates"]==1
    assert len(origin.calls)==1
    assert r["origins"][0]["snapshot"]=="observed-index-page"


def test_prepared_swarm_seeds_from_coordinator_cas(tmp_path,monkeypatch):
    pytest.importorskip("libtorrent")
    import server
    import server_state
    import server_swarm
    import swarm
    import config
    rid="run-prepared-swarm"
    run=tmp_path/"run"/rid;run.mkdir(parents=True)
    cas=tmp_path/".tensornets"/"dataset_cache";cas.mkdir(parents=True)
    raw=gzip.compress(b'{"text":"local prepared data"}\n'*100000)
    digest=hashlib.sha256(raw).hexdigest();(cas/digest).write_bytes(raw)
    tile={"url":"tns://prepared/"+digest,"sha256":digest,"size_bytes":len(raw),"format":"jsonl.gz","license":"cc0","language":"de","document_id":"tile"}
    (run/"dataset-manifest.json").write_text(json.dumps({"sources":[{"provider":"bulk","tiles":[tile]}]}))
    cfg=config.defaults();cfg["network"]["private_swarm"]=True;cfg["workers"]={"W":{"enabled":True,"slot":0}}
    monkeypatch.setattr(server_state,"ROOT",tmp_path)
    monkeypatch.setattr(server_state,"RUN",tmp_path/"run")
    monkeypatch.setattr(server_state,"active",{"W":{"run_id":rid,"type":"trunk"}})
    monkeypatch.setattr(server_state,"settings",cfg)
    monkeypatch.setattr(server_state,"active_address",{"bind_host":"127.0.0.1","port":8700})
    c=server.app.test_client();headers={"X-Token":server_state.TOKEN}
    def call(path,body):
        response=c.post(path,data=json.dumps(body),headers=headers)
        assert response.status_code==200,response.data
        return response.data
    server_swarm.reset()
    try:
        try:worker=swarm.WorkerCache("http://127.0.0.1:8700","W",rid,tmp_path,call)
        except OSError:pytest.skip("Environment does not permit BitTorrent listener")
        try:
            def fetch(t,cache):
                # If torrent failed, the registry would need this callback and test fails.
                return reg.fetch_tile(t,cache,prepared_fetch=lambda *_:pytest.fail("Unexpected HTTP fallback"))
            got=worker.bulk(tile,tmp_path/"worker-cache",fetch)
            assert got.read_bytes()==raw
        finally:worker.close()
    finally:server_swarm.reset()


def test_distributed_builder_two_workers_http_and_swarm(tmp_path,monkeypatch):
    """Two genuine cache listeners, concurrent task claims, no central payload."""
    import time
    import urllib.request
    import concurrent.futures
    import config, server, server_state, server_corpus, prepared_peer, corpus_worker, eventlog
    root=tmp_path/"coordinator";root.mkdir()
    cfg=config.defaults();cfg["roles"]["coordinator"]=True
    cfg["workers"]={n:{"enabled":True,"slot":0} for n in ("A","B","old")}
    cfg["network"]["private_swarm"]=True
    for attr,val in {"ROOT":root,"RUN":root/"run","settings":cfg,"active":{},"jobs":{},"nodes":{},"active_run_id":None}.items():
        monkeypatch.setattr(server_state,attr,val)
    monkeypatch.setattr(server_corpus,"_active",{})
    monkeypatch.setattr(server_corpus,"_peers",{})
    (root/"run").mkdir()
    base="https://catalog.example.org"
    def payload(first):
        return gzip.compress("".join(json.dumps({"text":f"Record {i} "+("A clean training sentence about public research and history. "*21),"id":str(i),"language":"de","license":"cc0"})+"\n" for i in range(first,first+4200)).encode())
    raw=[payload(0),payload(700)]
    items=[{"url":f"/part{i}.jsonl.gz","sha256":hashlib.sha256(d).hexdigest(),"size":len(d),"language":"de","license":"cc0"} for i,d in enumerate(raw)]
    origin=Origin({base+"/index.json":json.dumps({"items":items}).encode(),**{base+f"/part{i}.jsonl.gz":d for i,d in enumerate(raw)}})
    real_plan=server_corpus.discover_plan
    monkeypatch.setattr(server_corpus,"discover_plan",lambda spec,**kw:real_plan(spec,fetcher_factory=factory(origin),**kw))
    hdr={"X-Token":server_state.TOKEN}
    def call(path,body=None):
        with server.app.test_client() as c:
            r=c.get(path,headers=hdr) if body is None else c.post(path,json=body,headers=hdr)
            assert r.status_code==200,r.data
            return r.data
    peers={n:prepared_peer.Peer("http://127.0.0.1:8700",tmp_path/n,private_swarm=True) for n in ("A","B")}
    try:
        job=json.loads(call("/api/data/builder",{"action":"start","spec":{"target_bytes":4_000_000,"tile_bytes":1024*1024,
              "language":"de","sources":[{"kind":"json","index_url":base+"/index.json"}]}}))
        jid=job["id"]
        deadline=time.monotonic()+5
        while time.monotonic()<deadline:
            st=json.loads(call("/api/data/builder?id="+jid))
            if st["phase"]!="discover":break
            time.sleep(.02)
        assert st["phase"]=="waiting_workers",st
        assert origin.calls==[(base+"/index.json",None)]
        # Old workers and disabled workers cannot lease tasks.
        assert not json.loads(call("/api/poll",{"name":"old","slot":0,"protocol":3,"device":"cpu"})).get("corpus_job")
        tasks={}
        for n,peer in peers.items():
            reply=json.loads(call("/api/poll",{"name":n,"protocol":3,"corpus_protocol":1,"corpus_peer":peer.advertise()}))
            tasks[n]=reply["corpus_job"]
            assert tasks[n]
        assert tasks["A"]["task_id"]!=tasks["B"]["task_id"]
        assert tasks["A"]["items"][0]["url"]!=tasks["B"]["items"][0]["url"]
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            futures=[pool.submit(corpus_worker.run,tasks[n],peers[n],call,fetcher_factory=factory(origin)) for n in peers]
            reports=[f.result(timeout=30) for f in futures]
        report=server_corpus.result(jid)
        assert report["complete"],report
        assert report["duplicates"]>0
        assert not server_corpus.cache_dir().exists()
        assert len([p for p,_ in origin.calls if p.endswith(".jsonl.gz")])==2
        seen=set();total=0
        for worker_report,peer in zip(reports,peers.values()):
            for tile in worker_report["source"]["tiles"]:
                for _,data in reg.iter_tile_records(peer.cache/tile["sha256"],tile,"text"):
                    assert data not in seen;seen.add(data);total+=len(data.encode())
        assert total==report["clean_bytes"]
        tile=reports[0]["source"]["tiles"][0]
        location=server_corpus.locations(tile)[0]
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(f"http://{location['ip']}:{location['port']}/tile/{tile['sha256']}")
        assert err.value.code==403
        output=io.BytesIO()
        prepared_peer.fetch(tile,output,location)
        assert hashlib.sha256(output.getvalue()).hexdigest()==tile["sha256"]
        # The owner is a real lazy seed. Verify a genuine private torrent,
        # not silent fallback; then close and re-register it on a new port.
        pytest.importorskip("libtorrent")
        events=[];real_emit=eventlog.emit
        def emit(*args,**kw):
            events.append(args[1]);return real_emit(*args,**kw)
        monkeypatch.setattr(eventlog,"emit",emit)
        output=io.BytesIO();directory=tmp_path/"download";directory.mkdir()
        prepared_peer.fetch(tile,output,location,use_swarm=True,directory=directory)
        assert hashlib.sha256(output.getvalue()).hexdigest()==tile["sha256"]
        assert "peer_verified" in events and "prepared_seed_fallback" not in events
        owner=peers["A"];owner.close()
        peers["A"]=prepared_peer.Peer("http://127.0.0.1:8700",owner.root,private_swarm=True)
        call("/api/poll",{"name":"A","protocol":3,"corpus_protocol":1,"corpus_peer":peers["A"].advertise()})
        output=io.BytesIO();prepared_peer.fetch(tile,output,server_corpus.locations(tile)[0])
        assert hashlib.sha256(output.getvalue()).hexdigest()==tile["sha256"]
    finally:
        for peer in peers.values():peer.close()


def test_corpus_lease_cancel_resume_and_expiry(tmp_path,monkeypatch):
    import time
    import server_corpus as sc, server_state, config
    cfg=config.defaults();cfg["roles"]["coordinator"]=True
    monkeypatch.setattr(server_state,"ROOT",tmp_path)
    monkeypatch.setattr(server_state,"settings",cfg)
    monkeypatch.setattr(sc,"_active",{})
    monkeypatch.setattr(sc,"_peers",{})
    origin,src,_=make_origin()
    real=sc.discover_plan
    monkeypatch.setattr(sc,"discover_plan",lambda spec,**kw:real(spec,fetcher_factory=factory(origin),**kw))
    info=sc.start({"target_bytes":2_000_000,"tile_bytes":1024*1024,"sources":[src]})
    jid=info["id"]
    deadline=time.monotonic()+5
    while sc.status(jid)["phase"]=="discover" and time.monotonic()<deadline: time.sleep(.01)
    assert sc.status(jid)["phase"]=="waiting_workers"
    sc.register_peer("A","127.0.0.1",{"port":12000,"key":"1"*64})
    sc.register_peer("B","127.0.0.1",{"port":12001,"key":"2"*64})
    task=sc.poll("A")
    base={"build_id":jid,"task_id":task["task_id"],"name":"A","lease":task["lease"]}
    payload={"action":"claim","documents":[["a"*64,1000]]}
    assert sc.worker_action({**base,**payload})["documents"]==[True]
    assert sc.worker_action({**base,**payload})["documents"]==[True]
    sc.cancel(jid);assert sc.worker_action({**base,**payload})["cancelled"]
    sc.resume(jid)
    assert len(origin.calls)==2 # index and its next page, never rediscovered
    task2=sc.poll("A")
    assert task2["lease"]!=task["lease"]
    sc._active[jid]["tasks"][0]["deadline"]=time.monotonic()-1
    task3=sc.poll("B")
    assert task3["lease"]!=task2["lease"]
    assert sc.worker_action({**base,**payload})["cancelled"]
    assert sc.worker_action({**base,"lease":task3["lease"],"name":"B",**payload})["documents"]==[True]
    sc.cancel(jid)


def test_underfill_quota_is_reassigned_without_rescanning_origins(tmp_path,monkeypatch):
    import time
    import config, server_corpus as sc, server_state, prepared_peer, corpus_worker
    cfg=config.defaults();cfg["roles"]["coordinator"]=True
    monkeypatch.setattr(server_state,"ROOT",tmp_path/"coord")
    monkeypatch.setattr(server_state,"settings",cfg)
    monkeypatch.setattr(sc,"_active",{})
    monkeypatch.setattr(sc,"_peers",{})
    base="https://catalog.example.org"
    def payload(first,n):
        return gzip.compress("".join(json.dumps({"text":f"Record {i} "+("Text with distinctive content for the corpus and provenance. "*24),"language":"de","license":"cc0"})+"\n" for i in range(first,first+n)).encode())
    raw=[payload(0,20),payload(1000,2500)]
    src={"kind":"json","index_url":base+"/index"}
    items=[{"url":f"/part{i}.jsonl.gz","sha256":hashlib.sha256(d).hexdigest(),"size":len(d),"language":"de","license":"cc0"} for i,d in enumerate(raw)]
    origin=Origin({base+"/index":json.dumps({"items":items}).encode(),**{base+f"/part{i}.jsonl.gz":d for i,d in enumerate(raw)}})
    real=sc.discover_plan
    monkeypatch.setattr(sc,"discover_plan",lambda spec,**kw:real(spec,fetcher_factory=factory(origin),**kw))
    peer=prepared_peer.Peer("http://127.0.0.1:8700",tmp_path/"worker")
    try:
        job=sc.start({"target_bytes":2_500_000,"tile_bytes":1024*1024,"sources":[src]})
        jid=job["id"];deadline=time.monotonic()+15
        sc.register_peer("A","127.0.0.1",peer.advertise())
        def call(_,payload):return json.dumps(sc.worker_action(payload,ip="127.0.0.1")).encode()
        while time.monotonic()<deadline:
            task=sc.poll("A")
            if task:corpus_worker.run(task,peer,call,fetcher_factory=factory(origin))
            st=sc.status(jid)
            if st["status"]!="running":break
            time.sleep(.01)
        assert st["status"]=="complete",st
        assert len(st["tasks"])==3
        assert len([p for p,_ in origin.calls if p.endswith(".jsonl.gz")])==2
        assert st["duplicates"]>0
        assert not sc.cache_dir().exists()
    finally:peer.close()
