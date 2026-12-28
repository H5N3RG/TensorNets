"""The production prepare/activate/train path, with bounded Parquet ranges."""
import hashlib
import io
import json
import os
import time
import urllib.request
from types import SimpleNamespace

import numpy as np
import pytest

import config
import corpus_builder as cb
import data_providers as dp
import hf_corpus as hf
import tokenizer

SOURCES=[
    {"repo_id":"HuggingFaceFW/fineweb-2","config":"deu_Latn","weight":0.7},
    {"repo_id":"wikimedia/wikipedia","config":"20231101.de","weight":0.1},
    {"repo_id":"HuggingFaceTB/smollm-corpus","config":"fineweb-edu-dedup","weight":0.2},
]


class Response:
    def __init__(self,status,headers,data=b""):
        self.status_code=status;self.headers=headers;self.data=data
    def close(self):pass
    def iter_content(self,n):
        for i in range(0,len(self.data),n):yield self.data[i:i+n]


def test_range_exact_cap_retry_and_cached_resume(tmp_path):
    class Session:
        calls=0
        def get(self,url,headers,**kw):
            self.calls+=1
            if self.calls==1:return Response(429,{"Retry-After":"1"})
            return Response(206,{"Content-Range":"bytes 1-3/10"},b"123")
    item={"url":"https://huggingface.co/datasets/a/b/resolve/abc/file.parquet","size_bytes":10,"sha256":"a"*64}
    session=Session();sleeps=[]
    with hf.RangeReader(item,3,session=session,cache_dir=tmp_path,sleep=sleeps.append) as r:
        r.seek(1);assert r.read(3)==b"123"
        assert r.received==3 and len(sleeps)==1 and sleeps[0]>=1
        with pytest.raises(hf.DownloadLimit):r.read(1)
    with hf.RangeReader(item,0,session=session,cache_dir=tmp_path) as r:
        r.seek(1);assert r.read(3)==b"123" and r.received==0
    assert session.calls==2
    assert not hf.RangeReader.allowed("https://127.0.0.1/secret")
    assert not hf.RangeReader.allowed("https://huggingface.co.evil.example/file")
    assert hf.RangeReader.allowed("https://cas-bridge.xethub.hf.co/file?Signature=example")


def test_prepare_mix_and_repeat_without_origins(tmp_path,monkeypatch):
    """Real REST leases, real Parquet decoder, authenticated peer HTTP,
    real BPE + CPU checkpoint, same hashes after origin access is forbidden.
    Optional live mode uses the three actual public Hub sources.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq
    import requests
    import core, server, server_state, server_corpus, server_training, server_agent, prepared_peer, corpus_worker, node
    live=os.environ.get("TNS_LIVE_HF_PILOT")=="1"
    budget=int(os.environ.get("TNS_HF_TOKEN_BUDGET","8001")) if live else 8001
    metadata={};files={};requests_seen=[]
    for i,src in enumerate(SOURCES):
        if live:continue
        output=io.BytesIO()
        rows=[f"Quelle {i} Dokument {j}. " + ("Saubere vielfältige Texte über Naturwissenschaft, Bildung und Geschichte. "*15)
              for j in range(6000)]
        pq.write_table(pa.table({"text":rows,"id":[str(j) for j in range(len(rows))]}),output,row_group_size=256)
        raw=output.getvalue()
        commit=str(i+1)*40
        name="data/part.parquet"
        url=f"{hf.HF}/datasets/{src['repo_id']}/resolve/{commit}/{name}"
        files[url]=raw
        metadata[f"{hf.HF}/api/datasets/{src['repo_id']}/revision/main?blobs=true"]={
            "sha":commit,"private":False,"gated":False,"cardData":{"license":"odc-by" if i!=1 else ["cc-by-sa-3.0","gfdl"],
              "language":["en" if i==2 else "de"],"configs":[{"config_name":src["config"],"data_files":[{"split":"train","path":"data/*.parquet"}]}]},
            "siblings":[{"rfilename":name,"size":len(raw),"lfs":{"sha256":hashlib.sha256(raw).hexdigest()}}]}
    class Metadata:
        def index(self,url):
            requests_seen.append(url)
            if live:
                # The cloud test runs behind its supervised HTTPS proxy;
                # use real metadata over that proxy, not a local DNS lookup.
                return urllib.request.urlopen(url,timeout=30).read()
            return json.dumps(metadata[url]).encode()
    class Session:
        def get(self,url,headers,**kw):
            requests_seen.append(url)
            a,b=map(int,headers["Range"].split("=")[1].split("-"))
            raw=files[url]
            return Response(206,{"Content-Range":f"bytes {a}-{b}/{len(raw)}"},raw[a:b+1])
        def close(self):pass
    if not live:monkeypatch.setattr(requests,"Session",Session)
    coord=tmp_path/"coord";coord.mkdir()
    run=coord/"run";run.mkdir();state=coord/".tensornets";state.mkdir()
    for attr,path in {"ROOT":coord,"STATE":state,"CONFIG":state/"config.json","CONFIG_V1_BAK":state/"config.json.v1.bak","PRESETS_DIR":state/"presets"}.items():
        monkeypatch.setattr(config,attr,path)
    cfg=config.defaults();t=cfg["training"]
    t["model"].update(d_model=32,n_layers=1,n_heads=2,ctx_len=16,vocab_size=512)
    t["tokenizer"].update(type="bpe",vocab_size=512)
    t["experts"]=[{"name":"expert0","width":32},{"name":"expert1","width":32}]
    t["hyperparameters"]["batch_size"].update(trunk=2,expert=2)
    t["data_provider"]="huggingface"
    t["hf_dataset"]={"mode":"prepared","sources":SOURCES,"token_budget":budget,"val_ratio":0.05}
    cfg["workers"]={n:{"enabled":True,"slot":0} for n in ("HAL","Mintference")}
    cfg["roles"]["coordinator"]=True
    cfg["training"]=config.validate_training(t);config.save(cfg)
    for attr,val in {"ROOT":coord,"RUN":run,"settings":cfg,"active":{},"jobs":{},"nodes":{},"active_run_id":None,"merge_running":False}.items():
        monkeypatch.setattr(server_state,attr,val)
    monkeypatch.setattr(server_corpus,"_active",{})
    monkeypatch.setattr(server_corpus,"_peers",{})
    real_plan=server_corpus.discover_plan
    monkeypatch.setattr(server_corpus,"discover_plan",lambda spec,**kw:real_plan(spec,fetcher_factory=lambda hosts:Metadata(),**kw))
    hdr={"X-Token":server_state.TOKEN}
    def call(path,body=None):
        with server.app.test_client() as c:
            r=c.get(path,headers=hdr) if body is None else c.post(path,json=body,headers=hdr)
            assert r.status_code==200,r.data
            return r.data
    peer=prepared_peer.Peer("http://127.0.0.1:8700",tmp_path/"HAL"/".tensornets")
    mint_peer=prepared_peer.Peer("http://127.0.0.1:8700",tmp_path/"Mintference"/".tensornets")
    try:
        # Merely naming the Hub source is no longer training readiness.
        assert not server_training.corpus_ready()
        start=json.loads(call("/api/data/builder",{"action":"prepare","worker":"HAL","target_bytes":max(4_000_000,budget*8),"max_download_bytes":512*1024**2}))
        jid=start["id"]
        deadline=time.monotonic()+300
        while time.monotonic()<deadline:
            poll=json.loads(call("/api/poll",{"name":"HAL","protocol":5,"device":"cpu","corpus_protocol":2,"corpus_peer":peer.advertise()}))
            if poll.get("corpus_job"):
                corpus_worker.run(poll["corpus_job"],peer,call,fetcher_factory=lambda hosts:Metadata())
            status=json.loads(call("/api/data/builder?id="+jid))
            if status["status"]!="running":break
            time.sleep(.03)
        assert status["status"]=="complete",status
        report=server_corpus.result(jid)
        assert len(report["prepared_mix"])==3 and [s["weight"] for s in report["prepared_mix"]]==[0.7,0.1,0.2]
        assert report["downloaded_bytes"]<=512*1024**2
        assert not server_corpus.cache_dir().exists()
        assert all(not x["publisher_verified"] and x["verification"]=="revision-pinned-range" for x in report["origins"])
        print("LIVE" if live else "FIXTURE","build bytes",report["clean_bytes"],"range bytes",report["downloaded_bytes"],"tiles",report["tiles"],flush=True)
        call("/api/data/builder",{"action":"activate","id":jid,"token_budget":budget})
        assert server_training.corpus_ready()
        call("/api/poll",{"name":"Mintference","protocol":5,"device":"cpu","corpus_protocol":2,"corpus_peer":mint_peer.advertise()})
        assert server_agent._agent_tool_training_preflight({})["ready"]
        # Deny any subsequent native HF stream, metadata or range request.
        def forbidden(*args,**kwargs):raise AssertionError("Training tried to access data origin")
        monkeypatch.setattr(hf.RangeReader,"_request_range",forbidden)
        monkeypatch.setattr(dp.HFManifestStreamer,"_iter_source_datasets",forbidden)
        monkeypatch.setattr(dp.HFManifestStreamer,"_iter_source_http",forbidden)
        monkeypatch.setattr(hf,"discover",forbidden)
        monkeypatch.setattr(node,"a",SimpleNamespace(name="Mintference",server="http://local",precision="fp32"))
        monkeypatch.setattr(node,"dev","cpu")
        monkeypatch.setattr(node,"_swarm_cache",None)
        monkeypatch.setattr(node,"_swarm_key",None)
        monkeypatch.setenv("TN_TOKEN",server_state.TOKEN)
        class PreparedOpener:
            def open(self,req,timeout=60):
                from urllib.parse import urlsplit
                p=urlsplit(req.full_url).path
                return io.BytesIO(call(p))
        monkeypatch.setattr(node,"opener",PreparedOpener())
        def train_call(path,body=None):
            with server.app.test_client() as c:
                r=c.get(path,headers=hdr) if body is None else c.post(path,data=json.dumps(body).encode() if isinstance(body,dict) else body,headers=hdr)
                assert r.status_code==200,r.data
                return r.data
        monkeypatch.setattr(node,"call",train_call)
        results=[]
        for i in range(3):
            name="Mintference" if i<2 else "HAL"
            worker=tmp_path/name
            selected_peer=mint_peer if i<2 else peer
            monkeypatch.setattr(node,"a",SimpleNamespace(name=name,server="http://local",precision="fp32"))
            monkeypatch.setattr(node,"_prepared_peer",selected_peer)
            monkeypatch.setattr(config,"ROOT",coord)
            # Some workers may have finished between runs; a new poll refreshes its status.
            call("/api/poll",{"name":name,"protocol":5,"device":"cpu","corpus_protocol":2,"corpus_peer":selected_peer.advertise()})
            result,code=server_training.enqueue_training_job({"type":"trunk","node":name,"steps":2,"new_run":True})
            assert code==200,result
            rid=result["run_id"]
            job=json.loads(call("/api/poll",{"name":name,"device":"cpu","protocol":5,"corpus_protocol":2,"corpus_peer":selected_peer.advertise()}))["job"]
            assert job["dataset_manifest"]["mode"]=="prepared"
            monkeypatch.setattr(config,"ROOT",worker)
            if i==2:
                # The third run's worker has no token cache. It must get
                # token artifacts from the first worker, not re-tokenize.
                with monkeypatch.context() as m:
                    m.setattr(dp.HFManifestStreamer,"_iter_source_bulk",forbidden)
                    node.run(job)
            else:node.run(job)
            assert (run/rid/"trunk.pt").is_file()
            core.verify_checkpoint_arch(core.inspect_checkpoint_file(run/rid/"trunk.pt")[0],server_state.settings["training"])
            ledgers=sorted((worker/"run"/rid/"dataset_provenance").glob("*.complete.json"))
            hashes=[json.loads(p.read_text()) for p in ledgers]
            assert len(hashes)==2
            assert sum(r["train_tokens"]+r["val_tokens"] for r in hashes)==budget
            source_counts={str(s):sum(r["source_tokens"].get(str(s),0) for r in hashes) for s in range(3)}
            assert source_counts==({"0":5600,"1":800,"2":1601} if budget==8001 else {"0":5600000,"1":800000,"2":1600000})
            split_docs={"train":set(),"val":set()}
            for ledger in sorted((worker/"run"/rid/"dataset_provenance").glob("*.provenance.jsonl")):
                for line in ledger.read_text().splitlines():
                    row=json.loads(line);digest=row["text_sha256"]
                    assert digest not in split_docs["train"] and digest not in split_docs["val"]
                    split_docs[row["split"]].add(digest)
            assert split_docs["train"] and split_docs["val"]
            results.append([(r["train_sha256"],r["val_sha256"]) for r in hashes])
            # Node normally sends job completion from its poll loop. Release
            # the previous simulated worker job before launching the next run.
            server_state.active.pop(name,None)
        assert results[0]==results[1]==results[2]
        print("exact token mix",source_counts,"hashes identical across independent worker caches",results[0]==results[1]==results[2],flush=True)
    finally:
        peer.close()
        mint_peer.close()
