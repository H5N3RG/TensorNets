from contextlib import contextmanager
import io
import json
from unittest.mock import patch

import pytest

import agent_tns
import corpus_builder
import server_corpus
import server_sources as sources
import web_research as web


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    import server_state,config
    monkeypatch.setattr(server_state,"ROOT",tmp_path)
    monkeypatch.setattr(server_state,"settings",config.defaults())
    return tmp_path


def test_registry_snapshot_and_revision(isolated):
    original=sources.inventory()["sources"]
    assert len(original)==11
    a=sources.save({"id":"test","name":"Test","manifest_url":"https://example.org/manifest.txt"})
    spec=sources.snapshot("test",{"target_bytes":2048},a["revision"])
    with pytest.raises(ValueError,match="changed"):
        sources.save({"id":"test","manifest_url":"https://example.org/new.txt"})
    b=sources.save({"id":"test","manifest_url":"https://example.org/new.txt"},a["revision"])
    assert spec["manifest_url"].endswith("manifest.txt")
    with pytest.raises(ValueError,match="changed"):
        sources.snapshot("test",{},a["revision"])
    with pytest.raises(ValueError,match="changed"):
        sources.delete("test",a["revision"])
    assert sources.delete("test",b["revision"])["datasets_retained"]
    assert not any(x["id"]=="test" for x in sources.inventory()["sources"])
    sources.delete(original[0]["id"],original[0]["revision"])
    assert len(sources.inventory()["sources"])==10
    assert (isolated/".tensornets/sources.json").is_file()
    with pytest.raises(ValueError):sources.save({"id":"bad","manifest_url":"http://localhost:8700/private"})
    with pytest.raises(ValueError):sources.save({"id":"bad","manifest_url":"https://example.org/?token=secret"})
    with pytest.raises(ValueError):sources.snapshot("code",{"manifest_url":"https://example.org/x.txt"})


class Reply(io.BytesIO):
    def __init__(self,body,status=200,headers=None):
        super().__init__(body);self.status=status;self.headers=headers or {}
    def getheader(self,k,d=None):return self.headers.get(k,d)


def test_source_check_and_direct_plan(isolated,monkeypatch):
    url="https://example.org/corpus.jsonl.gz"
    calls=[]
    @contextmanager
    def response(target,**kw):
        calls.append((target,kw))
        if target.endswith("index.txt"):
            yield target,Reply((url+" "+("a"*64)+" 2000000\n").encode())
        else:
            assert kw.get("headers")=={"Range":"bytes=0-0"}
            yield target,Reply(b"x",206,{"Content-Range":"bytes 0-0/2000000"})
    monkeypatch.setattr(web,"public_response",response)
    sources.save({"id":"index","manifest_url":"https://example.org/index.txt"})
    result=sources.check("index")
    assert result["checksummed_files"]==1 and result["declared_bytes"]==2000000
    sources.save({"id":"direct","manifest_url":url,"direct_file":True})
    assert sources.check("direct")["files"]==1
    spec=corpus_builder.validate_spec(sources.snapshot("direct",{}))
    sha,tasks=server_corpus.discover_plan(spec,fetcher_factory=lambda _:pytest.fail("No index fetch for a direct file"))
    assert tasks[0]["items"][0]["url"]==url and len(sha)==64
    with pytest.raises(ValueError):
        sources.save({"id":"bad","manifest_url":"https://example.org/index.html","direct_file":True})
    assert len(calls)==3


def test_public_read_and_keyless(monkeypatch):
    @contextmanager
    def response(url,**kw):
        yield url,Reply(b'<html><script>NO</script><h1>Data</h1><a href="/set.jsonl.gz">Download</a><a href="http://localhost">Bad</a></html>',headers={"Content-Type":"text/html"})
    monkeypatch.setattr(web,"public_response",response)
    result=web.read("https://example.org")
    assert "Data" in result["text"] and "NO" not in result["text"]
    assert result["links"]==["https://example.org/set.jsonl.gz"]
    monkeypatch.setattr(web,"_firecrawl",lambda action,payload:{"web":[{"url":"https://example.org/data","title":"Dataset","description":"Corpus"}]})
    assert web.search("open corpus", "firecrawl",1)["results"][0]["title"]=="Dataset"
    assert agent_tns.classify_tns_command("tns web search 'open corpora'")["mode"]=="write"
    assert agent_tns.classify_tns_command("tns sources check code")["mode"]=="write"
    assert agent_tns.classify_tns_command("tns sources list")["mode"]=="read"
    for cmd in ("tns web search x --limit 0","tns web read https://example.org --provider bad",
                "tns sources delete code"):
        assert not agent_tns.classify_tns_command(cmd)["valid"]


def test_connection_rejects_nonpublic(monkeypatch):
    import socket
    monkeypatch.setattr(socket,"getaddrinfo",lambda *a,**kw:[(socket.AF_INET,socket.SOCK_STREAM,6,"",("127.0.0.1",443))])
    with pytest.raises(ValueError,match="Non-public"):
        web.PublicConnection("example.org",443,timeout=1).connect()


def test_api_and_agent_same_sources(isolated,monkeypatch):
    import server,server_state,server_agent
    client=server.app.test_client();headers={"X-Token":server_state.TOKEN}
    assert client.get("/api/data/sources").status_code==403
    row=server_agent._agent_tool_tns({"command":"tns sources set sample https://example.org/small.txt --direct"})
    assert row["id"]=="sample"
    inventory=client.get("/api/data/sources",headers=headers).get_json()
    assert any(x["id"]=="sample" and x["direct_file"] for x in inventory["sources"])
    calls=[]
    monkeypatch.setattr(server_corpus,"start",lambda spec:calls.append(spec) or {"id":"test"})
    result=server_agent._agent_tool_tns({"command":"tns corpus build --source sample --target-gb 0.001"})
    assert result["id"]=="test" and calls[0]["direct_file"] and calls[0]["target_bytes"]==1000000
    monkeypatch.setattr(web,"search",lambda q,p,l:{"query":q,"provider":p,"limit":l})
    assert server_agent._agent_tool_tns({"command":"tns web search 'open data' --provider firecrawl --limit 2"})["query"]=="open data"
    r=client.post("/api/data/sources",headers=headers,json={"action":"delete","id":"sample","revision":row["revision"]})
    assert r.status_code==200
    assert not any(x["id"]=="sample" for x in server_agent._agent_tool_tns({"command":"tns sources list"})["sources"])
