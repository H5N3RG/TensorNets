"""Portable anonymous catalogue discovery and the existing acquisition contract."""
import gzip
import hashlib
import json
import urllib.error
from pathlib import Path

import pytest

import corpus_builder as cb
import dataset_registry as reg
import open_catalog as oc
from test_corpus_builder import Origin, factory

BASE="https://catalog.example.org"
URL=BASE+"/croissant.json"
FILE=BASE+"/corpus.jsonl.gz"


def fixture():
    raw=gzip.compress("".join(json.dumps({"body":f"Dokument {i}: "+"Ein freier Testtext zu Wissenschaft und Geschichte. "*40,
                                          "language":"de","license":"cc0"})+"\n" for i in range(600)).encode())
    doc={"@context":{"cr":"http://mlcommons.org/croissant/"},"@type":"Dataset","name":"Open corpus",
         "conformsTo":"http://mlcommons.org/croissant/1.1","license":"https://creativecommons.org/publicdomain/zero/1.0/",
         "inLanguage":"de","distribution":[
             {"@type":"cr:FileObject","@id":"text","contentUrl":FILE,"encodingFormat":"application/gzip",
              "contentSize":len(raw),"sha256":hashlib.sha256(raw).hexdigest()},
             {"@type":"cr:FileObject","@id":"private","contentUrl":"http://127.0.0.1/data.txt"},
             {"@type":"cr:FileObject","@id":"rights","contentUrl":BASE+"/other.txt","license":"https://example.com/terms"},
             {"@type":"cr:FileSet","@id":"archive","containedIn":{"@id":"zip"},"encodingFormat":"text/plain"}]}
    origin=Origin({URL:json.dumps(doc).encode(),FILE:raw})
    return origin,doc,raw


def selection(origin):
    report=oc.preview(URL,text_field="body",fetcher=factory(origin)({"catalog.example.org"}))
    assert report["eligible_count"]==1
    f=report["files"][0]
    assert f["eligible"] and f["license"]=="cc0-1.0" and f["format"]=="jsonl.gz"
    return {"kind":"open","index_url":URL,"selection":{f["id"]:f["pin"]},"download_hosts":[f["host"]],"text_field":"body","weight":1}


def test_croissant_prepare_pin_license_and_host(tmp_path):
    origin,doc,raw=fixture();src=selection(origin)
    assert all(url==URL for url,_ in origin.calls)
    spec={"target_bytes":1_000_000,"max_download_bytes":2*1024**2,"language":"de","preserve_mix":True,"sources":[src]}
    spec=cb.validate_spec(spec)
    items=list(cb.discover_source(spec["sources"][0],factory(origin)({"catalog.example.org"})))
    assert len(items)==1 and items[0]["sha256"]==hashlib.sha256(raw).hexdigest()
    report=cb.build(spec,tmp_path/"job",tmp_path/"cas",fetcher_factory=factory(origin),planned_items=[items])
    assert report["complete"] and report["origins"][0]["publisher_verified"]
    assert report["downloaded_bytes"]==len(raw)
    doc["distribution"][0]["sha256"]="a"*64;origin.objects[URL]=json.dumps(doc).encode()
    with pytest.raises(ValueError,match="metadata changed"):
        list(cb.discover_source(spec["sources"][0],factory(origin)({"catalog.example.org"})))


def test_ckan_search_and_package_with_explicit_host(tmp_path):
    root=BASE+"/api/3/action/"
    search=root+"package_search?rows=25&q=German"
    show=root+"package_show?id=dataset"
    data_url="https://files.example.org/documents.csv"
    raw=("body,language\n"+"Ein langer freier Text. "*30+",de\n").encode()
    payload={"success":True,"result":{"id":"dataset","title":"Corpus","license_url":"https://creativecommons.org/licenses/by/4.0/",
                                     "language":"de","resources":[{"id":"csv","url":data_url,"format":"CSV"}]}}
    origin=Origin({search:json.dumps({"success":True,"result":{"count":1,"results":[{"id":"dataset","title":"Corpus"}]}}).encode(),
                   show:json.dumps(payload).encode(),data_url:raw})
    f=factory(origin)({"catalog.example.org"})
    catalog=oc.preview(BASE,"German",fetcher=f)
    assert catalog["datasets"][0]["index_url"]==show
    report=oc.preview(show,text_field="body",fetcher=f);file=report["files"][0]
    assert file["eligible"] and file["size_bytes"] is None
    src={"kind":"open","index_url":show,"selection":{"csv":file["pin"]},"text_field":"body","weight":1}
    with pytest.raises(ValueError,match="not explicitly approved"):
        list(oc.discover(cb.validate_spec({"sources":[src]})["sources"][0],f))
    src["download_hosts"]=["files.example.org"]
    spec={"sources":[src],"language":"de","target_bytes":1024,"max_download_bytes":1024**2}
    result=cb.build(spec,tmp_path/"job",tmp_path/"cas",fetcher_factory=factory(origin))
    assert result["documents"]==1 and result["downloaded_bytes"]==len(raw)
    assert not result["origins"][0]["publisher_verified"]


def test_unknown_length_does_not_exceed_budget(tmp_path):
    raw=b"x"*(2*1024**2)
    item={"url":FILE,"size_bytes":None,"sha256":""}
    with pytest.raises(cb.DownloadBudgetExceeded):
        cb.download(item,tmp_path,factory(Origin({FILE:raw}))({"catalog.example.org"}),max_bytes=1024**2)
    assert not [p for p in tmp_path.iterdir() if p.is_file()]


def test_retry_limit_reset_respected():
    assert reg.retry_delay({"RateLimit":'"api";r=0;t=42'},0,max_wait=120)==42
    assert reg.retry_delay({"RateLimit":'"api";r=0;t=300'},0,max_wait=120) is None


def test_api_and_harness_inspect_are_admin_and_external(monkeypatch):
    import server,server_state,server_agent,agent_tns
    origin,_,_=fixture()
    real=oc.preview
    monkeypatch.setattr(oc,"preview",lambda url,query="",text_field="text",**page:real(url,query,text_field,fetcher=factory(origin)({"catalog.example.org"}),**page))
    client=server.app.test_client();hdr={"X-Token":server_state.TOKEN}
    assert client.post("/api/data/builder",json={"action":"inspect","url":URL}).status_code==403
    res=client.post("/api/data/builder",headers=hdr,json={"action":"inspect","url":URL,"text_field":"body"})
    assert res.status_code==200 and res.json["eligible_count"]==1
    parsed=agent_tns.classify_tns_command("tns corpus inspect "+URL+" --text-field body")
    assert parsed["valid"] and parsed["mode"]=="write"
    out=server_agent._agent_tool_tns({"command":"tns corpus inspect "+URL+" --text-field body"})
    assert "Open corpus" in json.dumps(out)


def test_croissant_checksummed_readlines_fileset(tmp_path):
    index=BASE+"/paths.gz"
    data=gzip.compress(b"files/a.txt\nfiles/b.txt\nfiles/no.png\n")
    doc={"@context":{},"name":"Licensed path list","license":"cc0","inLanguage":"de","distribution":[
        {"@type":"cr:FileObject","@id":"paths","contentUrl":index,"encodingFormat":"application/gzip","sha256":hashlib.sha256(data).hexdigest()},
        {"@type":"cr:FileSet","@id":"texts","containedIn":{"fileObject":{"@id":"paths"},"transform":{"readLines":True,"unArchive":True}},"includes":"*.txt","encodingFormat":"text/plain"},
        {"@type":"cr:FileObject","@id":"member","containedIn":{"@id":"archive"},"contentUrl":"nested.txt","encodingFormat":"text/plain"}]}
    o=Origin({URL:json.dumps(doc).encode(),index:data,BASE+"/files/a.txt":b"Open text. "*1000,BASE+"/files/b.txt":b"Other text. "*1000})
    f=factory(o)({"catalog.example.org"})
    report=oc.preview(URL,fetcher=f)
    entry=next(x for x in report["files"] if x["id"]=="texts")
    assert entry["eligible"] and all(url==URL for url,_ in o.calls)
    assert not next(x for x in report["files"] if x["id"]=="member")["eligible"]
    src={"kind":"open","index_url":URL,"selection":{"texts":entry["pin"]},"max_files":1}
    spec=cb.validate_spec({"sources":[src],"language":"de","target_bytes":1024,"max_download_bytes":1024**2})
    items=list(cb.discover_source(spec["sources"][0],f))
    assert len(items)==1 and items[0]["url"]==BASE+"/files/a.txt"
    assert items[0]["index_sha256"]==hashlib.sha256(data).hexdigest() and not items[0]["sha256"]
    report=cb.build(spec,tmp_path/"job",tmp_path/"cas",fetcher_factory=factory(o),planned_items=[items])
    assert report["complete"] and report["origins"][0]["index_sha256"]==hashlib.sha256(data).hexdigest()
    o.objects[index]=gzip.compress(b"files/c.txt\n")
    with pytest.raises(ValueError,match="SHA-256 mismatch"):
        list(cb.discover_source(spec["sources"][0],f))


def test_starter_manifest_is_portable_and_matches_existing_pins():
    import data_providers
    path=Path(__file__).resolve().parents[1]/"samples"/"gutenberg.croissant.json"
    f=factory(Origin({URL:path.read_bytes()}))({"catalog.example.org"})
    report=oc.preview(URL,fetcher=f)
    assert report["eligible_count"]==9
    old={x["document_id"]:x for x in data_providers.CURATED_BULK_PRESETS[0]["tiles"]}
    for file in report["files"]:
        item=file["item"]
        assert item["sha256"]==old[file["id"]]["sha256"]
        assert item["format"]=="gutenberg" and item["language"]==old[file["id"]]["language"]


def test_resource_level_dcat_license_and_html_landing_rejected(tmp_path):
    from test_corpus_builder import Response
    show=BASE+"/api/3/action/package_show?id=resource"
    d={"success":True,"result":{"id":"fixture","resources":[{"id":"data","url":BASE+"/landing","format":"http://publications.europa.eu/resource/authority/file-type/TXT","license":"http://dcat-ap.de/def/licenses/cc-by-sa/4.0","licenseAttributionByText":"Test author"}]}}
    o=Origin({show:json.dumps(d).encode()})
    file=oc.preview(show,fetcher=factory(o)({"catalog.example.org"}))["files"][0]
    assert file["eligible"] and file["license"]=="cc-by-sa-4.0" and file["item"]["attribution"]=="Test author"
    class Landing:
        def open(self,*a):return Response(b"<html>not a dataset</html>",headers={"Content-Type":"text/html; charset=utf-8"})
    with pytest.raises(ValueError,match="landing/login"):
        cb.download(file["item"],tmp_path,Landing(),max_bytes=1024**2)


def test_bootstrap_index_api_and_agent_no_network(monkeypatch):
    import agent_tns, server, server_agent, server_state

    def unexpected_fetch(*args, **kwargs):
        pytest.fail("The local source directory must not contact external providers")

    monkeypatch.setattr(oc, "preview", unexpected_fetch)
    client = server.app.test_client()
    request = {"action": "inspect", "url": ""}
    assert client.post("/api/data/builder", json=request).status_code == 403
    response = client.post("/api/data/builder", json=request,
                           headers={"X-Token": server_state.TOKEN})
    assert response.status_code == 200 and response.json == oc.source_index()
    report = response.json
    assert report["kind"] == "source-index"
    assert len({s["id"] for s in report["sources"]}) == len(report["sources"]) == 5
    for source in report["sources"]:
        assert cb.url_host(source["index_url"])
        assert "eligible" not in source
    assert "not an eligible" in next(s["note"] for s in report["sources"] if s["id"] == "commoncrawl")
    assert agent_tns.classify_tns_command("tns corpus inspect")["mode"] == "read"
    for source in report["sources"]:
        assert agent_tns.classify_tns_command("tns corpus inspect " + source["index_url"])["mode"] == "write"
    assert server_agent._agent_tool_tns({"command": "tns corpus inspect"}) == report


def test_catalogue_page_retains_full_pins_and_total():
    origin, _, _ = fixture()
    fetcher = factory(origin)({"catalog.example.org"})
    full = oc.preview(URL, text_field="body", fetcher=fetcher)
    first = oc.preview(URL, text_field="body", fetcher=fetcher, offset=0, limit=2)
    second = oc.preview(URL, text_field="body", fetcher=fetcher, offset=first["next_offset"], limit=2)
    assert first["file_count"] == 4 and first["eligible_count"] == full["eligible_count"]
    assert first["files"] + second["files"] == full["files"]
    assert second["next_offset"] is None
    with pytest.raises(ValueError, match="page size"):
        oc.preview(URL, fetcher=fetcher, limit=0)
