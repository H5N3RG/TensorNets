import hashlib
import io
import json
import urllib.error
import pytest
import german_commons as gc
import corpus_builder as cb
from test_corpus_builder import Origin, factory


def test_manifest_and_pinned_transport():
    assert hashlib.sha256(gc.MANIFEST.read_bytes()).hexdigest()==gc.MANIFEST_SHA
    files=list(gc.files({"domain":"all"}))
    assert len(files)==348 and all(x["sha256"] and x["url"].startswith(gc.PREFIX) for x in files)
    assert len({x["url"] for x in files})==348
    assert gc.allowed_transport("https://us.aws.cdn.hf.co/file?X-Amz-Signature=x")
    assert gc.allowed_transport("https://cas-bridge.xethub.hf.co/file?X-Amz-Signature=x")
    for url in ("https://hf.co.evil.example/f","https://127.0.0.1/f","https://huggingface.co/datasets/other/repo/resolve/main/file","https://user@us.aws.cdn.hf.co/file"):
        assert not gc.allowed_transport(url)
    assert gc.document_license(["https://spdx.org/licenses/CC0-1.0"])=="cc0-1.0"
    assert gc.document_license(["https://spdx.org/licenses/CC-PDM-1.0"])=="pdm-1.0"
    for missing in (None,[],["https://spdx.org/licenses/CC-BY-SA-4.0"],["https://spdx.org/licenses/CC0-1.0","https://spdx.org/licenses/CC-BY-4.0"],"CC0-1.0"):
        assert gc.document_license(missing)==""
    with pytest.raises(ValueError,match="revision/inventory"):
        gc.validate({"revision":"main"})


def test_document_license_and_sha_fail_closed(tmp_path,monkeypatch):
    import pyarrow as pa, pyarrow.parquet as pq
    stream=io.BytesIO()
    rows=["Öffentlicher Text "+str(i)+" mit vielen Wörtern. "*30 for i in range(20)]
    licenses=[["https://spdx.org/licenses/CC0-1.0"]]*10+[["https://spdx.org/licenses/CC-BY-SA-4.0"]]*10
    pq.write_table(pa.table({"id":[str(i) for i in range(len(rows))],"source":["fixture"]*20,"subset":["Legal"]*20,"text":rows,"license":licenses}),stream)
    raw=stream.getvalue()
    monkeypatch.setattr(gc,"_inventory",lambda:({"path":"subset=Legal/source=fixture/part-0001.parquet","domain":"legal","source":"fixture","bytes":len(raw),"sha256":hashlib.sha256(raw).hexdigest()},))
    source={"kind":"german-commons","domain":"legal"}
    item=next(gc.files(source))
    spec={"target_bytes":100000,"sources":[source],"language":"de"}
    result=cb.build(spec,tmp_path/"ok"/"job",tmp_path/"cas",fetcher_factory=factory(Origin({item["url"]:raw})))
    assert result["origins"][0]["publisher_verified"] and result["documents"]==10 and not result["complete"]
    assert all(t["license"]=="cc0-1.0" for t in result["source"]["tiles"])
    with pytest.raises(ValueError,match="SHA-256 mismatch"):
        cb.build(spec,tmp_path/"bad"/"job",tmp_path/"cas",fetcher_factory=factory(Origin({item["url"]:raw[:-1]+b"x"})))
    with pytest.raises(ValueError,match="pinned manifest"):
        cb.build(spec,tmp_path/"badplan"/"job",tmp_path/"cas",fetcher_factory=factory(Origin({item["url"]:raw})),planned_items=[[{**item,"sha256":"a"*64}]])


def test_retry_after_is_deferred_not_hammered(tmp_path):
    item=next(gc.files({"domain":"legal"}))
    class Limited:
        calls=0
        def open(self,url,headers):
            self.calls+=1
            raise urllib.error.HTTPError(url,429,"rate limit",{"Retry-After":"7200"},None)
    f=Limited()
    with pytest.raises(cb.SourceDeferred) as exc:cb.download(item,tmp_path,f)
    assert f.calls==1 and exc.value.delay>=7200 and exc.value.status==429
