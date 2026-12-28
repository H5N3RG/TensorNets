"""Resolve a public Hub dataset into immutable Parquet file descriptors.

Read only the byte ranges needed by Arrow; no native datasets stream on a
training worker. A partial read is revision-pinned, not a publisher-verified
whole file. The resulting clean tiles are independently SHA-256 verified.
"""
import fnmatch
import hashlib
import os
import tempfile
import time
from pathlib import Path
import io
import json
import re
import urllib.parse
import urllib.error
import urllib.request

import dataset_registry as registry

HF = "https://huggingface.co"
SHA = re.compile(r"[a-f0-9]{64}")
COMMIT = re.compile(r"[a-f0-9]{40}")
LICENSE_ALIASES = {"odc-by": "odc-by-1.0", "odc-by-1.0": "odc-by-1.0"}


def discover(source, fetcher):
    """Use the declared config/split file patterns, never guess from filenames."""
    repo = source["repo_id"]
    revision = urllib.parse.quote(source["revision"], safe="")
    url = f"{HF}/api/datasets/{repo}/revision/{revision}?blobs=true"
    info = json.loads(fetcher.index(url))
    commit = info.get("sha", "")
    if not COMMIT.fullmatch(commit) or info.get("private") or info.get("gated"):
        raise ValueError(f"{repo}: a public immutable Hub revision is required")
    card = info.get("cardData") or {}
    lic = card.get("license")
    licenses = lic if isinstance(lic, list) else [lic]
    from corpus_builder import OPEN_LICENSES, language_code
    license = next((LICENSE_ALIASES.get(x, x) for x in licenses if isinstance(x,str)
                    and LICENSE_ALIASES.get(x,x) in OPEN_LICENSES), None)
    if not license:
        raise ValueError(f"{repo}: no supported declared dataset license")
    configs = card.get("configs") or []
    cfg = source.get("config") or "default"
    selected = next((row for row in configs if row.get("config_name") == cfg), None)
    if not selected:
        raise ValueError(f"{repo}: no declared Hub config {cfg!r}")
    patterns = []
    for entry in selected.get("data_files", []):
        if isinstance(entry, dict) and entry.get("split") == source["split"]:
            p = entry.get("path")
            patterns.extend(p if isinstance(p,list) else [p])
    patterns = [p for p in patterns if isinstance(p,str)]
    if not patterns:
        raise ValueError(f"{repo}/{cfg}: no file pattern for {source['split']}")
    langs = card.get("language") or []
    if isinstance(langs,str): langs = [langs]
    lang = source.get("language") or (language_code(langs[0]) if len(langs)==1 else "")
    if not lang:
        # FineWeb uses ISO-639-3 plus script, Wikipedia language suffix.
        if re.fullmatch(r"[a-z]{3}_[A-Z][a-z]{3}",cfg):
            lang = language_code(cfg)
        elif re.fullmatch(r"\d{8}\.[a-z]{2,3}",cfg):
            lang = language_code(cfg.rsplit(".",1)[-1])
    matched = []
    for f in info.get("siblings", []):
        name = f.get("rfilename","")
        if not name.endswith(".parquet") or not any(fnmatch.fnmatchcase(name,p) for p in patterns):
            continue
        size = f.get("size")
        sha = (f.get("lfs") or {}).get("sha256","")
        if type(size) is not int or size < 8 or not SHA.fullmatch(sha): continue
        if name.startswith("/") or ".." in name.split("/"): continue
        matched.append({"url":f"{HF}/datasets/{repo}/resolve/{commit}/{urllib.parse.quote(name,safe='/')}",
                        "format":"hf-parquet","size_bytes":size,"sha256":sha,
                        "license":license,"language":lang,"document_id":f"{repo}:{name}"[:300],
                        "text_field":source["text_field"],"snapshot":commit,"revision":commit})
    if not matched:
        raise ValueError(f"{repo}/{cfg}: no immutable Parquet files with size and SHA-256")
    yield from sorted(matched,key=lambda x:x["url"])


class DownloadLimit(ValueError):
    pass


class _Retryable(Exception):
    def __init__(self,message,delay):
        super().__init__(message)
        self.delay=delay


class RangeReader(io.RawIOBase):
    """Bounded HTTP random access, with exact Content-Range validation."""
    def __init__(self, item, budget, *, cancelled=lambda:False, progress=lambda **kw:None, session=None, cache_dir=None, sleep=time.sleep):
        import requests
        super().__init__()
        self.item=item
        self.budget=budget
        self.offset=0
        self.received=0
        self.cancelled=cancelled
        self.progress=progress
        self.session=session or requests.Session()
        self.own_session=session is None
        self._block=None
        self.sleep=sleep
        self.cache_dir=Path(cache_dir)/self.item["sha256"] if cache_dir is not None else None
        if self.cache_dir is not None:self.cache_dir.mkdir(parents=True,exist_ok=True)

    @staticmethod
    def allowed(url):
        u=urllib.parse.urlsplit(url)
        host=u.hostname or ""
        return (u.scheme=="https" and not u.username and not u.password and not u.fragment
                and u.port in (None,443) and (host=="huggingface.co" or host.endswith(".huggingface.co") or host.endswith(".hf.co")))

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.offset
    def seek(self, offset, whence=0):
        pos=offset if whence==0 else self.offset+offset if whence==1 else self.item["size_bytes"]+offset if whence==2 else -1
        if pos<0: raise ValueError("Invalid seek")
        self.offset=pos
        return pos
    def readinto(self, b):
        data=self.read(len(b))
        b[:len(data)]=data
        return len(data)
    def read(self, size=-1):
        if self.cancelled(): raise InterruptedError("Corpus build cancelled")
        n=self.item["size_bytes"]
        start=self.offset
        end=n if size<0 else min(n,start+size)
        if end<=start:return b""
        if end-start>128*1024**2:raise DownloadLimit("Parquet row group exceeds 128 MiB bounded read")
        if self._block and self._block[0]<=start and end<=self._block[0]+len(self._block[1]):
            offset=start-self._block[0]
            self.offset=end
            return self._block[1][offset:offset+end-start]
        cache=self.cache_dir/f"{start}-{end}" if self.cache_dir is not None else None
        if cache is not None and cache.is_file():
            try:
                # Prefix is the digest of the cached range itself, not the
                # publisher digest of a whole multi-gigabyte file.
                if cache.stat().st_size != 32+end-start:raise OSError("Invalid cached range size")
                blob=cache.read_bytes()
                if len(blob)==32+end-start and hashlib.sha256(blob[32:]).digest()==blob[:32]:
                    self.offset=end
                    return blob[32:]
            except OSError:pass
        import requests
        for attempt in range(4):
            if end-start>self.budget-self.received:
                raise DownloadLimit("Parquet range would exceed source download budget")
            try:
                out=self._request_range(start,end,n)
                break
            except _Retryable as ex:
                if ex.delay is None:raise ValueError(f"Hub requested a retry beyond seven days ({ex}); inspect before resuming") from None
                if attempt==3 or ex.delay>120:
                    from corpus_builder import SourceDeferred
                    raise SourceDeferred(self.item["url"],str(ex),ex.delay) from None
                self.sleep(ex.delay)
            except requests.RequestException:
                if attempt==3:
                    from corpus_builder import SourceDeferred
                    raise SourceDeferred(self.item["url"],"Hub range connection interrupted") from None
                self.sleep(2**attempt)
        self.offset=end
        self._block=(start,out) if len(out)<=8*1024*1024 else None
        if cache is not None:
            fd,tmp=tempfile.mkstemp(dir=cache.parent,prefix=".range-")
            try:
                with os.fdopen(fd,"wb") as f:f.write(hashlib.sha256(out).digest());f.write(out)
                os.replace(tmp,cache)
            finally:Path(tmp).unlink(missing_ok=True)
        self.progress(phase="download",downloaded_bytes=self.received,download_total=self.budget)
        return out

    def _request_range(self,start,end,n):
        url=self.item["url"]
        headers={"Range":f"bytes={start}-{end-1}","Accept-Encoding":"identity"}
        response=None
        try:
            for _ in range(8):
                if not self.allowed(url):raise ValueError("Unexpected Hub CDN redirect")
                # Explicit no-op auth suppresses automatic netrc credentials.
                response=self.session.get(url,headers=headers,stream=True,allow_redirects=False,timeout=(15,60),auth=lambda req:req)
                if response.status_code in (301,302,303,307,308):
                    nxt=response.headers.get("Location","")
                    response.close();response=None
                    url=urllib.parse.urljoin(url,nxt);continue
                break
            if response is None: raise ValueError("Too many Hub redirects")
            if response.status_code in (429,500,502,503,504):
                raise _Retryable(f"HTTP {response.status_code}",registry.retry_delay(response.headers,1,max_wait=7*24*3600))
            if response.status_code!=206:
                raise ValueError(f"Hub range request failed with HTTP {response.status_code}")
            if response.headers.get("Content-Range")!=f"bytes {start}-{end-1}/{n}":
                raise ValueError("Hub returned an inconsistent Content-Range")
            if response.headers.get("Content-Encoding","identity")!="identity":
                raise ValueError("Unexpected encoded range")
            data=bytearray()
            for chunk in response.iter_content(64*1024):
                if self.cancelled():raise InterruptedError("Corpus build cancelled")
                self.received+=len(chunk)
                if self.received>self.budget or len(data)+len(chunk)>end-start:
                    raise DownloadLimit("Hub exceeded declared range/download budget")
                data.extend(chunk)
            if len(data)!=end-start:raise _Retryable("Incomplete Hub range",2)
            return bytes(data)
        finally:
            if response is not None:response.close()
    def close(self):
        if self.own_session:self.session.close()
        super().close()


def records(reader,item):
    import pyarrow.parquet as pq
    pf=pq.ParquetFile(reader,pre_buffer=False)
    fields=[k for k in (item["text_field"],"id","title","language","license","url") if k in pf.schema_arrow.names]
    if item["text_field"] not in fields:raise ValueError("Parquet text field missing")
    for group in range(pf.num_row_groups):
        for batch in pf.iter_batches(batch_size=64,row_groups=[group],columns=fields,use_threads=False):
            for row in batch.to_pylist():
                value=row.get(item["text_field"])
                if isinstance(value,str):
                    yield {**row,"text":value,"revision":item["revision"],"origin_verification":"revision-pinned-range"}
