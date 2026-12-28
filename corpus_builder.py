"""Public catalog discovery, resumable import and immutable clean corpus tiles.

Only coordinator/operator-defined catalog descriptors can authorize origins.
Workers consume pinned, content-addressed tiles, never catalog credentials.
"""
from __future__ import annotations

import bz2
import csv
import gzip
import hashlib
import http.client
import io
import ipaddress
import json
import math
import os
import re
import shutil
import socket
import sqlite3
import tempfile
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path

import dataset_registry as registry
import eventlog

WIKI_ROOT = "https://dumps.wikimedia.org/other/mediawiki_content_current/"
FORMATS = {"text", "text.gz", "text.bz2", "jsonl", "jsonl.gz", "jsonl.bz2", "parquet", "csv", "csv.gz", "wiki-xml.bz2", "gutenberg"}
OPEN_LICENSES = {"cc0", "cc0-1.0", "public-domain", "public-domain-original", "pdm-1.0",
                 "cc-by-4.0", "cc-by-sa-4.0", "cc-by-sa-3.0", "odc-by-1.0", "mit", "apache-2.0"}
MAX_RAW = 64 * 1024**3
MAX_INDEX = 32 * 1024**2
MAX_RECORD = 4_000_000
CHUNK = 1024**2


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def language_code(value):
    aliases = {"deu":"de", "ger":"de", "eng":"en", "fra":"fr", "fre":"fr", "spa":"es"}
    raw = str(value or "").lower().strip().split("_")[0].split("-")[0]
    return aliases.get(raw, raw)


def pointer(obj, path):
    """JSON Pointer, or a CSV column/key by its literal name."""
    if path == "":
        return obj
    if not isinstance(path, str):
        raise ValueError("Field mapping must be a JSON Pointer or column name")
    if not path.startswith("/"):
        return obj.get(path) if isinstance(obj, dict) else None
    cur = obj
    for part in path[1:].split("/"):
        part = part.replace("~1","/").replace("~0","~")
        if isinstance(cur, dict):
            cur = cur.get(part)
        elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
            cur = cur[int(part)]
        else:
            return None
    return cur


def url_host(url):
    if not isinstance(url,str) or len(url)>4096 or any(ord(c)<33 for c in url):
        raise ValueError("Invalid catalog URL")
    p = urllib.parse.urlsplit(url)
    if p.scheme != "https" or not p.hostname or p.username or p.password or p.fragment or p.port not in (None,443):
        raise ValueError("Catalog URLs must use HTTPS without embedded credentials or custom ports")
    if any(re.fullmatch(r"(?i)(token|access[_-]?token|auth[_-]?token|secret|client[_-]?secret|password|api[_-]?key|signature|credential|x-amz-.*)",k) for k,_ in urllib.parse.parse_qsl(p.query)):
        raise ValueError("Credentials must use auth_env, not URL query strings")
    return p.hostname.lower()


def validate_spec(raw):
    if not isinstance(raw,dict):
        raise ValueError("Corpus build parameters must be an object")
    target = raw.get("target_bytes", 4_000_000_000)
    if type(target) is not int or not 1024 <= target <= 64_000_000_000:
        raise ValueError("target_bytes must be 1 KiB to 64 GB")
    tile_size = raw.get("tile_bytes", max(8*CHUNK, (target+899)//900))
    if type(tile_size) is not int or not CHUNK <= tile_size <= 128*CHUNK or target > tile_size*900:
        raise ValueError("Tile size must be 1–128 MiB and fit the target in at most 900 tiles")
    language = language_code(raw.get("language","de"))
    if language and not re.fullmatch(r"[a-z]{2,12}", language):
        raise ValueError("Invalid language code (empty means any)")
    srcs = raw.get("sources") or [{"kind":"german-commons","domain":"balanced"}]
    if not isinstance(srcs,list) or not 1<=len(srcs)<=32:
        raise ValueError("Provide 1–32 corpus sources")
    clean = []
    for source in srcs:
        if not isinstance(source, dict):
            raise ValueError("Source must be an object")
        kind = source.get("kind")
        weight = source.get("weight",1)
        if type(weight) not in (int,float) or not 0<weight<=1000:
            raise ValueError("Source weight must be positive")
        if kind == "german-commons":
            import german_commons
            if language not in ("", "de"):raise ValueError("German Commons contains German text")
            clean.append(german_commons.validate(source))
            continue
        if kind == "huggingface":
            src=registry.validate_source({**source,"provider":"huggingface"})
            clean.append({"kind":kind,"repo_id":src["repo_id"],"config":src["config"],
                          "split":src["split"],"revision":src["revision"],"text_field":src["text_field"],
                          "filters":{k:[language_code(v) for v in vs] if k=="language" else vs for k,vs in src.get("filters",{}).items()},
                          "language":language_code(source.get("language","")),
                          "weight":weight})
            continue
        if kind == "wikimedia":
            wiki = source.get("wiki","dewiki")
            date = source.get("date","latest")
            if not isinstance(wiki,str) or not re.fullmatch(r"[a-z0-9_]{2,40}",wiki) or not isinstance(date,str) or not (date=="latest" or re.fullmatch(r"\d{4}-\d{2}-\d{2}",date)):
                raise ValueError("Invalid wiki ID or snapshot date")
            lang = language_code(source.get("language") or (wiki[:-4] if wiki.endswith("wiki") else ""))
            if not lang:
                raise ValueError("Set the wiki's language explicitly")
            clean.append({"kind":kind,"wiki":wiki,"date":date,"language":lang,"weight":weight})
            continue
        if kind == "open":
            index=source.get("index_url")
            host=url_host(index)
            hosts=source.get("download_hosts",source.get("hosts",[]))
            if not isinstance(hosts,list) or len(hosts)>24 or any(not isinstance(h,str) or not re.fullmatch(r"[A-Za-z0-9.-]{1,253}",h) for h in hosts):
                raise ValueError("Explicit catalogue download hosts required")
            selected=source.get("selection")
            if not isinstance(selected,dict) or not 1<=len(selected)<=256 or any(not isinstance(k,str) or not k or len(k)>300 or not isinstance(v,str) or not re.fullmatch(r"[a-f0-9]{64}",v) for k,v in selected.items()):
                raise ValueError("Select 1–256 pinned resources from an inspected catalogue")
            field=source.get("text_field","text")
            if not isinstance(field,str) or not field or len(field)>256:raise ValueError("Invalid text field")
            max_files=source.get("max_files",256)
            if type(max_files) is not int or not 1<=max_files<=8192:raise ValueError("FileSet limit must be 1–8192 files")
            clean.append({"kind":"open","index_url":index,"hosts":sorted({host,*[h.lower() for h in hosts]}),
                          "selection":selected,"text_field":field,"max_files":max_files,"weight":weight})
            continue
        if kind not in ("json","csv","direct"):
            raise ValueError("Source kind must be open, json, csv, direct, wikimedia, or huggingface")
        index = source.get("index_url",source.get("url"))
        host = url_host(index)
        hosts = source.get("download_hosts",source.get("hosts",[]))
        if not isinstance(hosts,list) or len(hosts)>24 or any(not isinstance(h,str) or not re.fullmatch(r"[A-Za-z0-9.-]{1,253}",h) for h in hosts):
            raise ValueError("download_hosts must contain explicit public DNS hostnames")
        fields = source.get("fields",{"url":"url","size_bytes":"size","sha256":"sha256","license":"license","language":"language","format":"format","id":"id"})
        if not isinstance(fields,dict) or any(k not in {"url","size_bytes","sha256","license","language","format","id","text","title","revision"} or not isinstance(v,str) or len(v)>256 for k,v in fields.items()):
            raise ValueError("Invalid index field mapping")
        defaults = source.get("defaults",{})
        if not isinstance(defaults,dict) or any(k not in {"format","license","language","text_field"} or not isinstance(v,str) or len(v)>256 for k,v in defaults.items()):
            raise ValueError("Invalid source defaults")
        auth_env = source.get("auth_env","")
        if not isinstance(auth_env,str) or (auth_env and not re.fullmatch(r"[A-Z_][A-Z0-9_]{0,63}",auth_env)):
            raise ValueError("auth_env must be an environment variable name, never a secret")
        items_path, next_path = source.get("items_path","/items"),source.get("next_path","")
        if not isinstance(items_path,str) or not isinstance(next_path,str) or max(len(items_path),len(next_path))>256:
            raise ValueError("Invalid pointer")
        cursor_param=source.get("cursor_param","")
        if not isinstance(cursor_param,str) or (cursor_param and not re.fullmatch(r"[A-Za-z0-9_-]{1,64}",cursor_param)):
            raise ValueError("Invalid cursor_param")
        if type(source.get("download_auth",False)) is not bool:raise ValueError("download_auth must be boolean")
        clean.append({"kind":kind,"index_url":index,"hosts":sorted({host,*[h.lower() for h in hosts]}),
                      "fields":fields,"defaults":defaults,"items_path":items_path,"next_path":next_path,
                      "auth_env":auth_env,"cursor_param":source.get("cursor_param",""),"download_auth":source.get("download_auth",False),"direct_sha256":source.get("sha256",source.get("direct_sha256","")),"direct_size":source.get("size_bytes",source.get("direct_size")),"weight":weight})
    out={"target_bytes":target,"tile_bytes":tile_size,"language":language,"sources":clean}
    limit=raw.get("max_download_bytes")
    if limit is not None:
        if type(limit) is not int or not CHUNK<=limit<=MAX_RAW:raise ValueError("Download budget must be 1 MiB to 64 GiB")
        out["max_download_bytes"]=limit
    if raw.get("preserve_mix") is True:out["preserve_mix"]=True
    if raw.get("worker"):
        worker=raw["worker"]
        if not isinstance(worker,str) or len(worker)>80 or any(ord(c)<32 for c in worker):raise ValueError("Invalid acquisition worker")
        out["worker"]=worker.strip()
    return out


class _Redirect(urllib.request.HTTPRedirectHandler):
    def __init__(self, fetcher):
        self.fetcher=fetcher
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        self.fetcher.check(newurl)
        r=super().redirect_request(req,fp,code,msg,headers,newurl)
        if r and url_host(newurl)!=url_host(req.full_url):
            r.remove_header("Authorization")
            r.remove_header("Range")
            r.remove_header("If-Range")
        return r


class Fetcher:
    def __init__(self, hosts, *, opener=None, resolver=socket.getaddrinfo, sleep=time.sleep):
        self.hosts=set(hosts)
        self.resolve=resolver
        self.sleep=sleep
        self.opener=opener or urllib.request.build_opener(_Redirect(self))

    def check(self,url):
        host=url_host(url)
        if host not in self.hosts:
            raise ValueError(f"Undeclared catalog/download host: {host}")
        # The operator explicitly allows origin hosts; never follow index links
        # to local/private addresses or unapproved hosts.
        addrs=self.resolve(host,443,type=socket.SOCK_STREAM)
        if not addrs or any(not ipaddress.ip_address(a[4][0]).is_global for a in addrs):
            raise ValueError(f"Non-public address refused for {host}")
        return url

    def open(self,url,headers=None):
        self.check(url)
        h={"User-Agent":"TensorNets/2 CorpusBuilder (bulk data importer)", "Accept-Encoding":"identity", **(headers or {})}
        return self.opener.open(urllib.request.Request(url,headers=h),timeout=60)

    def index(self,url,headers=None):
        for attempt in range(4):
            try:
                with self.open(url,headers) as f:
                    data=f.read(MAX_INDEX+1)
                    if len(data)>MAX_INDEX:
                        raise ValueError("Index response exceeds 32 MiB; use pagination")
                    return data
            except urllib.error.HTTPError as ex:
                if ex.code not in (429,500,502,503,504) or attempt==3:
                    raise
                delay=registry.retry_delay(ex.headers,attempt,max_wait=120)
                if delay is None: raise
                self.sleep(delay)
            except (urllib.error.URLError,TimeoutError,ConnectionError,http.client.HTTPException):
                if attempt==3: raise
                self.sleep(2**attempt)


def normalize_item(row, source, base, index_sha="", index_bytes=0):
    if not isinstance(row,dict):
        raise ValueError("Catalog items must be objects")
    v={k:pointer(row,p) for k,p in source["fields"].items()}
    defaults=source["defaults"]
    url=v.get("url")
    inline=v.get("text")
    if (not isinstance(url,str) or not url) and isinstance(inline,str):
        license_=str(v.get("license") or defaults.get("license") or "").lower().strip()
        if license_ not in OPEN_LICENSES:return None
        return {"url":base,"format":"inline","license":license_,"language":language_code(v.get("language") or defaults.get("language")),
                "sha256":"","index_sha256":index_sha,"index_bytes":index_bytes,
                "document_id":str(v.get("id") or hashlib.sha256(inline.encode()).hexdigest())[:300],
                "row":{"text":inline,"title":v.get("title") or "","revision":v.get("revision") or "","source_url":base}}
    if not isinstance(url,str) or not url:
        return None
    url=urllib.parse.urljoin(base,url)
    if url_host(url) not in source["hosts"]:
        raise ValueError("File URL host is not explicitly approved")
    fmt=str(v.get("format") or defaults.get("format") or "").lower()
    if not fmt:
        name=urllib.parse.urlsplit(url).path.lower()
        for suffix, candidate in ((".jsonl.gz","jsonl.gz"),(".jsonl.bz2","jsonl.bz2"),(".jsonl","jsonl"),(".ndjson","jsonl"),(".parquet","parquet"),(".xml.bz2","wiki-xml.bz2"),(".txt.gz","text.gz"),(".txt.bz2","text.bz2"),(".txt","text")):
            if name.endswith(suffix): fmt=candidate; break
    if fmt not in FORMATS: return None
    license_=str(v.get("license") or defaults.get("license") or "").lower().strip()
    if license_ not in OPEN_LICENSES:
        return None
    lang=language_code(v.get("language") or defaults.get("language"))
    size=v.get("size_bytes")
    size=int(size) if str(size).isdigit() else None
    if size is not None and not 0<size<=MAX_RAW:
        raise ValueError("Declared raw artifact exceeds 64 GiB")
    digest=str(v.get("sha256") or "").lower()
    if digest and not re.fullmatch(r"[0-9a-f]{64}",digest):
        raise ValueError("Invalid upstream SHA-256")
    return {"url":url,"format":fmt,"license":license_,"language":lang,"size_bytes":size,"sha256":digest,
            "document_id":str(v.get("id") or url)[:300],"text_field":defaults.get("text_field","text")}


def discover_catalog(source, fetcher):
    url=source["index_url"]
    if source["kind"]=="direct":
        src={**source,"fields":{"url":"url","sha256":"sha256","size_bytes":"size"}}
        item=normalize_item({"url":url,"sha256":source.get("direct_sha256"),"size":source.get("direct_size")},src,url)
        if item: yield item
        return
    token=os.environ.get(source["auth_env"],"") if source.get("auth_env") else ""
    visited=set()
    for _ in range(500):
        if url in visited: raise ValueError("Catalog pagination loop")
        visited.add(url)
        headers={"Authorization":"Bearer "+token} if token and url_host(url)==url_host(source["index_url"]) else {}
        data=fetcher.index(url,headers)
        if source["kind"]=="csv":
            rows=csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
            next_url=None
        else:
            obj=json.loads(data)
            rows=pointer(obj,source["items_path"])
            if not isinstance(rows,list): raise ValueError("items_path does not select a JSON array")
            next_url=pointer(obj,source["next_path"]) if source["next_path"] else None
        index_sha=hashlib.sha256(data).hexdigest()
        for row in rows:
            item=normalize_item(row,source,url,index_sha,len(data))
            if item: yield item
        if not next_url: return
        if not isinstance(next_url,(str,int)) or isinstance(next_url,bool): raise ValueError("Next-page pointer must resolve to a URL or cursor")
        if source.get("cursor_param"):
            parsed=urllib.parse.urlsplit(source["index_url"])
            params=dict(urllib.parse.parse_qsl(parsed.query,keep_blank_values=True))
            params[source["cursor_param"]]=str(next_url)
            url=urllib.parse.urlunsplit(parsed._replace(query=urllib.parse.urlencode(params)))
        else:
            url=urllib.parse.urljoin(url,str(next_url))
    raise ValueError("Catalog pagination limit reached")


def discover_wikimedia(source, fetcher):
    """Discover the latest *complete* current v2 XML export, not legacy dumps."""
    base=WIKI_ROOT+source["wiki"]+"/"
    if source["date"]=="latest":
        listing=fetcher.index(base).decode("utf-8")
        dates=sorted(set(re.findall(r'href="(\d{4}-\d{2}-\d{2})/"',listing)),reverse=True)
    else:
        dates=[source["date"]]
    for date in dates:
        root=base+date+"/xml/bzip2/"
        try:
            checksums=fetcher.index(root+"SHA256SUMS").decode("utf-8")
        except urllib.error.HTTPError as ex:
            if ex.code==404 and source["date"]=="latest": continue
            raise
        listing=fetcher.index(root).decode("utf-8")
        sizes={name:int(size) for name,size in re.findall(r'href="([^"/]+\.xml\.bz2)"[^\n]*?\s(\d+)\s*\r?\n',listing)}
        entries=[]
        for line in checksums.splitlines():
            match=re.fullmatch(r"([0-9a-fA-F]{64})\s+\*?([A-Za-z0-9_.-]+\.xml\.bz2)",line.strip())
            if match:
                sha,name=match.groups()
                entries.append({"url":root+name,"sha256":sha.lower(),"size_bytes":sizes.get(name),
                                "format":"wiki-xml.bz2","license":"cc-by-sa-4.0",
                                "language":source["language"],"document_id":source["wiki"]+":"+date+":"+name,
                                "text_field":"text","wiki":source["wiki"],"snapshot":date})
        if entries:
            # Numeric page range ordering rather than lexicographic file order.
            entries.sort(key=lambda i:int(re.search(r"-p(\d+)",i["url"]).group(1)) if re.search(r"-p(\d+)",i["url"]) else 0)
            yield from entries
            return
    raise ValueError("No complete Wikimedia v2 snapshot with SHA256SUMS found")


def source_hosts(source):
    if source["kind"]=="german-commons":return {"huggingface.co"}
    if source["kind"]=="wikimedia":return {"dumps.wikimedia.org"}
    if source["kind"]=="huggingface":return {"huggingface.co"}
    return source["hosts"]


def discover_source(source,fetcher):
    if source["kind"]=="german-commons":
        import german_commons
        return german_commons.files(source)
    if source["kind"]=="wikimedia":return discover_wikimedia(source,fetcher)
    if source["kind"]=="huggingface":
        import hf_corpus
        return hf_corpus.discover(source,fetcher)
    if source["kind"]=="open":
        import open_catalog
        return open_catalog.discover(source,fetcher)
    return discover_catalog(source,fetcher)


def hash_file(path):
    h=hashlib.sha256()
    size=0
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(CHUNK),b""):
            h.update(chunk);size+=len(chunk)
    return h.hexdigest(),size


class SourceDeferred(Exception):
    """Retryable origin failure. The scheduler, not a blocking worker, waits."""
    def __init__(self,url,message,delay=60,status=None):
        super().__init__(message)
        self.host=url_host(url)
        self.delay=max(60,math.ceil(delay))
        self.status=status


def defer_http(url,ex):
    wait=registry.retry_delay(ex.headers,1,max_wait=7*24*3600)
    if wait is None:
        raise ValueError(f"HTTP {ex.code}: origin requested a retry beyond seven days; inspect before resuming") from None
    raise SourceDeferred(url,f"HTTP {ex.code}: origin unavailable",wait,ex.code) from None


class DownloadBudgetExceeded(ValueError):
    def __init__(self,message,consumed=0):
        super().__init__(message)
        self.consumed=consumed


def download(item, raw_dir, fetcher, progress=lambda **kw:None, cancelled=lambda:False, *, max_bytes=None):
    """Resumable raw cache. Only complete verified files become parser inputs."""
    raw_dir=Path(raw_dir)
    raw_dir.mkdir(parents=True,exist_ok=True)
    identity=[item["url"],item.get("sha256"),item.get("size_bytes")]
    if item.get("snapshot") and not item.get("sha256"):identity.append(item["snapshot"])
    key=hashlib.sha256(json.dumps(identity).encode()).hexdigest()
    dest=raw_dir/key
    meta=raw_dir/(key+".json")
    part=raw_dir/(key+".part")
    pmeta=raw_dir/(key+".part.json")
    expected=item.get("sha256") or ""
    size=item.get("size_bytes")
    cap=min(MAX_RAW,max_bytes) if max_bytes is not None else MAX_RAW
    if cap<=0 or (size is not None and size>cap):raise DownloadBudgetExceeded("Origin exceeds remaining download budget")
    if dest.is_file() and meta.is_file():
        saved=json.loads(meta.read_text())
        digest,n=hash_file(dest)
        if saved.get("sha256")==digest and saved.get("size_bytes")==n and (not expected or expected==digest) and (size is None or n==size):
            if n>cap:raise DownloadBudgetExceeded("Cached origin exceeds remaining download budget")
            progress(phase="raw_cache",url=item["url"],downloaded_bytes=n)
            return dest,digest
    if size is not None and shutil.disk_usage(raw_dir).free < max(0,size-(part.stat().st_size if part.exists() else 0))+64*CHUNK:
        raise OSError("Insufficient disk space for raw artifact")
    for attempt in range(5):
        if cancelled(): raise InterruptedError("Corpus build cancelled")
        offset=part.stat().st_size if part.exists() else 0
        if offset>cap:raise DownloadBudgetExceeded("Partial origin exceeds remaining download budget")
        old=json.loads(pmeta.read_text()) if pmeta.is_file() else {}
        validator=old.get("etag") or old.get("last_modified")
        if offset and not (expected or validator):
            offset=0
        headers=dict(getattr(fetcher,"download_headers",{})) if url_host(item["url"])==getattr(fetcher,"auth_host",None) else {}
        if offset:
            headers["Range"]=f"bytes={offset}-"
            if validator: headers["If-Range"]=validator
        started=time.monotonic()
        try:
            with fetcher.open(item["url"],headers) as response:
                status=getattr(response,"status",200)
                # A catalogue entry can link to a landing or authentication
                # page rather than the claimed data. Never train on its HTML.
                if str(response.headers.get("Content-Type","")).lower().split(";")[0].strip() in ("text/html","application/xhtml+xml"):
                    raise ValueError("Origin returned an HTML landing/login page, not the selected text artifact")
                if status==206:
                    match=re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",response.headers.get("Content-Range",""))
                    if not match or int(match.group(1))!=offset or (size is not None and int(match.group(3))!=size):
                        raise ValueError("Origin returned invalid Content-Range")
                    total=int(match.group(3))
                elif status==200:
                    offset=0
                    total=int(response.headers["Content-Length"]) if response.headers.get("Content-Length","").isdigit() else size
                else:
                    raise ValueError(f"Unexpected origin status {status}")
                if size is not None and total is not None and total!=size:
                    raise ValueError("Origin length differs from catalog")
                if total is not None and total>cap:raise DownloadBudgetExceeded("Origin exceeds remaining download budget")
                atomic_json(pmeta,{"etag":response.headers.get("ETag"),"last_modified":response.headers.get("Last-Modified")})
                count=offset;last=0
                with part.open("ab" if offset else "wb") as out:
                    while True:
                        if cancelled(): raise InterruptedError("Corpus build cancelled")
                        if count>=cap:
                            if total is not None and count==total:break
                            # Unknown-length responses cannot be probed beyond
                            # the budget; conservatively stop at its boundary.
                            raise DownloadBudgetExceeded("Origin reached remaining download budget",count)
                        chunk=response.read(min(CHUNK,cap-count))
                        if not chunk:break
                        count+=len(chunk)
                        if count>cap:raise DownloadBudgetExceeded("Origin exceeded remaining download budget",count)
                        if total is not None and count>total: raise ValueError("Raw file exceeded expected size")
                        out.write(chunk)
                        if time.monotonic()-last>=2:
                            progress(phase="download",url=item["url"],downloaded_bytes=count,download_total=total,download_rate=round((count-offset)/max(.001,time.monotonic()-started)))
                            last=time.monotonic()
                if total is not None and count!=total: raise ConnectionError("Incomplete origin download")
            digest,n=hash_file(part)
            if expected and digest!=expected:
                part.unlink(missing_ok=True);pmeta.unlink(missing_ok=True)
                raise ValueError("Publisher SHA-256 mismatch; refusing source")
            if size is not None and n!=size:
                raise ValueError("Publisher size mismatch")
            os.replace(part,dest)
            atomic_json(meta,{"sha256":digest,"size_bytes":n,"publisher_verified":bool(expected)})
            pmeta.unlink(missing_ok=True)
            progress(phase="download_verified",url=item["url"],downloaded_bytes=n,download_total=n)
            return dest,digest
        except urllib.error.HTTPError as ex:
            if ex.code==416 and part.is_file() and expected and hash_file(part)[0]==expected:
                digest,n=hash_file(part);os.replace(part,dest);atomic_json(meta,{"sha256":digest,"size_bytes":n,"publisher_verified":True})
                pmeta.unlink(missing_ok=True);return dest,digest
            if ex.code not in (408,429,500,502,503,504):
                if item.get("strict_document_license"):raise ValueError(f"Publisher download failed: HTTP {ex.code}") from None
                raise
            if item.get("strict_document_license") or attempt==4:defer_http(item["url"],ex)
            delay=registry.retry_delay(ex.headers,attempt,max_wait=120)
            if delay is None:defer_http(item["url"],ex)
            progress(phase="retry",http_status=ex.code,retry_s=delay);fetcher.sleep(delay)
        except (urllib.error.URLError,TimeoutError,ConnectionError, socket.gaierror,http.client.HTTPException) as ex:
            if item.get("strict_document_license") or attempt==4:
                raise SourceDeferred(item["url"],f"Origin connection interrupted ({type(ex).__name__})") from None
            fetcher.sleep(2**attempt)
    raise RuntimeError("Raw download failed")


def provenance_url(value,fallback):
    try:
        p=urllib.parse.urlsplit(str(value))
        if p.scheme not in ("http","https") or not p.hostname or p.username or p.password:
            return fallback.split("?",1)[0]
        safe_query=urllib.parse.urlencode([(k,v) for k,v in urllib.parse.parse_qsl(p.query) if k=="oldid" and v.isdigit()])
        return urllib.parse.urlunsplit(p._replace(query=safe_query,fragment=""))[:2000]
    except ValueError:
        return fallback.split("?",1)[0]


def clean_text(text):
    text=unicodedata.normalize("NFC",str(text)).replace("\ufeff","").replace("\x00","")
    text="\n".join(" ".join(line.split()) for line in text.splitlines())
    return re.sub(r"\n{3,}","\n\n",text).strip()


def wiki_records(path,item):
    import mwparserfromhell
    with bz2.open(path,"rb") as f:
        # Keep only one page tree in memory, releasing completed XML siblings.
        context=ET.iterparse(f,events=("start","end"))
        _,root=next(context)
        site_base=""
        for action,page in context:
            if action!="end":continue
            local=page.tag.rsplit("}",1)[-1]
            if local=="siteinfo":
                site_base=page.findtext("{*}base","")
                continue
            if local!="page":continue
            ns=page.find("{*}ns")
            rev=page.find("{*}revision")
            if ns is not None and ns.text=="0" and page.find("{*}redirect") is None and rev is not None:
                title=page.findtext("{*}title","")
                page_id=page.findtext("{*}id","")
                rev_id=rev.findtext("{*}id","")
                text=rev.findtext("{*}text","") or rev.findtext(".//{*}text","")
                if text and len(text)<=MAX_RECORD:
                    code=mwparserfromhell.parse(text)
                    for tag in list(code.filter_tags()):
                        if str(tag.tag).lower() in {"ref","gallery","math","table","syntaxhighlight","score"}:
                            try: code.remove(tag)
                            except ValueError:pass
                    for link in list(code.filter_wikilinks()):
                        if re.match(r"(?i)^(file|image|datei|bild|category|kategorie):",str(link.title)):
                            try:code.remove(link)
                            except ValueError:pass
                    body=clean_text(code.strip_code(normalize=True,collapse=True))
                    if body:
                        yield {"text":title+"\n\n"+body,"document_id":page_id+":"+rev_id,"title":title,
                               "revision":rev_id,"source":item.get("wiki","")+"@"+item.get("snapshot",""),
                               "source_url":urllib.parse.urljoin(site_base,"/w/index.php?oldid="+rev_id) if site_base and rev_id else item["url"]}
            root.clear()


def records(path,item):
    fmt=item["format"]
    if fmt=="wiki-xml.bz2":
        yield from wiki_records(path,item);return
    if fmt=="parquet":
        import pyarrow.parquet as pq
        pf=pq.ParquetFile(path)
        fields=[k for k in (item["text_field"],"id","title","language","license","url","source","subset") if k in pf.schema_arrow.names]
        if item["text_field"] not in fields:raise ValueError("Parquet text field missing")
        for batch in pf.iter_batches(batch_size=64,columns=fields):
            for row in batch.to_pylist():
                value=row.get(item["text_field"])
                if isinstance(value,str): yield {**row,"text":value}
        return
    opener=gzip.open if fmt.endswith(".gz") else bz2.open if fmt.endswith(".bz2") else open
    with opener(path,"rt",encoding="utf-8-sig",errors="replace") as f:
        if fmt.startswith("csv"):
            reader=csv.DictReader(f)
            if item["text_field"] not in (reader.fieldnames or []):raise ValueError("CSV text column missing")
            for row in reader:
                if isinstance(row.get(item["text_field"]),str):yield {**row,"text":row[item["text_field"]]}
        elif fmt.startswith("jsonl"):
            while True:
                line=f.readline(MAX_RECORD+1)
                if not line:break
                if len(line)>MAX_RECORD:
                    while line and not line.endswith("\n"): line=f.readline(MAX_RECORD+1)
                    continue
                try:row=json.loads(line)
                except ValueError:continue
                if isinstance(row,dict) and isinstance(row.get(item["text_field"]),str):
                    yield {**row,"text":row[item["text_field"]]}
        elif fmt=="gutenberg":
            inside=False;block=[]
            for line in f:
                if line.strip().startswith("*** START OF "):inside=True;continue
                if line.strip().startswith("*** END OF ") and inside:break
                if inside:
                    block.append(line)
                    if sum(map(len,block))>=32768:
                        yield {"text":"".join(block)};block=[]
            if block:yield {"text":"".join(block)}
        else:
            while True:
                chunk=f.read(256*1024)
                if not chunk:break
                yield {"text":chunk}


def build(spec, job_dir, cache_dir, *, progress=lambda **kw:None, cancelled=lambda:False, fetcher_factory=Fetcher, planned_items=None, claim=None):
    spec=validate_spec(spec)
    job_dir,cache_dir=Path(job_dir),Path(cache_dir)
    job_dir.mkdir(parents=True,exist_ok=True);cache_dir.mkdir(parents=True,exist_ok=True)
    raw_dir=job_dir.parent/"raw"
    # Checkpointed raw inputs resume across attempts. Rebuilding the clean
    # corpus from immutable raw inputs is deterministic and never imports twice.
    db=sqlite3.connect(job_dir/"dedup.sqlite")
    db.execute("CREATE TABLE IF NOT EXISTS seen (sha TEXT PRIMARY KEY)")
    db.execute("DELETE FROM seen")
    tiles=[];total=0;docs=0;dup=0;origin=[];source_reports=[];seen_origins=set()
    fh=None;raw_fh=None;tmp=None;file_bytes=0;encoded_bytes=0;group=None;tile_docs=0
    def flush():
        nonlocal fh,raw_fh,tmp,file_bytes,encoded_bytes,tile_docs,group
        if fh is None:return
        fh.close();raw_fh.close();fh=None;raw_fh=None
        digest,n=hash_file(tmp)
        if not n or n>registry.MAX_TILE_BYTES:raise ValueError("Prepared tile exceeds registry limit")
        target=cache_dir/digest
        if target.exists() and hash_file(target)==(digest,n):tmp.unlink()
        else:os.replace(tmp,target)
        tiles.append({"url":"tns://prepared/"+digest,"sha256":digest,"size_bytes":n,"format":"jsonl.gz",
                      "license":group[0],"language":group[1],"document_id":"tile-"+digest[:16]})
        progress(phase="tile_ready",clean_bytes=total,documents=docs,tiles=len(tiles),duplicates=dup)
        tmp=None;file_bytes=0;encoded_bytes=0;tile_docs=0;group=None
    def candidate(row,item,raw_sha):
        lang=language_code(row.get("language") or item["language"])
        if item.get("strict_document_license"):
            import german_commons
            license_=german_commons.document_license(row.get("license"))
            if row.get("source") != item.get("source_name"):raise ValueError("Publisher document source differs from pinned shard")
        else:license_=str(row.get("license") or item["license"]).lower().strip()
        if license_ not in OPEN_LICENSES or (spec["language"] and lang!=spec["language"]):return
        body=clean_text(row["text"])
        if len(body)<100 or len(body)>MAX_RECORD-8192:return
        digest=hashlib.sha256(body.encode()).hexdigest()
        n=len(body.encode("utf-8"))
        rowid=str(row.get("document_id") or row.get("id") or item["document_id"]+":"+digest[:16])[:300]
        if item.get("strict_document_license"):rowid=(item["source_name"]+":"+rowid)[:300]
        doc={"text":body,"id":rowid,"document_id":rowid,"language":lang or "unknown","license":license_,
             "source_url":provenance_url(row.get("source_url") or row.get("url") or item["url"],item["url"]),
             "source_sha256":raw_sha,"title":str(row.get("title",""))[:300],"revision":str(row.get("revision") or item.get("revision",""))[:100],
             "origin_verification":row.get("origin_verification","full-file"),"attribution":str(row.get("attribution") or item.get("attribution",""))[:300]}
        return digest,n,(license_,lang or "unknown"),doc
    def write_candidate(c):
        nonlocal fh,raw_fh,tmp,file_bytes,encoded_bytes,tile_docs,group,total,docs,dup
        digest,n,g,doc=c
        encoded=(json.dumps(doc,ensure_ascii=False,separators=(",",":"))+"\n").encode()
        if fh is not None and (g!=group or file_bytes+n>spec["tile_bytes"] or encoded_bytes+len(encoded)>256*CHUNK):flush()
        if fh is None:
            fd,name=tempfile.mkstemp(dir=job_dir,prefix="tile-");os.close(fd);tmp=Path(name)
            raw_fh=tmp.open("wb");fh=gzip.GzipFile(filename="",mode="wb",fileobj=raw_fh,mtime=0);group=g
        fh.write(encoded)
        encoded_bytes+=len(encoded);file_bytes+=n;total+=n;docs+=1;tile_docs+=1
        if docs%1000==0:
            db.commit();progress(phase="clean",clean_bytes=total,documents=docs,duplicates=dup,tiles=len(tiles))
    pending=[];pending_bytes=0
    raw_used=0; raw_limit=spec.get("max_download_bytes")
    def flush_pending():
        nonlocal pending_bytes,dup
        if not pending:return
        if cancelled():raise InterruptedError("Corpus build cancelled")
        accepted=claim([[c[0],c[1]] for c in pending]) if claim else [True]*len(pending)
        if len(accepted)!=len(pending):raise ValueError("Invalid deduplication response")
        for c,ok in zip(pending,accepted):
            if ok:write_candidate(c)
            else:dup+=1
        pending.clear();pending_bytes=0
    def add(row,item,raw_sha,quota):
        nonlocal pending_bytes,dup
        c=candidate(row,item,raw_sha)
        if c is None:return
        if not db.execute("INSERT OR IGNORE INTO seen VALUES (?)",(c[0],)).rowcount:
            dup+=1;return
        pending.append(c);pending_bytes+=c[1]
        if len(pending)>=256 or pending_bytes>=8*CHUNK or total+pending_bytes>=quota:
            flush_pending()
    try:
        weights=sum(x["weight"] for x in spec["sources"])
        cumulative=0.0
        for source_idx,source in enumerate(spec["sources"]):
            cumulative+=source["weight"]
            quota=min(spec["target_bytes"],int(spec["target_bytes"]*cumulative/weights))
            before=total
            if source["kind"]=="german-commons":
                import german_commons
                fetcher=german_commons.HubFetcher() if fetcher_factory is Fetcher else fetcher_factory(source_hosts(source))
                if planned_items is not None:
                    pinned={i["url"]:i for i in german_commons.files(source)}
                    if any(pinned.get(i.get("url"))!=i for i in planned_items[source_idx]):raise ValueError("German Commons task differs from bundled pinned manifest")
            else:fetcher=fetcher_factory(source_hosts(source))
            if source.get("download_auth") and source.get("auth_env"):
                token=os.environ.get(source["auth_env"],"")
                if token:
                    fetcher.auth_host=url_host(source["index_url"])
                    fetcher.download_headers={"Authorization":"Bearer "+token}
            discovery=iter(planned_items[source_idx]) if planned_items is not None else discover_source(source,fetcher)
            progress(phase="discover",clean_bytes=total,source=source.get("wiki") or source.get("repo_id") or source.get("index_url"))
            for item in discovery:
                if cancelled():raise InterruptedError("Corpus build cancelled")
                if total>=quota:break
                if spec["language"] and item["language"] and item["language"]!=spec["language"]:continue
                if item["format"]=="inline":
                    sha=item["index_sha256"]
                    k=(item["url"],sha)
                    if k not in seen_origins:
                        origin.append({"url":item["url"],"sha256":sha,"publisher_verified":False,"size_bytes":item["index_bytes"],"license":item["license"],"snapshot":"observed-index-page"})
                        seen_origins.add(k)
                    add(item["row"],item,sha,quota)
                    continue
                if item["format"]=="hf-parquet":
                    import hf_corpus
                    limit=raw_limit if raw_limit is not None else min(MAX_RAW,max(128*CHUNK,quota*8))
                    remaining=limit-raw_used
                    if remaining<65536:break
                    with hf_corpus.RangeReader(item,remaining,cancelled=cancelled,progress=progress,cache_dir=raw_dir/"hf_ranges") as reader:
                        try:
                            for row in hf_corpus.records(reader,item):
                                if cancelled():raise InterruptedError("Corpus build cancelled")
                                if not registry.matches_filters({**row,"language":language_code(row.get("language") or item["language"]),
                                    "license":row.get("license") or item["license"]},source.get("filters",{})):continue
                                add(row,item,item["sha256"],quota)
                                if total>=quota:break
                        except hf_corpus.DownloadLimit:
                            progress(phase="download_limit",message="Source download budget reached")
                        finally:
                            raw_used+=reader.received
                    origin.append({"url":item["url"],"sha256":item["sha256"],"publisher_verified":False,
                                   "verification":"revision-pinned-range","downloaded_bytes":reader.received,
                                   "size_bytes":item["size_bytes"],"license":item["license"],"snapshot":item["snapshot"]})
                    flush_pending()
                    if raw_used>=limit:break
                    continue
                if raw_limit is not None and (item.get("size_bytes") is not None and item["size_bytes"]>raw_limit-raw_used):
                    progress(phase="download_limit",message="Origin file exceeds remaining download budget")
                    continue
                try:
                    raw,sha=download(item,raw_dir,fetcher,progress,cancelled,max_bytes=None if raw_limit is None else raw_limit-raw_used)
                except DownloadBudgetExceeded as ex:
                    raw_used+=ex.consumed
                    progress(phase="download_limit",message=str(ex),downloaded_bytes=raw_used)
                    if ex.consumed:break
                    # Header/cache size rejected before a data transfer. Another
                    # smaller selected resource may still fit the budget.
                    continue
                raw_used+=raw.stat().st_size
                origin.append({"url":item["url"],"sha256":sha,"publisher_verified":bool(item.get("sha256")),
                               "size_bytes":raw.stat().st_size,"license":item["license"],"snapshot":item.get("snapshot"),"index_sha256":item.get("index_sha256"),"attribution":item.get("attribution","")})
                progress(phase="clean",clean_bytes=total,url=item["url"],documents=docs)
                for row in records(raw,item):
                    if cancelled():raise InterruptedError("Corpus build cancelled")
                    add(row,item,sha,quota)
                    if total>=quota:break
            flush_pending()
            source_reports.append({"source":source.get("wiki") or source.get("repo_id") or source.get("index_url"),"clean_bytes":total-before})
            if total>=spec["target_bytes"]:break
        flush()
        db.commit()
        if not tiles and planned_items is None:raise ValueError("No eligible text found; check language, license and data format")
        if len(tiles)>1024:raise ValueError("Too many prepared tiles; increase tile size or reduce source fragmentation")
        result={"clean_bytes":total,"target_bytes":spec["target_bytes"],"documents":docs,"duplicates":dup,"tiles":len(tiles),
                "complete":total>=spec["target_bytes"],"downloaded_bytes":raw_used,"origins":origin,"sources":source_reports,
                "source":{"provider":"bulk","repo_id":"tns/prepared-"+job_dir.name,"config":"clean-v1","split":"train",
                          "text_field":"text","revision":job_dir.name,"weight":1.0,"tiles":tiles}}
        if tiles:registry.validate_source(result["source"])
        atomic_json(job_dir/"result.json",result)
        return result
    finally:
        if fh is not None:fh.close()
        if raw_fh is not None:raw_fh.close()
        if tmp is not None:tmp.unlink(missing_ok=True)
        db.close()
