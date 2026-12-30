"""Static HTTPS file lists -> verified, bounded JSONL tiles."""
from __future__ import annotations
import bz2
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
import tempfile
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from corpus_store import hash_file, MAX_TILE_BYTES, MAX_DOC_CHARS

# Reference configuration only; custom lists retain their own explicit host policy.
REFERENCE_ROOT="https://raw.githubusercontent.com/H5N3RG/TensorNets/main/samples/"
DEFAULT_LIST=REFERENCE_ROOT+"common-pile.urls.txt"
CODE_LIST=REFERENCE_ROOT+"common-pile-code.urls.txt"
FULL_CODE_LIST=REFERENCE_ROOT+"common-pile-code-full.urls.txt"
DEV_LIST=REFERENCE_ROOT+"common-pile-dev.urls.txt"
REFERENCE_LISTS=frozenset((DEFAULT_LIST,CODE_LIST,FULL_CODE_LIST,DEV_LIST))
DEFAULT_DOWNLOAD_HOSTS=("modelscope.cn","cdn-lfs-cn-1.modelscope.cn")

# New jobs pin a distinct, lossless preprocessing contract. Legacy receipts
# without a mode can still resume byte-for-byte with compatible old workers.
VERBATIM_MODE="verbatim-v1"
VERBATIM_PROTOCOL=10

def reference_source():
    return {"manifest_url":DEFAULT_LIST,"download_hosts":list(DEFAULT_DOWNLOAD_HOSTS),
            "code_manifest_url":CODE_LIST,"full_code_manifest_url":FULL_CODE_LIST,
            "dev_manifest_url":DEV_LIST,"text_mode":VERBATIM_MODE,"worker_protocol":VERBATIM_PROTOCOL}
MAX_RECORD=64*1024**2
CHUNK=1024**2
TRANSIENT=(408,429,500,502,503,504)

def allowed_hosts(spec):
    return {url_host(spec["manifest_url"]),*spec.get("download_hosts",[])} | {
        h.strip().lower() for h in os.environ.get("TN_CORPUS_ALLOWED_HOSTS","").split(",") if h.strip()}

def retry_delay(headers):
    raw=headers.get("Retry-After") if headers else None
    if not raw:return 60
    try:delay=float(raw)
    except (ValueError,TypeError):
        try:delay=(parsedate_to_datetime(raw)-datetime.now(timezone.utc)).total_seconds()
        except (ValueError,TypeError,OverflowError):delay=60
    if not math.isfinite(delay) or delay>7*86400:return None
    return max(60,math.ceil(delay))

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

def url_host(url):
    if not isinstance(url,str) or len(url)>4096 or any(ord(c)<33 for c in url):
        raise ValueError("Invalid catalog URL")
    p = urllib.parse.urlsplit(url)
    if p.scheme != "https" or not p.hostname or p.username or p.password or p.fragment or p.port not in (None,443):
        raise ValueError("Catalog URLs must use HTTPS without embedded credentials or custom ports")
    if any(re.fullmatch(r"(?i)(token|access[_-]?token|auth[_-]?token|secret|client[_-]?secret|password|api[_-]?key|signature|credential|x-amz-.*)",k) for k,_ in urllib.parse.parse_qsl(p.query)):
        raise ValueError("Credentials are not supported in source URLs")
    return p.hostname.lower()


def validate_spec(raw):
    if not isinstance(raw,dict):raise ValueError("Corpus request must be an object")
    if set(raw)-{"manifest_url","target_bytes","max_download_bytes","contains","worker","tile_bytes","download_hosts","text_mode"}:
        raise ValueError("Use the static URL-list corpus contract; old corpus descriptors are not supported")
    url=raw.get("manifest_url",DEFAULT_LIST)
    url_host(url)
    hosts=raw.get("download_hosts",[])
    if not isinstance(hosts,list) or any(not isinstance(h,str) or not re.fullmatch(r"[a-zA-Z0-9.-]{1,253}",h) for h in hosts):
        raise ValueError("Download hosts must be explicit public hostnames")
    hosts=sorted({h.lower() for h in hosts} | (set(DEFAULT_DOWNLOAD_HOSTS) if url in REFERENCE_LISTS else set()))
    target=raw.get("target_bytes",64_000_000)
    if target is not None and (type(target) is not int or target<1024):raise ValueError("Invalid clean-byte budget")
    budget=raw.get("max_download_bytes",None if target is None else max(512*CHUNK,target*8))
    if budget is not None and (type(budget) is not int or budget<CHUNK):raise ValueError("Invalid raw-byte budget")
    tile=raw.get("tile_bytes",64*CHUNK if target is None else max(CHUNK,min(64*CHUNK,(target+15)//16)))
    if type(tile) is not int or not CHUNK<=tile<=64*CHUNK:raise ValueError("Invalid tile chunk size")
    contains=raw.get("contains","")
    if not isinstance(contains,str) or len(contains)>200:raise ValueError("Invalid file path filter")
    worker=raw.get("worker")
    if worker is not None and (not isinstance(worker,str) or len(worker)>80):raise ValueError("Invalid worker")
    out={"manifest_url":url,"target_bytes":target,"max_download_bytes":budget,"tile_bytes":tile,"contains":contains,"worker":worker,"download_hosts":hosts}
    if "text_mode" in raw:
        if raw["text_mode"]!=VERBATIM_MODE:raise ValueError("Unsupported text preservation mode")
        out["text_mode"]=VERBATIM_MODE
    return out

def decode_list(raw,spec):
    """One URL per line, optionally followed by publisher SHA-256 and exact bytes."""
    result=[];seen=set()
    for line in raw.decode("utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):continue
        parts=line.split()
        if len(parts) not in (1,3):raise ValueError("Expected URL or URL SHA256 bytes")
        url=parts[0]
        if url_host(url) not in allowed_hosts(spec):raise ValueError("Unapproved file-list host")
        if url in seen or spec["contains"] not in urllib.parse.unquote(urllib.parse.urlsplit(url).path):continue
        seen.add(url)
        path=urllib.parse.urlsplit(url).path.lower()
        if not path.endswith((".txt",".jsonl",".json.gz",".jsonl.gz",".jsonl.zst",".txt.gz",".jsonl.bz2")):
            raise ValueError(f"Unsupported file format in selected URL list: {path[-100:]}")
        sha,size=("",None) if len(parts)==1 else (parts[1].lower(),int(parts[2]))
        if sha and (not re.fullmatch(r"[a-f0-9]{64}",sha) or size<=0):raise ValueError("Invalid publisher checksum/size")
        result.append({"url":url,"sha256":sha,"size_bytes":size})
    if not result:raise ValueError("URL list has no matching supported files")
    return result

class _Redirect(urllib.request.HTTPRedirectHandler):
    def __init__(self, fetcher):
        self.fetcher=fetcher
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        self.fetcher.check(newurl)
        r=super().redirect_request(req,fp,code,msg,headers,newurl)
        if r and url_host(newurl)!=url_host(req.full_url):
            r.remove_header("Authorization")
            # Range and If-Range are needed for resumed downloads at approved
            # CDN origins. The received range and final digest are still checked.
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

    def index(self,url):
        try:
            with self.open(url) as f:
                return f.read()
        except urllib.error.HTTPError as ex:
            if ex.code in TRANSIENT:defer_http(url,ex)
            raise ValueError(f"Manifest HTTP {ex.code}") from None
        except (urllib.error.URLError,TimeoutError,ConnectionError,socket.gaierror,http.client.HTTPException):
            raise SourceDeferred(url,"Manifest connection unavailable") from None
class SourceDeferred(Exception):
    """Retryable origin failure. The scheduler, not a blocking worker, waits."""
    def __init__(self,url,message,delay=60,status=None):
        super().__init__(message)
        self.host=url_host(url)
        self.delay=max(60,math.ceil(delay))
        self.status=status


def defer_http(url,ex):
    wait=retry_delay(ex.headers)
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
    key=hashlib.sha256(json.dumps(identity).encode()).hexdigest()
    dest=raw_dir/key
    meta=raw_dir/(key+".json")
    part=raw_dir/(key+".part")
    pmeta=raw_dir/(key+".part.json")
    expected=item.get("sha256") or ""
    size=item.get("size_bytes")
    cap=max_bytes
    if cap is not None and (cap<=0 or (size is not None and size>cap)):raise DownloadBudgetExceeded(f"Origin size {size} bytes exceeds remaining download budget {cap} bytes")
    if dest.is_file() and meta.is_file():
        saved=json.loads(meta.read_text())
        digest,n=hash_file(dest)
        if saved.get("sha256")==digest and saved.get("size_bytes")==n and (not expected or expected==digest) and (size is None or n==size):
            if cap is not None and n>cap:raise DownloadBudgetExceeded("Cached origin exceeds remaining download budget")
            progress(phase="raw_cache",url=item["url"],downloaded_bytes=n)
            return dest,digest
    if size is not None and shutil.disk_usage(raw_dir).free < max(0,size-(part.stat().st_size if part.exists() else 0))+64*CHUNK:
        raise OSError("Insufficient disk space for raw artifact")
    for attempt in range(1):
        if cancelled(): raise InterruptedError("Corpus build cancelled")
        offset=part.stat().st_size if part.exists() else 0
        if cap is not None and offset>cap:raise DownloadBudgetExceeded("Partial origin exceeds remaining download budget")
        old=json.loads(pmeta.read_text()) if pmeta.is_file() else {}
        validator=old.get("etag") or old.get("last_modified")
        if validator and validator.startswith("W/"):validator=old.get("last_modified")
        if offset and not (expected or validator):
            offset=0
        headers={}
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
                    if not expected and validator and validator not in (response.headers.get("ETag"),response.headers.get("Last-Modified")):
                        part.unlink(missing_ok=True);pmeta.unlink(missing_ok=True)
                        raise SourceDeferred(item["url"],"Origin validator changed during partial download")
                    total=int(match.group(3))
                elif status==200:
                    offset=0
                    total=int(response.headers["Content-Length"]) if response.headers.get("Content-Length","").isdigit() else size
                else:
                    raise ValueError(f"Unexpected origin status {status}")
                if size is not None and total is not None and total!=size:
                    raise ValueError("Origin length differs from catalog")
                if cap is not None and total is not None and total>cap:raise DownloadBudgetExceeded(f"Origin size {total} bytes exceeds remaining download budget {cap} bytes")
                atomic_json(pmeta,{"etag":response.headers.get("ETag"),"last_modified":response.headers.get("Last-Modified")})
                count=offset;last=0
                with part.open("ab" if offset else "wb") as out:
                    while True:
                        if cancelled(): raise InterruptedError("Corpus build cancelled")
                        if cap is not None and count>=cap:
                            if total is not None and count==total:break
                            # Unknown-length responses cannot be probed beyond
                            # the budget; conservatively stop at its boundary.
                            raise DownloadBudgetExceeded("Origin reached remaining download budget",count)
                        chunk=response.read(CHUNK if cap is None else min(CHUNK,cap-count))
                        if not chunk:break
                        count+=len(chunk)
                        if cap is not None and count>cap:raise DownloadBudgetExceeded("Origin exceeded remaining download budget",count)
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
            if ex.code not in TRANSIENT:raise ValueError(f"Origin HTTP {ex.code}") from None
            defer_http(item["url"],ex)
        except (urllib.error.URLError,TimeoutError,ConnectionError, socket.gaierror,http.client.HTTPException) as ex:
            raise SourceDeferred(item["url"],f"Origin connection interrupted ({type(ex).__name__})") from None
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


def _legacy_clean_text(text):
    """Existing persisted pre-verbatim jobs only. Never used for new acquisitions."""
    text=unicodedata.normalize("NFC",str(text)).replace("\ufeff","").replace("\x00","")
    text="\n".join(" ".join(line.split()) for line in text.splitlines())
    return re.sub(r"\n{3,}","\n\n",text).strip()



def records(path,item,*,verbatim=False):
    urlpath=urllib.parse.urlsplit(item["url"]).path.lower()
    def read(f):
        if not urlpath.endswith((".jsonl",".jsonl.gz",".json.gz",".jsonl.zst",".jsonl.bz2")):
            # Plain text is chunked by bounded reads, not by short lines:
            # prose, poetry and non-Latin text are all retained.
            while True:
                text=f.read(4096)
                if not text:break
                yield {"text":text,"license":"unknown","source_url":item["url"]}
            return
        while True:
            line=f.readline(MAX_RECORD+1)
            if not line:break
            if len(line)>MAX_RECORD:
                raise ValueError("JSONL record exceeds decoder safety bound; split the source record explicitly")
            if not line.strip():continue
            row=json.loads(line)
            text=row.get("text",row.get("raw_content")) if isinstance(row,dict) else None
            if not isinstance(text,str):raise ValueError("JSONL requires text or raw_content")
            # Both common JSONL metadata conventions, without provider-specific logic.
            meta={**row}
            for key in ("meta","metadata"):
                if isinstance(row.get(key),dict):
                    meta.update(row[key])
            provenance={}
            for key,limit in (("author",300),("title",500),("source",200),("provenance",500)):
                value=meta.get(key)
                if isinstance(value,str):
                    # URL-shaped provenance must not preserve signed query parameters.
                    provenance[key]=provenance_url(value,item["url"]) if value.startswith(("http://","https://")) else value[:limit]
            # Bound internal document records independently of dataset size.
            for off in range(0,len(text),MAX_DOC_CHARS//8):
                yield {**provenance,"text":text[off:off+MAX_DOC_CHARS//8],"id":str(row.get("id",meta.get("id","")))[:300],
                       "record_offset":off,"license":str(meta.get("license","unknown"))[:150],
                       "source_url":provenance_url(meta.get("url") or item["url"],item["url"])}
    if urlpath.endswith(".zst"):
        import zstandard
        with open(path,"rb") as raw,zstandard.ZstdDecompressor().stream_reader(raw) as stream,io.TextIOWrapper(stream,encoding="utf-8",newline="" if verbatim else None) as f:yield from read(f)
    else:
        opener=gzip.open if urlpath.endswith(".gz") else bz2.open if urlpath.endswith(".bz2") else open
        with opener(path,"rt",encoding="utf-8",newline="" if verbatim else None) as f:yield from read(f)

def build(spec, job_dir, cache_dir, *, items, progress=lambda **kw:None,cancelled=lambda:False,before_download=lambda item:None,fetcher_factory=Fetcher):
    spec=validate_spec(spec)
    job=Path(job_dir);cache=Path(cache_dir);job.mkdir(parents=True,exist_ok=True);cache.mkdir(parents=True,exist_ok=True)
    raw_dir=job.parent/"raw"
    fetcher=fetcher_factory(allowed_hosts(spec))
    total=docs=used=0;tiles=[];origins=[];cursor=0;skipped=0
    receipt=job/"progress.json"
    plan_hash=hashlib.sha256(json.dumps({"items":items,"spec":spec},sort_keys=True).encode()).hexdigest()
    if receipt.exists():
        saved=json.loads(receipt.read_text())
        if saved.get("plan_hash")!=plan_hash:raise ValueError("Worker file plan changed")
        total,docs,used,cursor=(saved[k] for k in ("clean_bytes","documents","downloaded_bytes","cursor"))
        tiles=saved["tiles"];origins=saved["origins"];skipped=saved.get("skipped",0)
        from corpus_store import validate_tiles,_verify_file
        if not all(_verify_file(cache/t["sha256"],t) for t in validate_tiles(tiles)):raise ValueError("Saved prepared tile cache is damaged")
    progress(phase="resume" if cursor else "start",clean_bytes=total,documents=docs,tiles=len(tiles),raw_bytes=used,files_done=cursor,files_total=len(items))
    def record_progress():
        atomic_json(receipt,{"plan_hash":plan_hash,"cursor":cursor,"skipped":skipped,"clean_bytes":total,"documents":docs,"downloaded_bytes":used,"tiles":tiles,"origins":origins})
        progress(phase="file_saved",clean_bytes=total,documents=docs,tiles=len(tiles),raw_bytes=used,files_done=cursor,files_total=len(items))
    f=out=tmp=None;file_bytes=0
    def flush():
        nonlocal f,out,tmp,file_bytes
        if f is None:return
        f.close();out.close();f=out=None
        digest,n=hash_file(tmp)
        if n>MAX_TILE_BYTES:raise ValueError("Prepared tile exceeds size limit")
        os.replace(tmp,cache/digest);tmp=None
        tiles.append({"url":"tns://prepared/"+digest,"sha256":digest,"size_bytes":n,"format":"jsonl.gz"})
        file_bytes=0
        progress(phase="tile_ready",clean_bytes=total,documents=docs,tiles=len(tiles))
    try:
        for index,item in enumerate(items[cursor:],start=cursor):
            if cancelled():raise InterruptedError("Corpus acquisition cancelled")
            if spec["target_bytes"] is not None and total>=spec["target_bytes"]:break
            remaining=None if spec["max_download_bytes"] is None else spec["max_download_bytes"]-used
            if remaining is not None and remaining<=0:break
            if remaining is not None and item.get("size_bytes") and item["size_bytes"]>remaining:
                progress(phase="budget_skip",url=item["url"],message=f"Origin size {item['size_bytes']} bytes exceeds remaining download budget {remaining} bytes");skipped+=1;cursor=index+1;record_progress();continue
            before_download(item)
            try:path,sha=download(item,raw_dir,fetcher,progress,cancelled,max_bytes=remaining)
            except DownloadBudgetExceeded as ex:
                progress(phase="budget_skip",url=item["url"],message=str(ex))
                used+=ex.consumed
                skipped+=1;cursor=index+1;record_progress()
                if ex.consumed:break
                continue
            used+=path.stat().st_size
            origins.append({"url":item["url"],"sha256":sha,"size_bytes":path.stat().st_size,"publisher_verified":bool(item.get("sha256"))})
            verbatim=spec.get("text_mode")==VERBATIM_MODE
            for row in records(path,item,verbatim=verbatim):
                if cancelled():raise InterruptedError("Corpus acquisition cancelled")
                body=row["text"] if verbatim else _legacy_clean_text(row["text"])
                # Only discard empty/whitespace-only records. Preserve every
                # character of retained text including tabs and line endings.
                if not body.strip():continue
                n=len(body.encode("utf-8"))
                if f is not None and file_bytes+n>spec["tile_bytes"]:flush()
                if f is None:
                    fd,name=tempfile.mkstemp(dir=job,prefix=".tile-");os.close(fd);tmp=Path(name);out=tmp.open("wb");f=gzip.GzipFile(filename="",fileobj=out,mode="wb",mtime=0)
                doc={**row,"text":body,"origin_url":item["url"],"source_sha256":sha}
                f.write((json.dumps(doc,ensure_ascii=False,separators=(",",":"))+"\n").encode())
                total+=n;file_bytes+=n;docs+=1
                if spec["target_bytes"] is not None and total>=spec["target_bytes"]:break
            flush();cursor=index+1;record_progress()
        flush()
        complete=bool(tiles) and (cursor==len(items) and not skipped if spec["target_bytes"] is None else total>=spec["target_bytes"])
        return {"clean_bytes":total,"documents":docs,"tiles":tiles,"origins":origins,"downloaded_bytes":used,"files_done":cursor,"files_total":len(items),"complete":complete,**({"text_mode":VERBATIM_MODE} if spec.get("text_mode")==VERBATIM_MODE else {})}
    finally:
        if f:f.close()
        if out:out.close()
        if tmp:tmp.unlink(missing_ok=True)
