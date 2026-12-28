"""Anonymous, bounded discovery for portable ML manifests and CKAN catalogues.

No JSON-LD context lookup, executable transforms, credential forwarding, or
automatic downloading from new hosts. Discovery and acquisition are separate.
"""
from __future__ import annotations

import hashlib
import fnmatch
import gzip
import io
import json
import re
import urllib.parse as u

import corpus_builder as cb

MAX_FILES = 8192
MAX_SELECTION = 256
FORMATS = {
    "text/plain": "text", "application/jsonl": "jsonl",
    "application/x-ndjson": "jsonl", "application/ndjson": "jsonl",
    "application/parquet": "parquet", "application/x-parquet": "parquet",
    "text/csv": "csv", "csv": "csv", "txt": "text", "text": "text",
    "jsonl": "jsonl", "ndjson": "jsonl", "parquet": "parquet",
}
SUFFIXES = ((".jsonl.gz","jsonl.gz"),(".ndjson.gz","jsonl.gz"),
            (".jsonl.bz2","jsonl.bz2"),(".txt.gz","text.gz"),
            (".txt.bz2","text.bz2"),(".csv.gz","csv.gz"),
            (".parquet","parquet"),(".jsonl","jsonl"),(".ndjson","jsonl"),
            (".csv","csv"),(".txt","text"))
SHA = re.compile(r"[a-f0-9]{64}")


# Small, versioned bootstrap directory. These endpoints responded anonymously
# with the expected metadata shape on 2026-12-28. This is not a data allowlist,
# availability guarantee, licence assertion, or replacement for live inspection.
_SOURCE_INDEX = (
    ("gutenberg", "Gutenberg starter manifest",
     "https://raw.githubusercontent.com/H5N3RG/TensorNets/main/samples/gutenberg.croissant.json",
     "croissant", "", "Nine pinned public-domain-original texts; smoke test only."),
    ("govdata", "GovData (Germany)",
     "https://ckan.govdata.de/api/3/action/package_search",
     "ckan", "Korpus", "Search open government catalogue; inspect each dataset and its licence."),
    ("canada", "Open Government (Canada)",
     "https://open.canada.ca/data/en/api/3/action/package_search",
     "ckan", "corpus", "Search public metadata; datasets and licences vary."),
    ("uk", "data.gov.uk (United Kingdom)",
     "https://ckan.publishing.service.gov.uk/api/3/action/package_search",
     "ckan", "corpus", "Public catalogue; inspect each dataset and its licence."),
    ("commoncrawl", "Common Crawl December 2026",
     "https://data.commoncrawl.org/crawl-data/CC-MAIN-2026-51/croissant.json",
     "croissant", "", "Metadata example only: raw crawl is not an eligible open-licence corpus."),
)


def source_index():
    """Return local discovery hints, without initiating any network requests."""
    return {"kind": "source-index", "checked_on": "2026-12-28",
            "notice": "Metadata endpoints only. No live checks or licence approval. Inspect a URL to verify current metadata; choose eligible resources explicitly.",
            "sources": [{"id": id_, "title": title, "index_url": url,
                         "kind": kind, "query": query, "note": note}
                        for id_, title, url, kind, query, note in _SOURCE_INDEX]}


def local(value):
    return str(value or "").rsplit("/",1)[-1].rsplit("#",1)[-1].rsplit(":",1)[-1]


def license_code(value):
    if isinstance(value,dict):
        value=value.get("@id") or value.get("url") or value.get("identifier")
    if not isinstance(value,str):
        return ""
    v=value.lower().strip().rstrip("/")
    if v in cb.OPEN_LICENSES:return v
    aliases={"cc-zero":"cc0-1.0", "cc-by":"", "cc-by-sa":"",
             "odc-by":"odc-by-1.0"}
    if v in aliases:return aliases[v]
    p=u.urlsplit(v)
    if p.hostname in ("creativecommons.org","www.creativecommons.org"):
        m=re.fullmatch(r"/licenses/(by|by-sa)/(4\.0|3\.0)(?:/.*)?",p.path)
        if m:
            code="cc-"+m[1]+"-"+m[2]
            return code if code in cb.OPEN_LICENSES else ""
        m=re.fullmatch(r"/publicdomain/(zero|mark)/1\.0(?:/.*)?",p.path)
        if m:return "cc0-1.0" if m[1]=="zero" else "pdm-1.0"
    if p.hostname=="dcat-ap.de":
        m=re.fullmatch(r"/def/licenses/(cc-by|cc-by-sa|cc0)/(4\.0|3\.0|1\.0)",p.path)
        if m:
            code=m[1]+"-"+m[2]
            return code if code in cb.OPEN_LICENSES else ""
    if p.hostname=="opendatacommons.org" and p.path=="/licenses/by/1.0":
        return "odc-by-1.0"
    if p.hostname=="spdx.org" and p.path.startswith("/licenses/"):
        v=p.path.rsplit("/",1)[-1].removesuffix(".html")
        if v in cb.OPEN_LICENSES:return v
    return ""


def exact_size(value):
    if type(value) is int:return value if 0<value<=cb.MAX_RAW else None
    if isinstance(value,str):
        m=re.fullmatch(r"([0-9]+)(?: ?(?:B|bytes))?",value.strip(),re.I)
        if m:return exact_size(int(m[1]))
    # A display value such as 196.31 KiB is not an exact byte count.
    return None


def format_code(url,declared):
    if isinstance(declared,list):
        return next((result for d in declared if (result:=format_code(url,d))),"")
    if str(declared).lower()=="application/vnd.tensornets.gutenberg-text":return "gutenberg"
    path=u.urlsplit(url).path.lower()
    for suffix,fmt in SUFFIXES:
        if path.endswith(suffix):return fmt
    code=str(declared or "").lower().split(";")[0].strip()
    if u.urlsplit(code).hostname=="publications.europa.eu" and "/authority/file-type/" in code:
        code=code.rsplit("/",1)[-1]
    return FORMATS.get(code,"")


def checked_url(base,value):
    if not isinstance(value,str) or not value:return ""
    url=u.urljoin(base,value)
    try:cb.url_host(url)
    except ValueError:return ""
    return url


def lang_code(value):
    if isinstance(value,list):
        return lang_code(value[0]) if len(value)==1 else ""
    if isinstance(value,dict):value=value.get("alternateName") or value.get("@id") or ""
    if not isinstance(value,str):return ""
    value=local(value).lower().strip()
    code=cb.language_code(value)
    return code if re.fullmatch(r"[a-z]{2,3}",code) else ""


def file_entry(base, rid, title, raw_url, declared, license_, language, size, digest, text_field, *, detail="",attribution=""):
    url=checked_url(base,raw_url)
    fmt=format_code(url,declared) if url else ""
    sha=str(digest or "").lower()
    reason=detail or ("No public HTTPS file URL" if not url else
                     "No supported open license declared" if not license_ else
                     "Unsupported text file format" if not fmt else
                     "Invalid publisher SHA-256" if sha and not SHA.fullmatch(sha) else "")
    if type(size) is int and size>cb.MAX_RAW:
        reason="Artifact exceeds 64 GiB; choose a smaller shard"
    item={"url":url,"format":fmt,"license":license_,"language":language,
          "size_bytes":exact_size(size),"sha256":sha if SHA.fullmatch(sha) else "",
          "document_id":str(rid)[:300],"text_field":text_field,"attribution":str(attribution or "")[:300]}
    pin=hashlib.sha256(json.dumps(item,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()
    return {"id":str(rid)[:300],"title":str(title or rid)[:300],
            "host":cb.url_host(url) if url else "", "size_bytes":item["size_bytes"],
            "format":fmt or str(declared or "")[:100], "license":license_ or "unknown",
            "language":language,"eligible":not reason,"reason":reason,
            "pin":pin,"item":item}


def _croissant(doc,url,text_field):
    files=doc.get("distribution")
    if not isinstance(files,list) or len(files)>MAX_FILES:
        raise ValueError("Croissant distribution must be a bounded list (max 8192)")
    lic=license_code(doc.get("license"))
    lang=lang_code(doc.get("inLanguage"))
    out=[]
    for f in files:
        if not isinstance(f,dict):continue
        typ=f.get("@type")
        types={local(t) for t in (typ if isinstance(typ,list) else [typ])}
        rid=f.get("@id") or f.get("name") or f.get("contentUrl")
        if not isinstance(rid,str) or not rid:continue
        # A FileSet may refer to a compressed path index (or archive). It
        # does not by itself declare per-file checksums or document rights.
        if "FileSet" in types:
            file_lic=license_code(f["license"]) if "license" in f else lic
            contained=f.get("containedIn")
            obj=contained.get("fileObject",{}) if isinstance(contained,dict) else {}
            transform=contained.get("transform",{}) if isinstance(contained,dict) else {}
            ref=obj.get("@id") if isinstance(obj,dict) else None
            index=next((x for x in files if isinstance(x,dict) and x.get("@id")==ref),{}) if ref else {}
            idx_url=checked_url(url,index.get("contentUrl"))
            sha=str(index.get("sha256") or "").lower()
            gzip_index=idx_url.endswith(".gz") or index.get("encodingFormat")=="application/gzip"
            includes=f.get("includes","*")
            excludes=f.get("excludes",[])
            patterns=includes if isinstance(includes,list) else [includes]
            excludes=excludes if isinstance(excludes,list) else [excludes]
            # The Croissant 1.1 declarative readLines transform is the one
            # supported FileSet form: a verified, bounded list of URLs.
            safe=(isinstance(transform,dict) and transform.get("readLines") is True
                  and set(transform)<= {"readLines","unArchive"}
                  and idx_url and SHA.fullmatch(sha) and not index.get("containedIn")
                  and all(isinstance(p,str) and 0<len(p)<=512 for p in patterns+excludes)
                  and (not transform.get("unArchive") or gzip_index))
            declared=f.get("encodingFormat")
            fmt=format_code("",declared)
            if not fmt:
                for pattern in patterns:
                    if isinstance(pattern,str):
                        fmt=next((v for suffix,v in SUFFIXES if pattern.endswith(suffix)),"")
                        if fmt:break
            reason=("No supported open license declared" if not file_lic else
                    "Unsupported FileSet; expected checksummed plain/gzip readLines index" if not safe else
                    "Unsupported text file format" if not fmt else "")
            entry=file_entry(url,rid,f.get("name") or rid,idx_url,declared,file_lic,
                             lang_code(f.get("inLanguage")) or lang,index.get("contentSize"),sha,text_field,detail=reason or "FileSet")
            entry["item"].update(format=fmt,paths=True,gzip_index=bool(gzip_index),includes=patterns,excludes=excludes)
            entry["format"]="FileSet · "+(fmt or str(declared or "unknown"))
            entry["eligible"]=not reason
            entry["reason"]=reason
            entry["pin"]=hashlib.sha256(json.dumps(entry["item"],sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()
            out.append(entry)
            continue
        if "FileObject" not in types:continue
        file_lic=license_code(f["license"]) if "license" in f else lic
        out.append(file_entry(url,rid,f.get("name") or rid,f.get("contentUrl"),f.get("encodingFormat"),
                     file_lic,lang_code(f.get("inLanguage")) or lang,f.get("contentSize"),f.get("sha256"),text_field,
                     detail="Archive member is not a direct downloadable file" if f.get("containedIn") else "",attribution=f.get("creditText") or doc.get("creditText") or doc.get("citation")))
    return {"kind":"croissant","index_url":url,"title":str(doc.get("name") or "Croissant dataset")[:300],
            "files":out,"license":lic or "unknown"}


def _ckan(doc,url,text_field):
    result=doc.get("result")
    if doc.get("success") is not True or not isinstance(result,dict):
        raise ValueError("CKAN API returned an unsuccessful result")
    if isinstance(result.get("results"),list):
        datasets=[]
        for d in result["results"][:50]:
            if not isinstance(d,dict) or not isinstance(d.get("id"),str):continue
            show=ckan_url(url,"package_show",{"id":d["id"]})
            datasets.append({"id":d["id"][:300],"title":str(d.get("title") or d["id"])[:300],
                             "license":license_code(d.get("license_url")) or license_code(d.get("license_id")) or "unknown",
                             "index_url":show})
        params=dict(u.parse_qsl(u.urlsplit(url).query))
        start=int(params.get("start","0")) if str(params.get("start","0")).isdigit() else 0
        count=result.get("count",len(datasets))
        if type(count) is not int:count=len(datasets)
        return {"kind":"ckan-search","index_url":url,"datasets":datasets,"count":count,
                "next_url":ckan_url(url,"package_search",{**params,"start":start+25}) if start+25<count else "",
                "previous_url":ckan_url(url,"package_search",{**params,"start":max(0,start-25)}) if start else ""}
    resources=result.get("resources")
    if not isinstance(resources,list) or len(resources)>MAX_FILES:
        raise ValueError("CKAN package resources missing or exceed 8192")
    lic=license_code(result.get("license_url")) or license_code(result.get("license_id"))
    lang=lang_code(result.get("language"))
    out=[]
    for r in resources:
        if not isinstance(r,dict) or not isinstance(r.get("id"),str):continue
        resource_license=r.get("license_url") or r.get("license")
        rights=license_code(resource_license) if resource_license else lic
        # CKAN hash can be MD5 or an opaque value. Use only a declared SHA-256
        # (or a 64-hex digest in the general hash field).
        sha=r.get("sha256") or (r.get("hash") if SHA.fullmatch(str(r.get("hash") or "").lower()) else "")
        out.append(file_entry(url,r["id"],r.get("name"),r.get("url"),r.get("format"),
                   rights,lang_code(r.get("language")) or lang,r.get("size"),sha,text_field,attribution=r.get("licenseAttributionByText") or result.get("author")))
    return {"kind":"ckan","index_url":url,"title":str(result.get("title") or result.get("id") or "CKAN dataset")[:300],
            "files":out,"license":lic or "unknown"}


def ckan_url(base,action,params):
    p=u.urlsplit(base)
    path=re.sub(r"/api/(?:3/)?action(?:/.*)?$","",p.path.rstrip("/"))
    return u.urlunsplit(p._replace(path=path+"/api/3/action/"+action,query=u.urlencode(params),fragment=""))


def inspect(url,query="",text_field="text",*,fetcher=None):
    host=cb.url_host(url)
    if not isinstance(query,str) or len(query)>512:
        raise ValueError("Search query too long")
    if not isinstance(text_field,str) or not text_field or len(text_field)>256:
        raise ValueError("Invalid text field")
    p=u.urlsplit(url)
    dataset_page=re.fullmatch(r"(.*)/dataset/([^/]+)/?",p.path)
    if dataset_page:
        base=u.urlunsplit(p._replace(path=dataset_page[1],query=""))
        url=ckan_url(base,"package_show",{"id":u.unquote(dataset_page[2])})
    elif p.path in ("","/") or p.path.endswith("/") or p.path.rstrip("/").endswith(("/api/3/action","/api/action","/package_search","/dataset","/datasets")):
        params=dict(u.parse_qsl(p.query))
        params.update(rows="25")
        if query and query!=params.get("q"):
            params["q"]=query;params.pop("start",None)
        base=u.urlunsplit(p._replace(path=re.sub(r"/datasets?/?$","",p.path)))
        url=ckan_url(base,"package_search",params)
    f=fetcher or cb.Fetcher({host})
    data=f.index(url)
    doc=json.loads(data)
    if not isinstance(doc,dict):raise ValueError("Expected a JSON object; use Advanced for a custom index")
    if "success" in doc and "result" in doc:
        report=_ckan(doc,url,text_field)
    elif "distribution" in doc and ("conformsTo" in doc or "@context" in doc):
        report=_croissant(doc,url,text_field)
    else:raise ValueError("Unknown metadata format: use a Croissant JSON-LD URL, CKAN API, or Advanced mapping")
    if "files" in report:
        ids=[f["id"] for f in report["files"]]
        if len(set(ids))!=len(ids):raise ValueError("Duplicate catalogue resource identifier")
        report["eligible_count"]=sum(x["eligible"] for x in report["files"])
    return report


def preview(url,query="",text_field="text",*,fetcher=None,offset=0,limit=MAX_SELECTION):
    if type(offset) is not int or not 0 <= offset <= MAX_FILES:
        raise ValueError("Invalid metadata page offset")
    if type(limit) is not int or not 1 <= limit <= MAX_SELECTION:
        raise ValueError("Invalid metadata page size")
    result=inspect(url,query,text_field,fetcher=fetcher)
    key = "files" if "files" in result else ("datasets" if "datasets" in result else "")
    if key:
        rows = result[key]
        total = len(rows)
        if offset or total > limit:
            result["file_count" if key == "files" else "page_dataset_count"] = total
            result[key] = rows[offset:offset+limit]
            result["offset"] = offset
            result["next_offset"] = offset+limit if offset+limit < total else None
            result["truncated"] = offset > 0 or offset+limit < total
    return result


def discover(source,fetcher):
    report=inspect(source["index_url"],text_field=source["text_field"],fetcher=fetcher)
    files={f["id"]:f for f in report.get("files",[])}
    for rid,pin in source["selection"].items():
        f=files.get(rid)
        if not f or not f["eligible"]:
            raise ValueError("Selected catalogue resource missing or ineligible")
        if f["pin"]!=pin:
            raise ValueError("Selected catalogue metadata changed; inspect and select again")
        if f["host"] not in source["hosts"]:
            raise ValueError("Selected download host is not explicitly approved")
        item=f["item"]
        if not item.get("paths"):
            yield {**item,"snapshot":pin}
            continue
        data=fetcher.index(item["url"])
        if hashlib.sha256(data).hexdigest()!=item["sha256"]:
            raise ValueError("FileSet path index publisher SHA-256 mismatch")
        if item["gzip_index"]:
            with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream:
                raw=stream.read(cb.MAX_INDEX+1)
        else:raw=data
        if len(raw)>cb.MAX_INDEX:raise ValueError("Decoded FileSet index exceeds 32 MiB")
        # No script execution or archive extraction. The manifest may use
        # absolute HTTPS file URLs or paths relative to its own directory.
        # The selection limit bounds the coordinator plan and the downloads.
        count=0;seen=set()
        for line in raw.decode("utf-8").splitlines():
            path=line.strip()
            if not path or path in seen:continue
            if len(path)>4096:raise ValueError("FileSet URL too long")
            if not any(fnmatch.fnmatchcase(path,p) or fnmatch.fnmatchcase(path.rsplit("/",1)[-1],p) for p in item["includes"]):continue
            if any(fnmatch.fnmatchcase(path,p) or fnmatch.fnmatchcase(path.rsplit("/",1)[-1],p) for p in item["excludes"]):continue
            file_url=checked_url(item["url"],path)
            if not file_url or cb.url_host(file_url) not in source["hosts"]:
                raise ValueError("FileSet includes an unapproved download host; select an explicit file or allowlist hosts")
            seen.add(path);count+=1
            if count>source.get("max_files",256):break
            yield {"url":file_url,"format":item["format"],"license":item["license"],"language":item["language"],
                   "size_bytes":None,"sha256":"","document_id":(rid+":"+hashlib.sha256(path.encode()).hexdigest())[:300],
                   "text_field":item["text_field"],"snapshot":pin,"index_sha256":item["sha256"],"attribution":item.get("attribution","")}
        if not count:raise ValueError("No matching text files in the FileSet index")
