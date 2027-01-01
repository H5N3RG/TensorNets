"""Coordinator-owned source library. Acquisition consumes a snapshot, not mutable entries."""
import hashlib
import json
import re
import threading
from pathlib import Path

import corpus_builder as cb
import server_state
import web_research as web

_lock = threading.RLock()
_MAX_INDEX = 32 * 1024**2
_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
_FIELDS = {"id", "name", "description", "manifest_url", "download_hosts", "contains", "direct_file"}


def _path():
    return Path(server_state.ROOT) / ".tensornets" / "sources.json"


def _seed():
    refs = [
        ("reference", "Common Pile", cb.DEFAULT_LIST, "", "Open text collections"),
        ("oer", "OER Commons", cb.DEFAULT_LIST, "/oercommons_filtered/", "Open educational resources"),
        ("gutenberg", "Project Gutenberg", cb.DEFAULT_LIST, "/project_gutenberg_filtered/", "Digitized books"),
        ("wikimedia", "Wikimedia", cb.DEFAULT_LIST, "/wikimedia_filtered/", "Reference text"),
        ("arxiv", "arXiv abstracts", cb.DEFAULT_LIST, "/arxiv_abstracts_filtered/", "Scientific abstracts"),
        ("pressbooks", "Pressbooks", cb.DEFAULT_LIST, "/pressbooks_filtered/", "Open books"),
        ("usgpo", "US Government Publishing Office", cb.DEFAULT_LIST, "/usgpo_filtered/", "Government publications"),
        ("loc", "Library of Congress", cb.DEFAULT_LIST, "/library_of_congress_filtered/", "Digitized collections"),
        ("code", "Stack v2 Edu · source code", cb.CODE_LIST, "", "Filtered source code"),
        ("full-code", "Stack v2 · full source code", cb.FULL_CODE_LIST, "", "Alternative full code collection"),
        ("dev", "Developer context", cb.DEV_LIST, "", "Discussions, PEPs and Q&A"),
    ]
    return [_normalize(dict(id=i, name=n, manifest_url=u, contains=f, description=d)) for i,n,u,f,d in refs]


def _id(value):
    if not isinstance(value,str) or not _ID.fullmatch(value) or value=="custom":
        raise ValueError("Source ID must be 1–64 lowercase letters, digits, hyphens or underscores")
    return value


def _normalize(raw):
    if not isinstance(raw,dict) or set(raw)-_FIELDS:
        raise ValueError("Invalid source fields")
    sid = _id(raw.get("id"))
    name, description = raw.get("name", sid), raw.get("description", "")
    if not isinstance(name,str) or not name.strip() or len(name)>120 or not isinstance(description,str) or len(description)>500:
        raise ValueError("Invalid source name or description")
    if not raw.get("manifest_url"):
        raise ValueError("Supply a public HTTPS file-list or supported data-file URL")
    spec = cb.validate_spec({k:raw[k] for k in ("manifest_url","contains","download_hosts","direct_file") if k in raw})
    return {"id": sid,"name": name.strip(),"description": description,
            "manifest_url": spec["manifest_url"],"download_hosts": spec["download_hosts"],
            "contains": spec["contains"],"direct_file": spec.get("direct_file",False)}


def _load():
    if not _path().exists():
        return _seed()
    rows=json.loads(_path().read_text(encoding="utf-8"))
    if not isinstance(rows,list):
        raise ValueError("Invalid source registry")
    return [_normalize(row) for row in rows]


def _revision(row):
    return hashlib.sha256(json.dumps(row,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def inventory():
    with _lock:
        rows=_load()
        return {"sources":[{**r,"revision":_revision(r)} for r in rows]}


def get(sid):
    sid=_id(sid)
    with _lock:
        row=next((x for x in _load() if x["id"]==sid),None)
        if row is None:
            raise ValueError("Unknown source ID")
        return row


def save(raw, revision=None):
    row=_normalize(raw)
    with _lock:
        rows=_load()
        old=next((x for x in rows if x["id"]==row["id"]),None)
        if old is not None and revision!=_revision(old):
            raise ValueError("Source already exists or changed; list/refresh and provide its current revision")
        if old is None and revision is not None:
            raise ValueError("Source no longer exists; refresh")
        if old is None:
            rows.append(row)
        else:
            rows[rows.index(old)]=row
        cb.atomic_json(_path(),rows)
        return {**row,"revision":_revision(row)}


def delete(sid, revision):
    with _lock:
        row=get(sid)
        if revision!=_revision(row):
            raise ValueError("Source changed; list/refresh before deleting")
        cb.atomic_json(_path(),[x for x in _load() if x["id"]!=sid])
        return {"deleted":sid,"datasets_retained":True}


def snapshot(sid, options, revision=None):
    """Resolve registry entry exactly once before the ordinary builder starts."""
    if not isinstance(options,dict) or set(options)-{"target_bytes","max_download_bytes","worker","workers"}:
        raise ValueError("With a saved source, only acquisition budgets and worker placement may be overridden")
    row=get(sid)
    if revision is not None and revision!=_revision(row):raise ValueError("Source changed; refresh and reselect")
    return {**{k:row[k] for k in ("manifest_url","download_hosts","contains","direct_file")},**options}


def check(sid):
    row=get(sid)
    spec=cb.validate_spec({k:row[k] for k in ("manifest_url","download_hosts","contains","direct_file")})
    hosts=cb.allowed_hosts(spec)
    if spec.get("direct_file"):
        raw=(spec["manifest_url"]+"\n").encode()
    else:
        with web.public_response(spec["manifest_url"], hosts=hosts) as (_, response):
            raw=web._body(response,_MAX_INDEX)
    items=cb.decode_list(raw,spec)
    first=items[0]
    # Range request verifies the first file is reachable without transferring it.
    with web.public_response(first["url"],hosts=hosts,headers={"Range":"bytes=0-0"}) as (_, response):
        if not 200<=response.status<300:
            raise ValueError(f"First data file returned HTTP {response.status}")
        content_type=response.getheader("Content-Type","").lower()
        if "text/html" in content_type:
            raise ValueError("First data file returned HTML rather than dataset bytes")
        observed=response.getheader("Content-Range") or response.getheader("Content-Length")
        if not response.read(1):raise ValueError("First data file is empty")
        status=response.status
    sizes=[x["size_bytes"] for x in items if x["size_bytes"] is not None]
    return {"id":sid,"ok":True,"revision":_revision(row),"files":len(items),
            "declared_bytes":sum(sizes) if len(sizes)==len(items) else None,
            "checksummed_files":sum(bool(x["sha256"]) for x in items),
            "first_file":first,"first_http_status":status,"first_size_header":observed,
            "notice":"Index parsed and first file reachable; full payload integrity and availability are checked by acquisition. Not a licence guarantee."}
