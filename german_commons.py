"""One reviewed, immutable German Commons v1.1 source inventory.

No runtime Hub metadata search, row streaming, catalogue pin, token or remote
Python code is required. Only complete publisher-hashed Parquet files are read.
"""
from functools import lru_cache
import hashlib
import ipaddress
import json
from pathlib import Path
import re
import socket
import urllib.parse
import urllib.request

REPO = "coral-nlp/german-commons"
REVISION = "8debb79c07b3d4ee60c9e964860d32c4ecf6a3d2"
PREFIX = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/"
CARD = f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}/README.md"
MANIFEST = Path(__file__).resolve().parent / "samples/german-commons-v1.1.json"
MANIFEST_SHA = "d9bf6d649a0badd1205613eb961b2c1feb80cb8ec80eed7f19af1b9d0d16c92e"
DOMAINS = ("balanced", "all", "legal", "political", "cultural", "scientific", "economic", "news")
LICENSES = {"CC0-1.0": "cc0-1.0", "CC-BY-4.0": "cc-by-4.0", "CC-PDM-1.0": "pdm-1.0"}
SHA = re.compile(r"[a-f0-9]{64}")
ORIGIN_HOST = "huggingface.co"
CDN_HOSTS = re.compile(r"(?:cas-bridge\.xethub\.hf\.co|(?:[a-z0-9-]+\.){1,3}cdn\.hf\.co|cdn-lfs(?:-[a-z0-9-]+)?\.(?:hf\.co|huggingface\.co))")


@lru_cache(maxsize=1)
def _inventory():
    raw = MANIFEST.read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA:
        raise ValueError("German Commons bundled inventory checksum mismatch; update all nodes")
    data = json.loads(raw)
    if data["dataset"] != REPO or data["revision"] != REVISION:
        raise ValueError("Unexpected German Commons release")
    for f in data["files"]:
        if not SHA.fullmatch(f["sha256"]) or type(f["bytes"]) is not int or f["bytes"] < 8:
            raise ValueError("Invalid pinned publisher file descriptor")
    return tuple(data["files"])


def validate(source):
    domain = source.get("domain", "balanced")
    if domain not in DOMAINS:
        raise ValueError("Unknown German Commons domain")
    if source.get("revision", REVISION) != REVISION or source.get("manifest_sha256", MANIFEST_SHA) != MANIFEST_SHA:
        raise ValueError("German Commons source revision/inventory mismatch; update all nodes")
    return {"kind": "german-commons", "repo_id": REPO, "revision": REVISION,
            "manifest_sha256": MANIFEST_SHA, "domain": domain, "language": "de",
            "weight": source.get("weight", 1)}


def files(source):
    domain = validate(source)["domain"]
    # Balanced excludes the enormous historical newspaper collections by
    # default. The operator can select news explicitly. Pure BY-SA and other
    # incompatible source groups were excluded when generating the inventory.
    selected = [f for f in _inventory() if domain == "all" or
                (domain == "balanced" and f["domain"] != "news") or f["domain"] == domain]
    # Small whole objects first: small smoke runs need not fetch a multi-GB
    # Parquet file. Alternate source groups deterministically at larger scale.
    groups = {}
    for f in sorted(selected, key=lambda x: (x["bytes"], x["path"])):
        groups.setdefault(f["source"], []).append(f)
    while groups:
        for name in sorted(groups, key=lambda n: (groups[n][0]["bytes"], n)):
            f = groups[name].pop(0)
            if not groups[name]:
                del groups[name]
            yield {"url": PREFIX + urllib.parse.quote(f["path"], safe="/"),
                   "sha256": f["sha256"], "size_bytes": f["bytes"], "format": "parquet",
                   "license": "odc-by-1.0", "language": "de", "text_field": "text",
                   "snapshot": REVISION, "revision": REVISION, "document_id": f["path"],
                   "strict_document_license": True, "source_name": f["source"],
                   "domain": f["domain"],
                   "attribution": f"German Commons v1.1; {f['source']}; {CARD}"}


def summary():
    items = list(_inventory())
    domains = []
    for domain in DOMAINS:
        selected = list(files({"domain": domain}))
        domains.append({"id": domain, "files": len(selected),
                        "raw_bytes": sum(f["size_bytes"] for f in selected)})
    return {"kind": "german-commons", "title": "German Commons v1.1",
            "repo_id": REPO, "revision": REVISION, "manifest_sha256": MANIFEST_SHA,
            "license_policy": sorted(LICENSES.values()), "source_url": CARD,
            "domains": domains, "files": len(items),
            "notice": "Publisher SHA-256 for each complete Parquet file; document licences filtered independently. Public Domain Mark is not a guarantee of rights."}


def document_license(value):
    # Version 1.1 declares exactly one SPDX URL per document. No fallback
    # from the compilation's ODC-BY licence to a document is permitted.
    if not isinstance(value, list) or len(value) != 1 or not isinstance(value[0], str):
        return ""
    prefix = "https://spdx.org/licenses/"
    raw = value[0]
    return LICENSES.get(raw[len(prefix):], "") if raw.startswith(prefix) else ""


def allowed_transport(url):
    p = urllib.parse.urlsplit(url)
    return (p.scheme == "https" and not p.username and not p.password and not p.fragment
            and p.port in (None, 443) and
            ((p.hostname == ORIGIN_HOST and url.startswith(PREFIX) and not p.query)
             or bool(CDN_HOSTS.fullmatch(p.hostname or ""))))


class HubRedirect(urllib.request.HTTPRedirectHandler):
    def __init__(self, check):
        self.check = check

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        self.check(newurl)
        r = super().redirect_request(req, fp, code, msg, headers, newurl)
        if r:
            r.remove_header("Authorization")
            r.remove_header("Cookie")
            # Full SHA-256 and exact length will validate continuation even
            # if the publisher changes its CDN signed URL between attempts.
        return r


class HubFetcher:
    """Worker download transport only, restricted to publisher/CDN HTTPS hosts."""
    def __init__(self, *, resolver=socket.getaddrinfo, opener=None):
        self.resolve = resolver
        self.opener = opener or urllib.request.build_opener(HubRedirect(self.check))

    def check(self, url):
        if not allowed_transport(url):
            raise ValueError("Unexpected German Commons download or redirect")
        host = urllib.parse.urlsplit(url).hostname
        addrs = self.resolve(host, 443, type=socket.SOCK_STREAM)
        if not addrs or any(not ipaddress.ip_address(a[4][0]).is_global for a in addrs):
            raise ValueError("Non-public publisher address refused")
        return url

    def open(self, url, headers=None):
        self.check(url)
        # No auth, no source credentials, no cross-provider request.
        h = {"User-Agent": "TensorNets/2", "Accept-Encoding": "identity"}
        for k, v in (headers or {}).items():
            if k in ("Range", "If-Range"):
                h[k] = v
        return self.opener.open(urllib.request.Request(url, headers=h), timeout=90)
