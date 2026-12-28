"""Shared stdlib-only schema and verified bulk dataset acquisition.

Keep config.py importable by the rootless installer without PyTorch/NumPy.
Remote job specifications may not supply their own network allowlist.
"""
import gzip
import hashlib
import json
import math
import os
import re
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

PROVIDERS = ("huggingface", "bulk")
FORMATS = ("text", "jsonl", "text.gz", "jsonl.gz", "gutenberg")
MAX_TILE_BYTES = 512 * 1024 * 1024
MAX_DECODED_BYTES = 2 * 1024**3
MAX_DOC_CHARS = 4_000_000
TRUSTED_HOSTS = frozenset({
    "www.mirrorservice.org", "mirrors.ibiblio.org", "dumps.wikimedia.org",
    "www.govinfo.gov", "ftp.ncbi.nlm.nih.gov", "raw.githubusercontent.com",
})
_SAFE_FIELD = re.compile(r"^[A-Za-z0-9._:@+-]{1,128}$")
_SHA256 = re.compile(r"^[a-f0-9]{64}$")
_REPO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*(?:/[A-Za-z0-9][A-Za-z0-9._-]*)?$")


def allowed_hosts():
    return TRUSTED_HOSTS | {
        h.strip().lower() for h in os.environ.get("TN_DATASET_ALLOWED_HOSTS", "").split(",")
        if h.strip()
    }


def validate_url(value, *, check_host=True):
    if not isinstance(value, str) or not value or len(value) > 2048 or any(ord(c) < 33 for c in value):
        raise ValueError("Invalid bulk tile URL.")
    parsed = urllib.parse.urlsplit(value)
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password
            or parsed.query or parsed.fragment or parsed.port not in (None, 443)):
        raise ValueError("Bulk tile URLs must use HTTPS without credentials, query, fragment or custom port.")
    if check_host and parsed.hostname not in allowed_hosts():
        raise ValueError(f"Bulk host {parsed.hostname} is not allowed on this node; configure TN_DATASET_ALLOWED_HOSTS locally.")
    return value


def _text(value, label, maxlen=160):
    if not isinstance(value, str) or not value.strip() or len(value) > maxlen:
        raise ValueError(f"{label} must be a non-empty string (max {maxlen} chars).")
    return value.strip()


def validate_tile(raw):
    if not isinstance(raw, dict):
        raise ValueError("Bulk tiles must be objects.")
    digest = str(raw.get("sha256", "")).lower()
    if not _SHA256.fullmatch(digest):
        raise ValueError("Every bulk tile requires a SHA-256 checksum.")
    size = raw.get("size_bytes")
    if type(size) is not int or not 1 <= size <= MAX_TILE_BYTES:
        raise ValueError(f"Bulk tile size_bytes must be 1..{MAX_TILE_BYTES}.")
    fmt = raw.get("format", "text")
    if fmt not in FORMATS and fmt!="token-artifact":
        raise ValueError(f"Unsupported bulk tile format: {fmt!r}")
    url = raw.get("url")
    if isinstance(url,str) and url.startswith("tns://"):
        if not ((url=="tns://prepared/"+digest and fmt=="jsonl.gz")
                or (url=="tns://prepared-token/"+digest and fmt=="token-artifact" and raw.get("license")=="tns-open-derived")):
            raise ValueError("Invalid prepared tile reference")
    else:
        if fmt=="token-artifact":raise ValueError("Token artifacts are private peer cache objects")
        url = validate_url(url, check_host=False)
    return {
        "url": url,
        "sha256": digest,
        "size_bytes": size,
        "format": fmt,
        "license": _text(raw.get("license"), "Tile license", 128),
        "language": _text(raw.get("language", "unknown"), "Tile language", 40),
        "document_id": _text(raw.get("document_id", digest), "Tile document_id"),
    }


def validate_filters(raw):
    if raw is None:
        return {}
    if not isinstance(raw, dict) or len(raw) > 8:
        raise ValueError("Source filters must be an object with at most eight metadata fields.")
    out = {}
    for key, values in raw.items():
        if not isinstance(key, str) or not _SAFE_FIELD.fullmatch(key):
            raise ValueError("Invalid source filter field.")
        if not isinstance(values, list) or not 1 <= len(values) <= 32:
            raise ValueError("Each source filter needs a non-empty list of accepted values.")
        out[key] = sorted({_text(v, "Filter value", 128).casefold() for v in values})
    return out


def matches_filters(row, filters):
    if not isinstance(row, dict):
        return not filters
    for key, expected in filters.items():
        value = row.get(key)
        values = value if isinstance(value, list) else [value]
        # Unknown values fail closed. Multi-valued licenses must all be allowed.
        if not values or any(not isinstance(v, str) or v.strip().casefold() not in expected for v in values):
            return False
    return True


def validate_source(raw, idx=0):
    if not isinstance(raw, dict):
        raise ValueError(f"hf_dataset.sources[{idx}] must be an object.")
    provider = raw.get("provider", "huggingface")
    if provider not in PROVIDERS:
        raise ValueError(f"Unsupported dataset source provider: {provider!r}")
    rid = raw.get("repo_id")
    if not isinstance(rid, str) or not rid.strip() or len(rid.strip()) > 160 or ".." in rid or not _REPO.fullmatch(rid.strip()):
        raise ValueError(f"Invalid dataset repo_id: {rid!r}")
    cfg = "" if raw.get("config") is None else raw.get("config", "")
    split = raw.get("split", "train")
    tf = raw.get("text_field", "text")
    rev = "main" if raw.get("revision") is None else raw.get("revision", "main")
    for value, label, limit, empty in ((cfg, "config", 128, True), (split, "split", 64, False),
                                       (tf, "text_field", 64, False), (rev, "revision", 128, True)):
        if not isinstance(value, str) or len(value) > limit or (not value.strip() and not empty) or (value.strip() and not _SAFE_FIELD.fullmatch(value.strip())):
            raise ValueError(f"hf_dataset.sources[{idx}].{label} is invalid.")
    w = raw.get("weight", 1.0)
    if isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(w) or not 0 < w <= 1000:
        raise ValueError(f"hf_dataset.sources[{idx}].weight must be a positive number.")
    clean = {"repo_id": rid.strip(), "config": cfg.strip(), "split": split.strip(),
             "text_field": tf.strip(), "weight": round(float(w), 6), "revision": rev.strip() or "main"}
    filters = validate_filters(raw.get("filters"))
    if filters:
        clean["filters"] = filters
    if provider == "bulk":
        tiles = raw.get("tiles")
        if not isinstance(tiles, list) or not 1 <= len(tiles) <= 1024:
            raise ValueError("Bulk sources need 1..1024 explicit verified tiles.")
        tiles = [validate_tile(t) for t in tiles]
        if any(t["format"]=="token-artifact" for t in tiles):raise ValueError("Token artifacts cannot be text source tiles")
        if len({t["sha256"] for t in tiles}) != len(tiles):
            raise ValueError("Duplicate bulk tile checksums in source.")
        clean.update(provider="bulk", tiles=tiles)
        if raw.get("partition") is not None:
            if raw["partition"]!="document" or any(not t["url"].startswith("tns://prepared/") for t in tiles):
                raise ValueError("Document partitioning requires prepared corpus tiles")
            clean["partition"]="document"
            if raw.get("origin_repo"):
                clean["origin_repo"]=_text(raw["origin_repo"],"Origin dataset",160)
            if raw.get("origin_config"):
                clean["origin_config"]=_text(raw["origin_config"],"Origin configuration",128)
    elif "provider" in raw:
        clean["provider"] = provider
    return clean


def registry_required(sources):
    return any(s.get("provider") == "bulk" or s.get("filters") or s.get("provider") == "huggingface" for s in sources)


def retry_delay(headers, attempt, *, max_wait=60):
    """Treat Retry-After as a minimum, fail rather than retry early above our bound."""
    raw = headers.get("Retry-After") if headers is not None else None
    delay = min(2**attempt, max_wait)
    if raw:
        try:
            requested = float(raw)
        except (ValueError, TypeError):
            try:
                requested = (parsedate_to_datetime(raw) - datetime.now(timezone.utc)).total_seconds()
            except (ValueError, TypeError, OverflowError):
                requested = 0
        if not math.isfinite(requested) or requested > max_wait:
            return None
        delay = max(delay, requested)
    # Hugging Face and compatible HTTP origins can report reset time via
    # RateLimit instead of Retry-After. Never hammer an exhausted bucket.
    rate=headers.get("RateLimit","") if headers is not None else ""
    for bucket in str(rate).split(","):
        remaining=re.search(r"(?:^|;)\s*r=(\d+)",bucket)
        reset=re.search(r"(?:^|;)\s*t=(\d+)",bucket)
        if remaining and reset and int(remaining[1])==0:
            wait=int(reset[1])
            if wait>max_wait:return None
            delay=max(delay,wait)
    return max(0, delay)


class _BulkRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        validate_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _verify_file(path, tile):
    if not path.is_file() or path.stat().st_size != tile["size_bytes"]:
        return False
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest() == tile["sha256"]


def fetch_tile(tile, cache_dir, *, timeout=30, opener=None, sleep=time.sleep, prepared_fetch=None):
    """Bounded, atomic, hash-verified CAS. Never forward provider credentials."""
    import eventlog
    tile = validate_tile(tile)
    url = tile["url"]
    prepared = url.startswith(("tns://prepared/","tns://prepared-token/"))
    if not prepared:
        validate_url(url)
    digest_id = tile["sha256"][:12]
    host = urllib.parse.urlsplit(url).hostname
    started = time.monotonic()
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / tile["sha256"]
    if _verify_file(target, tile):
        eventlog.emit("dataset", "raw_cache_hit", "Verified raw dataset cache hit", tile=digest_id, bytes_total=tile["size_bytes"])
        return target
    if prepared:
        if prepared_fetch is None:
            raise ValueError("Prepared corpus tile missing from local cache")
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(dir=cache_dir,delete=False) as fh:
                tmp = Path(fh.name)
                prepared_fetch(tile,fh)
            if not _verify_file(tmp,tile):
                raise ValueError("Prepared tile checksum/size mismatch")
            os.replace(tmp,target)
            eventlog.emit("dataset","prepared_tile_verified","Prepared tile received and verified",tile=digest_id,bytes_total=tile["size_bytes"])
            return target
        finally:
            if tmp is not None:tmp.unlink(missing_ok=True)
    eventlog.emit("dataset", "origin_fetch_start", "Fetching pinned dataset tile from origin", tile=digest_id, host=host, bytes_total=tile["size_bytes"])
    opener = opener or urllib.request.build_opener(_BulkRedirect())
    for attempt in range(4):
        tmp = None
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "TensorNets/1.0", "Accept-Encoding": "identity"})
            with opener.open(req, timeout=timeout) as response, tempfile.NamedTemporaryFile(dir=cache_dir, delete=False) as fh:
                tmp = Path(fh.name)
                count = 0
                sha = hashlib.sha256()
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    count += len(chunk)
                    if count > tile["size_bytes"]:
                        raise ValueError("Bulk tile exceeded declared size.")
                    sha.update(chunk)
                    fh.write(chunk)
            if count != tile["size_bytes"] or sha.hexdigest() != tile["sha256"]:
                raise ValueError("Bulk tile size/checksum mismatch; refusing changed content.")
            os.replace(tmp, target)
            eventlog.emit("dataset", "origin_fetch_done", "Origin tile SHA-256 verified and cached", tile=digest_id, host=host, **eventlog.transfer_fields(count, tile["size_bytes"], started))
            return target
        except urllib.error.HTTPError as ex:
            if ex.code not in (429, 500, 502, 503, 504) or attempt == 3:
                raise
            delay = retry_delay(ex.headers, attempt)
            if delay is None:
                raise
            eventlog.emit("dataset", "origin_retry", "Origin HTTP retry scheduled", "WARN", tile=digest_id, host=host, status=ex.code, attempt=attempt+1, delay_s=delay)
            sleep(delay)
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == 3:
                raise
            eventlog.emit("dataset", "origin_retry", "Origin connection retry scheduled", "WARN", tile=digest_id, host=host, attempt=attempt+1, delay_s=2**attempt)
            sleep(2**attempt)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
    raise RuntimeError("Bulk acquisition failed")


def iter_tile_records(path, tile, text_field):
    fmt = tile["format"]
    open_fn = gzip.open if fmt.endswith(".gz") else open
    total = 0
    with open_fn(path, "rt", encoding="utf-8-sig", errors="strict") as f:
        if fmt == "gutenberg":
            # Use explicit marker boundaries, never train on the ebook wrapper.
            inside = False
            ended = False
            parts = []
            for line in f:
                if line.strip().startswith("*** START OF "):
                    inside = True
                    continue
                if line.strip().startswith("*** END OF ") and inside:
                    ended = True
                    break
                if inside:
                    total += len(line.encode("utf-8"))
                    if total > MAX_DOC_CHARS:
                        raise ValueError("Gutenberg tile exceeds document size limit.")
                    parts.append(line)
            if not (inside and ended):
                raise ValueError("Gutenberg tile has no complete text markers.")
            # For books, use non-overlapping paragraph blocks as sample units.
            # A whole-book holdout is preferable for research, but small starter
            # mixes must have enough independent units in each worker shard.
            block = ""
            for paragraph in "".join(parts).split("\n\n"):
                block += paragraph + "\n\n"
                if len(block) >= 8192:
                    yield {"text": block}, block
                    block = ""
            if block.strip():
                yield {"text": block}, block
            return
        if fmt.startswith("jsonl"):
            while True:
                line = f.readline(MAX_DOC_CHARS + 1)
                if not line:
                    break
                total += len(line.encode("utf-8"))
                if len(line) > MAX_DOC_CHARS or total > MAX_DECODED_BYTES:
                    raise ValueError("Bulk tile decompression/document limit exceeded.")
                if line.strip():
                    row = json.loads(line)
                    if not isinstance(row, dict) or not isinstance(row.get(text_field), str):
                        raise ValueError(f"JSONL tile missing string field {text_field!r}.")
                    yield row, row[text_field]
        else:
            # One plain text tile is a document: bounded chunks become distinct sample units,
            # all assigned to the same worker and same validation split.
            while True:
                text = f.read(MAX_DOC_CHARS)
                if not text:
                    break
                total += len(text.encode("utf-8"))
                if total > MAX_DECODED_BYTES:
                    raise ValueError("Bulk tile decompression limit exceeded.")
                yield {"text": text}, text
