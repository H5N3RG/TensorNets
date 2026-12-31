"""Content-addressed corpus files; legacy prepared tiles remain readable."""
import gzip
import hashlib
import json
import os
import re
import tempfile
from urllib.parse import urlsplit
from pathlib import Path

SHA = re.compile(r"[a-f0-9]{64}")
MAX_TILE_BYTES = 512 * 1024**2
MAX_DOC_CHARS = 4_000_000
ORIGINAL_FORMAT = "original-v1"
ORIGINAL_PROTOCOL = 11
SOURCE_SUFFIXES = (".txt", ".jsonl", ".json.gz", ".jsonl.gz", ".jsonl.zst", ".txt.gz", ".jsonl.bz2")

def required_protocol(tiles):
    return ORIGINAL_PROTOCOL if any(t.get("format") == ORIGINAL_FORMAT for t in tiles) else 6


def hash_file(path):
    h = hashlib.sha256()
    n = 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024**2), b""):
            h.update(chunk)
            n += len(chunk)
    return h.hexdigest(), n


def validate_tile(raw):
    if not isinstance(raw, dict):
        raise ValueError("Invalid corpus tile")
    digest = raw.get("sha256", "")
    n = raw.get("size_bytes")
    if not isinstance(digest, str) or not SHA.fullmatch(digest) or type(n) is not int or n < 1:
        raise ValueError("Invalid corpus file hash or size")
    if raw.get("url") != "tns://prepared/" + digest:
        raise ValueError("Invalid content-addressed corpus URL")
    fmt = raw.get("format")
    result = {"url": "tns://prepared/" + digest, "sha256": digest, "size_bytes": n, "format": fmt}
    if fmt == ORIGINAL_FORMAT:
        # The source URL is provenance and a format hint, never a request target.
        source = raw.get("origin_url")
        if not isinstance(source, str):
            raise ValueError("Original corpus file needs its source URL")
        from corpus_builder import url_host
        url_host(source)
        if not urlsplit(source).path.lower().endswith(SOURCE_SUFFIXES):
            raise ValueError("Unsupported original corpus file format")
        result["origin_url"] = source
    elif fmt in ("tokens-u32-v1","sft-i32-v1"):
        if n % 4:raise ValueError("Invalid token artifact size")
    elif fmt != "jsonl.gz" or n > MAX_TILE_BYTES:
        raise ValueError("Invalid legacy prepared tile format or size")
    return result


def validate_tiles(raw):
    if not isinstance(raw, list):
        raise ValueError("Invalid corpus tile list")
    tiles=[validate_tile(t) for t in raw]
    if any(t["format"] in ("tokens-u32-v1","sft-i32-v1") for t in tiles):raise ValueError("Token artifacts are not source corpus files")
    if len({t["sha256"] for t in tiles}) != len(tiles):
        raise ValueError("Duplicate tile identities")
    return tiles


def _verify_file(path, tile):
    path=Path(path)
    return path.is_file() and path.stat().st_size==tile["size_bytes"] and hash_file(path)==(tile["sha256"],tile["size_bytes"])


def fetch_tile(tile, cache_dir, *, prepared_fetch=None):
    tile=validate_tile(tile)
    cache=Path(cache_dir);cache.mkdir(parents=True,exist_ok=True)
    target=cache/tile["sha256"]
    if _verify_file(target,tile):return target
    if prepared_fetch is None:raise ValueError("Prepared corpus tile missing from local cache")
    temp=None
    try:
        with tempfile.NamedTemporaryFile(dir=cache,delete=False) as f:
            temp=Path(f.name);prepared_fetch(tile,f)
        if not _verify_file(temp,tile):raise ValueError("Prepared tile checksum/size mismatch")
        os.replace(temp,target);return target
    finally:
        if temp is not None:temp.unlink(missing_ok=True)


def iter_records(path, tile=None):
    if tile is not None and tile.get("format") == ORIGINAL_FORMAT:
        # Decode only on the training path, preserve original record texts.
        tile = validate_tile(tile)
        from corpus_builder import records
        for row in records(path, {"url":tile["origin_url"]}):
            if row["text"].strip():
                yield {**row, "origin_url":tile["origin_url"], "source_sha256":tile["sha256"]}
        return
    with gzip.open(path,"rt",encoding="utf-8",errors="strict") as f:
        while True:
            line=f.readline(MAX_DOC_CHARS+8192)
            if not line:break
            if len(line)>=MAX_DOC_CHARS+8192:raise ValueError("Corpus record exceeds bound")
            row=json.loads(line)
            if not isinstance(row,dict) or not isinstance(row.get("text"),str):
                raise ValueError("Invalid prepared record")
            if row["text"].strip():yield row
