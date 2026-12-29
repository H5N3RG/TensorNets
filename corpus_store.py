"""One content-addressed corpus tile contract; no source-specific provider model."""
import gzip
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

SHA = re.compile(r"[a-f0-9]{64}")
MAX_TILE_BYTES = 512 * 1024**2
MAX_DOC_CHARS = 4_000_000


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
    if not isinstance(digest, str) or not SHA.fullmatch(digest) or type(n) is not int or not 1 <= n <= MAX_TILE_BYTES:
        raise ValueError("Invalid corpus tile hash or size")
    if raw.get("url") != "tns://prepared/" + digest or raw.get("format") != "jsonl.gz":
        raise ValueError("Only prepared JSONL tiles may enter training")
    return {"url": "tns://prepared/" + digest, "sha256": digest, "size_bytes": n, "format": "jsonl.gz"}


def validate_tiles(raw):
    if not isinstance(raw, list):
        raise ValueError("Invalid corpus tile list")
    tiles=[validate_tile(t) for t in raw]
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


def iter_records(path):
    with gzip.open(path,"rt",encoding="utf-8",errors="strict") as f:
        while True:
            line=f.readline(MAX_DOC_CHARS+8192)
            if not line:break
            if len(line)>=MAX_DOC_CHARS+8192:raise ValueError("Corpus record exceeds bound")
            row=json.loads(line)
            if not isinstance(row,dict) or not isinstance(row.get("text"),str):
                raise ValueError("Invalid prepared record")
            if row["text"].strip():yield row
