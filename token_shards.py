"""Private, content-addressed token shard exchange using existing peer transport.

The coordinator stores only manifests and owners. Published files are hard
linked into CAS when possible. A consumer always verifies every file and the
streamer's manifest/count/hash contract before accepting the shard.
"""
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import dataset_registry as registry
import eventlog
import prepared_peer
import swarm

FILES=("train.u32","val.u32","complete.json","provenance.jsonl")
VERSION="prepared-v4"


def identity(manifest,ctx_len):
    raw=json.dumps({"version":VERSION,"manifest":manifest,"ctx_len":ctx_len},
                   sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()
    return hashlib.sha256(raw).hexdigest()


def validate_files(raw):
    if not isinstance(raw,dict) or set(raw)!=set(FILES):raise ValueError("Invalid token shard files")
    files={name:registry.validate_tile(tile) for name,tile in raw.items()}
    for name,tile in files.items():
        if tile["format"]!="token-artifact" or tile["document_id"]!=name:
            raise ValueError("Invalid token shard artifact")
        if name.endswith(".u32") and tile["size_bytes"]%4:
            raise ValueError("Invalid uint32 token file length")
        if name=="complete.json" and tile["size_bytes"]>1024*1024:
            raise ValueError("Invalid token shard metadata length")
    return files


def install(source,target,tile):
    if registry._verify_file(target,tile):return
    target.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=target.parent,prefix=".token-")
    os.close(fd);tmp=Path(tmp)
    try:
        tmp.unlink()
        try:os.link(source,tmp)
        except OSError:shutil.copyfile(source,tmp)
        if not registry._verify_file(tmp,tile):raise ValueError("Token artifact hash mismatch")
        os.replace(tmp,target)
    finally:tmp.unlink(missing_ok=True)


def publish(peer,entry,manifest):
    # All generated prepared tiles are approved public-license data. If a
    # future unsupported mixed license appears, keep it in the local cache.
    if not all(swarm.shareable_tile(t) for src in manifest["sources"] for t in src["tiles"]):return None
    files={}
    for name in FILES:
        path=entry/name
        digest,n=swarm.file_hash(path)
        if not 1<=n<=registry.MAX_TILE_BYTES:return None
        files[name]={"url":"tns://prepared-token/"+digest,"sha256":digest,"size_bytes":n,
                     "format":"token-artifact","license":"tns-open-derived","language":"mixed","document_id":name}
    files=validate_files(files)
    for name,tile in files.items():
        install(entry/name,peer.cache/tile["sha256"],tile)
        peer.publish(tile)
    return files


def receive(report,entry,cache_dir,*,use_swarm=False):
    """Retrieve immutable files, only from authenticated advertised peers."""
    if not report or not report.get("files"):return False
    files=validate_files(report["files"])
    cache_dir=Path(cache_dir)
    entry.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=entry.parent,prefix=".peer-shard-") as directory:
        work=Path(directory)
        for name,tile in files.items():
            locations=report.get("locations",{}).get(name,[])
            def fetch(t,out):
                for location in locations:
                    try:
                        prepared_peer.fetch(t,out,location,use_swarm=use_swarm,directory=cache_dir)
                        return
                    except Exception:
                        out.seek(0);out.truncate()
                raise ValueError("Token shard peer unavailable")
            path=registry.fetch_tile(tile,cache_dir,prepared_fetch=fetch)
            install(path,work/name,tile)
        try:os.rename(work,entry)
        except OSError:
            if not entry.is_dir():raise
    eventlog.emit("dataset","peer_token_cache","Verified token shard received from peer",shard=report.get("key","")[:12])
    return True
