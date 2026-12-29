"""Dataset library: inventory and explicit binding, independent of acquisition jobs."""
import copy
import os
import json
from pathlib import Path

from flask import request

import config
import dataset
import server_auth
import server_state as state
import server_training as training
import server_training_config as tx
from corpus_store import hash_file


def root():
    return config.training_data_dir(state.RUN.parent)


def is_library_path(path):
    resolved = Path(path).resolve()
    return any(resolved.is_relative_to(p.resolve()) for p in (root(), training.legacy_uploads_dir(), config.SAMPLES_DIR))


def local_path(ref, kind):
    """Only real files/directories below training_data, never symlinks or traversal."""
    name = ref.split(":", 1)[1]
    rel = Path(name)
    if (not name or rel.is_absolute() or "\\" in name or
            any(p in (".", "..") or p.startswith(".") for p in rel.parts) or
            not rel.parts or rel.parts[0] == "uploads"):
        raise ValueError("Invalid local dataset reference")
    path = root()
    for part in rel.parts:
        path = path / part
        if path.is_symlink():
            raise ValueError("Symlink datasets are not supported")
    if kind == "file" and path.is_file() and path.suffix.lower() == ".txt":
        return path
    if kind == "shards" and path.is_dir() and shard_manifest(path):
        return path
    raise ValueError("Dataset not found or unsupported")


def shard_manifest(path):
    p = path / dataset.MANIFEST_NAME
    try:
        if p.is_file() and not p.is_symlink() and p.stat().st_size <= 16*1024**2:
            data = json.loads(p.read_text(encoding="utf-8"))
            if data.get("format") == dataset.MANIFEST_FORMAT:
                # The existing memmap loader accepts filenames from manifests;
                # a browsable library must never follow those outside a dataset.
                for shard in data["shards"]:
                    name = shard["file"]
                    if not isinstance(name,str) or Path(name).name != name or name.startswith(".") or "\\" in name:
                        return None
                    if (path/name).is_symlink() or not (path/name).is_file():
                        return None
                return data
    except (OSError, ValueError, AttributeError, KeyError, TypeError):
        pass
    return None


def manual_files():
    base = root()
    for current, dirs, files in os.walk(base, followlinks=False):
        folder = Path(current)
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and not (folder/d).is_symlink()
                        and not (folder == base and d == "uploads"))
        manifest = shard_manifest(folder) if folder != base else None
        if manifest:
            rel = folder.relative_to(base).as_posix()
            yield {"ref":"shards:"+rel,"filename":rel,"kind":"shards","tokens":manifest.get("total_tokens")}
            dirs[:] = []
            continue
        for name in sorted(files):
            p = folder / name
            if name.startswith(".") or p.suffix.lower() != ".txt" or p.is_symlink() or not p.is_file():
                continue
            rel = p.relative_to(base).as_posix()
            yield {"ref":"file:"+rel,"filename":rel,"kind":"file","bytes":p.stat().st_size}


def prepared_entries():
    import server_corpus
    yield from server_corpus.library()


def inventory(listing=None):
    if listing is None:
        listing = training.list_managed_files()
    t = state.settings["training"]
    files = [{**x, "kind":"upload"} for x in listing["uploads"]] + [{**x,"kind":"sample"} for x in listing["samples"]]
    active = listing["active_ref"]
    manual = list(manual_files())
    if not training.is_prepared_corpus(t):
        shard = training.shards_dir_path(t)
        corpus = training.corpus_path(t)
        for x in manual:
            path = local_path(x["ref"], x["kind"])
            if (x["kind"]=="shards" and shard and path.resolve()==shard.resolve()) or (
                x["kind"]=="file" and not (shard and shard_manifest(shard)) and path.resolve()==corpus.resolve()):
                active = x["ref"]
        if not active and (corpus.is_file() or (shard and shard_manifest(shard))):
            files.append({"ref":"current", "kind":"current", "filename": (shard or corpus).name if shard and shard_manifest(shard) else corpus.name,
                          "bytes": corpus.stat().st_size if corpus.is_file() else None})
            active = "current"
    prepared = list(prepared_entries())
    if training.is_prepared_corpus(t):
        active = "prepared:"+t["corpus"]["build_id"] if t["corpus"]["build_id"] else None
    return {"files":files+manual+prepared,"active_ref":active,"directory":"training_data/",
            "upload_limit_bytes":50_000_000}


def resolve_local(ref):
    if not isinstance(ref, str):
        raise ValueError("Invalid dataset reference")
    if ref.startswith(("file:", "shards:")):
        kind = ref.split(":", 1)[0]
        path = local_path(ref,kind)
        return path, kind, path.name
    kind, ident = training.parse_corpus_ref(ref)
    if kind == "upload":
        entry = training.get_upload(ident)
        path = training.upload_file_path(ident)
        if not entry or not path.is_file() or path.is_symlink() or path.parent.is_symlink():
            raise ValueError("Unknown upload")
        return path, kind, entry["filename"]
    path=config.sample_path(ident)
    if path.is_symlink():
        raise ValueError("Symlink datasets are not supported")
    return path, kind, ident+".txt"


def preview(ref):
    if ref.startswith("prepared:"):
        entry = next((x for x in prepared_entries() if x["ref"]==ref),None)
        if entry is None:
            raise ValueError("Unknown prepared dataset")
        return {"metadata":entry,"text":None}
    # The already-configured local corpus is the only external path exposed; no arbitrary path is accepted.
    if ref == "current":
        if training.is_prepared_corpus() or training.shards_dir_path() and shard_manifest(training.shards_dir_path()):
            return {"text":None}
        path,kind,name = training.corpus_path(),"file","Configured corpus"
        if not path.is_file():
            raise ValueError("Configured dataset is missing")
    else:
        path,kind,name = resolve_local(ref)
    if kind=="shards":
        m=shard_manifest(path)
        return {"metadata":{"tokens":m.get("total_tokens"),"format":m.get("format")},"text":None}
    with path.open("rb") as f:
        data=f.read(8193)
    return {"text":data[:8192].decode("utf-8",errors="replace"),"truncated":len(data)>8192}


def bind(ref, patch):
    """Use existing training config transaction with an inventory-resolved path."""
    with state.lock:
        return bind_locked(ref, patch)


def bind_locked(ref, patch):
    """Caller owns the coordinator lock."""

    if not isinstance(patch,dict) or set(patch)-{"corpus","hyperparameters","tokenizer"}:
        raise ValueError("Invalid data configuration")
    if any(not isinstance(patch.get(k,{}),dict) for k in ("corpus","hyperparameters","tokenizer")):
        raise ValueError("Invalid data configuration")
    if (set(patch.get("corpus",{}))-{"min_bytes","max_bytes","token_budget"} or
        set(patch.get("hyperparameters",{}))-{"train_val_split","seed"} or
        set(patch.get("tokenizer",{}))-{"path"}):
        raise ValueError("Only data settings may be supplied")
    tx.guard_locked()
    t=copy.deepcopy(state.settings["training"])
    path,kind,name=resolve_local(ref)
    rel=str(path.resolve().relative_to(state.ROOT.resolve())) if path.resolve().is_relative_to(state.ROOT.resolve()) else str(path.resolve())
    c=t["corpus"]
    c.update(**patch.get("corpus",{}))
    c.update(source="upload" if kind=="upload" else "bundled" if kind=="sample" else "path",
             path=rel if kind!="shards" else c["path"],shards_dir=rel if kind=="shards" else "")
    t["hyperparameters"].update(patch.get("hyperparameters",{}))
    t["tokenizer"].update(patch.get("tokenizer",{}))
    t=config.validate_training(t)
    if kind!="shards":
        size=path.stat().st_size
        if not t["corpus"]["min_bytes"]<=size<=t["corpus"]["max_bytes"]:
            raise ValueError("Dataset size is outside the configured local corpus limits")
    if kind in ("upload","sample"):
        digest,size=hash_file(path)
    tx.commit_locked({**state.settings,"training":t})
    if kind in ("upload","sample"):
        training.set_active_corpus_ref(ref,filename=name,sha256=digest,size=size)
    else:
        training._clear_active_corpus_ref()
    state.event("Coordinator","Selected training dataset: "+name)
    result={"ok":True,"ref":ref,"filename":name,"ready":training.corpus_ready()}
    if kind!="shards":
        result["bytes"]=size
    if kind in ("upload","sample"):
        result["sha256"]=digest
    return result


def api():
    err=server_auth._require_api_token()
    if err:
        return err
    if not state.settings["roles"]["coordinator"]:
        return server_auth.json_response({"error":"Coordinator disabled"},code=409)
    try:
        if request.method=="GET":
            ref=request.args.get("ref")
            if ref is not None:
                return server_auth.json_response(preview(ref))
            return server_auth.json_response(inventory())
        body=request.get_json(force=True)
        return server_auth.json_response(bind(body.get("ref"),body.get("training",{})))
    except tx.ConfigBusy as ex:
        return server_auth.json_response({"error":str(ex)},code=409)
    except (ValueError,TypeError,KeyError,AttributeError,OSError) as ex:
        return server_auth.json_response({"error":str(ex)},code=400)
