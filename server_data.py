"""Dataset library: inventory and explicit binding, independent of acquisition jobs."""
import copy
import os
import json
import shutil
import tempfile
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


class DatasetInUse(ValueError):
    """Deletion would break a selected dataset or a persisted run."""


def guard_removal(ref, path=None, *, kind):
    """Caller owns state.lock; check current config and every persisted run.

    Read the pinned metadata, not just the list of loadable model runs: a
    damaged/missing architecture manifest must not bypass deletion protection.
    """
    target = Path(path).resolve() if path is not None else None
    prepared_id = ref.split(":",1)[1] if kind == "prepared" else None

    def conflicts(t, meta=None):
        c = t.get("corpus", {})
        if prepared_id:
            return c.get("source") == "prepared" and c.get("build_id") == prepared_id
        if kind == "upload" and meta and ref in (meta.get("corpus_ref"),meta.get("corpus_upload_id")):
            return True

        def matches(value, directory=False):
            if not isinstance(value,str) or not value:
                return False
            candidate = (state.ROOT / value).resolve()
            return (candidate == target or (kind == "shards" and candidate.is_relative_to(target))
                    or (directory and target.is_relative_to(candidate)))

        if c.get("source") != "prepared":
            if matches(c.get("path")) or matches(c.get("shards_dir"), directory=True):
                return True
        tok = t.get("tokenizer", {})
        return tok.get("type") == "bpe" and matches(tok.get("path"))

    if conflicts(state.settings["training"]):
        raise DatasetInUse("Dataset is selected for training; select another dataset first.")
    if kind == "upload":
        active = training.active_managed_corpus()
        if active and active.get("ref") == ref:
            raise DatasetInUse("Dataset is selected for training; select another dataset first.")
    for job in list(state.jobs.values())+list(state.active.values()):
        if isinstance(job.get("training"),dict) and conflicts(job["training"]):
            raise DatasetInUse("Dataset is used by a queued or running job.")
    if state.RUN.is_dir():
        for directory in state.RUN.iterdir():
            meta_path=directory/"run.json"
            if not meta_path.is_file():
                continue
            if directory.is_symlink() or meta_path.is_symlink():
                raise DatasetInUse("Cannot verify saved run references; resolve linked run metadata first.")
            try:
                meta=json.loads(meta_path.read_text(encoding="utf-8"))
                t=meta["training"]
                if not isinstance(t,dict) or not isinstance(t.get("corpus"),dict):
                    raise ValueError("Invalid training metadata")
                used=conflicts(t,meta)
            except (OSError,ValueError,TypeError,KeyError,AttributeError) as ex:
                raise DatasetInUse("Cannot verify dataset references in saved run "+directory.name) from ex
            if used:
                raise DatasetInUse("Dataset is referenced by saved run "+directory.name+".")


def _remove_shards(path):
    """Remove only manifest-owned files, never unrelated siblings or notes."""
    manifest=shard_manifest(path)
    if manifest is None:
        raise ValueError("Invalid shard dataset")
    shard_names=[x["file"] for x in manifest["shards"]]
    if any(not name.endswith(".bin") for name in shard_names):
        raise ValueError("Deletion requires native binary shard members; non-shard files are not removed.")
    names=list(dict.fromkeys([dataset.MANIFEST_NAME]+shard_names))
    # Move to a same-filesystem staging area first; undo moves if any fails.
    staged=Path(tempfile.mkdtemp(prefix=".dataset-remove-",dir=path.parent))
    moved=[]
    try:
        for name in names:
            p=path/name
            if p.is_symlink() or not p.is_file():
                raise ValueError("A shard file changed during deletion")
            p.rename(staged/name)
            moved.append(name)
    except Exception:
        for name in reversed(moved):
            (staged/name).rename(path/name)
        staged.rmdir()
        raise
    warning=None
    try:
        shutil.rmtree(staged)
    except OSError:
        warning="Dataset unlisted; some files remain in training_data deletion staging."
    try:
        path.rmdir()
    except OSError:
        pass  # Keep unrelated files.
    return warning


def remove(ref):
    """Remove a library item without modifying the applied training config."""
    if not isinstance(ref,str):
        raise ValueError("Invalid dataset reference")
    with state.lock:
        if ref.startswith("prepared:"):
            import server_corpus
            jid=ref.split(":",1)[1]
            server_corpus.job_dir(jid)  # Reject malformed IDs before checking references.
            guard_removal(ref,kind="prepared")
            result=server_corpus.remove(jid)
        elif ref.startswith("upload:"):
            kind,uid=training.parse_corpus_ref(ref)
            training.delete_upload(uid)
            result={"removed":ref}
        elif ref.startswith(("file:","shards:")):
            path,kind,_=resolve_local(ref)
            guard_removal(ref,path,kind=kind)
            result={"removed":ref}
            if kind=="shards":
                warning=_remove_shards(path)
                if warning:
                    result["cleanup_warning"]=warning
            else:
                path.unlink()
        else:
            raise ValueError("Bundled samples and externally configured files are read-only")
    state.event("Coordinator","Dataset removed: "+ref)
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
        if request.method=="DELETE":
            return server_auth.json_response(remove(request.args.get("ref")))
        body=request.get_json(force=True)
        return server_auth.json_response(bind(body.get("ref"),body.get("training",{})))
    except (tx.ConfigBusy, DatasetInUse) as ex:
        return server_auth.json_response({"error":str(ex)},code=409)
    except (ValueError,TypeError,KeyError,AttributeError,OSError) as ex:
        return server_auth.json_response({"error":str(ex)},code=400)
