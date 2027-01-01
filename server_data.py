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
from data_recipe import PRETRAINING_DEFAULTS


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
    if kind == "file" and path.is_file() and path.suffix.lower() in (".txt",".jsonl"):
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
            if name.startswith(".") or p.suffix.lower() not in (".txt",".jsonl") or p.is_symlink() or not p.is_file():
                continue
            rel = p.relative_to(base).as_posix()
            yield {"ref":"file:"+rel,"filename":rel,"kind":"file","bytes":p.stat().st_size,"format":"jsonl" if p.suffix.lower()==".jsonl" else "text"}


def prepared_entries():
    import server_corpus
    yield from server_corpus.library()


def inventory(listing=None):
    if listing is None:
        with state.lock:
            return inventory(training.list_managed_files())
    # The caller supplying a listing already owns state.lock.
    t = state.settings["training"]
    files = [{**x, "kind":"upload"} for x in listing["uploads"]] + [{**x,"kind":"sample"} for x in listing["samples"]]
    active = listing["active_ref"]
    manual = list(manual_files())
    if not training.is_prepared_corpus(t):
        shard = training.shards_dir_path(t)
        corpus = training.corpus_path(t)
        if not (shard and (shard/dataset.MANIFEST_NAME).is_file()):
            for x in files:
                if x["kind"]=="upload" and training.upload_file_path(x["ref"].split(":",1)[1]).resolve()==corpus.resolve():
                    active=x["ref"];break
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
    rows=files+manual+prepared
    from urllib.parse import urlsplit
    import server_sources
    try:labels={(r["manifest_url"],r.get("contains", "")):r["name"] for r in server_sources.inventory()["sources"]}
    except (OSError,ValueError,TypeError,KeyError):labels={}
    for item in rows:
        name=item["filename"]
        if item["kind"]=="prepared":
            source=item.get("source", "");filt=item.get("filter", "")
            label=labels.get((source,filt))
            if not label:
                url=urlsplit(source);label=url.hostname or "Acquired dataset"
                if filt:label+=" / "+filt.strip("/")
            name=label+" · "+name[-8:]
        item["display_name"]=name
    snapshot=_removal_contexts()
    for item in rows:
        kind=item["kind"];ref=item["ref"]
        item["graph_selectable"]=kind in ("upload","sample","file","shards","prepared")
        if kind not in ("upload","file","shards","prepared"):continue
        try:
            path=None if kind=="prepared" else resolve_local(ref)[0]
            item["delete_blockers"],item["delete_warnings"]=removal_dependencies(ref,path,kind=kind,snapshot=snapshot)
        except (OSError,ValueError,TypeError,KeyError):
            item["delete_blockers"]=["Dataset disappeared or could not be inspected; refresh library."]
    return {"files":rows,"active_ref":active,"directory":"training_data/",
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


def apply_dataset_recipe(t,p):
    """Resolve the same exact DatasetRef for a graph or an explicit library recipe."""
    import server_corpus
    ref=p["ref"]
    if not isinstance(ref,str) or not ref or ref=="current":raise ValueError("Select an exact dataset from the library")
    if type(p["allow_partial"]) is not bool:raise ValueError("allow_partial must be boolean")
    c=t["corpus"]
    if ref.startswith("prepared:"):
        jid=ref.split(":",1)[1];r=server_corpus.result(jid)
        if not r["tiles"] or (not r["complete"] and not p["allow_partial"]):
            raise ValueError("Dataset is incomplete; choose an explicitly allowed partial corpus")
        c.update(source="prepared",build_id=jid,tiles=r["tiles"],shards_dir="")
    else:
        path,kind,_=resolve_local(ref)
        c.update(source="upload" if kind=="upload" else "bundled" if kind=="sample" else "path",
                 path=str(path) if kind!="shards" else c["path"],shards_dir=str(path) if kind=="shards" else "")
    c.update(token_budget=p["token_budget"],token_budget_mode=p.get("token_budget_mode","up_to"))
    t["hyperparameters"].update(train_val_split=1-float(p["validation_fraction"]),seed=p["seed"])
    return ref


def preparation_recipe(raw, *, resolve=True):
    """Independent library recipe; deliberately never reads the classic training config."""
    import server_posttraining as post
    d={**PRETRAINING_DEFAULTS,"ref":"","objective":"pretraining","base_model":"","allow_partial":False}
    if not isinstance(raw,dict) or set(raw)-set(d):raise ValueError("Invalid library preparation recipe")
    d.update(raw)
    if not isinstance(d["ref"],str) or (resolve and not d["ref"]) or d["ref"]=="current":raise ValueError("Select an exact dataset from the library")
    if type(d["allow_partial"]) is not bool:raise ValueError("allow_partial must be boolean")
    if d["token_budget_mode"] not in ("up_to","exact"):raise ValueError("Choose up_to or exact token budget mode")
    if d["objective"] not in ("pretraining","sft","continued"):raise ValueError("Invalid preparation objective")
    specialists=d["specialist_count"]
    if type(specialists) is not int or not 0<=specialists<=64:
        raise ValueError("Specialist count must be an integer from 0 to 64")
    if specialists and d["objective"]!="pretraining":
        raise ValueError("Specialist shards are only supported for independent FlexOlmo pretraining")
    if d["objective"]=="pretraining":
        if d["base_model"]:raise ValueError("Pretraining uses its own tokenizer, not a base model")
        t=config.operator_default_training()
        if resolve:apply_dataset_recipe(t,d)
        else:
            t["corpus"].update(token_budget=d["token_budget"],token_budget_mode=d["token_budget_mode"])
            t["hyperparameters"].update(train_val_split=1-float(d["validation_fraction"]),seed=d["seed"])
        t["experts"]=[]
        t["tokenizer"].update(type=d["tokenizer_type"],vocab_size=d["vocab_size"],path="")
        t["model"].update(vocab_size=d["vocab_size"],ctx_len=d["context_length"])
        if specialists:
            # The preparation identity depends on partition count, not the
            # model's width or layer count. Use a valid FlexOlmo shape to derive
            # the same reference + specialist partition count as graph training.
            t["model"].update(arch_type="flexolmo",flex_top_k=min(4,specialists+1),grad_checkpointing=False)
            width=t["model"]["d_model"]*t["model"]["ffn_mult"]
            t["experts"]=[{"name":f"specialist{i}","width":width} for i in range(specialists)]
        t=config.validate_training(t)
        if t["tokenizer"]["vocab_size"]!=d["vocab_size"]:raise ValueError("Byte tokenizer needs vocabulary size 256")
        return d,t,None,None
    if not resolve:raise ValueError("Resolve the posttraining dataset before preparing it")
    if d["objective"]=="sft" and d["token_budget_mode"]!="up_to":
        raise ValueError("SFT uses an upper token budget for complete masked examples")
    p=post.validate({"base_model":d["base_model"],"dataset":d["ref"],"objective":d["objective"],
        "sequence_length":d["context_length"],"token_budget":d["token_budget"],"token_budget_mode":d["token_budget_mode"],"val_ratio":d["validation_fraction"],"seed":d["seed"],"allow_partial":d["allow_partial"]})
    _,_,_,t,_=post.training_for(p)
    t["corpus"]["token_budget_mode"]=d["token_budget_mode"]
    d["tokenizer_type"]=t["tokenizer"]["type"];d["vocab_size"]=t["tokenizer"]["vocab_size"]
    return d,t,p["objective"],post.sequence_length(t,p)


def prepared_token_inventory():
    """Saved pretraining preparations for the exact Prepared Dataset Library node.

    Do not scan/tokenize source data or open remote peers while drawing the
    selector. Availability and pinned result identity are verified at preflight.
    """
    import server_preprocessing as sp
    import preprocessing
    root=sp.root()
    rows=[]
    if not root.is_dir():return {"preparations":rows}
    for path in sorted(root.glob("*/status.json")):
        try:
            pid=path.parent.name
            if sp.directory(pid)!=path.parent or path.is_symlink() or path.parent.is_symlink():continue
            status=json.loads(path.read_text())
            recipe=status.get("library_recipe")
            if status.get("status")!="complete" or status.get("id")!=pid or not isinstance(recipe,dict) or recipe.get("objective")!="pretraining":continue
            artifact=path.parent/"result.json"
            spec_file=path.parent/"spec.json"
            if artifact.is_symlink() or not artifact.is_file() or spec_file.is_symlink() or not spec_file.is_file():continue
            spec=json.loads(spec_file.read_text())
            result=json.loads(artifact.read_text())
            if spec.get("schema")!=2 or preprocessing.identity(spec)!=pid or result.get("recipe_id")!=pid or not result.get("shards"):continue
            preprocessing.validate_result(result,spec)
            tokens=sum(row[k]["size_bytes"]//4 for row in result["shards"] for k in ("train","val"))
            rows.append({"id":pid,"library_recipe":recipe,"status":"complete","tokens":tokens,
                         "tokenizer_hash":result["tokenizer_hash"],"shard_count":len(result["shards"]),
                         "result_sha256":hash_file(artifact)[0],"worker":status.get("worker"),
                         "underfilled":result.get("underfilled",False),"deduplicate":result.get("deduplicate_requested",False)})
        except (OSError,ValueError,TypeError,KeyError):continue
    return {"preparations":rows}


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
    if (set(patch.get("corpus",{}))-{"min_bytes","max_bytes","token_budget","token_budget_mode"} or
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


def _checkpoint_files(directory):
    """Metrics, tokenizer and run metadata alone cannot resume training."""
    import re
    return sorted(p.name for p in directory.iterdir()
                  if (p.name=="merged.safetensors" or re.fullmatch(r"(?:trunk|baseline|expert[0-9]+)\.pt",p.name))
                  and (p.is_file() or p.is_symlink()))


def _removal_contexts():
    """Snapshot dependencies under the coordinator lock, once per inventory."""
    contexts=[(state.settings["training"],None,"Dataset is selected in Training Configuration; select another dataset first.",True)]
    unverifiable=[]
    import server_preprocessing
    for t,pid in server_preprocessing.active_training():
        contexts.append((t,None,"Active data preparation "+pid[:12]+".",True))
    for name,job in [*state.jobs.items(),*state.active.items(),*((j["node"],j) for j in state.preparing_jobs.values())]:
        if isinstance(job.get("training"),dict):
            contexts.append((job["training"],None,f"Preparing, queued or running job on {name} ({job.get('run_id') or job.get('type','training')}).",True))
    for job in state.evaluating_runs.values():
        contexts.append((job["training"],None,f"Evaluating run {job['run_id']}.",True))
    if state.RUN.is_dir():
        for directory in sorted(state.RUN.iterdir()):
            meta_path=directory/"run.json"
            if not meta_path.is_file():
                continue
            if directory.is_symlink() or meta_path.is_symlink():
                unverifiable.append("Cannot verify linked saved run "+directory.name+".");continue
            # A failed preflight or deletion of the last model leaves metadata
            # and job history. Neither should hold a dataset hostage forever.
            try:
                checkpoints=_checkpoint_files(directory)
            except OSError:
                unverifiable.append("Cannot inspect saved run "+directory.name+".");continue
            preparing=(directory.name==state.active_run_id and
                       (state.merge_running or (state.pipeline or {}).get("status")=="running"))
            if not checkpoints and not preparing:
                continue
            try:
                meta=json.loads(meta_path.read_text(encoding="utf-8"))
                if meta.get("imported"):continue
                t=meta["training"]
                if not isinstance(t,dict) or not isinstance(t.get("corpus"),dict):
                    raise ValueError("Invalid training metadata")
                desc="Saved run "+directory.name+" ("+", ".join(checkpoints)+")."
                if preparing and not checkpoints:desc="Active pipeline run "+directory.name+"."
                contexts.append((t,meta,desc,preparing or state.inference_lock.locked()))
            except (OSError,ValueError,TypeError,KeyError,AttributeError):
                unverifiable.append("Cannot verify dataset references in saved run "+directory.name+".")
    managed=training.active_managed_corpus()
    return contexts,unverifiable,managed.get("ref") if managed else None


def removal_dependencies(ref, path=None, *, kind, snapshot=None):
    """Distinguish hard live dependencies from overridable historical warnings."""
    target=Path(path).resolve() if path is not None else None
    prepared_id=ref.split(":",1)[1] if kind=="prepared" else None
    contexts,unverifiable,managed_ref=snapshot if snapshot is not None else _removal_contexts()

    def matches(value, directory=False):
        if target is None or not isinstance(value,str) or not value:
            return False
        candidate=(state.ROOT/value).resolve()
        return (candidate==target or (kind=="shards" and candidate.is_relative_to(target))
                or (directory and target.is_relative_to(candidate)))

    def conflicts(t,meta):
        c=t.get("corpus",{})
        if prepared_id:
            return c.get("source")=="prepared" and c.get("build_id")==prepared_id
        if c.get("source")!="prepared":
            # A valid binary shard manifest overrides the dormant text path.
            candidate=c.get("shards_dir")
            selected_shards=bool(candidate and (state.ROOT/candidate/dataset.MANIFEST_NAME).is_file())
            if selected_shards:
                if matches(candidate,directory=True):return True
            elif matches(c.get("path")):
                return True
            elif kind=="upload" and not c.get("path") and meta and ref in (meta.get("corpus_ref"),meta.get("corpus_upload_id")):
                return True
        tok=t.get("tokenizer",{})
        return tok.get("type")=="bpe" and matches(tok.get("path"))

    reasons=[]
    warnings=list(unverifiable)
    if kind=="upload" and ref==managed_ref:
        reasons.append(contexts[0][2])
    for t,meta,desc,mandatory in contexts:
        target_list=reasons if mandatory else warnings
        try:
            if conflicts(t,meta):target_list.append(desc)
        except (OSError,ValueError,TypeError,AttributeError):
            target_list.append("Cannot verify "+desc)
    if prepared_id:
        import server_corpus
        with server_corpus._lock:
            if prepared_id in server_corpus._active:
                reasons.append("Acquisition is running; cancel it first.")
    return list(dict.fromkeys(reasons)),list(dict.fromkeys(warnings))


def guard_removal(ref,path=None,*,kind,force=False):
    if type(force) is not bool:raise ValueError("force must be true or false")
    reasons,warnings=removal_dependencies(ref,path,kind=kind)
    if reasons:
        raise DatasetInUse("Dataset cannot be deleted: "+" ".join(reasons))
    if warnings and not force:
        raise DatasetInUse("Historical run references; use --force to remove the dataset without deleting weights. Continuing or evaluating affected runs may require restoring data. "+" ".join(warnings))
    return warnings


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


def remove(ref,*,force=False):
    """Remove a library item without modifying the applied training config."""
    if not isinstance(ref,str):
        raise ValueError("Invalid dataset reference")
    with state.lock:
        if ref.startswith("prepared:"):
            import server_corpus
            jid=ref.split(":",1)[1]
            server_corpus.job_dir(jid)  # Reject malformed IDs before checking references.
            guard_removal(ref,kind="prepared",force=force)
            result=server_corpus.remove(jid)
        elif ref.startswith("upload:"):
            kind,uid=training.parse_corpus_ref(ref)
            training.delete_upload(uid,force=force)
            result={"removed":ref}
        elif ref.startswith(("file:","shards:")):
            path,kind,_=resolve_local(ref)
            guard_removal(ref,path,kind=kind,force=force)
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
            force=request.args.get("force","false")
            if force not in ("true","false"):raise ValueError("force must be true or false")
            return server_auth.json_response(remove(request.args.get("ref"),force=force=="true"))
        body=request.get_json(force=True)
        return server_auth.json_response(bind(body.get("ref"),body.get("training",{})))
    except (tx.ConfigBusy, DatasetInUse) as ex:
        return server_auth.json_response({"error":str(ex)},code=409)
    except (ValueError,TypeError,KeyError,AttributeError,OSError) as ex:
        return server_auth.json_response({"error":str(ex)},code=400)
