"""Verified prepared-dataset references used by native worker services."""
import hashlib
import json
import preprocessing
import server_data
import server_preprocessing
import tokenizer

def _read_result(pid):
    folder=server_preprocessing.directory(pid);path=folder/"result.json"
    if folder.is_symlink() or path.is_symlink() or not path.is_file():
        raise ValueError("Prepared dataset is missing")
    raw=path.read_bytes()
    return json.loads(raw),hashlib.sha256(raw).hexdigest()


def prepared_artifact(pid,expected_hash="",*,producer=None):
    """Resolve and verify a single immutable prepared product from the library."""
    if not isinstance(pid,str) or not pid:raise ValueError("Select a prepared dataset from the library")
    folder=server_preprocessing.directory(pid)
    status_path=folder/"status.json"
    if folder.is_symlink() or status_path.is_symlink():raise ValueError("Invalid preparation library entry")
    status=json.loads(status_path.read_text())
    recipe=status.get("library_recipe")
    if status.get("status")!="complete" or status.get("id")!=pid or not isinstance(recipe,dict) or recipe.get("objective","pretraining")!="pretraining":
        raise ValueError("Choose a completed pretraining preparation with its exact library recipe")
    d,t,objective,seq=server_data.preparation_recipe(recipe)
    spec,_,_=server_preprocessing.snapshot(t,deduplicate=bool(status.get("deduplicate",False)))
    # Older recipes without a persisted spec fail safely on mismatch rather
    # than being silently re-interpreted under the new token-budget contract.
    spec_path=folder/"spec.json"
    if spec_path.is_file():
        if spec_path.is_symlink():raise ValueError("Invalid prepared dataset specification")
        pinned=json.loads(spec_path.read_text())
        if pinned!=spec:raise ValueError("Preparation recipe/source changed; re-prepare the dataset")
    if preprocessing.identity(spec)!=pid:raise ValueError("Preparation recipe/source changed; re-prepare the dataset")
    result,digest=_read_result(pid)
    if expected_hash and digest!=expected_hash:raise ValueError("Prepared dataset result changed; select its exact new identity")
    product=server_preprocessing.lookup(t,spec=spec)
    if product!=result:raise ValueError("Prepared artifact changed during verification")
    tok=tokenizer.ByteTokenizer() if d["tokenizer_type"]=="byte" else tokenizer.BPETokenizer.from_json(product["tokenizer_json"])
    counts=[{split:row[split]["size_bytes"]//4 for split in ("train","val")} for row in product["shards"]]
    return {"type":"PreparedDataset","pending":False,"producer":producer,"recipe":d,
            "preparation_id":pid,"preparation_sha256":digest,"tokenizer_hash":tok.sha256(),
            "actual_vocab_size":tok.vocab_size,"shard_count":len(counts),
            "tokens":sum(sum(row.values()) for row in counts),"counts":counts}


def inspect_prepared(value):
    if value.get("type")!="PreparedDataset" or value.get("pending"):
        raise ValueError("Prepared dataset has not been materialized")
    actual=prepared_artifact(value["preparation_id"],value["preparation_sha256"],producer=value.get("producer"))
    if actual!=value:raise ValueError("Prepared artifact changed after selection")
    return actual


def product_for_artifact(value):
    actual=inspect_prepared(value)
    product,digest=_read_result(actual["preparation_id"])
    if digest!=actual["preparation_sha256"]:raise ValueError("Prepared result changed before dispatch")
    return product
