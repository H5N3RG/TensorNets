"""Modular data providers, Hugging Face Hub browser, reproducible manifests, and independent worker streaming."""
import hashlib
import json
import math
import os
import random
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

DATA_PROVIDERS = ("local", "huggingface")
HF_MODES = ("distributed", "stream", "local")
MANIFEST_SCHEMA_VERSION = 1

HF_HUB_API_BASE = "https://huggingface.co/api/datasets"
HF_DATASETS_SERVER_BASE = "https://datasets-server.huggingface.co"

_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*(?:/[A-Za-z0-9][A-Za-z0-9._-]*)?$")
_ENV_NAME_RE = re.compile(r"^[A-Z_][A-Z0-9_]{0,63}$")
_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9._:@+-]{1,128}$")

CURATED_HF_PRESETS = (
    {
        "repo_id": "HuggingFaceFW/fineweb-edu",
        "config": "sample-10BT",
        "split": "train",
        "text_field": "text",
        "label": "FineWeb-Edu (10BT)",
        "description": "High-quality educational web text filtered for LLM pretraining.",
        "license": "ODC-By",
        "gated": False,
        "languages": ["en"],
    },
    {
        "repo_id": "HuggingFaceFW/fineweb-2",
        "config": "deu_Latn",
        "split": "train",
        "text_field": "text",
        "label": "FineWeb-2 (German)",
        "description": "Multilingual web pretraining corpus (German Latin-script subset).",
        "license": "ODC-By",
        "gated": False,
        "languages": ["de"],
    },
    {
        "repo_id": "HuggingFaceTB/cosmopedia",
        "config": "stories",
        "split": "train",
        "text_field": "text",
        "label": "Cosmopedia",
        "description": "Synthetic textbooks, stories, and educational explanations.",
        "license": "Apache-2.0",
        "gated": False,
        "languages": ["en"],
    },
    {
        "repo_id": "HuggingFaceTB/smollm-corpus",
        "config": "fineweb-edu-dedup",
        "split": "train",
        "text_field": "text",
        "label": "SmolLM-Corpus",
        "description": "Deduplicated educational corpus curated for compact language models.",
        "license": "ODC-By",
        "gated": False,
        "languages": ["en"],
    },
    {
        "repo_id": "HuggingFaceTB/finemath",
        "config": "finemath-4plus",
        "split": "train",
        "text_field": "text",
        "label": "FineMath (4+)",
        "description": "Mathematical reasoning and problem-solving web documents.",
        "license": "ODC-By",
        "gated": False,
        "languages": ["en"],
    },
    {
        "repo_id": "bigcode/the-stack-v2",
        "config": "default",
        "split": "train",
        "text_field": "content",
        "label": "The Stack v2",
        "description": "Permissively licensed source code corpus (requires HF access grant).",
        "license": "Various",
        "gated": True,
        "languages": ["code"],
    },
)

CURATED_BY_REPO = {p["repo_id"]: p for p in CURATED_HF_PRESETS}


class HFHubError(RuntimeError):
    """Raised when Hugging Face Hub or Datasets Server cannot be reached or returns an error."""


def default_hf_dataset():
    return {
        "mode": "distributed",
        "token_budget": 80_000_000,
        "seed": 42,
        "val_ratio": 0.05,
        "hf_token_env": "HF_TOKEN",
        "sources": [],
    }


def _validate_repo_id(value, label="repo_id"):
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string.")
    s = value.strip()
    if not s or len(s) > 160 or ".." in s or not _REPO_ID_RE.match(s):
        raise ValueError(f"Invalid Hugging Face dataset repo_id: {value!r}")
    return s


def _validate_env_name(value, label="hf_dataset.hf_token_env"):
    if value is None:
        return "HF_TOKEN"
    if not isinstance(value, str):
        raise ValueError(f"{label} must be an environment variable name string.")
    s = value.strip()
    if not s:
        return ""
    if s.startswith("hf_") or not _ENV_NAME_RE.match(s):
        raise ValueError(
            f"{label} must be an environment variable name (e.g. 'HF_TOKEN'), never a raw token value."
        )
    return s


def _validate_source(raw, idx=0):
    if not isinstance(raw, dict):
        raise ValueError(f"hf_dataset.sources[{idx}] must be an object.")
    repo_id = _validate_repo_id(raw.get("repo_id"), f"hf_dataset.sources[{idx}].repo_id")
    cfg = raw.get("config", "")
    if cfg is None:
        cfg = ""
    if not isinstance(cfg, str) or len(cfg) > 128 or (cfg.strip() and not _SAFE_TOKEN_RE.match(cfg.strip())):
        raise ValueError(f"hf_dataset.sources[{idx}].config is invalid.")
    split = raw.get("split", "train")
    if not isinstance(split, str) or not split.strip() or len(split) > 64 or not _SAFE_TOKEN_RE.match(split.strip()):
        raise ValueError(f"hf_dataset.sources[{idx}].split is invalid.")
    text_field = raw.get("text_field", "text")
    if not isinstance(text_field, str) or not text_field.strip() or len(text_field) > 64 or not _SAFE_TOKEN_RE.match(text_field.strip()):
        raise ValueError(f"hf_dataset.sources[{idx}].text_field is invalid.")
    w = raw.get("weight", 1.0)
    if isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(w) or w <= 0 or w > 1000:
        raise ValueError(f"hf_dataset.sources[{idx}].weight must be a positive number.")
    rev = raw.get("revision", "main")
    if rev is None:
        rev = "main"
    if not isinstance(rev, str) or len(rev) > 128 or (rev.strip() and not _SAFE_TOKEN_RE.match(rev.strip())):
        raise ValueError(f"hf_dataset.sources[{idx}].revision is invalid.")
    return {
        "repo_id": repo_id,
        "config": cfg.strip(),
        "split": split.strip(),
        "text_field": text_field.strip(),
        "weight": round(float(w), 6),
        "revision": rev.strip() or "main",
    }


def validate_hf_dataset(raw):
    base = default_hf_dataset()
    if raw is None:
        return base
    if not isinstance(raw, dict):
        raise ValueError("training.hf_dataset must be an object.")
    merged = {**base, **raw}
    mode = merged.get("mode", "distributed")
    if mode not in HF_MODES:
        raise ValueError(f"hf_dataset.mode must be one of {', '.join(HF_MODES)}, got {mode!r}.")
    tb = merged.get("token_budget")
    if isinstance(tb, bool) or not isinstance(tb, int) or tb < 1024 or tb > 10_000_000_000_000:
        raise ValueError("hf_dataset.token_budget must be an integer between 1024 and 10000000000000.")
    seed = merged.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 or seed > 2_147_483_647:
        raise ValueError("hf_dataset.seed must be an integer between 0 and 2147483647.")
    vr = merged.get("val_ratio")
    if isinstance(vr, bool) or not isinstance(vr, (int, float)) or not math.isfinite(vr) or vr < 0.01 or vr > 0.2:
        raise ValueError("hf_dataset.val_ratio must be a number between 0.01 and 0.2.")
    env_name = _validate_env_name(merged.get("hf_token_env", "HF_TOKEN"))
    sources_raw = merged.get("sources")
    if sources_raw is None:
        sources_raw = []
    if not isinstance(sources_raw, list) or len(sources_raw) > 32:
        raise ValueError("hf_dataset.sources must be a list of at most 32 sources.")
    sources = [_validate_source(s, i) for i, s in enumerate(sources_raw)]
    return {
        "mode": mode,
        "token_budget": int(tb),
        "seed": int(seed),
        "val_ratio": round(float(vr), 6),
        "hf_token_env": env_name,
        "sources": sources,
    }


def normalize_sources(sources):
    """Return validated sources with weights normalized to sum to 1.0."""
    clean = [_validate_source(s, i) for i, s in enumerate(sources)]
    if not clean:
        return []
    total = sum(s["weight"] for s in clean)
    if total <= 0:
        raise ValueError("Total source weight must be positive.")
    out = []
    running = 0.0
    for i, s in enumerate(clean):
        if i == len(clean) - 1:
            norm_w = round(max(1e-6, 1.0 - running), 6)
        else:
            norm_w = round(s["weight"] / total, 6)
            running += norm_w
        out.append({
            "repo_id": s["repo_id"],
            "config": s["config"],
            "split": s["split"],
            "text_field": s["text_field"],
            "weight": norm_w,
            "revision": s["revision"],
        })
    return out


def estimate_token_budget(param_count, tokens_per_param=20):
    """Chinchilla-style token budget recommendation and uint32 tokenized size estimate."""
    params = max(1, int(param_count))
    tpp = max(1, int(tokens_per_param))
    recommended = params * tpp
    uint32_bytes = recommended * 4
    return {
        "param_count": params,
        "tokens_per_param": tpp,
        "recommended_tokens": recommended,
        "estimated_uint32_bytes": uint32_bytes,
        "estimated_uint32_mb": round(uint32_bytes / (1024 * 1024), 2),
        "estimated_uint32_gb": round(uint32_bytes / (1024 ** 3), 3),
    }


def gated_sources_warning(hf_cfg):
    """Return a clear warning if a configured source is known gated and the HF token env var is unset."""
    if not isinstance(hf_cfg, dict):
        return None
    env_name = hf_cfg.get("hf_token_env") or "HF_TOKEN"
    has_token = bool(env_name and os.environ.get(env_name))
    gated = []
    for s in hf_cfg.get("sources") or []:
        rid = s.get("repo_id", "")
        preset = CURATED_BY_REPO.get(rid)
        if (preset and preset.get("gated")) or s.get("gated") is True:
            gated.append(rid)
    if gated and not has_token:
        return (
            f"Gated Hugging Face dataset(s) configured ({', '.join(gated)}) "
            f"but environment variable {env_name} is not set."
        )
    return None


def build_dataset_manifest(training_cfg, tokenizer_hash, shard_index=0, shard_count=1):
    """Build a compact, deterministic, secret-free Dataset Manifest for independent worker streaming."""
    if not isinstance(training_cfg, dict):
        raise ValueError("training_cfg must be an object.")
    hf = validate_hf_dataset(training_cfg.get("hf_dataset"))
    if not hf["sources"]:
        raise ValueError("At least one Hugging Face dataset source is required to build a manifest.")
    if not isinstance(tokenizer_hash, str) or not tokenizer_hash.strip():
        raise ValueError("tokenizer_hash must be a non-empty SHA-256 string.")
    if isinstance(shard_count, bool) or not isinstance(shard_count, int) or shard_count < 1:
        raise ValueError("shard_count must be an integer >= 1.")
    if isinstance(shard_index, bool) or not isinstance(shard_index, int) or not (0 <= shard_index < shard_count):
        raise ValueError(f"shard_index must be in 0..{shard_count - 1}.")

    norm_sources = normalize_sources(hf["sources"])
    canonical_body = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "provider": "huggingface",
        "mode": hf["mode"],
        "seed": hf["seed"],
        "token_budget": hf["token_budget"],
        "val_ratio": hf["val_ratio"],
        "tokenizer_hash": tokenizer_hash.strip(),
        "shard_count": shard_count,
        "sources": norm_sources,
    }
    canonical_json = json.dumps(canonical_body, sort_keys=True, separators=(",", ":"))
    manifest_id = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()[:16]

    # Strict allowlist: never include tokens, env var values, local paths, or corpus text.
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "manifest_id": manifest_id,
        "provider": "huggingface",
        "mode": hf["mode"],
        "seed": hf["seed"],
        "token_budget": hf["token_budget"],
        "val_ratio": hf["val_ratio"],
        "tokenizer_hash": tokenizer_hash.strip(),
        "shard_index": shard_index,
        "shard_count": shard_count,
        "sources": norm_sources,
    }


def verify_manifest_tokenizer(manifest, tok):
    """Ensure the worker's tokenizer matches the manifest's tokenizer_hash."""
    expected = (manifest or {}).get("tokenizer_hash") or ""
    actual = tok.sha256()
    if not expected or actual != expected:
        raise ValueError(
            f"Tokenizer hash mismatch: manifest expects {expected!r}, worker has {actual!r}."
        )
    return True


def _hf_auth_headers(hf_token_env="HF_TOKEN"):
    headers = {
        "Accept": "application/json",
        "User-Agent": "TensorNets/1.0",
    }
    env_name = _validate_env_name(hf_token_env)
    if env_name:
        tok = os.environ.get(env_name, "").strip()
        if tok:
            headers["Authorization"] = f"Bearer {tok}"
    return headers


def _http_get_json(url, *, timeout=8.0, hf_token_env="HF_TOKEN", http_get=None):
    if http_get is not None:
        return http_get(url, timeout=timeout)
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or parsed.hostname not in ("huggingface.co", "datasets-server.huggingface.co"):
        raise HFHubError(f"Refusing non-HuggingFace URL: {url}")
    req = urllib.request.Request(url, headers=_hf_auth_headers(hf_token_env), method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw)
    except urllib.error.HTTPError as ex:
        raise HFHubError(f"Hugging Face HTTP {ex.code} for {parsed.path}") from ex
    except urllib.error.URLError as ex:
        raise HFHubError(f"Hugging Face unreachable: {ex.reason}") from ex
    except (TimeoutError, OSError, json.JSONDecodeError) as ex:
        raise HFHubError(f"Hugging Face request failed: {ex}") from ex


def _extract_license(item):
    card = item.get("cardData") if isinstance(item.get("cardData"), dict) else {}
    lic = card.get("license")
    if isinstance(lic, list) and lic:
        return str(lic[0])[:64]
    if isinstance(lic, str) and lic.strip():
        return lic.strip()[:64]
    for tag in item.get("tags") or []:
        if isinstance(tag, str) and tag.startswith("license:"):
            return tag.split(":", 1)[1][:64]
    return "unknown"


def search_hf_datasets(query, limit=12, *, timeout=8.0, hf_token_env="HF_TOKEN", http_get=None):
    """Search Hugging Face Hub datasets and return sanitized metadata."""
    q = (query or "").strip()
    lim = max(1, min(30, int(limit)))
    params = urllib.parse.urlencode({
        "search": q,
        "sort": "downloads",
        "direction": "-1",
        "limit": lim,
    })
    url = f"{HF_HUB_API_BASE}?{params}"
    data = _http_get_json(url, timeout=timeout, hf_token_env=hf_token_env, http_get=http_get)
    if not isinstance(data, list):
        return []
    results = []
    for item in data[:lim]:
        if not isinstance(item, dict):
            continue
        rid = item.get("id") or item.get("repo_id") or ""
        if not isinstance(rid, str) or not _REPO_ID_RE.match(rid):
            continue
        gated_val = item.get("gated", False)
        gated = bool(gated_val) and str(gated_val).lower() not in ("false", "0", "none", "")
        tags = [str(t)[:40] for t in (item.get("tags") or [])[:8] if isinstance(t, str)]
        desc = item.get("description") or ""
        if not isinstance(desc, str):
            desc = ""
        results.append({
            "repo_id": rid,
            "downloads": int(item.get("downloads") or 0),
            "likes": int(item.get("likes") or 0),
            "license": _extract_license(item),
            "gated": gated,
            "tags": tags,
            "description": desc.strip()[:240],
        })
    return results


def inspect_hf_dataset(repo_id, *, timeout=8.0, hf_token_env="HF_TOKEN", http_get=None):
    """Fetch dataset metadata and available configs/splits from HF Hub & Datasets Server."""
    rid = _validate_repo_id(repo_id)
    meta_url = f"{HF_HUB_API_BASE}/{urllib.parse.quote(rid, safe='/')}"
    meta = _http_get_json(meta_url, timeout=timeout, hf_token_env=hf_token_env, http_get=http_get)
    if not isinstance(meta, dict):
        raise HFHubError("Unexpected metadata response from Hugging Face Hub.")

    splits_url = f"{HF_DATASETS_SERVER_BASE}/splits?{urllib.parse.urlencode({'dataset': rid})}"
    splits_list = []
    configs_set = []
    splits_error = None
    try:
        sdata = _http_get_json(splits_url, timeout=timeout, hf_token_env=hf_token_env, http_get=http_get)
        for sp in (sdata.get("splits") if isinstance(sdata, dict) else None) or []:
            if not isinstance(sp, dict):
                continue
            c = str(sp.get("config") or "default")[:128]
            s = str(sp.get("split") or "train")[:64]
            splits_list.append({"config": c, "split": s})
            if c not in configs_set:
                configs_set.append(c)
    except HFHubError as ex:
        splits_error = str(ex)

    preset = CURATED_BY_REPO.get(rid)
    suggested_config = preset["config"] if preset else (configs_set[0] if configs_set else "default")
    suggested_split = preset["split"] if preset else (splits_list[0]["split"] if splits_list else "train")
    suggested_text_field = preset["text_field"] if preset else "text"

    gated_val = meta.get("gated", False)
    gated = bool(gated_val) and str(gated_val).lower() not in ("false", "0", "none", "")
    desc = meta.get("description") or ""
    return {
        "repo_id": rid,
        "license": _extract_license(meta),
        "gated": gated,
        "downloads": int(meta.get("downloads") or 0),
        "likes": int(meta.get("likes") or 0),
        "description": str(desc).strip()[:300],
        "configs": configs_set,
        "splits": splits_list[:60],
        "splits_error": splits_error,
        "suggested_config": suggested_config,
        "suggested_split": suggested_split,
        "suggested_text_field": suggested_text_field,
    }


AUTO_BPE_SAMPLE_MAX_BYTES = 2_000_000
AUTO_BPE_SAMPLE_MAX_ROWS = 2000


def sample_hf_manifest_text(
    manifest,
    max_bytes=AUTO_BPE_SAMPLE_MAX_BYTES,
    max_rows=AUTO_BPE_SAMPLE_MAX_ROWS,
    *,
    hf_token_env="HF_TOKEN",
    backend="auto",
    http_get=None,
    load_dataset_fn=None,
):
    """Deterministically sample plain text from a Hugging Face dataset manifest.

    Accepts either a Dataset Manifest (as built by build_dataset_manifest) or a
    training config dict containing 'hf_dataset'. Sources are mixed by their
    configured weights using the manifest seed, reading every row (shard 0 of 1).
    Sampling stops once max_bytes of UTF-8 text or max_rows documents are collected.
    Returns a list of text strings. No secrets are read from or written to the manifest.
    """
    if not isinstance(manifest, dict):
        raise ValueError("manifest must be an object.")
    if manifest.get("provider") != "huggingface":
        if "hf_dataset" in manifest or "data_provider" in manifest:
            byte_hash = hashlib.sha256(b"tensornets-byte-tokenizer-v1").hexdigest()
            manifest = build_dataset_manifest(manifest, byte_hash, shard_index=0, shard_count=1)
        else:
            raise ValueError("Invalid Hugging Face dataset manifest.")
    byte_tok = _ByteHashTokenizer()
    sample_manifest = dict(manifest)
    sample_manifest["tokenizer_hash"] = byte_tok.sha256()
    sample_manifest["shard_index"] = 0
    sample_manifest["shard_count"] = 1
    streamer = HFManifestStreamer(
        sample_manifest,
        byte_tok,
        hf_token_env=hf_token_env,
        backend=backend,
        http_get=http_get,
        load_dataset_fn=load_dataset_fn,
    )
    max_bytes = max(1, int(max_bytes))
    max_rows = max(1, int(max_rows))
    out = []
    total = 0
    for _src_idx, _row_idx, _split, text in streamer.iter_samples():
        if not text:
            continue
        size = len(text.encode("utf-8"))
        if total + size > max_bytes:
            remaining = max_bytes - total
            if remaining > 0:
                clipped = text.encode("utf-8")[:remaining].decode("utf-8", errors="ignore")
                if clipped:
                    out.append(clipped)
                    total += len(clipped.encode("utf-8"))
            break
        out.append(text)
        total += size
        if len(out) >= max_rows or total >= max_bytes:
            break
    return out


class _ByteHashTokenizer:
    """Minimal stand-in exposing the byte tokenizer hash for manifest verification."""

    def sha256(self):
        return hashlib.sha256(b"tensornets-byte-tokenizer-v1").hexdigest()


def _extract_text_from_row(row, text_field):
    if not isinstance(row, dict):
        return ""
    val = row.get(text_field)
    if isinstance(val, str):
        return val
    for fallback in ("text", "content", "document", "body"):
        v = row.get(fallback)
        if isinstance(v, str):
            return v
    return ""


class HFManifestStreamer:
    """Independent deterministic worker-side streamer for a TensorNets Dataset Manifest.

    Supports two backends:
    - 'datasets': native Hugging Face datasets library streaming when installed
    - 'http': zero-dependency stdlib HTTP fallback via Datasets Server /rows
    """

    def __init__(
        self,
        manifest,
        tok,
        *,
        cache_dir=None,
        page_size=100,
        timeout=15.0,
        hf_token_env="HF_TOKEN",
        backend="auto",
        http_get=None,
        load_dataset_fn=None,
    ):
        if not isinstance(manifest, dict) or manifest.get("provider") != "huggingface":
            raise ValueError("Invalid Hugging Face dataset manifest.")
        verify_manifest_tokenizer(manifest, tok)
        self.manifest = manifest
        self.tok = tok
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.page_size = max(1, min(100, int(page_size)))
        self.timeout = float(timeout)
        self.hf_token_env = hf_token_env
        self.http_get = http_get
        self.load_dataset_fn = load_dataset_fn
        self.shard_index = int(manifest["shard_index"])
        self.shard_count = max(1, int(manifest["shard_count"]))
        self.seed = int(manifest["seed"])
        self.val_ratio = float(manifest["val_ratio"])
        self.sources = list(manifest["sources"])
        self.worker_token_budget = max(1, int(manifest["token_budget"]) // self.shard_count)
        self.backend = self._resolve_backend(backend)

    def _resolve_backend(self, backend):
        if backend in ("datasets", "http"):
            return backend
        if self.load_dataset_fn is not None:
            return "datasets"
        if self.http_get is not None:
            return "http"
        try:
            import datasets as _hf_datasets  # noqa: F401
            return "datasets"
        except Exception:
            return "http"

    def _iter_source_datasets(self, source):
        loader = self.load_dataset_fn
        if loader is None:
            import datasets as hf_datasets
            loader = hf_datasets.load_dataset
        env_name = _validate_env_name(self.hf_token_env)
        token = os.environ.get(env_name, "").strip() if env_name else None
        kwargs = {
            "split": source["split"],
            "streaming": True,
        }
        if source.get("config"):
            kwargs["name"] = source["config"]
        if source.get("revision"):
            kwargs["revision"] = source["revision"]
        if token:
            kwargs["token"] = token
        ds = loader(source["repo_id"], **kwargs)
        tf = source["text_field"]
        for row_idx, row in enumerate(ds):
            if row_idx % self.shard_count != self.shard_index:
                continue
            text = _extract_text_from_row(row, tf)
            if text:
                yield row_idx, text

    def _iter_source_http(self, source):
        tf = source["text_field"]
        page = 0
        while True:
            global_page = page * self.shard_count + self.shard_index
            offset = global_page * self.page_size
            params = {
                "dataset": source["repo_id"],
                "config": source.get("config") or "default",
                "split": source["split"],
                "offset": offset,
                "length": self.page_size,
            }
            url = f"{HF_DATASETS_SERVER_BASE}/rows?{urllib.parse.urlencode(params)}"
            data = _http_get_json(url, timeout=self.timeout, hf_token_env=self.hf_token_env, http_get=self.http_get)
            rows = data.get("rows") if isinstance(data, dict) else None
            if not rows:
                break
            for local_i, entry in enumerate(rows):
                row = entry.get("row") if isinstance(entry, dict) and "row" in entry else entry
                row_idx = entry.get("row_idx", offset + local_i) if isinstance(entry, dict) else offset + local_i
                text = _extract_text_from_row(row, tf)
                if text:
                    yield int(row_idx), text
            if len(rows) < self.page_size:
                break
            page += 1

    def _iter_source(self, source):
        if self.backend == "datasets":
            return self._iter_source_datasets(source)
        return self._iter_source_http(source)

    def _is_val_sample(self, source_idx, row_idx):
        digest = hashlib.sha256(f"{self.seed}:{source_idx}:{row_idx}".encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], "big") % 10000
        return bucket < int(round(self.val_ratio * 10000))

    def iter_samples(self):
        """Yield deterministic weighted (source_idx, row_idx, split_name, text) tuples for this worker's shard."""
        rng = random.Random(self.seed + self.shard_index)
        active = [
            {
                "idx": i,
                "weight": float(s["weight"]),
                "iter": iter(self._iter_source(s)),
            }
            for i, s in enumerate(self.sources)
        ]
        while active:
            total_w = sum(a["weight"] for a in active)
            r = rng.random() * total_w
            acc = 0.0
            chosen_pos = len(active) - 1
            for pos, item in enumerate(active):
                acc += item["weight"]
                if r <= acc:
                    chosen_pos = pos
                    break
            chosen = active[chosen_pos]
            try:
                row_idx, text = next(chosen["iter"])
            except StopIteration:
                active.pop(chosen_pos)
                continue
            split_name = "val" if self._is_val_sample(chosen["idx"], row_idx) else "train"
            yield chosen["idx"], row_idx, split_name, text

    def _cache_paths(self):
        if self.cache_dir is None:
            return None, None
        mid = self.manifest.get("manifest_id", "manifest")
        prefix = f"{mid}_s{self.shard_index}of{self.shard_count}"
        return self.cache_dir / f"{prefix}_train.u32", self.cache_dir / f"{prefix}_val.u32"

    def materialize_tokens(self, *, ctx_len=128, max_tokens=None):
        """Stream, tokenize, and split into disjoint (train_tokens, val_tokens) int64 arrays up to worker budget."""
        budget = self.worker_token_budget if max_tokens is None else max(1, int(max_tokens))
        tr_path, va_path = self._cache_paths()
        if tr_path is not None and tr_path.is_file() and va_path.is_file():
            tr_arr = np.fromfile(tr_path, dtype=np.uint32).astype(np.int64)
            va_arr = np.fromfile(va_path, dtype=np.uint32).astype(np.int64)
            if tr_arr.size > ctx_len + 1 and va_arr.size > ctx_len + 1:
                return tr_arr, va_arr

        eos = self.tok.eos_id
        train_ids = []
        val_ids = []
        total = 0
        for _src_idx, _row_idx, split_name, text in self.iter_samples():
            ids = self.tok.encode(text)
            if eos is not None:
                ids.append(int(eos))
            if not ids:
                continue
            remaining = budget - total
            if remaining <= 0:
                break
            if len(ids) > remaining:
                ids = ids[:remaining]
            if split_name == "val":
                val_ids.extend(ids)
            else:
                train_ids.extend(ids)
            total += len(ids)
            if total >= budget:
                break

        # If a tiny budget yielded too few validation tokens for ctx_len, carve a clean disjoint tail from train.
        min_needed = ctx_len + 2
        if len(val_ids) < min_needed and len(train_ids) >= min_needed * 2:
            need = min(max(min_needed, int(len(train_ids) * self.val_ratio)), len(train_ids) - min_needed)
            val_ids = train_ids[-need:]
            train_ids = train_ids[:-need]
        elif len(train_ids) < min_needed and len(val_ids) >= min_needed * 2:
            need = min(max(min_needed, int(len(val_ids) * (1.0 - self.val_ratio))), len(val_ids) - min_needed)
            train_ids = val_ids[:need]
            val_ids = val_ids[need:]

        if len(train_ids) < min_needed:
            raise ValueError(
                f"Hugging Face stream yielded only {len(train_ids)} training tokens "
                f"(need at least {min_needed} for ctx_len={ctx_len})."
            )

        tr_arr = np.asarray(train_ids, dtype=np.int64)
        va_arr = np.asarray(val_ids, dtype=np.int64)

        if tr_path is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            tr_arr.astype(np.uint32).tofile(tr_path)
            va_arr.astype(np.uint32).tofile(va_path)

        return tr_arr, va_arr
