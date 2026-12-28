"""Modular data providers, Hugging Face Hub browser, reproducible manifests, and independent worker streaming."""
import hashlib
import eventlog
import json
import math
import os
import random
import time
import tempfile
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

import dataset_registry as registry
from config import validate_hf_dataset

DATA_PROVIDERS = ("local", "huggingface")
HF_MODES = ("distributed", "stream", "local", "prepared")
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

CURATED_HF_PRESETS = CURATED_HF_PRESETS + ({'config': 'default',
 'description': 'Large open-license corpus. Use the document license and language filters; labels are '
                'dataset-provided, not legal guarantees.',
 'gated': False,
 'label': 'Common Corpus (multilingual)',
 'languages': ['de', 'en', 'fr'],
 'license': 'Mixed open licenses',
 'provider': 'huggingface',
 'repo_id': 'PleIAs/common_corpus',
 'revision': '41a168bb09f9f77ab1161c1ad2dd6c82b0172d0b',
 'split': 'train',
 'text_field': 'text'},)

CURATED_BULK_PRESETS = ({'config': 'mirror-20261227',
 'description': 'Nine checksum-pinned literary works via the UK Mirror Service. Original texts are '
                'public-domain; verify local rights. Includes Goethe, Austen, Shelley and others.',
 'gated': False,
 'label': 'Project Gutenberg – Literary classics (EN/DE)',
 'languages': ['en', 'de'],
 'license': 'Public-domain originals (verify local rights)',
 'provider': 'bulk',
 'repo_id': 'gutenberg/classics-de-en',
 'revision': '2026-12-27',
 'tiles': [{'document_id': 'pg:1342',
            'format': 'gutenberg',
            'language': 'en',
            'license': 'public-domain-original',
            'sha256': '81300b79e8a8d65ac530a97578417d06137e3bbc90622a10a65e5036183d2500',
            'size_bytes': 738046,
            'url': 'https://www.mirrorservice.org/sites/ftp.ibiblio.org/pub/docs/books/gutenberg/1/3/4/1342/1342-0.txt'},
           {'document_id': 'pg:11',
            'format': 'gutenberg',
            'language': 'en',
            'license': 'public-domain-original',
            'sha256': 'a3a27f8edbf7fcd9b8ba8435494440e24952deaa3e2f2d65192d4cb7ca403754',
            'size_bytes': 151191,
            'url': 'https://www.mirrorservice.org/sites/ftp.ibiblio.org/pub/docs/books/gutenberg/1/11/11-0.txt'},
           {'document_id': 'pg:84',
            'format': 'gutenberg',
            'language': 'en',
            'license': 'public-domain-original',
            'sha256': '06c37d2c52d208d3d81eb12c3b10b5edbd7728b73554325ddceadbe2fb427e77',
            'size_bytes': 421633,
            'url': 'https://www.mirrorservice.org/sites/ftp.ibiblio.org/pub/docs/books/gutenberg/8/84/84-0.txt'},
           {'document_id': 'pg:1661',
            'format': 'gutenberg',
            'language': 'en',
            'license': 'public-domain-original',
            'sha256': 'b9c105a5c0cf9fcb37c7d0211658851ed56074519c9455d15e20f04c0c5a3174',
            'size_bytes': 607504,
            'url': 'https://www.mirrorservice.org/sites/ftp.ibiblio.org/pub/docs/books/gutenberg/1/6/6/1661/1661-0.txt'},
           {'document_id': 'pg:2701',
            'format': 'gutenberg',
            'language': 'en',
            'license': 'public-domain-original',
            'sha256': 'f12eb530502755ef2b8f535e2ecef3e95802eab584e60ac7992ccf856256fdbe',
            'size_bytes': 1234646,
            'url': 'https://www.mirrorservice.org/sites/ftp.ibiblio.org/pub/docs/books/gutenberg/2/7/0/2701/2701-0.txt'},
           {'document_id': 'pg:345',
            'format': 'gutenberg',
            'language': 'en',
            'license': 'public-domain-original',
            'sha256': '8cf05c0f0ac5b282d84f2fb36dbccd744bdb5bce7b5612438a63b43cbe27b472',
            'size_bytes': 870683,
            'url': 'https://www.mirrorservice.org/sites/ftp.ibiblio.org/pub/docs/books/gutenberg/3/4/345/345-0.txt'},
           {'document_id': 'pg:36',
            'format': 'gutenberg',
            'language': 'en',
            'license': 'public-domain-original',
            'sha256': 'ef8bfe79774ca46dc18ee747957c397a3ebfa759ab32c6da2abb263f7414580f',
            'size_bytes': 340601,
            'url': 'https://www.mirrorservice.org/sites/ftp.ibiblio.org/pub/docs/books/gutenberg/3/36/36-0.txt'},
           {'document_id': 'pg:35',
            'format': 'gutenberg',
            'language': 'en',
            'license': 'public-domain-original',
            'sha256': '507f5cca3fa0b2bac1d7e6daac24852564639d62a8b9247a7f714511a0b8e032',
            'size_bytes': 181575,
            'url': 'https://www.mirrorservice.org/sites/ftp.ibiblio.org/pub/docs/books/gutenberg/3/35/35-0.txt'},
           {'document_id': 'pg:2229',
            'format': 'gutenberg',
            'language': 'de',
            'license': 'public-domain-original',
            'sha256': '258c07a8a3fbcabb1f7339bc27a21a10ec5541da3902f765413d695476baa7c0',
            'size_bytes': 191547,
            'url': 'https://www.mirrorservice.org/sites/ftp.ibiblio.org/pub/docs/books/gutenberg/2/2/2/2229/2229-0.txt'}]},)

CURATED_BY_REPO = {p["repo_id"]: p for p in CURATED_HF_PRESETS}


class HFHubError(RuntimeError):
    """Raised when Hugging Face Hub or Datasets Server cannot be reached or returns an error."""


def default_hf_dataset():
    return {
        "mode": "prepared",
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


_validate_source = registry.validate_source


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
        out.append({**s, "weight": norm_w})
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
    version = 2 if registry.registry_required(norm_sources) else MANIFEST_SCHEMA_VERSION
    provider = "registry" if version == 2 else "huggingface"
    for source in norm_sources:
        if source.get("provider") == "bulk" and len(source["tiles"]) < shard_count and source.get("partition")!="document":
            raise ValueError(f"Bulk source {source['repo_id']} needs at least {shard_count} tiles for {shard_count} worker shards.")
    canonical_body = {
        "schema_version": version,
        "provider": provider,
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
        "schema_version": version,
        "manifest_id": manifest_id,
        "provider": provider,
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
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return json.loads(raw)
        except urllib.error.HTTPError as ex:
            if ex.code in (429, 500, 502, 503, 504) and attempt < 3:
                delay = registry.retry_delay(ex.headers, attempt)
                if delay is not None:
                    eventlog.emit("dataset", "hf_retry", "Hugging Face HTTP retry", "WARN", status=ex.code, delay_s=delay, attempt=attempt+1)
                    time.sleep(delay)
                    continue
            raise HFHubError(f"Hugging Face HTTP {ex.code} for {parsed.path}") from ex
        except (urllib.error.URLError, TimeoutError, ConnectionError) as ex:
            if attempt < 3:
                time.sleep(2**attempt)
                continue
            raise HFHubError(f"Hugging Face unreachable: {ex}") from ex
        except (OSError, json.JSONDecodeError) as ex:
            raise HFHubError(f"Hugging Face request failed: {ex}") from ex


def pin_registry_sources(training, *, http_get=None):
    """Resolve HF branches/tags once on the coordinator before a registry run."""
    import copy
    out = copy.deepcopy(training)
    hf = out["hf_dataset"]
    for source in hf["sources"]:
        if source.get("provider") == "bulk":
            continue
        revision = source.get("revision") or "main"
        if re.fullmatch(r"[a-fA-F0-9]{40}", revision):
            continue
        repo = urllib.parse.quote(source["repo_id"], safe="/")
        url = f"{HF_HUB_API_BASE}/{repo}/revision/{urllib.parse.quote(revision, safe='')}"
        info = _http_get_json(url, hf_token_env=hf.get("hf_token_env", "HF_TOKEN"), http_get=http_get)
        sha = info.get("sha") if isinstance(info, dict) else None
        if not isinstance(sha, str) or not re.fullmatch(r"[a-fA-F0-9]{40}", sha):
            raise HFHubError(f"Could not resolve immutable revision of {source['repo_id']}.")
        source["revision"] = sha.lower()
    return out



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
        "revision": str(meta.get("sha") or "main"),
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
    bulk_fetch=None,
    bulk_cache_dir=None,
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
    if manifest.get("provider") not in ("huggingface", "registry"):
        if "hf_dataset" in manifest or "data_provider" in manifest:
            byte_hash = hashlib.sha256(b"tensornets-byte-tokenizer-v1").hexdigest()
            manifest = build_dataset_manifest(manifest, byte_hash, shard_index=0, shard_count=1)
        else:
            raise ValueError("Invalid Hugging Face dataset manifest.")
    byte_tok = _ByteHashTokenizer()
    sample_manifest = dict(manifest)
    sample_manifest["tokenizer_hash"] = byte_tok.sha256()
    sample_manifest["shard_index"] = 0
    if not all(s.get("partition")=="document" for s in sample_manifest["sources"]):
        sample_manifest["shard_count"] = 1
    streamer = HFManifestStreamer(
        sample_manifest,
        byte_tok,
        hf_token_env=hf_token_env,
        backend=backend,
        http_get=http_get,
        load_dataset_fn=load_dataset_fn,
        bulk_fetch=bulk_fetch,
        bulk_cache_dir=bulk_cache_dir,
    )
    max_bytes = max(1, int(max_bytes))
    max_rows = max(1, int(max_rows))
    out = []
    total = 0
    for _src_idx, _row_idx, _split, text in streamer.iter_samples():
        if not text or (streamer.v2 and _split != "train"):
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
        bulk_cache_dir=None,
        bulk_opener=None,
        bulk_fetch=None,
        prepared_fetch=None,
        provenance_dir=None,
        token_cache_fetch=None,
    ):
        if not isinstance(manifest, dict) or manifest.get("provider") not in ("huggingface", "registry"):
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
        self.sources = [registry.validate_source(s, i) for i, s in enumerate(manifest["sources"])]
        if manifest.get("mode")=="prepared" and any(s.get("provider")!="bulk" for s in self.sources):
            raise ValueError("Prepare and activate this source mix before training")
        self.v2 = manifest.get("provider") == "registry"
        self.bulk_cache_dir = Path(bulk_cache_dir) if bulk_cache_dir is not None else Path(__file__).resolve().parent / ".tensornets" / "dataset_cache"
        self.bulk_opener = bulk_opener
        self.bulk_fetch = bulk_fetch
        self.prepared_fetch = prepared_fetch
        self.provenance_dir = Path(provenance_dir) if provenance_dir is not None else None
        self.token_cache_fetch=token_cache_fetch
        self.cache_entry=None
        self.last_sample = {}
        self._last_meta = {}
        if self.v2:
            self.page_size = 100
            for source in self.sources:
                if source.get("provider") == "bulk" and len(source["tiles"]) < self.shard_count and source.get("partition")!="document":
                    raise ValueError(f"Bulk source {source['repo_id']} has too few tiles for {self.shard_count} shards.")
        whole=int(manifest["token_budget"])
        self.worker_token_budget = max(1, whole // self.shard_count)
        if all(s.get("partition")=="document" for s in self.sources):
            self.worker_token_budget += int(self.shard_index<whole%self.shard_count)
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
        eventlog.emit("dataset", "hf_stream_start", "Opening native dataset stream", repository=source["repo_id"], revision=source.get("revision") or "default", shard=self.shard_index)
        ds = loader(source["repo_id"], **kwargs)
        tf = source["text_field"]
        for row_idx, row in enumerate(ds):
            logical_tile = row_idx // self.page_size if self.v2 else row_idx
            if logical_tile % self.shard_count != self.shard_index or not registry.matches_filters(row, source.get("filters", {})):
                continue
            text = _extract_text_from_row(row, tf)
            if text:
                self._last_meta = self._metadata(row)
                yield row_idx, text

    def _iter_source_http(self, source):
        if source.get("revision") not in (None, "", "main"):
            raise HFHubError("Pinned HF revisions require native datasets streaming (install the datasets package); /rows cannot honor revisions.")
        tf = source["text_field"]
        page = 0
        eventlog.emit("dataset", "hf_rows_start", "Opening HF rows stream", repository=source["repo_id"], shard=self.shard_index)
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
                if not registry.matches_filters(row, source.get("filters", {})):
                    continue
                text = _extract_text_from_row(row, tf)
                if text:
                    self._last_meta = self._metadata(row)
                    yield int(row_idx), text
            if len(rows) < self.page_size:
                break
            page += 1

    @staticmethod
    def _metadata(row):
        if not isinstance(row, dict):
            return {}
        return {k: v[:512] for k, v in row.items()
                if k in ("identifier", "id", "url", "source", "license", "language", "date")
                and isinstance(v, str)}

    def _iter_source_bulk(self, source):
        ordinal=0
        for tile_idx, tile in enumerate(source["tiles"]):
            by_doc=source.get("partition")=="document"
            if not by_doc and tile_idx % self.shard_count != self.shard_index:
                continue
            fetch = lambda t, c: registry.fetch_tile(t, c, opener=self.bulk_opener, prepared_fetch=self.prepared_fetch)
            file = self.bulk_fetch(tile, self.bulk_cache_dir, fetch) if self.bulk_fetch else fetch(tile, self.bulk_cache_dir)
            for record_idx, (row, text) in enumerate(registry.iter_tile_records(file, tile, source["text_field"])):
                metadata = {**tile, **self._metadata(row)}
                if not registry.matches_filters(metadata, source.get("filters", {})):
                    continue
                if text.strip():
                    if by_doc:
                        # Assign each source's deterministic document sequence
                        # round-robin, not random hash buckets that can leave a
                        # small source without validation in one logical shard.
                        index=ordinal;ordinal+=1
                        if (index+self.seed)%self.shard_count!=self.shard_index:continue
                        block=index//self.shard_count
                        prepared_split="val" if block==0 or int(block*self.val_ratio)>int((block-1)*self.val_ratio) else "train"
                    self._last_meta = {"tile_sha256": tile["sha256"], "tile_url": tile["url"],
                                       "document_id": str(row.get("document_id") or tile["document_id"])[:300], "license": metadata["license"],
                                       "language": metadata["language"]}
                    if tile["url"].startswith("tns://prepared/"):
                        self._last_meta.update(source_url=str(row.get("source_url",""))[:2000],
                                               source_sha256=str(row.get("source_sha256",""))[:64],
                                               revision=str(row.get("revision",""))[:100],title=str(row.get("title",""))[:300],
                                               origin_verification=str(row.get("origin_verification",""))[:40])
                    if by_doc:self._last_meta["prepared_split"]=prepared_split
                    yield (tile_idx << 32) + record_idx, text

    def _iter_source(self, source):
        if source.get("provider") == "bulk":
            return self._iter_source_bulk(source)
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
            if self.v2:
                text_hash = hashlib.sha256(text.strip().encode("utf-8")).hexdigest()
                bucket = int(hashlib.sha256(f"{self.seed}:{text_hash}".encode()).hexdigest()[:8], 16) % 10000
                split_name = self._last_meta.get("prepared_split") or ("val" if bucket < int(round(self.val_ratio * 10000)) else "train")
                source = self.sources[chosen["idx"]]
                self.last_sample = {"provider": source.get("provider", "huggingface"), "repo_id": source["repo_id"],
                                    "revision": source["revision"], "source_index": chosen["idx"], "row_index": row_idx,
                                    "text_sha256": text_hash, "split": split_name, **self._last_meta}
            else:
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
        if self.v2:
            return self._materialize_registry(budget, ctx_len)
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

    def _materialize_registry(self, budget, ctx_len):
        """Write uint32 incrementally, cache atomically, and persist the actual source record ledger."""
        # Token budgets and context changes must not accidentally reuse an earlier cache.
        strict_mix=all(src.get("partition")=="document" for src in self.sources)
        source_quotas={}
        if strict_mix:
            total=int(self.manifest["token_budget"])
            global_val=max((ctx_len+2)*self.shard_count,int(total*self.val_ratio))
            offset=0
            weights=[max(1,round(float(src["weight"])*1_000_000)) for src in self.sources]
            weight_total=sum(weights)
            for split,quota in (("train",total-global_val),("val",global_val)):
                cumulative=0;previous=0
                for i,weight in enumerate(weights):
                    cumulative+=weight
                    upto=quota*cumulative//weight_total
                    source_total=upto-previous;previous=upto
                    # Allocate exact global quotas across logical shards,
                    # rotating the remainder to balance them.
                    q,r=divmod(source_total,self.shard_count)
                    share=q+int((self.shard_index-offset)%self.shard_count<r)
                    source_quotas[(i,split)]=share
                    offset=(offset+r)%self.shard_count
            quotas={split:sum(v for (i,s),v in source_quotas.items() if s==split) for split in ("train","val")}
            budget=sum(quotas.values())
        else:
            quotas={"val":max(ctx_len+2,int(budget*self.val_ratio))}
            quotas["train"]=budget-quotas["val"]
        if min(quotas.values())<ctx_len+2:
            raise ValueError("Token budget too small for disjoint training and validation")
        prefix=f"{self.manifest['manifest_id']}_s{self.shard_index}of{self.shard_count}_b{budget}_c{ctx_len}"
        if strict_mix:prefix="prepared-v4_"+prefix
        final = self.cache_dir / prefix if self.cache_dir is not None else None
        def file_hash(file):
            h=hashlib.sha256()
            with file.open("rb") as f:
                for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
            return h.hexdigest()
        def read_cache(path, mmap):
            if not (path / "complete.json").is_file() or not (path / "provenance.jsonl").is_file():
                return None
            try:
                report = json.loads((path / "complete.json").read_text())
                if strict_mix and (report.get("manifest_id")!=self.manifest["manifest_id"] or report.get("requested_tokens")!=budget or
                   report.get("source_tokens")!={str(i):sum(q for (j,_),q in source_quotas.items() if i==j) for i in range(len(self.sources)) if sum(q for (j,_),q in source_quotas.items() if i==j)>0}):
                    return None
                result = []
                for split in ("train", "val"):
                    file = path / (split + ".u32")
                    count = report[split + "_tokens"]
                    if count < ctx_len + 2 or file.stat().st_size != count * 4:
                        return None
                    if strict_mix and (count!=quotas[split] or report.get(split+"_sha256")!=file_hash(file)):return None
                    result.append(np.memmap(file, dtype=np.uint32, mode="r") if mmap else np.fromfile(file, dtype=np.uint32))
                if strict_mix and report.get("provenance_sha256")!=file_hash(path/"provenance.jsonl"):return None
                if strict_mix and self.provenance_dir is not None:
                    self.provenance_dir.mkdir(parents=True,exist_ok=True)
                    for name in ("complete.json","provenance.jsonl"):
                        target=self.provenance_dir/f"{prefix}.{name}"
                        if not target.exists():
                            import shutil
                            with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as tmp:
                                with (path/name).open("rb") as src:shutil.copyfileobj(src,tmp)
                                temporary=Path(tmp.name)
                            os.replace(temporary,target)
                return tuple(result)
            except (OSError, ValueError, KeyError, TypeError):
                return None
        if final is not None:
            self.cache_entry=final
            cached = read_cache(final, True)
            if cached is None and strict_mix and not final.exists() and self.token_cache_fetch:
                try:
                    self.token_cache_fetch(final)
                    cached=read_cache(final,True)
                    if final.exists() and cached is None:
                        # Only remove the untrusted newly received cache, not
                        # pre-existing user data.
                        import shutil
                        shutil.rmtree(final)
                except (OSError,ValueError,RuntimeError) as ex:
                    eventlog.emit("dataset","peer_token_cache_failed","Peer token shard unavailable; using prepared text tiles","WARN",error_type=type(ex).__name__)
            if cached is not None:
                eventlog.emit("dataset", "token_cache_hit", "Tokenized dataset cache hit", manifest=self.manifest["manifest_id"], shard=self.shard_index, train_tokens=len(cached[0]), val_tokens=len(cached[1]))
                return cached
            final.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=final.parent if final is not None else None, prefix=".dataset-") as work:
            work = Path(work)
            counts = {"train": 0, "val": 0}
            source_counts = {}
            seen = set()
            with (work / "train.u32").open("wb") as tr, (work / "val.u32").open("wb") as va, (work / "provenance.jsonl").open("w", encoding="utf-8") as ledger:
                split_counts={}
                for _, _, split, text in self.iter_samples():
                    record = self.last_sample
                    digest = record["text_sha256"]
                    if digest in seen or counts[split] >= quotas[split]:
                        continue
                    source_key=(record["source_index"],split)
                    remaining=quotas[split]-counts[split]
                    if strict_mix:
                        remaining=min(remaining,source_quotas[source_key]-split_counts.get(source_key,0))
                        if remaining<=0:continue
                    seen.add(digest)
                    ids = self.tok.encode(text)
                    if self.tok.eos_id is not None:
                        ids.append(int(self.tok.eos_id))
                    ids = ids[:remaining]
                    if not ids:
                        continue
                    np.asarray(ids, dtype=np.uint32).tofile(tr if split == "train" else va)
                    counts[split] += len(ids)
                    split_counts[source_key]=split_counts.get(source_key,0)+len(ids)
                    key = str(record["source_index"])
                    source_counts[key] = source_counts.get(key, 0) + len(ids)
                    ledger.write(json.dumps({**record, "tokens": len(ids)}, ensure_ascii=False) + "\n")
                    if all(counts[k] >= quotas[k] for k in quotas):
                        break
            if strict_mix and any(split_counts.get(k,0)!=q for k,q in source_quotas.items()):
                missing={f"{i}/{split}":q-split_counts.get((i,split),0) for (i,split),q in source_quotas.items() if split_counts.get((i,split),0)!=q}
                raise ValueError(f"Prepared source mix underfilled token quotas: {missing}; prepare more data or lower token budget.")
            if min(counts.values()) < ctx_len + 2:
                raise ValueError(f"Dataset produced too few disjoint train/validation tokens: {counts}; increase tiles or budget, or loosen filters.")
            (work / "complete.json").write_text(json.dumps({"manifest_id": self.manifest["manifest_id"], "train_tokens": counts["train"],
                "val_tokens": counts["val"], "requested_tokens": budget, "source_tokens": source_counts,
                **({**{split+"_sha256":file_hash(work/(split+".u32")) for split in counts},
                   "provenance_sha256":file_hash(work/"provenance.jsonl")} if strict_mix else {})}, indent=2))
            eventlog.emit("dataset", "tokenization_done", "Dataset materialized and provenance recorded",
                          "WARN" if sum(counts.values()) < budget else "INFO",
                          manifest=self.manifest["manifest_id"], shard=self.shard_index,
                          requested_tokens=budget, train_tokens=counts["train"], val_tokens=counts["val"],
                          unique_records=len(seen))
            if sum(counts.values()) < budget:
                print(f"Dataset {prefix}: requested {budget:,}, acquired {sum(counts.values()):,} tokens.", flush=True)
            if final is None:
                if self.provenance_dir is not None:
                    self.provenance_dir.mkdir(parents=True, exist_ok=True)
                    for name in ("complete.json", "provenance.jsonl"):
                        target = self.provenance_dir / f"{prefix}.{name}"
                        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
                            with (work / name).open("rb") as src:
                                import shutil
                                shutil.copyfileobj(src, tmp)
                            temp_path = Path(tmp.name)
                        os.replace(temp_path, target)
                return read_cache(work, False)
            # Publish the entire directory only after all files have been closed.
            if final.exists():
                existing = read_cache(final, True)
                if existing is not None:
                    return existing
                raise ValueError(f"Invalid dataset cache {final.name}; remove that cache directory and retry.")
            try:
                os.rename(work, final)
            except OSError:
                existing = read_cache(final, True)
                if existing is not None:
                    return existing
                raise
            return read_cache(final, True)
