"""Streaming memmap token shard dataset for multi-GB corpora."""
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch

MANIFEST_FORMAT = "tensornets-shards-v1"
MANIFEST_NAME = "manifest.json"


def _dtype_for_vocab(vocab_size: int) -> str:
    return "uint16" if int(vocab_size) <= 65535 else "uint32"


def _iter_input_texts(input_paths, *, chunk_chars=2_000_000):
    """Stream (text, is_doc_end) pairs from .txt or .jsonl files with bounded RAM."""
    for p in input_paths:
        path = Path(p)
        if not path.is_file():
            raise FileNotFoundError(f"Corpus file not found: {path}")
        if path.suffix.lower() == ".jsonl":
            with path.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    if isinstance(obj, dict) and isinstance(obj.get("text"), str) and obj["text"]:
                        yield obj["text"], True
        else:
            with path.open("r", encoding="utf-8", errors="replace") as fh:
                buf = ""
                while True:
                    piece = fh.read(chunk_chars)
                    if not piece:
                        if buf:
                            yield buf, True
                        break
                    buf += piece
                    cut = buf.rfind("\n")
                    if cut > 0:
                        yield buf[: cut + 1], False
                        buf = buf[cut + 1 :]
                    elif len(buf) >= chunk_chars * 2:
                        yield buf, False
                        buf = ""


def tokenize_to_shards(
    input_paths,
    tok,
    out_dir,
    *,
    shard_tokens=10_000_000,
    append_eos=True,
    chunk_chars=2_000_000,
    max_tokens=None,
):
    """Stream-tokenize .txt / .jsonl files into .bin memmap shards + manifest.json."""
    if isinstance(input_paths, (str, Path)):
        input_paths = [input_paths]
    paths = [Path(p) for p in input_paths]
    if not paths:
        raise ValueError("At least one input file is required.")
    shard_tokens = int(shard_tokens)
    if shard_tokens < 1:
        raise ValueError("shard_tokens must be >= 1.")

    if max_tokens is not None and (type(max_tokens) is not int or max_tokens<1):raise ValueError('max_tokens must be positive')
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dtype_name = _dtype_for_vocab(tok.vocab_size)
    np_dtype = np.dtype(dtype_name)
    eos = tok.eos_id if append_eos else None

    shards_meta = []
    total_tokens = 0
    buf = []
    buf_len = 0
    shard_idx = 0

    def flush_shard(arr):
        nonlocal shard_idx
        fname = f"shard_{shard_idx:05d}.bin"
        fpath = out / fname
        arr.astype(np_dtype, copy=False).tofile(fpath)
        shards_meta.append({"file": fname, "tokens": int(arr.size)})
        shard_idx += 1

    for text, is_doc_end in _iter_input_texts(paths, chunk_chars=chunk_chars):
        ids = tok.encode(text)
        if is_doc_end and eos is not None:
            ids.append(eos)
        if max_tokens is not None:ids=ids[:max_tokens-total_tokens-buf_len]
        if not ids:
            if max_tokens is not None and total_tokens+buf_len>=max_tokens:break
            continue
        arr = np.asarray(ids, dtype=np_dtype)
        buf.append(arr)
        buf_len += int(arr.size)
        while buf_len >= shard_tokens:
            merged = np.concatenate(buf) if len(buf) > 1 else buf[0]
            flush_shard(merged[:shard_tokens])
            total_tokens += shard_tokens
            rem = merged[shard_tokens:]
            if rem.size > 0:
                buf = [rem]
                buf_len = int(rem.size)
            else:
                buf = []
                buf_len = 0
        if max_tokens is not None and total_tokens+buf_len>=max_tokens:break

    if buf_len > 0:
        merged = np.concatenate(buf) if len(buf) > 1 else buf[0]
        flush_shard(merged)
        total_tokens += int(merged.size)

    if total_tokens == 0:
        raise ValueError("Input files produced 0 tokens.")

    if tok.type == "bpe":
        tok_path = out / "tokenizer.json"
        if not tok_path.exists():
            tok.save(tok_path)

    manifest = {
        "format": MANIFEST_FORMAT,
        "tokenizer_type": tok.type,
        "vocab_size": int(tok.vocab_size),
        "eos_id": tok.eos_id,
        "dtype": dtype_name,
        "total_tokens": int(total_tokens),
        "tokenizer_sha256": tok.sha256(),
        "shards": shards_meta,
    }
    manifest_path = out / MANIFEST_NAME
    fd, tmp = tempfile.mkstemp(prefix=".manifest-", suffix=".json", dir=out)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2)
        os.replace(tmp, manifest_path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return manifest


class ShardSlice:
    """Zero-copy contiguous token view [start, end) across one or more memmap shards."""

    def __init__(self, dataset, start: int, end: int):
        if start < 0 or end < start or end > dataset.total_tokens:
            raise ValueError(f"Invalid slice [{start}, {end}) for dataset of {dataset.total_tokens} tokens.")
        self._dataset = dataset
        self.start = int(start)
        self.end = int(end)

    def __len__(self) -> int:
        return self.end - self.start

    def read_window(self, local_offset: int, length: int) -> np.ndarray:
        return self._dataset.read_window(self.start + local_offset, length)

    def sample_batch(self, size: int, rng, dev, ctx_len: int):
        max_start = len(self) - ctx_len - 1
        if max_start <= 0:
            raise ValueError(f"Data slice ({len(self)} tokens) is too small for ctx_len={ctx_len}.")
        arr = np.empty((size, ctx_len + 1), dtype=np.int64)
        for i in range(size):
            off = rng.randrange(max_start)
            arr[i] = self.read_window(off, ctx_len + 1)
        t = torch.from_numpy(arr).to(device=dev)
        return t[:, :-1], t[:, 1:]


class ArraySlice:
    """Zero-copy window adapter for an already materialized NumPy/memmap shard."""

    def __init__(self, array):
        self.array = array

    def __len__(self):
        return len(self.array)

    def read_window(self, local_offset, length):
        return self.array[local_offset:local_offset + length]


class MultiSlice:
    """Zero-copy union of multiple ShardSlice objects for sampling across partitions."""

    def __init__(self, slices):
        self._slices = [s for s in slices if len(s) > 0]
        self._total = sum(len(s) for s in self._slices)

    def __len__(self) -> int:
        return self._total

    def sample_batch(self, size: int, rng, dev, ctx_len: int):
        usable = [(s, len(s) - ctx_len - 1) for s in self._slices if len(s) - ctx_len - 1 > 0]
        if not usable:
            raise ValueError(f"Combined slices ({len(self)} tokens) are too small for ctx_len={ctx_len}.")
        total_w = sum(w for _, w in usable)
        arr = np.empty((size, ctx_len + 1), dtype=np.int64)
        for i in range(size):
            pick = rng.randrange(total_w)
            for s, w in usable:
                if pick < w:
                    arr[i] = s.read_window(pick, ctx_len + 1)
                    break
                pick -= w
        t = torch.from_numpy(arr).to(device=dev)
        return t[:, :-1], t[:, 1:]


class ShardDataset:
    """Zero-copy memmap reader for pre-tokenized .bin shards described by manifest.json."""

    def __init__(self, shards_dir):
        self.dir = Path(shards_dir)
        mpath = self.dir / MANIFEST_NAME
        if not mpath.is_file():
            raise FileNotFoundError(f"Shard manifest not found: {mpath}")
        self.manifest = json.loads(mpath.read_text(encoding="utf-8"))
        if self.manifest.get("format") != MANIFEST_FORMAT:
            raise ValueError(f"Unsupported shard manifest format: {self.manifest.get('format')!r}")
        self.vocab_size = int(self.manifest["vocab_size"])
        self.dtype = np.dtype(self.manifest["dtype"])
        self.tokenizer_sha256 = self.manifest.get("tokenizer_sha256", "")
        self.tokenizer_type = self.manifest.get("tokenizer_type", "bpe")

        self._mmaps = []
        self._offsets = [0]
        for entry in self.manifest["shards"]:
            fpath = self.dir / entry["file"]
            if not fpath.is_file():
                raise FileNotFoundError(f"Shard file missing: {fpath}")
            mm = np.memmap(fpath, dtype=self.dtype, mode="r")
            expected_n = int(entry["tokens"])
            if mm.size != expected_n:
                raise ValueError(f"Shard {entry['file']} has {mm.size} tokens, manifest says {expected_n}.")
            self._mmaps.append(mm)
            self._offsets.append(self._offsets[-1] + expected_n)
        self.total_tokens = self._offsets[-1]

    def __len__(self) -> int:
        return self.total_tokens

    def read_window(self, global_offset: int, length: int) -> np.ndarray:
        if global_offset < 0 or global_offset + length > self.total_tokens:
            raise IndexError(f"Window [{global_offset}, {global_offset + length}) out of range (0..{self.total_tokens}).")
        # Find starting shard via binary search over cumulative offsets.
        lo, hi = 0, len(self._mmaps) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self._offsets[mid] <= global_offset:
                lo = mid
            else:
                hi = mid - 1
        idx = lo
        local = global_offset - self._offsets[idx]
        mm = self._mmaps[idx]
        if local + length <= mm.size:
            return np.asarray(mm[local : local + length], dtype=np.int64)
        # Window crosses shard boundary.
        out = np.empty(length, dtype=np.int64)
        pos = 0
        while pos < length:
            mm = self._mmaps[idx]
            take = min(length - pos, mm.size - local)
            out[pos : pos + take] = mm[local : local + take]
            pos += take
            idx += 1
            local = 0
        return out

    def split(self, n=3, train_val_split=0.95, ctx_len=None):
        """Partition tokens into n zero-copy (train_slice, val_slice) pairs."""
        if type(n) is not int or n < 1:
            raise ValueError(f"Number of shards must be >= 1, got {n!r}.")
        if not 0.0 < train_val_split < 1.0:
            raise ValueError(f"train_val_split must be between 0 and 1, got {train_val_split!r}.")
        part_len = self.total_tokens // n
        cut = int(part_len * train_val_split)
        val_len = part_len - cut
        if ctx_len is not None:
            need = ctx_len + 2
            if cut < need or val_len < need:
                min_total = n * int(need / min(train_val_split, 1.0 - train_val_split)) + n
                raise ValueError(
                    f"Shard dataset ({self.total_tokens:,} tokens) is too small for {n} shard(s) "
                    f"with ctx_len={ctx_len} and train_val_split={train_val_split}: need at least "
                    f"{need} tokens per train/val split (~{min_total:,} tokens total)."
                )
        pairs = []
        for i in range(n):
            base = i * part_len
            pairs.append((ShardSlice(self, base, base + cut), ShardSlice(self, base + cut, base + part_len)))
        return pairs

    def all_train(self, n=3, train_val_split=0.95, ctx_len=None):
        return MultiSlice([tr for tr, _ in self.split(n=n, train_val_split=train_val_split, ctx_len=ctx_len)])

    def all_val(self, n=3, train_val_split=0.95, ctx_len=None):
        return MultiSlice([va for _, va in self.split(n=n, train_val_split=train_val_split, ctx_len=ctx_len)])
