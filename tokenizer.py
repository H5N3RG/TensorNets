"""Unified tokenizer interface: classic byte-level (default) and subword BPE."""
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

SPECIAL_TOKENS = ("<|endoftext|>", "<|pad|>")
DEFAULT_EOS_TOKEN = "<|endoftext|>"
DEFAULT_PAD_TOKEN = "<|pad|>"


class Tokenizer:
    """Common interface for TensorNets tokenizers."""

    type = "base"

    @property
    def vocab_size(self) -> int:
        raise NotImplementedError

    @property
    def eos_id(self):
        return None

    @property
    def pad_id(self):
        return None

    def encode(self, text) -> list[int]:
        raise NotImplementedError

    def decode(self, ids) -> str:
        raise NotImplementedError

    def sha256(self) -> str:
        raise NotImplementedError


class ByteTokenizer(Tokenizer):
    """Zero-dependency UTF-8 byte-level tokenizer (vocab_size=256)."""

    type = "byte"

    @property
    def vocab_size(self) -> int:
        return 256

    @property
    def eos_id(self):
        return None

    def encode(self, text) -> list[int]:
        if isinstance(text, (bytes, bytearray)):
            return list(text)
        return list(str(text).encode("utf-8"))

    def decode(self, ids) -> str:
        return bytes(int(i) & 0xFF for i in ids).decode("utf-8", errors="replace")

    def sha256(self) -> str:
        return hashlib.sha256(b"tensornets-byte-tokenizer-v1").hexdigest()


def _require_tokenizers():
    try:
        import tokenizers
        return tokenizers
    except ImportError as ex:
        raise RuntimeError(
            "BPE tokenization requires the 'tokenizers' package. "
            "Install it with: pip install 'tokenizers>=0.15,<1'"
        ) from ex


def _iter_text_records(paths):
    """Yield text strings from .txt or .jsonl files without loading whole files into RAM."""
    for p in paths:
        path = Path(p)
        if not path.is_file():
            raise FileNotFoundError(f"Tokenizer training file not found: {path}")
        if path.suffix.lower() == ".jsonl":
            with path.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    if isinstance(obj, dict) and isinstance(obj.get("text"), str) and obj["text"]:
                        yield obj["text"]
        else:
            with path.open("r", encoding="utf-8", errors="replace") as fh:
                while True:
                    chunk = fh.read(1_048_576)
                    if not chunk:
                        break
                    yield chunk


class BPETokenizer(Tokenizer):
    """Byte-level subword BPE tokenizer backed by HuggingFace tokenizers."""

    type = "bpe"

    def __init__(self, hf_tokenizer):
        self._tok = hf_tokenizer
        self._eos_id = self._tok.token_to_id(DEFAULT_EOS_TOKEN)
        self._pad_id = self._tok.token_to_id(DEFAULT_PAD_TOKEN)

    @classmethod
    def train(cls, files, vocab_size=32000, *, min_frequency=2, special_tokens=SPECIAL_TOKENS):
        """Train a byte-level BPE tokenizer from one or more .txt / .jsonl files."""
        tk = _require_tokenizers()
        if isinstance(files, (str, Path)):
            files = [files]
        paths = [Path(f) for f in files]
        if not paths:
            raise ValueError("At least one input file is required to train a BPE tokenizer.")
        vocab_size = int(vocab_size)
        if vocab_size < 256 + len(special_tokens):
            raise ValueError(
                f"BPE vocab_size must be at least {256 + len(special_tokens)} "
                f"(256 byte symbols + {len(special_tokens)} special tokens), got {vocab_size}."
            )

        tok = tk.Tokenizer(tk.models.BPE())
        tok.pre_tokenizer = tk.pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = tk.decoders.ByteLevel()
        trainer = tk.trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=list(special_tokens),
            initial_alphabet=tk.pre_tokenizers.ByteLevel.alphabet(),
        )
        tok.train_from_iterator(_iter_text_records(paths), trainer=trainer)
        return cls(tok)

    @classmethod
    def train_texts(cls, texts, vocab_size=32000, *, min_frequency=2, special_tokens=SPECIAL_TOKENS):
        """Train a byte-level BPE tokenizer from an iterable of in-memory text strings."""
        tk = _require_tokenizers()
        vocab_size = int(vocab_size)
        if vocab_size < 256 + len(special_tokens):
            raise ValueError(
                f"BPE vocab_size must be at least {256 + len(special_tokens)} "
                f"(256 byte symbols + {len(special_tokens)} special tokens), got {vocab_size}."
            )

        def _records():
            for text in texts:
                if isinstance(text, (bytes, bytearray)):
                    text = text.decode("utf-8", errors="replace")
                if text:
                    yield str(text)

        tok = tk.Tokenizer(tk.models.BPE())
        tok.pre_tokenizer = tk.pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = tk.decoders.ByteLevel()
        trainer = tk.trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=list(special_tokens),
            initial_alphabet=tk.pre_tokenizers.ByteLevel.alphabet(),
        )
        tok.train_from_iterator(_records(), trainer=trainer)
        return cls(tok)

    @classmethod
    def from_file(cls, path):
        tk = _require_tokenizers()
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Tokenizer file not found: {p}")
        return cls(tk.Tokenizer.from_file(str(p)))

    @classmethod
    def from_json(cls, text):
        tk = _require_tokenizers()
        if isinstance(text, (bytes, bytearray)):
            text = text.decode("utf-8")
        return cls(tk.Tokenizer.from_str(text))

    def to_json(self) -> str:
        return self._tok.to_str()

    def save(self, path):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".tokenizer-", suffix=".json", dir=p.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(self.to_json())
            os.replace(tmp, p)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        return p

    @property
    def vocab_size(self) -> int:
        return int(self._tok.get_vocab_size())

    @property
    def eos_id(self):
        return self._eos_id

    @property
    def pad_id(self):
        return self._pad_id

    def encode(self, text) -> list[int]:
        if isinstance(text, (bytes, bytearray)):
            text = text.decode("utf-8", errors="replace")
        return list(self._tok.encode(str(text)).ids)

    def decode(self, ids, *, skip_special_tokens=True) -> str:
        return self._tok.decode([int(i) for i in ids], skip_special_tokens=skip_special_tokens)

    def sha256(self) -> str:
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()


def resolve_tokenizer_path(training_cfg=None, *, run_dir=None, path=None):
    """Locate the BPE tokenizer.json file for a run or config, or return None."""
    if path:
        p = Path(path)
        if p.is_file():
            return p
    if run_dir is not None:
        cand = Path(run_dir) / "tokenizer.json"
        if cand.is_file():
            return cand
    if isinstance(training_cfg, dict):
        tcfg = training_cfg.get("tokenizer") or {}
        tpath = tcfg.get("path") or ""
        if tpath:
            p = Path(tpath)
            if p.is_file():
                return p
        ccfg = training_cfg.get("corpus") or {}
        sdir = ccfg.get("shards_dir") or ""
        if sdir:
            cand = Path(sdir) / "tokenizer.json"
            if cand.is_file():
                return cand
    return None


def load_tokenizer(training_cfg=None, *, run_dir=None, path=None) -> Tokenizer:
    """Load the configured Tokenizer (ByteTokenizer for 'byte', BPETokenizer for 'bpe')."""
    if path is not None:
        return BPETokenizer.from_file(path)
    tcfg = (training_cfg or {}).get("tokenizer") or {}
    ttype = tcfg.get("type", "byte")
    if ttype == "byte":
        return ByteTokenizer()
    if ttype == "bpe":
        found = resolve_tokenizer_path(training_cfg, run_dir=run_dir)
        if found is None:
            raise FileNotFoundError(
                "BPE tokenizer configured, but no tokenizer.json was found in run dir, "
                "training.tokenizer.path, or corpus.shards_dir."
            )
        return BPETokenizer.from_file(found)
    raise ValueError(f"Unknown tokenizer type: {ttype!r}.")


def configured_tokenizer_path(training_cfg) -> str:
    """Return the explicitly configured training.tokenizer.path (may be empty)."""
    if not isinstance(training_cfg, dict):
        return ""
    return str((training_cfg.get("tokenizer") or {}).get("path") or "").strip()


def ensure_run_tokenizer(training_cfg, run_dir, *, corpus_path=None, text_samples=None) -> Tokenizer:
    """Return the run's tokenizer, copying or training tokenizer.json into run_dir for BPE runs."""
    tcfg = (training_cfg or {}).get("tokenizer") or {}
    if tcfg.get("type", "byte") == "byte":
        return ByteTokenizer()
    rdir = Path(run_dir)
    rdir.mkdir(parents=True, exist_ok=True)
    dst = rdir / "tokenizer.json"
    if dst.is_file():
        return BPETokenizer.from_file(dst)
    explicit = configured_tokenizer_path(training_cfg)
    if explicit and not Path(explicit).is_file():
        raise FileNotFoundError(f"Configured tokenizer.path does not exist: {explicit}")
    existing = resolve_tokenizer_path(training_cfg, run_dir=None)
    if existing is not None:
        shutil.copy2(existing, dst)
        return BPETokenizer.from_file(dst)
    vocab_size = int(tcfg.get("vocab_size") or (training_cfg.get("model") or {}).get("vocab_size") or 32000)
    if text_samples is not None:
        samples = [t for t in text_samples if isinstance(t, str) and t]
        if not samples:
            raise ValueError("Cannot train BPE tokenizer: the Hugging Face sample contained no text.")
        tok = BPETokenizer.train_texts(samples, vocab_size=vocab_size)
        tok.save(dst)
        return tok
    if corpus_path is not None and Path(corpus_path).is_file():
        tok = BPETokenizer.train([corpus_path], vocab_size=vocab_size)
        tok.save(dst)
        return tok
    raise FileNotFoundError(
        "Cannot initialize BPE tokenizer: no tokenizer.json found and no corpus file provided."
    )
