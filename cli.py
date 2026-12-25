#!/usr/bin/env python3
"""TensorNets command-line configuration and dataset tools.

  python cli.py config show [--json]
  python cli.py config set <dotted.key> <value>
  python cli.py config preset [<name>] [--list]
  python cli.py tokenize <input_files...> --out <dir> [--vocab-size 32000] [--tokenizer path.json]
  python cli.py params [--preset <name>] [--json]

Uses the same config.py load/save/validate functions as the control panel and API.
"""
import argparse
import json
import sys
from pathlib import Path

import config


def _fmt(value):
    if value is None:
        return "null"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def cmd_show(args):
    cfg = config.load()
    if args.json:
        print(json.dumps(cfg, indent=2, ensure_ascii=False))
        return 0
    t = cfg["training"]
    print(f"TensorNets configuration ({config.CONFIG})")
    print(f"Training preset: {t['preset']}")
    print(f"Architecture:    {config.arch_summary(t)}")
    print(f"arch_hash:       {config.arch_hash(t)}")
    print()
    section = None
    for key, value in config.flatten_config(cfg):
        top = key.split(".")[0]
        if top != section:
            section = top
            print(f"[{section}]")
        if key == "training.experts":
            value = ", ".join(f"{e['name']}:{e['width']}" for e in value)
        print(f"  {key} = {_fmt(value)}")
    return 0


def cmd_set(args):
    cfg = config.load()
    key = config.canonical_key(args.key)
    updated = config.set_value(cfg, key, args.value)
    config.save(updated)
    saved = config.load()
    value = dict(config.flatten_config(saved)).get(key)
    if key == "training.preset":
        print(f"Applied preset {saved['training']['preset']}: {config.arch_summary(saved['training'])}")
    else:
        print(f"{key} = {_fmt(value)}")
    if key.startswith("training."):
        print(f"arch_hash: {config.arch_hash(saved['training'])}")
    return 0


def cmd_preset(args):
    if args.list or not args.name:
        active = config.load()["training"].get("preset")
        for p in config.presets_info():
            mark = "*" if p["name"] == active else " "
            kind = "built-in" if p["builtin"] else "custom"
            if p.get("valid"):
                print(f"{mark} {p['name']} ({kind}): {p['description']}")
                print(f"    {p['summary']['text']}")
            else:
                print(f"{mark} {p['name']} ({kind}): invalid preset ({p.get('error')})")
        if not args.list and not args.name:
            print("\nApply one with: python cli.py config preset <name>")
        return 0
    cfg = config.load()
    updated = config.apply_preset(cfg, args.name)
    config.save(updated)
    saved = config.load()
    print(f"Applied preset {args.name}: {config.arch_summary(saved['training'])}")
    print(f"arch_hash: {config.arch_hash(saved['training'])}")
    if saved["training"]["corpus"]["source"] == "bundled" and not (config.ROOT / saved["training"]["corpus"]["path"]).exists():
        print("This preset uses the bundled starter corpus. Load it in the panel or run: ./setup.sh --init-only --sample-corpus")
    return 0


def cmd_tokenize(args):
    import dataset
    import tokenizer
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.tokenizer:
        tok = tokenizer.BPETokenizer.from_file(args.tokenizer)
        tok.save(out_dir / "tokenizer.json")
    else:
        tok = tokenizer.BPETokenizer.train(args.inputs, vocab_size=args.vocab_size)
        tok.save(out_dir / "tokenizer.json")
    manifest = dataset.tokenize_to_shards(
        args.inputs,
        tok,
        out_dir,
        shard_tokens=args.shard_tokens,
    )
    print(f"Tokenizer:    {out_dir / 'tokenizer.json'} (vocab_size={tok.vocab_size}, eos_id={tok.eos_id})")
    print(f"Shards:       {len(manifest['shards'])} file(s), dtype={manifest['dtype']}")
    print(f"Total tokens: {manifest['total_tokens']:,}")
    print(f"Manifest:     {out_dir / dataset.MANIFEST_NAME}")
    return 0


def cmd_params(args):
    import core
    if args.preset:
        t = config.resolve_training(preset=args.preset)
        label = args.preset
    else:
        t = config.load()["training"]
        label = t.get("preset", "active")
    counts = core.count_parameters(t)
    if args.json:
        print(json.dumps({"preset": label, "arch_hash": config.arch_hash(t), **counts}, indent=2))
        return 0
    vram = counts["vram_estimate_gb"]
    print(f"Preset:           {label}")
    print(f"Architecture:     {config.arch_summary(t)}")
    print(f"arch_hash:        {config.arch_hash(t)}")
    print(f"Trunk params:     {counts['trunk']:,} ({counts['trunk'] / 1e6:.2f}M)")
    for i, (exp, pcount) in enumerate(zip(t["experts"], counts["experts"])):
        print(f"  Expert {i} ({exp['name']}, w={exp['width']}): {pcount:,} ({pcount / 1e6:.2f}M)")
    if counts["router"]:
        print(f"Router params:    {counts['router']:,}")
    print(f"Total params:     {counts['total']:,} ({counts['total'] / 1e6:.2f}M)")
    print(f"Active / token:   {counts['active_per_token']:,} ({counts['active_per_token'] / 1e6:.2f}M)")
    print(f"Est. VRAM (FP16): ~{vram['trunk_fp16_train']:.2f} GB trunk train · ~{vram['total_fp16_train']:.2f} GB full train · ~{vram['total_fp16_infer']:.2f} GB inference")
    print(f"Est. VRAM (FP32): ~{vram['trunk_fp32_train']:.2f} GB trunk train")
    return 0


def build_parser():
    ap = argparse.ArgumentParser(prog="cli.py", description="Inspect and change TensorNets configuration.")
    sub = ap.add_subparsers(dest="command", required=True)
    cfg = sub.add_parser("config", help="Show or change .tensornets/config.json")
    csub = cfg.add_subparsers(dest="action", required=True)

    show = csub.add_parser("show", help="Show the current configuration")
    show.add_argument("--json", action="store_true", help="Print the full config.json document")
    show.set_defaults(func=cmd_show)

    st = csub.add_parser("set", help="Set one dotted key, e.g. training.model.n_layers 6")
    st.add_argument("key", help="Dotted key, e.g. training.experts or broker.urls")
    st.add_argument("value", help="New value; lists may be comma-separated or JSON")
    st.set_defaults(func=cmd_set)

    pr = csub.add_parser("preset", help="Apply a preset, or list presets with --list")
    pr.add_argument("name", nargs="?", help="Preset name")
    pr.add_argument("--list", action="store_true", help="List available presets")
    pr.set_defaults(func=cmd_preset)

    tk = sub.add_parser("tokenize", help="Train a BPE tokenizer (if needed) and write memmap token shards")
    tk.add_argument("inputs", nargs="+", help="One or more .txt or .jsonl corpus files")
    tk.add_argument("--out", required=True, help="Output directory for tokenizer.json, .bin shards, and manifest.json")
    tk.add_argument("--vocab-size", type=int, default=32000, help="BPE vocabulary size when training a new tokenizer (default: 32000)")
    tk.add_argument("--tokenizer", default=None, help="Existing tokenizer.json to reuse instead of training a new one")
    tk.add_argument("--shard-tokens", type=int, default=10_000_000, help="Maximum tokens per .bin shard (default: 10000000)")
    tk.set_defaults(func=cmd_tokenize)

    pm = sub.add_parser("params", help="Show exact parameter counts and VRAM estimates")
    pm.add_argument("--preset", default=None, help="Built-in or custom preset name (defaults to active config)")
    pm.add_argument("--json", action="store_true", help="Print parameter breakdown as JSON")
    pm.set_defaults(func=cmd_params)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
