#!/usr/bin/env python3
"""TensorNets command-line configuration and dataset tools.

  python cli.py config show [--json]
  python cli.py config set <dotted.key> <value>
  python cli.py config preset [<name>] [--list]
  python cli.py tokenize <input_files...> --out <dir> [--vocab-size 32000] [--tokenizer path.json]
  python cli.py params [--preset <name>] [--json]
  python cli.py providers list [--json]
  python cli.py providers add <name> --base-url <url> --model <model> [--api-key-env <VAR>] [--disabled]
  python cli.py providers remove <name>

Uses the same config.py load/save/validate functions as the control panel and API.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import time
import urllib.error
import urllib.request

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


def cmd_providers_list(args):
    cfg = config.load()
    providers = cfg.get("providers", [])
    if args.json:
        print(json.dumps(providers, indent=2, ensure_ascii=False))
        return 0
    if not providers:
        print("No providers configured. Add one with: python cli.py providers add <name> --base-url <url> --model <model>")
        return 0
    for p in providers:
        state = "enabled" if p.get("enabled", True) else "disabled"
        env_info = f"api_key_env={p['api_key_env']}" if p.get("api_key_env") else "no-auth"
        print(f"- {p['name']} [{state}]: {p['base_url']} (model={p['model']}, {env_info})")
    return 0


def cmd_providers_add(args):
    cfg = config.load()
    entry = {
        "name": args.name,
        "type": getattr(args, "type", "openai_compatible") or "openai_compatible",
        "base_url": args.base_url or "",
        "model": args.model,
        "api_key_env": args.api_key_env or "",
        "enabled": not bool(args.disabled),
    }
    if getattr(args, "auth_mode", None):
        entry["auth_mode"] = args.auth_mode
    updated = config.add_provider(cfg, entry)
    config.save(updated)
    saved = next(p for p in updated["providers"] if p["name"].lower() == args.name.strip().lower())
    print(f"Saved provider '{saved['name']}' [{saved['type']}] -> {saved['base_url']} (model={saved['model']})")
    return 0


def cmd_providers_remove(args):
    cfg = config.load()
    updated, removed = config.remove_provider(cfg, args.name)
    if not removed:
        print(f"Provider '{args.name}' not found.", file=sys.stderr)
        return 1
    config.save(updated)
    try:
        import agent_auth
        agent_auth.delete_token(args.name)
    except ImportError:
        pass
    print(f"Removed provider '{args.name}'")
    return 0


def cmd_providers_test(args):
    import agent
    cfg = config.load()
    target = args.name.strip().lower()
    prov = next((p for p in cfg.get("providers", []) if p["name"].lower() == target), None)
    if prov is None:
        print(f"Provider '{args.name}' not found.", file=sys.stderr)
        return 1
    res = agent.test_provider(prov)
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        status = "OK" if res["ok"] else "FAILED"
        print(f"Provider '{res['provider']}' [{res['type']}]: {status} (latency={res['latency_ms']} ms, status={res['status_code']})")
        if res.get("available_models"):
            found = "yes" if res.get("model_found") else "no"
            print(f"  Configured model: {res['configured_model']} (listed: {found}, total models: {len(res['available_models'])})")
        if res.get("error"):
            print(f"  Detail: {res['error']}")
    return 0 if res["ok"] else 1


def cmd_agent_status(args):
    import agent
    import agent_auth
    cfg = config.load()
    ag = cfg.get("agent") or config.default_agent()
    providers = []
    for p in cfg.get("providers", []):
        providers.append({
            **p,
            "auth": agent_auth.public_status(p["name"], p),
        })
    payload = {
        "agent": ag,
        "providers": providers,
        "tools": [{"name": t["name"], "mode": t["mode"]} for t in agent.TOOL_SPECS],
    }
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    print(f"Default provider : {ag['default_provider'] or '(auto / first enabled)'}")
    print(f"Autonomy mode    : {ag['autonomy_mode']}")
    print(f"Max steps        : {ag['max_steps']}")
    print(f"Temperature      : {ag['temperature']}  |  Max tokens: {ag['max_tokens']}")
    print(f"Enabled tools    : {', '.join(ag['enabled_tools'])}")
    print(f"Providers ({len(providers)}):")
    if not providers:
        print("  (none configured — use 'cli.py providers add ...' or the Agent tab in the Web UI)")
    for p in providers:
        a = p["auth"]
        auth_txt = "authenticated" if a.get("authenticated") else "not authenticated"
        print(f"  - {p['name']} [{p['type']}] model={p['model']} ({auth_txt})")
    return 0


def _cli_coord_request(base_url: str, token: str, method: str, path: str, payload=None):
    url = base_url.rstrip("/") + path
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"X-Token": token, "Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace") or "{}")


def cmd_agent_chat(args):
    cfg = config.load()
    port = cfg.get("network", {}).get("port", 8700)
    base_url = (args.url or f"http://127.0.0.1:{port}").rstrip("/")
    tok = args.token or os.environ.get("TN_TOKEN") or config.token()
    mode = "auto" if args.auto else (cfg.get("agent", {}).get("autonomy_mode") or "ask")

    try:
        created = _cli_coord_request(base_url, tok, "POST", "/api/agent/sessions", {
            "provider": args.provider or "",
            "autonomy_mode": mode,
        })
        sid = created["session"]["id"]
        _cli_coord_request(base_url, tok, "POST", f"/api/agent/sessions/{sid}/message", {
            "content": args.prompt,
            "provider": args.provider or "",
            "autonomy_mode": mode,
        })
        while True:
            st = _cli_coord_request(base_url, tok, "GET", f"/api/agent/sessions/{sid}")["session"]
            if st["status"] == "awaiting_approval" and st.get("pending_approval"):
                pa = st["pending_approval"]
                print(f"[Approval required] {pa['tool']}({json.dumps(pa['args'])})")
                ans = input("Approve this write action? [y/N]: ").strip().lower()
                _cli_coord_request(base_url, tok, "POST", f"/api/agent/sessions/{sid}/approve", {
                    "approve": ans in ("y", "yes"),
                    "approval_id": pa["approval_id"],
                })
                continue
            if st["status"] != "running":
                break
            time.sleep(0.25)

        if args.json:
            print(json.dumps(st, indent=2, ensure_ascii=False))
            return 0 if st["status"] != "error" else 1

        for msg in st.get("messages") or []:
            if msg["role"] != "assistant":
                continue
            for tc in msg.get("tool_calls") or []:
                print(f"  [tool:{tc['mode']}] {tc['name']} -> {tc['status']} ({tc.get('duration_ms') or 0} ms)")
            if msg.get("content"):
                print(msg["content"])
        if st.get("error"):
            print(f"Error: {st['error']}", file=sys.stderr)
            return 1
        return 0
    except urllib.error.URLError as ex:
        raise RuntimeError(
            f"Could not reach TensorNets coordinator at {base_url}: {ex}. "
            "Start server.py first or pass --url http://<host>:<port>."
        ) from ex


def _radar_base_and_token(args):
    cfg = config.load()
    port = cfg.get("network", {}).get("port", 8700)
    base_url = (getattr(args, "url", "") or f"http://127.0.0.1:{port}").rstrip("/")
    tok = getattr(args, "token", "") or os.environ.get("TN_TOKEN") or config.token()
    return cfg, base_url, tok


def cmd_radar_status(args):
    import radar
    cfg, base_url, tok = _radar_base_and_token(args)
    state = None
    try:
        state = _cli_coord_request(base_url, tok, "GET", "/api/radar/state")
    except Exception:
        mgr = radar.RadarManager(get_config=lambda: cfg)
        state = mgr.public_state(discovered=[])
    if args.json:
        print(json.dumps(state, indent=2, ensure_ascii=False))
        return 0
    inst = state.get("instance") or {}
    fw = state.get("firewall") or {}
    cnt = state.get("counts") or {}
    print(f"Instance : {inst.get('name', '?')} ({inst.get('id', '?')})")
    print(
        f"Firewall : mode={fw.get('mode')}  max_peers={fw.get('max_peers')}  "
        f"workers={fw.get('max_workers')}  coordinators={fw.get('max_coordinators')}  "
        f"brokers={fw.get('max_brokers')}  lan_discovery={'on' if fw.get('lan_discovery') else 'off'}"
    )
    print(
        f"Peers    : {cnt.get('approved', 0)} approved, {cnt.get('pending', 0)} pending, "
        f"{cnt.get('rejected_or_banned', 0)} rejected/banned, "
        f"{cnt.get('outbound', 0)} outbound, {cnt.get('discovered', 0)} LAN discovered"
    )
    if state.get("pending"):
        print("Pending knocks:")
        for p in state["pending"]:
            print(f"  - {p['instance_id']}  {p['name']}  ({p['remote_ip']})  role={p['requested_role']}")
    if state.get("approved"):
        print("Approved peers:")
        for p in state["approved"]:
            print(f"  - {p['instance_id']}  {p['name']}  ({p['remote_ip']})  role={p['requested_role']}")
    if state.get("outbound"):
        print("Outbound connections:")
        for l in state["outbound"]:
            print(f"  - {l['target_address']}  [{l['status']}]  role={l['resolved_role']}  name={l.get('target_name') or '-'}")
    return 0


def cmd_radar_connect(args):
    import radar
    cfg, base_url, tok = _radar_base_and_token(args)
    payload = {"address": args.address, "role": args.role}
    try:
        res = _cli_coord_request(base_url, tok, "POST", "/api/radar/connect", payload)
        link = res.get("link", res)
    except Exception:
        mgr = radar.RadarManager(get_config=lambda: cfg)
        adv = cfg.get("network", {}).get("advertise_host") or config.lan_ip()
        port = cfg.get("network", {}).get("port", 8700)
        link = mgr.connect_to_peer(
            args.address,
            target_role=args.role,
            local_address=f"http://{adv}:{port}",
            local_roles=cfg.get("roles"),
            start_background_poll=False,
        )
    if args.json:
        print(json.dumps(link, indent=2, ensure_ascii=False))
        return 0
    print(f"Connected to {link['target_address']}: status={link['status']} role={link.get('resolved_role', '-')}")
    if link.get("status") == "pending":
        print("Awaiting manual approval on the remote instance.")
    return 0


def cmd_radar_peer_action(args):
    import radar
    cfg, base_url, tok = _radar_base_and_token(args)
    action = args.action
    peer_id = args.instance_id
    try:
        res = _cli_coord_request(base_url, tok, "POST", f"/api/radar/peers/{peer_id}/{action}", {})
        peer = res.get("peer", res)
    except Exception:
        mgr = radar.RadarManager(get_config=lambda: cfg)
        peer = getattr(mgr, f"{action}_peer")(peer_id)
    if args.json:
        print(json.dumps(peer, indent=2, ensure_ascii=False))
        return 0
    print(f"{action.capitalize()}d peer {peer['instance_id']} ({peer['name']}): status={peer['status']}")
    return 0


def cmd_firewall_show(args):
    cfg = config.load()
    fw = cfg.get("firewall") or config.default_firewall()
    inst = cfg.get("instance") or config.default_instance()
    if args.json:
        print(json.dumps({"instance": inst, "firewall": fw}, indent=2, ensure_ascii=False))
        return 0
    print(f"Instance           : {inst['name']} ({inst['id']})")
    print(f"Mode               : {fw['mode']}")
    print(f"Max peers          : {fw['max_peers']}")
    print(f"Max workers        : {fw['max_workers']}")
    print(f"Max coordinators   : {fw['max_coordinators']}")
    print(f"Max brokers        : {fw['max_brokers']}")
    print(f"LAN discovery      : {'on' if fw['lan_discovery'] else 'off'} (UDP port {fw['lan_discovery_port']})")
    print(f"Allowlist          : {', '.join(fw['allowlist']) or '(empty)'}")
    print(f"Denylist           : {', '.join(fw['denylist']) or '(empty)'}")
    return 0


def cmd_firewall_set(args):
    cfg = config.load()
    fw = dict(cfg.get("firewall") or config.default_firewall())
    if args.mode is not None:
        fw["mode"] = args.mode
    if args.max_peers is not None:
        fw["max_peers"] = args.max_peers
    if args.max_workers is not None:
        fw["max_workers"] = args.max_workers
    if args.max_coordinators is not None:
        fw["max_coordinators"] = args.max_coordinators
    if args.max_brokers is not None:
        fw["max_brokers"] = args.max_brokers
    if args.lan_discovery is not None:
        fw["lan_discovery"] = (args.lan_discovery == "on")
    if args.lan_discovery_port is not None:
        fw["lan_discovery_port"] = args.lan_discovery_port
    allow = list(fw.get("allowlist") or [])
    deny = list(fw.get("denylist") or [])
    for item in (args.allow_add or []):
        if item not in allow:
            allow.append(item)
    for item in (args.allow_remove or []):
        allow = [x for x in allow if x != item]
    for item in (args.deny_add or []):
        if item not in deny:
            deny.append(item)
    for item in (args.deny_remove or []):
        deny = [x for x in deny if x != item]
    fw["allowlist"] = allow
    fw["denylist"] = deny
    cfg["firewall"] = config.validate_firewall(fw)
    config.save(cfg)
    if args.json:
        print(json.dumps(cfg["firewall"], indent=2, ensure_ascii=False))
        return 0
    print(f"Saved firewall: mode={cfg['firewall']['mode']}, max_peers={cfg['firewall']['max_peers']}, lan_discovery={'on' if cfg['firewall']['lan_discovery'] else 'off'}")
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

    pv = sub.add_parser("providers", help="Manage provider-agnostic OpenAI-compatible/custom endpoints")
    psub = pv.add_subparsers(dest="action", required=True)

    pv_list = psub.add_parser("list", help="List configured providers")
    pv_list.add_argument("--json", action="store_true", help="Print providers as JSON")
    pv_list.set_defaults(func=cmd_providers_list)

    pv_add = psub.add_parser("add", help="Add or update a provider endpoint (stores env var name only, never raw keys)")
    pv_add.add_argument("name", help="Short provider name, e.g. local-owui or tensornets-node2")
    pv_add.add_argument("--type", default="openai_compatible", choices=list(config.PROVIDER_TYPES), help="Provider type")
    pv_add.add_argument("--auth-mode", default=None, choices=list(config.PROVIDER_AUTH_MODES), help="Authentication mode")
    pv_add.add_argument("--base-url", default="", help="Base URL (required for openai_compatible, optional default for anthropic/oauth)")
    pv_add.add_argument("--model", required=True, help="Model ID to request, e.g. tensornets:merged")
    pv_add.add_argument("--api-key-env", default="", help="Optional environment variable name holding the API key")
    pv_add.add_argument("--disabled", action="store_true", help="Register the provider as disabled")
    pv_add.set_defaults(func=cmd_providers_add)

    pv_rm = psub.add_parser("remove", help="Remove a provider by name")
    pv_rm.add_argument("name", help="Provider name to remove")
    pv_rm.set_defaults(func=cmd_providers_remove)

    pv_test = psub.add_parser("test", help="Test connectivity, auth, and model listing for a provider")
    pv_test.add_argument("name", help="Provider name to test")
    pv_test.add_argument("--json", action="store_true", help="Print test result as JSON")
    pv_test.set_defaults(func=cmd_providers_test)

    ag = sub.add_parser("agent", help="Inspect or chat with the built-in TensorNets Training Agent")
    asub = ag.add_subparsers(dest="action", required=True)

    ag_status = asub.add_parser("status", help="Show agent configuration, auth status, and tools")
    ag_status.add_argument("--json", action="store_true", help="Print status as JSON")
    ag_status.set_defaults(func=cmd_agent_status)

    ag_chat = asub.add_parser("chat", help="Run a prompt through the built-in agent harness")
    ag_chat.add_argument("prompt", help="Prompt to send to the agent")
    ag_chat.add_argument("--provider", default="", help="Override configured provider name")
    ag_chat.add_argument("--auto", action="store_true", help="Run in Auto mode (approve write tools automatically)")
    ag_chat.add_argument("--url", default="", help="Coordinator URL (defaults to http://127.0.0.1:<port>)")
    ag_chat.add_argument("--token", default="", help="Coordinator X-Token (defaults to TN_TOKEN or .tensornets/token)")
    ag_chat.add_argument("--json", action="store_true", help="Print full session snapshot as JSON")
    ag_chat.set_defaults(func=cmd_agent_chat)
    rd = sub.add_parser("radar", help="Instance Radar: direct-IP peer pairing and approvals")
    rsub = rd.add_subparsers(dest="action", required=True)

    rd_status = rsub.add_parser("status", help="Show instance identity, firewall summary, and peers")
    rd_status.add_argument("--url", default="", help="Local server URL (optional)")
    rd_status.add_argument("--token", default="", help="Local X-Token (optional)")
    rd_status.add_argument("--json", action="store_true", help="Print status as JSON")
    rd_status.set_defaults(func=cmd_radar_status)

    rd_conn = rsub.add_parser("connect", help="Connect to a remote Broker or Coordinator by IP:port")
    rd_conn.add_argument("address", help="Target IP:port or URL (e.g. 192.168.1.50:8700)")
    rd_conn.add_argument("--role", choices=("auto", "broker", "coordinator"), default="auto", help="Target role (default: auto)")
    rd_conn.add_argument("--url", default="", help="Local server URL (optional)")
    rd_conn.add_argument("--token", default="", help="Local X-Token (optional)")
    rd_conn.add_argument("--json", action="store_true", help="Print result as JSON")
    rd_conn.set_defaults(func=cmd_radar_connect)

    for act in ("approve", "reject", "revoke", "ban", "unban"):
        p_act = rsub.add_parser(act, help=f"{act.capitalize()} a peer by instance_id")
        p_act.add_argument("instance_id", help="Remote peer instance_id")
        p_act.add_argument("--url", default="", help="Local server URL (optional)")
        p_act.add_argument("--token", default="", help="Local X-Token (optional)")
        p_act.add_argument("--json", action="store_true", help="Print result as JSON")
        p_act.set_defaults(func=cmd_radar_peer_action)

    fw = sub.add_parser("firewall", help="Show or configure the instance Firewall policy")
    fsub = fw.add_subparsers(dest="action", required=True)

    fw_show = fsub.add_parser("show", help="Show current firewall configuration")
    fw_show.add_argument("--json", action="store_true", help="Print as JSON")
    fw_show.set_defaults(func=cmd_firewall_show)

    fw_set = fsub.add_parser("set", help="Update firewall policy settings")
    fw_set.add_argument("--mode", choices=list(config.FIREWALL_MODES), default=None, help="Admission mode")
    fw_set.add_argument("--max-peers", type=int, default=None, help="Maximum total approved peers (0..10000)")
    fw_set.add_argument("--max-workers", type=int, default=None, help="Maximum approved worker peers")
    fw_set.add_argument("--max-coordinators", type=int, default=None, help="Maximum approved coordinator peers")
    fw_set.add_argument("--max-brokers", type=int, default=None, help="Maximum approved broker peers")
    fw_set.add_argument("--lan-discovery", choices=("on", "off"), default=None, help="Enable or disable LAN UDP radar")
    fw_set.add_argument("--lan-discovery-port", type=int, default=None, help="LAN UDP radar port (1024..65535)")
    fw_set.add_argument("--allow-add", action="append", default=None, help="Add IP/CIDR/instance_id to allowlist")
    fw_set.add_argument("--allow-remove", action="append", default=None, help="Remove entry from allowlist")
    fw_set.add_argument("--deny-add", action="append", default=None, help="Add IP/CIDR/instance_id to denylist")
    fw_set.add_argument("--deny-remove", action="append", default=None, help="Remove entry from denylist")
    fw_set.add_argument("--json", action="store_true", help="Print saved firewall config as JSON")
    fw_set.set_defaults(func=cmd_firewall_set)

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
