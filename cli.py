#!/usr/bin/env python3
"""TensorNets command-line configuration and dataset tools.

  python cli.py config show [--json]
  python cli.py config set <dotted.key> <value>
  python cli.py config preset [<name>] [--list]
  python cli.py tokenize <input_files...> --out <dir> [--vocab-size 32000] [--tokenizer path.json]
  python cli.py params [--preset <name>] [--json]
  python cli.py arch list
  python cli.py arch validate [<id> | --spec '<JSON>' | --file config.json]
  python cli.py arch import <id> --file config.json
  python cli.py arch export [<id>] > config.json
  python cli.py arch use <id>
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
    if getattr(args,"output_mode",None)=="light" or (getattr(args,"output_mode",None) is None and sys.stdout.isatty()):
        roles=cfg.get("roles",{})
        print("Roles: "+(", ".join(k for k,v in roles.items() if v) or "none"))
        print("Device: "+str(cfg.get("hardware",{}).get("device","auto")))
        print("Full configuration: tns --json config show")
        return 0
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


def _live_local_config(cfg):
    """Distinguish a stopped service from an API failure. Never write behind a live server."""
    import errno
    net = cfg["network"]
    host = net["bind_host"]
    if host in ("0.0.0.0", "", "::"):
        host = "127.0.0.1"
    if ":" in host:
        host = f"[{host}]"
    url = f"http://{host}:{net['port']}"
    token = os.environ.get("TN_TOKEN") or config.token()
    try:
        _cli_coord_request(url, token, "GET", "/api/config")
    except urllib.error.URLError as ex:
        # HTTP errors, timeouts and auth errors must not become offline writes.
        if isinstance(ex, urllib.error.HTTPError) or getattr(ex.reason, "errno", None) != errno.ECONNREFUSED:
            raise
        if _service_running():
            raise RuntimeError("Managed service is running but its configured endpoint is unreachable; stop it before offline edits") from ex
        return None
    return url, token


def _apply_cli_config(cfg, payload):
    """CLI and agent use the same validated transaction while the service is live."""
    endpoint = _live_local_config(cfg)
    if endpoint:
        url, token = endpoint
        _cli_coord_request(url, token, "POST", "/api/config/patch", payload)
    else:
        candidate, _ = config.build_operator_candidate(cfg, payload)
        config.save(candidate)
    return config.load()


def _apply_cli_other_key(cfg, key, value):
    """Legacy instance/network edits use their existing role or network API."""
    endpoint = _live_local_config(cfg)
    if endpoint is None:
        config.save(config.set_value(cfg, key, value))
        return config.load()
    url, token = endpoint
    parsed = config.parse_cli_value(key, value)
    if key.startswith("roles.") or key == "instance.name":
        status = _cli_coord_request(url, token, "GET", "/api/roles")
        roles, hw = status["roles"], status["hardware"]
        body = {"coordinator":roles["coordinator"],"worker":roles["worker"],"broker":roles["broker"],
                "target":roles["target"],"device":roles["device"],"precision":hw["precision"],
                "merge_device":hw["merge_device"],"instance_name":status["instance"]["name"]}
        field = "instance_name" if key == "instance.name" else key.split(".",1)[1]
        field = "target" if field == "worker_target" else field
        if field not in body:
            raise ValueError(f"Unknown role or instance setting: {key}")
        body[field] = parsed
        if body["worker"] and not body["coordinator"] and body["target"] == "local":
            body["target"] = "remote"
        _cli_coord_request(url, token, "POST", "/api/roles", body)
    elif key == "network.private_swarm":
        _cli_coord_request(url, token, "POST", "/api/config", {"private_swarm":parsed})
    elif key.startswith("network.") and key.split(".",1)[1] in ("bind_host","port","advertise_host","wan_ip"):
        net = _cli_coord_request(url,token,"GET","/api/config")["network"]
        fields = {k:net[k] for k in ("bind_host","port","advertise_host","wan_ip")}
        fields[key.split(".",1)[1]]=parsed
        _cli_coord_request(url,token,"POST","/api/config",fields)
    elif key.startswith("broker."):
        _cli_coord_request(url,token,"POST","/api/config",{"broker":{key.split(".",1)[1]:parsed}})
    else:
        raise ValueError(f"{key} requires a stopped service or its dedicated management command")
    return config.load()


def cmd_set(args):
    cfg = config.load()
    items = getattr(args, "items", None)
    if items is None:  # compatibility for direct callers of cmd_set
        items = [args.key, args.value]
    if len(items) == 2 and "=" not in items[0] and not getattr(args,"json_patch","") and not getattr(args,"preset",""):
        key = config.canonical_key(items[0])
        if not (key.startswith("training.") or key.startswith("hardware.") or key=="network.checkpoint_upload_limit_bytes"):
            saved = _apply_cli_other_key(cfg, key, items[1])
            print(f"{key} = {_fmt(config._get_path(saved,key))}")
            return 0
        # The bootstrap installer ships this legacy syntax without agent_tns.
        payload = {"updates":[[key,items[1]]],"preset":"","json_patch":None}
    else:
        import shlex
        try:
            import agent_tns
        except ModuleNotFoundError as ex:
            if ex.name != "agent_tns": raise
            raise ValueError("Multi-key config patches require the complete TensorNets installation") from None
        argv = ["tns","config","set",*items]
        if getattr(args,"preset",""):
            argv += ["--preset",args.preset]
        if getattr(args,"json_patch",""):
            argv += ["--json",args.json_patch]
        payload = agent_tns.parse_tns_command(shlex.join(argv))["args"]
    saved = _apply_cli_config(cfg, payload)
    for key,_ in payload["updates"]:
        print(f"{key} = {_fmt(config._get_path(saved, config.canonical_key(key)))}")
    if payload["preset"] or payload["json_patch"]:
        print("Configuration applied.")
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
    saved = _apply_cli_config(cfg, {"preset":args.name})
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
    from tensornets.network import radar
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
    from tensornets.network import radar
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
    from tensornets.network import radar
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



# ── Phase 9: OpenClaw-style tns lifecycle, doctor, wizard & management ──────

SERVICE_PID_FILE = config.STATE / "service.pid"
SERVICE_LOG_FILE = config.STATE / "service.log"


def _pid_alive(pid: int) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _read_service_pid():
    if not SERVICE_PID_FILE.is_file():
        return None
    try:
        data = json.loads(SERVICE_PID_FILE.read_text(encoding="utf-8"))
        if isinstance(data, dict) and _pid_alive(int(data.get("pid", 0))):
            return data
    except (OSError, ValueError, TypeError):
        pass
    return None


def _systemd_user_available() -> bool:
    import shutil
    import subprocess
    if not shutil.which("systemctl"):
        return False
    try:
        r = subprocess.run(["systemctl", "--user", "show-environment"], capture_output=True, timeout=3, check=False)
        return r.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _systemd_unit_path() -> Path:
    return Path(os.environ.get("XDG_CONFIG_HOME", str(Path.home() / ".config"))) / "systemd" / "user" / "tensornets.service"


def _systemd_is_active() -> bool:
    import subprocess
    if not _systemd_user_available():
        return False
    try:
        r = subprocess.run(["systemctl", "--user", "is-active", "tensornets.service"], capture_output=True, text=True, timeout=3, check=False)
        return r.returncode == 0 and r.stdout.strip() == "active"
    except (OSError, subprocess.SubprocessError):
        return False


def cmd_get(args):
    cfg = config.load()
    key = config.canonical_key(args.key)
    val = config._get_path(cfg, key)
    if val is None and key not in {f["key"] for f in config.schema_fields()}:
        raise ValueError(f"Unknown configuration key: {args.key}")
    if getattr(args, "json", False):
        print(json.dumps({key: val}, indent=2, ensure_ascii=False))
    else:
        print(_fmt(val))
    return 0


def cmd_hardware(args):
    import hardware
    report = hardware.audit_hardware(prefix=getattr(args, "prefix", None) or str(config.ROOT))
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0
    print(hardware.format_audit_table(report))
    return 0


def cmd_doctor(args):
    import importlib.util
    import socket
    import hardware

    hw = hardware.audit_hardware(prefix=str(config.ROOT))
    checks = []

    def add_check(name, status, detail):
        checks.append({"name": name, "status": status, "detail": detail})

    # 1. Python version
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    add_check("python", "ok" if sys.version_info >= (3, 10) else "fail", f"Python {py_ver} ({sys.executable})")

    # 2. Virtual environment
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    add_check("venv", "ok" if in_venv else "warn", f"Active venv: {sys.prefix}" if in_venv else "Running outside a virtualenv")

    # 3. PyTorch & backend
    if importlib.util.find_spec("torch") is not None:
        try:
            import torch
            import core
            preference = config.load()["hardware"].get("device", "auto")
            caps = core.collect_capabilities(preference)
            available = ", ".join(caps["available_backends"])
            if caps.get("device_error"):
                add_check("torch", "warn", f"PyTorch {torch.__version__}; configured device {preference} unavailable: {caps['device_error']}")
            else:
                add_check("torch", "ok", f"PyTorch {torch.__version__}; configured device {preference} → {caps['device']} ({caps['backend']})")
            add_check("compute_backends", "ok", f"Usable backends: {available}")
        except Exception as e:
            add_check("torch", "fail", f"PyTorch import failed: {e}")
    else:
        add_check("torch", "warn", "PyTorch not installed in this Python environment")

    # 4. Core dependencies
    missing_deps = [m for m in ("flask", "waitress", "safetensors", "numpy", "transformers") if importlib.util.find_spec(m) is None]
    if not missing_deps:
        add_check("dependencies", "ok", "flask, waitress, safetensors, numpy, transformers available")
    else:
        add_check("dependencies", "warn", f"Missing packages: {', '.join(missing_deps)}")

    try:
        import libtorrent
        add_check("bittorrent", "ok", f"libtorrent {libtorrent.version}")
    except (ImportError, OSError, AttributeError):
        add_check("bittorrent", "warn", "Optional transport unavailable; HTTP remains enabled. "
                  "Use setup.sh --python 3.13 --repair-venv while stopped if you need P2P.")

    # 5. Disk space
    free_gib = float(hw.get("disk", {}).get("free_gib") or 0.0)
    add_check("disk", "ok" if free_gib >= 2.0 else "warn", f"{free_gib:.1f} GB free at {hw['disk'].get('checked_path')}")

    # 6. Config validity
    cfg = None
    try:
        cfg = config.load()
        add_check(
            "config",
            "ok",
            f"Valid schema v{cfg.get('schema_version')} (preset={cfg['training']['preset']}, setup_completed={cfg.get('setup_completed')})",
        )
    except Exception as e:
        add_check("config", "fail", f"Invalid config.json: {e}")

    # 7. State & secret file permissions
    if config.STATE.exists():
        st_mode = config.STATE.stat().st_mode & 0o777
        add_check("state_dir_perms", "ok" if st_mode == 0o700 else "warn", f"{config.STATE} mode {oct(st_mode)} (recommended 0o700)")
        for sec in (config.TOKEN_FILE, config.BROKER_TOKEN_FILE, config.AGENT_AUTH_FILE, config.PEERS_FILE):
            if sec.exists():
                m = sec.stat().st_mode & 0o777
                add_check(f"perms:{sec.name}", "ok" if (m & 0o077) == 0 else "warn", f"{sec.name} mode {oct(m)} (recommended 0o600)")
    else:
        add_check("state_dir_perms", "warn", f"{config.STATE} not initialized yet (run 'tns init')")

    # 8. Port & service check
    if cfg is not None:
        port = int(cfg["network"]["port"])
        host = cfg["network"]["bind_host"]
        pid_info = _read_service_pid()
        sysd_active = _systemd_is_active()
        if sysd_active or pid_info:
            add_check("service", "ok", f"Running ({'systemd' if sysd_active else 'pid ' + str(pid_info['pid'])}) on port {port}")
        else:
            in_use = False
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                    s.settimeout(0.5)
                    in_use = s.connect_ex(("127.0.0.1", port)) == 0
            except OSError:
                pass
            add_check("port", "warn" if in_use else "ok", f"Port {port} ({host}) is {'in use' if in_use else 'available'}")

    overall = "fail" if any(c["status"] == "fail" for c in checks) else ("warn" if any(c["status"] == "warn" for c in checks) else "ok")
    payload = {"status": overall, "checks": checks, "hardware": hw}
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0 if overall != "fail" else 1

    print(hardware.format_audit_table(hw))
    print("")
    print("Health & Environment Checks")
    print("=" * 60)
    icons = {"ok": "[OK]  ", "warn": "[WARN]", "fail": "[FAIL]"}
    for c in checks:
        print(f"  {icons[c['status']]} {c['name']:<18} {c['detail']}")
    print("=" * 60)
    print(f"Overall status: {overall.upper()}")
    return 0 if overall != "fail" else 1


def cmd_init(args):
    import hardware

    hw = hardware.audit_hardware(prefix=str(config.ROOT))
    rec = hw["recommendation"]
    cfg = config.load()
    interactive = (not getattr(args, "non_interactive", False)) and (not getattr(args, "yes", False)) and sys.stdin.isatty()

    def ask(prompt_txt, default_val):
        if not interactive:
            return default_val
        raw = input(f"{prompt_txt} [{default_val}]: ").strip()
        return raw if raw else default_val

    if interactive and not getattr(args, "json", False):
        print(hardware.format_audit_table(hw))
        print("")
        print("TensorNets First-Run Setup Wizard")
        print("=" * 60)

    default_name = getattr(args, "name", None) or cfg.get("instance", {}).get("name") or config.default_instance()["name"]
    inst_name = ask("1/5 Instance name", default_name)

    default_role = getattr(args, "role", None) or rec.get("role", "coordinator")
    role = ask("2/5 Instance role (coordinator / worker / broker)", default_role).lower()
    if role not in ("coordinator", "worker", "broker"):
        raise ValueError("role must be one of: coordinator, worker, broker")

    avail_presets = list(config.PRESETS.keys())
    default_preset = getattr(args, "preset", None) or rec.get("preset", "laptop-cpu")
    preset = ask(f"3/5 Training preset ({', '.join(avail_presets)})", default_preset)

    default_fw = getattr(args, "firewall", None) or cfg.get("firewall", {}).get("mode", "manual")
    fw_mode = ask(f"4/5 Firewall mode ({', '.join(config.FIREWALL_MODES)})", default_fw)
    if fw_mode not in config.FIREWALL_MODES:
        raise ValueError(f"firewall mode must be one of: {', '.join(config.FIREWALL_MODES)}")

    default_max_peers = getattr(args, "max_peers", None)
    if default_max_peers is None:
        default_max_peers = cfg.get("firewall", {}).get("max_peers", 32)
    max_peers = int(ask("5/5 Max approved peers", str(default_max_peers)))

    cfg["instance"] = config.validate_instance({"name": inst_name}, base=cfg.get("instance"))
    if role == "coordinator":
        cfg["roles"] = {"coordinator": True, "worker": True, "broker": False, "worker_target": "local"}
    elif role == "worker":
        cfg["roles"] = {"coordinator": False, "worker": True, "broker": False, "worker_target": "remote"}
    elif role == "broker":
        cfg["roles"] = {"coordinator": False, "worker": False, "broker": True, "worker_target": "local"}

    cfg = config.apply_preset(cfg, preset)
    device_pref = getattr(args, "device", None) or "auto"
    cfg["hardware"] = config.validate_hardware({"device": device_pref}, base=cfg.get("hardware"))
    cfg["firewall"] = config.validate_firewall({"mode": fw_mode, "max_peers": max_peers}, base=cfg.get("firewall"))

    if getattr(args, "host", None):
        cfg["network"]["bind_host"] = args.host
        cfg["network"]["advertise_host"] = args.host
    if getattr(args, "port", None):
        cfg["network"]["port"] = int(args.port)

    cfg["setup_completed"] = True
    config.save(cfg)
    tok = config.token()

    summary = {
        "setup_completed": True,
        "instance": cfg["instance"],
        "role": role,
        "roles": cfg["roles"],
        "preset": cfg["training"]["preset"],
        "hardware": cfg["hardware"],
        "firewall": {"mode": cfg["firewall"]["mode"], "max_peers": cfg["firewall"]["max_peers"]},
        "panel_url": config.panel_url(cfg),
        "config_path": str(config.CONFIG),
    }
    if getattr(args, "json", False):
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0
    print("")
    print("TensorNets setup complete!")
    print(f"  Instance : {cfg['instance']['name']} ({cfg['instance']['id']})")
    print(f"  Role     : {role}")
    print(f"  Preset   : {cfg['training']['preset']} ({config.arch_summary(cfg['training'])})")
    print(f"  Firewall : mode={cfg['firewall']['mode']}, max_peers={cfg['firewall']['max_peers']}")
    label, url = _role_endpoint(role, cfg)
    print(f"  {label:<9}: {url}")
    print(f"  Token    : {tok}")
    if role == "broker":
        print(f"  Broker   : {config.broker_token()}")
    print("  Next     : run 'tns start' to launch the server.")
    return 0



def _role_endpoint(role, cfg, port_override=None):
    """Return (label, url) for the Web UI panel served by server.py for every role."""
    if port_override is not None:
        net = cfg.get("network", {})
        host = net.get("advertise_host") or net.get("bind_host") or "127.0.0.1"
        return "Panel", f"http://{host}:{int(port_override)}"
    return "Panel", config.panel_url(cfg)


def _remove_pid_file_if_matches(pid):
    if not SERVICE_PID_FILE.is_file():
        return
    try:
        data = json.loads(SERVICE_PID_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return
    try:
        stored = int(data.get("pid", -1)) if isinstance(data, dict) else -1
    except (TypeError, ValueError):
        stored = -1
    if stored == pid:
        SERVICE_PID_FILE.unlink(missing_ok=True)


def _tail_service_log(n=15):
    if not SERVICE_LOG_FILE.is_file():
        return []
    try:
        return SERVICE_LOG_FILE.read_text(encoding="utf-8", errors="replace").splitlines()[-n:]
    except OSError:
        return []



def cmd_token(args):
    broker = bool(getattr(args, "broker", False))
    value = config.broker_token() if broker else config.token()
    path = config.BROKER_TOKEN_FILE if broker else config.TOKEN_FILE
    if getattr(args, "json", False):
        print(json.dumps({"token": value, "path": str(path), "kind": "broker" if broker else "instance"}, indent=2))
        return 0
    if getattr(args, "path", False):
        print(path)
        return 0
    print(value)
    return 0


def cmd_start(args):
    import subprocess
    cfg = config.load()
    role = getattr(args, "role", None)
    if not role:
        if cfg["roles"].get("broker") and not cfg["roles"].get("coordinator"):
            role = "broker"
        elif cfg["roles"].get("worker") and not cfg["roles"].get("coordinator"):
            role = "worker"
        else:
            role = "coordinator"

    explicit_role = getattr(args, "role", None)
    cfg_changed = False
    if explicit_role == "coordinator":
        if not cfg["roles"].get("coordinator"):
            cfg["roles"]["coordinator"] = True
            cfg_changed = True
        if (
            cfg["roles"].get("worker", True)
            and cfg["roles"].get("worker_target") == "remote"
            and not cfg.get("remote_address")
        ):
            cfg["roles"]["worker_target"] = "local"
            cfg_changed = True
    elif explicit_role == "worker":
        desired_roles = {
            **cfg["roles"],
            "coordinator": False,
            "worker": True,
            "worker_target": "remote",
        }
        if cfg["roles"] != desired_roles:
            cfg["roles"] = desired_roles
            cfg_changed = True
    elif explicit_role == "broker":
        desired_roles = {
            **cfg["roles"],
            "coordinator": False,
            "broker": True,
        }
        if cfg["roles"] != desired_roles:
            cfg["roles"] = desired_roles
            cfg_changed = True

    port = getattr(args, "port", None)
    host = getattr(args, "host", None)
    if port is not None or host is not None:
        if host:
            cfg["network"]["bind_host"] = host
            cfg["network"]["advertise_host"] = host
        if port is not None:
            cfg["network"]["port"] = int(port)
        cfg_changed = True
    if cfg_changed:
        config.save(cfg)

    foreground = bool(getattr(args, "foreground", False))
    if not foreground and role == "coordinator" and _systemd_unit_path().is_file() and _systemd_user_available():
        r = subprocess.run(["systemctl", "--user", "start", "tensornets.service"], capture_output=True, text=True, check=False)
        if r.returncode == 0:
            print("Started tensornets.service via systemd.")
            print(f"  Panel : {config.panel_url(cfg)}")
            print(f"  Token : {config.token()}")
            return 0

    # Always launch server.py so the Web UI panel and role-appropriate APIs
    # are reachable regardless of start role (coordinator, worker, broker, or combinations).
    script = str(config.ROOT / "server.py")
    cmd = [sys.executable, "-u", script]

    if foreground:
        os.execv(sys.executable, cmd)

    existing = _read_service_pid()
    if existing:
        running_role = existing.get("role") or role
        print(f"TensorNets is already running (pid {existing['pid']}, role={running_role}).")
        label, url = _role_endpoint(running_role, cfg, port_override=port)
        print(f"  {label} : {url}")
        print(f"  Token : {config.token()}")
        if running_role == "broker" or cfg["roles"].get("broker"):
            print(f"  Broker Token : {config.broker_token()}")
        return 0

    config.ensure_state()
    log_fh = open(SERVICE_LOG_FILE, "a", encoding="utf-8")
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(config.ROOT),
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    finally:
        log_fh.close()
    meta = {
        "pid": proc.pid,
        "role": role,
        "host": cfg["network"]["bind_host"],
        "port": cfg["network"]["port"],
        "started_at": time.time(),
        "log_file": str(SERVICE_LOG_FILE),
    }
    SERVICE_PID_FILE.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    time.sleep(0.35)
    rc = proc.poll()
    if rc is not None:
        _remove_pid_file_if_matches(proc.pid)
        print(f"Failed to start TensorNets ({role}): exited immediately with code {rc}.", file=sys.stderr)
        tail = _tail_service_log(15)
        if tail:
            print(f"Last {len(tail)} line(s) of {SERVICE_LOG_FILE}:", file=sys.stderr)
            for line in tail:
                print(line, file=sys.stderr)
        return 1
    print(f"Started TensorNets ({role}) in background (pid {proc.pid}).")
    label, url = _role_endpoint(role, cfg, port_override=port)
    print(f"  {label} : {url}")
    print(f"  Token : {config.token()}")
    if role == "broker" or cfg["roles"].get("broker"):
        print(f"  Broker Token : {config.broker_token()}")
    print(f"  Logs  : {SERVICE_LOG_FILE}")
    return 0

def cmd_stop(args):
    import signal
    import subprocess

    stopped = False
    if _systemd_is_active():
        r = subprocess.run(["systemctl", "--user", "stop", "tensornets.service"], capture_output=True, text=True, check=False)
        if r.returncode == 0:
            print("Stopped tensornets.service via systemd.")
            stopped = True

    meta = _read_service_pid()
    if meta:
        pid = int(meta["pid"])
        try:
            os.kill(pid, signal.SIGTERM)
            for _ in range(50):
                if not _pid_alive(pid):
                    break
                time.sleep(0.1)
            if _pid_alive(pid):
                os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
        try:
            SERVICE_PID_FILE.unlink(missing_ok=True)
        except OSError:
            pass
        print(f"Stopped TensorNets process (pid {pid}).")
        stopped = True

    if not stopped:
        print("TensorNets is not running.")
    return 0


def cmd_restart(args):
    cmd_stop(args)
    return cmd_start(args)


def cmd_status(args):
    import hardware
    cfg = config.load()
    sysd_active = _systemd_is_active()
    meta = _read_service_pid()
    running = sysd_active or (meta is not None)
    url = config.panel_url(cfg)

    live_state = None
    try:
        tok = config.token()
        live_state = _cli_coord_request(f"http://127.0.0.1:{cfg['network']['port']}", tok, "GET", "/api/state")
        running = True
    except Exception:
        pass

    hw = hardware.audit_hardware(prefix=str(config.ROOT))
    payload = {
        "running": running,
        "manager": "systemd" if sysd_active else ("pidfile" if meta else ("external" if live_state else "stopped")),
        "pid": meta["pid"] if meta else None,
        "instance": cfg.get("instance"),
        "roles": cfg.get("roles"),
        "preset": cfg["training"]["preset"],
        "panel_url": url,
        "setup_completed": bool(cfg.get("setup_completed", False)),
        "recommended_backend": hw["recommendation"]["backend"],
        "device_preference": cfg["hardware"]["device"],
        "live_compute_selection": live_state.get("capabilities") if isinstance(live_state, dict) else None,
        "live_workers": len(live_state.get("nodes", {})) if isinstance(live_state, dict) else None,
        "live_corpus_ready": live_state.get("corpus_ready") if isinstance(live_state, dict) else None,
    }
    if getattr(args, "json", False):
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    print(f"Status   : {'RUNNING' if running else 'STOPPED'} ({payload['manager']}{', pid ' + str(payload['pid']) if payload['pid'] else ''})")
    print(f"Instance : {cfg['instance']['name']} ({cfg['instance']['id']})")
    print(f"Panel    : {url}")
    print(f"Preset   : {cfg['training']['preset']}  |  Backend rec: {payload['recommended_backend']}")
    caps = payload["live_compute_selection"] or {}
    if caps.get("device_error"):
        selection = "unavailable: " + caps["device_error"]
    elif caps.get("backend"):
        selection = f"{caps['backend']} ({caps.get('device', '?')})"
    else:
        selection = "not reported"
    print(f"Compute  : configured {caps.get('device_preference', payload['device_preference'])} | resolved {selection}")
    print(f"Setup    : {'completed' if payload['setup_completed'] else 'pending (run tns init)'}")
    if live_state is not None:
        print(f"Live API : reachable ({payload['live_workers']} worker(s), corpus_ready={payload['live_corpus_ready']})")
    return 0


def cmd_logs(args):
    n = max(1, int(getattr(args, "lines", 50) or 50))
    run_id = getattr(args, "run_id", None)
    def selected(events):
        source = (getattr(args, "source", None) or "").casefold()
        level = getattr(args, "level", None)
        category = getattr(args, "category", None)
        query = (getattr(args, "search", None) or "").casefold()
        return [e for e in events if (not source or source in str(e.get("source","")).casefold())
                and (not level or e.get("level")==level)
                and (not category or e.get("category","system")==category)
                and (not query or query in json.dumps(e,ensure_ascii=False).casefold())][-n:]
    def print_events(events):
        for e in events:
            detail = " ".join(f"{k}={v}" for k,v in (e.get("details") or {}).items() if v is not None)
            print(f"[{e.get('time', e.get('ts', ''))}] {e.get('level','INFO'):<5} {e.get('source',''):<12} [{e.get('category','system')}] {e.get('message','')} {detail}".rstrip())
    if getattr(args, "service", False):
        if not SERVICE_LOG_FILE.is_file():
            print("No service log file found yet.")
            return 0
        lines = SERVICE_LOG_FILE.read_text(encoding="utf-8", errors="replace").splitlines()[-n:]
        if getattr(args, "json", False):
            print(json.dumps({"log_file": str(SERVICE_LOG_FILE), "lines": lines}, indent=2))
        else:
            print("\n".join(lines))
        return 0

    if run_id:
        log_path = config.ROOT / "run" / run_id / "logs.jsonl"
        if not log_path.is_file():
            raise ValueError(f"No persisted logs found for run_id={run_id!r}")
        events = []
        for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.strip():
                try:
                    events.append(json.loads(line))
                except ValueError:
                    pass
        events = selected(events)
        if getattr(args, "json", False):
            print(json.dumps({"run_id": run_id, "events": events}, indent=2, ensure_ascii=False))
        else:
            print_events(events)
        return 0

    # Try live API first, then fallback to service log
    cfg = config.load()
    try:
        tok = config.token()
        res = _cli_coord_request(f"http://127.0.0.1:{cfg['network']['port']}", tok, "GET", "/api/logs?tail=5000")
        events = selected(res.get("events") or [])
        if getattr(args, "json", False):
            print(json.dumps({"events": events}, indent=2, ensure_ascii=False))
        else:
            print_events(events)
        return 0
    except Exception:
        if SERVICE_LOG_FILE.is_file():
            lines = SERVICE_LOG_FILE.read_text(encoding="utf-8", errors="replace").splitlines()[-n:]
            print("\n".join(lines))
            return 0
        print("No live server or service log found. Start TensorNets with 'tns start' or pass --run-id.")
        return 0


def cmd_corpus(args):
    from urllib.parse import quote
    cfg=config.load()
    url=f"http://127.0.0.1:{cfg['network']['port']}"
    act=args.action
    if act in ("prepare","preparation","prepstop"):
        from agent_tns import corpus_preparation_request
        method,path,payload=corpus_preparation_request(act,vars(args));out=_cli_coord_request(url,config.token(),method,path,payload)
    elif act=="status":
        out=_cli_coord_request(url,config.token(),"GET","/api/data/builder"+("?id="+quote(args.id,safe="") if args.id else ""))
    else:
        payload={"action":"start" if act=="build" else act}
        if act=="build":
            from agent_tns import corpus_build_request
            payload=corpus_build_request(vars(args))
        elif act=="inspect":
            pass
        else:
            payload["id"]=args.id
            if act=="activate":payload.update(token_budget=args.budget,allow_partial=args.allow_partial,**({"token_budget_mode":args.budget_mode} if getattr(args,"budget_mode",None) else {}))
        out=_cli_coord_request(url,config.token(),"POST","/api/data/builder",payload)
    from tensornets.operator import emit
    emit(out,args,"corpus",act)
    return 0


def _exact_operator_target(rows,value,key="id",name="name"):
    direct=[row for row in rows if row.get(key)==value]
    matches=direct or [row for row in rows if row.get(name)==value]
    if len(matches)!=1:raise ValueError("Select an exact, unambiguous target from the list")
    return matches[0]


def _operator_defaults(args,url,token):
    """CLI-only convenience: resolve identities without weakening Harness CAS."""
    from tensornets.operator import confirm
    group,action=args.command,args.action
    def get(path):return _cli_library_request(url,token,"GET",path)
    if group=="workflow" and action in ("run","preflight","save","clone") and not args.revision:
        args.revision=get("/api/workflows")["project"]["revision"]
    if group=="sources" and action=="delete" and not args.revision:
        row=_exact_operator_target(get("/api/data/sources")["sources"],args.id)
        confirm("Remove dataset source "+str(row.get("name",args.id))+"? Downloaded data stays.",args.yes)
        args.id=row["id"];args.revision=row["revision"]
    if group=="model" and action=="adapter-delete" and not args.revision:
        row=_exact_operator_target(get("/api/inference/adapters")["adapters"],args.run_id,"run_id")
        confirm("Delete adapter "+row["run_id"]+"? Its existing merged model stays.",args.yes)
        args.revision=row["revision"]


def cmd_jobs(args):
    from urllib.parse import urlencode
    from tensornets.operator import emit
    cfg=config.load()
    query={"limit":args.limit}
    if args.before is not None:query["before"]=args.before
    out=_cli_library_request(f"http://127.0.0.1:{cfg['network']['port']}",config.token(),"GET","/api/jobs?"+urlencode(query))
    emit(out,args,"jobs")
    return 0


def cmd_workflow_approve(args):
    from urllib.parse import quote
    from tensornets.operator import confirm
    cfg=config.load();url=f"http://127.0.0.1:{cfg['network']['port']}";tok=config.token()
    path="/api/operator/workflow-approval"
    review=_cli_library_request(url,tok,"GET",path+"?event_id="+quote(args.event,safe=""))
    if args.revision and review["revision"]!=args.revision:raise ValueError("Source revision changed")
    if args.yes and not args.revision:raise ValueError("--yes requires the exact reviewed --revision")
    print("Source revision:",review["revision"],file=sys.stderr)
    print(review["warning"],file=sys.stderr)
    for filename,source in review["files"].items():
        safe="".join(ch if ch in "\n\t" or ch.isprintable() else repr(ch)[1:-1] for ch in source)
        print("\n--- "+filename+" ---\n"+safe,file=sys.stderr)
    confirm("Decline this execution?" if args.decline else "Execute exactly this Python source?",args.yes)
    result=_cli_coord_request(url,tok,"POST",path,{"event_id":args.event,"revision":review["revision"],"approve":not args.decline})
    print(json.dumps(result,ensure_ascii=False))
    return 0


def cmd_operator(args):
    import agent_tns
    from tensornets.operator import emit
    cfg=config.load()
    url=f"http://127.0.0.1:{cfg['network']['port']}";tok=config.token()
    _operator_defaults(args,url,tok)
    method,path,payload=agent_tns.operator_request(args.command+" "+args.action,vars(args))
    try:
        out=_cli_coord_request(url,tok,method,path,payload)
    except urllib.error.HTTPError as ex:
        try:message=json.loads(ex.read().decode("utf-8")).get("error") or str(ex)
        except (ValueError,TypeError,AttributeError):message=str(ex)
        raise ValueError(message) from ex
    emit(out,args)
    return 1 if args.command in ("posttrain","workflow") and args.action in ("preflight","run") and not out.get("ready",True) else 0


def _cli_library_request(url,token,method,path):
    try:return _cli_coord_request(url,token,method,path)
    except urllib.error.HTTPError as ex:
        try:message=json.loads(ex.read().decode("utf-8")).get("error") or str(ex)
        except (ValueError,TypeError,AttributeError):message=str(ex)
        raise ValueError(message) from ex


def cmd_files(args):
    from urllib.parse import quote
    cfg=config.load();url=f"http://127.0.0.1:{cfg['network']['port']}"
    if args.action=="list":
        out=_cli_library_request(url,config.token(),"GET","/api/data/library")
    else:
        ref=args.ref if not args.ref.startswith("up-") else "upload:"+args.ref
        path="/api/data/library?ref="+quote(ref,safe="")+("&force=true" if args.force else "")
        out=_cli_library_request(url,config.token(),"DELETE",path)
    from tensornets.operator import emit
    emit(out,args,"files")
    return 0


def cmd_runs(args):
    from urllib.parse import quote
    cfg=config.load();url=f"http://127.0.0.1:{cfg['network']['port']}"
    out=_cli_library_request(url,config.token(),"GET","/api/runs")
    if args.action=="delete":
        from tensornets.operator import confirm
        row=next((x for x in out["runs"] if x["run_id"]==args.run_id),None)
        if not row or not row.get("delete_revision"):raise ValueError("Unknown or non-removable saved run")
        confirm("Delete saved run "+args.run_id+" and its model weights? Datasets stay.",bool(args.confirm or getattr(args,"yes",False)))
        out=_cli_library_request(url,config.token(),"DELETE","/api/runs/"+quote(args.run_id,safe="")+"?revision="+row["delete_revision"])
    from tensornets.operator import emit
    emit(out,args,"run")
    return 0


def cmd_arch(args):
    """Route architecture operations through the same coordinator API as Studio/agent."""
    import agent_tns

    payload = agent_tns.arch_payload(args.action, vars(args), allow_file=True)
    cfg = config.load()
    url = args.url or f"http://127.0.0.1:{cfg['network']['port']}"
    token = os.environ.get("TN_TOKEN") or config.token()
    try:
        out = _cli_coord_request(url, token, "POST", "/api/arch", payload)
    except urllib.error.HTTPError as ex:
        # Preserve the shared resolver's field-specific explanation. Redact
        # recognized secrets before printing a diagnostic from a remote server.
        try:
            error = json.loads(ex.read(65536))
            detail = error.get("error", ex.reason) if isinstance(error, dict) else ex.reason
        except (ValueError, OSError):
            detail = ex.reason
        raise RuntimeError(f"Architecture API returned HTTP {ex.code}: {agent_tns.sanitize_output(detail, extra_secrets=(token,))}") from None
    if args.action == "export":
        # A bare definition can be round-tripped directly into arch import.
        if not isinstance(out, dict) or not isinstance(out.get("spec"), dict):
            raise RuntimeError("Architecture API did not return an exportable specification")
        out = out["spec"]
    from tensornets.operator import emit
    emit(out,args,"arch",always_json=args.action=="export")
    return 0


def cmd_train(args):
    cfg = config.load()
    tok = os.environ.get("TN_TOKEN") or config.token()
    base_url = getattr(args, "url", None) or f"http://127.0.0.1:{cfg['network']['port']}"
    act = args.action
    if act == "status":
        st = _cli_coord_request(base_url, tok, "GET", "/api/state")
        if getattr(args, "json", False):
            print(json.dumps(st, indent=2, ensure_ascii=False))
        else:
            if not isinstance(st, dict):
                raise ValueError("Invalid training status response from coordinator")
            # /api/state returns artifact names as a list; older coordinators
            # may use a name-to-metadata mapping. Keep JSON output untouched.
            files = st.get("files", [])
            if not isinstance(files, (list, dict)) or any(not isinstance(name, str) for name in files):
                raise ValueError("Invalid artifact list in coordinator status")
            print(f"Run ID       : {st.get('run_id') or '-'}")
            print(f"Corpus ready : {st.get('corpus_ready')}")
            print(f"Workers      : {len(st.get('nodes', {}))}")
            print(f"Artifacts    : {', '.join(files) or 'none'}")
        return 0
    if act == "preflight":
        out = _cli_coord_request(base_url, tok, "GET", "/api/training/preflight")
        out["issues"] = out.get("blockers", [])  # legacy JSON field
        if getattr(args, "json", False):
            print(json.dumps(out, indent=2, ensure_ascii=False))
        else:
            print("Preflight:", "READY" if out["ready"] else "BLOCKED")
            for msg in out.get("blockers", []):
                print(f"  - {msg}")
            for msg in out.get("warnings", []):
                print(f"  Warning: {msg}")
        return 0 if out["ready"] else 1
    if act in ("start", "pipeline"):
        payload = {}
        if getattr(args,"steps",None) is not None: payload["steps"] = args.steps
        if getattr(args,"new_run",False): payload["new_run"] = True
        resume = getattr(args,"resume",False)
        if resume:
            payload["resume"] = True
            if isinstance(resume,str): payload["resume_run_id"] = resume
        if act=="pipeline":
            payload["no_merge"] = bool(args.no_merge)
            path="/api/pipeline"
        else:
            payload["type"]=args.job_type
            if getattr(args,"node",None): payload["node"]=args.node
            if getattr(args,"slot",None) is not None: payload["slot"]=args.slot
            path="/api/start"
        res = _cli_coord_request(base_url, tok, "POST", path, payload)
        from tensornets.operator import emit
        emit(res,args,"train",act)
        return 0
    if act == "stop":
        res = _cli_coord_request(base_url,tok,"POST","/api/training/stop",{"node":args.node or ""})
        from tensornets.operator import emit
        emit(res,args,"train",act)
        return 0
    return 1


DEFAULT_UPDATE_SOURCE = "https://github.com/H5N3RG/TensorNets.git"
INSTALL_METADATA_NAME = ".tensornets-install.json"

# Application files that an update may replace. User state is never touched.
_UPDATE_TOP_FILES = (
    "ui.html", "setup.sh", "tns", "requirements.txt", "README.md", "LICENSE", ".gitignore",
)
# Reserved namespace for future packaged application code. Keep root entrypoints
# flat until pre-package copied installers have an explicit upgrade path.
_UPDATE_DIRS = ("docs", "tests", "samples", "assets", "tensornets")
_UPDATE_EXECUTABLES = ("setup.sh", "tns", "cli.py", "hardware.py")
_PROTECTED_NAMES = {".tensornets", "run", "training_data", "model_imports", "custom_nodes", "corpus", "corpus.txt", "venv", ".venv", "config.json", ".git"}


def _install_metadata_path() -> Path:
    return config.ROOT / INSTALL_METADATA_NAME


def _read_install_metadata() -> dict:
    path = _install_metadata_path()
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_install_metadata(meta: dict) -> None:
    path = _install_metadata_path()
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _sanitize_source(url: str) -> str:
    """Drop embedded credentials (user:token@) from an http(s) URL."""
    url = (url or "").strip()
    if "://" in url:
        scheme, rest = url.split("://", 1)
        host_part, slash, tail = rest.partition("/")
        if "@" in host_part:
            host_part = host_part.rsplit("@", 1)[1]
        url = f"{scheme}://{host_part}{slash}{tail}"
    return url


def _short(sha) -> str:
    sha = (sha or "").strip()
    return sha[:7] if sha else "unknown"


def _run_git(args, cwd=None, timeout=120):
    import subprocess
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    try:
        return subprocess.run(
            ["git", *args],
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            env=env,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return subprocess.CompletedProcess(["git", *args], 1, "", str(exc))


def _git_available() -> bool:
    import shutil
    return shutil.which("git") is not None


def _file_sha256(path: Path) -> str:
    import hashlib
    if not path.is_file():
        return ""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _service_running() -> bool:
    return _systemd_is_active() or (_read_service_pid() is not None)


def _restart_after_update(args) -> str:
    import io
    from contextlib import redirect_stderr, redirect_stdout
    from types import SimpleNamespace

    if not _service_running():
        return "not running (start it with 'tns start')"
    if getattr(args, "no_restart", False):
        return "skipped (--no-restart); run 'tns restart' to load the new version"
    buf_out, buf_err = io.StringIO(), io.StringIO()
    try:
        with redirect_stdout(buf_out), redirect_stderr(buf_err):
            rc = cmd_restart(SimpleNamespace(role=None, host=None, port=None, foreground=False, daemon=True))
    except Exception as exc:  # noqa: BLE001 - report, never crash the update
        return f"failed ({exc}); run 'tns restart' manually"
    if rc == 0:
        return "restarted"
    detail = (buf_err.getvalue() or buf_out.getvalue()).strip().splitlines()
    return "failed" + (f" ({detail[-1]})" if detail else "") + "; run 'tns restart' manually"


def _install_requirements(args, changed: bool) -> str:
    import subprocess
    if not changed:
        return "unchanged"
    if getattr(args, "no_deps", False):
        return "changed, skipped (--no-deps); run 'pip install -r requirements.txt' manually"
    req = config.ROOT / "requirements.txt"
    if not req.is_file():
        return "requirements.txt missing"
    print("requirements.txt changed; installing dependencies ...")
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-r", str(req)], check=False)
    if r.returncode != 0:
        return f"pip install failed (exit {r.returncode})"
    if (config.ROOT / "runtime_env.py").is_file():
        # Keep the active Python/torch environment during ordinary updates.
        # The optional transport is probed before pip install, not a hard dependency.
        from runtime_env import install_optional
        if not install_optional(sys.executable):
            return "installed; optional BitTorrent transport unavailable (HTTP remains enabled)"
    return "installed"


def _refresh_runtime(args, meta=None):
    """Always re-read hardware, even when the source revision is unchanged."""
    import subprocess
    helper = config.ROOT / "runtime_env.py"
    if not helper.is_file():
        return "runtime audit unavailable"
    policy = (meta or _read_install_metadata()).get("backend_request", "auto")
    if policy not in ("auto", "cpu", "cuda", "rocm", "xpu", "mps", "vulkan"):
        policy = "auto"
    cmd = [sys.executable, str(helper), "reconcile", "--app-dir", str(config.ROOT),
           "--backend", policy, "--update"]
    if getattr(args, "no_deps", False):
        cmd.append("--no-deps")
    try:
        r = subprocess.run(cmd, check=False)
        return "hardware re-audited" if r.returncode == 0 else f"runtime audit/migration failed (exit {r.returncode}); previous venv retained"
    except OSError as exc:
        return f"runtime audit failed: {exc}"


def _resolve_update_source(args, meta: dict):
    source = getattr(args, "source", None) or meta.get("source_repo") or DEFAULT_UPDATE_SOURCE
    branch = getattr(args, "branch", None) or meta.get("branch") or "main"
    return _sanitize_source(str(source)), str(branch)


def _local_source_path(source: str):
    if source.startswith("file://"):
        from urllib.parse import urlparse, unquote
        return Path(unquote(urlparse(source).path))
    if "://" in source or source.startswith("git@"):
        return None
    p = Path(source).expanduser()
    return p if p.exists() else None


def _is_bare_repo(path: Path) -> bool:
    if (path / ".git").exists():
        return False
    return (path / "HEAD").is_file() and (path / "objects").is_dir()


def _github_archive_url(source: str, branch: str):
    from urllib.parse import quote
    m = None
    for prefix in ("https://github.com/", "http://github.com/", "git@github.com:"):
        if source.startswith(prefix):
            m = source[len(prefix):]
            break
    if not m:
        return None
    m = m.rstrip("/")
    if m.endswith(".git"):
        m = m[:-4]
    parts = m.split("/")
    if len(parts) != 2 or not all(parts):
        return None
    return f"https://github.com/{parts[0]}/{parts[1]}/archive/refs/heads/{quote(branch, safe='/')}.tar.gz"


def _safe_extract_tar(tar_path: Path, dest: Path) -> None:
    import tarfile
    dest = dest.resolve()
    with tarfile.open(tar_path, "r:*") as tf:
        for member in tf.getmembers():
            name = member.name
            if name.startswith("/") or ".." in Path(name).parts:
                raise ValueError(f"Refusing unsafe archive member: {name}")
            target = (dest / name).resolve()
            if target != dest and dest not in target.parents:
                raise ValueError(f"Refusing archive member outside destination: {name}")
            if member.issym() or member.islnk():
                link = Path(member.linkname)
                if link.is_absolute():
                    raise ValueError(f"Refusing absolute link in archive: {name}")
                base = target.parent if member.issym() else dest
                resolved = (base / link).resolve()
                if resolved != dest and dest not in resolved.parents:
                    raise ValueError(f"Refusing link escaping destination: {name}")
            if not (member.isfile() or member.isdir() or member.issym() or member.islnk()):
                raise ValueError(f"Refusing special archive member: {name}")
        try:
            tf.extractall(dest, filter="data")
        except TypeError:
            tf.extractall(dest)


def _find_app_root(path: Path) -> Path:
    if (path / "cli.py").is_file() and (path / "config.py").is_file():
        return path
    subs = [p for p in sorted(path.iterdir()) if p.is_dir()] if path.is_dir() else []
    for sub in subs:
        if (sub / "cli.py").is_file() and (sub / "config.py").is_file():
            return sub
    raise ValueError(f"Downloaded source at {path} does not look like TensorNets (cli.py/config.py missing).")


def _fetch_update_source(source: str, branch: str, tmp: Path):
    """Materialize the update source under tmp. Returns (app_root, commit_sha)."""
    local = _local_source_path(source)
    dest = tmp / "src"
    if local is not None and local.is_dir() and not (local / ".git").exists() and not _is_bare_repo(local):
        import shutil
        root = _find_app_root(local)
        shutil.copytree(
            root,
            dest,
            ignore=shutil.ignore_patterns(".git", ".tensornets", "run", "training_data", "venv", ".venv", ".runtime", ".venv-backup-*", "__pycache__", "corpus", "corpus.txt"),
            symlinks=True,
        )
        return dest, ""

    if _git_available():
        clone_src = str(local) if local is not None else source
        r = _run_git(["clone", "--quiet", "--depth", "1", "--branch", branch, clone_src, str(dest)], timeout=600)
        if r.returncode != 0:
            raise RuntimeError(f"git clone failed: {(r.stderr or r.stdout).strip()}")
        rev = _run_git(["rev-parse", "HEAD"], cwd=dest)
        sha = rev.stdout.strip() if rev.returncode == 0 else ""
        return _find_app_root(dest), sha

    archive = _github_archive_url(source, branch)
    if not archive:
        raise RuntimeError("git is not installed and the update source is not a GitHub repository or local directory.")
    tar_path = tmp / "src.tar.gz"
    req = urllib.request.Request(archive, headers={"User-Agent": "TensorNets-updater"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tar_path, "wb") as fh:
        while True:
            chunk = resp.read(1 << 16)
            if not chunk:
                break
            fh.write(chunk)
    extract_dir = tmp / "extract"
    extract_dir.mkdir()
    _safe_extract_tar(tar_path, extract_dir)
    return _find_app_root(extract_dir), ""


def _remote_branch_sha(source: str, branch: str):
    local = _local_source_path(source)
    if local is not None and local.is_dir() and not (local / ".git").exists() and not _is_bare_repo(local):
        return None, "local directory source has no git history"
    if not _git_available():
        return None, "git is not installed"
    target = str(local) if local is not None else source
    r = _run_git(["ls-remote", target, f"refs/heads/{branch}"], timeout=120)
    if r.returncode != 0:
        return None, (r.stderr or r.stdout).strip() or "git ls-remote failed"
    for line in r.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[1] == f"refs/heads/{branch}":
            return parts[0], ""
    return None, f"branch '{branch}' not found at {source}"


def _iter_update_files(src_root: Path):
    for p in sorted(src_root.glob("*.py")):
        if p.is_file():
            yield p.relative_to(src_root)
    for name in _UPDATE_TOP_FILES:
        if (src_root / name).is_file():
            yield Path(name)
    for d in _UPDATE_DIRS:
        base = src_root / d
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
                yield p.relative_to(src_root)


def _sync_update_files(src_root: Path, dst_root: Path):
    import shutil
    config.validate_package_copy(src_root, dst_root)
    changed = 0
    total = 0
    for rel in _iter_update_files(src_root):
        if rel.parts[0] in _PROTECTED_NAMES or ".." in rel.parts:
            continue
        src = src_root / rel
        if src.is_symlink():
            continue
        dst = dst_root / rel
        total += 1
        same = dst.is_file() and dst.read_bytes() == src.read_bytes()
        if not same:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            changed += 1
        if rel.name in _UPDATE_EXECUTABLES and len(rel.parts) == 1:
            try:
                os.chmod(dst, 0o755)
            except OSError:
                pass
    # Retired source modules from pre-static-corpus copied installations.
    # Preserve them outside the import path; never touch datasets/checkpoints.
    retired=("data_providers.py","dataset_registry.py","german_commons.py","hf_corpus.py","open_catalog.py","token_shards.py")
    if (src_root/"server_workflows.py").is_file() and (src_root/"nodetorch_runner.py").is_file():
        retired += ("nodetorch_ops.py","server_nodetorch.py","server_graph_runtime.py",
                    "graph_data_jobs.py","graph_posttraining.py","graph_resume.py",
                    "server_graph_artifacts.py","workflow_export.py","torch_export_runtime.py",
                    *("tensornets/extensions/"+x+".py" for x in
                      ("__init__","sdk","runner","server","references","custom_nodes")))
    if (src_root/"corpus_store.py").is_file():
        for name in retired:
            old=dst_root/name
            if old.is_file() and not old.is_symlink() and not (src_root/name).exists():
                if any((dst_root / parent).is_symlink() for parent in Path(name).parents):continue
                backup=dst_root/".tensornets"/"retired_source"/name
                backup.parent.mkdir(parents=True,exist_ok=True)
                if backup.exists() and backup.read_bytes()!=old.read_bytes():
                    suffix=__import__("hashlib").sha256(old.read_bytes()).hexdigest()[:12]
                    backup=backup.with_name(backup.name+"."+suffix)
                if not backup.exists():shutil.copyfile(old,backup)
                old.unlink()
                changed+=1
    return changed, total


def _update_git_checkout(args):
    root = config.ROOT
    branch = getattr(args, "branch", None)
    head = _run_git(["rev-parse", "HEAD"], cwd=root)
    if head.returncode != 0:
        print(f"git rev-parse failed: {head.stderr.strip()}", file=sys.stderr)
        return 1
    old = head.stdout.strip()

    if branch:
        remote = "origin"
        fetch = _run_git(["fetch", "--quiet", remote, branch], cwd=root, timeout=300)
        target_ref = "FETCH_HEAD"
    else:
        upstream = _run_git(["rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"], cwd=root)
        if upstream.returncode == 0 and upstream.stdout.strip():
            target_ref = upstream.stdout.strip()
            remote = target_ref.split("/", 1)[0]
            fetch = _run_git(["fetch", "--quiet", remote], cwd=root, timeout=300)
        else:
            cur = _run_git(["rev-parse", "--abbrev-ref", "HEAD"], cwd=root).stdout.strip() or "main"
            if cur == "HEAD":
                cur = "main"
            target_ref = f"origin/{cur}"
            fetch = _run_git(["fetch", "--quiet", "origin", cur], cwd=root, timeout=300)
    if fetch.returncode != 0:
        print(f"git fetch failed: {(fetch.stderr or fetch.stdout).strip()}", file=sys.stderr)
        return 1
    remote_rev = _run_git(["rev-parse", target_ref], cwd=root)
    remote_sha = remote_rev.stdout.strip() if remote_rev.returncode == 0 else ""

    if getattr(args, "check", False):
        print(f"TensorNets git checkout at {root}")
        print(f"  Current commit : {_short(old)} ({old})")
        print(f"  Remote commit  : {_short(remote_sha)} ({remote_sha or 'unknown'}) [{target_ref}]")
        if remote_sha and remote_sha == old:
            print(f"Already up to date ({_short(old)}).")
        else:
            print(f"Update available: {_short(old)} -> {_short(remote_sha)}")
        return 0

    req = root / "requirements.txt"
    old_req = _file_sha256(req)
    pull = ["pull", "--ff-only"]
    if branch:
        pull += ["origin", branch]
    r = _run_git(pull, cwd=root, timeout=300)
    if r.returncode != 0:
        print(f"git pull --ff-only failed: {(r.stderr or r.stdout).strip()}", file=sys.stderr)
        return r.returncode or 1
    new = _run_git(["rev-parse", "HEAD"], cwd=root).stdout.strip()
    if new == old:
        print(f"Already up to date ({_short(old)}).")
        if not getattr(args, "force", False):
            print(f"  Runtime      : {_refresh_runtime(args)}")
            return 0
    else:
        print(f"Updated TensorNets: {_short(old)} -> {_short(new)}")
    deps = _install_requirements(args, _file_sha256(req) != old_req)
    runtime = _refresh_runtime(args)
    print(f"  Runtime      : {runtime}")
    restart = _restart_after_update(args) if new != old or getattr(args, "force", False) else "not needed"
    print(f"  Dependencies : {deps}")
    print(f"  Service      : {restart}")
    return 0


def _update_copied_install(args):
    import tempfile

    root = config.ROOT
    meta = _read_install_metadata()
    source, branch = _resolve_update_source(args, meta)
    installed = str(meta.get("commit") or "")

    if getattr(args, "check", False):
        remote_sha, err = _remote_branch_sha(source, branch)
        print(f"TensorNets install at {root}")
        print(f"  Source         : {source} (branch {branch})")
        print(f"  Installed commit: {_short(installed)}" + (f" ({installed})" if installed else " (unknown; install metadata missing)"))
        if remote_sha is None:
            print(f"  Remote commit  : unknown ({err})")
            print("Could not determine the remote commit. Run 'tns update' to download and compare the latest files.")
            return 1
        print(f"  Remote commit  : {_short(remote_sha)} ({remote_sha})")
        if installed and installed == remote_sha:
            print(f"Already up to date ({_short(installed)}).")
        else:
            print(f"Update available: {_short(installed)} -> {_short(remote_sha)}")
        return 0

    req = root / "requirements.txt"
    old_req = _file_sha256(req)
    try:
        with tempfile.TemporaryDirectory(prefix="tensornets-update-") as tmpdir:
            src_root, new_commit = _fetch_update_source(source, branch, Path(tmpdir))
            if new_commit and installed and new_commit == installed and not getattr(args, "force", False):
                print(f"Already up to date ({_short(installed)}).")
                print(f"  Runtime      : {_refresh_runtime(args, meta)}")
                return 0
            changed, total = _sync_update_files(src_root, root)
            if (src_root / "tensornets" / "network").is_dir():
                missing = config.missing_network_layout(root)
                if missing:
                    raise RuntimeError(config.network_layout_error(missing, root))
    except Exception as exc:  # noqa: BLE001
        print(f"Update failed: {exc}", file=sys.stderr)
        return 1

    from datetime import datetime, timezone
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    new_meta = dict(meta)
    new_meta.setdefault("mode", "copy")
    new_meta.setdefault("installed_at", now)
    new_meta["source_repo"] = source
    new_meta["branch"] = branch
    if new_commit:
        new_meta["commit"] = new_commit
    new_meta["updated_at"] = now
    try:
        _write_install_metadata(new_meta)
    except OSError as exc:
        print(f"Warning: could not write {INSTALL_METADATA_NAME}: {exc}", file=sys.stderr)

    print(f"Updated TensorNets: {_short(installed)} -> {_short(new_commit) if new_commit else 'latest'}")
    print(f"  Source       : {source} (branch {branch})")
    print(f"  Files updated: {changed} of {total} checked")
    deps = _install_requirements(args, _file_sha256(req) != old_req)
    runtime = _refresh_runtime(args, new_meta)
    print(f"  Runtime      : {runtime}")
    restart = _restart_after_update(args) if changed or (new_commit and new_commit != installed) else "not needed"
    print(f"  Dependencies : {deps}")
    print(f"  Service      : {restart}")
    return 0


def cmd_update(args):
    missing = config.missing_network_layout(config.ROOT)
    if (config.ROOT / "server.py").is_file() and missing and not getattr(args, "force", False):
        print(config.network_layout_error(missing, config.ROOT), file=sys.stderr)
        return 1
    if (config.ROOT / ".git").exists():
        return _update_git_checkout(args)
    return _update_copied_install(args)


def cmd_uninstall(args):
    import shutil
    import subprocess

    bin_dir = Path(getattr(args, "bin_dir", None) or os.environ.get("XDG_BIN_HOME", str(Path.home() / ".local" / "bin")))
    shim = bin_dir / "tns"
    unit = _systemd_unit_path()

    if shim.exists() or shim.is_symlink():
        shim.unlink()
        print(f"Removed CLI shim: {shim}")
    if unit.exists():
        if _systemd_user_available():
            subprocess.run(["systemctl", "--user", "disable", "--now", "tensornets.service"], capture_output=True, check=False)
            subprocess.run(["systemctl", "--user", "daemon-reload"], capture_output=True, check=False)
        unit.unlink()
        print(f"Removed user systemd unit: {unit}")
    if getattr(args, "purge", False):
        prefix = getattr(args, "prefix", None)
        if prefix and Path(prefix).exists():
            shutil.rmtree(prefix)
            print(f"Removed install prefix: {prefix}")
        if config.STATE.exists() and getattr(args, "yes", False):
            shutil.rmtree(config.STATE)
            print(f"Removed state dir: {config.STATE}")
    print("Uninstall complete.")
    return 0


def add_update_arguments(parser):
    parser.add_argument("--source", default=None, help="Update source URL or local path (default: install metadata, else https://github.com/H5N3RG/TensorNets.git)")
    parser.add_argument("--branch", default=None, help="Branch to update from (default: install metadata, else main)")
    parser.add_argument("--check", action="store_true", help="Only check whether a newer commit is available; do not modify files")
    parser.add_argument("--force", action="store_true", help="Re-sync files even if the installed commit already matches")
    parser.add_argument("--no-deps", action="store_true", help="Skip 'pip install -r requirements.txt' even if requirements changed")
    parser.add_argument("--no-restart", action="store_true", help="Do not restart a running TensorNets service after updating")
    parser.set_defaults(func=cmd_update)


def _output_flags(parser):
    parser.add_argument("--light",dest="output_mode",action="store_const",const="light",help="Compact terminal output")
    if "--json" not in parser._option_string_actions:
        parser.add_argument("--json",dest="output_mode",action="store_const",const="json",help="Complete JSON output")


def build_parser():
    ap = argparse.ArgumentParser(prog="tns", description="TensorNets operator and automation CLI.",
        epilog="Quick commands: w (workflow), jobs, models, datasets, runs. Place --json or --light before a command to choose its output mode.")
    _output_flags(ap)
    sub = ap.add_subparsers(dest="command", required=True)
    jobs = sub.add_parser("jobs",help="List the shared job ledger")
    jobs.add_argument("--limit",type=int,default=25)
    jobs.add_argument("--before",type=int,default=None)
    jobs.set_defaults(func=cmd_jobs);_output_flags(jobs)
    cfg = sub.add_parser("config", help="Show or change .tensornets/config.json")
    cfg.set_defaults(func=cmd_show, json=False)
    csub = cfg.add_subparsers(dest="action", required=False)

    gt = csub.add_parser("get", help="Get one dotted key, e.g. training.preset")
    gt.add_argument("key", help="Dotted configuration key")
    gt.add_argument("--json", action="store_true", help="Print as JSON")
    gt.set_defaults(func=cmd_get)

    prs = csub.add_parser("presets", help="List available training presets")
    prs.set_defaults(func=cmd_preset, name=None, list=True)

    show = csub.add_parser("show", help="Show the current configuration")
    show.add_argument("--json", action="store_true", help="Print the full config.json document")
    show.set_defaults(func=cmd_show)

    st = csub.add_parser("set", help="Set one dotted key, e.g. training.model.n_layers 6")
    st.add_argument("items", nargs="*", help="Legacy KEY VALUE or multiple KEY=VALUE pairs")
    st.add_argument("--json",dest="json_patch",default="",help="Atomic JSON training/hardware patch")
    st.add_argument("--preset",default="",help="Apply a named training preset as part of the patch")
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

    # Phase 9: tns lifecycle, hardware, doctor, wizard & management
    for wiz_name in ("init", "wizard"):
        wz = sub.add_parser(wiz_name, help="Run the interactive First-Run Setup Wizard")
        wz.add_argument("--non-interactive", action="store_true", help="Run without interactive prompts")
        wz.add_argument("-y", "--yes", action="store_true", help="Accept recommended defaults")
        wz.add_argument("--role", choices=("coordinator", "worker", "broker"), default=None, help="Instance role")
        wz.add_argument("--name", default=None, help="Instance name")
        wz.add_argument("--preset", default=None, help="Training preset name")
        wz.add_argument("--firewall", choices=list(config.FIREWALL_MODES), default=None, help="Firewall mode")
        wz.add_argument("--max-peers", type=int, default=None, help="Maximum approved peers")
        wz.add_argument("--host", default=None, help="Bind host IPv4")
        wz.add_argument("--port", type=int, default=None, help="Bind port")
        wz.add_argument("--device", default=None, help="Preferred compute device (auto/cpu/cuda/xpu/mps/vulkan)")
        wz.add_argument("--json", action="store_true", help="Print saved summary as JSON")
        wz.set_defaults(func=cmd_init)

    hw_p = sub.add_parser("hardware", help="Run the meticulous hardware & PyTorch backend audit")
    hw_p.add_argument("--prefix", default=None, help="Path for free disk space check")
    hw_p.add_argument("--json", action="store_true", help="Print audit report as JSON")
    hw_p.set_defaults(func=cmd_hardware)

    doc_p = sub.add_parser("doctor", help="Run full hardware, environment, config, and permissions health audit")
    doc_p.add_argument("--json", action="store_true", help="Print doctor report as JSON")
    doc_p.set_defaults(func=cmd_doctor)

    tok_p = sub.add_parser("token", help="Print the instance token (or the broker token with --broker)")
    tok_p.add_argument("--broker", action="store_true", help="Print the broker token instead of the instance token")
    tok_p.add_argument("--path", action="store_true", help="Print the token file path instead of the token")
    tok_p.add_argument("--json", action="store_true", help="Print token and path as JSON")
    tok_p.set_defaults(func=cmd_token)

    st_p = sub.add_parser("start", help="Start TensorNets (systemd user service, daemon, or foreground)")
    st_p.add_argument("--role", choices=("coordinator", "worker", "broker"), default=None, help="Role to start")
    st_p.add_argument("--host", default=None, help="Override bind host")
    st_p.add_argument("--port", type=int, default=None, help="Override bind port")
    st_p.add_argument("--daemon", action="store_true", help="Run in background (default)")
    st_p.add_argument("--foreground", action="store_true", help="Run in foreground")
    st_p.set_defaults(func=cmd_start)

    stp = sub.add_parser("stop", help="Stop the running managed TensorNets service")
    stp.set_defaults(func=cmd_stop)

    rst = sub.add_parser("restart", help="Restart the managed TensorNets service")
    rst.add_argument("--role", choices=("coordinator", "worker", "broker"), default=None, help="Role to start")
    rst.add_argument("--host", default=None, help="Override bind host")
    rst.add_argument("--port", type=int, default=None, help="Override bind port")
    rst.add_argument("--foreground", action="store_true", help="Run in foreground")
    rst.set_defaults(func=cmd_restart)

    sta = sub.add_parser("status", help="Show service running state, PID, role, URL, and live API status")
    sta.add_argument("--json", action="store_true", help="Print status as JSON")
    sta.set_defaults(func=cmd_status)

    lgs = sub.add_parser("logs", help="Show recent run or service logs")
    lgs.add_argument("-n", "--lines", "--limit", type=int, default=50, help="Number of lines/events to display")
    lgs.add_argument("--run-id", "--run", default=None, help="Inspect persisted logs for a specific run_id")
    lgs.add_argument("--source", help="Filter worker/source (substring)")
    lgs.add_argument("--level", choices=["DEBUG","INFO","WARN","ERROR","TRAIN"])
    lgs.add_argument("--category", choices=["system","worker","training","dataset","swarm","transfer","checkpoint","merge"])
    lgs.add_argument("--search", help="Search event text and details")
    lgs.add_argument("--service", action="store_true", help="Show managed background service stdout/stderr log")
    lgs.add_argument("--json", action="store_true", help="Print logs as JSON")
    lgs.set_defaults(func=cmd_logs)

    files_p=sub.add_parser("files",help="Dataset library")
    files_sub=files_p.add_subparsers(dest="action",required=True)
    files_list=files_sub.add_parser("list");_output_flags(files_list);files_list.set_defaults(func=cmd_files)
    fd=files_sub.add_parser("delete");fd.add_argument("ref");fd.add_argument("--force",action="store_true",help="Acknowledge historical run dependencies, never active jobs");fd.set_defaults(func=cmd_files);_output_flags(fd)
    run_p=sub.add_parser("run",help="Saved training runs")
    run_sub=run_p.add_subparsers(dest="action",required=True)
    run_list=run_sub.add_parser("list");_output_flags(run_list);run_list.set_defaults(func=cmd_runs)
    rd=run_sub.add_parser("delete");rd.add_argument("run_id");rd.add_argument("--confirm",action="store_true");rd.add_argument("-y","--yes",action="store_true");rd.set_defaults(func=cmd_runs);_output_flags(rd)

    corpus_p=sub.add_parser("corpus",help="Discover, build and activate prepared corpora")
    corpus_sub=corpus_p.add_subparsers(dest="action",required=True)
    cb=corpus_sub.add_parser("build")
    cb.add_argument("--source",default="",help="Saved source ID")
    cb.add_argument("--direct",action="store_true",help="URL is one supported data file, not a file list")
    cb.add_argument("--manifest-url",default="")
    cb.add_argument("--contains",default="")
    cb.add_argument("--download-hosts",default="",help="Comma-separated additional public origin hosts")
    cb.add_argument("--target-gb",type=float,default=0.064,help="Target stored original-file GB (whole files)")
    cb.add_argument("--download-gb",type=float,default=None,help="Maximum aggregate origin payload GB")
    placement=cb.add_mutually_exclusive_group()
    placement.add_argument("--worker",default=None)
    placement.add_argument("--workers",nargs="+",help="Pin selected registered workers")
    cb.add_argument("--unlimited",action="store_true",help="Acquire the entire file list with no aggregate byte budget")
    cb.set_defaults(func=cmd_corpus);_output_flags(cb)
    ci=corpus_sub.add_parser("inspect",help="Show the file-list contract")
    ci.set_defaults(func=cmd_corpus);_output_flags(ci)
    cs=corpus_sub.add_parser("status")
    cs.add_argument("--id",default="")
    cs.set_defaults(func=cmd_corpus);_output_flags(cs)
    try:
        from agent_tns import add_operator_arguments as prep_arguments
    except ModuleNotFoundError as ex:
        if ex.name!="agent_tns":raise
        prep_arguments=None  # Minimal config-only CLI checkout.
    for act in ("prepare","preparation","prepstop"):
        cp=corpus_sub.add_parser(act,help="Manage explicit dataset preparation recipes")
        if prep_arguments is not None:prep_arguments(cp,"corpus "+act)
        cp.set_defaults(func=cmd_corpus);_output_flags(cp)
    for act in ("activate","resume","cancel"):
        ca=corpus_sub.add_parser(act);ca.add_argument("id")
        if act=="activate":
            ca.add_argument("--budget",type=int,default=None)
            ca.add_argument("--budget-mode",choices=("up_to","exact"),default=None)
            ca.add_argument("--allow-partial",action="store_true")
        ca.set_defaults(func=cmd_corpus);_output_flags(ca)

    try:
        import agent_tns as research_cli
    except ModuleNotFoundError as ex:
        if ex.name!="agent_tns":raise
    else:
        for group in ("sources","web","posttrain","model","workflow","board"):
            group_parser=sub.add_parser(group,help={"sources":"Dataset source library","web":"Public web research","posttrain":"Legacy direct posttraining configuration and jobs","model":"Local model import and LoRA adapters","workflow":"Python projects and observed execution","board":"Optional broker bulletin board"}[group])
            actions=group_parser.add_subparsers(dest="action",required=True)
            for entry in research_cli.list_commands(group):
                action=entry["id"].split(" ",1)[1]
                parser=actions.add_parser(action,help=entry["summary"])
                research_cli.add_operator_arguments(parser,entry["id"])
                _output_flags(parser)
                # The agent parser still requires exact revisions and IDs.
                if (group,action) in (("workflow","run"),("workflow","preflight"),("workflow","save"),("workflow","clone"),("sources","delete"),("model","adapter-delete")):
                    for flag in ("--revision","--workflow","--event","--confirm"):
                        if flag in parser._option_string_actions:parser._option_string_actions[flag].required=False
                    if action in ("delete","adapter-delete"):parser.add_argument("-y","--yes",action="store_true",help="Confirm this exact deletion")
                parser.set_defaults(func=cmd_operator)
            if group=="workflow":
                parser=actions.add_parser("approve",help="Review exact Python source and authorize or decline local execution")
                parser.add_argument("event")
                parser.add_argument("--decline",action="store_true")
                parser.add_argument("--revision",default=None)
                parser.add_argument("-y","--yes",action="store_true")
                parser.set_defaults(func=cmd_workflow_approve)


    # Generate the architecture CLI from the same command registry used by
    # the in-process agent. Only the ordinary CLI permits local file input.
    arch = sub.add_parser("arch", help="Legacy direct-training architecture registry, definitions, and plans (JSON)")
    # The minimal bootstrap/installer CLI can run before the harness module
    # is present. Architecture operations themselves require the full install.
    try:
        import agent_tns
    except ModuleNotFoundError as ex:
        if ex.name!="agent_tns":raise
        def architecture_unavailable(_args):
            raise ValueError("Architecture commands require the complete TensorNets installation")
        arch.set_defaults(func=architecture_unavailable)
    else:
        arch_sub = arch.add_subparsers(dest="action", required=True)
        for command in agent_tns.list_commands():
            if not command["id"].startswith("arch "):
                continue
            action = command["id"].split(" ", 1)[1]
            parser = arch_sub.add_parser(action, aliases=[a.split(" ", 1)[1] for a in command.get("aliases", [])], help=command["summary"], description=command["summary"])
            agent_tns.add_arch_arguments(parser, action, allow_file=True)
            parser.add_argument("--url", default="", help="Coordinator URL (defaults to local instance)")
            _output_flags(parser)
            parser.set_defaults(func=cmd_arch)

    trn = sub.add_parser("train", help="Native worker training services; use workflow for Python projects")
    tsub = trn.add_subparsers(dest="action", required=True)
    for t_act in ("status", "preflight"):
        tp = tsub.add_parser(t_act, help=f"Show training {t_act}")
        tp.add_argument("--url", default="", help="Coordinator URL")
        tp.add_argument("--json", action="store_true", help="Print as JSON")
        tp.set_defaults(func=cmd_train)
    tstart = tsub.add_parser("start", help="Start a legacy direct-training or merge job")
    tstart.add_argument("job_type", choices=("dense", "export", "trunk", "expert", "baseline", "merge"), help="Job type")
    tstart.add_argument("--node", default=None, help="Target worker name")
    tstart.add_argument("--steps", type=int, default=None, help="Optional step override")
    tstart.add_argument("--url", default="", help="Coordinator URL")
    tstart.add_argument("--json", action="store_true", help="Print as JSON")
    tstart.add_argument("--slot",type=int,default=None,help="Expert slot")
    tstart.add_argument("--new-run",action="store_true")
    tstart.add_argument("--resume",nargs="?",const=True,default=False,metavar="run_id")
    tstart.set_defaults(func=cmd_train);_output_flags(tstart)

    pipe = tsub.add_parser("pipeline",help="Run the legacy active architecture training plan")
    pipe.add_argument("--url",default="")
    pipe.add_argument("--steps",type=int,default=None)
    pipe.add_argument("--no-merge",action="store_true")
    pipe.add_argument("--new-run",action="store_true")
    pipe.add_argument("--resume",nargs="?",const=True,default=False,metavar="run_id")
    pipe.set_defaults(func=cmd_train);_output_flags(pipe)
    tstop=tsub.add_parser("stop",help="Cancel queued jobs and stop pipeline dispatch; active jobs finish")
    tstop.add_argument("--node",default="")
    tstop.add_argument("--url",default="")
    tstop.set_defaults(func=cmd_train);_output_flags(tstop)

    upd = sub.add_parser("update", help="Update TensorNets (git checkout or rootless copied install)")
    add_update_arguments(upd)

    uni = sub.add_parser("uninstall", help="Remove ~/.local/bin/tns, user systemd unit, and optionally install/config dirs")
    uni.add_argument("--purge", action="store_true", help="Also delete install prefix and state directory")
    uni.add_argument("--prefix", default=None, help="Install prefix to remove with --purge")
    uni.add_argument("--bin-dir", default=None, help="CLI shim directory")
    uni.add_argument("-y", "--yes", action="store_true", help="Confirm destructive purge without prompt")
    uni.set_defaults(func=cmd_uninstall)

    return ap


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    global_mode=None
    while argv and argv[0] in ("--json","--light"):
        mode=argv.pop(0)[2:]
        if global_mode and global_mode!=mode:
            print("Choose either --json or --light",file=sys.stderr);return 2
        global_mode=mode
    aliases={"w":["workflow"],"models":["model","list"],"datasets":["files","list"],"runs":["run","list"]}
    if argv and argv[0] in aliases:argv=aliases[argv[0]]+argv[1:]
    if len(argv)>1 and argv[0] in ("workflow","model","files","run","sources") and argv[1]=="ls":argv[1]="list"
    # The repair path must not import any optional application modules or build
    # their parsers: the previous updater may have omitted the package tree.
    if argv and argv[0] == "update":
        parser = argparse.ArgumentParser(prog="tns update", description="Update or repair TensorNets")
        add_update_arguments(parser)
        args = parser.parse_args(argv[1:])
    else:
        # Minimal config-only developer fixtures intentionally omit server.py.
        app_root = Path(__file__).resolve().parent
        if (app_root / "server.py").is_file():
            missing = config.missing_network_layout(app_root)
            if missing:
                print(config.network_layout_error(missing), file=sys.stderr)
                return 1
        args = build_parser().parse_args(argv)
    if global_mode:
        args.output_mode=global_mode
        if type(getattr(args,"json",None)) is bool:args.json=global_mode=="json"
    try:
        return args.func(args)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as e:
        if getattr(args,"output_mode",None)=="json":print(json.dumps({"error":str(e)},ensure_ascii=False))
        else:print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
