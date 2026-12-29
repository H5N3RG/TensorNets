#!/usr/bin/env python3
"""Provider-agnostic Model Context Protocol (MCP) stdio server for TensorNets.

Implements JSON-RPC 2.0 over stdio using Python's standard library only (zero
external MCP SDK dependencies). Supports both Content-Length framing and
newline-delimited JSON-RPC, replying in the same framing used by the client.

Usage:
  python mcp_server.py --coordinator http://127.0.0.1:8700 [--token ...] [--broker ...]

Environment fallbacks:
  TN_COORDINATOR_URL, TN_TOKEN, TN_BROKER_URL, TN_BROKER_TOKEN
  (or local .tensornets/config.json, .tensornets/token, .tensornets/broker_token)
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "tensornets-mcp", "version": "1.0.0"}


def _read_secret_file(path):
    try:
        if path.is_file():
            return path.read_text(encoding="utf-8").strip()
    except OSError:
        pass
    return ""


def _default_coordinator_url():
    env_url = os.environ.get("TN_COORDINATOR_URL", "").strip()
    if env_url:
        return env_url.rstrip("/")
    cfg_path = ROOT / ".tensornets" / "config.json"
    if cfg_path.is_file():
        try:
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
            net = raw.get("network") if isinstance(raw, dict) else None
            if isinstance(net, dict):
                port = int(net.get("port", 8700))
                host = str(net.get("bind_host", "127.0.0.1") or "127.0.0.1").strip()
                if host in ("0.0.0.0", ""):
                    host = "127.0.0.1"
                return f"http://{host}:{port}"
        except Exception:
            pass
    return "http://127.0.0.1:8700"


def _default_token():
    return (
        os.environ.get("TN_TOKEN", "").strip()
        or _read_secret_file(ROOT / ".tensornets" / "token")
    )


def _default_broker_token():
    return (
        os.environ.get("TN_BROKER_TOKEN", "").strip()
        or _read_secret_file(ROOT / ".tensornets" / "broker_token")
    )


def _http_json(method, url, *, payload=None, headers=None, timeout=60):
    hdrs = dict(headers or {})
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", "replace")
            return resp.status, (json.loads(raw) if raw.strip() else {})
    except urllib.error.HTTPError as ex:
        raw = ex.read().decode("utf-8", "replace")
        try:
            parsed = json.loads(raw) if raw.strip() else {}
        except Exception:
            parsed = {"error": raw or f"HTTP {ex.code}"}
        return ex.code, parsed
    except urllib.error.URLError as ex:
        raise RuntimeError(f"Connection failed ({url}): {ex.reason}") from ex


TOOLS = [
    {
        "name": "tensornets_status",
        "description": "Get live TensorNets Coordinator status including active run, workers, hardware capabilities, roles, jobs, and available model variants.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "tensornets_list_presets",
        "description": "List all built-in and custom TensorNets training presets with architecture summaries and parameter counts.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "tensornets_get_config",
        "description": "Read the active TensorNets Coordinator configuration (network, roles, hardware, training, and arch_hash).",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "tensornets_set_config",
        "description": "Update TensorNets training, hardware, or role configuration via the Coordinator's validated HTTP APIs.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "training": {
                    "type": "object",
                    "description": "Partial or full training configuration object to apply via PUT /api/training.",
                },
                "hardware": {
                    "type": "object",
                    "description": "Hardware settings (device, precision, merge_device) to apply via POST /api/hardware.",
                },
                "key": {
                    "type": "string",
                    "description": "Optional single dotted key (e.g. 'training.model.n_layers' or 'hardware.precision').",
                },
                "value": {
                    "description": "Value for the dotted key when 'key' is specified.",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "tensornets_apply_preset",
        "description": "Apply a named TensorNets training preset (e.g. default, laptop-cpu, desktop-gpu, datacenter-h200, modern-tiny, modern-200m).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "preset": {
                    "type": "string",
                    "description": "Preset name to apply.",
                },
            },
            "required": ["preset"],
            "additionalProperties": False,
        },
    },
    {
        "name": "tensornets_estimate_params",
        "description": "Compute exact parameter counts and FP16/FP32 VRAM estimates for a preset, custom training spec, or the active Coordinator config.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "preset": {
                    "type": "string",
                    "description": "Optional preset name to estimate (defaults to active Coordinator training config).",
                },
                "training": {
                    "type": "object",
                    "description": "Optional training config overrides to merge before estimating.",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "tensornets_start_job",
        "description": "Start a TensorNets training or merge job (trunk, experts, baseline, merge) on the Coordinator.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job": {
                    "type": "string",
                    "enum": ["trunk", "experts", "baseline", "merge"],
                    "description": "Job type to start.",
                },
                "steps": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Optional step count override.",
                },
                "slot": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Optional expert slot index.",
                },
            },
            "required": ["job"],
            "additionalProperties": False,
        },
    },
    {
        "name": "tensornets_generate",
        "description": "Generate text from a trained TensorNets model using the OpenAI-compatible /v1/completions or /v1/chat/completions endpoint.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "model": {
                    "type": "string",
                    "description": "Model ID (e.g. 'tensornets:merged', 'merged', '<run_id>:trunk', or 'default').",
                },
                "prompt": {
                    "type": "string",
                    "description": "Prompt text for /v1/completions.",
                },
                "messages": {
                    "type": "array",
                    "description": "Chat messages ([{role, content}, ...]) for /v1/chat/completions.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "role": {"type": "string"},
                            "content": {"type": "string"},
                        },
                        "required": ["role", "content"],
                    },
                },
                "max_tokens": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 2048,
                    "default": 64,
                },
                "temperature": {
                    "type": "number",
                    "minimum": 0,
                    "maximum": 2,
                    "default": 0.8,
                },
                "top_k": {
                    "type": "integer",
                    "minimum": 0,
                    "default": 40,
                },
                "seed": {
                    "type": "integer",
                    "minimum": 0,
                    "default": 42,
                },
                "top_p": {"type":"number","minimum":0.000001,"maximum":1,"default":1},
                "min_p": {"type":"number","minimum":0,"maximum":1,"default":0},
                "repetition_penalty": {"type":"number","minimum":1,"maximum":2,"default":1},
                "frequency_penalty": {"type":"number","minimum":-2,"maximum":2,"default":0},
                "presence_penalty": {"type":"number","minimum":-2,"maximum":2,"default":0},
                "stop": {
                    "description": "Optional stop sequence string or list of stop strings.",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "tensornets_federation_status",
        "description": "Inspect TensorNets Federation status: Broker role state, outbound Coordinator->Broker connection, registered networks, runs, and leases.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "tensornets_discover_inference",
        "description": "Discover online federated inference models and their direct /v1 base URLs from the configured Broker or Coordinator.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
]


class TensorNetsMCPServer:
    """Declarative JSON-RPC 2.0 MCP bridge over validated TensorNets HTTP APIs."""

    def __init__(self, *, coordinator_url, token="", broker_url="", broker_token="", http_fn=None):
        self.coordinator_url = coordinator_url.rstrip("/")
        self.token = token
        self.broker_url = broker_url.rstrip("/") if broker_url else ""
        self.broker_token = broker_token
        self._http = http_fn or _http_json

    def _coord_call(self, method, path, payload=None, *, bearer=False):
        headers = {}
        if self.token:
            if bearer:
                headers["Authorization"] = f"Bearer {self.token}"
            else:
                headers["X-Token"] = self.token
        code, data = self._http(method, f"{self.coordinator_url}{path}", payload=payload, headers=headers)
        if code >= 400:
            if isinstance(data, dict):
                err = data.get("error")
                if isinstance(err, dict):
                    msg = err.get("message", f"HTTP {code}")
                else:
                    msg = err or f"HTTP {code}"
            else:
                msg = f"HTTP {code}"
            raise RuntimeError(f"Coordinator {method} {path} failed ({code}): {msg}")
        return data

    def _broker_call(self, method, path, payload=None):
        if not self.broker_url:
            raise RuntimeError("Broker URL is not configured")
        headers = {}
        if self.broker_token:
            headers["X-Broker-Token"] = self.broker_token
        code, data = self._http(method, f"{self.broker_url}{path}", payload=payload, headers=headers)
        if code >= 400:
            msg = data.get("error", f"HTTP {code}") if isinstance(data, dict) else f"HTTP {code}"
            raise RuntimeError(f"Broker {method} {path} failed ({code}): {msg}")
        return data

    def call_tool(self, name, args):
        if args is None:
            args = {}
        if not isinstance(args, dict):
            raise ValueError("Tool arguments must be a JSON object")

        if name == "tensornets_status":
            return self._coord_call("GET", "/api/state")

        if name == "tensornets_list_presets":
            return self._coord_call("GET", "/api/presets")

        if name == "tensornets_get_config":
            cfg = self._coord_call("GET", "/api/config")
            training = self._coord_call("GET", "/api/training")
            return {"config": cfg, "training": training}

        if name == "tensornets_set_config":
            results = {}
            if "key" in args:
                import config as tn_config
                key = tn_config.canonical_key(str(args["key"]))
                val = args.get("value")
                if key.startswith("training."):
                    cur = self._coord_call("GET", "/api/training")["training"]
                    temp_cfg = {"training": cur}
                    parsed = tn_config.parse_cli_value(key, val) if isinstance(val, str) else val
                    tn_config._set_path(temp_cfg, key, parsed)
                    results["training"] = self._coord_call("PUT", "/api/training", temp_cfg["training"])
                elif key.startswith("hardware."):
                    field = key.split(".", 1)[1]
                    results["hardware"] = self._coord_call("POST", "/api/hardware", {field: val})
                else:
                    raise ValueError(f"Unsupported key for MCP set_config: {key}. Use training.* or hardware.*.")
            if "training" in args and args["training"] is not None:
                results["training"] = self._coord_call("PUT", "/api/training", args["training"])
            if "hardware" in args and args["hardware"] is not None:
                results["hardware"] = self._coord_call("POST", "/api/hardware", args["hardware"])
            if not results:
                raise ValueError("Provide at least one of 'training', 'hardware', or 'key'+'value'.")
            return results

        if name == "tensornets_apply_preset":
            preset = str(args.get("preset", "")).strip()
            if not preset:
                raise ValueError("'preset' is required")
            return self._coord_call("POST", "/api/presets/apply", {"preset": preset})

        if name == "tensornets_estimate_params":
            import config as tn_config
            import core as tn_core
            preset = args.get("preset")
            overrides = args.get("training")
            if preset:
                t = tn_config.resolve_training(preset=preset, api_overrides=overrides)
                label = str(preset)
            else:
                try:
                    active = self._coord_call("GET", "/api/training")["training"]
                except Exception:
                    active = tn_config.load()["training"]
                t = tn_config.resolve_training(base=active, api_overrides=overrides)
                label = t.get("preset", "active")
            counts = tn_core.count_parameters(t)
            return {
                "preset": label,
                "architecture": tn_config.arch_summary(t),
                "arch_hash": tn_config.arch_hash(t),
                **counts,
            }

        if name == "tensornets_start_job":
            job = str(args.get("job", "")).strip()
            if not job:
                raise ValueError("'job' is required")
            payload = {"job": job}
            if args.get("steps") is not None:
                payload["steps"] = int(args["steps"])
            if args.get("slot") is not None:
                payload["slot"] = int(args["slot"])
            return self._coord_call("POST", "/api/start", payload)

        if name == "tensornets_generate":
            payload = {
                "model": args.get("model") or "default",
                "max_tokens": int(args.get("max_tokens", 64)),
                "temperature": float(args.get("temperature", 0.8)),
                "top_k": int(args.get("top_k", 40)),
                "seed": int(args.get("seed", 42)),
            }
            for name in ("top_p","min_p","repetition_penalty","frequency_penalty","presence_penalty"):
                if name in args:
                    payload[name] = args[name]
            if args.get("stop") is not None:
                payload["stop"] = args["stop"]
            if args.get("messages") is not None:
                payload["messages"] = args["messages"]
                return self._coord_call("POST", "/v1/chat/completions", payload, bearer=True)
            if args.get("prompt") is not None:
                payload["prompt"] = args["prompt"]
                return self._coord_call("POST", "/v1/completions", payload, bearer=True)
            raise ValueError("Provide either 'prompt' or 'messages'.")

        if name == "tensornets_federation_status":
            return self._coord_call("GET", "/api/federation/status")

        if name == "tensornets_discover_inference":
            if self.broker_url:
                return self._broker_call("GET", "/api/broker/v1/inference/models")
            return self._coord_call("GET", "/api/federation/inference/models")

        raise KeyError(f"Unknown tool: {name}")

    def handle_message(self, msg):
        if not isinstance(msg, dict):
            return {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Invalid Request"},
            }
        req_id = msg.get("id")
        method = msg.get("method")
        params = msg.get("params") or {}

        # JSON-RPC notifications have no "id" and must not receive a response.
        if "id" not in msg:
            return None

        if method == "initialize":
            client_proto = params.get("protocolVersion") if isinstance(params, dict) else None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": client_proto or PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": SERVER_INFO,
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}

        if method == "tools/call":
            if not isinstance(params, dict) or not params.get("name"):
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "tools/call requires 'name'"},
                }
            tool_name = str(params["name"])
            tool_args = params.get("arguments") or {}
            try:
                result = self.call_tool(tool_name, tool_args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(result, indent=2, ensure_ascii=False)}],
                        "isError": False,
                    },
                }
            except KeyError as ex:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": str(ex)},
                }
            except Exception as ex:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps({"error": str(ex)}, ensure_ascii=False)}],
                        "isError": True,
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }


def _read_framed_message(stream):
    """Read one JSON-RPC message from a binary stream.

    Returns (message_dict, framing) where framing is 'content-length' or 'ndjson',
    or (None, None) on EOF.
    """
    while True:
        line = stream.readline()
        if not line:
            return None, None
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(b"{") or stripped.startswith(b"["):
            return json.loads(stripped.decode("utf-8")), "ndjson"
        # Header block (Content-Length framing)
        headers = {}
        first = line.decode("ascii", "replace").strip()
        if ":" in first:
            k, v = first.split(":", 1)
            headers[k.strip().lower()] = v.strip()
        while True:
            hline = stream.readline()
            if not hline:
                return None, None
            hstr = hline.decode("ascii", "replace").strip()
            if not hstr:
                break
            if ":" in hstr:
                k, v = hstr.split(":", 1)
                headers[k.strip().lower()] = v.strip()
        length = int(headers.get("content-length", "0"))
        if length <= 0:
            raise ValueError("Missing or invalid Content-Length header")
        body = stream.read(length)
        if len(body) < length:
            return None, None
        return json.loads(body.decode("utf-8")), "content-length"


def _write_framed_message(stream, payload, framing):
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    if framing == "content-length":
        header = f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii")
        stream.write(header + raw)
    else:
        stream.write(raw + b"\n")
    stream.flush()


def serve_stdio(server, in_stream=None, out_stream=None):
    inp = in_stream or sys.stdin.buffer
    out = out_stream or sys.stdout.buffer
    while True:
        try:
            msg, framing = _read_framed_message(inp)
        except Exception as ex:
            _write_framed_message(
                out,
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {ex}"},
                },
                "ndjson",
            )
            continue
        if msg is None:
            break
        resp = server.handle_message(msg)
        if resp is not None:
            _write_framed_message(out, resp, framing)


def build_parser():
    ap = argparse.ArgumentParser(description="TensorNets MCP stdio server (JSON-RPC 2.0)")
    ap.add_argument("--coordinator", default=None, help="Coordinator base URL (default: TN_COORDINATOR_URL or local config)")
    ap.add_argument("--token", default=None, help="Coordinator API token (default: TN_TOKEN or .tensornets/token)")
    ap.add_argument("--broker", default=None, help="Optional Broker base URL (default: TN_BROKER_URL)")
    ap.add_argument("--broker-token", default=None, help="Optional Broker token (default: TN_BROKER_TOKEN or .tensornets/broker_token)")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    coord_url = (args.coordinator or _default_coordinator_url()).rstrip("/")
    tok = args.token if args.token is not None else _default_token()
    brk_url = (args.broker if args.broker is not None else os.environ.get("TN_BROKER_URL", "")).strip()
    brk_tok = args.broker_token if args.broker_token is not None else _default_broker_token()
    server = TensorNetsMCPServer(
        coordinator_url=coord_url,
        token=tok,
        broker_url=brk_url,
        broker_token=brk_tok,
    )
    serve_stdio(server)
    return 0


if __name__ == "__main__":
    sys.exit(main())
