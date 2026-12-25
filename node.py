"""Compute node:  TN_TOKEN=... python node.py http://<server>:8700 --name hal --slot 2"""
import argparse
import json
import os
import socket
import threading
import time
import urllib.request
from pathlib import Path
import config
import core
import pairing

PROTOCOL = 3


def _device_pref(value):
    try:
        core.parse_device_pref(value)
    except ValueError as ex:
        raise argparse.ArgumentTypeError(str(ex))
    return value.strip().lower()


def _non_negative_int(value):
    val = int(value)
    if val < 0:
        raise argparse.ArgumentTypeError("slot must be >= 0")
    return val


ap = argparse.ArgumentParser()
ap.add_argument("server", nargs="?")
ap.add_argument("--name", default=None)
ap.add_argument("--slot", type=_non_negative_int, default=None, help="Optional initial slot assignment; otherwise select it in the panel")
ap.add_argument("--device", default="auto", type=_device_pref, help="Compute device: auto, cpu, cuda, cuda:<index>, xpu, xpu:<index> or mps (default: auto)")
ap.add_argument("--precision", default=None, type=str, choices=list(core.PRECISIONS), help="Training precision override: auto, fp32, bf16 or fp16 (default: job or local hardware.precision)")
ap.add_argument("--once", action="store_true", help="Poll once (diagnostics)")
ap.add_argument("--local-worker", action="store_true", help=argparse.SUPPRESS)
ap.add_argument("--stop-file", help=argparse.SUPPRESS)
ap.add_argument("--listen", nargs="?", const="", default=None, metavar="IP:PORT", help="One-time pairing window (default LAN IP:8700)")
ap.add_argument("--pair-timeout", type=int, default=300)
ap.add_argument("--allow-coordinator", help="Optionally allow pairing only from this coordinator IP")
ap.add_argument("--re-pair", action="store_true", help="Explicitly replace existing pairing")
a = ap.parse_args()
try:
    dev = core.device(a.device)
except ValueError as ex:
    ap.error(str(ex))
caps = core.collect_capabilities(a.device)
caps["protocol"] = PROTOCOL


def local_precision():
    if a.precision:
        return a.precision
    try:
        return config.load()["hardware"].get("precision", "auto")
    except Exception:
        return "auto"
if not a.name:
    stored = pairing.load_worker() if a.server is None else None
    a.name = (stored or {}).get("name") or socket.gethostname()
if a.server and a.listen is not None:
    ap.error("Specify either a server URL or --listen, not both")
if a.re_pair and a.listen is None:
    ap.error("--re-pair requires --listen")
if a.listen is not None:
    if not 1 <= a.pair_timeout <= 900:
        ap.error("Pairing timeout must be 1–900 seconds")
    try:
        paired = pairing.listen(a.listen or f"{config.lan_ip()}:8700", a.name, dev, a.pair_timeout, a.allow_coordinator, a.re_pair)
    except (OSError, ValueError, TimeoutError) as ex:
        ap.error(str(ex))
    a.server = paired["server"]
    os.environ["TN_TOKEN"] = paired["token"]
elif a.server is None:
    paired = pairing.load_worker()
    if not paired:
        ap.error("Specify a server URL or pair using --listen")
    a.server = paired["server"]
    os.environ["TN_TOKEN"] = paired["token"]
a.server = a.server.rstrip("/")
if not os.environ.get("TN_TOKEN"):
    ap.error("Set TN_TOKEN using the token printed during setup")


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())


def call(path, body=None):
    if isinstance(body, dict):
        body = json.dumps(body).encode()
    r = urllib.request.Request(a.server + path, data=body, headers={"X-Token": os.environ["TN_TOKEN"]})
    with opener.open(r, timeout=60) as res:
        return res.read()


def run(job):
    t = job["type"]
    slot = job.get("slot")
    label = f"expert{slot}" if t == "expert" else t
    training = config.validate_training(job["training"]) if job.get("training") else config.default_training()
    run_id = job.get("run_id")
    expected_hash = job.get("arch_hash")
    if expected_hash and expected_hash != config.arch_hash(training):
        raise ValueError(f"Job arch_hash mismatch: job declared {expected_hash[:12]}, spec hashed to {config.arch_hash(training)[:12]}")

    artifacts = job.get("artifacts") or {}
    corpus_path = artifacts.get("corpus") or "/api/corpus"
    trunk_path = artifacts.get("trunk") or "/api/trunk"
    upload_path = artifacts.get("upload") or f"/api/upload?name={label}"

    mcfg = training["model"]
    ctx_len = mcfg["ctx_len"]
    n_experts = len(training["experts"])
    hp = training["hyperparameters"]
    seed = hp["seed"]
    precision = a.precision or job.get("precision") or local_precision()
    resolved, note = core.resolve_precision(precision, dev)
    print(f"{label}: device {dev} ({caps['backend']}), precision {resolved}" + (f" ({note})" if note else ""), flush=True)
    grad_clip = hp["grad_clip"]
    weight_decay = hp["weight_decay"]
    tv_split = hp["train_val_split"]

    shard = job.get("shard")
    shard_count = shard["count"] if isinstance(shard, dict) and shard.get("count") else n_experts
    sh = core.split(call(corpus_path), n=shard_count, train_val_split=tv_split, ctx_len=ctx_len)
    all_train = b"".join(x for x, _ in sh)

    def report(s, n, l):
        print(f"TRAIN {label} · Step {s}/{n} · Loss {l:.5f}", flush=True)
        return call("/api/progress", {"name": a.name, "job": label, "step": s, "total": n, "loss": l})

    if t == "trunk":
        core.seed_all(seed)
        m = core.Trunk(training).to(dev)
        core.train(
            m.parameters(), lambda x: core.logits(m, x), all_train, job["steps"], dev, report,
            lr=hp["lr"]["trunk"], size=hp["batch_size"]["trunk"], ctx_len=ctx_len,
            grad_clip=grad_clip, weight_decay=weight_decay, seed=seed, precision=resolved,
        )
    elif t == "expert":
        trunk_raw = call(trunk_path)
        trunk = core.unpack(core.Trunk(training), trunk_raw, expected_training=training, label="trunk.pt").to(dev).eval().requires_grad_(False)
        shard_index = shard["index"] if isinstance(shard, dict) and shard.get("index") is not None else slot
        core.seed_all(seed + slot + 1)
        m = core.expert(slot, training).to(dev)
        core.train(
            m.parameters(), lambda x: core.logits(trunk, x, [m]), sh[shard_index][0], job["steps"], dev, report,
            lr=hp["lr"]["expert"], size=hp["batch_size"]["expert"], ctx_len=ctx_len,
            grad_clip=grad_clip, weight_decay=weight_decay, seed=seed + slot + 1, precision=resolved,
        )
    else:
        core.seed_all(seed)
        m = core.baseline_model(training).to(dev)
        tr_m, exps, rtr = core.baseline_parts(m, n_experts)
        core.train(
            m.parameters(), lambda x: core.logits(tr_m, x, exps, rtr), all_train, job["steps"], dev, report,
            lr=hp["lr"]["baseline"], size=hp["batch_size"]["baseline"], ctx_len=ctx_len,
            grad_clip=grad_clip, weight_decay=weight_decay, seed=seed, precision=resolved,
        )
    payload = core.pack(m, kind=t, slot=slot if t == "expert" else None, run_id=run_id, training=training)
    call(upload_path, payload)


print(f"{a.name} running on {dev} · {caps['backend']} · {caps['device_name']}", flush=True)
last_assignment = None
pending_done = None


def heartbeat(stop):
    while not stop.wait(5):
        try:
            call("/api/heartbeat", {"name": a.name, "device": dev, "capabilities": caps})
        except Exception:
            pass  # training/progress can recover a temporary connection loss


while True:
    try:
        if pending_done is not None:
            call("/api/job-done", pending_done)
            pending_done = None
        if a.stop_file and Path(a.stop_file).exists():
            break
        data = json.loads(call("/api/poll", {"name": a.name, "slot": a.slot, "device": dev, "protocol": PROTOCOL, "local_worker": a.local_worker, "capabilities": caps}))
        assignment = data.get("assignment")
        if assignment != last_assignment:
            print("Panel assignment:", assignment, flush=True)
            last_assignment = assignment
        if data["job"]:
            pending_done = {"name": a.name}
            stop = threading.Event()
            thread = threading.Thread(target=heartbeat, args=(stop,), daemon=True)
            thread.start()
            try:
                run(data["job"])
            except Exception as ex:
                pending_done["error"] = str(ex)
                print("Training failed:", ex, flush=True)
            finally:
                stop.set()
            call("/api/job-done", pending_done)
            pending_done = None
    except Exception as ex:
        print("Error:", ex, flush=True)
        if a.once:
            raise
    if a.once or (pending_done is None and a.stop_file and Path(a.stop_file).exists()):
        break
    time.sleep(3)
