"""Koordinator und Control Panel:  python server.py --host <Tailscale-IP>"""
import argparse, json, os, random, secrets, threading, time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse, parse_qs
import torch, torch.nn as nn, core

ROOT = Path(__file__).parent; RUN = ROOT/"run"; RUN.mkdir(exist_ok=True)
TOKEN = os.environ.get("TN_TOKEN") or secrets.token_urlsafe(12)
STEPS = {"trunk": 2000, "expert": 600}
lock = threading.Lock()
nodes, jobs, curves, result = {}, {}, {}, {"status": "Noch nicht zusammengesteckt."}

def shards(): return core.split((ROOT/"corpus.txt").read_bytes())

def merge():
    try:
        result.clear(); result["status"] = "Prüfe Experten …"
        sh = shards(); trunk = core.unpack(core.Trunk(), (RUN/"trunk.pt").read_bytes()).eval()
        trunk.requires_grad_(False)
        good, gate = [], []
        for i in range(3):
            f = RUN/f"expert{i}.pt"
            if not f.exists(): continue
            e = core.unpack(core.expert(i), f.read_bytes()).eval().requires_grad_(False)
            a = core.evaluate(lambda x: core.logits(trunk, x), sh[i][1], "cpu")
            b = core.evaluate(lambda x: core.logits(trunk, x, [e]), sh[i][1], "cpu")
            gate.append({"slot": i, "ohne": a, "mit": b, "ok": b < a})
            if b < a: good.append(e)
        result["gate"] = gate
        val = b"".join(v for _, v in sh); tr = b"".join(t for t, _ in sh)
        router = None
        if len(good) > 1:
            result["status"] = "Trainiere Router …"
            router = nn.Linear(core.D, len(good))
            core.train(router.parameters(), lambda x: core.logits(trunk, x, good, router), tr, 200, "cpu",
                       lambda s, n, l: curve("router", s, l), lr=3e-3, size=8)
        result["stamm"] = core.evaluate(lambda x: core.logits(trunk, x), val, "cpu")
        result["merged"] = core.evaluate(lambda x: core.logits(trunk, x, good, router), val, "cpu")
        base = RUN/"baseline.pt"
        if base.exists():
            m = core.unpack(nn.ModuleList([core.Trunk(), *map(core.expert, range(3)), nn.Linear(core.D, 3)]), base.read_bytes()).eval()
            result["baseline"] = core.evaluate(lambda x: core.logits(m[0], x, m[1:4], m[4]), val, "cpu")
        result["status"] = f"Fertig: {len(good)} Experten übernommen."
    except Exception as ex:
        result["status"] = f"Fehler: {ex}"

def curve(name, step, loss):
    with lock:
        c = curves.setdefault(name, [])
        if c and step <= c[-1][0]: c.clear()
        c.append([step, round(loss, 4)])

class H(BaseHTTPRequestHandler):
    def log_message(s, *a): pass
    def send(s, body, kind="application/json", code=200):
        if kind == "application/json": body = json.dumps(body).encode()
        s.send_response(code); s.send_header("Content-Type", kind)
        s.send_header("Content-Length", str(len(body))); s.end_headers(); s.wfile.write(body)
    def do_GET(s): s.handle_any()
    def do_POST(s): s.handle_any()
    def handle_any(s):
        u = urlparse(s.path); q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if u.path == "/": return s.send((ROOT/"ui.html").read_bytes(), "text/html; charset=utf-8")
        if not secrets.compare_digest(s.headers.get("X-Token", "").encode(), TOKEN.encode()):
            return s.send({"error": "Token falsch"}, code=403)
        size = int(s.headers.get("Content-Length", 0))
        if size > 50_000_000: return s.send({"error": "zu gross"}, code=413)
        raw = s.rfile.read(size)
        try:
            if u.path == "/api/state":
                with lock:
                    return s.send({"nodes": {n: {**v, "online": time.time()-v["seen"] < 15} for n, v in nodes.items()},
                        "curves": curves, "result": result, "queued": jobs,
                        "files": [f.stem for f in RUN.glob("*.pt")]})
            if u.path == "/api/poll":
                d = json.loads(raw)
                with lock:
                    nodes[d["name"]] = {"slot": d["slot"], "device": d["device"], "seen": time.time()}
                    return s.send({"job": jobs.pop(d["name"], None)})
            if u.path == "/api/progress":
                d = json.loads(raw); curve(d["job"], d["step"], d["loss"])
                with lock:
                    if d["name"] in nodes: nodes[d["name"]]["seen"] = time.time()
                return s.send({})
            if u.path == "/api/start":
                d = json.loads(raw)
                if d["type"] == "merge":
                    if not (RUN/"trunk.pt").exists(): return s.send({"error": "Erst den Stamm trainieren"}, code=409)
                    threading.Thread(target=merge, daemon=True).start(); return s.send({})
                if d["type"] == "expert" and not (RUN/"trunk.pt").exists():
                    return s.send({"error": "Erst den Stamm trainieren"}, code=409)
                with lock:
                    slot = nodes[d["node"]]["slot"]
                    steps = {**STEPS, "baseline": STEPS["trunk"] + 3*STEPS["expert"]}[d["type"]]
                    jobs[d["node"]] = {"type": d["type"], "slot": slot, "steps": int(d.get("steps") or steps)}
                return s.send({})
            if u.path == "/api/corpus": return s.send((ROOT/"corpus.txt").read_bytes(), "application/octet-stream")
            if u.path == "/api/trunk": return s.send((RUN/"trunk.pt").read_bytes(), "application/octet-stream")
            if u.path == "/api/upload" and q.get("name") in {"trunk", "expert0", "expert1", "expert2", "baseline"}:
                (RUN/f"{q['name']}.pt").write_bytes(raw); return s.send({})
            s.send({"error": "unbekannt"}, code=404)
        except Exception as ex:
            s.send({"error": str(ex)}, code=500)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--port", type=int, default=8700)
    a = ap.parse_args()
    assert (ROOT/"corpus.txt").stat().st_size > 20_000, "corpus.txt fehlt oder ist zu klein"
    print(f"Panel:  http://{a.host}:{a.port}\nToken:  {TOKEN}")
    ThreadingHTTPServer((a.host, a.port), H).serve_forever()
