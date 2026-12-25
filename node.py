"""Compute node:  TN_TOKEN=... python node.py http://<server>:8700 --name hal --slot 2"""
import argparse, json, os, socket, threading, time, urllib.request, torch.nn as nn, core, config, pairing
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("server", nargs="?"); ap.add_argument("--name", default=None)
ap.add_argument("--slot", type=int, choices=[0, 1, 2], default=None, help="Optional initial slot assignment; otherwise select it in the panel")
ap.add_argument("--device", default="auto", choices=["auto", "cpu"])
ap.add_argument("--once", action="store_true", help="Poll once (diagnostics)")
ap.add_argument("--local-worker", action="store_true", help=argparse.SUPPRESS)
ap.add_argument("--stop-file", help=argparse.SUPPRESS)
ap.add_argument("--listen", nargs="?", const="", default=None, metavar="IP:PORT",help="One-time pairing window (default LAN IP:8700)")
ap.add_argument("--pair-timeout", type=int, default=300)
ap.add_argument("--allow-coordinator", help="Optionally allow pairing only from this coordinator IP")
ap.add_argument("--re-pair", action="store_true", help="Explicitly replace existing pairing")
a = ap.parse_args(); dev = core.device(a.device)
if not a.name:
    stored=pairing.load_worker() if a.server is None else None
    a.name=(stored or {}).get("name") or socket.gethostname()
if a.server and a.listen is not None: ap.error("Specify either a server URL or --listen, not both")
if a.re_pair and a.listen is None: ap.error("--re-pair requires --listen")
if a.listen is not None:
    if not 1<=a.pair_timeout<=900: ap.error("Pairing timeout must be 1–900 seconds")
    try: paired=pairing.listen(a.listen or f"{config.lan_ip()}:8700",a.name,dev,a.pair_timeout,a.allow_coordinator,a.re_pair)
    except (OSError,ValueError,TimeoutError) as ex: ap.error(str(ex))
    a.server=paired["server"];os.environ["TN_TOKEN"]=paired["token"]
elif a.server is None:
    paired=pairing.load_worker()
    if not paired: ap.error("Specify a server URL or pair using --listen")
    a.server=paired["server"];os.environ["TN_TOKEN"]=paired["token"]
a.server = a.server.rstrip("/")
if not os.environ.get("TN_TOKEN"): ap.error("Set TN_TOKEN using the token printed during setup")

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs): return None
opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())

def call(path, body=None):
    if isinstance(body, dict): body = json.dumps(body).encode()
    r = urllib.request.Request(a.server + path, data=body, headers={"X-Token": os.environ["TN_TOKEN"]})
    with opener.open(r, timeout=60) as res: return res.read()

def run(job):
    t, slot = job["type"], job["slot"]
    label = f"expert{slot}" if t == "expert" else t
    sh = core.split(call("/api/corpus")); all_train = b"".join(x for x, _ in sh)
    def report(s,n,l):
        print(f"TRAIN {label} · Step {s}/{n} · Loss {l:.5f}",flush=True)
        return call("/api/progress", {"name":a.name,"job":label,"step":s,"total":n,"loss":l})
    if t == "trunk":
        m = core.Trunk().to(dev)
        core.train(m.parameters(), lambda x: core.logits(m, x), all_train, job["steps"], dev, report)
    elif t == "expert":
        trunk = core.unpack(core.Trunk(), call("/api/trunk")).to(dev).eval().requires_grad_(False)
        m = core.expert(slot).to(dev)
        core.train(m.parameters(), lambda x: core.logits(trunk, x, [m]), sh[slot][0], job["steps"], dev, report, lr=1e-3)
    else:
        m = nn.ModuleList([core.Trunk(), *map(core.expert, range(3)), nn.Linear(core.D, 3)]).to(dev)
        core.train(m.parameters(), lambda x: core.logits(m[0], x, m[1:4], m[4]), all_train, job["steps"], dev, report)
    call(f"/api/upload?name={label}", core.pack(m))

print(f"{a.name} running on {dev}", flush=True)
last_assignment = None
pending_done = None

def heartbeat(stop):
    while not stop.wait(5):
        try: call("/api/heartbeat", {"name":a.name})
        except Exception: pass  # training/progress can recover a temporary connection loss

while True:
    try:
        if pending_done is not None:
            call("/api/job-done", pending_done); pending_done = None
        if a.stop_file and Path(a.stop_file).exists(): break
        data = json.loads(call("/api/poll", {"name": a.name, "slot": a.slot, "device": dev, "protocol": 2, "local_worker":a.local_worker}))
        assignment = data.get("assignment")
        if assignment != last_assignment:
            print("Panel assignment:", assignment, flush=True); last_assignment=assignment
        if data["job"]:
            pending_done={"name":a.name}
            stop=threading.Event(); thread=threading.Thread(target=heartbeat,args=(stop,),daemon=True);thread.start()
            try: run(data["job"])
            except Exception as ex:
                pending_done["error"]=str(ex); print("Training failed:",ex,flush=True)
            finally: stop.set()
            call("/api/job-done",pending_done);pending_done=None
    except Exception as ex:
        print("Error:", ex, flush=True)
        if a.once: raise
    if a.once or (pending_done is None and a.stop_file and Path(a.stop_file).exists()): break
    time.sleep(3)
