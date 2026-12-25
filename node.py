"""Rechenknoten:  TN_TOKEN=... python node.py http://<server>:8700 --name hal --slot 2"""
import argparse, json, os, socket, threading, time, urllib.request, torch.nn as nn, core

ap = argparse.ArgumentParser()
ap.add_argument("server"); ap.add_argument("--name", default=socket.gethostname())
ap.add_argument("--slot", type=int, choices=[0, 1, 2], default=None, help="Optionale erste Slot-Zuweisung; sonst im Panel auswählen")
ap.add_argument("--device", default="auto", choices=["auto", "cpu"])
ap.add_argument("--once", action="store_true", help="Einmal abfragen (Diagnose)")
a = ap.parse_args(); dev = core.device(a.device)
a.server = a.server.rstrip("/")
if not os.environ.get("TN_TOKEN"): ap.error("TN_TOKEN aus dem Setup-Terminal setzen")

def call(path, body=None):
    if isinstance(body, dict): body = json.dumps(body).encode()
    r = urllib.request.Request(a.server + path, data=body, headers={"X-Token": os.environ["TN_TOKEN"]})
    with urllib.request.urlopen(r, timeout=60) as res: return res.read()

def run(job):
    t, slot = job["type"], job["slot"]
    label = f"expert{slot}" if t == "expert" else t
    sh = core.split(call("/api/corpus")); all_train = b"".join(x for x, _ in sh)
    report = lambda s, n, l: call("/api/progress", {"name": a.name, "job": label, "step": s, "loss": l})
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

print(f"{a.name} läuft auf {dev}", flush=True)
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
        data = json.loads(call("/api/poll", {"name": a.name, "slot": a.slot, "device": dev, "protocol": 2}))
        assignment = data.get("assignment")
        if assignment != last_assignment:
            print("Panel-Zuweisung:", assignment, flush=True); last_assignment=assignment
        if data["job"]:
            pending_done={"name":a.name}
            stop=threading.Event(); thread=threading.Thread(target=heartbeat,args=(stop,),daemon=True);thread.start()
            try: run(data["job"])
            except Exception as ex:
                pending_done["error"]=str(ex); print("Training fehlgeschlagen:",ex,flush=True)
            finally: stop.set()
            call("/api/job-done",pending_done);pending_done=None
    except Exception as ex:
        print("Fehler:", ex, flush=True)
        if a.once: raise
    if a.once: break
    time.sleep(3)
