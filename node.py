"""Rechenknoten:  TN_TOKEN=... python node.py http://<server>:8700 --name hal --slot 2"""
import argparse, json, os, time, urllib.request, torch.nn as nn, core

ap = argparse.ArgumentParser()
ap.add_argument("server"); ap.add_argument("--name", required=True)
ap.add_argument("--slot", type=int, choices=[0, 1, 2], required=True, help="0 klein, 1 mittel, 2 gross")
ap.add_argument("--device", default="auto", choices=["auto", "cpu"])
a = ap.parse_args(); dev = core.device(a.device)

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

print(f"{a.name} läuft auf {dev}")
while True:
    try:
        job = json.loads(call("/api/poll", {"name": a.name, "slot": a.slot, "device": dev}))["job"]
        if job: run(job)
    except Exception as ex:
        print("Fehler:", ex)
    time.sleep(3)
