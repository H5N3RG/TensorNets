"""Coordinator and control panel:  python server.py --host <Tailscale-IP>"""
import argparse, json, os, random, secrets, signal, socket, subprocess, sys, threading, time
from flask import Flask, Response, request, send_file
from waitress import create_server
from pathlib import Path
from urllib.parse import urlparse, parse_qs
import torch, torch.nn as nn, core, config, pairing, inference, eventlog

ROOT = Path(__file__).parent; RUN = ROOT/"run"; RUN.mkdir(exist_ok=True)
TOKEN = os.environ.get("TN_TOKEN") or config.token()
logs = eventlog.EventLog(secret=TOKEN)

def event(source,message,level="INFO"):
    logs.add(level,source,message)
settings = config.load()
active_address = {"bind_host": settings["bind_host"], "port": settings["port"]}
active = {}
worker_errors = {}
merge_running = False
worker_runtime = {"phase":"starting", "target":None}
# Preserve the legacy local worker identifier so saved assignments still match.
local_worker_name = f"{socket.gethostname()} (lokal)"
pair_window = {}
pair_lock = threading.Lock()
inference_lock = threading.Lock()
STEPS = {"trunk": 2000, "expert": 600}
lock = threading.Lock()
nodes, jobs, curves, result = {}, {}, {}, {"status": "Not merged yet."}

def shards(): return core.split((ROOT/"corpus.txt").read_bytes())

def merge():
    try:
        result.clear(); result["status"] = "Evaluating experts …"
        event("Merge","Evaluating experts against the trunk")
        sh = shards(); trunk = core.unpack(core.Trunk(), (RUN/"trunk.pt").read_bytes()).eval()
        trunk.requires_grad_(False)
        good, good_slots, gate = [], [], []
        for i in range(3):
            f = RUN/f"expert{i}.pt"
            if not f.exists(): continue
            e = core.unpack(core.expert(i), f.read_bytes()).eval().requires_grad_(False)
            a = core.evaluate(lambda x: core.logits(trunk, x), sh[i][1], "cpu")
            b = core.evaluate(lambda x: core.logits(trunk, x, [e]), sh[i][1], "cpu")
            # Keep legacy response keys for compatibility with existing panels.
            gate.append({"slot": i, "ohne": a, "mit": b, "ok": b < a})
            event("Merge",f"Expert {i}: Loss {a:.4f} → {b:.4f}; {'accepted' if b<a else 'rejected'}")
            if b < a: good.append(e); good_slots.append(i)
        result["gate"] = gate
        val = b"".join(v for _, v in sh); tr = b"".join(t for t, _ in sh)
        router = None
        if len(good) > 1:
            result["status"] = "Training router …"
            event("Merge", "Training router for accepted experts")
            router = nn.Linear(core.D, len(good))
            core.train(router.parameters(), lambda x: core.logits(trunk, x, good, router), tr, 200, "cpu",
                       lambda s, n, l: curve("router", s, l), lr=3e-3, size=8)
        result["stamm"] = core.evaluate(lambda x: core.logits(trunk, x), val, "cpu")
        result["merged"] = core.evaluate(lambda x: core.logits(trunk, x, good, router), val, "cpu")
        base = RUN/"baseline.pt"
        if base.exists():
            m = core.unpack(nn.ModuleList([core.Trunk(), *map(core.expert, range(3)), nn.Linear(core.D, 3)]), base.read_bytes()).eval()
            result["baseline"] = core.evaluate(lambda x: core.logits(m[0], x, m[1:4], m[4]), val, "cpu")
        result["snapshot"] = inference.export_merged(RUN/"merged.safetensors",trunk,good_slots,good,router)
        result["status"] = f"Done: {len(good)} experts accepted; Safetensors saved."
        event("Merge",result["status"])
    except Exception as ex:
        result["status"] = f"Error: {ex}"
        event("Merge",str(ex),"ERROR")

def curve(name, step, loss):
    with lock:
        c = curves.setdefault(name, [])
        if c and step <= c[-1][0]: c.clear()
        c.append([step, round(loss, 4)])

def corpus_ready():
    p = ROOT / "corpus.txt"
    return p.is_file() and p.stat().st_size > 20000


def valid_name(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 80 or any(ord(c)<32 for c in value):
        raise ValueError("Invalid worker name")
    return value.strip()


def merge_job():
    global merge_running
    try: merge()
    finally:
        with lock: merge_running = False


app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 50_000_000


class H:
    def send(s, body, kind="application/json", code=200):
        if kind == "application/json": body = json.dumps(body).encode()
        return Response(body, status=code, content_type=kind, headers={
            "Cache-Control":"no-store", "X-Content-Type-Options":"nosniff"})
    def handle_any(s):
        global merge_running
        u = urlparse(request.full_path); q = request.args
        if u.path == "/" and request.method == "GET": return s.send((ROOT/"ui.html").read_bytes(), "text/html; charset=utf-8")
        if not secrets.compare_digest(request.headers.get("X-Token", "").encode(), TOKEN.encode()):
            return s.send({"error": "Invalid token"}, code=403)
        get_paths = {"/api/logs", "/api/state", "/api/config", "/api/model", "/api/roles", "/api/corpus", "/api/trunk"}
        post_paths = {"/api/config", "/api/infer", "/api/roles", "/api/remote", "/api/join", "/api/worker", "/api/pair", "/api/poll", "/api/progress", "/api/heartbeat", "/api/job-done", "/api/start", "/api/upload", "/api/corpus-upload"}
        if u.path not in get_paths | post_paths: return s.send({"error": "Unknown endpoint"}, code=404)
        if u.path not in (get_paths if request.method == "GET" else post_paths): return s.send({"error":"Method not allowed"}, code=405)
        try:
            size = request.content_length or 0
            if size < 0: raise ValueError("Invalid length")
            if size > 50_000_000: return s.send({"error": "Request too large"}, code=413)
            raw = request.get_data(cache=False)
            if u.path == "/api/logs":
                after=int(q.get("after",0))
                if q.get("epoch") and q.get("epoch")!=logs.epoch:after=0
                return s.send(logs.read(after))
            if u.path == "/api/roles":
                if request.method == "POST":
                    d=json.loads(raw); coordinator=d["coordinator"]; worker=d["worker"]; target=d["target"]; device=d.get("device","auto")
                    if type(coordinator) is not bool or type(worker) is not bool or target not in ("local","remote") or device not in ("auto","cpu"):
                        raise ValueError("Invalid instance roles")
                    if worker and target=="local" and not coordinator: raise ValueError("A local worker requires the coordinator role; alternatively, choose a remote coordinator.")
                    with lock:
                        old=settings["roles"]; updated={"coordinator":coordinator,"worker":worker,"target":target,"device":device}
                        if (old["coordinator"] and not coordinator and (active or jobs or merge_running)):
                            return s.send({"error":"Coordinator still has running or queued jobs"},code=409)
                        if old["worker"] and old["target"]=="local" and (not worker or target!="local" or device!=old["device"]) and (local_worker_name in active or local_worker_name in jobs):
                            return s.send({"error":"Local worker still has a job"},code=409)
                        config.save({**settings,"roles":updated});settings["roles"]=updated
                        if old!=updated:event("Instance",f"Roles: Coordinator={coordinator}, Worker={worker}, Target={target}, Device={device}")
                    if not worker or target!="remote":
                        with pair_lock:pair_window.clear()
                return s.send(role_status())
            if u.path == "/api/remote":
                d=json.loads(raw); host,port=pairing.endpoint(d["address"]); address=f"{host}:{port}"; url="http://"+address
                supplied=d.get("token", "")
                if not isinstance(supplied,str):raise ValueError("Invalid token")
                paired=pairing.load_worker(); name=(paired or {}).get("name") or socket.gethostname()
                with lock:
                    role=dict(settings["roles"])
                    if not role["worker"] or role["target"]!="remote":return s.send({"error":"Enable the worker role with a remote target"},code=409)
                token=supplied or ((paired or {}).get("token") if (paired or {}).get("server")==url else None)
                if token:
                    if not valid_token(token):raise ValueError("Invalid cluster token")
                    # Confirm membership without polling for a job or starting training.
                    result_join=pairing.request(host,port,"/api/join",{"name":name,"port":active_address["port"],"device":role["device"]},active_address["bind_host"],token)
                    if not result_join.get("registered"):raise ValueError("Coordinator did not confirm registration")
                    config.write_atomic(pairing.PAIR_FILE,json.dumps({"server":url,"token":token,"name":name})+"\n")
                with lock:
                    config.save({**settings,"remote_address":address});settings["remote_address"]=address
                with pair_lock:pair_window.clear()
                event("Instance",f"Remote coordinator {address}: {'Registration confirmed' if token else 'Target saved'}")
                return s.send(role_status())
            if u.path not in {"/api/state","/api/config","/api/logs"} and not settings["roles"]["coordinator"]:
                return s.send({"error":"This instance's coordinator role is disabled"},code=409)
            if u.path == "/api/state":
                with lock:
                    roster = {}
                    for n, pref in settings["workers"].items():
                        v = nodes.get(n, {})
                        if v and time.time()-v.get("seen",0)>=15 and not v.get("offline_logged"):
                            v["offline_logged"]=True;event(n,"Worker is no longer responding","WARN")
                        roster[n] = {**v, **pref, "online": time.time()-v.get("seen",0) < 15,
                                     "busy": active.get(n), "error": worker_errors.get(n, "")}
                    return s.send({"nodes": roster, "curves": curves, "result": result, "queued": jobs,
                        "files": [f.stem for f in RUN.glob("*.pt")], "corpus_ready": corpus_ready(), "merge_running": merge_running, "roles":settings["roles"], "inference_models":inference.available(RUN)})
            if u.path == "/api/config":
                if request.method == "POST":
                    net = config.validate_network(json.loads(raw))
                    with lock:
                        updated = {**settings, **net}; config.save(updated); settings.update(net)
                with lock:
                    return s.send({"network": {k: v for k,v in settings.items() if k != "workers"},
                        "active": active_address, "local_ip": config.lan_ip(), "tailnet_ip": config.tailnet_ip(),
                        "restart_required": any(settings[k]!=active_address[k] for k in active_address)})
            if u.path == "/api/join":
                d=json.loads(raw); name=valid_name(d["name"]); port=d["port"]
                if type(port) is not int or not 1<=port<=65535:raise ValueError("Invalid worker port")
                peer=f"{pairing.private_ipv4(request.remote_addr)}:{port}"
                with lock:
                    old=settings["workers"].get(name,{"slot":None,"enabled":False})
                    if old.get("endpoint") not in (None,peer):return s.send({"error":"Worker name is already registered for another address"},code=409)
                    workers={**settings["workers"],name:{**old,"endpoint":peer}}
                    config.save({**settings,"workers":workers});settings["workers"]=workers
                    nodes[name]={**nodes.get(name,{}),"device":str(d.get("device","auto"))[:80],"seen":time.time(),"protocol":2}
                event(name,f"Registered · {peer}")
                return s.send({"registered":True,"name":name})
            if u.path == "/api/model":
                path=RUN/"merged.safetensors"
                if not path.is_file():return s.send({"error":"Merge the model first"},code=409)
                response=send_file(path,as_attachment=True,download_name="tensornets-merged.safetensors",mimetype="application/octet-stream",max_age=0)
                response.headers["Cache-Control"]="no-store";return response
            if u.path == "/api/infer":
                with lock:
                    if merge_running or local_worker_name in active:return s.send({"error":"Coordinator is busy; wait for training or merge to finish"},code=409)
                    if not inference_lock.acquire(blocking=False):return s.send({"error":"Inference is already running"},code=409)
                try:
                    d=json.loads(raw)
                    generated=inference.generate(RUN,d["model"],d["prompt"],d.get("max_bytes",64),d.get("temperature",.8),d.get("top_k",40),d.get("seed",42))
                    event("Inference",f"{generated['model']}: {generated['generated_bytes']} Bytes in {generated['seconds']} s")
                    return s.send(generated)
                finally:inference_lock.release()
            if u.path == "/api/pair":
                d=json.loads(raw); address=d["address"]
                host,port,info=pairing.inspect(address,active_address["bind_host"])
                name=valid_name(info["name"]); peer=f"{host}:{port}"
                with lock:
                    old=settings["workers"].get(name,{})
                    if old.get("endpoint") not in (None,peer): return s.send({"error":"Worker name is already registered for another address"},code=409)
                ack=pairing.accept(host,port,info["nonce"],active_address["port"],TOKEN,active_address["bind_host"])
                if not ack.get("paired") or ack.get("name")!=name: raise ValueError("Pairing not confirmed")
                with lock:
                    old=settings["workers"].get(name,{"slot":None,"enabled":False})
                    workers={**settings["workers"],name:{**old,"endpoint":peer}}
                    config.save({**settings,"workers":workers});settings["workers"]=workers
                event(name,f"Address registered · {peer}")
                return s.send({"name":name,"endpoint":peer,"paired":True})
            if u.path == "/api/worker":
                d = json.loads(raw); name = valid_name(d["name"]); slot = d.get("slot"); enabled = d["enabled"]
                if type(enabled) is not bool or (slot is not None and (type(slot) is not int or slot not in range(3))):
                    raise ValueError("Invalid worker selection")
                if enabled and slot is None: raise ValueError("Enabled workers require a slot")
                with lock:
                    if name not in settings["workers"]: return s.send({"error": "Worker not registered"}, code=404)
                    if name in active: return s.send({"error":"Worker is still training"}, code=409)
                    workers = {**settings["workers"], name: {**settings["workers"][name], "slot":slot, "enabled":enabled}}
                    config.save({**settings, "workers":workers}); settings["workers"] = workers
                    jobs.pop(name, None)
                    event(name,f"Slot {slot if slot is not None else '–'} · {'enabled' if enabled else 'disabled'}")
                return s.send({})
            if u.path == "/api/poll":
                d = json.loads(raw); name=valid_name(d["name"]); slot=d.get("slot")
                if slot is not None and (type(slot) is not int or slot not in range(3)): raise ValueError("Invalid slot")
                with lock:
                    if name not in settings["workers"]:
                        # Legacy clients which deliberately set --slot are preselected;
                        # new clients without a slot wait for the operator's panel assignment.
                        workers={**settings["workers"], name: {"slot":slot, "enabled":slot is not None}}
                        config.save({**settings,"workers":workers}); settings["workers"]=workers
                    pref=settings["workers"][name]
                    became_online=name not in nodes or time.time()-nodes[name].get("seen",0)>=15
                    if became_online:event(name,f"Worker online · {d.get('device','?')}")
                    nodes[name]={"device":str(d.get("device", "?"))[:80], "seen":time.time(), "protocol":d.get("protocol",1), "local_worker":d.get("local_worker",False) is True}
                    job = jobs.pop(name, None) if pref["enabled"] and name not in active and (name!=local_worker_name or settings["roles"]["worker"] and settings["roles"]["target"]=="local") else None
                    if job:
                        event(name,f"Job started: {job['type']} · Slot {job['slot']} · {job['steps']} steps")
                        if d.get("protocol") == 2: active[name] = job
                    return s.send({"job":job, "assignment":pref})
            if u.path == "/api/heartbeat":
                d=json.loads(raw); name=valid_name(d["name"])
                with lock:
                    if name in nodes: nodes[name]["seen"]=time.time()
                return s.send({})
            if u.path == "/api/progress":
                d = json.loads(raw); curve(d["job"], d["step"], d["loss"])
                event(d["name"],f"{d['job']} · Step {d['step']}{'/'+str(d['total']) if d.get('total') else ''} · Loss {float(d['loss']):.5f}","TRAIN")
                with lock:
                    if d["name"] in nodes: nodes[d["name"]]["seen"] = time.time()
                return s.send({})
            if u.path == "/api/job-done":
                d = json.loads(raw); name=valid_name(d["name"])
                with lock:
                    completed_job=active.pop(name, None)
                    if d.get("error"): worker_errors[name]=str(d["error"])[:500]
                    else: worker_errors.pop(name, None)
                    if name in nodes: nodes[name]["seen"]=time.time()
                    event(name,str(d["error"]) if d.get("error") else f"Job completed: {(completed_job or {}).get('type','Training')}","ERROR" if d.get("error") else "INFO")
                return s.send({})
            if u.path == "/api/start":
                d = json.loads(raw); typ=d["type"]
                if typ not in {"trunk","expert","baseline","merge"}: raise ValueError("Unknown job type")
                if not corpus_ready(): return s.send({"error":"Upload a corpus in the panel first"}, code=409)
                if typ in {"merge","expert"} and not (RUN/"trunk.pt").exists():
                    return s.send({"error": "Train the trunk first"}, code=409)
                if typ == "merge":
                    with lock:
                        if merge_running or active or jobs or inference_lock.locked(): return s.send({"error":"Wait for running jobs to finish"}, code=409)
                        merge_running=True
                    event("Coordinator","Merge started")
                    threading.Thread(target=merge_job, daemon=True).start(); return s.send({})
                with lock:
                    name=valid_name(d["node"]); pref=settings["workers"].get(name)
                    if not pref or not pref["enabled"] or pref["slot"] is None: return s.send({"error":"Enable the worker and assign a slot first"}, code=409)
                    if name not in nodes or time.time()-nodes[name]["seen"] >= 15: return s.send({"error":"Worker offline"}, code=409)
                    role=settings["roles"]
                    if name==local_worker_name and inference_lock.locked():return s.send({"error":"Local coordinator is running inference"},code=409)
                    if name==local_worker_name and (not role["worker"] or role["target"]!="local"):
                        return s.send({"error":"Local worker is disabled or changing roles"},code=409)
                    if name in active or name in jobs or merge_running: return s.send({"error":"Worker or merge is busy"}, code=409)
                    slot=pref["slot"]
                    label=f"expert{slot}" if typ=="expert" else typ
                    if any((f"expert{j['slot']}" if j['type']=='expert' else j['type']) == label for j in [*jobs.values(),*active.values()]):
                        return s.send({"error":"This part of the model is already training"}, code=409)
                    steps=int(d.get("steps") or {**STEPS,"baseline":STEPS["trunk"]+3*STEPS["expert"]}[typ])
                    if not 1<=steps<=1_000_000: raise ValueError("Invalid step count")
                    jobs[name]={"type":typ,"slot":slot,"steps":steps}; worker_errors.pop(name,None)
                    event(name,f"Job queued: {typ}, Slot {slot}, {steps} steps")
                return s.send({})
            if u.path == "/api/corpus-upload":
                if len(raw)<=20000: raise ValueError("Corpus must be larger than 20,000 bytes")
                raw.decode("utf-8")
                with lock:
                    if jobs or active or merge_running: return s.send({"error":"A job is running"}, code=409)
                    if corpus_ready() and q.get("replace") != "yes": return s.send({"error":"Corpus already exists; confirm replacement"}, code=409)
                    if corpus_ready() and any(RUN.glob("*.pt")): return s.send({"error":"Weights already exist: do not change the corpus during an experiment"}, code=409)
                    temp=ROOT/".corpus-upload.tmp"
                    temp.write_bytes(raw); os.replace(temp,ROOT/"corpus.txt")
                event("Coordinator",f"Corpus saved ({len(raw):,} Bytes)")
                return s.send({"bytes":len(raw)})
            if u.path == "/api/corpus":
                if not corpus_ready(): return s.send({"error":"Corpus missing"},code=409)
                return s.send((ROOT/"corpus.txt").read_bytes(), "application/octet-stream")
            if u.path == "/api/trunk":
                if not (RUN/"trunk.pt").exists(): return s.send({"error":"Trunk missing"},code=409)
                return s.send((RUN/"trunk.pt").read_bytes(), "application/octet-stream")
            if u.path == "/api/upload" and q.get("name") in {"trunk", "expert0", "expert1", "expert2", "baseline"}:
                with lock:
                    path=RUN/f"{q['name']}.pt"; tmp=RUN/f".{q['name']}.tmp"; tmp.write_bytes(raw); os.replace(tmp,path)
                event("Coordinator",f"Weights uploaded: {q['name']} ({len(raw):,} Bytes)")
                return s.send({})
            return s.send({"error": "Unknown endpoint"}, code=404)
        except (ValueError, KeyError, TypeError) as ex: return s.send({"error":str(ex)}, code=400)
        except Exception as ex:
            event("Coordinator",f"{u.path}: {ex}","ERROR")
            return s.send({"error": str(ex)}, code=500)


def valid_token(token):
    return isinstance(token,str) and 12<=len(token)<=256 and token.isascii() and all(32<ord(c)<127 for c in token)


def configured_remote():
    """Use explicit address or migrate previously trusted pairing automatically."""
    address=settings.get("remote_address", "")
    if address:return address
    paired=pairing.load_worker()
    return (paired or {}).get("server", "").removeprefix("http://")


def role_status():
    with lock: roles=dict(settings["roles"]); address=configured_remote()
    paired=pairing.load_worker(); remote=(paired or {}).get("server")
    return {"roles":roles,"worker_runtime":dict(worker_runtime),"remote_address":address,
            "remote_server":remote if remote=="http://"+address else None,"worker_name":(paired or {}).get("name") or socket.gethostname()}


@app.route("/pairing/info",methods=["GET"])
@app.route("/pairing/accept",methods=["POST"])
def panel_pairing():
    # No separate enable window: a remote-worker role and a specific trusted
    # coordinator address constitute consent to accept enrollment from that peer.
    h=H()
    try: peer=pairing.private_ipv4(request.remote_addr)
    except ValueError: return h.send({"error":"Only private peers are allowed"},code=403)
    with lock:
        roles=dict(settings["roles"]); address=configured_remote()
    if not roles["worker"] or roles["target"]!="remote" or not address:
        return h.send({"error":"Enable the remote worker role and enter the coordinator address"},code=403)
    try: host,wanted_port=pairing.endpoint(address)
    except ValueError:return h.send({"error":"Invalid coordinator address"},code=403)
    if peer!=host:return h.send({"error":"Coordinator IP is not authorized"},code=403)
    with pair_lock:
        paired=pairing.load_worker(); name=(paired or {}).get("name") or socket.gethostname()
        if request.method=="GET":
            pair_window.update({"deadline":time.monotonic()+30,"nonce":secrets.token_urlsafe(24),"peer":peer})
            return h.send({"protocol":"tensornets-pair-v1","name":name,"device":worker_runtime.get("device", "auto"),"nonce":pair_window["nonce"]})
        try:
            if not 0<(request.content_length or 0)<=4096:raise ValueError("Length")
            d=json.loads(request.get_data(cache=False));nonce=d["nonce"];tok=d["token"];port=d["port"]
            if time.monotonic()>=pair_window.get("deadline",0) or pair_window.get("peer")!=peer or not isinstance(nonce,str) or not secrets.compare_digest(nonce,pair_window.get("nonce","")):raise ValueError("Nonce")
            if type(port) is not int or port!=wanted_port:raise ValueError("Port")
            if not valid_token(tok):raise ValueError("Token")
            url=f"http://{peer}:{port}"
            if paired and paired.get("server")==url and not secrets.compare_digest(tok,paired["token"]):return h.send({"error":"Token changed: confirm the new token in the worker panel"},code=403)
            config.write_atomic(pairing.PAIR_FILE,json.dumps({"server":url,"token":tok,"name":name})+"\n")
            pair_window.clear()
            return h.send({"name":name,"device":worker_runtime.get("device","auto"),"paired":True})
        except (ValueError,TypeError,KeyError):return h.send({"error":"Invalid pairing request"},code=400)


@app.route("/", methods=["GET"])
@app.route("/api/<path:unused>", methods=["GET", "POST"])
def dispatch(unused=None):
    return H().handle_any()


@app.errorhandler(413)
def too_large(_):
    return H().send({"error":"Request too large"},code=413)


def run_local_worker(stop, host, port, name, device):
    """Reconcile runtime roles with one supervised child. Drain on role changes."""
    address='127.0.0.1' if host=='0.0.0.0' else host
    stopfile=config.STATE/f'worker-stop-{os.getpid()}'
    proc=None;current=None;retry=0
    def desired():
        with lock: roles=dict(settings["roles"])
        if not roles["worker"]:return None
        if roles["target"]=="local" and roles["coordinator"]:
            return (f'http://{address}:{port}',name,roles["device"],TOKEN,True)
        if roles["target"]=="remote":
            p=pairing.load_worker()
            if p and p["server"]=="http://"+configured_remote():return (p["server"],p.get("name") or socket.gethostname(),roles["device"],p["token"],False)
        return None
    try:
        while not stop.is_set():
            want=desired()
            if proc is not None and proc.poll() is not None:
                if current is not None and current[4]:
                    with lock:
                        if current[1] in nodes:nodes[current[1]]["seen"]=0
                event(current[1] if current else "Worker", "Worker process exited")
                proc=None;current=None;retry=time.monotonic()+.5
            if proc is not None and want!=current:
                stopfile.touch();worker_runtime.update({"phase":"draining","target":current[0]})
            elif proc is not None and stopfile.exists():
                worker_runtime.update({"phase":"draining","target":current[0]})
            elif proc is None and want is not None and time.monotonic()>=retry:
                stopfile.unlink(missing_ok=True)
                url,worker_name,dev,token,local=want
                command=[sys.executable,'-u',str(ROOT/'node.py'),url,'--name',worker_name,'--device',dev,'--stop-file',str(stopfile)]
                if local:command.append('--local-worker')
                try:
                    proc=subprocess.Popen(command,cwd=ROOT,env={**os.environ,'TN_TOKEN':token},stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1);current=want
                    event(worker_name,f"Worker process started · Target {url}")
                    def collect(child,worker_name,local,secret):
                        for line in child.stdout:
                            line=line.strip().replace(secret,"[redacted]")
                            if not line or (local and line.startswith("TRAIN ")):continue
                            event(worker_name,line,"TRAIN" if line.startswith("TRAIN ") else "ERROR" if any(word in line for word in ("Error:", "Training failed:", "Fehler", "fehlgeschlagen")) else "INFO")
                        child.stdout.close()
                    threading.Thread(target=collect,args=(proc,worker_name,local,token),daemon=True).start()
                    worker_runtime.update({"phase":"running","target":url,"device":dev,"name":worker_name})
                except OSError as ex:
                    event(worker_name,f"Worker failed to start: {ex}","ERROR");retry=time.monotonic()+3
                    worker_runtime.update({"phase":"error","target":url})
            elif proc is None and want is None:
                with lock: role=dict(settings["roles"])
                worker_runtime.update({"phase":"waiting_pair" if role["worker"] else "disabled","target":None,"device":role["device"],"name":None})
            stop.wait(.25)
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:proc.wait(timeout=4)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
        stopfile.unlink(missing_ok=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--host", default=None); ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--print-token", action="store_true", help="Explicitly display the token in the terminal")
    ap.add_argument("--no-local-worker", action="store_true", help="Run as coordinator only")
    ap.add_argument("--local-worker-name", default=f"{socket.gethostname()} (lokal)")
    ap.add_argument("--local-worker-device", choices=["auto","cpu"], default="auto")
    a = ap.parse_args()
    local_worker_name=valid_name(a.local_worker_name)
    if a.no_local_worker: settings["roles"]["worker"]=False
    if a.local_worker_device=="cpu": settings["roles"]["device"]="cpu"
    cfg = config.load(); host = a.host if a.host is not None else cfg["bind_host"]; port = a.port if a.port is not None else cfg["port"]
    active_address.update({"bind_host":host,"port":port})
    print(f"Panel: http://{cfg['advertise_host']}:{port} (Bind: {host}:{port})", flush=True)
    if a.print_token: print(f"Token: {TOKEN}", flush=True)
    if not corpus_ready(): print("No corpus found; upload one in the panel.",flush=True)
    # Bind first; do not spawn a local worker if the service port is unusable.
    server=create_server(app,host=host,port=port,threads=8,max_request_body_size=50_000_000)
    event("Instance",f"TensorNets started · {host}:{port}")
    stop=threading.Event(); thread=None
    def terminate(_signal, _frame): raise SystemExit(0)
    signal.signal(signal.SIGTERM,terminate)
    try:
        thread=threading.Thread(target=run_local_worker,args=(stop,host,port,local_worker_name,a.local_worker_device),daemon=True);thread.start()
        server.run()
    finally:
        stop.set()
        if thread is not None: thread.join(timeout=6)
        server.close()
