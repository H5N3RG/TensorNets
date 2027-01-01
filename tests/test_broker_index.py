"""Broker Index tests: field allowlist, auth rejection, multi-coordinator visibility, UI proxy states."""
import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import broker
import config
import core
import server
from tensornets.network import server_federation
import server_state


class FakeClock:
    def __init__(self, start=1_700_000_000.0):
        self.t = float(start)

    def __call__(self):
        return self.t

    def advance(self, seconds):
        self.t += float(seconds)


SECRETS = {
    "token": "SECRET-BROKER-TOKEN-xyz",
    "broker_token": "SECRET-BRK-2",
    "api_key": "sk-SECRET-APIKEY",
    "ip": "203.0.113.77",
    "host": "10.9.8.7",
    "ipv6": "fd00:1234::abcd",
    "url": "http://198.51.100.9:8700",
    "corpus_path": "/home/alice/private/corpus.txt",
    "corpus_text": "TOP-SECRET-CORPUS-CONTENT",
    "checkpoint_path": "/srv/tensornets/run/ckpt.pt",
}


def _transport_for(broker_http):
    def transport(method, url, payload=None, headers=None, timeout=10):
        from urllib.parse import urlsplit
        path = urlsplit(url).path
        raw = json.dumps(payload).encode("utf-8") if payload is not None else b""
        hdrs = dict(headers or {})
        if payload is not None:
            hdrs["Content-Type"] = "application/json"
        resp = broker_http.open(path, method=method, data=raw if payload is not None else None, headers=hdrs)
        try:
            body = resp.get_json()
        except Exception:
            body = {}
        return resp.status_code, body if body is not None else {}
    return transport


@pytest.fixture
def isolated_server(tmp_path, monkeypatch):
    state = tmp_path / ".tensornets"
    monkeypatch.setattr(config, "STATE", state)
    monkeypatch.setattr(config, "CONFIG", state / "config.json")
    monkeypatch.setattr(config, "CONFIG_V1_BAK", state / "config.json.v1.bak")
    monkeypatch.setattr(config, "PRESETS_DIR", state / "presets")
    monkeypatch.setattr(config, "TOKEN_FILE", state / "token")
    monkeypatch.setattr(config, "BROKER_TOKEN_FILE", state / "broker_token")
    run_dir = tmp_path / "run"
    run_dir.mkdir(exist_ok=True)
    monkeypatch.setattr(server_state, "RUN", run_dir)
    monkeypatch.setattr(server_state, "ROOT", tmp_path)
    cfg = config.defaults()
    cfg["network"]["bind_host"] = "127.0.0.1"
    cfg["network"]["advertise_host"] = "127.0.0.1"
    cfg["network"]["port"] = 8700
    config.save(cfg)
    monkeypatch.setattr(server_state, "settings", copy.deepcopy(cfg))
    monkeypatch.setattr(server_state, "nodes", {})
    monkeypatch.setattr(server_state, "jobs", {})
    monkeypatch.setattr(server_state, "active", {})
    monkeypatch.setattr(server_state, "active_run_id", None)
    monkeypatch.setattr(server_state, "merge_running", False)
    monkeypatch.setattr(server_state.broker_service, "networks", {})
    monkeypatch.setattr(server_state.broker_service, "runs", {})
    monkeypatch.setattr(server_state.broker_service, "leases", {})
    monkeypatch.setattr(server_state, "federation", server_federation.FederationClient())
    return server


def _walk_keys(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from _walk_keys(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk_keys(v)


def _assert_allowlisted(index):
    assert set(index) <= set(broker.INDEX_TOP_FIELDS)
    assert set(index["summary"]) <= set(broker.INDEX_SUMMARY_FIELDS)
    for net in index["networks"]:
        assert set(net) <= set(broker.INDEX_NETWORK_FIELDS), set(net)
        assert set(net["hardware"]) <= set(broker.INDEX_HARDWARE_FIELDS)
        for run in net["runs"]:
            assert set(run) <= set(broker.INDEX_RUN_FIELDS), set(run)


def test_index_requires_broker_auth():
    svc = broker.BrokerService(token="idx-secret")
    client = broker.create_standalone_app(svc).test_client()
    assert client.get("/api/broker/v1/index").status_code == 403
    assert client.get("/api/broker/v1/index", headers={"X-Broker-Token": "wrong"}).status_code == 403
    assert client.get("/api/broker/v1/index", headers={"Authorization": "Bearer nope"}).status_code == 403
    ok = client.get("/api/broker/v1/index", headers={"X-Broker-Token": "idx-secret"})
    assert ok.status_code == 200
    assert ok.get_json()["networks"] == []
    ok2 = client.get("/api/broker/v1/index", headers={"Authorization": "Bearer idx-secret"})
    assert ok2.status_code == 200


def test_index_field_allowlist_strips_sensitive_data():
    svc = broker.BrokerService(token="allow-tok")
    client = broker.create_standalone_app(svc).test_client()
    hdr = {"X-Broker-Token": "allow-tok"}
    reg = client.post("/api/broker/v1/networks/register", headers=hdr, json={
        "name": "leaky-net",
        "advertise_url": "http://203.0.113.77:8700",
        "inference_base_url": "http://203.0.113.77:8700/v1",
        "capabilities": {
            "worker_count": 3, "online_workers": 2, "backends": ["cuda", "203.0.113.77"],
            "precisions": ["fp32", "/etc/passwd"], "total_vram_gb": 24, "total_ram_gb": 64,
            "device_name": "host-gpu-box", "hostname": "alice-laptop",
        },
        "quotas": {"note": SECRETS["corpus_text"]},
        "runs": [{
            "run_id": "20261226T101010Z-abcd1234", "status": "running", "model_parameters": 12_500_000,
            "slots_total": 3, "slots_occupied": 1, "label": SECRETS["corpus_path"],
            **SECRETS,
        }, {
            "run_id": "/srv/run/evil", "status": "open", "slots_total": 1,
        }],
        **SECRETS,
    })
    assert reg.status_code == 200, reg.get_json()
    nid = reg.get_json()["network_id"]
    hb = client.post(f"/api/broker/v1/networks/{nid}/heartbeat", headers=hdr, json={
        "advertise_url": "http://10.9.8.7:8700", **SECRETS,
        "runs": [{"run_id": "20261226T101010Z-abcd1234", "status": "open", "model_parameters": 12_500_000,
                  "slots_total": 3, "slots_occupied": 2, **SECRETS}],
    })
    assert hb.status_code == 200
    # A federated run whose training config carries corpus info must not leak it either.
    training = config.default_training()
    rr = client.post("/api/broker/v1/runs/request", headers=hdr, json={
        "requester_network_id": nid, "training": training, "include_requester": True,
    })
    assert rr.status_code in (200, 201), rr.get_json()

    resp = client.get("/api/broker/v1/index", headers=hdr)
    assert resp.status_code == 200
    index = resp.get_json()
    _assert_allowlisted(index)
    text = json.dumps(index)
    for value in SECRETS.values():
        assert value not in text, value
    for needle in ("203.0.113.77", "10.9.8.7", "198.51.100.9", "fd00:1234", "/home/", "/srv/", "/etc/passwd",
                   "alice-laptop", "host-gpu-box", "advertise_url", "corpus"):
        assert needle not in text, needle
    net = index["networks"][0]
    assert net["network_name"] == "leaky-net"
    assert net["worker_count"] == 3 and net["online_workers"] == 2
    assert net["hardware"]["backends"] == ["cuda"]
    assert net["hardware"]["precisions"] == ["fp32"]
    local = [r for r in net["runs"] if r["kind"] == "local"]
    assert len(local) == 1
    assert local[0]["slots_occupied"] == 2 and local[0]["slots_free"] == 1
    assert local[0]["model_size"] == "12.50M params"

    # Coordinator-side re-sanitization drops unknown keys from an untrusted broker response.
    poisoned = copy.deepcopy(index)
    poisoned["broker_token"] = "LEAK"
    poisoned["networks"][0]["advertise_url"] = "http://203.0.113.5:8700"
    poisoned["networks"][0]["hardware"]["hostname"] = "secret-host"
    poisoned["networks"][0]["runs"].append({"run_id": "ok-run", "status": "open", "corpus_text": "LEAK2"})
    poisoned["networks"][0]["network_name"] = "192.168.0.10"
    clean = broker.sanitize_index(poisoned)
    _assert_allowlisted(clean)
    ctext = json.dumps(clean)
    for needle in ("LEAK", "203.0.113.5", "secret-host", "192.168.0.10"):
        assert needle not in ctext
    assert clean["networks"][0]["network_name"] == "redacted-network"


def test_second_coordinator_sees_first_via_broker_and_proxy(isolated_server):
    broker_tok = "multi-coord-broker-token"
    svc = broker.BrokerService(token=broker_tok)
    broker_http = broker.create_standalone_app(svc).test_client()
    hdr = {"X-Broker-Token": broker_tok}

    # Coordinator A: local run with 3 expert slots, one expert finished, one expert running.
    training = config.default_training()
    server_state.settings["training"] = training
    n_exp = len(training["experts"])
    server_state.settings["broker"].update({
        "enabled": True, "urls": ["http://broker.local:8710"], "active_index": 0,
        "token": broker_tok, "network_name": "coord-A",
    })
    server_state.nodes["w1"] = {"seen": __import__("time").time(), "capabilities": {"backend": "cuda", "vram_gb": 8, "ram_gb": 32, "precision": ["fp32"]}}
    server_state.settings["workers"]["w1"] = {"slot": 0, "enabled": True}
    rid, rdir, run_training = server_training_ensure()
    (rdir / "expert0.pt").write_bytes(b"x")
    server_state.active["w1"] = {"run_id": rid, "type": "expert", "slot": 1}

    coord_a = server_federation.FederationClient(http_fn=_transport_for(broker_http))
    reg_a = coord_a.register()
    assert reg_a["network_id"]

    # Coordinator A also requests a federated run.
    fed_run = coord_a.request_run(training=training)

    # Coordinator B authenticates to the broker and sees A.
    idx = broker_http.get("/api/broker/v1/index", headers=hdr).get_json()
    names = {n["network_name"]: n for n in idx["networks"]}
    assert "coord-A" in names
    a = names["coord-A"]
    assert a["online"] is True and a["status"] == "online"
    assert a["last_seen"] > 0
    assert a["worker_count"] >= 1
    assert "cuda" in a["hardware"]["backends"]
    local = [r for r in a["runs"] if r["kind"] == "local"]
    assert local and local[0]["run_id"] == rid
    assert local[0]["status"] == "running"
    assert local[0]["slots_total"] == n_exp
    assert local[0]["slots_occupied"] == min(2, n_exp)
    assert local[0]["model_parameters"] == core.count_parameters(run_training)["total"]
    fed = [r for r in a["runs"] if r["kind"] == "federated"]
    assert fed and fed[0]["run_id"] == fed_run["run_id"]
    assert fed[0]["status"] in ("open", "running")
    assert fed[0]["slots_total"] == n_exp
    assert fed[0]["slots_occupied"] + fed[0]["slots_free"] == fed[0]["slots_total"]

    # Coordinator B uses its own UI proxy endpoint.
    server_state.settings["broker"].update({"network_name": "coord-B"})
    coord_b = server_federation.FederationClient(http_fn=_transport_for(broker_http))
    coord_b.register()
    server_state.federation = coord_b
    http = server.app.test_client()
    assert http.get("/api/federation/index").status_code == 403  # local admin token required
    res = http.get("/api/federation/index", headers={"X-Token": server_state.TOKEN})
    assert res.status_code == 200
    body = res.get_json()
    assert body["state"] == "ok"
    assert broker_tok not in json.dumps(body)
    seen = {n["network_name"] for n in body["index"]["networks"]}
    assert {"coord-A", "coord-B"} <= seen
    _assert_allowlisted(body["index"])


def server_training_ensure():
    import server_training
    return server_training.ensure_active_run()


def test_proxy_states_no_broker_unreachable_empty_and_offline(isolated_server):
    http = server.app.test_client()
    admin = {"X-Token": server_state.TOKEN}

    # No broker configured
    server_state.settings["broker"].update({"enabled": False, "urls": [], "active_index": None})
    server_state.settings["roles"]["broker"] = False
    body = http.get("/api/federation/index", headers=admin).get_json()
    assert body["state"] == "no_broker"
    assert "No Broker configured" in body["message"]

    # Unreachable broker (connection failure)
    def failing(method, url, payload=None, headers=None, timeout=10):
        raise OSError("connection refused to 10.0.0.1")
    server_state.settings["broker"].update({"enabled": True, "urls": ["http://broker.local:8710"], "active_index": 0, "token": "t"})
    server_state.federation = server_federation.FederationClient(http_fn=failing)
    body = http.get("/api/federation/index", headers=admin).get_json()
    assert body["state"] == "unreachable"
    assert "10.0.0.1" not in body["message"]

    # Auth failure at broker
    clk = FakeClock()
    svc = broker.BrokerService(token="right-token", offline_timeout_s=30, clock=clk)
    broker_http = broker.create_standalone_app(svc).test_client()
    server_state.settings["broker"]["token"] = "wrong-token"
    server_state.federation = server_federation.FederationClient(http_fn=_transport_for(broker_http))
    body = http.get("/api/federation/index", headers=admin).get_json()
    assert body["state"] == "unreachable"
    assert "credentials" in body["message"]

    # Empty index
    server_state.settings["broker"]["token"] = "right-token"
    body = http.get("/api/federation/index", headers=admin).get_json()
    assert body["state"] == "empty"
    assert body["index"]["networks"] == []

    # Populated, then offline after TTL
    reg = broker_http.post("/api/broker/v1/networks/register", headers={"X-Broker-Token": "right-token"}, json={
        "name": "coord-A", "capabilities": {"worker_count": 1, "online_workers": 1, "backends": ["cpu"], "total_ram_gb": 8},
    }).get_json()
    assert reg["network_id"]
    body = http.get("/api/federation/index", headers=admin).get_json()
    assert body["state"] == "ok"
    assert body["index"]["networks"][0]["status"] == "online"
    clk.advance(31)
    body = http.get("/api/federation/index", headers=admin).get_json()
    assert body["state"] == "ok"
    assert body["index"]["networks"][0]["status"] == "offline"
    assert body["index"]["networks"][0]["online"] is False


def test_local_broker_role_serves_index_without_client(isolated_server):
    http = server.app.test_client()
    admin = {"X-Token": server_state.TOKEN}
    server_state.settings["broker"].update({"enabled": False, "urls": []})
    server_state.settings["roles"]["broker"] = True
    body = http.get("/api/federation/index", headers=admin).get_json()
    assert body["state"] == "empty" and body["source"] == "local_broker"
    server_state.broker_service.register_network({"name": "peer-net", "capabilities": {"worker_count": 2}})
    body = http.get("/api/federation/index", headers=admin).get_json()
    assert body["state"] == "ok"
    assert body["index"]["networks"][0]["network_name"] == "peer-net"


def test_ui_assets_include_index_view(isolated_server, monkeypatch):
    monkeypatch.setattr(server_state, "ROOT", ROOT)
    http = server.app.test_client()
    page = http.get("/")
    assert page.status_code == 200
    html = page.get_data(as_text=True)
    assert 'data-net-tab=' not in html
    assert 'id="bidx-card"' in html and 'id="bidx-search"' in html
    bidx_start = html.index('id="bidx-section"')
    bidx_end = html.index('</details>', bidx_start)
    assert "join" not in html[bidx_start:bidx_end].lower()
    js = http.get("/assets/app.js")
    css = http.get("/assets/app.css")
    assert js.status_code == 200 and css.status_code == 200
    assert "/api/federation/index" in js.get_data(as_text=True)
    assert "brokerIndexVisible" in js.get_data(as_text=True)
