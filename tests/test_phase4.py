"""Phase 4 tests: Broker control plane, config/CLI broker settings, federation flow, and direct artifact transfer."""
import copy
import hashlib
import json
import os
import stat
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import broker
import cli
import config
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


@pytest.fixture
def isolated_state(tmp_path, monkeypatch):
    state = tmp_path / ".tensornets"
    monkeypatch.setattr(config, "STATE", state)
    monkeypatch.setattr(config, "CONFIG", state / "config.json")
    monkeypatch.setattr(config, "CONFIG_V1_BAK", state / "config.json.v1.bak")
    monkeypatch.setattr(config, "PRESETS_DIR", state / "presets")
    monkeypatch.setattr(config, "TOKEN_FILE", state / "token")
    monkeypatch.setattr(config, "BROKER_TOKEN_FILE", state / "broker_token")
    return tmp_path


@pytest.fixture
def isolated_server(isolated_state, monkeypatch):
    run_dir = isolated_state / "run"
    run_dir.mkdir(exist_ok=True)
    monkeypatch.setattr(server_state, "RUN", run_dir)
    monkeypatch.setattr(server_state, "ROOT", isolated_state)
    cfg = config.defaults()
    cfg["network"]["bind_host"] = "127.0.0.1"
    cfg["network"]["advertise_host"] = "127.0.0.1"
    cfg["network"]["port"] = 8700
    config.save(cfg)
    monkeypatch.setattr(server_state, "settings", copy.deepcopy(cfg))
    monkeypatch.setattr(server_state, "nodes", {})
    monkeypatch.setattr(server_state, "jobs", {})
    monkeypatch.setattr(server_state, "active", {})
    monkeypatch.setattr(server_state, "curves", {})
    monkeypatch.setattr(server_state, "result", {"status": "Not merged yet."})
    monkeypatch.setattr(server_state, "active_run_id", None)
    monkeypatch.setattr(server_state, "merge_running", False)
    monkeypatch.setattr(server_state.broker_service, "networks", {})
    monkeypatch.setattr(server_state.broker_service, "runs", {})
    monkeypatch.setattr(server_state.broker_service, "leases", {})
    fed = server_federation.FederationClient()
    monkeypatch.setattr(server_state, "federation", fed)
    return server


def test_broker_config_validation_and_separate_token(isolated_state):
    tok_local = config.token()
    tok_broker = config.broker_token()
    assert tok_local != tok_broker
    assert (isolated_state / ".tensornets" / "broker_token").exists()
    mode = stat.S_IMODE(os.stat(isolated_state / ".tensornets" / "broker_token").st_mode)
    assert mode == 0o600

    cfg = config.defaults()
    assert cfg["roles"]["broker"] is False
    assert cfg["broker"]["enabled"] is False
    assert cfg["broker"]["share_capacity"] is True
    assert cfg["broker"]["max_concurrent_leases"] == 2
    assert cfg["broker"]["heartbeat_interval_s"] == 15
    assert cfg["broker"]["lease_ttl_s"] == 300
    assert cfg["broker"]["offline_timeout_s"] == 60
    assert cfg["broker"]["auto_accept_leases"] is False

    valid = config.validate_broker({
        "enabled": True,
        "urls": ["http://127.0.0.1:8710"],
        "active_index": 0,
        "token": "broker-secret-token",
        "network_name": "homelab",
        "share_capacity": True,
        "max_concurrent_leases": 4,
        "heartbeat_interval_s": 10,
        "lease_ttl_s": 120,
        "offline_timeout_s": 45,
        "auto_accept_leases": True,
    })
    assert valid["network_name"] == "homelab"
    assert config.active_broker_url({"broker": valid}) == "http://127.0.0.1:8710"

    with pytest.raises(ValueError):
        config.validate_broker({"max_concurrent_leases": -1})
    with pytest.raises(ValueError):
        config.validate_broker({"lease_ttl_s": 3})
    with pytest.raises(ValueError):
        config.validate_broker({"urls": ["ftp://bad.example"]})
    with pytest.raises(ValueError):
        config.validate_broker({"token": "bad token with spaces"})


def test_cli_and_schema_expose_broker_fields(isolated_state):
    schema = config.schema_descriptor(config.load())
    keys = {f["key"] for f in schema["fields"]}
    for expected in (
        "roles.broker",
        "broker.enabled",
        "broker.urls",
        "broker.active_index",
        "broker.token",
        "broker.network_name",
        "broker.share_capacity",
        "broker.max_concurrent_leases",
        "broker.heartbeat_interval_s",
        "broker.lease_ttl_s",
        "broker.offline_timeout_s",
        "broker.auto_accept_leases",
    ):
        assert expected in keys

    assert cli.main(["config", "set", "roles.broker", "true"]) == 0
    assert cli.main(["config", "set", "broker.enabled", "true"]) == 0
    assert cli.main(["config", "set", "broker.network_name", "lab-alpha"]) == 0
    assert cli.main(["config", "set", "broker.max_concurrent_leases", "5"]) == 0
    assert cli.main(["config", "set", "broker.auto_accept_leases", "true"]) == 0
    assert cli.main(["config", "set", "broker.urls", "http://127.0.0.1:8710"]) == 0
    assert cli.main(["config", "set", "broker.active_index", "0"]) == 0

    saved = config.load()
    assert saved["roles"]["broker"] is True
    assert saved["broker"]["enabled"] is True
    assert saved["broker"]["network_name"] == "lab-alpha"
    assert saved["broker"]["max_concurrent_leases"] == 5
    assert saved["broker"]["auto_accept_leases"] is True
    assert saved["broker"]["urls"] == ["http://127.0.0.1:8710"]
    assert saved["broker"]["active_index"] == 0


def test_standalone_broker_auth_networks_and_offline_expiry():
    clk = FakeClock()
    svc = broker.BrokerService(token="brk-tok-999", offline_timeout_s=30, lease_ttl_s=120, clock=clk)
    app = broker.create_standalone_app(svc)
    client = app.test_client()
    hdr = {"X-Broker-Token": "brk-tok-999"}

    # Auth required
    assert client.get("/api/broker/v1/networks").status_code == 403
    assert client.get("/api/broker/v1/networks", headers={"X-Broker-Token": "wrong"}).status_code == 403

    # Register two networks
    r1 = client.post(
        "/api/broker/v1/networks/register",
        headers=hdr,
        json={
            "name": "gpu-rig",
            "advertise_url": "http://10.0.0.10:8700",
            "capabilities": {"worker_count": 2, "online_workers": 2, "backends": ["cuda"], "total_vram_gb": 16.0, "total_ram_gb": 64.0},
            "share_capacity": True,
            "max_concurrent_leases": 2,
        },
    )
    assert r1.status_code == 200
    net1 = r1.get_json()["network_id"]

    r2 = client.post(
        "/api/broker/v1/networks/register",
        headers=hdr,
        json={
            "name": "laptop-cluster",
            "advertise_url": "http://10.0.0.11:8700",
            "capabilities": {"worker_count": 1, "online_workers": 1, "backends": ["cpu"], "total_vram_gb": 0.0, "total_ram_gb": 16.0},
            "share_capacity": True,
            "max_concurrent_leases": 1,
        },
    )
    assert r2.status_code == 200
    net2 = r2.get_json()["network_id"]

    listed = client.get("/api/broker/v1/networks", headers=hdr).get_json()
    assert listed["aggregate"]["online_networks"] == 2
    assert listed["aggregate"]["online_workers"] == 3
    assert listed["aggregate"]["total_vram_gb"] == 16.0
    assert listed["aggregate"]["total_ram_gb"] == 80.0
    assert listed["aggregate"]["backends"] == ["cpu", "cuda"]

    # Advance clock past offline_timeout_s for net2, heartbeat net1 only
    clk.advance(20)
    hb1 = client.post(f"/api/broker/v1/networks/{net1}/heartbeat", headers=hdr, json={})
    assert hb1.status_code == 200
    clk.advance(15)  # net1 is 15s old (online), net2 is 35s old (offline)

    listed2 = client.get("/api/broker/v1/networks", headers=hdr).get_json()
    assert listed2["aggregate"]["online_networks"] == 1
    assert listed2["aggregate"]["offline_networks"] == 1
    statuses = {n["network_id"]: n["status"] for n in listed2["networks"]}
    assert statuses[net1] == "online"
    assert statuses[net2] == "offline"


def test_broker_run_validation_matching_decline_rematch_and_artifacts():
    clk = FakeClock()
    svc = broker.BrokerService(token="brk-tok-run", offline_timeout_s=60, lease_ttl_s=120, clock=clk)
    app = broker.create_standalone_app(svc)
    client = app.test_client()
    hdr = {"X-Broker-Token": "brk-tok-run"}

    req_net = client.post(
        "/api/broker/v1/networks/register",
        headers=hdr,
        json={"name": "requester", "advertise_url": "http://10.0.0.1:8700", "share_capacity": False},
    ).get_json()["network_id"]
    helper_a = client.post(
        "/api/broker/v1/networks/register",
        headers=hdr,
        json={
            "name": "helper-a",
            "advertise_url": "http://10.0.0.2:8700",
            "capabilities": {"worker_count": 1, "online_workers": 1, "backends": ["cuda"], "total_vram_gb": 24.0, "total_ram_gb": 32.0},
            "share_capacity": True,
            "max_concurrent_leases": 2,
        },
    ).get_json()["network_id"]
    helper_b = client.post(
        "/api/broker/v1/networks/register",
        headers=hdr,
        json={
            "name": "helper-b",
            "advertise_url": "http://10.0.0.3:8700",
            "capabilities": {"worker_count": 1, "online_workers": 1, "backends": ["cuda"], "total_vram_gb": 8.0, "total_ram_gb": 16.0},
            "share_capacity": True,
            "max_concurrent_leases": 2,
        },
    ).get_json()["network_id"]

    # Invalid declarative training spec rejected
    bad_spec = copy.deepcopy(config.default_training())
    bad_spec["model"]["d_model"] = 255  # not divisible by n_heads=4
    assert client.post("/api/broker/v1/runs/request", headers=hdr, json={"training": bad_spec}).status_code == 400

    # Forbidden executable/code field rejected
    assert client.post(
        "/api/broker/v1/runs/request",
        headers=hdr,
        json={"training": config.default_training(), "code": "print('nope')"},
    ).status_code == 400

    dense_spec=copy.deepcopy(config.default_training())
    dense_spec["experts"]=[]
    dense_request=client.post("/api/broker/v1/runs/request",headers=hdr,json={"training":dense_spec,"requester_network_id":req_net})
    assert dense_request.status_code==400 and "dense" in dense_request.get_json()["error"].lower()
    # Valid run request for 1 slot
    t_spec = config.default_training()
    r = client.post(
        "/api/broker/v1/runs/request",
        headers=hdr,
        json={
            "requester_network_id": req_net,
            "training": t_spec,
            "arch_hash": config.arch_hash(t_spec),
            "requested_slots": [0],
            "resource_requirements": {"backend": "cuda", "min_vram_gb": 8.0},
        },
    )
    assert r.status_code == 201
    run = r.get_json()
    assert run["status"] == "matched"
    assert len(run["leases"]) == 1
    first_lease = run["leases"][0]
    assert first_lease["network_id"] == helper_a  # higher VRAM picked first
    assert first_lease["lease_token"]

    # helper_a declines -> automatically re-matched to helper_b
    dec = client.post(
        f"/api/broker/v1/leases/{first_lease['lease_id']}/decline",
        headers=hdr,
        json={"reason": "busy locally"},
    )
    assert dec.status_code == 200
    dec_body = dec.get_json()
    assert dec_body["lease"]["status"] == "declined"
    reassigned = dec_body["reassigned_lease"]
    assert reassigned is not None
    assert reassigned["network_id"] == helper_b

    # helper_b accepts, runs, and finishes
    acc = client.post(f"/api/broker/v1/leases/{reassigned['lease_id']}/accept", headers=hdr, json={})
    assert acc.status_code == 200
    assert acc.get_json()["lease"]["status"] == "accepted"

    st_run = client.post(
        f"/api/broker/v1/leases/{reassigned['lease_id']}/status",
        headers=hdr,
        json={"status": "running", "metrics": {"step": 50, "loss": 2.34}},
    )
    assert st_run.status_code == 200
    assert st_run.get_json()["run_status"] == "running"

    # Artifact descriptor registration: reject raw binary & forbidden bulk fields
    bin_resp = client.post(
        f"/api/broker/v1/runs/{run['run_id']}/artifacts",
        headers={**hdr, "Content-Type": "application/octet-stream"},
        data=b"raw model bytes must be rejected",
    )
    assert bin_resp.status_code == 415

    bulk_json = client.post(
        f"/api/broker/v1/runs/{run['run_id']}/artifacts",
        headers=hdr,
        json={
            "kind": "expert",
            "name": "expert0.pt",
            "url": "http://10.0.0.3:8700/api/federation/runs/r1/artifacts/expert0.pt",
            "sha256": "a" * 64,
            "size_bytes": 123,
            "data": "forbidden bulk field",
        },
    )
    assert bulk_json.status_code == 400

    # Valid metadata-only artifact descriptor succeeds
    art_resp = client.post(
        f"/api/broker/v1/runs/{run['run_id']}/artifacts",
        headers=hdr,
        json={
            "kind": "expert",
            "name": "expert0.pt",
            "url": f"http://10.0.0.1:8700/api/federation/runs/{run['run_id']}/artifacts/expert0.pt",
            "sha256": "b" * 64,
            "size_bytes": 4096,
            "source_network_id": helper_b,
        },
    )
    assert art_resp.status_code == 201
    arts = client.get(f"/api/broker/v1/runs/{run['run_id']}/artifacts", headers=hdr).get_json()
    assert len(arts["artifacts"]) == 1
    assert arts["artifacts"][0]["sha256"] == "b" * 64

    st_done = client.post(
        f"/api/broker/v1/leases/{reassigned['lease_id']}/status",
        headers=hdr,
        json={"status": "done", "metrics": {"step": 100, "loss": 1.85}},
    )
    assert st_done.status_code == 200
    assert st_done.get_json()["run_status"] == "done"

    final_run = client.get(f"/api/broker/v1/runs/{run['run_id']}", headers=hdr).get_json()
    assert final_run["status"] == "done"


def test_end_to_end_two_coordinators_one_broker_and_direct_artifact_transfer(isolated_server):
    """Two Coordinators + one Broker: Broker handles metadata only, Coordinators transfer artifacts directly with sha256."""
    broker_tok = "e2e-broker-secret-token"
    broker_svc = broker.BrokerService(token=broker_tok)
    broker_app = broker.create_standalone_app(broker_svc)
    broker_http = broker_app.test_client()

    # Track every request hitting the Broker to prove no bulk artifact bytes ever pass through it
    broker_max_body = {"bytes": 0}

    def broker_transport(method, url, payload=None, headers=None, timeout=10):
        from urllib.parse import urlsplit
        path = urlsplit(url).path
        raw = json.dumps(payload).encode("utf-8") if payload is not None else b""
        broker_max_body["bytes"] = max(broker_max_body["bytes"], len(raw))
        hdrs = dict(headers or {})
        if payload is not None:
            hdrs["Content-Type"] = "application/json"
        resp = broker_http.open(path, method=method, data=raw if payload is not None else None, headers=hdrs)
        return resp.status_code, resp.get_json()

    # Configure Coordinator A (uses isolated_server app for its direct artifact endpoint)
    server_state.settings["broker"].update({
        "enabled": True,
        "urls": ["http://broker.local:8710"],
        "active_index": 0,
        "token": broker_tok,
        "network_name": "coord-A",
        "share_capacity": False,
    })
    coord_a_client = server_federation.FederationClient(http_fn=broker_transport)
    server_state.federation = coord_a_client
    coord_a_http = server.app.test_client()

    # Coordinator A registers
    reg_a = coord_a_client.register()
    assert reg_a["network_id"]

    # Coordinator B registers directly against Broker (representing a second autonomous Coordinator)
    coord_b_reg = broker_http.post(
        "/api/broker/v1/networks/register",
        headers={"X-Broker-Token": broker_tok},
        json={
            "name": "coord-B",
            "advertise_url": "http://coord-b.local:8700",
            "capabilities": {"worker_count": 2, "online_workers": 2, "backends": ["cuda"], "total_vram_gb": 16.0, "total_ram_gb": 32.0},
            "share_capacity": True,
            "max_concurrent_leases": 2,
        },
    ).get_json()
    net_b = coord_b_reg["network_id"]

    # Coordinator A prepares a corpus artifact locally and submits a federated run request
    corpus_bytes = b"TensorNets federated corpus payload " * 1000  # ~36 KB
    corpus_sha = hashlib.sha256(corpus_bytes).hexdigest()

    run = coord_a_client.request_run(
        training=config.default_training(),
        requested_slots=[0],
    )
    run_id = run["run_id"]
    assert run["status"] == "matched"
    assert len(run["leases"]) == 1
    lease = run["leases"][0]
    assert lease["network_id"] == net_b

    # Stage corpus on Coordinator A's federation artifact dir (via local token)
    up_corpus = coord_a_http.put(
        f"/api/federation/runs/{run_id}/artifacts/corpus.txt",
        headers={"X-Token": server_state.TOKEN, "X-Artifact-Sha256": corpus_sha},
        data=corpus_bytes,
    )
    assert up_corpus.status_code == 200
    assert up_corpus.get_json()["sha256"] == corpus_sha

    # Register corpus descriptor (metadata only) on Broker
    coord_a_client.register_artifact(run_id, {
        "kind": "corpus",
        "name": "corpus.txt",
        "url": f"http://coord-a.local:8700/api/federation/runs/{run_id}/artifacts/corpus.txt",
        "sha256": corpus_sha,
        "size_bytes": len(corpus_bytes),
        "source_network_id": reg_a["network_id"],
    })

    # Coordinator B heartbeats and discovers the pending lease + scoped lease_token
    hb_b = broker_http.post(
        f"/api/broker/v1/networks/{net_b}/heartbeat",
        headers={"X-Broker-Token": broker_tok},
        json={},
    ).get_json()
    assert len(hb_b["pending_leases"]) == 1
    b_lease = hb_b["pending_leases"][0]
    lease_token = b_lease["lease_token"]
    assert b_lease["artifacts"][0]["sha256"] == corpus_sha

    # Coordinator B accepts the lease
    assert broker_http.post(
        f"/api/broker/v1/leases/{b_lease['lease_id']}/accept",
        headers={"X-Broker-Token": broker_tok},
        json={},
    ).status_code == 200

    # Coordinator B downloads corpus DIRECTLY from Coordinator A using X-Lease-Token
    # First prove missing/wrong token is rejected
    assert coord_a_http.get(f"/api/federation/runs/{run_id}/artifacts/corpus.txt").status_code == 403
    assert coord_a_http.get(
        f"/api/federation/runs/{run_id}/artifacts/corpus.txt",
        headers={"X-Lease-Token": "wrong-lease-token"},
    ).status_code == 403

    dl = coord_a_http.get(
        f"/api/federation/runs/{run_id}/artifacts/corpus.txt",
        headers={"X-Lease-Token": lease_token},
    )
    assert dl.status_code == 200
    assert dl.data == corpus_bytes
    assert dl.headers["X-Artifact-Sha256"] == corpus_sha
    assert hashlib.sha256(dl.data).hexdigest() == corpus_sha

    # Coordinator B uploads trained expert weights DIRECTLY to Coordinator A with sha256 verification
    expert_bytes = b"EXPERT_WEIGHTS_BLOB_" * 2500  # ~50 KB
    expert_sha = hashlib.sha256(expert_bytes).hexdigest()

    # Mismatched sha256 must be rejected
    bad_up = coord_a_http.put(
        f"/api/federation/runs/{run_id}/artifacts/expert0.pt",
        headers={"X-Lease-Token": lease_token, "X-Artifact-Sha256": "0" * 64},
        data=expert_bytes,
    )
    assert bad_up.status_code == 400

    good_up = coord_a_http.put(
        f"/api/federation/runs/{run_id}/artifacts/expert0.pt",
        headers={"X-Lease-Token": lease_token, "X-Artifact-Sha256": expert_sha},
        data=expert_bytes,
    )
    assert good_up.status_code == 200
    assert good_up.get_json()["sha256"] == expert_sha
    assert (server_state.RUN / run_id / "federation" / "expert0.pt").read_bytes() == expert_bytes


def test_broker_lease_ttl_expiry_and_auto_accept(isolated_server):
    clk = FakeClock()
    svc = broker.BrokerService(token="ttl-tok", offline_timeout_s=60, lease_ttl_s=30, clock=clk)
    app = broker.create_standalone_app(svc)
    b_http = app.test_client()
    hdr = {"X-Broker-Token": "ttl-tok"}

    n_req = b_http.post("/api/broker/v1/networks/register", headers=hdr, json={"name": "req", "share_capacity": False}).get_json()["network_id"]
    n_wrk = b_http.post("/api/broker/v1/networks/register", headers=hdr, json={"name": "wrk", "share_capacity": True}).get_json()["network_id"]

    run = b_http.post(
        "/api/broker/v1/runs/request",
        headers=hdr,
        json={"requester_network_id": n_req, "training": config.default_training(), "requested_slots": [0]},
    ).get_json()
    lid = run["leases"][0]["lease_id"]

    # Expire lease by advancing clock beyond lease_ttl_s
    clk.advance(35)
    acc = b_http.post(f"/api/broker/v1/leases/{lid}/accept", headers=hdr, json={})
    assert acc.status_code == 409
    r_after = b_http.get(f"/api/broker/v1/runs/{run['run_id']}", headers=hdr).get_json()
    assert r_after["leases"][0]["status"] == "expired"

    # Now test Coordinator auto_accept_leases=True via FederationClient
    from urllib.parse import urlsplit

    def b_transport(method, url, payload=None, headers=None, timeout=10):
        path = urlsplit(url).path
        raw = json.dumps(payload).encode("utf-8") if payload is not None else b""
        hdrs = dict(headers or {})
        if payload is not None:
            hdrs["Content-Type"] = "application/json"
        resp = b_http.open(path, method=method, data=raw if payload is not None else None, headers=hdrs)
        return resp.status_code, resp.get_json()

    server_state.settings["broker"].update({
        "enabled": True,
        "urls": ["http://broker.local:8710"],
        "active_index": 0,
        "token": "ttl-tok",
        "network_name": "auto-acceptor",
        "share_capacity": True,
        "max_concurrent_leases": 5,
        "auto_accept_leases": True,
    })
    fed = server_federation.FederationClient(http_fn=b_transport)
    server_state.federation = fed
    reg = fed.register()

    run2 = b_http.post(
        "/api/broker/v1/runs/request",
        headers=hdr,
        json={"requester_network_id": n_req, "training": config.default_training(), "requested_slots": [0]},
    ).get_json()
    lid2 = run2["leases"][0]["lease_id"]
    assert run2["leases"][0]["network_id"] == reg["network_id"]

    # Heartbeat triggers auto-accept
    fed.heartbeat()
    r2_after = b_http.get(f"/api/broker/v1/runs/{run2['run_id']}", headers=hdr).get_json()
    assert r2_after["leases"][0]["status"] == "accepted"
    assert r2_after["status"] == "running"


def test_coordinator_federation_panel_endpoints(isolated_server):
    # The existing federation lease protocol covers expert slots.
    server_state.settings["training"] = config.default_training()
    client = server.app.test_client()
    local_hdr = {"X-Token": server_state.TOKEN}

    # Enable broker role on this instance so it can act as local broker for panel endpoints
    assert client.post(
        "/api/roles",
        headers=local_hdr,
        json={"coordinator": True, "worker": False, "broker": True, "target": "local"},
    ).status_code == 200

    # Wire federation client transport to this Flask app's embedded broker
    from urllib.parse import urlsplit

    def self_transport(method, url, payload=None, headers=None, timeout=10):
        path = urlsplit(url).path
        raw = json.dumps(payload).encode("utf-8") if payload is not None else b""
        hdrs = dict(headers or {})
        if payload is not None:
            hdrs["Content-Type"] = "application/json"
        resp = client.open(path, method=method, data=raw if payload is not None else None, headers=hdrs)
        return resp.status_code, resp.get_json()

    server_state.federation._http = self_transport

    # Save federation config via panel endpoint
    r_cfg = client.post(
        "/api/federation/config",
        headers=local_hdr,
        json={
            "enabled": True,
            "urls": ["http://127.0.0.1:8700"],
            "active_index": 0,
            "token": server_state.BROKER_TOKEN,
            "network_name": "panel-net",
            "share_capacity": True,
            "max_concurrent_leases": 2,
        },
    )
    assert r_cfg.status_code == 200
    assert r_cfg.get_json()["broker"]["network_name"] == "panel-net"

    # Register via panel endpoint
    r_reg = client.post("/api/federation/register", headers=local_hdr, json={})
    assert r_reg.status_code == 200
    assert r_reg.get_json()["client"]["registered"] is True

    # Request run via panel endpoint (include_requester=True so single node matches)
    r_run = client.post(
        "/api/federation/runs/request",
        headers=local_hdr,
        json={"requested_slots": [0], "include_requester": True},
    )
    assert r_run.status_code == 201
    lid = r_run.get_json()["leases"][0]["lease_id"]

    # Accept lease via panel endpoint
    r_acc = client.post(f"/api/federation/leases/{lid}/accept", headers=local_hdr, json={})
    assert r_acc.status_code == 200
    assert r_acc.get_json()["lease"]["status"] == "accepted"


def test_embedded_broker_and_solo_mode_unaffected(isolated_server):
    client = server.app.test_client()
    local_hdr = {"X-Token": server_state.TOKEN}

    # Solo mode: roles.broker=False, broker.enabled=False
    assert server_state.federation.is_configured() is False
    st = client.get("/api/federation/status", headers=local_hdr)
    assert st.status_code == 200
    body = st.get_json()
    assert body["broker_role_enabled"] is False
    assert body["client"]["configured"] is False
    assert body["client"]["registered"] is False

    # Embedded broker endpoint returns 409 when roles.broker is False
    brk_disabled = client.get(
        "/api/broker/v1/networks",
        headers={"X-Broker-Token": server_state.BROKER_TOKEN},
    )
    assert brk_disabled.status_code == 409

    # Standalone Broker mode: coordinator=False, worker=False, broker=True
    r_roles = client.post(
        "/api/roles",
        headers=local_hdr,
        json={"coordinator": False, "worker": False, "broker": True, "target": "local"},
    )
    assert r_roles.status_code == 200
    assert r_roles.get_json()["roles"]["broker"] is True
    assert r_roles.get_json()["roles"]["coordinator"] is False

    # Embedded broker now responds on /api/broker/v1/* and panel /api/federation/status works even with coordinator=False
    brk_enabled = client.get(
        "/api/broker/v1/networks",
        headers={"X-Broker-Token": server_state.BROKER_TOKEN},
    )
    assert brk_enabled.status_code == 200

    st2 = client.get("/api/federation/status", headers=local_hdr)
    assert st2.status_code == 200
    assert st2.get_json()["broker_role_enabled"] is True
    assert st2.get_json()["broker_token"] == server_state.BROKER_TOKEN
