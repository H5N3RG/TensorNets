"""Phase 8 tests: Direct IP Peer Networking, Instance Radar & Firewall."""
import json
import os
import socket
import stat
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import pytest
from werkzeug.serving import make_server

import broker
import cli
import config
from tensornets.network import radar
import server
import server_state
from tensornets.network import server_workers


@pytest.fixture()
def isolated_env(tmp_path, monkeypatch):
    """Isolate config state, peers store, and server globals into tmp_path."""
    state = tmp_path / ".tensornets"
    state.mkdir(mode=0o700)
    monkeypatch.setattr(config, "STATE", state)
    monkeypatch.setattr(config, "CONFIG", state / "config.json")
    monkeypatch.setattr(config, "CONFIG_V1_BAK", state / "config.json.v1.bak")
    monkeypatch.setattr(config, "PRESETS_DIR", state / "presets")
    monkeypatch.setattr(config, "TOKEN_FILE", state / "token")
    monkeypatch.setattr(config, "BROKER_TOKEN_FILE", state / "broker_token")
    monkeypatch.setattr(config, "AGENT_AUTH_FILE", state / "agent_auth.json")
    monkeypatch.setattr(config, "PEERS_FILE", state / "peers.json")
    monkeypatch.setenv("TN_NO_LAN_RADAR", "1")

    cfg = config.defaults()
    cfg["instance"] = {"id": "tns-server000001", "name": "test-host"}
    cfg["roles"]["coordinator"] = True
    cfg["roles"]["broker"] = True
    config.save(cfg)

    monkeypatch.setattr(server_state, "settings", config.load())
    mgr = radar.RadarManager(
        peers_file=state / "peers.json",
        get_config=lambda: server_state.settings,
        save_config=config.save,
        on_outbound_approved=server_workers._on_radar_outbound_approved,
        rate_limit_enabled=False,
    )
    monkeypatch.setattr(server_state, "radar_manager", mgr)
    return tmp_path, state, mgr


def _knock_payload(inst_id="tns-peer00000001", name="worker-a", role="worker", roles=None):
    return {
        "instance_id": inst_id,
        "name": name,
        "address": "http://192.168.1.50:8700",
        "roles": roles or {"coordinator": False, "worker": True, "broker": False},
        "requested_role": role,
        "capabilities": {"backend": "cuda", "device_name": "RTX 2070 Super", "vram_gb": 8.0},
    }


def test_firewall_config_validation_and_persistence(isolated_env):
    _, state, _ = isolated_env
    cfg = config.load()
    assert cfg["instance"]["id"] == "tns-server000001"
    assert cfg["firewall"]["mode"] == "manual"
    assert cfg["firewall"]["max_peers"] == 32

    cfg["firewall"] = config.validate_firewall({
        "mode": "auto_lan",
        "max_peers": 10,
        "max_workers": 6,
        "max_coordinators": 3,
        "max_brokers": 1,
        "lan_discovery": False,
        "lan_discovery_port": 9709,
        "allowlist": ["192.168.1.0/24", "tns-trusted00001"],
        "denylist": ["203.0.113.5", "tns-blocked00001"],
    })
    config.save(cfg)
    reloaded = config.load()
    assert reloaded["firewall"]["mode"] == "auto_lan"
    assert reloaded["firewall"]["max_peers"] == 10
    assert reloaded["firewall"]["allowlist"] == ["192.168.1.0/24", "tns-trusted00001"]
    assert reloaded["firewall"]["denylist"] == ["203.0.113.5", "tns-blocked00001"]
    assert reloaded["instance"]["id"] == "tns-server000001"

    with pytest.raises(ValueError):
        config.validate_firewall({"mode": "invalid"})
    with pytest.raises(ValueError):
        config.validate_firewall({"max_peers": -1})
    with pytest.raises(ValueError):
        config.validate_firewall({"lan_discovery_port": 80})
    with pytest.raises(ValueError):
        config.validate_firewall({"allowlist": ["not a valid rule!!!"]})


def test_manual_knock_approve_one_time_claim_and_peer_auth(isolated_env):
    _, state, mgr = isolated_env
    client = server.app.test_client()
    admin_hdr = {"X-Token": server_state.TOKEN}

    # 1. Peer knocks -> pending (202)
    r = client.post("/api/radar/knock", json=_knock_payload("tns-worker111111", "gpu-box", "worker"))
    assert r.status_code == 202
    data = r.get_json()
    assert data["status"] == "pending"
    knock_id = data["knock_id"]
    poll_secret = data["poll_secret"]
    assert knock_id and poll_secret

    # peers.json has 0600 permissions
    mode = stat.S_IMODE(os.stat(state / "peers.json").st_mode)
    assert mode == 0o600

    # /api/radar/state NEVER leaks peer_secret or knock_poll_secret
    st_resp = client.get("/api/radar/state", headers=admin_hdr)
    assert st_resp.status_code == 200
    st_raw = st_resp.get_data(as_text=True)
    assert poll_secret not in st_raw
    assert "knock_poll_secret" not in st_raw
    assert "peer_secret" not in st_raw
    st_json = st_resp.get_json()
    assert st_json["counts"]["pending"] == 1

    # Poll without secret -> 403
    assert client.get(f"/api/radar/knock/{knock_id}").status_code == 403
    assert client.get(f"/api/radar/knock/{knock_id}", headers={"X-Knock-Secret": "wrong"}).status_code == 403

    # Poll while still pending -> 200 pending
    p1 = client.get(f"/api/radar/knock/{knock_id}", headers={"X-Knock-Secret": poll_secret})
    assert p1.status_code == 200
    assert p1.get_json()["status"] == "pending"

    # 2. Admin approves peer
    ap = client.post("/api/radar/peers/tns-worker111111/approve", headers=admin_hdr)
    assert ap.status_code == 200
    assert ap.get_json()["peer"]["status"] == "approved"

    # 3. Peer claims secret once with X-Knock-Secret
    claim = client.get(f"/api/radar/knock/{knock_id}", headers={"X-Knock-Secret": poll_secret})
    assert claim.status_code == 200
    cjson = claim.get_json()
    assert cjson["status"] == "approved"
    peer_secret = cjson["peer_secret"]
    assert len(peer_secret) >= 24

    # Second claim attempt fails (one-time secret claim!)
    claim2 = client.get(f"/api/radar/knock/{knock_id}", headers={"X-Knock-Secret": poll_secret})
    assert claim2.status_code in (403, 410)

    # /api/radar/state still never leaks peer_secret
    st_after = client.get("/api/radar/state", headers=admin_hdr).get_data(as_text=True)
    assert peer_secret not in st_after

    # 4. Peer authenticates to Coordinator worker endpoint AND Broker endpoint WITHOUT any manual token!
    peer_hdr = {"X-Peer-Id": "tns-worker111111", "X-Peer-Secret": peer_secret}
    hb = client.post("/api/heartbeat", json={"name": "gpu-box", "device": "cpu"}, headers=peer_hdr)
    assert hb.status_code == 200

    brk_list = client.get("/api/broker/v1/networks", headers=peer_hdr)
    assert brk_list.status_code == 200
    assert "networks" in brk_list.get_json()

    # Peer CANNOT access admin-only endpoints with peer credentials
    assert client.get("/api/radar/state", headers=peer_hdr).status_code == 403

    # 5. Revoke immediately invalidates peer credentials on both Coordinator & Broker
    rev = client.post("/api/radar/peers/tns-worker111111/revoke", headers=admin_hdr)
    assert rev.status_code == 200
    assert client.post("/api/heartbeat", json={"name": "gpu-box", "device": "cpu"}, headers=peer_hdr).status_code == 403
    assert client.get("/api/broker/v1/networks", headers=peer_hdr).status_code == 403


def test_firewall_modes_auto_lan_auto_all_closed_and_quotas(isolated_env):
    _, _, mgr = isolated_env

    # auto_lan: loopback, RFC1918, Tailscale CGNAT auto-approve; public IP -> pending
    server_state.settings["firewall"] = config.validate_firewall({"mode": "auto_lan", "max_peers": 10})
    code_lan, body_lan = mgr.evaluate_knock(_knock_payload("tns-lan00000001"), remote_ip="192.168.1.42")
    assert code_lan == 200 and body_lan["status"] == "approved" and body_lan.get("peer_secret")

    code_ts, body_ts = mgr.evaluate_knock(_knock_payload("tns-ts000000001"), remote_ip="100.88.12.34")
    assert code_ts == 200 and body_ts["status"] == "approved" and body_ts.get("peer_secret")

    code_pub, body_pub = mgr.evaluate_knock(_knock_payload("tns-pub00000001"), remote_ip="8.8.8.8")
    assert code_pub == 202 and body_pub["status"] == "pending"

    # Re-knock from already-approved peer does NOT leak peer_secret
    code_re, body_re = mgr.evaluate_knock(_knock_payload("tns-lan00000001"), remote_ip="192.168.1.42")
    assert code_re == 200 and body_re["status"] == "approved" and "peer_secret" not in body_re

    # auto_all approves public IP too
    server_state.settings["firewall"] = config.validate_firewall({"mode": "auto_all", "max_peers": 10})
    code_all, body_all = mgr.evaluate_knock(_knock_payload("tns-pub00000002"), remote_ip="8.8.4.4")
    assert code_all == 200 and body_all["status"] == "approved"

    # Quota enforcement: max_workers = 3 (we already have 3 approved workers)
    server_state.settings["firewall"] = config.validate_firewall({"mode": "auto_all", "max_peers": 10, "max_workers": 3})
    code_q, body_q = mgr.evaluate_knock(_knock_payload("tns-wrk00000004", role="worker"), remote_ip="10.0.0.9")
    assert code_q == 429 and body_q["reason"] == "quota_exceeded"

    # max_peers = 3 blocks even a broker role
    server_state.settings["firewall"] = config.validate_firewall({"mode": "auto_all", "max_peers": 3, "max_brokers": 4})
    code_q2, body_q2 = mgr.evaluate_knock(_knock_payload("tns-brk00000001", role="broker"), remote_ip="10.0.0.10")
    assert code_q2 == 429 and body_q2["reason"] == "quota_exceeded"

    # closed mode blocks all new peers with 403
    server_state.settings["firewall"] = config.validate_firewall({"mode": "closed"})
    code_cl, body_cl = mgr.evaluate_knock(_knock_payload("tns-new00000001"), remote_ip="127.0.0.1")
    assert code_cl == 403 and body_cl["reason"] == "firewall_closed"


def test_allowlist_denylist_and_ban_unban(isolated_env):
    _, _, mgr = isolated_env

    # Manual mode with allowlist CIDR & instance_id and denylist IP
    server_state.settings["firewall"] = config.validate_firewall({
        "mode": "manual",
        "allowlist": ["10.20.0.0/16", "tns-vip00000001"],
        "denylist": ["10.20.0.99", "tns-bad00000001"],
    })

    # Denylist wins over allowlist!
    c_deny_ip, b_deny_ip = mgr.evaluate_knock(_knock_payload("tns-any00000001"), remote_ip="10.20.0.99")
    assert c_deny_ip == 403 and b_deny_ip["reason"] == "denylisted"

    c_deny_id, b_deny_id = mgr.evaluate_knock(_knock_payload("tns-bad00000001"), remote_ip="10.20.0.5")
    assert c_deny_id == 403 and b_deny_id["reason"] == "denylisted"

    # Allowlist CIDR auto-approves in manual mode
    c_allow_cidr, b_allow_cidr = mgr.evaluate_knock(_knock_payload("tns-ok000000001"), remote_ip="10.20.1.5")
    assert c_allow_cidr == 200 and b_allow_cidr["status"] == "approved"
    sec = b_allow_cidr["peer_secret"]
    assert mgr.verify_peer_request("tns-ok000000001", sec)

    # Allowlist instance_id auto-approves even from public IP
    c_allow_id, b_allow_id = mgr.evaluate_knock(_knock_payload("tns-vip00000001"), remote_ip="1.1.1.1")
    assert c_allow_id == 200 and b_allow_id["status"] == "approved"

    # Ban immediately invalidates secret & rejects future knocks
    mgr.ban_peer("tns-ok000000001")
    assert not mgr.verify_peer_request("tns-ok000000001", sec)
    c_ban, b_ban = mgr.evaluate_knock(_knock_payload("tns-ok000000001"), remote_ip="10.20.1.5")
    assert c_ban == 403 and b_ban["reason"] == "banned"

    # Unban allows re-knocking
    mgr.unban_peer("tns-ok000000001")
    c_re, b_re = mgr.evaluate_knock(_knock_payload("tns-ok000000001"), remote_ip="10.20.1.5")
    assert c_re == 200 and b_re["status"] == "approved"


def test_live_http_outbound_connect_between_two_instances(tmp_path):
    """Spin up a real local HTTP server (Instance B) and connect Instance A to it over HTTP."""
    # Instance B (Broker + Coordinator) running on an ephemeral localhost port via Flask + werkzeug
    from flask import Flask, request as freq, Response as FResp

    state_b = tmp_path / "inst_b"
    state_b.mkdir(mode=0o700)
    cfg_b = config.defaults()
    cfg_b["instance"] = {"id": "tns-brokerbbbbbb", "name": "broker-b"}
    cfg_b["roles"] = {"coordinator": False, "worker": False, "broker": True, "worker_target": "local"}
    cfg_b["firewall"]["mode"] = "manual"
    mgr_b = radar.RadarManager(
        peers_file=state_b / "peers.json",
        get_config=lambda: cfg_b,
        rate_limit_enabled=False,
    )
    brk_b = broker.BrokerService(token="unused-manual-token")

    app_b = Flask("inst_b")
    broker.register_broker_routes(
        app_b,
        brk_b,
        enabled_fn=lambda: True,
        peer_auth_fn=lambda pid, psec: mgr_b.verify_peer_request(pid, psec),
    )

    @app_b.route("/api/radar/knock", methods=["POST"])
    def _b_knock():
        code, body = mgr_b.evaluate_knock(freq.get_json(force=True), remote_ip=freq.remote_addr, local_roles=cfg_b["roles"])
        return FResp(json.dumps(body), status=code, content_type="application/json")

    @app_b.route("/api/radar/knock/<kid>", methods=["GET"])
    def _b_poll(kid):
        code, body = mgr_b.poll_knock(kid, freq.headers.get("X-Knock-Secret", ""), local_roles=cfg_b["roles"])
        return FResp(json.dumps(body), status=code, content_type="application/json")

    srv = make_server("127.0.0.1", 0, app_b, threaded=True)
    port_b = srv.server_port
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    try:
        # Instance A connects to Instance B over real HTTP
        state_a = tmp_path / "inst_a"
        state_a.mkdir(mode=0o700)
        cfg_a = config.defaults()
        cfg_a["instance"] = {"id": "tns-coordaaaaaaa", "name": "coord-a"}
        cfg_a["roles"] = {"coordinator": True, "worker": True, "broker": False, "worker_target": "local"}
        linked_events = []
        mgr_a = radar.RadarManager(
            peers_file=state_a / "peers.json",
            get_config=lambda: cfg_a,
            on_outbound_approved=lambda link: linked_events.append(link),
            rate_limit_enabled=False,
        )

        # Connect using raw IP:port (no scheme, no token!)
        link = mgr_a.connect_to_peer(
            f"127.0.0.1:{port_b}",
            target_role="broker",
            local_address="http://127.0.0.1:8799",
            local_roles=cfg_a["roles"],
            start_background_poll=False,
        )
        assert link["status"] == "pending"
        assert link["target_name"] == "broker-b"

        # Instance B owner approves Instance A
        mgr_b.approve_peer("tns-coordaaaaaaa")

        # Instance A polls and claims peer_secret over real HTTP
        link2 = mgr_a.poll_outbound_link(f"127.0.0.1:{port_b}")
        assert link2["status"] == "approved"
        assert link2["resolved_role"] == "broker"
        assert len(linked_events) == 1

        # Instance A now calls Instance B's Broker register API using ONLY X-Peer-Id + X-Peer-Secret!
        peer_id, peer_secret = mgr_a.get_outbound_auth(f"http://127.0.0.1:{port_b}")
        assert peer_id == "tns-coordaaaaaaa"
        reg_req = urllib.request.Request(
            f"http://127.0.0.1:{port_b}/api/broker/v1/networks/register",
            data=json.dumps({"name": "cluster-a", "advertise_url": "http://127.0.0.1:8799"}).encode(),
            headers={
                "Content-Type": "application/json",
                "X-Peer-Id": peer_id,
                "X-Peer-Secret": peer_secret,
            },
            method="POST",
        )
        with urllib.request.urlopen(reg_req, timeout=5) as resp:
            assert resp.status == 200
            reg_data = json.loads(resp.read().decode())
            assert reg_data["network_id"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_cli_firewall_and_radar_commands(isolated_env, capsys):
    # firewall show
    rc = cli.main(["firewall", "show", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["firewall"]["mode"] == "manual"

    # firewall set
    rc2 = cli.main([
        "firewall", "set",
        "--mode", "auto_lan",
        "--max-peers", "12",
        "--max-workers", "6",
        "--lan-discovery", "off",
        "--allow-add", "192.168.10.0/24",
        "--deny-add", "203.0.113.10",
        "--json",
    ])
    assert rc2 == 0
    out2 = json.loads(capsys.readouterr().out)
    assert out2["mode"] == "auto_lan"
    assert out2["max_peers"] == 12
    assert out2["max_workers"] == 6
    assert out2["lan_discovery"] is False
    assert "192.168.10.0/24" in out2["allowlist"]
    assert "203.0.113.10" in out2["denylist"]

    # radar status (offline fallback)
    rc3 = cli.main(["radar", "status", "--url", "http://127.0.0.1:1", "--json"])
    assert rc3 == 0
    out3 = json.loads(capsys.readouterr().out)
    assert out3["firewall"]["mode"] == "auto_lan"
    assert out3["instance"]["id"] == "tns-server000001"
