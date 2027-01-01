"""Tests for the reworked Network connection model, Broker auto-activation, and UI structure."""

import copy
import json
import sys
import threading
import time
from pathlib import Path

import pytest
from flask import Flask, request
from werkzeug.serving import make_server

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import broker
import config
from tensornets.network import pairing
from tensornets.network import radar
import server
from tensornets.network import server_federation
import server_state
from tensornets.network import server_workers


@pytest.fixture
def isolated_net_server(tmp_path, monkeypatch):
    state = tmp_path / ".tensornets"
    state.mkdir()
    monkeypatch.setattr(config, "STATE", state)
    monkeypatch.setattr(config, "CONFIG", state / "config.json")
    monkeypatch.setattr(config, "TOKEN_FILE", state / "token")
    monkeypatch.setattr(config, "BROKER_TOKEN_FILE", state / "broker_token")
    monkeypatch.setattr(pairing, "PAIR_FILE", state / "worker.json")

    cfg = config.defaults()
    cfg["instance"] = {"id": "tns-coordaaaaaaa", "name": "coord-a"}
    cfg["roles"] = {"coordinator": True, "worker": True, "broker": False, "worker_target": "local"}
    cfg["network"]["bind_host"] = "127.0.0.1"
    cfg["network"]["advertise_host"] = "127.0.0.1"
    cfg["network"]["port"] = 8700
    config.save(cfg)

    orig_settings = copy.deepcopy(server_state.settings)
    orig_radar = server_state.radar_manager
    orig_fed = server_state.federation
    orig_brk = server_state.broker_service

    monkeypatch.setattr(server_state, "settings", cfg)
    mgr = radar.RadarManager(
        peers_file=state / "peers.json",
        get_config=lambda: server_state.settings,
        on_outbound_approved=server_workers._on_radar_outbound_approved,
    )
    fed = server_federation.FederationClient()
    brk = broker.BrokerService(token="test-local-broker-token")
    monkeypatch.setattr(server_state, "radar_manager", mgr)
    monkeypatch.setattr(server_state, "federation", fed)
    monkeypatch.setattr(server_state, "broker_service", brk)

    yield state, mgr, fed, brk

    mgr.stop_all_pollers()
    server_state.settings.clear()
    server_state.settings.update(orig_settings)
    server_state.radar_manager = orig_radar
    server_state.federation = orig_fed
    server_state.broker_service = orig_brk


def test_auto_detect_role_resolution_for_dual_role_remote(isolated_net_server):
    _, mgr, _, _ = isolated_net_server
    dual_remote = {"coordinator": True, "worker": True, "broker": True}
    broker_only = {"coordinator": False, "worker": False, "broker": True}
    coord_only = {"coordinator": True, "worker": True, "broker": False}

    local_coord = {"coordinator": True, "worker": True, "broker": False}
    local_worker_only = {"coordinator": False, "worker": True, "broker": False}

    # Dual-role remote: local coordinator picks broker, worker-only picks coordinator
    assert mgr._resolve_target_role("auto", dual_remote, local_roles=local_coord) == "broker"
    assert mgr._resolve_target_role("auto", dual_remote, local_roles=local_worker_only) == "coordinator"

    # Explicit target role always wins
    assert mgr._resolve_target_role("coordinator", dual_remote, local_roles=local_coord) == "coordinator"
    assert mgr._resolve_target_role("broker", dual_remote, local_roles=local_worker_only) == "broker"
    assert mgr._resolve_target_role("broker", coord_only, local_roles=local_coord) == "broker"
    assert mgr._resolve_target_role("coordinator", broker_only, local_roles=local_coord) == "coordinator"

    # Single-role remotes
    assert mgr._resolve_target_role("auto", broker_only, local_roles=local_worker_only) == "broker"
    assert mgr._resolve_target_role("auto", coord_only, local_roles=local_coord) == "coordinator"


def test_two_instance_dual_role_broker_approval_activates_index_immediately(tmp_path, isolated_net_server):
    """End-to-end local HTTP test: Coordinator connects with auto-detect to a dual-role Broker+Coordinator."""
    state_a, mgr_a, fed_a, _ = isolated_net_server

    # Spin up Instance B (Coordinator + Broker, manual approval firewall)
    state_b = tmp_path / "inst_b"
    state_b.mkdir()
    cfg_b = config.defaults()
    cfg_b["instance"] = {"id": "tns-dualbbbbbbbb", "name": "dual-broker-b"}
    cfg_b["roles"] = {"coordinator": True, "worker": True, "broker": True, "worker_target": "local"}
    cfg_b["firewall"]["mode"] = "manual"

    mgr_b = radar.RadarManager(peers_file=state_b / "peers.json", get_config=lambda: cfg_b)
    brk_b = broker.BrokerService(token="unused-manual-token-b")
    app_b = Flask("dual_broker_b")
    broker.register_broker_routes(
        app_b,
        brk_b,
        enabled_fn=lambda: bool(cfg_b["roles"]["broker"]),
        peer_auth_fn=lambda pid, psec: mgr_b.verify_peer_request(pid, psec, required_role="coordinator"),
    )

    @app_b.route("/api/radar/knock", methods=["POST"])
    def _knock():
        code, body = mgr_b.evaluate_knock(request.get_json(force=True) or {}, remote_ip=request.remote_addr or "127.0.0.1")
        return app_b.response_class(json.dumps(body), status=code, mimetype="application/json")

    @app_b.route("/api/radar/knock/<kid>", methods=["GET"])
    def _poll(kid):
        code, body = mgr_b.poll_knock(kid, request.headers.get("X-Knock-Secret", ""))
        return app_b.response_class(json.dumps(body), status=code, mimetype="application/json")

    srv_b = make_server("127.0.0.1", 0, app_b, threaded=True)
    port_b = srv_b.server_port
    url_b = f"http://127.0.0.1:{port_b}"
    t = threading.Thread(target=srv_b.serve_forever, daemon=True)
    t.start()

    try:
        # 1. Instance A knocks on dual-role B with auto-detect
        link = mgr_a.connect_to_peer(
            f"127.0.0.1:{port_b}",
            target_role="auto",
            local_address="http://127.0.0.1:8700",
            local_roles=server_state.settings["roles"],
            start_background_poll=False,
        )
        assert link["status"] == "pending"
        assert link["resolved_role"] == "broker"

        # Before approval, Broker Index explains approval_pending
        idx_pending = fed_a.broker_index_for_ui()
        assert idx_pending["state"] == "no_broker"
        assert idx_pending["reason"] == "approval_pending"

        # 2. Instance B approves Instance A
        mgr_b.approve_peer("tns-coordaaaaaaa")

        # 3. Instance A polls -> approved -> immediately enables broker!
        link2 = mgr_a.poll_outbound_link(url_b)
        assert link2["status"] == "approved"
        assert link2["resolved_role"] == "broker"
        assert server_state.settings["broker"]["enabled"] is True
        assert config.active_broker_url(server_state.settings) == url_b

        # 4. Instance A's Broker Index immediately reaches B (empty before first register, then ok after register)
        idx_empty = fed_a.broker_index_for_ui()
        assert idx_empty["state"] == "empty"
        assert idx_empty["source"] == "broker"

        reg = fed_a.register()
        assert reg.get("network_id")
        idx_ok = fed_a.broker_index_for_ui()
        assert idx_ok["state"] == "ok"
        assert len(idx_ok["index"]["networks"]) == 1

        # 5. Connections list shows it as connected Broker, no secrets leaked
        conns = server_workers.list_outbound_connections()
        assert len(conns) == 1
        assert conns[0]["url"] == url_b
        assert conns[0]["role"] == "broker"
        assert conns[0]["active"] is True
        assert conns[0]["state"] == "connected"
        peer_id, peer_secret = mgr_a.get_outbound_auth(url_b)
        assert peer_secret not in json.dumps(conns)

        # 6. Disconnect active broker -> actually disables broker and does not silently re-enable
        conns_after = server_workers.disconnect_connection(url_b)
        assert server_state.settings["broker"]["enabled"] is False
        assert conns_after[0]["active"] is False
        assert conns_after[0]["state"] == "disconnected"
        assert conns_after[0]["can_activate"] is True

        idx_disc = fed_a.broker_index_for_ui()
        assert idx_disc["state"] == "no_broker"
        assert idx_disc["reason"] == "disconnected"
        assert idx_disc["can_activate_broker"] is True
        assert server_state.settings["broker"]["enabled"] is False  # still disabled!

        # 7. One-click re-activate works
        server_workers.activate_connection(url_b)
        assert server_state.settings["broker"]["enabled"] is True
        assert fed_a.broker_index_for_ui()["state"] == "ok"
    finally:
        srv_b.shutdown()
        mgr_a.stop_all_pollers()
        mgr_b.stop_all_pollers()


def test_preexisting_approved_broker_link_not_auto_enabled_but_one_click_activatable(isolated_net_server):
    _, mgr, fed, _ = isolated_net_server
    url = "http://10.0.0.50:8710"
    mgr._data["outbound_links"][url] = {
        "key": url,
        "target_address": url,
        "target_instance_id": "tns-oldbroker123",
        "target_name": "old-broker",
        "target_role": "broker",
        "resolved_role": "broker",
        "target_roles": {"coordinator": False, "worker": False, "broker": True},
        "status": "approved",
        "peer_secret": "preexisting-secret-xyz",
        "knock_id": "",
        "knock_poll_secret": "",
        "last_error": "",
        "updated_at": time.time(),
    }
    mgr._save_store()
    server_state.settings["broker"]["enabled"] = False
    server_state.settings["broker"]["urls"] = []

    http = server.app.test_client()
    hdr = {"X-Token": server_state.TOKEN}

    # Auth required
    assert http.get("/api/connections").status_code == 403

    # Listing does not silently enable federation
    res = http.get("/api/connections", headers=hdr)
    assert res.status_code == 200
    body = res.get_json()
    assert server_state.settings["broker"]["enabled"] is False
    assert "preexisting-secret-xyz" not in json.dumps(body)
    assert len(body["connections"]) == 1
    c = body["connections"][0]
    assert c["url"] == url
    assert c["role"] == "broker"
    assert c["state"] == "disconnected"
    assert c["can_activate"] is True
    assert c["has_credentials"] is True

    # Index reports disconnected + can_activate_broker=True
    idx = http.get("/api/federation/index", headers=hdr).get_json()
    assert idx["state"] == "no_broker"
    assert idx["reason"] == "disconnected"
    assert idx["can_activate_broker"] is True

    # One-click activate via API
    act = http.post("/api/connections/activate", headers=hdr, json={"url": url})
    assert act.status_code == 200
    assert server_state.settings["broker"]["enabled"] is True
    assert config.active_broker_url(server_state.settings) == url


def test_switch_connection_role_and_apply_network_preserves_broker_urls(isolated_net_server):
    _, mgr, _, _ = isolated_net_server
    url = "http://192.168.1.99:8700"
    mgr._data["outbound_links"][url] = {
        "key": url,
        "target_address": url,
        "target_instance_id": "tns-dual99999999",
        "target_name": "dual-peer",
        "target_role": "broker",
        "resolved_role": "broker",
        "target_roles": {"coordinator": True, "worker": True, "broker": True},
        "status": "approved",
        "peer_secret": "dual-secret-abc",
        "knock_id": "",
        "knock_poll_secret": "",
        "last_error": "",
        "updated_at": time.time(),
    }
    mgr._save_store()
    server_workers.activate_connection(url, role="broker")
    assert server_state.settings["broker"]["enabled"] is True

    http = server.app.test_client()
    hdr = {"X-Token": server_state.TOKEN}

    # Saving bind/port without masterservers MUST preserve broker URLs and enabled state
    cfg_resp = http.post("/api/config", headers=hdr, json={
        "bind_host": "0.0.0.0",
        "port": 8700,
        "advertise_host": "127.0.0.1",
        "wan_ip": "",
    })
    assert cfg_resp.status_code == 200
    assert server_state.settings["broker"]["enabled"] is True
    assert config.active_broker_url(server_state.settings) == url

    # Switch role from broker -> coordinator
    sw = http.post("/api/connections/switch-role", headers=hdr, json={"url": url, "role": "coordinator"})
    assert sw.status_code == 200
    assert server_state.settings["broker"]["enabled"] is False
    assert server_state.settings["remote_address"] == "192.168.1.99:8700"
    assert server_state.settings["roles"]["worker_target"] == "remote"

    # Switch back from coordinator -> broker
    sw2 = http.post("/api/connections/switch-role", headers=hdr, json={"url": url, "role": "broker"})
    assert sw2.status_code == 200
    assert server_state.settings["broker"]["enabled"] is True
    assert config.active_broker_url(server_state.settings) == url
    assert server_state.settings["remote_address"] == ""
    assert server_state.settings["roles"]["worker_target"] == "local"

    # Disconnect with remove=True deletes it completely
    disc = http.post("/api/connections/disconnect", headers=hdr, json={"url": url, "remove": True})
    assert disc.status_code == 200
    assert server_state.settings["broker"]["enabled"] is False
    assert server_state.settings["broker"]["urls"] == []
    assert disc.get_json()["connections"] == []


def test_network_ui_single_page_two_column_structure(isolated_net_server, monkeypatch):
    monkeypatch.setattr(server_state, "ROOT", ROOT)
    http = server.app.test_client()
    html = http.get("/").get_data(as_text=True)
    js = http.get("/assets/app.js").get_data(as_text=True)
    css = http.get("/assets/app.css").get_data(as_text=True)

    # One workspace with explicit Broker board and retained direct connections
    net_html = html[html.index('id="page-network"'):html.index('id="page-data"')]
    assert 'role="tablist"' not in net_html
    assert 'data-network-view="broker"' in net_html and 'data-network-view="local"' in net_html
    assert 'class="net-split"' in net_html and '.net-split' in css

    # Two stable cards; all three role switches share one form.
    assert 'class="card network-local"' in net_html
    assert 'class="card network-nodes"' in net_html
    for role in ("worker", "coordinator", "broker"):
        assert f'id="role-{role}" type="checkbox" role="switch"' in net_html
        assert f'id="network-{role}-fields"' in net_html
    for id_ in ("roles-form", "nodes", "hardware-audit-card", "node-connect-form",
                "node-connect-role", "broker-connections-list", "coord-connections-list",
                "bidx-section", "fed-broker-card", "radar-discovered-list",
                "radar-pending-list", "radar-approved-list", "open-firewall-btn",
                "open-address-btn", "dialog-firewall", "dialog-address"):
        assert net_html.count(f'id="{id_}"') == 1

    # Removed duplicate / stale controls.
    for id_ in ("page-workers", "page-instance", "fed-enabled", "masters", "master-index",
                "remote-coordinator-card", "remote-coordinator-link-card",
                "coord-connect-form", "broker-connect-form"):
        assert f'id="{id_}"' not in html
    assert 'data-page="instance"' not in html
    assert 'data-page="workers"' not in html
    assert 'Edit roles' not in html

    # Tokens live inside a collapsed <details> under Address & ports
    assert '<details id="security-advanced-tokens"' in net_html
    assert '<details id="security-advanced-tokens" open' not in net_html
    adv_html = net_html[net_html.index('id="security-advanced-tokens"'):]
    assert 'id="fed-broker-token"' in adv_html
    assert 'id="adv-broker-token-form"' in adv_html
    assert 'id="remote-form"' in adv_html

    # Fresh-state form syncing without stale one-shot locks
    assert "fedFormLoaded" not in js
    assert "radarFwLoaded" not in js
    assert "isEditingForm" in js
    assert "/api/connections/activate" in js
    assert "/api/connections/switch-role" in js
    assert "/api/connections/disconnect" in js
