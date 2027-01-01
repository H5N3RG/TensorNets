"""Regression tests for local worker visibility, Radar-approved workers in Panel, and LAN Radar."""

import io
import json
import os
import re
import socket
import tempfile
import threading
import time
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import cli
import config
from tensornets.network import radar
import server
import server_state
from tensornets.network import server_workers


class TestLocalWorkerAndRadarPanel(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self._orig_state = config.STATE
        self._orig_config = config.CONFIG
        self._orig_token = config.TOKEN_FILE
        self._orig_broker_token = config.BROKER_TOKEN_FILE
        self._orig_peers = config.PEERS_FILE
        self._orig_settings = dict(server_state.settings)
        self._orig_nodes = dict(server_state.nodes)
        self._orig_active = dict(server_state.active)
        self._orig_jobs = dict(server_state.jobs)
        self._orig_active_addr = dict(server_state.active_address)
        self._orig_radar_mgr = server_state.radar_manager

        config.STATE = self.tmp / ".tensornets"
        config.CONFIG = config.STATE / "config.json"
        config.TOKEN_FILE = config.STATE / "token"
        config.BROKER_TOKEN_FILE = config.STATE / "broker_token"
        config.PEERS_FILE = config.STATE / "peers.json"
        config.ensure_state()

        cfg = config.defaults()
        cfg["roles"] = {
            "coordinator": True,
            "worker": True,
            "broker": False,
            "worker_target": "local",
        }
        cfg["firewall"] = config.default_firewall()
        config.save(cfg)

        server_state.settings.clear()
        server_state.settings.update(cfg)
        server_state.nodes.clear()
        server_state.active.clear()
        server_state.jobs.clear()
        server_state.active_address.update({"bind_host": "127.0.0.1", "port": 8700})

        server_state.radar_manager = radar.RadarManager(
            peers_file=config.PEERS_FILE,
            get_config=lambda: dict(server_state.settings),
            save_config=config.save,
            on_event=lambda *_a, **_k: None,
            on_outbound_approved=server_workers._on_radar_outbound_approved,
            on_inbound_changed=server_workers._sync_radar_peer_worker,
            rate_limit_enabled=False,
        )
        self.client = server.app.test_client()
        self.admin_hdr = {"X-Token": server_state.TOKEN}

    def tearDown(self):
        server_state.radar_manager.stop_all_pollers()
        server_state.radar_manager = self._orig_radar_mgr
        server_state.settings.clear()
        server_state.settings.update(self._orig_settings)
        server_state.nodes.clear()
        server_state.nodes.update(self._orig_nodes)
        server_state.active.clear()
        server_state.active.update(self._orig_active)
        server_state.jobs.clear()
        server_state.jobs.update(self._orig_jobs)
        server_state.active_address.clear()
        server_state.active_address.update(self._orig_active_addr)
        config.STATE = self._orig_state
        config.CONFIG = self._orig_config
        config.TOKEN_FILE = self._orig_token
        config.BROKER_TOKEN_FILE = self._orig_broker_token
        config.PEERS_FILE = self._orig_peers
        self._tmp.cleanup()

    def test_cmd_start_role_coordinator_reconciles_stale_worker_config(self):
        # Simulate user having initialized as worker-only first (coordinator=False, worker_target="remote")
        cfg = config.load()
        cfg["roles"] = {
            "coordinator": False,
            "worker": True,
            "broker": False,
            "worker_target": "remote",
        }
        cfg["remote_address"] = ""
        config.save(cfg)

        fake_proc = mock.MagicMock()
        fake_proc.pid = 424242
        fake_proc.poll.return_value = None

        args = types.SimpleNamespace(role="coordinator", host="127.0.0.1", port=8700, foreground=False)
        with mock.patch("subprocess.Popen", return_value=fake_proc), \
             mock.patch.object(cli, "_systemd_user_available", return_value=False), \
             mock.patch.object(cli, "_read_service_pid", return_value=None), \
             mock.patch.object(cli, "SERVICE_PID_FILE", self.tmp / "service.pid"), \
             mock.patch.object(cli, "SERVICE_LOG_FILE", self.tmp / "service.log"), \
             mock.patch("time.sleep"):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.cmd_start(args)

        self.assertEqual(rc, 0)
        reloaded = config.load()
        self.assertTrue(reloaded["roles"]["coordinator"])
        self.assertTrue(reloaded["roles"]["worker"])
        self.assertEqual(reloaded["roles"]["worker_target"], "local")
        self.assertEqual(reloaded["network"]["bind_host"], "127.0.0.1")

    def test_local_worker_registered_immediately_on_roles_and_wizard(self):
        self.assertNotIn(server_state.local_worker_name, server_state.settings["workers"])
        r = self.client.post(
            "/api/roles",
            data=json.dumps({
                "coordinator": True,
                "worker": True,
                "broker": False,
                "worker_target": "local",
                "device": "cpu",
            }),
            headers=self.admin_hdr,
        )
        self.assertEqual(r.status_code, 200)
        st = self.client.get("/api/state", headers=self.admin_hdr).get_json()
        self.assertIn(server_state.local_worker_name, st["nodes"])
        lw = st["nodes"][server_state.local_worker_name]
        self.assertTrue(lw.get("local_worker"))
        self.assertIn("capabilities", lw)

    def test_approved_radar_worker_appears_in_panel_and_revocation_removes_it(self):
        # 1. Remote worker knocks under manual firewall mode -> pending
        knock_payload = {
            "instance_id": "tns-worker001",
            "name": "gpu-box",
            "address": "http://192.168.1.42:8700",
            "roles": {"coordinator": False, "worker": True, "broker": False},
            "requested_role": "worker",
            "capabilities": {"backend": "cuda", "device_name": "RTX 4090", "vram_gb": 24},
        }
        kr = self.client.post(
            "/api/radar/knock",
            data=json.dumps(knock_payload),
            environ_base={"REMOTE_ADDR": "192.168.1.42"},
        )
        self.assertEqual(kr.status_code, 202)
        knock_data = kr.get_json()

        # Before approval, not in /api/state nodes
        st0 = self.client.get("/api/state", headers=self.admin_hdr).get_json()
        self.assertNotIn("gpu-box", st0["nodes"])

        # 2. Approve via Radar API -> must appear IMMEDIATELY in /api/state nodes!
        ar = self.client.post("/api/radar/peers/tns-worker001/approve", data="{}", headers=self.admin_hdr)
        self.assertEqual(ar.status_code, 200)

        st1 = self.client.get("/api/state", headers=self.admin_hdr).get_json()
        self.assertIn("gpu-box", st1["nodes"])
        w = st1["nodes"]["gpu-box"]
        self.assertTrue(w.get("radar_approved"))
        self.assertEqual(w.get("peer_id"), "tns-worker001")
        self.assertEqual(w.get("endpoint"), "192.168.1.42:8700")
        self.assertEqual(w.get("capabilities", {}).get("backend"), "cuda")

        # 3. Worker claims secret and polls /api/poll with X-Peer-Id -> flips online without duplicate!
        claim = self.client.get(
            f"/api/radar/knock/{knock_data['knock_id']}",
            headers={"X-Knock-Secret": knock_data["poll_secret"]},
        )
        self.assertEqual(claim.status_code, 200)
        psec = claim.get_json()["peer_secret"]

        poll = self.client.post(
            "/api/poll",
            data=json.dumps({"name": "gpu-box-alt", "device": "cuda:0", "protocol": 3}),
            headers={"X-Peer-Id": "tns-worker001", "X-Peer-Secret": psec},
        )
        self.assertEqual(poll.status_code, 200)
        st2 = self.client.get("/api/state", headers=self.admin_hdr).get_json()
        self.assertIn("gpu-box", st2["nodes"])
        self.assertNotIn("gpu-box-alt", st2["nodes"])
        self.assertTrue(st2["nodes"]["gpu-box"]["online"])

        # 4. Revoking peer removes idle worker from panel roster
        rv = self.client.post("/api/radar/peers/tns-worker001/revoke", data="{}", headers=self.admin_hdr)
        self.assertEqual(rv.status_code, 200)
        st3 = self.client.get("/api/state", headers=self.admin_hdr).get_json()
        self.assertNotIn("gpu-box", st3["nodes"])

    def test_auto_approved_radar_worker_appears_in_panel_immediately(self):
        # Switch firewall to auto_lan
        fr = self.client.post("/api/radar/firewall", data=json.dumps({"mode": "auto_lan"}), headers=self.admin_hdr)
        self.assertEqual(fr.status_code, 200)

        kr = self.client.post(
            "/api/radar/knock",
            data=json.dumps({
                "instance_id": "tns-autowrk1",
                "name": "lan-worker",
                "address": "http://192.168.1.55:8700",
                "roles": {"worker": True},
                "requested_role": "worker",
                "capabilities": {"backend": "cpu", "ram_gb": 16},
            }),
            environ_base={"REMOTE_ADDR": "192.168.1.55"},
        )
        self.assertEqual(kr.status_code, 200)
        st = self.client.get("/api/state", headers=self.admin_hdr).get_json()
        self.assertIn("lan-worker", st["nodes"])
        self.assertTrue(st["nodes"]["lan-worker"]["radar_approved"])

    def test_radar_state_exposes_lan_radar_status_and_loopback_warning(self):
        server_state.active_address.update({"bind_host": "127.0.0.1", "port": 8700})
        r1 = self.client.get("/api/radar/state?scan=1", headers=self.admin_hdr)
        self.assertEqual(r1.status_code, 200)
        d1 = r1.get_json()
        self.assertIn("lan_radar", d1)
        self.assertEqual(d1["bind_host"], "127.0.0.1")
        self.assertTrue(d1["loopback_only"])

        server_state.active_address.update({"bind_host": "0.0.0.0", "port": 8700})
        r2 = self.client.get("/api/radar/state", headers=self.admin_hdr)
        self.assertEqual(r2.status_code, 200)
        d2 = r2.get_json()
        self.assertFalse(d2["loopback_only"])

    def test_lan_radar_broadcast_and_status(self):
        lr = radar.LanRadar(
            lambda: {
                "instance_id": "tns-local123",
                "name": "test-host",
                "port": 8700,
                "roles": {"coordinator": True, "worker": True, "broker": False},
                "capabilities": {"backend": "cpu"},
            },
            port=0,
        )
        # Verify status works cleanly before start and after start/broadcast_now/stop
        st0 = lr.status()
        self.assertFalse(st0["running"])
        started = lr.start(port=0)
        try:
            self.assertTrue(started)
            self.assertTrue(lr.status()["running"])
            lr.broadcast_now()
        finally:
            lr.stop()
        self.assertFalse(lr.status()["running"])

    def test_ui_html_has_no_missing_dom_ids(self):
        html = (config.ROOT / "ui.html").read_text(encoding="utf-8")
        html_ids = set(re.findall(r'\bid=["\']([^"\']+)["\']', html))
        script = (config.ROOT / "assets" / "app.js").read_text(encoding="utf-8")
        self.assertGreater(len(script), 100)
        referenced = set(re.findall(r"\$\(['\"]([A-Za-z0-9_-]+)['\"]\)", script))
        missing = sorted(referenced - html_ids)
        self.assertEqual(missing, [], f"Missing DOM IDs in ui.html: {missing}")


if __name__ == "__main__":
    unittest.main()
