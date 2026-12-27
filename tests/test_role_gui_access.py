"""Regression tests ensuring the Web GUI is reachable for every start role without weakening auth or role gating."""

import copy
import io
import json
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cli
import config
import server
import server_state


@pytest.fixture
def isolated_cli(tmp_path, monkeypatch):
    state = tmp_path / ".tensornets"
    state.mkdir()
    monkeypatch.setattr(config, "STATE", state)
    monkeypatch.setattr(config, "CONFIG", state / "config.json")
    monkeypatch.setattr(config, "TOKEN_FILE", state / "token")
    monkeypatch.setattr(config, "BROKER_TOKEN_FILE", state / "broker_token")
    monkeypatch.setattr(cli, "SERVICE_PID_FILE", state / "service.pid")
    monkeypatch.setattr(cli, "SERVICE_LOG_FILE", state / "service.log")
    monkeypatch.setattr(cli, "_systemd_unit_path", lambda: tmp_path / "no.service")
    monkeypatch.setattr(cli, "_systemd_user_available", lambda: False)
    cfg = config.defaults()
    cfg["network"]["bind_host"] = "127.0.0.1"
    cfg["network"]["advertise_host"] = "127.0.0.1"
    cfg["network"]["port"] = 8700
    config.save(cfg)
    return tmp_path


def _run_cmd_start(role=None):
    proc = mock.Mock()
    proc.pid = 5151
    proc.poll.return_value = None
    args = SimpleNamespace(role=role, host=None, port=None, foreground=False, daemon=True)
    out, err = io.StringIO(), io.StringIO()
    with mock.patch("subprocess.Popen", return_value=proc) as popen, mock.patch.object(cli.time, "sleep", return_value=None):
        with redirect_stdout(out), redirect_stderr(err):
            rc = cli.cmd_start(args)
    return rc, out.getvalue(), err.getvalue(), popen


@pytest.mark.parametrize(
    "init_role,expected_coord,expected_worker,expected_broker",
    [
        ("worker", False, True, False),
        ("broker", False, False, True),
        ("coordinator", True, True, False),
    ],
)
def test_init_then_start_launches_server_py_and_preserves_role(
    isolated_cli, init_role, expected_coord, expected_worker, expected_broker
):
    init_args = SimpleNamespace(
        non_interactive=True,
        yes=True,
        json=True,
        name=f"test-{init_role}",
        role=init_role,
        preset="laptop-cpu",
        firewall="manual",
        max_peers=8,
        device="cpu",
        host="127.0.0.1",
        port=8700,
    )
    out = io.StringIO()
    with redirect_stdout(out):
        rc_init = cli.cmd_init(init_args)
    assert rc_init == 0

    rc, start_out, start_err, popen = _run_cmd_start(role=None)
    assert rc == 0, start_err
    assert popen.called
    launched_cmd = popen.call_args[0][0]
    assert Path(launched_cmd[-1]).name == "server.py", f"Expected server.py, got {launched_cmd}"
    assert "Panel : http://127.0.0.1:8700" in start_out
    assert f"Token : {config.token()}" in start_out
    if expected_broker:
        assert f"Broker Token : {config.broker_token()}" in start_out

    saved = config.load()
    assert saved["roles"]["coordinator"] is expected_coord
    assert saved["roles"]["worker"] is expected_worker
    assert saved["roles"]["broker"] is expected_broker


def test_explicit_start_role_worker_does_not_enable_coordinator(isolated_cli):
    rc, out, err, popen = _run_cmd_start(role="worker")
    assert rc == 0, err
    assert Path(popen.call_args[0][0][-1]).name == "server.py"
    saved = config.load()
    assert saved["roles"]["coordinator"] is False
    assert saved["roles"]["worker"] is True
    assert saved["roles"]["worker_target"] == "remote"


@pytest.mark.parametrize(
    "role_label,roles",
    [
        ("worker_only", {"coordinator": False, "worker": True, "broker": False, "worker_target": "remote"}),
        ("broker_only", {"coordinator": False, "worker": False, "broker": True, "worker_target": "local"}),
        ("coordinator_only", {"coordinator": True, "worker": False, "broker": False, "worker_target": "local"}),
        ("worker_and_broker", {"coordinator": False, "worker": True, "broker": True, "worker_target": "remote"}),
        ("all_roles", {"coordinator": True, "worker": True, "broker": True, "worker_target": "local"}),
    ],
)
def test_gui_assets_and_role_gating_for_every_role_combination(monkeypatch, role_label, roles):
    orig_roles = copy.deepcopy(server_state.settings["roles"])
    monkeypatch.setitem(server_state.settings, "roles", copy.deepcopy(roles))
    try:
        client = server.app.test_client()
        hdr = {"X-Token": server_state.TOKEN}

        # 1. GUI HTML and allowlisted static assets load for every role (no 404 / unknown resource)
        r_html = client.get("/")
        assert r_html.status_code == 200, role_label
        assert b"TensorNets" in r_html.data
        assert b'id="role-mode-banner"' in r_html.data

        r_css = client.get("/assets/app.css")
        assert r_css.status_code == 200, role_label
        r_js = client.get("/assets/app.js")
        assert r_js.status_code == 200, role_label

        # 2. Authentication is never weakened for any role
        assert client.get("/api/state").status_code == 403
        assert client.get("/api/roles").status_code == 403

        # 3. Core panel read endpoints succeed for every role
        st = client.get("/api/state", headers=hdr)
        assert st.status_code == 200, role_label
        assert st.get_json()["roles"]["coordinator"] is roles["coordinator"]

        rl = client.get("/api/roles", headers=hdr)
        assert rl.status_code == 200, role_label

        hw = client.get("/api/hardware", headers=hdr)
        assert hw.status_code == 200, role_label

        cfg = client.get("/api/config", headers=hdr)
        assert cfg.status_code == 200, role_label

        lg = client.get("/api/logs", headers=hdr)
        assert lg.status_code == 200, role_label

        rd = client.get("/api/radar/state", headers=hdr)
        assert rd.status_code == 200, role_label

        fed = client.get("/api/federation/status", headers=hdr)
        assert fed.status_code == 200, role_label
        assert fed.get_json()["broker_role_enabled"] is roles["broker"]

        # 4. Embedded broker endpoints match broker role
        brk = client.get("/api/broker/v1/networks", headers={"X-Broker-Token": server_state.BROKER_TOKEN})
        assert brk.status_code == (200 if roles["broker"] else 409)

        # 5. Non-coordinator roles strictly refuse coordinator training/worker control endpoints
        if not roles["coordinator"]:
            for path, payload in (
                ("/api/start", {"type": "trunk"}),
                ("/api/worker", {"name": "w1", "slot": 0, "enabled": True}),
                ("/api/infer", {"prompt": "hi"}),
            ):
                blocked = client.post(path, headers=hdr, json=payload)
                assert blocked.status_code == 409, f"{role_label} {path} returned {blocked.status_code}"
                assert "coordinator role is disabled" in blocked.get_json().get("error", "").lower()
    finally:
        server_state.settings["roles"] = orig_roles
