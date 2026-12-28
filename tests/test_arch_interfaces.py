"""One coordinator contract for architecture operations over CLI and agent."""
import json
import shlex
import threading
import time

import pytest
from flask import Flask, jsonify, request
from werkzeug.serving import make_server

import agent
import agent_tns
import cli
import config
import server_agent
import server_state


SPEC = {
    "schema_version": 1,
    "backend": "tns-native",
    "topology": "trunk-expert",
    "model": {"arch_type": "custom", "d_model": 128, "n_layers": 2, "components": {"normalization": "rmsnorm"}},
    "experts": [{"name": "a", "width": 64}],
    "tokenizer": {"type": "byte", "vocab_size": 256},
}


def command(action, *args):
    return shlex.join(("tns", "arch", action, *args))


@pytest.mark.parametrize("action,args,mode", [
    ("list", (), "read"),
    ("inspect", (), "read"),
    ("validate", ("demo",), "read"),
    ("resolve", ("demo",), "read"),
    ("estimate", ("demo",), "read"),
    ("export", ("demo",), "read"),
    ("plan", ("demo",), "read"),
    ("create", ("demo", "--spec", json.dumps(SPEC)), "write"),
    ("import", ("demo", "--spec", '{"model_type":"qwen2","hidden_size":128}'), "write"),
    ("edit", ("demo", "--spec", json.dumps(SPEC)), "write"),
    ("use", ("demo",), "write"),
])
def test_arch_registry_classification(action, args, mode):
    raw = command(action, *args)
    classified = agent_tns.classify_tns_command(raw)
    assert classified["valid"]
    assert classified["mode"] == mode
    canonical = agent_tns.canonical_arch_action(action)
    assert classified["command_id"] == f"arch {canonical}"
    assert f"tns arch {action}" in agent_tns.build_tns_manual("arch")
    payload = agent_tns.parse_tns_command(raw)["args"]
    assert payload["action"] == canonical
    if args:
        assert payload["id"] == "demo"
    if "--spec" in args:
        assert payload["spec"] == json.loads(args[-1])
    assert f"arch {canonical}" in server_agent._TNS_HANDLERS
    if action != canonical:
        assert f"arch {action}" not in server_agent._TNS_HANDLERS


@pytest.mark.parametrize("raw", [
    "tns arch list unexpected",
    "tns arch inspect --file /etc/passwd",
    "tns arch import x --file /etc/passwd",
    "tns arch validate --spec '@file.json'",
    "tns arch estimate --spec '[]'",
    "tns arch estimate --spec '{broken'",
    "tns arch estimate --spec '{\"value\":NaN}'",
    "tns arch inspect x --spec '{}'",
    "tns arch use",
    "tns arch create x",
    "tns arch create --spec '{}'",
    "tns arch edit x --spec '{}' --specs '{}'",
    "tns arch create x --spec '{}'; touch /tmp/should-not-exist",
    "tns arch list && tns arch use x",
])
def test_arch_rejects_unsafe_or_ambiguous_commands(raw):
    classified = agent_tns.classify_tns_command(raw)
    assert not classified["valid"]
    assert classified["mode"] == "write"


def test_long_declarative_architecture_is_supported_and_bounded():
    spec = {**SPEC, "experts": [{"name": "e" * 60, "width": 64} for _ in range(64)]}
    raw = command("validate", "--spec", json.dumps(spec))
    assert len(raw) > 4096
    # Core, not the parser, is responsible for semantic size/name limits.
    assert agent_tns.parse_tns_command(raw)["args"]["spec"] == spec
    assert not agent_tns.classify_tns_command(command("validate", "--spec", json.dumps({"x": "a" * 70000})))["valid"]
    assert not agent_tns.classify_tns_command("tns status " + "x" * 5000)["valid"]


@pytest.fixture
def architecture_api(monkeypatch):
    app = Flask("arch-interface-test")
    received = []
    secret = "local-coordinator-token-12345"
    monkeypatch.setattr(server_state, "TOKEN", secret)
    monkeypatch.setenv("TN_TOKEN", secret)
    monkeypatch.setattr(cli.config, "load", lambda: {"network": {"port": 8700}})
    monkeypatch.setattr(server_agent, "_flask_app", app)

    @app.post("/api/arch")
    def arch():
        assert request.headers.get("X-Token") == secret
        payload = request.get_json()
        received.append(payload)
        if payload.get("spec", {}).get("bad_shape"):
            return jsonify(error=f"Shape mismatch; d_model must be divisible by n_heads. {secret}"), 422
        if payload["action"] == "list":
            return jsonify(profiles=[{"id": "native-modern", "trainable": True}], saved=[], components={}, active=SPEC)
        return jsonify(
            valid=True, spec=payload.get("spec", SPEC), manifest={"manifest_sha256": "manifest", "architecture_hash": "hash"},
            estimate={"trunk": 123, "experts": [64], "router": 5, "total": 192},
            plan={"trainable": True, "strategy": "trunk-expert", "stages": [{"id": "trunk", "type": "trunk"}]},
        )

    http = make_server("127.0.0.1", 0, app)
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    try:
        yield received, f"http://127.0.0.1:{http.server_port}", secret
    finally:
        http.shutdown()
        thread.join(timeout=3)
        http.server_close()


@pytest.mark.parametrize("action,args", [
    ("list", ()),
    ("inspect", ()),
    ("create", ("demo", "--spec", json.dumps(SPEC))),
    ("import", ("demo", "--spec", '{"model_type":"qwen2","hidden_size":256,"num_hidden_layers":3}')),
    ("edit", ("demo", "--spec", json.dumps(SPEC))),
    ("validate", ("--spec", json.dumps(SPEC))),
    ("resolve", ("demo",)),
    ("estimate", ("demo",)),
    ("export", ("demo",)),
    ("plan", ("demo",)),
    ("use", ("--spec", json.dumps(SPEC))),
])
def test_cli_and_actual_agent_http_handler_use_same_payload(action, args, architecture_api, capsys):
    requests, url, _ = architecture_api
    expected = agent_tns.parse_tns_command(command(action, *args))["args"]
    assert cli.main(["arch", action, *args, "--url", url, "--json"]) == 0
    cli_result = json.loads(capsys.readouterr().out)
    harness_result = server_agent._agent_tool_tns({"command": command(action, *args)})
    assert requests == [expected, expected]
    if action == "export":
        assert cli_result == harness_result["spec"]
    else:
        assert cli_result == harness_result


def test_cli_export_file_roundtrip_never_sends_file_path(architecture_api, capsys, tmp_path):
    requests, url, _ = architecture_api
    path = tmp_path / "draft.json"
    assert cli.main(["arch", "export", "native-modern", "--url", url]) == 0
    path.write_text(capsys.readouterr().out, encoding="utf-8")
    assert cli.main(["arch", "import", "test-copy", "--file", str(path), "--url", url]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["spec"] == SPEC
    assert requests[-1] == {"action": "create", "id": "test-copy", "spec": SPEC}
    assert str(path) not in json.dumps(requests)


def test_cli_and_agent_preserve_redacted_api_error(architecture_api, capsys):
    requests, url, secret = architecture_api
    bad_spec = '{"bad_shape":true}'
    assert cli.main(["arch", "validate", "--spec", bad_spec, "--url", url]) == 1
    error = capsys.readouterr().err
    assert "Shape mismatch" in error
    assert secret not in error
    with pytest.raises(RuntimeError, match="Shape mismatch") as exc:
        server_agent._agent_tool_tns({"command": command("validate", "--spec", bad_spec)})
    assert secret not in str(exc.value)
    assert len(requests) == 2


def test_cli_rejects_invalid_json_and_selectors_before_request(architecture_api, capsys, tmp_path):
    requests, url, _ = architecture_api
    path = tmp_path / "broken.json"
    path.write_text("[not an object]", encoding="utf-8")
    assert cli.main(["arch", "import", "bad", "--file", str(path), "--url", url]) == 1
    assert "Invalid architecture JSON" in capsys.readouterr().err
    assert cli.main(["arch", "validate", "demo", "--spec", "{}", "--url", url]) == 1
    assert "either" in capsys.readouterr().err
    assert requests == []


def test_arch_writes_are_approval_gated_in_real_harness(architecture_api, monkeypatch, tmp_path):
    received, _, _ = architecture_api
    settings = config.defaults()
    settings["providers"] = [{"name": "mock", "type": "openai_compatible",
                              "base_url": "http://127.0.0.1:9/v1", "model": "mock-model"}]
    h = agent.AgentHarness(lambda: settings, {"tns": server_agent._agent_tool_tns},
                           sessions_dir=tmp_path)
    commands = [
        {"content": "", "tool_calls": [{"id": "call_read", "name": "tns",
                                         "arguments": {"command": command("validate", "--spec", json.dumps(SPEC))}}]},
        {"content": "", "tool_calls": [{"id": "call_write", "name": "tns",
                                         "arguments": {"command": command("use", "demo")}}]},
        {"content": "Applied.", "tool_calls": []},
    ]
    def respond(*args, **kwargs):
        return commands.pop(0)
    monkeypatch.setattr(agent, "call_provider", respond)
    sid = h.create_session(provider="mock", autonomy_mode="ask")["id"]
    h.send_message(sid, "Validate and activate.")
    def wait(status):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            value = h.get_session(sid)
            if value["status"] == status:
                return value
            assert value["status"] != "error", value["error"]
            time.sleep(.02)
        pytest.fail(f"Session did not reach {status}: {h.get_session(sid)}")
    s = wait("awaiting_approval")
    assert received == [{"action": "inspect", "spec": SPEC}]
    assert s["pending_approval"]["command"] == "tns arch use demo"
    h.approve_tool(sid, True, approval_id=s["pending_approval"]["approval_id"])
    done = wait("idle")
    assert received[-1] == {"action": "use", "id": "demo"}
    assert done["messages"][-1]["content"] == "Applied."
