"""Explicit acquisition selection shares the existing manifest and lease engine."""
import hashlib
import json
import time

import pytest

import corpus_builder as cb
from tensornets.network.worker_pool import configured_names, select_names, validate_names
from test_corpus_builder import Origin, factory


def test_ordered_worker_pool_contract():
    assert select_names([], ["B", "A"]) == ["B", "A"]
    assert select_names(["local", "B"], ["B", "L", "other"], local_name="L") == ["L", "B"]
    assert select_names(["missing"], ["other"]) == []
    for invalid in ("A", ["A", "A"], ["auto"], [""], [False], ["A\n"]):
        with pytest.raises(ValueError):
            validate_names(invalid)
    with pytest.raises(ValueError, match="duplicate"):
        configured_names(["local", "L"], local_name="L")


def test_pool_acquisition_resume_api(tmp_path, monkeypatch):
    import config
    import corpus_store
    import corpus_worker
    import prepared_peer
    import server
    import server_corpus as sc
    import server_state as st

    coord = tmp_path / "coord"
    coord.mkdir()
    folder = coord / ".tensornets"
    folder.mkdir()
    cfg = config.defaults()
    cfg["roles"]["coordinator"] = True
    cfg["workers"] = {name: {"enabled": name != "Disabled", "slot": None}
                      for name in ("A", "B", "Outside", "Disabled")}
    for attr, path in {"ROOT": coord, "STATE": folder, "CONFIG": folder / "config.json",
                       "CONFIG_V1_BAK": folder / "config.json.v1.bak",
                       "PRESETS_DIR": folder / "presets"}.items():
        monkeypatch.setattr(config, attr, path)
    config.save(cfg)
    monkeypatch.setattr(st, "ROOT", coord)
    monkeypatch.setattr(st, "RUN", coord / "run")
    monkeypatch.setattr(st, "settings", cfg)
    monkeypatch.setattr(st, "nodes", {})
    monkeypatch.setattr(st, "jobs", {})
    monkeypatch.setattr(st, "active", {})
    monkeypatch.setattr(st, "pipeline", None)
    monkeypatch.setattr(st, "merge_running", False)
    monkeypatch.setattr(sc, "_active", {})
    monkeypatch.setattr(sc, "_peers", {})
    root = "https://catalog.example.org"
    manifest = root + "/urls.txt"
    objects = {root + "/a.txt": b"a" * 4096, root + "/b.txt": b"b" * 4096}
    objects[manifest] = "".join(
        f"{url} {hashlib.sha256(raw).hexdigest()} {len(raw)}\n"
        for url, raw in objects.items()
    ).encode()
    origin = Origin(objects)
    real_plan = sc.discover_plan
    monkeypatch.setattr(sc, "discover_plan", lambda spec: real_plan(spec, fetcher_factory=factory(origin)))
    client = server.app.test_client()
    headers = {"X-Token": st.TOKEN}
    peers = {n: prepared_peer.Peer("http://127.0.0.1:8700", tmp_path / n / ".tensornets")
             for n in ("A", "B", "Outside")}
    def request(path, body):
        with server.app.test_client() as c:
            r = c.post(path, headers=headers, json=body)
            assert r.status_code == 200, r.data
            return r.data
    def poll(name):
        return json.loads(request("/api/poll",
            {"name": name, "protocol": corpus_store.ORIGINAL_PROTOCOL,
             "device": "cpu", "corpus_peer": peers[name].advertise()}))["corpus_job"]
    source = json.loads(request("/api/data/sources", {"action": "set", "source": {
        "id": "test-pool", "name": "Test pool", "manifest_url": manifest}}))
    # Existing registry route may expose the saved row directly or nested.
    row = source.get("source", source)
    def start(spec):
        return client.post("/api/data/builder", headers=headers, json={"action": "start",
            "source_id": row["id"], "source_revision": row["revision"], "spec": spec})
    for invalid in (["Disabled"], ["Missing"], ["A", "A"], ["auto"]):
        assert start({"workers": invalid}).status_code == 400
    assert start({"workers": ["A"], "worker": "B"}).status_code == 400
    r = start({"workers": ["A", "B"], "target_bytes": 8192, "max_download_bytes": 2 * cb.CHUNK})
    assert r.status_code == 200, r.data
    jid = r.json["id"]
    deadline = time.monotonic() + 10
    while sc.status(jid)["phase"] != "waiting_workers" and time.monotonic() < deadline:
        time.sleep(.025)
    assert sc.status(jid)["workers"] == ["A", "B"]
    assert len(sc.status(jid)["tasks"]) == 2  # explicit pool parallelizes small budget
    assert poll("Outside") is None
    a, b = poll("A"), poll("B")
    assert a and b and a["task_id"] != b["task_id"]
    assert "workers" not in a["spec"]  # existing worker protocol unchanged
    assert sum(x["spec"]["target_bytes"] for x in (a, b)) == 8192
    assert sum(x["spec"]["max_download_bytes"] for x in (a, b)) == 2 * cb.CHUNK
    corpus_worker.run(a, peers["A"], request, fetcher_factory=factory(origin))
    assert poll("Outside") is None
    assert sc.status(jid)["files_done"] == 1
    request("/api/data/builder", {"action": "cancel", "id": jid})
    request("/api/data/builder", {"action": "resume", "id": jid})
    assert poll("Outside") is None
    assert poll("A") is None  # B still owns the other group
    resumed = poll("B")
    assert resumed["task_id"] == b["task_id"] and resumed["lease"] != b["lease"]
    corpus_worker.run(resumed, peers["B"], request, fetcher_factory=factory(origin))
    result = sc.status(jid)
    assert result["status"] == "complete", result
    assert result["workers"] == ["A", "B"] and result["files_done"] == 2
    assert all(t["files_done"] == t["files_total"] == 1 for t in result["tasks"])
    assert {t["worker"] for t in result["tasks"]} == {"A", "B"}
    assert sc.result(jid)["stored_bytes"] == 8192
    assert not sc.cache_dir().exists()  # only workers downloaded source objects
    assert json.loads((sc.job_dir(jid) / "spec.json").read_text())["workers"] == ["A", "B"]
    for name in ("A", "B"):
        assert len(list(peers[name].cache.iterdir())) == 1
    # Agent reaches this same source-snapshot/enqueue endpoint, not a separate planner.
    import server_agent
    captured=[]
    monkeypatch.setattr(sc,"start",lambda spec: captured.append(spec) or {"id":"preview"})
    answer=server_agent._agent_tool_tns({"command":"tns corpus build --source test-pool --workers A B"})
    assert answer["id"]=="preview" and captured[0]["workers"]==["A","B"]


def test_pool_cli_and_harness(monkeypatch, capsys):
    import agent_tns
    import cli
    import config
    commands = []
    monkeypatch.setattr(config, "load", config.defaults)
    monkeypatch.setattr(config, "token", lambda: "test")
    monkeypatch.setattr(cli, "_cli_coord_request", lambda _u,_t,_m,path,payload:
        commands.append((path,payload)) or {"ok": True})
    assert cli.main(["corpus","build","--source","sample","--workers","HAL (local)","Mintference"]) == 0
    assert commands[-1][1]["spec"]["workers"] == ["HAL (local)", "Mintference"]
    command = agent_tns.classify_tns_command('tns corpus build --source sample --workers "HAL (local)" Mintference')
    assert command["valid"] and command["mode"] == "write"
    assert not agent_tns.classify_tns_command("tns corpus build --worker A --workers B")["valid"]
