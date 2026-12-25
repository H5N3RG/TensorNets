"""Agent worker control, training preflight, read-only tool smoke test,
and persistent per-run metrics/logs."""
import json
import tempfile
import time
import unittest
from pathlib import Path

import agent
import config
import server


class HarnessPersistenceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self._orig = {
            "STATE": config.STATE,
            "CONFIG": config.CONFIG,
            "CONFIG_V1_BAK": config.CONFIG_V1_BAK,
            "PRESETS_DIR": config.PRESETS_DIR,
            "TOKEN_FILE": config.TOKEN_FILE,
            "BROKER_TOKEN_FILE": config.BROKER_TOKEN_FILE,
            "AGENT_AUTH_FILE": config.AGENT_AUTH_FILE,
            "RUN": server.RUN,
            "active_run_id": server.active_run_id,
            "settings": json.loads(json.dumps(server.settings)),
        }
        self.state_dir = root / "state"
        self.state_dir.mkdir()
        config.STATE = self.state_dir
        config.CONFIG = self.state_dir / "config.json"
        config.CONFIG_V1_BAK = self.state_dir / "config.v1.bak"
        config.PRESETS_DIR = self.state_dir / "presets"
        config.TOKEN_FILE = self.state_dir / "token"
        config.BROKER_TOKEN_FILE = self.state_dir / "broker_token"
        config.AGENT_AUTH_FILE = self.state_dir / "agent_auth.json"
        server.RUN = root / "run"
        server.RUN.mkdir()
        fresh = config.defaults()
        server.settings.clear()
        server.settings.update(fresh)
        server.active_run_id = None
        with server.lock:
            server.curves.clear()
            server.jobs.clear()
            server.active.clear()
            server.nodes.clear()
        self.client = server.app.test_client()
        self.headers = {"X-Token": server.TOKEN}
        self.local = "testbox (lokal)"
        self._orig_local = server.local_worker_name
        server.local_worker_name = self.local

    def tearDown(self):
        server.local_worker_name = self._orig_local
        server.RUN = self._orig["RUN"]
        server.active_run_id = self._orig["active_run_id"]
        with server.lock:
            server.settings.clear()
            server.settings.update(self._orig["settings"])
            server.curves.clear()
            server.nodes.clear()
        for k in ("STATE", "CONFIG", "CONFIG_V1_BAK", "PRESETS_DIR", "TOKEN_FILE", "BROKER_TOKEN_FILE", "AGENT_AUTH_FILE"):
            setattr(config, k, self._orig[k])
        self.tmp.cleanup()

    def register_local(self, enabled=False, slot=None):
        with server.lock:
            server.settings["workers"] = {self.local: {"slot": slot, "enabled": enabled}}
            server.nodes[self.local] = {"device": "cpu", "seen": time.time(), "protocol": 3, "local_worker": True}
            server.settings["roles"]["worker"] = True
            server.settings["roles"]["worker_target"] = "local"
            server.settings["roles"]["coordinator"] = True

    def make_run(self, run_id="20261225T000000Z-test"):
        rdir = server.RUN / run_id
        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / "run.json").write_text(json.dumps({
            "run_id": run_id,
            "training": server.settings["training"],
            "created_at": "2026-12-25T00:00:00Z",
        }), encoding="utf-8")
        return run_id, rdir

    def call_tool(self, name, args=None):
        return server.agent_harness._tool_handlers[name](args or {})

    def test_preflight_blocked_then_ready_after_enable(self):
        self.register_local(enabled=False, slot=None)
        corpus = Path(self.tmp.name) / "corpus.txt"
        corpus.write_bytes(b"hello tensornets corpus\n" * 4000)
        server.settings["training"]["corpus"]["path"] = str(corpus)
        pre = self.call_tool("training_preflight")
        self.assertFalse(pre["ready"])
        self.assertIn(self.local, pre["disabled_workers"])
        self.assertTrue(any("disabled" in b.lower() or "no worker is enabled" in b.lower() for b in pre["blockers"]))
        self.assertIn("trunk", pre["required_slots"])
        self.assertIn("baseline", pre["required_slots"])

        res = self.call_tool("set_worker_enabled", {"worker_id": "local", "enabled": True, "slots": "all"})
        self.assertTrue(res["enabled"])
        self.assertEqual(res["worker_id"], self.local)
        self.assertIsNotNone(res["slot"])
        pre2 = self.call_tool("training_preflight")
        self.assertTrue(pre2["ready"], pre2)
        # One worker holds one expert slot, so other experts stay unassigned (warnings, not blockers).
        self.assertIn("expert0", pre2["assigned_slots"])
        self.assertNotIn("trunk", pre2["missing_slots"])
        self.assertIn(self.local, pre2["enabled_workers"])

    def test_set_worker_enabled_assigns_named_slot_and_rejects_unknown(self):
        self.register_local(enabled=False, slot=None)
        n_exp = len(server.settings["training"]["experts"])
        target = "expert1" if n_exp > 1 else "expert0"
        res = self.call_tool("set_worker_enabled", {"worker_id": self.local, "slots": ["trunk", "baseline", target]})
        self.assertTrue(res["enabled"])
        self.assertEqual(res["slot_name"], target)
        with self.assertRaises(ValueError) as cm:
            self.call_tool("set_worker_enabled", {"worker_id": "does-not-exist"})
        self.assertIn("Unknown worker", str(cm.exception))
        off = self.call_tool("set_worker_enabled", {"worker_id": "local", "enabled": False})
        self.assertFalse(off["enabled"])

    def test_set_worker_enabled_is_approval_gated(self):
        spec = agent.TOOL_SPEC_BY_NAME["set_worker_enabled"]
        self.assertEqual(spec["mode"], "write")
        self.assertEqual(agent.TOOL_SPEC_BY_NAME["assign_worker_slots"]["mode"], "write")
        self.assertEqual(agent.TOOL_SPEC_BY_NAME["training_preflight"]["mode"], "read")

    def test_every_read_only_tool_runs(self):
        self.register_local(enabled=True, slot=0)
        handlers = server.agent_harness._tool_handlers
        for spec in agent.TOOL_SPECS:
            self.assertIn(spec["name"], handlers, spec["name"])
            if spec["mode"] != "read" or spec["name"] == "run_inference":
                continue
            args = {"prompt": "hi"} if spec["name"] == "run_inference" else {}
            try:
                out = handlers[spec["name"]](args)
            except Exception as ex:
                self.fail(f"read-only tool {spec['name']} raised {type(ex).__name__}: {ex}")
            self.assertIsInstance(out, dict, spec["name"])

    def test_get_logs_reads_memory_events(self):
        server.event("Coordinator", "hello from test", "INFO")
        out = self.call_tool("get_logs", {"limit": 20})
        self.assertGreater(out["total_matched"], 0)
        self.assertTrue(any("hello from test" in e["message"] for e in out["entries"]))

    def test_metrics_persist_and_reload(self):
        run_id, rdir = self.make_run()
        server.active_run_id = run_id
        server.curve("trunk", 1, 2.5, run_id=run_id)
        server.curve("trunk", 2, 2.1, run_id=run_id)
        path = rdir / "metrics.jsonl"
        self.assertTrue(path.is_file())
        lines = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
        self.assertEqual([x["step"] for x in lines], [1, 2])

        with server.lock:
            server.curves.clear()
        records, loaded = server.load_run_metrics(run_id)
        self.assertEqual(loaded["trunk"], [[1, 2.5], [2, 2.1]])

        resp = self.client.get(f"/api/runs/{run_id}/metrics", headers=self.headers)
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["curves"]["trunk"][-1], [2, 2.1])

        state = self.client.get("/api/state", headers=self.headers).get_json()
        self.assertEqual(state["curves"]["trunk"][-1][0], 2)

        tool = self.call_tool("get_run_metrics", {"run_id": run_id})
        self.assertEqual(tool["curves"]["trunk"][0], [1, 2.5])
        listed = self.client.get("/api/runs", headers=self.headers).get_json()
        self.assertTrue(any(r["run_id"] == run_id and r["has_metrics"] for r in listed["runs"]))

    def test_logs_persist_and_survive_buffer_clear(self):
        run_id, rdir = self.make_run("20261225T010000Z-logs")
        server.active_run_id = run_id
        server.event("Trainer", "step loss recorded", "TRAIN")
        path = rdir / "logs.jsonl"
        self.assertTrue(path.is_file())
        self.assertIn("step loss recorded", path.read_text(encoding="utf-8"))

        with server.logs.lock:
            server.logs.events.clear()
        api = self.client.get(f"/api/logs?run_id={run_id}", headers=self.headers).get_json()
        self.assertTrue(any("step loss recorded" in e["message"] for e in api["events"]))
        tool = self.call_tool("get_logs", {"run_id": run_id})
        self.assertGreater(tool["total_matched"], 0)
        fallback = self.call_tool("get_logs", {})
        self.assertGreater(fallback["total_matched"], 0)
        empty_mem = self.client.get("/api/logs", headers=self.headers).get_json()
        self.assertTrue(any("step loss recorded" in e["message"] for e in empty_mem["events"]))

    def test_legacy_flat_run_metrics_path(self):
        (server.RUN / "trunk.pt").write_bytes(b"legacy")
        server.curve("trunk", 3, 1.25, run_id="legacy")
        self.assertTrue((server.RUN / "metrics.jsonl").is_file())
        resp = self.client.get("/api/runs/legacy/metrics", headers=self.headers)
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json()["curves"]["trunk"][-1], [3, 1.25])


if __name__ == "__main__":
    unittest.main()
