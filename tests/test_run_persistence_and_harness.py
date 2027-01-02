"""Agent worker control, training preflight, read-only tool smoke test,
and persistent per-run metrics/logs."""
import json
import tempfile
import time
import unittest
from pathlib import Path

import agent
import agent_tns
import config
import server
import server_agent
import server_state
import server_training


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
            "RUN": server_state.RUN,
            "active_run_id": server_state.active_run_id,
            "settings": json.loads(json.dumps(server_state.settings)),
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
        server_state.RUN = root / "run"
        server_state.RUN.mkdir()
        fresh = config.defaults()
        fresh["training"] = config.default_training()  # Exercise retained legacy slot commands.
        server_state.settings.clear()
        server_state.settings.update(fresh)
        server_state.active_run_id = None
        with server_state.lock:
            server_state.curves.clear()
            server_state.jobs.clear()
            server_state.active.clear()
            server_state.nodes.clear()
        self.client = server.app.test_client()
        self.headers = {"X-Token": server_state.TOKEN}
        self.local = "testbox (lokal)"
        self._orig_local = server_state.local_worker_name
        server_state.local_worker_name = self.local

    def tearDown(self):
        server_state.local_worker_name = self._orig_local
        server_state.RUN = self._orig["RUN"]
        server_state.active_run_id = self._orig["active_run_id"]
        with server_state.lock:
            server_state.settings.clear()
            server_state.settings.update(self._orig["settings"])
            server_state.curves.clear()
            server_state.nodes.clear()
        for k in ("STATE", "CONFIG", "CONFIG_V1_BAK", "PRESETS_DIR", "TOKEN_FILE", "BROKER_TOKEN_FILE", "AGENT_AUTH_FILE"):
            setattr(config, k, self._orig[k])
        self.tmp.cleanup()

    def register_local(self, enabled=False, slot=None):
        with server_state.lock:
            server_state.settings["workers"] = {self.local: {"slot": slot, "enabled": enabled}}
            server_state.nodes[self.local] = {"device": "cpu", "seen": time.time(), "protocol": 3, "local_worker": True}
            server_state.settings["roles"]["worker"] = True
            server_state.settings["roles"]["worker_target"] = "local"
            server_state.settings["roles"]["coordinator"] = True

    def make_run(self, run_id="20261225T000000Z-test"):
        rdir = server_state.RUN / run_id
        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / "run.json").write_text(json.dumps({
            "run_id": run_id,
            "training": server_state.settings["training"],
            "created_at": "2026-12-25T00:00:00Z",
        }), encoding="utf-8")
        return run_id, rdir

    def call_tns(self, command):
        return server_agent.agent_harness._tool_handlers["tns"]({"command": command})

    def test_preflight_blocked_then_ready_after_enable(self):
        self.register_local(enabled=False, slot=None)
        corpus = Path(self.tmp.name) / "corpus.txt"
        corpus.write_bytes(b"hello tensornets corpus\n" * 4000)
        server_state.settings["training"]["corpus"]["path"] = str(corpus)
        pre = self.call_tns("tns preflight")
        self.assertFalse(pre["ready"])
        self.assertIn(self.local, pre["disabled_workers"])
        self.assertTrue(any("disabled" in b.lower() or "no worker is enabled" in b.lower() for b in pre["blockers"]))
        self.assertIn("trunk", pre["required_slots"])
        self.assertIn("baseline", pre["required_slots"])

        res = self.call_tns("tns worker enable local --slots all")
        self.assertTrue(res["enabled"])
        self.assertEqual(res["worker_id"], self.local)
        self.assertIsNotNone(res["slot"])
        pre2 = self.call_tns("tns preflight")
        self.assertTrue(pre2["ready"], pre2)
        # One worker holds one expert slot, so other experts stay unassigned (warnings, not blockers).
        self.assertIn("expert0", pre2["assigned_slots"])
        self.assertNotIn("trunk", pre2["missing_slots"])
        self.assertIn(self.local, pre2["enabled_workers"])

    def test_set_worker_enabled_assigns_named_slot_and_rejects_unknown(self):
        self.register_local(enabled=False, slot=None)
        n_exp = len(server_state.settings["training"]["experts"])
        target = "expert1" if n_exp > 1 else "expert0"
        res = self.call_tns(f'tns worker enable "{self.local}" --slots trunk,baseline,{target}')
        self.assertTrue(res["enabled"])
        self.assertEqual(res["slot_name"], target)
        with self.assertRaises(ValueError) as cm:
            self.call_tns("tns worker enable does-not-exist")
        self.assertIn("Unknown worker", str(cm.exception))
        off = self.call_tns("tns worker disable local")
        self.assertFalse(off["enabled"])

    def test_set_worker_enabled_is_approval_gated(self):
        self.assertEqual(agent_tns.classify_tns_command("tns worker enable local")["mode"], "write")
        self.assertEqual(agent_tns.classify_tns_command("tns worker disable local")["mode"], "write")
        self.assertEqual(agent_tns.classify_tns_command("tns worker slots local expert0")["mode"], "write")
        self.assertEqual(agent_tns.classify_tns_command("tns preflight")["mode"], "read")

    def test_every_read_only_tool_runs(self):
        self.register_local(enabled=True, slot=0)
        skip = {"infer", "compare", "hf search", "board preview", "workflow preflight", "workflow trace"}  # require positional args, trained model, or live HF Hub network
        for spec in agent_tns.COMMAND_REGISTRY:
            if spec["mode"] != "read" or spec["id"] in skip:
                continue
            cmd = f"tns {spec['id']}"
            try:
                out = self.call_tns(cmd)
            except Exception as ex:
                self.fail(f"read-only tns command '{cmd}' raised {type(ex).__name__}: {ex}")
            self.assertIsInstance(out, dict, cmd)

    def test_get_logs_reads_memory_events(self):
        server_state.event("Coordinator", "hello from test", "INFO")
        out = self.call_tns("tns logs --limit 20")
        self.assertGreater(out["total_matched"], 0)
        self.assertTrue(any("hello from test" in e["message"] for e in out["entries"]))

    def test_metrics_persist_and_reload(self):
        run_id, rdir = self.make_run()
        server_state.active_run_id = run_id
        server_training.curve("trunk", 1, 2.5, run_id=run_id)
        server_training.curve("trunk", 2, 2.1, run_id=run_id)
        path = rdir / "metrics.jsonl"
        self.assertTrue(path.is_file())
        lines = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
        self.assertEqual([x["step"] for x in lines], [1, 2])

        with server_state.lock:
            server_state.curves.clear()
        records, loaded = server_state.load_run_metrics(run_id)
        self.assertEqual(loaded["trunk"], [[1, 2.5], [2, 2.1]])

        resp = self.client.get(f"/api/runs/{run_id}/metrics", headers=self.headers)
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["curves"]["trunk"][-1], [2, 2.1])

        state = self.client.get("/api/state", headers=self.headers).get_json()
        self.assertEqual(state["curves"]["trunk"][-1][0], 2)

        tool = self.call_tns(f"tns metrics --run {run_id}")
        self.assertEqual(tool["curves"]["trunk"][0], [1, 2.5])
        listed = self.client.get("/api/runs", headers=self.headers).get_json()
        self.assertTrue(any(r["run_id"] == run_id and r["has_metrics"] for r in listed["runs"]))

    def test_logs_persist_and_survive_buffer_clear(self):
        run_id, rdir = self.make_run("20261225T010000Z-logs")
        server_state.active_run_id = run_id
        server_state.event("Trainer", "step loss recorded", "TRAIN")
        path = rdir / "logs.jsonl"
        self.assertTrue(path.is_file())
        self.assertIn("step loss recorded", path.read_text(encoding="utf-8"))

        with server_state.logs.lock:
            server_state.logs.events.clear()
        api = self.client.get(f"/api/logs?run_id={run_id}", headers=self.headers).get_json()
        self.assertTrue(any("step loss recorded" in e["message"] for e in api["events"]))
        tool = self.call_tns(f"tns logs --run {run_id}")
        self.assertGreater(tool["total_matched"], 0)
        fallback = self.call_tns("tns logs")
        self.assertGreater(fallback["total_matched"], 0)
        empty_mem = self.client.get("/api/logs", headers=self.headers).get_json()
        self.assertTrue(any("step loss recorded" in e["message"] for e in empty_mem["events"]))

    def test_legacy_flat_run_metrics_path(self):
        (server_state.RUN / "trunk.pt").write_bytes(b"legacy")
        server_training.curve("trunk", 3, 1.25, run_id="legacy")
        self.assertTrue((server_state.RUN / "metrics.jsonl").is_file())
        resp = self.client.get("/api/runs/legacy/metrics", headers=self.headers)
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json()["curves"]["trunk"][-1], [3, 1.25])


if __name__ == "__main__":
    unittest.main()
