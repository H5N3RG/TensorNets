import unittest
from eventlog import EventLog

class LogTest(unittest.TestCase):
    def test_bounded_cursor_and_secret_redaction(self):
        log=EventLog(capacity=3,secret='example-secret')
        for i in range(5):log.add('TRAIN','node',f'{i} example-secret')
        data=log.read(0);self.assertEqual([x['id'] for x in data['events']],[3,4,5]);self.assertEqual(data['dropped'],2)
        self.assertNotIn('example-secret',str(data));self.assertIn('[redacted]',data['events'][0]['message'])
        self.assertEqual(log.read(4)['cursor'],5);self.assertFalse(log.read(5)['events']);self.assertTrue(log.read(99)['reset'])
        with self.assertRaises(ValueError):log.read(-1)


def test_worker_batch_dedup_and_run_persistence(tmp_path, monkeypatch):
    import json
    import eventlog
    import server
    import server_state
    import config
    rid = "run-diagnostics"
    rdir = tmp_path / rid
    rdir.mkdir()
    (rdir/"run.json").write_text(json.dumps({"run_id":rid}))
    cfg = config.defaults()
    cfg["workers"] = {"remote": {"enabled": True, "slot": 0}}
    job = {"job_id":"job-1", "run_id":rid}
    monkeypatch.setattr(server_state,"RUN",tmp_path)
    monkeypatch.setattr(server_state,"settings",cfg)
    monkeypatch.setattr(server_state,"nodes",{"remote":{"seen":0}})
    monkeypatch.setattr(server_state,"active",{"remote":job})
    monkeypatch.setattr(server_state,"active_run_id",rid)
    monkeypatch.setattr(server_state,"logs",eventlog.EventLog(secret=server_state.TOKEN))
    monkeypatch.setattr(server_state,"_persist_state",{"log_run_id":None,"hydrated":False})
    chosen_secret = "this-secret-xyz"
    b = eventlog.WorkerBuffer("job-1",extra_secrets=(chosen_secret,))
    b.emit("checkpoint","serialize_start","Serializing")
    b.emit("transfer","upload_sent",f"Token: {chosen_secret}; https://example.test/a?token=bad",details={"bytes_done":512,"bytes_total":1024})
    payload = b.snapshot()
    c = server.app.test_client()
    headers = {"X-Token":server_state.TOKEN}
    request = {"name":"remote","diagnostics":payload}
    assert c.post("/api/heartbeat",json=request).status_code==403
    assert c.post("/api/heartbeat",json=request,headers=headers).status_code==200
    assert c.post("/api/heartbeat",json=request,headers=headers).status_code==200
    assert c.post("/api/heartbeat",json={"name":"remote","diagnostics":{**payload,"job_id":"wrong"}},headers=headers).status_code==200
    entries = server_state.read_run_logs(rid)
    assert len(entries)==2
    assert [e["code"] for e in entries]==["serialize_start","upload_sent"]
    assert entries[-1]["details"]["bytes_done"]==512
    assert entries[-1]["job_id"]=="job-1"
    assert chosen_secret not in str(entries) and "?token=bad" not in str(entries)
    assert job["phase"]=="upload_sent"
    response = c.get("/api/logs?run_id="+rid,headers=headers)
    assert len(response.get_json()["events"])==2


def test_training_checkpoint_phases_are_separate():
    import numpy as np
    import config
    import core
    import eventlog
    cfg = config.default_training()
    cfg["model"].update(d_model=32,n_heads=2,n_layers=1,ctx_len=16)
    model = core.Trunk(cfg)
    buffer = eventlog.WorkerBuffer("test")
    output = {}
    with eventlog.capture(buffer.emit):
        core.train(model.parameters(), lambda x:core.logits(model,x), np.arange(4096,dtype=np.int64)%256,
                   2,"cpu",lambda *_:None,size=2,ctx_len=16,state_out=output)
        raw = core.pack(model,kind="trunk",run_id="run-test",training=cfg,
                        optimizer_state_dict=output["optimizer_state_dict"],step=output["step"])
    codes = [e["code"] for e in buffer.snapshot()["events"]]
    assert codes == ["optimizer_cpu_start","optimizer_cpu_done","weights_cpu_start","weights_cpu_done","serialize_start","serialize_done"]
    assert buffer.snapshot()["events"][-1]["details"]["bytes_total"] == len(raw)
    assert core.inspect_checkpoint(raw)[0]["step"]==2
