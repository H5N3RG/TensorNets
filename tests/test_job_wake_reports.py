"""Actual agent wake context, graph lifecycle, and historical report provenance."""
import json
import math
import threading
import time

import pytest

import job_events
import job_reports
import server_graph_runtime as runtime
import server_state as state
import server_training
from test_graph_execution import setup_graph, graph, add_native, save_graph, run_worker_job, wait_graph
from test_nodetorch import workspace, edge
from test_network_rework import isolated_net_server
from test_harness_pipeline_wait import _event_chat, _tc, _agent_status


def test_graph_agent_wake_after_validation_and_inference(workspace, tmp_path, monkeypatch):
    client, headers = setup_graph(workspace, tmp_path, monkeypatch)
    g = graph()
    add_native(g, "sample", "tns-inference", {"prompt":"The sun", "max_tokens":3, "temperature":0.0})
    g["edges"].append(edge("sample-link", "out", "artifact", "sample", "artifact"))
    revision = save_graph(client, headers, g)
    entered, release = threading.Event(), threading.Event()
    real_merge = server_training.merge_job
    def delayed_merge(*args, **kwargs):
        entered.set()
        if not release.wait(15):
            raise RuntimeError("test timed out waiting for export")
        return real_merge(*args, **kwargs)
    monkeypatch.setattr(server_training, "merge_job", delayed_merge)
    sid, calls = _event_chat(client, headers, monkeypatch, [
        _tc("tns graph run --revision "+revision),
        {"content":"Reviewed the actual report.", "model":"fake", "tool_calls":[]},
    ], mode="auto")
    url = f"/api/agent/sessions/{sid}"
    assert client.post(url+"/message", headers=headers, json={"content":"Train and evaluate the graph."}).status_code == 200
    waiting = _agent_status(client, headers, sid, "waiting_for_jobs")
    watch = waiting["job_wake"]["pending"][0]
    assert watch["kind"] == "graph"
    try:
        job = run_worker_job(client, headers, monkeypatch)
        assert entered.wait(10)
        time.sleep(.15)
        assert job_events.get(job["event_id"])["status"] == "completed"
        assert job_events.get(watch["event_id"])["status"] == "pending"
        assert len(calls) == 1
        assert _agent_status(client, headers, sid, "waiting_for_jobs")
    finally:
        release.set()
    done = wait_graph(client, headers)
    assert done["status"] == "completed", done
    final = _agent_status(client, headers, sid, "idle")
    assert len(calls) == 2
    content = [m["content"] for m in final["messages"] if m["role"] == "event"][-1]
    receipt = json.loads(content.split("\n", 1)[1])[0]
    assert receipt["event_id"] == watch["event_id"]
    assert receipt["report"]["quality_status"] == "not_assessed"
    t, = receipt["report"]["training_reports"]
    assert t["event_id"] == job["event_id"]
    assert t["checkpoint_committed"] is True
    assert t["steps_processed_this_execution"] == 2
    assert t["tokens_processed_this_execution"] == 2*2*32
    assert t["stage_parameters"] > 0
    assert math.isfinite(t["last_observed_training_loss"])
    assert t["validation_loss"] == pytest.approx(server_training.load_run_eval(job["run_id"])["val_losses"]["merged"])
    assert t["validation_perplexity"] == pytest.approx(math.exp(t["validation_loss"]))
    e, = receipt["report"]["evaluation_reports"]
    assert e["validation_loss"] == t["validation_loss"]
    sample, = receipt["report"]["inference_samples"]
    assert sample["node_id"] == "sample"
    assert sample["generated_tokens"] <= 3
    assert sample["prompt_excerpt"] == "The sun"
    assert "continuation_excerpt" in sample
    assert "not a quality verdict" in receipt["report"]["note"]


def test_missing_values_are_not_success_and_posttrain_baseline_is_not_final():
    t = job_reports.training_report({"job":{"kind":"training","status":"failed","type":"posttrain","dense":True},
                                    "validation":[[0,4.0]],"loss":[]})
    assert t["last_observed_training_loss"] is None
    assert t["tokens_processed_this_execution"] is None
    assert t["stage_parameters"] is None
    assert t["validation_loss"] is None
    assert t["validation_perplexity"] is None
    assert t["held_out_loss_samples"] == [[0,4.0]]


def test_exact_pipeline_report_has_no_metrics_from_later_job(workspace, tmp_path, monkeypatch):
    _, _ = setup_graph(workspace, tmp_path, monkeypatch)
    rid = "legacy"
    parent = job_events.begin("pipeline", run_id=rid, job_id="pipe-first")
    a = job_events.begin("training", run_id=rid, job_id="first", pipeline_id="pipe-first", type="trunk", dense=True)
    b = job_events.begin("training", run_id=rid, job_id="later", pipeline_id="pipe-later", type="trunk", dense=True)
    job_events.finish(a, "completed", loss=4.2, step=10, tokens_processed=640, stage_parameters=80)
    job_events.finish(b, "completed", loss=0.1, step=80)
    job_events.finish(parent, "completed")
    job_events.remove_overview(a)
    report = job_reports.report_for(job_events.get(parent))
    t, = report["training_reports"]
    assert t["event_id"] == a
    assert t["last_observed_training_loss"] == 4.2
    assert t["tokens_per_stage_parameter"] == 8
    assert t["validation_loss"] is None
    assert report["evaluation_reports"] == []


def test_budget_omissions_and_report_failure_do_not_drop_receipt(monkeypatch):
    event = {"event_id":"evt-"+"1"*32,"kind":"graph","status":"completed"}
    monkeypatch.setattr(job_reports, "report_for", lambda _: {"training_reports":[{"loss":"x"*1000} for _ in range(20)]})
    e, = job_reports.enrich_events([event], 400)
    assert e["event_id"] == event["event_id"]
    assert e["report"]["training_reports_omitted"] == 20
    def fail(_):
        raise ValueError("unreadable journal")
    monkeypatch.setattr(job_reports, "report_for", fail)
    assert job_reports.enrich_events([event])[0]["report"]["report_status"] == "unavailable"
