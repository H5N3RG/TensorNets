"""Actual agent wake context, graph lifecycle, and historical report provenance."""
import json
import math
import threading
import time

import pytest

import job_events
import job_reports
import server_state as state
import server_training
from workspace_fixtures import setup_workspace as setup_graph
from test_nodetorch import workspace
from test_network_rework import isolated_net_server
from test_harness_pipeline_wait import _event_chat, _tc, _agent_status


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
