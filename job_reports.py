"""Bounded read-only job-wake reports from existing execution journals.

Never look up the active run or latest workflow execution. Older workers and
pruned journals may lack telemetry; null means unavailable, not zero.
"""
import json
import math

import eventlog
import job_events


def number(value):
    return value if type(value) in (int, float) and math.isfinite(value) else None


def perplexity(loss):
    # Only use for measured cross-entropy, not a composite training objective.
    return math.exp(loss) if loss is not None and 0 <= loss < 700 else None


def curve(points, limit=8):
    points = [[s, v] for s, v in points if number(s) is not None and number(v) is not None]
    if len(points) <= limit:
        return points
    return [points[i * (len(points)-1) // (limit-1)] for i in range(limit)]


def training_report(detail):
    job = detail["job"]
    progress = job.get("progress", {})
    loss = curve(detail.get("loss", []))
    val = curve(detail.get("validation", []))
    first = loss[0][1] if loss else None
    last = number(progress.get("loss"))
    if last is None and loss:
        last = loss[-1][1]
    # A failed or interrupted posttrain can have only the *base* evaluation.
    measured_val = (number(job.get("after_loss")) if job.get("type") == "posttrain"
                    else val[-1][1] if val else None)
    parameters = number(progress.get("stage_parameters"))
    tokens = number(progress.get("tokens_processed"))
    steps = number(progress.get("steps_processed"))
    return {
        **{k: job.get(k) for k in ("event_id", "run_id", "node", "type", "slot", "status",
                                   "checkpoint_committed")},
        "requested_steps": job.get("steps"),
        "last_reported_step": number(progress.get("step")),
        "steps_processed_this_execution": steps,
        "tokens_processed_this_execution": tokens,
        "stage_parameters": parameters,
        "tokens_per_stage_parameter": round(tokens / parameters, 4) if tokens is not None and parameters and parameters > 0 else None,
        "first_observed_training_loss": first,
        "last_observed_training_loss": last,
        "observed_loss_change": last-first if last is not None and first is not None else None,
        "training_loss_points": detail.get("loss_points", 0),
        "training_loss_samples": loss,
        "held_out_loss_samples": val,
        "validation_loss": measured_val,
        "validation_perplexity": perplexity(measured_val) if job.get("dense") else None,
        "last_tokens_s": number(progress.get("tokens_s")),
        "peak_observed_vram_bytes": max((v for _, v in detail.get("memory", []) if number(v) is not None), default=None),
    }


def _training(eid):
    import server_jobs
    report = server_jobs.detail(eid, include_hidden=True)
    return training_report(report) if report and report["job"].get("kind") == "training" else None


def _evaluation(receipt):
    if not receipt or receipt.get("kind") != "merge" or receipt.get("status") != "completed":
        return None
    loss = number(receipt.get("merged_loss"))
    return {**{k: receipt.get(k) for k in ("event_id", "run_id", "status", "accepted_experts", "evaluated_experts")},
            "validation_loss": loss,
            "validation_perplexity": perplexity(loss) if receipt.get("dense") else None,
            "reference_validation_loss": number(receipt.get("trunk_loss")),
            "baseline_validation_loss": number(receipt.get("baseline_loss"))}


def report_for(event):
    """Report each stage separately (including FlexOlmo), without inventing evals."""
    training, evaluations, samples = [], [], []
    kind = event.get("kind")
    if kind == "training":
        r = _training(event["event_id"])
        if r:
            training.append(r)
    elif kind == "pipeline":
        for child in job_events.receipts_for_pipeline(event.get("run_id"), event.get("job_id")):
            r = _training(child["event_id"]) if child["kind"] == "training" else None
            if r:
                training.append(r)
            e = _evaluation(child)
            if e:
                evaluations.append(e)
    elif kind == "python":
        import server_workflows
        return server_workflows.report(event["event_id"])
    else:
        return None
    return {"report_status": "available" if training or evaluations or samples else "no_measurements",
            "training_reports": training,
            "evaluation_reports": evaluations,
            "inference_samples": samples,
            "quality_status": "not_assessed",
            "note": "Completion is operational, not a quality verdict. Null values are unmeasured; token counts include repeated tokens and only this execution; steps count training loop iterations (AMP may skip optimizer updates). First loss is first retained observation."}


def enrich_events(events, max_report_chars=36000):
    """Keep receipts intact and bound supplemental data, even for many watches."""
    result = []
    remaining = max_report_chars
    for i, event in enumerate(events):
        try:
            report = report_for(event)
        except Exception:
            # Missing/corrupt journals must not strand the waiting agent.
            report = {"report_status": "unavailable", "reason": "Could not read exact execution measurements"}
        if report is None:
            result.append(event)
            continue
        budget = max(0, remaining // (len(events) - i))
        if len(json.dumps(report, ensure_ascii=False)) > budget:
            # Preserve a deterministic subset and make omitted records explicit.
            for field in ("training_reports", "evaluation_reports", "inference_samples"):
                rows = report.get(field, [])
                if rows:
                    report[field+"_omitted"] = 0
            while len(json.dumps(report, ensure_ascii=False)) > budget:
                fields = [k for k in ("training_reports", "evaluation_reports", "inference_samples") if report.get(k)]
                if not fields:
                    report = {"report_status": "truncated", "reason": "Wake report character budget exceeded; inspect exact job metrics"}
                    break
                field = max(fields, key=lambda k: len(report[k]))
                report[field].pop()
                report[field+"_omitted"] += 1
        remaining = max(0, remaining-len(json.dumps(report, ensure_ascii=False)))
        result.append({**event, "report": report})
    return result
