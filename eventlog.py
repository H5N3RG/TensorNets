"""Bounded structured logs and loss-tolerant worker diagnostics (stdlib only)."""
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import math
import json
import os
import re
import secrets
import threading
import time

LEVELS = ("DEBUG", "INFO", "WARN", "ERROR", "TRAIN")
CATEGORIES = ("system", "worker", "training", "dataset", "swarm", "transfer", "checkpoint", "merge")
_sink = ContextVar("diagnostic_sink", default=None)


def clean_text(value, maximum=1000, extra_secrets=()):
    value = str(value)
    # Never preserve bearer credentials, HF/OpenAI tokens, or URL query/userinfo.
    env_secrets = [v for k, v in os.environ.items()
                   if re.search(r"TOKEN|SECRET|PASSWORD|API_KEY|PRIVATE_KEY", k, re.I) and len(v) >= 6]
    for secret in sorted(set(env_secrets + [s for s in extra_secrets if s]), key=len, reverse=True):
        value = value.replace(secret, "[redacted]")
    value = re.sub(r"(?i)(https?://)[^/\s@]+@", r"\1[redacted]@", value)
    value = re.sub(r"(?i)(https?://[^\s?]+)\?[^\s]+", r"\1?[redacted]", value)
    value = re.sub(r"(?i)\b(?:Bearer\s+|(?:X-Token|X-Peer-Secret|Authorization|api[_-]?key|token|password)\s*[:=]\s*)[^\s,;]+", "[redacted]", value)
    value = re.sub(r"\b(?:hf_[A-Za-z0-9]{12,}|sk-[A-Za-z0-9_-]{12,})\b", "[redacted]", value)
    return "".join(c if c.isprintable() else " " for c in value)[:maximum]


def safe_details(details, extra_secrets=()):
    result = {}
    if isinstance(details, dict):
        for k, v in list(details.items())[:24]:
            if not isinstance(k, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,47}", k):
                continue
            if re.search(r"(?:token|secret|password|credential|api_key)", k) and k not in (
                "tokens", "train_tokens", "val_tokens", "tokens_s", "tokens_processed", "requested_tokens", "tokenizer"
            ):
                continue
            if isinstance(v, str):
                result[k] = clean_text(v, 300, extra_secrets)
            elif type(v) in (bool, int) or (type(v) is float and math.isfinite(v)) or v is None:
                result[k] = v
    return result


def make_event(category, code, message, level="INFO", details=None, extra_secrets=()):
    return {
        "category": category if category in CATEGORIES else "system",
        "code": clean_text(code, 64, extra_secrets),
        "message": clean_text(message, 1600, extra_secrets),
        "level": level if level in LEVELS else "INFO",
        "details": safe_details(details, extra_secrets),
    }


@contextmanager
def capture(sink):
    token = _sink.set(sink)
    try:
        yield
    finally:
        _sink.reset(token)


def emit(category, code, message, level="INFO", **details):
    sink = _sink.get()
    if sink is not None:
        try:
            sink(category, code, message, level, details)
        except Exception:
            pass  # Observability must never abort training.


def transfer_fields(done, total, start):
    elapsed = max(.001, time.monotonic() - start)
    rate = done / elapsed
    return {"bytes_done": done, "bytes_total": total, "elapsed_s": round(elapsed, 2),
            "bytes_s": round(rate, 1), "eta_s": round(max(0, total - done) / rate, 1)
            if total is not None and rate > 0 else None}


class WorkerBuffer:
    """Bounded queue with monotonically increasing IDs; retain until HTTP ack."""
    def __init__(self, job_id, capacity=256, extra_secrets=()):
        self.job_id = job_id
        self.extra_secrets = extra_secrets
        self.events = deque(maxlen=capacity)
        self.seq = self.dropped = 0
        self.lock = threading.Lock()

    def emit(self, category, code, message, level="INFO", details=None):
        entry = make_event(category, code, message, level, details, self.extra_secrets)
        entry["details"]["worker_time"] = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        with self.lock:
            self.seq += 1
            if len(self.events) == self.events.maxlen:
                self.dropped += 1
            entry = {**entry, "seq": self.seq}
            self.events.append(entry)
        # The worker console remains useful even if the coordinator goes offline.
        print("DIAG " + json.dumps({**entry,"job_id":self.job_id}, ensure_ascii=False), flush=True)

    def snapshot(self):
        with self.lock:
            return {"job_id": self.job_id, "dropped": self.dropped, "events": list(self.events)}

    def ack(self, payload):
        last = payload["events"][-1]["seq"] if payload["events"] else 0
        with self.lock:
            while self.events and self.events[0]["seq"] <= last:
                self.events.popleft()
            self.dropped = max(0, self.dropped - payload["dropped"])


class EventLog:
    def __init__(self, capacity=5000, secret=''):
        self.events = deque(maxlen=capacity)
        self.seq = 0
        self.epoch = secrets.token_hex(8)
        self.lock = threading.Lock()
        self.secret = secret

    def clean(self, value, maximum):
        return clean_text(value, maximum, (self.secret,))

    def add(self, level, source, message, *, category="system", code="", details=None,
            run_id=None, job_id=None, extra_secrets=()):
        entry = make_event(category, code, message, level, details, (self.secret, *extra_secrets))
        with self.lock:
            self.seq += 1
            entry.update(id=self.seq, time=datetime.now(timezone.utc).isoformat(timespec='milliseconds'),
                         source=clean_text(source, 80, (self.secret, *extra_secrets)))
            if run_id:
                entry["run_id"] = self.clean(run_id, 80)
            if job_id:
                entry["job_id"] = self.clean(job_id, 80)
            self.events.append(entry)
        return dict(entry)

    def tail(self, limit=500):
        with self.lock:
            entries = list(self.events)[-limit:]
            return {"epoch": self.epoch, "events": entries, "cursor": self.seq, "dropped": 0, "reset": False, "latest": self.seq}

    def read(self, after=0, limit=500):
        if type(after) is not int or after < 0:
            raise ValueError('Invalid log cursor')
        with self.lock:
            oldest = self.events[0]['id'] if self.events else self.seq+1
            reset = after > self.seq
            if reset:
                after = 0
            entries = [e for e in self.events if e['id'] > after][:limit]
            return {'epoch': self.epoch, 'events': entries,
                    'cursor': entries[-1]['id'] if entries else min(after, self.seq),
                    'dropped': max(0, oldest-1-after), 'reset': reset, 'latest': self.seq}
