"""NodeTorch: observe real eager PyTorch execution, without a workflow DSL.

Only transient trace records are produced. Python source and the actual
PyTorch process remain the source of truth. No TNS imports.
"""
from __future__ import annotations

import contextvars
import inspect
import json
import math
import os
import sys
import threading
import time
import weakref
from pathlib import Path

_ACTIVE = contextvars.ContextVar("nodetorch_observer", default=None)


def metric(**values):
    """Optional explicit scalar telemetry. Ordinary Python works without this."""
    observer = _ACTIVE.get()
    if observer:
        observer.metrics(values)


def _tensors(value):
    import torch
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, (tuple, list)):
        for v in value:
            yield from _tensors(v)
    elif isinstance(value, dict):
        for v in value.values():
            yield from _tensors(v)


def _shape(t):
    return {"shape": [int(x) for x in t.shape], "dtype": str(t.dtype),
            "device": str(t.device), "requires_grad": bool(t.requires_grad)}


def _shapes(value, limit=8):
    result = []
    for t in _tensors(value):
        if len(result) >= limit:
            break
        try:
            result.append(_shape(t))
        except (RuntimeError, ValueError, TypeError):
            pass
    return result


class Observer:
    """Bounded, sampled execution view. Never changes tensors or executes code.

    Module containment, concrete tensor-object producer/consumer edges and
    explicit scalar metrics are separate evidence. Missing edges are not
    inferred, and compiled kernels may be opaque. Dispatch timings are
    host-side wall time, not synchronized GPU timings.
    """
    def __init__(self, sink, *, max_ops=240, interval=2.0, source_locator=None):
        self.sink = sink
        self.max_ops = max(8, min(600, int(max_ops)))
        self.interval = max(.25, float(interval))
        self.module_ids = weakref.WeakKeyDictionary()
        self.modules = {}
        self.module_seq = 0
        self.handles = []
        self.gradient_handles = []
        self.watched_parameters = {}
        self.local = threading.local()
        self.lock = threading.RLock()
        self.ops = []
        self.edges = []
        self.producers = {}
        self.metric_series = {}
        self.total_ops = 0
        self.window = 0
        self.window_started = time.monotonic()
        self.last_flush = 0.
        self.closed = False
        self.dispatch_available = False
        self.source_locator = source_locator
        self.constructors = weakref.WeakKeyDictionary()

    def _stack(self):
        if not hasattr(self.local, "stack"):
            self.local.stack = []
        return self.local.stack

    def _registration(self, module, name, value):
        # Registration happens during actual construction. No mutation, global
        # profiler or replacement of Torch functions; return None unchanged.
        try:
            with self.lock:
                if len(self.constructors) < 2048 and module not in self.constructors:
                    located = self.source_locator.constructor(module, sys._getframe(1))
                    if located:
                        self.constructors[module] = located
        except Exception:
            pass

    def _source_call(self):
        try:
            return self.source_locator.nearest(sys._getframe(1)) if self.source_locator else None
        except Exception:
            return None

    def _module(self, m):
        key = self.module_ids.get(m)
        if key is not None:
            return key
        if len(self.modules) >= 512:
            return None
        self.module_seq += 1
        key = "m"+str(self.module_seq)
        self.module_ids[m] = key
        parent = self._stack()[-1] if self._stack() else None
        name = type(m).__name__
        parent_module = next((mod for mod, mid in self.module_ids.items() if mid == parent), None)
        if parent_module is not None:
            child_name = next((n for n, child in parent_module.named_children() if child is m), None)
            if child_name:
                name = child_name
        params = list(m.named_parameters(recurse=False))
        self.modules[key] = {"id": key, "parent": parent, "name": name,
            "class": type(m).__name__, "parameters": sum(p.numel() for _, p in params),
            "calls": 0, "inputs": [], "outputs": [], "gradients": {}}
        if self.source_locator:
            origin = self.constructors.get(m)
            if origin:
                self.modules[key]["constructor_source"] = origin
                # Introspect the actual object's Python initializer, never a
                # hardcoded Torch catalog. Only named positional parameters
                # are advertised; dynamic *args stay unnamed.
                try:
                    init = inspect.getattr_static(type(m), "__init__")
                    if inspect.isfunction(init):
                        positional = []
                        for parameter in inspect.signature(init, follow_wrapped=False).parameters.values():
                            if parameter.kind not in (parameter.POSITIONAL_ONLY,parameter.POSITIONAL_OR_KEYWORD):break
                            positional.append(parameter.name)
                        self.modules[key]["constructor_positional"] = positional[1:33]
                except (TypeError,ValueError,AttributeError):
                    pass
            call = self._source_call()
            if call:self.modules[key]["invocation_source"] = call
        # Observe parameter gradient metadata without retaining gradients, or
        # inserting backward module wrappers that can change view semantics.
        for n, p in params:
            if not p.requires_grad or len(self.gradient_handles) >= 1024:
                continue
            pid = id(p)
            prior = self.watched_parameters.get(pid)
            if prior is not None and prior() is p:
                continue
            self.watched_parameters[pid] = weakref.ref(p)
            def grad_hook(g, mid=key, pname=n):
                try:
                    with self.lock:
                        self.modules[mid]["gradients"][pname] = _shape(g)
                except (RuntimeError, KeyError, ValueError, TypeError):
                    pass
                # Returning None preserves the gradient exactly.
            try:
                self.gradient_handles.append(p.register_hook(grad_hook))
            except RuntimeError:
                pass
        return key

    def _before(self, m, inputs):
        key = None
        try:
            with self.lock:
                key = self._module(m)
                if key:
                    row = self.modules[key]
                    row["calls"] += 1
                    row["inputs"] = _shapes(inputs)
        except Exception:
            key = None
        self._stack().append(key)

    def _after(self, m, inputs, output):
        try:
            with self.lock:
                stack = self._stack()
                key = stack.pop() if stack else None
                if key in self.modules:
                    self.modules[key]["outputs"] = _shapes(output)
                self.flush()
        except Exception:
            pass

    def _dispatch(self, func, args, kwargs):
        nid = None
        try:
            with self.lock:
                self.total_ops += 1
                now = time.monotonic()
                if now-self.window_started >= self.interval and len(self.ops) >= self.max_ops:
                    self.window += 1; self.window_started = now
                    self.ops.clear(); self.edges.clear(); self.producers.clear()
                capture = len(self.ops) < self.max_ops
                if capture:
                    index = len(self.ops)
                    nid = f"op{self.window}-{index}"
                    inputs = _shapes((args, kwargs))
                    source_call = self._source_call()
                    parents = set()
                    for tensor in _tensors((args, kwargs)):
                        ref = self.producers.get(id(tensor))
                        if ref and ref[0]() is tensor:
                            parents.add(ref[1])
                else:
                    nid = None
        except Exception:
            nid = None
        started = time.monotonic()
        result = func(*args, **kwargs)
        elapsed = (time.monotonic()-started)*1000
        try:
            with self.lock:
                if nid:
                    row = {"id": nid, "op": str(func), "module": self._stack()[-1] if self._stack() else None,
                           "inputs": inputs, "outputs": _shapes(result), "host_ms": round(elapsed, 4)}
                    if source_call:row["invocation_source"] = source_call
                    self.ops.append(row)
                    self.edges.extend([parent, nid] for parent in sorted(parents))
                    for tensor in _tensors(result):
                        if len(self.producers) < self.max_ops*8:
                            self.producers[id(tensor)] = (weakref.ref(tensor), nid)
                self.flush()
        except Exception:
            # Observer failures alone must not abort the trained program.
            pass
        return result

    def metrics(self, values):
        with self.lock:
            for k, v in values.items():
                if not isinstance(k, str) or not k or len(k)>64 or type(v) not in (int,float):
                    continue
                try:
                    if not math.isfinite(v):continue
                except OverflowError:
                    continue
                if k not in self.metric_series and len(self.metric_series)>=24:continue
                row=self.metric_series.setdefault(k,[])
                row.append([round(time.monotonic()-self.started,3),v])
                if len(row)>500:del row[:len(row)-500]
            self.flush()

    def snapshot(self):
        # Serialize snapshots while holding lock; callers may render them
        # independently without retaining any Torch tensors.
        return {"source":"pytorch-runtime","dispatch_available":self.dispatch_available,
                "sample_window":self.window,"total_observed_ops":self.total_ops,
                "sample_capped":len(self.ops)>=self.max_ops,"modules":list(self.modules.values()),
                "operations":self.ops,"edges":self.edges,"metrics":self.metric_series,
                "elapsed_s": round(time.monotonic()-self.started,3)}

    def flush(self, force=False):
        now=time.monotonic()
        if force or now-self.last_flush>=.4:
            self.last_flush=now
            try:self.sink(self.snapshot())
            except Exception:pass

    def __enter__(self):
        import torch
        self.started=time.monotonic()
        self.token=_ACTIVE.set(self)
        self.handles=[torch.nn.modules.module.register_module_forward_pre_hook(self._before),
                      torch.nn.modules.module.register_module_forward_hook(self._after,always_call=True)]
        if self.source_locator:
            registration = torch.nn.modules.module
            for kind in ("parameter", "module", "buffer"):
                hook = getattr(registration, "register_module_"+kind+"_registration_hook", None)
                if hook is not None:self.handles.append(hook(self._registration))
        try:
            from torch.utils._python_dispatch import TorchDispatchMode
        except ImportError:
            self.mode=None
        else:
            observer=self
            class Capture(TorchDispatchMode):
                def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                    return observer._dispatch(func,args,kwargs or {})
            self.mode=Capture()
            self.mode.__enter__()
            self.dispatch_available=True
        self.flush(force=True)
        return self

    def __exit__(self, *exc):
        try:
            if self.mode is not None:self.mode.__exit__(*exc)
            for h in self.handles+self.gradient_handles:h.remove()
            self.flush(force=True)
        finally:
            _ACTIVE.reset(self.token)
        return False


def json_sink(path):
    path=Path(path)
    def write(snapshot):
        tmp=path.with_suffix(".tmp")
        tmp.write_text(json.dumps(snapshot,ensure_ascii=False,allow_nan=False),encoding="utf-8")
        os.replace(tmp,path)
    return write
