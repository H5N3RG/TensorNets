"""Rootless, version-aware Python runtime installation and reversible venv swaps.

The installer runs this module with a bootstrap Python (stdlib only). Candidate
environments live at their permanent path: venv scripts contain absolute paths.
The public .venv path changes only after the candidate passes all smoke checks.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

from vulkan_backend import EXTENSION, TORCH_REQUIREMENT


PREFERRED = ("3.13", "3.12")
TORRENT = "libtorrent>=2.0.11,<3"
IMPORTS = "import flask, waitress, safetensors, numpy, tokenizers, zstandard, torch, transformers"


def execute(args, *, check=True, capture=False, env=None, timeout=None):
    return subprocess.run([str(a) for a in args], check=check, text=True,
                          capture_output=capture, env=env, timeout=timeout)


def python_version(executable):
    try:
        r = execute([executable, "-c", "import sys; print('%d.%d' % sys.version_info[:2])"],
                    capture=True, timeout=15)
        return r.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def pip(py, *args, check=True, capture=False, timeout=None):
    return execute([py, "-m", "pip", "--disable-pip-version-check", *args],
                   check=check, capture=capture, timeout=timeout)


def wheel_available(py, requirement, index=None):
    if requirement in (TORRENT, EXTENSION, TORCH_REQUIREMENT):
        args = ["install", "--dry-run", "--no-deps", "--only-binary=:all:", requirement, "--timeout", "8", "--retries", "1"]
    else:
        args = ["index", "versions", requirement, "--only-binary=:all:", "--timeout", "8", "--retries", "1"]
    if index:
        args += ["--index-url", index]
    try:
        return pip(py, *args, check=False, capture=True, timeout=60).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def torrent_present(py):
    try:
        return execute([py, "-c", "import libtorrent; assert libtorrent.version"],
                       check=False, capture=True, timeout=20).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def install_optional(py, *, known_available=None):
    if torrent_present(py):
        print("BitTorrent transport available.", flush=True)
        return True
    if known_available is None:
        known_available = wheel_available(py, TORRENT)
    if known_available:
        try:
            result = pip(py, "install", "--only-binary=:all:", TORRENT, check=False, timeout=180)
            if result.returncode == 0 and torrent_present(py):
                print("BitTorrent transport verified.", flush=True)
                return True
        except (OSError, subprocess.SubprocessError):
            pass
    print(f"Optional BitTorrent transport unavailable for Python {python_version(py) or 'unknown'}; "
          "HTTP remains enabled. For P2P, rerun setup with --python 3.13 --repair-venv while stopped.",
          flush=True)
    return False


def uv_env(app):
    env = {**os.environ, "UV_PYTHON_INSTALL_DIR": str(app / ".runtime" / "python"),
           "UV_NO_CONFIG": "1", "UV_PYTHON_INSTALL_BIN": "0"}
    # Rely on explicit interpreter selection, avoiding conflicting user flags
    # (uv rejects --managed-python combined with UV_PYTHON_PREFERENCE).
    for key in ("UV_PYTHON_PREFERENCE", "UV_MANAGED_PYTHON", "UV_NO_MANAGED_PYTHON"):
        env.pop(key, None)
    return env


def uv_binary(app):
    existing = app / ".runtime" / "bin" / "uv"
    if existing.is_file() and os.access(existing, os.X_OK):
        return existing
    found = shutil.which("uv")
    if found:
        return Path(found)
    # Official standalone installer; private install path, no shell profile
    # editing, no sudo, and no global Python binaries.
    existing.parent.mkdir(parents=True, exist_ok=True)
    script = existing.parent / "uv-install.sh"
    print("Installing uv in TensorNets' private runtime directory.", flush=True)
    try:
        execute(["curl", "--fail", "--silent", "--show-error", "--location",
                 "--retry", "2", "--max-time", "180", "https://astral.sh/uv/install.sh",
                 "-o", script])
        execute(["sh", script], env={**os.environ, "UV_UNMANAGED_INSTALL": str(existing.parent)})
    finally:
        script.unlink(missing_ok=True)
    if not existing.is_file():
        raise RuntimeError("uv bootstrap did not produce the expected executable")
    return existing


def create_venv(app, path, version):
    # A local CPython of this exact minor is fine; uv seeds pip without
    # requiring distro-specific python3.x-venv/ensurepip packages.
    local = shutil.which("python" + version)
    if not local and python_version(sys.executable) == version:
        local = getattr(sys, "_base_executable", sys.executable)
    if local and python_version(local) == version:
        print(f"Trying installed Python {version}: {local}", flush=True)
        result = execute([local, "-m", "venv", path], check=False, capture=True)
        if result.returncode == 0:
            return path / "bin" / "python"
        shutil.rmtree(path, ignore_errors=True)
        uv = uv_binary(app)
        result = execute([uv, "venv", "--seed", "--python", local, path],
                         check=False, env=uv_env(app))
        if result.returncode == 0:
            return path / "bin" / "python"
        shutil.rmtree(path, ignore_errors=True)
    uv = uv_binary(app)
    env = uv_env(app)
    print(f"Obtaining managed Python {version} with uv.", flush=True)
    execute([uv, "python", "install", "--no-bin", version], env=env)
    managed = execute([uv, "python", "find", "--managed-python", "--no-project", version],
                      env=env, capture=True).stdout.strip()
    if not managed or python_version(managed) != version:
        raise RuntimeError(f"uv did not supply the requested Python {version}")
    execute([uv, "venv", "--seed", "--python", managed, path], env=env)
    return path / "bin" / "python"


def torch_index(py, backend):
    if backend == "cuda":
        # Run hardware.py with candidate Python so wheel tags and diagnostics
        # describe that interpreter, never the system bootstrap interpreter.
        try:
            return execute([py, Path(__file__).with_name("hardware.py"), "--resolve-cuda-wheel"],
                           capture=True).stdout.strip()
        except subprocess.CalledProcessError as exc:
            raise RuntimeError((exc.stderr or "CUDA wheel resolution failed").strip()) from exc
    if backend in ("cpu", "vulkan"):
        return "https://download.pytorch.org/whl/cpu"
    if backend == "rocm":
        return os.environ.get("TN_TORCH_ROCM_INDEX", "https://download.pytorch.org/whl/rocm6.3")
    if backend == "xpu":
        return os.environ.get("TN_TORCH_XPU_INDEX", "https://download.pytorch.org/whl/xpu")
    return None  # Apple MPS: ordinary PyPI Torch wheel.


def existing_backend(py):
    try:
        r = execute([py, "-c", "import torch; print('rocm' if torch.version.hip else "
                     "'cuda' if torch.version.cuda else 'xpu' if getattr(torch.version,'xpu',None) "
                     "else 'mps' if hasattr(torch.backends,'mps') and torch.backends.mps.is_available() else 'vulkan' if __import__('importlib.util', fromlist=['find_spec']).find_spec('torchvulkan') else 'cpu')"],
                    capture=True, timeout=30)
        return r.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def smoke(py, backend):
    # All training/data libraries, dependency consistency and one real tensor
    # operation on the selected backend must pass before exposing the venv.
    if backend == "vulkan":
        execute([py, Path(__file__).with_name("vulkan_backend.py"), "--physical"],
                env={**os.environ, "TORCHVULKAN_STRICT": "1"}, timeout=240)
        execute([py, "-c", IMPORTS], timeout=30)
        pip(py, "check")
        return
    device = {"rocm": "cuda"}.get(backend, backend)
    execute([py, "-c", IMPORTS + f"; x=torch.ones(1, device={device!r}); assert (x+1).item()==2; "
             "print('Verified:', torch.__version__, x.device)"])
    pip(py, "check")


def running(app):
    # Don't swap under systemd/managed or manually launched training processes.
    if shutil.which("systemctl"):
        try:
            r = execute(["systemctl", "--user", "is-active", "tensornets.service"],
                        check=False, capture=True, timeout=4)
            if r.stdout.strip() in {"active", "activating", "reloading", "deactivating"}:
                return True
        except (OSError, subprocess.SubprocessError):
            pass
    try:
        data = json.loads((app / ".tensornets" / "service.pid").read_text())
        if int(data["pid"]) > 0:
            os.kill(int(data["pid"]), 0)
            return True
    except (OSError, ValueError, TypeError, KeyError):
        pass
    proc = Path("/proc")
    if proc.is_dir():
        for entry in proc.iterdir():
            if not entry.name.isdigit():
                continue
            try:
                if entry.stat().st_uid != os.getuid():
                    continue
                args = (entry / "cmdline").read_bytes().split(b"\0")[1:]
                for arg in args:
                    text = os.fsdecode(arg)
                    if Path(text).name not in ("server.py", "node.py"):
                        continue
                    target = Path(text)
                    if not target.is_absolute():
                        target = (entry / "cwd").resolve() / target
                    if target.resolve().parent == app:
                        return True
            except (OSError, ValueError):
                continue
    return False


def require_stopped(app):
    if running(app):
        raise RuntimeError("TensorNets is running. Finish training, then run 'tns stop' "
                           "or stop the user service, before changing the Python runtime.")


def backup_path(app):
    return app / (".venv-backup-" + str(time.time_ns()) + "-" + uuid.uuid4().hex[:8])


def exists(path):
    return path.exists() or path.is_symlink()


def activate(app, candidate):
    require_stopped(app)
    active = app / ".venv"
    backup = backup_path(app) if exists(active) else None
    link = app / (".venv-new-" + uuid.uuid4().hex)
    link.symlink_to(candidate.relative_to(app), target_is_directory=True)
    try:
        if backup is not None:
            active.rename(backup)
        try:
            link.rename(active)
        except BaseException:
            if backup is not None:
                backup.rename(active)
            raise
    finally:
        link.unlink(missing_ok=True)
    if backup is not None:
        print(f"Previous venv retained at {backup}; --rollback-venv restores it.", flush=True)


def rollback(app):
    require_stopped(app)
    backups = sorted(app.glob(".venv-backup-*"), reverse=True)
    if not backups:
        raise RuntimeError("No previous venv backup exists.")
    previous = backups[0]
    if not (previous / "bin" / "python").is_file():
        raise RuntimeError(f"Backup interpreter missing: {previous}")
    active = app / ".venv"
    saved = backup_path(app) if exists(active) else None
    if saved is not None:
        active.rename(saved)
    try:
        previous.rename(active)
    except BaseException:
        if saved is not None:
            saved.rename(active)
        raise
    print(f"Restored {active}. The replaced environment remains backed up.", flush=True)


def preflight(app, path, version, backend):
    py = create_venv(app, path, version)
    if python_version(py) != version:
        raise RuntimeError(f"Candidate does not contain Python {version}")
    index = torch_index(py, backend)
    print(f"Checking {backend} Torch and dependency wheels for Python {version}.", flush=True)
    if backend != "cuda" and not wheel_available(py, TORCH_REQUIREMENT if backend == "vulkan" else "torch", index):
        raise RuntimeError(f"No matching {backend} Torch wheel for Python {version}")
    if backend == "vulkan" and not wheel_available(py, EXTENSION, "https://pypi.org/simple"):
        raise RuntimeError(f"No matching {EXTENSION} wheel for Python {version}")
    # Resolve all non-Torch required packages first without downloading a huge
    # GPU wheel. The Torch channel is handled separately, never through PyPI
    # fallback. Pip dry-run resolves transitive wheel dependencies too.
    deps = [line.strip() for line in (app / "requirements.txt").read_text().splitlines()
            if line.strip() and not line.startswith("#") and line.strip() != "torch"]
    pip(py, "install", "--dry-run", "--only-binary=:all:", *deps)
    return py, index, deps, wheel_available(py, TORRENT)


def build_candidate(py, index, deps, torrent, backend):
    args = ["install", "--only-binary=:all:"]
    if index:
        args += ["--index-url", index]
    # CUDA resolution is isolated already; prevent extra pip indexes choosing
    # CPU or unrelated variants of Torch.
    pip(py, "--isolated", *args, TORCH_REQUIREMENT if backend == "vulkan" else "torch")
    if backend == "vulkan":
        pip(py, "--isolated", "install", "--no-deps", "--only-binary=:all:",
            "--index-url", "https://pypi.org/simple", EXTENSION)
    pip(py, "install", "--only-binary=:all:", *deps)
    smoke(py, backend)
    install_optional(py, known_available=torrent)


def prepare(app, version, backend, repair=False, preserve_backend=False):
    app = app.resolve()
    active = app / ".venv"
    old_py = active / "bin" / "python"
    current = python_version(old_py)
    old_backend = existing_backend(old_py) if current else None
    if (current and old_backend and not repair and (version == "auto" or version == current)
            and (preserve_backend or old_backend == backend)):
        # A working environment is not replaced under an ordinary reinstall.
        # Never change an existing Vulkan/Torch ABI pair in place.
        print(f"Keeping existing Python {current} and {old_backend} PyTorch.", flush=True)
        if old_backend == "vulkan":
            try:
                smoke(old_py, old_backend)
            except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                print(f"Existing Vulkan runtime failed its gate; building a separate candidate: {exc}", flush=True)
            else:
                install_optional(old_py)
                return
        else:
            pip(old_py, "install", "-r", app / "requirements.txt")
            smoke(old_py, old_backend)
            install_optional(old_py)
            return
    if preserve_backend and old_backend:
        backend = old_backend
    require_stopped(app)
    candidates = PREFERRED if version == "auto" else (version,)
    root = app / ".runtime" / "venvs"
    root.mkdir(parents=True, exist_ok=True)
    deferred = []
    failures = []
    try:
        for v in candidates:
            path = root / ("py" + v.replace(".", "") + "-" + uuid.uuid4().hex[:12])
            try:
                result = preflight(app, path, v, backend)
                py, index, deps, torrent = result
                if not torrent and len(candidates) > 1:
                    # Prefer the fallback minor if only it has P2P bindings.
                    deferred.append((path, result))
                    continue
                build_candidate(py, index, deps, torrent, backend)
                activate(app, path)
                return
            except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                failures.append(f"Python {v}: {exc}")
                print(f"Runtime candidate {v} failed: {exc}", file=sys.stderr, flush=True)
                shutil.rmtree(path, ignore_errors=True)
        # A platform without libtorrent wheels may still train over HTTP.
        for path, (py, index, deps, torrent) in deferred:
            try:
                build_candidate(py, index, deps, torrent, backend)
                activate(app, path)
                return
            except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                failures.append(str(exc))
                shutil.rmtree(path, ignore_errors=True)
        raise RuntimeError("No compatible runtime could be installed. Existing venv unchanged. "
                           + "; ".join(failures))
    finally:
        for path, _ in deferred:
            if not active.is_symlink() or active.resolve() != path:
                shutil.rmtree(path, ignore_errors=True)


def reconcile(app, version="auto", requested="auto", repair=False, *, update=False, no_deps=False):
    """Audit again on each setup/update, respect explicit install choice."""
    import hardware
    app = app.resolve()
    rec = hardware.audit_hardware(prefix=app)["recommendation"]
    target = rec["backend"] if requested == "auto" else requested
    py = app / ".venv" / "bin" / "python"
    current = existing_backend(py) if py.is_file() else None
    print(f"Hardware audit: recommended={rec['backend']}, requested={requested}, installed={current or 'none'}", flush=True)
    if no_deps:
        return "hardware audited; migration skipped (--no-deps)"
    if update and not py.is_file():
        return "hardware audited; no managed venv (use setup.sh to provision)"
    if running(app):
        if target != current or repair:
            if not update:
                raise RuntimeError("TensorNets is running; finish jobs and stop before setup/migration")
            return "runtime unchanged while running; finish jobs, stop TensorNets and rerun update/setup"
        return f"{current} runtime retained; hardware re-detected while service runs"
    # Ordinary updates must not reinstall otherwise unchanged runtimes.
    if update and target == current and not repair:
        if current != "vulkan":
            return f"{current} runtime retained; hardware re-detected"
        try:
            smoke(py, "vulkan")
        except (OSError, RuntimeError, subprocess.SubprocessError):
            repair = True
        else:
            return "vulkan runtime re-verified; hardware re-detected"
    try:
        prepare(app, version, target, repair=repair)
        return f"{target} runtime verified"
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        if requested != "auto" or target != "vulkan":
            raise
        print(f"Experimental Vulkan training unavailable: {exc}", file=sys.stderr, flush=True)
        if current:
            print(f"Keeping previous {current} runtime; no GPU training backend was falsely advertised.", flush=True)
            return f"Vulkan gate failed; previous {current} runtime retained"
        prepare(app, version, "cpu", repair=repair)
        return "Vulkan gate failed; CPU runtime verified"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "rollback", "optional", "reconcile"))
    parser.add_argument("--app-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--python", choices=("auto", *PREFERRED), default="auto")
    parser.add_argument("--backend", choices=("auto", "cpu", "cuda", "rocm", "vulkan", "xpu", "mps"), default="cpu")
    parser.add_argument("--repair-venv", action="store_true")
    parser.add_argument("--preserve-backend", action="store_true")
    parser.add_argument("--update", action="store_true")
    parser.add_argument("--no-deps", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare" and args.backend == "auto":
        parser.error("Use reconcile --backend auto for hardware detection")
    try:
        if args.action == "optional":
            install_optional(sys.executable)
        else:
            app = args.app_dir.resolve()
            if args.action == "reconcile" and args.no_deps:
                print(reconcile(app, args.python, args.backend, args.repair_venv,
                                update=args.update, no_deps=True), flush=True)
                return 0
            app.mkdir(parents=True, exist_ok=True)
            with (app / ".runtime.lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise RuntimeError("Another runtime installation is in progress.") from exc
                if args.action == "rollback":
                    rollback(app)
                elif args.action == "reconcile":
                    print(reconcile(app, args.python, args.backend, args.repair_venv,
                                    update=args.update, no_deps=args.no_deps), flush=True)
                else:
                    prepare(app, args.python, args.backend, args.repair_venv, args.preserve_backend)
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"Runtime setup failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
