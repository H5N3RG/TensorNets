"""Transactional runtime-selection tests; no downloads required."""
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runtime_env as rt


def env_at(path):
    (path / "bin").mkdir(parents=True)
    (path / "bin" / "python").write_text("interpreter")
    return path / "bin" / "python"


def test_failed_candidate_keeps_original(tmp_path):
    old = env_at(tmp_path / ".venv")
    state = tmp_path / "run"
    state.mkdir()
    (state / "checkpoint.pt").write_bytes(b"untouched")

    def fail(app, path, version, backend):
        env_at(path)
        raise RuntimeError("no matching wheel")

    with patch.object(rt, "python_version", return_value="3.14"), \
         patch.object(rt, "existing_backend", return_value="cuda"), \
         patch.object(rt, "running", return_value=False), \
         patch.object(rt, "preflight", side_effect=fail) as probe:
        with pytest.raises(RuntimeError, match="Existing venv unchanged"):
            rt.prepare(tmp_path, "auto", "cpu", repair=True, preserve_backend=True)
    assert [c.args[2:] for c in probe.call_args_list] == [("3.13", "cuda"), ("3.12", "cuda")]
    assert old.read_text() == "interpreter"
    assert not list(tmp_path.glob(".venv-backup-*"))
    assert not list((tmp_path / ".runtime" / "venvs").iterdir())
    assert (state / "checkpoint.pt").read_bytes() == b"untouched"


def test_fallback_prefers_torrent_capable_runtime_and_rolls_back(tmp_path):
    old = env_at(tmp_path / ".venv")
    old.write_text("original")
    calls = []

    def probe(app, path, version, backend):
        py = env_at(path)
        py.write_text(version)
        calls.append((version, backend))
        return py, "test-index", ["flask"], version == "3.12"

    with patch.object(rt, "python_version", return_value="3.14"), \
         patch.object(rt, "existing_backend", return_value="cuda"), \
         patch.object(rt, "running", return_value=False), \
         patch.object(rt, "preflight", side_effect=probe), \
         patch.object(rt, "build_candidate") as build:
        rt.prepare(tmp_path, "auto", "cpu", repair=True, preserve_backend=True)
        assert calls == [("3.13", "cuda"), ("3.12", "cuda")]
        assert build.call_count == 1
        assert build.call_args.args[-2:] == (True, "cuda")
        assert old.read_text() == "3.12"
        assert (tmp_path / ".venv").is_symlink()
        assert len(list(tmp_path.glob(".venv-backup-*"))) == 1
        rt.rollback(tmp_path)
        assert old.read_text() == "original"
        assert not (tmp_path / ".venv").is_symlink()
        rt.rollback(tmp_path)
        assert old.read_text() == "3.12"


def test_http_only_platform_still_works(tmp_path):
    def probe(app, path, version, backend):
        return env_at(path), "test-index", [], False

    with patch.object(rt, "python_version", return_value=None), \
         patch.object(rt, "running", return_value=False), \
         patch.object(rt, "preflight", side_effect=probe), \
         patch.object(rt, "build_candidate") as build:
        rt.prepare(tmp_path, "auto", "cpu")
    assert build.call_count == 1
    assert "py313" in str((tmp_path / ".venv").resolve())
    assert build.call_args.args[-2:] == (False, "cpu")


def test_requested_minor_no_fallback(tmp_path):
    with patch.object(rt, "python_version", return_value=None), \
         patch.object(rt, "running", return_value=False), \
         patch.object(rt, "preflight", side_effect=RuntimeError("unavailable")) as probe:
        with pytest.raises(RuntimeError):
            rt.prepare(tmp_path, "3.13", "cuda")
    assert probe.call_count == 1
    assert probe.call_args.args[-2:] == ("3.13", "cuda")


def test_keep_existing_unless_requested(tmp_path):
    old = env_at(tmp_path / ".venv")
    with patch.object(rt, "python_version", return_value="3.14"), \
         patch.object(rt, "existing_backend", return_value="cuda"), \
         patch.object(rt, "pip") as pip, patch.object(rt, "smoke"), \
         patch.object(rt, "install_optional"), patch.object(rt, "preflight") as preflight:
        rt.prepare(tmp_path, "auto", "cpu", preserve_backend=True)
    assert not preflight.called
    assert pip.call_args.args[0] == old
    assert not list(tmp_path.glob(".venv-backup-*"))


def test_running_service_prevents_migration(tmp_path):
    env_at(tmp_path / ".venv")
    with patch.object(rt, "running", return_value=True), \
         patch.object(rt, "python_version", return_value="3.14"), \
         patch.object(rt, "existing_backend", return_value="cpu"), \
         patch.object(rt, "preflight") as preflight:
        with pytest.raises(RuntimeError, match="running"):
            rt.prepare(tmp_path, "3.13", "cpu")
        with pytest.raises(RuntimeError, match="running"):
            rt.rollback(tmp_path)
    assert not preflight.called


def test_optional_probe_failure_does_not_attempt_install(tmp_path):
    py = tmp_path / "python"
    with patch.object(rt, "torrent_present", return_value=False), \
         patch.object(rt, "wheel_available", return_value=False), \
         patch.object(rt, "python_version", return_value="3.14"), \
         patch.object(rt, "pip") as pip:
        assert not rt.install_optional(py)
    pip.assert_not_called()


def test_setup_dry_run_and_invalid_version(tmp_path):
    root = Path(rt.__file__).parent
    prefix = tmp_path / "install"
    run = subprocess.run(["bash", "setup.sh", "--dry-run", "--prefix", str(prefix),
                          "--python", "3.13", "--repair-venv"], cwd=root,
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert "runtime=3.13, repair=1" in run.stdout
    assert not prefix.exists()
    run = subprocess.run(["bash", "setup.sh", "--dry-run", "--python", "3.14"],
                         cwd=root, capture_output=True, text=True)
    assert run.returncode == 2


def test_activation_failure_restores_legacy_directory(tmp_path):
    old = env_at(tmp_path / ".venv")
    old.write_text("original")
    candidate = tmp_path / ".runtime" / "venvs" / "candidate"
    env_at(candidate)
    rename = Path.rename

    def fail_link(self, target):
        if self.name.startswith(".venv-new-"):
            raise OSError("simulated failure")
        return rename(self, target)

    with patch.object(rt, "running", return_value=False), patch.object(Path, "rename", fail_link):
        with pytest.raises(OSError, match="simulated failure"):
            rt.activate(tmp_path, candidate)
    assert old.read_text() == "original"
    assert not list(tmp_path.glob(".venv-backup-*"))


def test_explicit_backend_change_builds_requested_backend(tmp_path):
    env_at(tmp_path / ".venv")

    def probe(app, path, version, backend):
        return env_at(path), "test-index", [], True

    with patch.object(rt, "python_version", return_value="3.13"), \
         patch.object(rt, "existing_backend", return_value="cpu"), \
         patch.object(rt, "running", return_value=False), \
         patch.object(rt, "preflight", side_effect=probe) as preflight, \
         patch.object(rt, "build_candidate"):
        rt.prepare(tmp_path, "auto", "cuda")
    assert preflight.call_args.args[-1] == "cuda"
