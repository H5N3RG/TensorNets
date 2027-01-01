"""Reserved package source and destination safety."""
from pathlib import Path
import pytest
import config
import cli


def test_package_copy_rejects_symlink_before_root_files_change(tmp_path):
    source, target, external = (tmp_path / name for name in ("source", "target", "external"))
    for directory in (source, target, external):
        directory.mkdir()
    (source / "tensornets").mkdir()
    (source / "tensornets/__init__.py").write_text("new")
    (source / "cli.py").write_text("new CLI")
    (target / "cli.py").write_text("old CLI")
    (external / "__init__.py").write_text("outside")
    (target / "tensornets").symlink_to(external, target_is_directory=True)
    with pytest.raises(ValueError, match="Unsafe TensorNets package destination"):
        cli._sync_update_files(source, target)
    assert (target / "cli.py").read_text() == "old CLI"
    assert (external / "__init__.py").read_text() == "outside"


def test_package_copy_rejects_nested_symlink(tmp_path):
    source, target, external = (tmp_path / name for name in ("source", "target", "external"))
    for directory in (source, target, external):
        directory.mkdir()
    (source / "tensornets" / "future").mkdir(parents=True)
    (source / "tensornets" / "future" / "probe.py").write_text("new")
    (target / "tensornets").mkdir()
    (target / "tensornets" / "future").symlink_to(external, target_is_directory=True)
    with pytest.raises(ValueError, match="Unsafe package destination symlink"):
        config.validate_package_copy(source, target)
    assert not list(external.iterdir())
