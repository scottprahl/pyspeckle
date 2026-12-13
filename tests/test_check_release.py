"""Tests for the script that checks version metadata before a release."""

import importlib.util
from pathlib import Path

import pytest


def _check(tmp_path, monkeypatch, heading):
    """Run check_release on a package at 1.2.3 whose newest changelog heading is given."""
    script = Path(__file__).resolve().parents[1] / ".github/scripts/check_release.py"
    spec = importlib.util.spec_from_file_location("check_release", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    (tmp_path / "pyspeckle").mkdir()
    older = "1.2.3 (1 Jan 2026)\n------------------\n"
    files = {
        "pyspeckle/__init__.py": '__version__ = "1.2.3"\n',
        "CITATION.cff": "version: 1.2.3\npreferred-citation:\n  version: 1.2.3\n",
        "README.rst": "(Version 1.2.3)\n     version   = {1.2.3},\n",
        "CHANGELOG.rst": f"Changelog\n=========\n\n{heading}\n{'-' * len(heading)}\n\n{older}",
    }
    for name, content in files.items():
        (tmp_path / name).write_text(content, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    module.check_release()


def test_release_accepts_matching_changelog(tmp_path, monkeypatch):
    """A dated newest section with the package version passes."""
    _check(tmp_path, monkeypatch, "1.2.3 (13 Dec 2026)")


@pytest.mark.parametrize("heading", ["1.3.0 (13 Dec 2026)", "Unreleased", "1.2.3 (unreleased)", "1.2.3"])
def test_release_rejects_wrong_or_undated_changelog(tmp_path, monkeypatch, heading):
    """Only the newest section counts, even when an older one matches."""
    with pytest.raises(ValueError, match="CHANGELOG"):
        _check(tmp_path, monkeypatch, heading)
