"""Regression tests for the GitHub release citation updater."""

import importlib.util
from pathlib import Path


def test_release_update_keeps_paper_bibtex_year(tmp_path, monkeypatch):
    """The release year applies to the software entry, never the 2008 paper."""
    root = Path(__file__).resolve().parents[1]
    script = root / ".github/scripts/update_citation.py"
    spec = importlib.util.spec_from_file_location("update_citation", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    for name in ("README.rst", "CITATION.cff"):
        (tmp_path / name).write_text((root / name).read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(module, "get_release_date", lambda: ("2027-01-02", "2027"))
    monkeypatch.setattr(module, "get_code_version", lambda: "1.0.0")

    module.main()

    readme = (tmp_path / "README.rst").read_text(encoding="utf-8")
    software, paper = readme.split("   @inproceedings{duncan_kirkpatrick_2008,", maxsplit=1)
    assert "@software{pyspeckle_prahl_2027," in software
    assert "year      = {2027}," in software
    assert "year      = {2008}," in paper
