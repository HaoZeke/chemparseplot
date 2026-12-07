"""Verify chemparseplot[compute] extra declaration and zero private rgpycrumbs._aux imports."""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_pyproject_declares_compute_extra() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    opt = pyproject["project"]["optional-dependencies"]
    assert "compute" in opt
    assert any(dep.startswith("rgpycrumbs") for dep in opt["compute"])
    assert any("compute" in spec for spec in opt["all"])


def test_library_has_no_private_rgpycrumbs_aux_imports() -> None:
    pkg = ROOT / "chemparseplot"
    offenders = []
    for py in sorted(pkg.rglob("*.py")):
        text = py.read_text(encoding="utf-8")
        if "rgpycrumbs._aux" in text:
            offenders.append(str(py.relative_to(ROOT)))
    assert not offenders, f"Private rgpycrumbs._aux imports remain in: {offenders}"
