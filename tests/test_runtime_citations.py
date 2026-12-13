# SPDX-License-Identifier: MIT
"""Citation notes trace the operations that ran in this process."""

import io
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest

import chemparseplot
from chemparseplot import _citations as registry
from chemparseplot.parse.projection import compute_projection_basis, project_to_sd

pytestmark = pytest.mark.pure
PAPER = "10.1016/j.mex.2026.103851"
SOFTWARE = "10.5281/zenodo.18529752"


@pytest.fixture(autouse=True)
def _separate_invocations(monkeypatch):
    for name in ("NO_CITE", "RG_NO_CITE", registry.ENV_DISABLE, "PYTEST_CURRENT_TEST"):
        monkeypatch.delenv(name, raising=False)
    previous = registry.get_citations(include_always=False)
    registry.reset_citations()
    yield
    registry.reset_citations()
    for entry in previous:
        chemparseplot.please_cite(entry.key)


def _calculate():
    reactant = np.array([0.0, 0.6, 1.0])
    product = np.array([1.0, 0.6, 0.0])
    basis = compute_projection_basis(reactant, product)
    s, d = project_to_sd(reactant, product, basis)
    np.testing.assert_allclose(s, np.array([0.0, 0.5, 1.0]) * np.sqrt(2))
    np.testing.assert_allclose(d, [0.0, 0.1 * np.sqrt(2), 0.0])


CLAIM = """import numpy as np
from chemparseplot import _citations as registry
from chemparseplot.parse.projection import compute_projection_basis, project_to_sd

def _calculate():
    reactant = np.array([0.0, 0.6, 1.0])
    product = np.array([1.0, 0.6, 0.0])
    basis = compute_projection_basis(reactant, product)
    s, d = project_to_sd(reactant, product, basis)
    np.testing.assert_allclose(s, np.array([0.0, 0.5, 1.0]) * np.sqrt(2))
    np.testing.assert_allclose(d, [0.0, 0.1 * np.sqrt(2), 0.0])


_calculate()
_calculate()
"""


def _run(*args, **env):
    clean = os.environ.copy()
    for flag in (
        "NO_CITE",
        "RG_NO_CITE",
        registry.ENV_DISABLE,
        "PYTEST_CURRENT_TEST",
        "_RG_TOOL_REFERENCES",
    ):
        clean.pop(flag, None)
    clean.update(env)
    return subprocess.run(
        [sys.executable, *args],
        capture_output=True,
        check=True,
        text=True,
        env=clean,
    )


def test_ordinary_shutdown_is_quiet_for_import_and_deduplicates_actual_work():
    idle = _run("-c", "import chemparseplot")
    assert idle.stdout == idle.stderr == ""
    active = _run("-c", CLAIM)
    assert active.stdout == ""
    for doi in (SOFTWARE, PAPER):
        assert active.stderr.count(doi) == 1


def test_pytest_shutdown_keeps_the_automatic_note_quiet(tmp_path):
    case = tmp_path / "test_citing.py"
    case.write_text(
        "def test_citation():\n"
        "    import chemparseplot as package\n"
        "    package.please_cite('rmsd_map')\n"
        f"    assert '{PAPER}' in package.citation_bibtex()\n",
        encoding="utf-8",
    )
    child = _run(
        "-m", "pytest", "-q", "-s", "--noconftest", "-p", "no:cacheprovider", str(case)
    )
    assert "1 passed" in child.stdout
    for output in (child.stdout, child.stderr):
        assert registry.BANNER_HEADER not in output
        assert SOFTWARE not in output
        assert PAPER not in output


def test_library_calls_activate_only_the_used_paper(tmp_path):
    assert not registry.emit_citations(only_if_invoked=True)
    with pytest.raises(KeyError, match="unknown citation key"):
        chemparseplot.please_cite("unregistered")
    _calculate()
    _calculate()
    references = registry.get_citations()
    assert [entry.doi for entry in references] == [SOFTWARE, PAPER]
    explicit = (
        CLAIM
        + """
import sys
assert registry.emit_citations(out_dir=sys.argv[1], only_if_invoked=True)
registry.reset_citations()
"""
    )
    captured = _run("-c", explicit, str(tmp_path))
    assert captured.stdout == ""
    bibliography = (tmp_path / registry.BIBTEX_FILENAME).read_text(encoding="utf-8")
    assert bibliography == chemparseplot.citation_bibtex()
    for doi in (SOFTWARE, PAPER):
        assert captured.stderr.count(doi) == 1
        assert bibliography.count(doi) == 1


@pytest.mark.parametrize(
    "setting", ["NO_CITE", "RG_NO_CITE", registry.ENV_DISABLE, "PYTEST_CURRENT_TEST"]
)
def test_suppression_keeps_explicit_bibtex_available(monkeypatch, tmp_path, setting):
    child = _run("-c", CLAIM, **{setting: "1"})
    assert child.stdout == child.stderr == ""
    monkeypatch.setenv(setting, "1")
    _calculate()
    messages = io.StringIO()
    assert not registry.emit_citations(stream=messages, out_dir=tmp_path)
    assert messages.getvalue() == ""
    assert list(tmp_path.iterdir()) == []
    assert PAPER in chemparseplot.citation_bibtex()


def test_generator_preserves_trigger_and_complete_bibliography():
    config = Path(__file__).resolve().parents[1] / "citations.toml"
    entries = tomllib.loads(config.read_text(encoding="utf-8"))["entries"]
    assert [e.key for e in registry.ENTRIES] == [e["key"] for e in entries]
    for entry, expected in zip(registry.ENTRIES, entries, strict=True):
        assert vars(entry) == expected
        assert entry.doi in entry.bibtex
        assert entry.trigger
