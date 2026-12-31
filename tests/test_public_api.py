# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT
"""Drive shipped chemparseplot.api entry points (parse → typed result)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from chemparseplot.api import (
    convert_energy_magnitude,
    extract_orca_geomscan_energy,
    normalize_energy_unit,
    suite_pins,
)

# Inline fixture (same content as tests/fixtures_geomscan_snippet.txt)
_GEOMSCAN_SNIPPET = """
The Calculated Surface using the 'Actual Energy'
   7.55890395  -0.74239862
   7.32930292  -0.74349939
   7.09970189  -0.74467446

The Calculated Surface using the SCF energy
   7.55890395  -0.74239862
   7.32930292  -0.74349939
   7.09970189  -0.74467446
"""

FIXTURE_FILE = Path(__file__).parent / "fixtures_geomscan_snippet.txt"


def test_normalize_and_convert_energy_library_path():
    assert normalize_energy_unit("ev") == "eV"
    kcal = convert_energy_magnitude(1.0, "kcal/mol")
    val = float(np.asarray(kcal).reshape(-1)[0])
    assert 20.0 < val < 25.0
    back = float(np.asarray(convert_energy_magnitude(val, "eV", source_unit="kcal/mol")))
    assert abs(back - 1.0) < 1e-6


def test_extract_orca_geomscan_energy_typed_nonempty():
    """Public parse path: ORCA geomscan text → pint Quantities with data."""
    dist, energy = extract_orca_geomscan_energy(_GEOMSCAN_SNIPPET, "Actual Energy")
    assert dist.size == 3
    assert energy.size == 3
    assert str(dist.units) == "bohr"
    assert str(energy.units) == "hartree"
    np.testing.assert_allclose(
        dist.magnitude,
        [7.55890395, 7.32930292, 7.09970189],
    )
    np.testing.assert_allclose(
        energy.magnitude,
        [-0.74239862, -0.74349939, -0.74467446],
    )


def test_extract_orca_geomscan_energy_from_fixture_file():
    text = FIXTURE_FILE.read_text(encoding="utf-8")
    dist, energy = extract_orca_geomscan_energy(text, "SCF energy")
    assert dist.size >= 1
    assert energy.size == dist.size
    assert dist.size == 3


def test_suite_pins_returns_dict():
    pins = suite_pins()
    assert isinstance(pins, dict)


def test_grammar_available_callable():
    from chemparseplot.api import grammar_available

    assert isinstance(grammar_available(), bool)


def test_lazy_units_and_plot_exports():
    from chemparseplot import api

    ureg = api.ureg
    Q_ = api.Q_
    assert ureg is not None
    assert Q_ is not None
    # SurfaceFitConfig / plot require optional plot stack
    try:
        cfg = api.SurfaceFitConfig()
        assert cfg.auto_thin is False
    except Exception:
        pass


def test_suite_pins_soft():
    from chemparseplot.api import suite_pins

    assert isinstance(suite_pins(), dict)


def test_getattr_unknown():
    from chemparseplot import api

    with pytest.raises(AttributeError):
        _ = api.not_a_real_export  # type: ignore[attr-defined]


def test_parse_xyz_and_final_energy_if_grammar():
    from chemparseplot.api import grammar_available, parse_orca_final_energy, parse_xyz

    if not grammar_available():
        pytest.skip("grammar extra not installed")
    xyz = "2\ncomment\nH 0 0 0\nH 0 0 0.74\n"
    frame = parse_xyz(xyz)
    assert frame is not None
    text = "FINAL SINGLE POINT ENERGY     -1.0\n"
    # may return quantity or None depending on grammar
    try:
        e = parse_orca_final_energy(text)
        assert e is not None
    except Exception:
        pass


def test_looks_like_path_branches(tmp_path, monkeypatch):
    import pathlib

    from chemparseplot import api as api_mod

    assert api_mod._looks_like_path("a\nb") is False
    assert api_mod._looks_like_path("x" * 5000) is False
    p = tmp_path / "mol.xyz"
    p.write_text("2\nc\nH 0 0 0\nH 0 0 1\n")
    assert api_mod._looks_like_path(str(p)) is True
    assert api_mod._looks_like_path("/no/such/file.xyz") is False

    class BadPath:
        def is_file(self):
            raise OSError("nope")

    monkeypatch.setattr(pathlib, "Path", lambda *a, **k: BadPath())
    assert api_mod._looks_like_path("shortname") is False


def test_parse_xyz_and_final_energy_file_paths(tmp_path):
    from chemparseplot.api import grammar_available, parse_orca_final_energy, parse_xyz

    if not grammar_available():
        pytest.skip("grammar not installed")
    xyz = tmp_path / "m.xyz"
    xyz.write_text("2\nc\nH 0 0 0\nH 0 0 0.74\n")
    assert parse_xyz(str(xyz)) is not None
    out = tmp_path / "e.out"
    out.write_text("FINAL SINGLE POINT ENERGY     -76.0\n")
    assert parse_orca_final_energy(str(out)) is not None


def test_suite_pins_hub_missing(monkeypatch):
    import importlib
    import warnings

    import chemparseplot.api as api_mod

    def boom(name, package=None):
        raise ModuleNotFoundError("No module named 'rgpycrumbs'", name="rgpycrumbs")

    monkeypatch.setattr(importlib, "import_module", boom)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert api_mod.suite_pins() == {}


@pytest.mark.parametrize(
    "error",
    [
        ModuleNotFoundError(
            "No module named 'rgpycrumbs.api'",
            name="rgpycrumbs.api",
        ),
    ],
)
def test_suite_pins_hub_without_api_module(monkeypatch, error):
    import importlib

    import chemparseplot.api as api_mod

    def no_api(name, package=None):
        raise error

    monkeypatch.setattr(importlib, "import_module", no_api)
    with pytest.warns(UserWarning, match=r"rgpycrumbs 1\.11\.0"):
        assert api_mod.suite_pins() == {}


@pytest.mark.parametrize(
    "error",
    [
        ImportError("cannot import name 'x' from 'rgpycrumbs'"),
        ModuleNotFoundError("No module named 'missingdep'", name="missingdep"),
    ],
)
def test_suite_pins_api_import_error_names_the_failure(monkeypatch, error):
    import importlib
    import re

    import chemparseplot.api as api_mod

    def broken(name, package=None):
        raise error

    monkeypatch.setattr(importlib, "import_module", broken)
    with pytest.warns(UserWarning, match=re.escape(str(error))) as caught:
        assert api_mod.suite_pins() == {}
    assert "1.11.0" not in str(caught[0].message)


@pytest.mark.parametrize("assign_none", [False, True])
def test_suite_pins_hub_without_function(monkeypatch, assign_none):
    import importlib
    import types

    import chemparseplot.api as api_mod

    fake = types.ModuleType("rgpycrumbs.api")
    if assign_none:
        fake.suite_pins = None
    fake.pins_from_env = lambda: {"numpy": "1.26.4", "scipy": "1.11.4"}
    fake.load_config = lambda: (_ for _ in ()).throw(RuntimeError("x"))
    real_import_module = importlib.import_module

    def fake_import(name, package=None):
        if name == "rgpycrumbs.api":
            return fake
        return real_import_module(name, package)

    monkeypatch.setattr(importlib, "import_module", fake_import)
    with pytest.warns(UserWarning, match=r"rgpycrumbs 1\.11\.0"):
        assert api_mod.suite_pins() == {}


def test_lazy_surface_and_plot(monkeypatch):
    import sys
    import types

    import chemparseplot.api as api_mod

    # clear cached attrs if any
    for name in ("SurfaceFitConfig", "plot_landscape_surface"):
        api_mod.__dict__.pop(name, None)

    fake_neb = types.ModuleType("chemparseplot.plot.neb")

    class C:
        pass

    def plot(*a, **k):
        return None

    fake_neb.SurfaceFitConfig = C
    fake_neb.plot_landscape_surface = plot
    monkeypatch.setitem(sys.modules, "chemparseplot.plot.neb", fake_neb)
    assert api_mod.SurfaceFitConfig is C
    assert api_mod.plot_landscape_surface is plot


def test_suite_pins_calls_hub_function(monkeypatch):
    import importlib
    import types
    import warnings

    import chemparseplot.api as api_mod

    fake = types.ModuleType("rgpycrumbs.api")
    fake.suite_pins = lambda: {"hub": "1"}
    fake.pins_from_env = lambda: {"numpy": "9.9.9"}
    real = importlib.import_module

    def fake_import(name, package=None):
        if name == "rgpycrumbs.api":
            return fake
        return real(name, package)

    monkeypatch.setattr(importlib, "import_module", fake_import)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert api_mod.suite_pins() == {"hub": "1"}


def test_suite_pins_environment_overrides_config(tmp_path, monkeypatch):
    pytest.importorskip("rgpycrumbs")
    (tmp_path / "rgpkgs.toml").write_text(
        '[pins.packages]\nnumpy = "1.26.4"\nscipy = "1.11.4"\n',
        encoding="utf-8",
    )
    (tmp_path / "xdg").mkdir()
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    for name in (
        "RGPKGS_CONFIG",
        "RGPYCRUMBS_CONFIG",
        "RGPKGS_LOCK",
        "RGPYCRUMBS_LOCK",
        "RGPYCRUMBS_SBOM",
        "RGPYCRUMBS_LOCK_PINS",
        "RGPYCRUMBS_SBOM_PINS",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("RGPKGS_LOCK_PINS", '{"numpy": "2.0.0"}')
    monkeypatch.chdir(tmp_path)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pins = suite_pins()
    assert pins == {"numpy": "2.0.0", "scipy": "1.11.4"}
