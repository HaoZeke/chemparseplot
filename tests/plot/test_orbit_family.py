"""The orbits of a corpus are drawn together, with the rates they gave."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from chemparseplot.parse.spectral_instanton import OracleBatch, OrbitRecord, StoredOrbit
from chemparseplot.parse.spectral_rate import read_rate_report
from chemparseplot.plot.palette import contrast_ratio
from chemparseplot.plot.spectral_instanton import (
    plot_orbit_corpus_figure,
    plot_orbit_family,
)
from chemparseplot.units import Q_

plt = pytest.importorskip("matplotlib.pyplot")

REPORT = Path(__file__).parents[1] / "fixtures/spectral_instanton/eckart-report.json"
NODES = 17


def orbit(kelvin, depth):
    """Four atoms at rest whose energy lies ``depth`` eV lower at τ = β/4."""
    phase = np.linspace(0, 0.5, NODES)
    positions = np.zeros((NODES, 4, 3))
    positions[:, :, 2] = [1.5, 0.0, 0.9, 2.8]
    batch = OracleBatch(
        positions=Q_(positions, "angstrom"),
        energy=Q_(1.0 - depth * np.sin(2 * np.pi * phase), "eV"),
        forces=Q_(np.zeros_like(positions), "eV/angstrom"),
        masses=Q_([1.0, 12.0, 1.0, 12.0], "amu"),
        mobile=np.ones(4, dtype=bool),
        cell=Q_([10.0, 10.0, 10.0], "angstrom"),
        angles=Q_([90.0, 90.0, 90.0], "degree"),
        atom_ids=(7, 3, 4, 9),
        symbols=("H", "C", "H", "C"),
    )
    return OrbitRecord(
        batch,
        node=np.arange(NODES),
        phase=phase,
        temperature=Q_(kelvin, "kelvin"),
        reference=Q_(1.0, "eV"),
        nodes=NODES,
        cosines=3,
        converged=True,
    )


def stored(kelvin, depth, trajectory, *, reported=True):
    """An orbit of a corpus, with the report of the quickstart at its temperature."""
    document = json.loads(REPORT.read_text(encoding="utf-8"))
    row = copy.deepcopy(document["results"][0])
    row["temperature_k"] = kelvin
    document["results"] = [row]
    return StoredOrbit(
        trajectory=trajectory,
        source="solver",
        orbit=orbit(kelvin, depth),
        report=read_rate_report(document) if reported else None,
    )


@pytest.fixture
def ax():
    figure, axis = plt.subplots()
    yield axis
    plt.close(figure)


def test_a_family_runs_from_the_hottest_orbit_to_the_coldest(ax):
    lines = plot_orbit_family(ax, [orbit(150, 0.3), orbit(300, 0.1)])
    assert [line.get_label() for line in lines] == ["300 K", "150 K"]
    np.testing.assert_allclose(lines[0].get_ydata().min(), -100.0)
    np.testing.assert_allclose(lines[1].get_ydata().min(), -300.0)
    assert ax.get_ylabel() == "Energy relative to reference (meV)"
    assert lines[0].get_linestyle() != lines[1].get_linestyle()


@pytest.mark.parametrize("background", ["white", "black"])
def test_the_contrast_of_a_family_grows_toward_the_coldest_orbit(ax, background):
    ax.set_facecolor(background)
    records = [orbit(kelvin, 0.1) for kelvin in (150, 300, 200, 250, 100)]
    lines = plot_orbit_family(ax, records)
    contrasts = [contrast_ratio(line.get_color(), background) for line in lines]
    assert contrasts == sorted(contrasts)
    assert contrasts[0] >= 3
    (alone,) = plot_orbit_family(ax, records[:1])
    assert alone.get_color() == lines[-1].get_color()


def test_a_family_that_leaves_one_ev_stays_in_ev(ax):
    lines = plot_orbit_family(ax, [orbit(150, 1.5), orbit(300, 0.1)], linewidth=3)
    np.testing.assert_allclose(lines[0].get_ydata().min(), -0.1)
    assert ax.get_ylabel() == "Energy relative to reference (eV)"
    assert [line.get_linewidth() for line in lines] == [3, 3]


def test_a_family_needs_an_orbit(ax):
    with pytest.raises(ValueError, match="no orbit to plot"):
        plot_orbit_family(ax, [])
    assert not ax.lines


def test_the_corpus_figure_joins_the_stored_reports():
    orbits = [
        stored(300.0, 0.1, 1),
        stored(150.0, 0.3, 2),
        stored(100.0, 0.4, 3, reported=False),
    ]
    fig, axes = plot_orbit_corpus_figure(orbits)
    try:
        family, rates, budget = axes
        assert [line.get_label() for line in family.lines] == ["300 K", "150 K", "100 K"]
        assert family.get_ylabel() == "Energy (meV)"
        (points,) = rates.containers
        np.testing.assert_allclose(points[0].get_xdata(), [1000 / 300, 1000 / 150])
        assert budget.lines
    finally:
        plt.close(fig)


def test_the_corpus_figure_needs_a_report():
    with pytest.raises(ValueError, match="no orbit has a rate report"):
        plot_orbit_corpus_figure([stored(300.0, 0.1, 1, reported=False)])
    with pytest.raises(ValueError, match="no orbit to plot"):
        plot_orbit_corpus_figure([])
