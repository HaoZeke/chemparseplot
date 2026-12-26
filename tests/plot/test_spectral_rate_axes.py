"""The plots of a rate report draw what the report holds, with its units."""

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest

from chemparseplot.parse.spectral_rate import read_rate_report
from chemparseplot.plot.spectral_rate import (
    plot_bar_budget,
    plot_ln_kappa,
    plot_rate_constants,
    plot_rate_figure,
    plot_surface_calls,
)

plt = pytest.importorskip("matplotlib.pyplot")

REPORT = Path(__file__).parents[1] / "fixtures/spectral_instanton/eckart-report.json"


def _document(temperatures=(150.0, 100.0)):
    """The report of the quickstart with one copy of its row per temperature."""
    document = json.loads(REPORT.read_text(encoding="utf-8"))
    row = document["results"][0]
    document["results"] = []
    for index, kelvin in enumerate(temperatures):
        copied = copy.deepcopy(row)
        copied["temperature_k"] = kelvin
        copied["ln_kappa"] = row["ln_kappa"] + index
        copied["evaluations"]["forces"] = row["evaluations"]["forces"] * (index + 1)
        document["results"].append(copied)
    return document


def _with_constants(document):
    for row in document["results"]:
        kelvin = row["temperature_k"]
        row["rate_constant"] = {
            "unit": "cm3/s",
            "harmonic_tst": _constant(-45.0 - 1000 / kelvin, 1e-8),
            "instanton": _constant(-43.0 - 800 / kelvin, 5e-5),
        }
    return document


def _constant(ln_value, bar):
    value = math.exp(ln_value)
    return {
        "value": value,
        "lower": value * math.exp(-bar),
        "upper": value * math.exp(bar),
        "ln_value": ln_value,
        "bar": bar,
    }


@pytest.fixture
def ax():
    figure, axis = plt.subplots()
    yield axis
    plt.close(figure)


def test_ln_kappa_is_drawn_against_inverse_temperature(ax):
    report = read_rate_report(_document())
    container = plot_ln_kappa(ax, report)
    line = container.lines[0]
    np.testing.assert_allclose(line.get_xdata(), [1000 / 150, 10])
    np.testing.assert_allclose(
        line.get_ydata(), [row.ln_kappa for row in report.rows], rtol=0
    )
    assert ax.get_xlabel() == r"$1000\,\mathrm{K}/T$"
    assert ax.get_ylabel() == r"$\ln\kappa$"
    (crossover,) = [
        artist for artist in ax.lines if artist.get_label() == r"$T_\mathrm{c}$"
    ]
    np.testing.assert_allclose(crossover.get_xdata(), [1000 / 300, 1000 / 300])


def test_a_refused_temperature_has_no_point(ax):
    document = _document()
    document["results"][1].update(
        ln_kappa=None, refusal={"kind": "orbit", "reason": "no orbit"}
    )
    container = plot_ln_kappa(ax, read_rate_report(document))
    np.testing.assert_allclose(container.lines[0].get_xdata(), [1000 / 150])


def test_a_report_without_a_rate_is_refused(ax):
    document = _document((150.0,))
    document["results"][0].update(
        ln_kappa=None, refusal={"kind": "orbit", "reason": "no orbit"}
    )
    with pytest.raises(ValueError, match="no temperature with a rate"):
        plot_ln_kappa(ax, read_rate_report(document))


def test_the_budget_has_a_line_for_every_part_above_zero(ax):
    report = read_rate_report(_document())
    lines = plot_bar_budget(ax, report)
    labels = [line.get_label() for line in lines]
    # The symmetry and the product shares of the quickstart report are zero.
    assert labels == ["continuum", "determinant", "orbit", "rounding", "total"]
    assert ax.get_yscale() == "log"
    assert ax.get_xlabel() == "Temperature (K)"
    np.testing.assert_allclose(lines[-1].get_ydata(), [row.bar for row in report.rows])
    np.testing.assert_allclose(lines[2].get_ydata(), [5e-8, 5e-8])


def test_the_calls_of_refused_temperatures_are_drawn(ax):
    document = _document()
    document["results"][1].update(
        ln_kappa=None, refusal={"kind": "orbit", "reason": "no orbit"}
    )
    forces, products = plot_surface_calls(ax, read_rate_report(document))
    np.testing.assert_allclose(forces.get_xdata(), [150, 100])
    np.testing.assert_allclose(forces.get_ydata(), [1393, 2786])
    np.testing.assert_allclose(products.get_ydata(), [3869, 3869])
    assert (forces.get_label(), products.get_label()) == (
        "forces",
        "Hessian-vector products",
    )
    assert ax.get_yscale() == "log"
    assert ax.get_ylabel() == "Calls of the surface"


def test_rate_constants_are_drawn_by_their_logarithms(ax):
    report = read_rate_report(_with_constants(_document()))
    harmonic, instanton = plot_rate_constants(ax, report)
    np.testing.assert_allclose(
        instanton.lines[0].get_ydata(),
        [row.instanton.ln_value / math.log(10) for row in report.rows],
    )
    np.testing.assert_allclose(harmonic.lines[0].get_xdata(), [1000 / 150, 10])
    assert ax.get_ylabel() == r"$\log_{10}(k/\mathrm{cm}^{3}\,\mathrm{s}^{-1})$"
    assert harmonic.get_label() == "harmonic TST"
    assert instanton.get_label() == "instanton"


def test_a_report_without_constants_has_no_arrhenius_plot(ax):
    with pytest.raises(ValueError, match="no rate constants"):
        plot_rate_constants(ax, read_rate_report(_document()))


@pytest.mark.parametrize("columns", ["single", "double"])
@pytest.mark.parametrize("constants", [False, True])
def test_the_figure_has_three_panels(columns, constants):
    document = _with_constants(_document()) if constants else _document()
    figure, axes = plot_rate_figure(read_rate_report(document), columns=columns)
    try:
        assert len(axes) == 3
        first = (
            r"$\log_{10}(k/\mathrm{cm}^{3}\,\mathrm{s}^{-1})$"
            if constants
            else r"$\ln\kappa$"
        )
        assert [axis.get_ylabel() for axis in axes] == [
            first,
            r"Error bar of $\ln\kappa$",
            "Calls of the surface",
        ]
    finally:
        plt.close(figure)
