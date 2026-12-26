"""The plots of a rate report draw what the report holds, with its units."""

import copy
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pytest

from chemparseplot.parse.spectral_rate import read_rate_report
from chemparseplot.plot.spectral_rate import (
    plot_bar_budget,
    plot_ln_kappa,
    plot_rate_constants,
    plot_rate_figure,
    plot_rates,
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
            "harmonic_tst": _constant(-45.0 - 1000 / kelvin, None),
            "recommended": _constant(-43.5 - 800 / kelvin, 0.3),
            "plain_instanton": _constant(-43.0 - 800 / kelvin, 0.5),
        }
    return document


def _constant(ln_value, bar):
    value = math.exp(ln_value)
    return {
        "value": value,
        "ln_value": ln_value,
        "bar": bar,
        "lower": None if bar is None else value * math.exp(-bar),
        "upper": None if bar is None else value * math.exp(bar),
        "numerical_bar": 5e-5,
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


def test_the_crossover_has_its_name_above_its_line(ax):
    document = _document()
    plot_rates(ax, read_rate_report(document))
    (name,) = ax.texts
    assert name.get_text() == r"$T_\mathrm{c}$"
    ax.figure.draw_without_rendering()
    box, panel = name.get_window_extent(), ax.get_window_extent()
    line = ax.transData.transform((1000 / 300, 0))[0]
    assert box.y0 >= panel.y1
    np.testing.assert_allclose((box.x0 + box.x1) / 2, line, atol=1)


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
    assert ax.get_ylabel() == "Surface calls"


def test_rate_constants_are_drawn_by_their_logarithms(ax):
    report = read_rate_report(_with_constants(_document()))
    harmonic, plain, recommended = plot_rate_constants(ax, report)
    logarithms = [row.rate_constant.plain_instanton.ln_value for row in report.rows]
    np.testing.assert_allclose(
        plain.lines[0].get_ydata(), np.array(logarithms) / math.log(10)
    )
    np.testing.assert_allclose(harmonic.lines[0].get_xdata(), [1000 / 150, 10])
    assert ax.get_ylabel() == r"$\log_{10}(k/\mathrm{cm}^{3}\,\mathrm{s}^{-1})$"
    labels = [series.get_label() for series in (harmonic, plain, recommended)]
    assert labels == ["harmonic TST", "plain instanton", "recommended"]


def test_a_constant_is_drawn_at_the_temperatures_that_have_it(ax):
    document = _with_constants(_document())
    document["results"][1]["rate_constant"]["plain_instanton"] = None
    _, plain, recommended = plot_rate_constants(ax, read_rate_report(document))
    np.testing.assert_allclose(plain.lines[0].get_xdata(), [1000 / 150])
    np.testing.assert_allclose(recommended.lines[0].get_xdata(), [1000 / 150, 10])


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
            "Surface calls",
        ]
    finally:
        plt.close(figure)


@pytest.mark.parametrize("columns", ["single", "double"])
@pytest.mark.parametrize("constants", [False, True])
@pytest.mark.parametrize("temperatures", [(150.0, 100.0), (300.0, 250.0, 200.0, 150.0)])
def test_every_panel_of_the_figure_has_room(columns, constants, temperatures):
    document = _document(temperatures)
    if constants:
        document = _with_constants(document)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="constrained_layout not applied")
        figure, axes = plot_rate_figure(read_rate_report(document), columns=columns)
        figure.draw_without_rendering()
    try:
        inches = [axis.get_window_extent().width / figure.dpi for axis in axes]
        assert min(inches) > 1.2
        # Every line has its name at its end, so no panel needs a legend.
        assert not any(axis.get_legend() for axis in axes)
        names = [{text.get_text() for text in axis.texts} for axis in axes]
        if constants:
            assert names[0] >= {"harmonic TST", "plain instanton", "recommended"}
        assert names[1] >= {"continuum", "orbit", "rounding", "total"}
        assert names[2] >= {"forces", "Hessian-vector\nproducts"}
        # The title of an axis is no longer than the axis.
        for axis in axes:
            title = axis.yaxis.label.get_window_extent()
            assert title.height <= axis.get_window_extent().height
    finally:
        plt.close(figure)


def test_a_negligible_part_of_the_bar_can_be_left_out(ax):
    report = read_rate_report(_document())
    lines = plot_bar_budget(ax, report, smallest_share=1e-6)
    # The determinant has 7e-24 of a bar of 8e-8, and rounding 6e-12.
    assert [line.get_label() for line in lines] == [
        "continuum",
        "orbit",
        "rounding",
        "total",
    ]
