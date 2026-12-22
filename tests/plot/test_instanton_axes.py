"""Rate and orbit axes state their units and refuse data that contradict them."""

import numpy as np
import pint
import pytest

from chemparseplot.plot.kinetics import plot_arrhenius
from chemparseplot.plot.spectral_instanton import plot_orbit_energy
from chemparseplot.units import Q_, energy_quantity

plt = pytest.importorskip("matplotlib.pyplot")


@pytest.fixture
def ax():
    figure, axis = plt.subplots()
    yield axis
    plt.close(figure)


@pytest.mark.parametrize(
    ("energy", "reference", "expected", "unit"),
    [
        (Q_([1.0, 1.5, 2.0], "eV"), Q_(1.0, "eV"), [0, 0.5, 1], "eV"),
        (Q_([1.0, 1.5, 2.0], "hartree"), Q_(27.211386245988, "eV"), [0, 0.5, 1], "E_h"),
        (Q_([1.0, 1.5, 2.0], "eV"), Q_(1000.0, "meV"), [0, 0.5, 1], "eV"),
        (
            energy_quantity([1.0, 1.5, 2.0], "kcal/mol"),
            energy_quantity(1.0, "kcal/mol"),
            [0, 0.5, 1],
            "kcal/mol",
        ),
    ],
)
def test_orbit_energies_are_relative_and_labelled(ax, energy, reference, expected, unit):
    line = plot_orbit_energy(ax, [0, 0.25, 0.5], energy, reference, color="black")
    np.testing.assert_allclose(line.get_ydata(), expected, atol=1e-8)
    np.testing.assert_array_equal(line.get_xdata(), [0, 0.25, 0.5])
    assert ax.get_ylabel() == f"Energy relative to reference ({unit})"
    assert ax.get_xlabel() == r"Fractional imaginary time $\tau/\beta$"
    assert line.get_color() == "black"


@pytest.mark.parametrize(
    "phase",
    [
        [0, 0.25],
        [[0, 0.25, 0.5]],
        [0, 0.5, 0.25],
        [0, 0.25, 0.25],
        [0, np.nan, 0.5],
        [-0.1, 0.25, 0.5],
        [0, 0.25, 1.1],
        [0, 25, 50],
    ],
)
def test_an_orbit_needs_increasing_times_within_one_period(ax, phase):
    with pytest.raises(ValueError, match="imaginary time"):
        plot_orbit_energy(ax, phase, Q_([1.0, 2.0, 3.0], "eV"), Q_(1.0, "eV"))
    assert not ax.lines


def test_orbit_values_must_be_finite_energies(ax):
    with pytest.raises(ValueError, match="finite"):
        plot_orbit_energy(ax, [0, 0.5], Q_([1.0, np.inf], "eV"), Q_(1.0, "eV"))
    with pytest.raises(pint.DimensionalityError):
        plot_orbit_energy(ax, [0, 0.5], Q_([1.0, 2.0], "eV"), Q_(1.0, "angstrom"))
    with pytest.raises(pint.DimensionalityError):
        plot_orbit_energy(ax, [0, 0.5], Q_([1.0, 2.0], "bohr"), Q_(1.0, "angstrom"))
    assert not ax.lines


def test_an_arrhenius_plot_converts_the_temperature(ax):
    curve = plot_arrhenius(ax, Q_([-73.15, 226.85], "degC"), [-3.0, 4.0], marker="o")
    np.testing.assert_allclose(curve.get_xdata(), [5, 2])
    np.testing.assert_array_equal(curve.get_ydata(), [-3, 4])
    assert ax.get_xlabel() == r"$1000\,\mathrm{K}/T$"
    assert ax.get_ylabel() == r"$\log_{10}(k/\mathrm{s}^{-1})$"
    assert curve.get_marker() == "o"


@pytest.mark.parametrize(
    ("temperature", "rates", "message"),
    [
        ([200.0], [1.0, 2.0], "matching"),
        ([[200.0, 300.0]], [[1.0, 2.0]], "matching"),
        ([200.0, 0.0], [1.0, 2.0], "temperatures"),
        ([200.0, np.nan], [1.0, 2.0], "temperatures"),
        ([200.0, 300.0], [1.0, -np.inf], "log rates"),
        ([200.0, 300.0], [np.nan, 1.0], "log rates"),
    ],
)
def test_an_arrhenius_plot_refuses_unusable_points(ax, temperature, rates, message):
    with pytest.raises(ValueError, match=message):
        plot_arrhenius(ax, Q_(temperature, "kelvin"), rates)
    assert not ax.lines


def test_an_arrhenius_plot_refuses_a_rate_that_still_has_a_unit(ax):
    with pytest.raises(pint.DimensionalityError):
        plot_arrhenius(ax, Q_([200.0, 300.0], "kelvin"), Q_([1.0, 2.0], "1/s"))
    with pytest.raises(pint.DimensionalityError):
        plot_arrhenius(ax, Q_([200.0, 300.0], "eV"), [1.0, 2.0])
    curve = plot_arrhenius(ax, Q_([200.0, 300.0], "kelvin"), Q_([1.0, 2.0], ""))
    np.testing.assert_array_equal(curve.get_ydata(), [1, 2])
