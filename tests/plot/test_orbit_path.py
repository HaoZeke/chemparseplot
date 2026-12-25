"""The path figure shows where the atoms of an orbit are, at true scale."""

import dataclasses

import numpy as np
import pytest

from chemparseplot.parse.spectral_instanton import OracleBatch, OrbitRecord
from chemparseplot.plot.molecule import ELEMENT_COLORS
from chemparseplot.plot.spectral_instanton import (
    plot_orbit_distances,
    plot_orbit_figure,
    plot_orbit_path,
)
from chemparseplot.units import Q_

plt = pytest.importorskip("matplotlib.pyplot")
patches = pytest.importorskip("matplotlib.patches")
text = pytest.importorskip("matplotlib.text")

NODES = 17
TRANSFER = (7, 3, 9)


def orbit(*, bend=0.0, shift=(0.0, 0.0, 0.0), energy=0.1, spectator=(0.9, 0.0, -0.5)):
    """An atom that moves from an acceptor (9) to a donor (3), with a spectator (4).

    The axis is z. A bent path leaves it along y.
    """
    phase = np.linspace(0, 0.5, NODES)
    swing = np.cos(2 * np.pi * phase)
    positions = np.zeros((NODES, 4, 3))
    positions[:, 0, 2] = 1.5 + 0.4 * swing
    positions[:, 0, 1] = bend * (1 + swing) / 2
    positions[:, 2] = spectator
    positions[:, 3, 2] = 2.8
    positions = (positions + shift) % 10.0
    batch = OracleBatch(
        positions=Q_(positions, "angstrom"),
        energy=Q_(1.0 - energy * swing**2, "eV"),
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
        temperature=Q_(200, "kelvin"),
        reference=Q_(1.0, "eV"),
        nodes=NODES,
        cosines=3,
        converged=True,
    )


@pytest.fixture
def ax():
    figure, axis = plt.subplots()
    yield axis
    plt.close(figure)


def centres(ax, atoms=4):
    discs = [p.center for p in ax.patches if isinstance(p, patches.Circle)]
    return np.array(discs).reshape(-1, atoms, 2)


def words(ax):
    return {t.get_text() for t in ax.texts if isinstance(t, text.Annotation)} - {""}


@pytest.mark.parametrize("shift", [(0, 0, 0), (5, 5, 9.0)])
@pytest.mark.parametrize("bend", [0.0, 0.3])
def test_a_path_is_drawn_from_donor_to_acceptor_at_true_scale(ax, bend, shift):
    plot_orbit_path(ax, orbit(bend=bend, shift=shift), TRANSFER, images=5)
    drawn = centres(ax)
    assert drawn.shape == (5, 4, 2)
    moving, donor, _, acceptor = drawn.transpose(1, 0, 2)
    np.testing.assert_allclose(acceptor - donor, [[2.8, 0]] * 5, atol=1e-9)
    # Equal steps of time: the atom starts at 1.9 and ends at 1.1 from the donor.
    swing = np.cos(np.linspace(0, np.pi, 5))
    np.testing.assert_allclose((moving - donor)[:, 0], 1.5 + 0.4 * swing, atol=1e-9)
    np.testing.assert_allclose((moving - donor)[:, 1], bend * (1 + swing) / 2, atol=1e-9)
    assert ax.get_aspect() == 1
    assert words(ax) == {r"$\tau=0$", r"$\beta/2$"}


def test_a_straight_path_is_turned_until_no_atoms_overlap(ax):
    plot_orbit_path(ax, orbit(), TRANSFER)
    last = centres(ax)[-1]
    # The spectator is 0.9 off the axis, and the picture shows all of it.
    assert abs(last[2, 1] - last[1, 1]) == pytest.approx(0.9, abs=1e-3)


def test_a_bent_path_is_turned_a_little_to_show_a_hidden_atom(ax):
    plot_orbit_path(ax, orbit(bend=0.3, spectator=(1.5, 0.0, 0.0)), TRANSFER)
    first, last = centres(ax)[[0, -1]]
    # In the plane of the bend the spectator lies exactly behind the donor.
    turn = np.arcsin(abs(last[2, 1] - last[1, 1]) / 1.5)
    assert 0 < np.degrees(turn) < 20
    radii = [p.radius for p in ax.patches if isinstance(p, patches.Circle)][1:3]
    assert abs(last[2, 1] - last[1, 1]) >= 0.75 * sum(radii)
    assert first[0, 1] - first[1, 1] == pytest.approx(0.3 * np.cos(turn))


def test_an_atom_that_is_not_drawn_does_not_turn_the_picture(ax):
    hidden = orbit(bend=0.3, spectator=(1.5, 0.0, 0.0))
    plot_orbit_path(ax, hidden, TRANSFER, atoms=[])
    first = centres(ax, atoms=3)[0]
    assert first[0, 1] - first[1, 1] == pytest.approx(0.3)


def test_the_moving_atom_does_not_look_like_another_element(ax):
    from matplotlib.colors import to_hex

    plot_orbit_path(ax, orbit(), TRANSFER)
    moving = [p for p in ax.patches if isinstance(p, patches.Circle)][-4]
    assert to_hex(moving.get_facecolor()).upper() not in ELEMENT_COLORS.values()


def test_later_images_are_darker_and_cover_earlier_ones(ax):
    plot_orbit_path(ax, orbit(), TRANSFER, images=3, moving_color="black")
    moving = [p for p in ax.patches if isinstance(p, patches.Circle)][::4]
    shades = [p.get_facecolor()[0] for p in moving]
    assert shades == sorted(shades, reverse=True)
    assert shades[-1] == 0
    order = [p.get_zorder() for p in moving]
    assert order == sorted(order)


def test_only_the_listed_atoms_and_the_transfer_are_drawn(ax):
    plot_orbit_path(ax, orbit(), TRANSFER, images=2, atoms=[7])
    assert centres(ax, atoms=3).shape == (2, 3, 2)


def test_an_orbit_without_its_turning_points_has_no_arrow(ax):
    full = orbit()
    batch = dataclasses.replace(
        full.batch,
        positions=full.batch.positions[:9],
        energy=full.batch.energy[:9],
        forces=full.batch.forces[:9],
    )
    part = dataclasses.replace(
        full, batch=batch, node=full.node[:9], phase=full.phase[:9], converged=False
    )
    plot_orbit_path(ax, part, TRANSFER)
    assert not words(ax)


@pytest.mark.parametrize(
    ("transfer", "options", "message"),
    [
        ((7, 3), {}, "three different atoms"),
        ((7, 3, 7), {}, "three different atoms"),
        ((7, 3, 1), {}, "atom 1 is not in the orbit"),
        (TRANSFER, {"atoms": [2]}, r"atoms \[2\] are not in the orbit"),
        (TRANSFER, {"images": 1}, "first and the last"),
    ],
)
def test_a_path_refuses_atoms_and_images_it_cannot_draw(ax, transfer, options, message):
    with pytest.raises(ValueError, match=message):
        plot_orbit_path(ax, orbit(), transfer, **options)
    assert not ax.patches


@pytest.mark.parametrize("shift", [(0, 0, 0), (0, 0, 9.0)])
def test_distances_are_those_of_the_two_bonds(ax, shift):
    breaking, forming = plot_orbit_distances(ax, orbit(shift=shift), TRANSFER)
    np.testing.assert_allclose(breaking.get_ydata()[[0, -1]], [1.9, 1.1])
    np.testing.assert_allclose(forming.get_ydata()[[0, -1]], [0.9, 1.7])
    assert breaking.get_label() == "C\N{EN DASH}H"
    assert forming.get_label() == "H\N{EN DASH}C"
    assert breaking.get_linestyle() != forming.get_linestyle()


def test_a_path_that_crosses_a_boundary_has_no_jump(ax):
    # The moving atom goes from z = 10.4 to 9.6 in a cell of 10, stored wrapped.
    crossing = orbit(shift=(0, 0, 8.5))
    stored = crossing.batch.positions.magnitude[:, 0, 2]
    assert np.abs(np.diff(stored)).max() > 5
    breaking, forming = plot_orbit_distances(ax, crossing, TRANSFER)
    swing = np.cos(2 * np.pi * crossing.phase)
    np.testing.assert_allclose(breaking.get_ydata(), 1.5 + 0.4 * swing)
    np.testing.assert_allclose(forming.get_ydata(), 1.3 - 0.4 * swing)


def test_the_nearest_image_is_found_in_a_skewed_cell(ax):
    plain = orbit()
    cell = np.array([[10.0, 0, 0], [0, 10.0, 0], [0, 7.0, 5.0]])
    positions = plain.batch.positions.magnitude.copy()
    positions[:, 3] += cell[1] - cell[2]
    # Rounding the fractional offset leaves the acceptor far from the donor.
    offset = positions[0, 3] - positions[0, 1]
    rounded = offset - np.round(np.linalg.solve(cell.T, offset)) @ cell
    assert np.linalg.norm(rounded) > 5
    batch = dataclasses.replace(
        plain.batch,
        positions=Q_(positions, "angstrom"),
        lattice_vectors=Q_(cell, "angstrom"),
    )
    _, forming = plot_orbit_distances(
        ax, dataclasses.replace(plain, batch=batch), TRANSFER
    )
    np.testing.assert_allclose(forming.get_ydata()[[0, -1]], [0.9, 1.7])


@pytest.mark.parametrize(
    ("columns", "width", "energy", "unit", "lowest"),
    [("double", 7.0, 0.1, "meV", -100), ("single", 3.33, 2.0, "eV", -2)],
)
def test_the_figure_has_the_journal_width(columns, width, energy, unit, lowest, caplog):
    with plt.rc_context():
        fig, axes = plot_orbit_figure(
            orbit(energy=energy), TRANSFER, columns=columns, reference_label="saddle"
        )
        assert fig.get_figwidth() == pytest.approx(width, abs=0.01)
        assert axes[2].get_ylabel() == f"Energy ({unit})"
        assert axes[2].lines[0].get_ydata().min() == pytest.approx(lowest)
        assert "saddle" in words(axes[2])
        letters = [t.get_text() for ax in axes for t in ax.texts]
        assert {"(a)", "(b)", "(c)"} <= set(letters)
        fig.canvas.draw()
        assert not caplog.records
        plt.close(fig)
