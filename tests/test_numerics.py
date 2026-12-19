# SPDX-License-Identifier: MIT
"""Scale, atom-count and cell-angle conventions across trajectory readers."""

import math

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator

from chemparseplot._geometry import path_distance, row_norms
from chemparseplot.parse.representation import basin_coordinate
from chemparseplot.parse.surrogate.gpr_optim import project_on_path
from chemparseplot.parse.trajectory.band_h5 import _lengths_angles
from chemparseplot.parse.trajectory.neb import (
    compute_cumulative_distance,
    compute_tangent_force,
)


@pytest.mark.parametrize("scale", [1e-200, 1.0, 1e200])
def test_two_atom_band_keeps_length_and_force_conventions(scale):
    step = np.array([[3.0, 4.0, 0.0], [0.0, 0.0, 0.0]]) * scale
    positions = np.stack([0 * step, step, 2 * step])
    band = [Atoms("HH", positions=xyz) for xyz in positions]
    band[1].calc = SinglePointCalculator(
        band[1], forces=np.array([[2.0, -4.0, 3.0], [0.0, 0.0, 6.0]])
    )
    np.testing.assert_allclose(
        compute_cumulative_distance(band) / scale, [0, 5, 10], rtol=1e-15
    )
    np.testing.assert_allclose(
        path_distance(positions, rmsd=True) / scale,
        np.array([0, 5, 10]) / math.sqrt(2),
        rtol=1e-15,
    )
    np.testing.assert_allclose(
        compute_tangent_force(band, [0.0, 2.0, 1.0]), [0.0, -2.0, 0.0], rtol=1e-15
    )


@pytest.mark.parametrize("scale", [1e-200, 1.0, 1e200])
def test_projection_onto_a_path_with_repeated_images(scale):
    path = np.array([[0.0, 0.0], [0.0, 0.0], [4.0, 0.0], [4.0, 2.0]]) * scale
    points = np.array([[2.0, 1.0], [5.0, 1.0], [-1.0, 0.0]]) * scale
    feet, distances = project_on_path(points, path, np.array([0.0, 0.0, 1.0, 3.0]))
    np.testing.assert_allclose(feet, [0.5, 2.0, 0.0], rtol=1e-15)
    np.testing.assert_allclose(distances / scale, [1.0, 1.0, 1.0], rtol=1e-15)


def test_basin_coordinate_with_finite_opposite_endpoints():
    limit = np.finfo(float).max
    cloud = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])[:, None] * limit
    np.testing.assert_allclose(
        basin_coordinate(cloud, cloud[0], cloud[-1]),
        [0.0, 0.25, 0.5, 0.75, 1.0],
        rtol=1e-15,
    )


def test_free_con_sidecar_preserves_atom_order_and_has_no_lattice():
    from types import SimpleNamespace

    from chemparseplot.parse.trajectory.band_h5 import _structure_from_frame

    frame = SimpleNamespace(
        atoms=[
            SimpleNamespace(symbol="H", atom_id=1),
            SimpleNamespace(symbol="C", atom_id=0),
        ],
        cell=[0.0, 0.0, 0.0],
        angles=[90.0] * 3,
        metadata={},
    )
    numbers, cell = _structure_from_frame(frame)
    np.testing.assert_array_equal(numbers, [6, 1])
    assert cell is None
    frame.cell = [3.0, 4.0, 5.0]
    _, cell = _structure_from_frame(frame)
    np.testing.assert_allclose(cell, np.diag(frame.cell), atol=4e-16)
    frame.metadata["pbc"] = [False, False, False]
    assert _structure_from_frame(frame)[1] is None


def test_cell_preserves_a_narrow_angle():
    lengths, angles = _lengths_angles(
        [[1.0, 0.0, 0.0], [1.0, 1e-13, 0.0], [0.0, 0.0, 2.0]]
    )
    np.testing.assert_allclose(lengths, [1.0, 1.0, 2.0], rtol=1e-15)
    np.testing.assert_allclose(
        angles, [90.0, 90.0, math.degrees(math.atan(1e-13))], rtol=2e-15
    )
    with pytest.raises(ValueError, match="nonzero"):
        _lengths_angles(np.zeros((3, 3)))


def test_strided_and_empty_displacements():
    rows = np.array([[3e200, 1.0, 4e200], [3e-200, 1.0, 4e-200]])
    np.testing.assert_allclose(row_norms(rows[:, ::2]), [5e200, 5e-200], rtol=1e-15)
    np.testing.assert_array_equal(row_norms(rows[:, :0]), [0.0, 0.0])
    np.testing.assert_array_equal(path_distance([]), [])
    with pytest.raises(ValueError, match="three coordinates"):
        path_distance(rows[:, ::2], rmsd=True)


@pytest.mark.parametrize("scale", [1e-200, 1.0, 1e200])
def test_band_fraction_and_force_maximum_are_scale_independent(monkeypatch, scale):
    from types import SimpleNamespace

    from chemparseplot.parse import descriptor
    from chemparseplot.parse.eon.con_trajectory import _fmax_from_forces

    forces = np.array([[3.0, 4.0, 0.0], [0.0, 0.0, 4.5]]) * scale
    for values in (forces, forces.ravel()):
        assert _fmax_from_forces(values) / scale == pytest.approx(5.0, rel=1e-15)
    frames = [
        SimpleNamespace(
            atoms=[SimpleNamespace(symbol="H"), SimpleNamespace(symbol="O")],
            xyz=np.array([[x, y, 0.0], [0.0, 0.0, 0.0]]) * scale,
            metadata={"energy": -0.5},
            forces_array=forces,
        )
        for x, y in [(0, 0), (3, 0), (3, 0), (3, 4)]
    ]
    monkeypatch.setattr(descriptor, "load_band_frames", lambda *_, **__: (frames, {}))
    band = descriptor.load_band_record("band.con")
    np.testing.assert_allclose(band.arc_length, [0, 3 / 7, 3 / 7, 1], rtol=1e-15)
    frames[:] = [frames[1], frames[1]]
    stationary = descriptor.load_band_record("band.con")
    np.testing.assert_array_equal(stationary.arc_length, [0, 0])


def test_sella_matches_the_requested_force_and_uses_each_frame_once():
    from chemparseplot.parse.sella.saddle_search import SellaLog, get_unique_frames

    unit = math.ldexp(1.0, 665)
    trajectory = []
    for strength in (6, 5, 5):
        atoms = Atoms("H")
        atoms.calc = SinglePointCalculator(atoms, forces=[[strength * unit, 0.0, 0.0]])
        trajectory.append(atoms)
    logs = [
        SellaLog(i, 0.0, -1.0, strength * unit, 0.0, 0.0, 0.0, i)
        for i, strength in enumerate((5, 6, 5))
    ]
    selected = get_unique_frames(trajectory, logs)
    assert [index for index, _ in selected] == [1, 0, 2]


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_orca_rmsd_uses_the_number_of_atoms(scale):
    from chemparseplot.parse.orca.neb.opi_parser import _calculate_rmsd

    reference = Atoms("H2", positions=np.zeros((2, 3)))
    other = Atoms("H2", positions=np.array([[3, 0, 0], [0, 4, 0]]) * scale)
    with np.errstate(over="raise", under="raise"):
        rmsd = _calculate_rmsd(reference, other)
    assert rmsd / scale == pytest.approx(5 / math.sqrt(2), rel=1e-15)


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_descriptor_separations_and_neighbours(scale):
    from chemparseplot._geometry import pairwise_distances
    from chemparseplot.plot.disconnectivity import dedup, knn_graph
    from chemparseplot.plot.landscape import median_sigma

    matrix = np.array([[0, 0], [0, 3], [4, 0]], dtype=float) * scale
    with np.errstate(over="raise", under="raise"):
        distances = pairwise_distances(matrix[:, ::-1], matrix[1:, ::-1])
        sigma = median_sigma(matrix, np.random.default_rng(123))
        graph = knn_graph(matrix, k=1)
        keep = dedup(matrix, [1, 2, 0], 3.5 * scale)
    np.testing.assert_allclose(distances / scale, [[3, 4], [0, 5], [5, 0]], rtol=1e-15)
    assert sigma / scale == pytest.approx(4, rel=1e-15)
    np.testing.assert_array_equal(graph.toarray() > 0, [[0, 1, 1], [1, 0, 0], [1, 0, 0]])
    np.testing.assert_array_equal(keep, [2, 0])
    np.testing.assert_array_equal(knn_graph(matrix).diagonal(), [0, 0, 0])
    assert pairwise_distances(matrix[:0], matrix).shape == (0, 3)


def test_pairwise_distances_span_blocks_and_preserve_empty_axes():
    from chemparseplot._geometry import pairwise_distances

    steps = np.arange(257, dtype=float)
    points = steps[:, None] * [3, 4, 0]
    expected = 5 * np.abs(steps[:, None] - steps)
    np.testing.assert_allclose(pairwise_distances(points), expected, rtol=1e-15)
    assert pairwise_distances(points, points[:0]).shape == (len(points), 0)
    np.testing.assert_array_equal(pairwise_distances(points[:2, :0]), np.zeros((2, 2)))
    with pytest.raises(ValueError, match="matching coordinate dimensions"):
        pairwise_distances(points, points[:, :1])
    with pytest.raises(ValueError, match="two axes"):
        pairwise_distances(points[0])


def test_changed_bonds_rank_finite_contractions_by_size():
    from chemparseplot.plot.reaction import changed_bonds

    reactant = Atoms("C3", positions=[[0, 0, 0], [2e200, 0, 0], [3e200, 0, 0]])
    product = Atoms("C3", positions=[[0, 0, 0], [1.5, 0, 0], [3, 0, 0]])
    with np.errstate(over="raise"):
        assert changed_bonds(reactant, product) == [(1, 2), (2, 3)]
