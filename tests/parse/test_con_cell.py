# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT
"""The cell of a CON frame keeps the orientation and unit of its positions."""

import numpy as np
import pytest

from tests.conftest import skip_if_not_env

skip_if_not_env("neb")

import readcon
import readcon_db

from chemparseplot.parse.eon.con_io import (
    frame_cell_angstrom,
    read_observation_rows,
    write_con_frames,
)
from chemparseplot.parse.trajectory.band_h5 import (
    READCON,
    NebBand,
    band_frames,
    read_band,
    write_band_con,
)

pytestmark = pytest.mark.neb

BOHR = 0.529177210903  # angstrom, CODATA 2018
ATOMIC = {"length": "bohr", "energy": "hartree"}

# No vector lies along x, so lengths and angles describe another orientation.
TURNED = np.array([[0.5, 6.0, 0.0], [-7.0, 1.0, 0.25], [1.0, 0.75, 8.0]])


def _frame(cell=(6.0, 7.0, 8.0), angles=(90.0, 90.0, 90.0), **metadata):
    atom = readcon.Atom("H", 1.0, 2.0, 3.0, atom_id=0)
    return readcon.ConFrame(list(cell), list(angles), [atom], metadata=metadata)


@pytest.mark.parametrize(("units", "scale"), [({}, 1.0), (ATOMIC, BOHR)])
def test_a_stored_lattice_wins_over_lengths_and_angles(units, scale):
    frame = _frame(lattice_vectors=TURNED.tolist(), units=units)
    np.testing.assert_allclose(frame_cell_angstrom(frame), scale * TURNED, rtol=1e-12)


def test_lengths_and_angles_put_the_first_vector_along_x():
    lengths, angles = np.array([3.0, 4.5, 6.0]), np.array([75.0, 95.0, 110.0])
    cell = frame_cell_angstrom(_frame(lengths, angles))
    alpha, beta, gamma = np.cos(np.radians(angles))
    cosines = [[1, gamma, beta], [gamma, 1, alpha], [beta, alpha, 1]]
    np.testing.assert_allclose(
        cell @ cell.T, np.outer(lengths, lengths) * cosines, rtol=1e-14
    )
    np.testing.assert_array_equal(cell[np.triu_indices(3, 1)], 0)
    assert np.linalg.det(cell) > 0


def test_a_free_molecule_has_no_lattice():
    assert frame_cell_angstrom(_frame(pbc=[False] * 3)) is None
    assert frame_cell_angstrom(_frame(cell=(0.0, 0.0, 0.0))) is None
    assert frame_cell_angstrom(_frame(pbc=[True, True, False])) is not None


@pytest.mark.parametrize(
    ("cell", "angles", "metadata"),
    [
        ((1.0, 1.0, 1.0), (90.0, 90.0, 180.0), {}),
        ((5.0, 5.0, 5.0), (60.0, 60.0, 120.0), {}),
        ((4.0, 4.0, 0.0), (90.0, 90.0, 90.0), {}),
        ((0.0, 0.0, 0.0), (90.0, 90.0, 90.0), {"pbc": [True] * 3}),
        (
            (1.0, 1.0, 1.0),
            (90.0, 90.0, 90.0),
            {"lattice_vectors": [[1, 0, 0], [1, 0, 0], [0, 0, 1]]},
        ),
    ],
)
def test_a_cell_without_volume_is_refused(cell, angles, metadata):
    with pytest.raises(ValueError, match="encloses no volume"):
        frame_cell_angstrom(_frame(cell, angles, **metadata))


@pytest.fixture
def band():
    rng = np.random.default_rng(3)
    return NebBand(
        layout=READCON,
        positions=rng.random((4, 3, 3)) @ TURNED,
        energies=np.arange(4.0),
        gradients=rng.normal(size=(4, 3, 3)),
        atomic_numbers=np.array([1, 8, 1]),
        cell=TURNED,
    )


def test_a_band_file_keeps_the_orientation_of_its_cell(tmp_path, band):
    again = read_band(write_band_con(band, tmp_path / "band.con"))
    np.testing.assert_array_equal(again.cell, band.cell)
    np.testing.assert_array_equal(again.positions, band.positions)


def _in_atomic_units(frames):
    for frame in frames:
        frame.metadata = {**frame.metadata, "units": ATOMIC}
    return frames


def test_a_band_in_bohr_is_read_in_angstrom(tmp_path, band):
    frames = _in_atomic_units(band_frames(band))
    again = read_band(write_con_frames(tmp_path / "band.con", frames))
    np.testing.assert_allclose(again.cell, BOHR * band.cell, rtol=1e-12)
    np.testing.assert_allclose(again.positions, BOHR * band.positions, rtol=1e-12)


def test_a_band_of_a_free_molecule_has_no_cell(tmp_path):
    frames = [_frame(cell=(0.0, 0.0, 0.0), energy=float(i)) for i in range(3)]
    assert read_band(write_con_frames(tmp_path / "band.con", frames)).cell is None


def test_stored_evaluations_keep_the_orientation_and_unit(tmp_path, band):
    store = readcon_db.ConCorpus(str(tmp_path / "observations"))
    store.append_trajectory_frames(1, _in_atomic_units(band_frames(band)))
    del store
    rows = read_observation_rows(tmp_path / "observations")
    np.testing.assert_allclose(rows["cell"], BOHR * band.cell, rtol=1e-12)
    np.testing.assert_allclose(rows["positions"], BOHR * band.positions, rtol=1e-12)
