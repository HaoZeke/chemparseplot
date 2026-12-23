# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT
"""A force that was not measured reads as NaN, never as zero."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from tests.conftest import skip_if_not_env

skip_if_not_env("neb")

import h5py
import readcon
import readcon_db

from chemparseplot.parse.descriptor import load_band_record
from chemparseplot.parse.eon.con_io import write_con_frames
from chemparseplot.parse.trajectory import hdf5
from chemparseplot.parse.trajectory.band_h5 import (
    observation_frames,
    path_coordinates,
    read_band,
    read_observations,
    write_observation_archive,
)
from chemparseplot.plot.descriptor import plot_mep_profile_grid
from chemparseplot.plot.surrogate import rmsd_gradients

pytestmark = pytest.mark.neb

# One of two atoms moves along a line, and the energy grows by 2 eV/angstrom.
PATH = np.array([0.0, 0.2, 0.8])
ENERGIES = 2 * PATH
POSITIONS = np.array([[[0, 0, 0], [0, 0, 1 + s]] for s in PATH])
FORCES = np.array([[[0, 0, 2], [0, 0, -2]]] * 3, dtype=float)
MISSING = 1  # the image whose forces were not recorded
MEASURED = [0, 2]


@pytest.fixture
def frames():
    band = []
    for bead, positions in enumerate(POSITIONS):
        atoms = []
        for i, xyz in enumerate(positions):
            force = dict(zip(("fx", "fy", "fz"), FORCES[bead, i], strict=True))
            if bead == MISSING:
                force = {}
            atoms.append(readcon.Atom("H", *xyz, atom_id=i, mass=1.0, **force))
        metadata = {
            "units": {"length": "angstrom", "energy": "eV"},
            "pbc": [False] * 3,
            "energy": ENERGIES[bead],
            "neb_band": 0,
            "neb_bead": bead,
        }
        band.append(readcon.ConFrame([20.0] * 3, [90.0] * 3, atoms, metadata=metadata))
    return band


@pytest.fixture
def band_file(frames, tmp_path):
    return write_con_frames(tmp_path / "band.con", frames)


@pytest.fixture
def observations(frames, tmp_path):
    archive = tmp_path / "observations"
    store = readcon_db.ConCorpus(str(archive))
    store.append_trajectory_frames(1, frames)
    del store
    return read_observations(archive)


def _only_missing_is_nan(rows):
    rows = np.asarray(rows)
    assert np.isnan(rows[MISSING]).all()
    assert np.isfinite(rows[MEASURED]).all()


def test_a_band_record(band_file):
    band = load_band_record(band_file)
    _only_missing_is_nan(band.forces)
    np.testing.assert_array_equal(band.forces[MEASURED], FORCES[MEASURED])
    np.testing.assert_array_equal(band.energies, ENERGIES)


def test_the_profile_of_such_a_band_is_drawn_through_its_energies(band_file):
    figure = plot_mep_profile_grid([{"source": band_file}])
    curve = figure.axes[0].lines[0]
    expected = np.interp(curve.get_xdata(), PATH / PATH[-1], ENERGIES)
    np.testing.assert_allclose(curve.get_ydata(), expected, rtol=0, atol=1e-14)
    plt.close(figure)


def test_stored_evaluations(observations):
    _only_missing_is_nan(observations.gradients)
    np.testing.assert_array_equal(observations.gradients[MEASURED], -FORCES[MEASURED])
    np.testing.assert_array_equal(observations.energies, ENERGIES)


def test_the_frames_of_stored_evaluations_get_no_forces_section(observations):
    written = [frame.forces_array() for frame in observation_frames(observations)]
    assert written[MISSING] is None
    np.testing.assert_array_equal([written[i] for i in MEASURED], FORCES[MEASURED])


def test_a_new_archive_keeps_the_measured_rows(observations, tmp_path, caplog):
    assert write_observation_archive(observations, tmp_path / "copy") == len(MEASURED)
    assert "Skipping 1 observations" in caplog.text
    copy = read_observations(tmp_path / "copy")
    np.testing.assert_array_equal(copy.energies, ENERGIES[MEASURED])
    np.testing.assert_array_equal(copy.gradients, -FORCES[MEASURED])


def test_the_landscape_of_stored_evaluations(observations, monkeypatch):
    start, end = hdf5._reconstruct_atoms(
        POSITIONS[MEASURED].reshape(2, -1),
        observations.atomic_numbers,
        None,
        -FORCES[MEASURED].reshape(2, -1),
        ENERGIES[MEASURED],
    )

    def plain_rmsd(atoms_list, _ira, _kmax, ref_a, ref_b):
        moved = [
            [atoms.positions - ref.positions for atoms in atoms_list]
            for ref in (ref_a, ref_b)
        ]
        return np.sqrt((np.array(moved) ** 2).sum(axis=(-1, -2)) / 2)

    monkeypatch.setattr(hdf5, "calculate_landscape_coords", plain_rmsd)
    table = hdf5.observations_to_landscape_df(
        observations, start, end, ira_instance=object()
    )
    np.testing.assert_array_equal(table["z"], ENERGIES)
    for column in ("grad_r", "grad_p"):
        _only_missing_is_nan(table[column])


def test_the_plane_of_a_surrogate_landscape():
    rows = POSITIONS.reshape(3, -1)
    gradients = -FORCES.reshape(3, -1)
    gradients[MISSING] = np.nan
    for component in rmsd_gradients(rows, gradients, rows[0], rows[-1]):
        _only_missing_is_nan(component)


def test_a_band_file_without_gradients(tmp_path):
    path = tmp_path / "neb_result.h5"
    with h5py.File(path, "w") as handle:
        group = handle.create_group("path")
        group["images"] = POSITIONS.reshape(3, -1)
        group["energies"] = ENERGIES
        group["f_para"] = np.zeros(3)
        group["rxn_coord"] = PATH
        handle["metadata/atomic_numbers"] = [1, 1]
    band = hdf5.load_neb_result(str(path)).path
    assert np.isnan(band.gradients).all()
    assert band.gradients.shape == band.images.shape
    np.testing.assert_array_equal(hdf5.result_to_profile_dat(str(path))[2], ENERGIES)
    images = hdf5.result_to_atoms_list(str(path))
    assert [atoms.get_potential_energy() for atoms in images] == ENERGIES.tolist()
    assert all("forces" not in atoms.calc.results for atoms in images)


def test_a_band_that_lacks_forces_has_no_parallel_force(band_file):
    band = read_band(band_file)
    assert band.gradients is None
    distance, force = path_coordinates(band)
    np.testing.assert_allclose(distance, PATH, rtol=1e-15)
    assert np.isnan(force).all()
