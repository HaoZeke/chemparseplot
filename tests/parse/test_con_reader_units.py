# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT
"""Every CON reader returns eV and angstrom, whatever units the file declares."""

import numpy as np
import pytest

from tests.conftest import skip_if_not_env

skip_if_not_env("neb")

import readcon
import readcon_db

from chemparseplot.parse.con import load_con_trajectory
from chemparseplot.parse.descriptor import load_band_record
from chemparseplot.parse.eon.con_io import write_con_frames
from chemparseplot.parse.eon.con_trajectory import load_trajectory
from chemparseplot.parse.eon.frame_series import (
    dimer_trajectory_from_frames,
    min_trajectory_from_frames,
    neb_path_arrays,
)
from chemparseplot.parse.eon.legacy_band import read_legacy_neb_history
from chemparseplot.parse.eon.neb_history import read_neb_history
from chemparseplot.parse.trajectory.band_h5 import read_band, read_observations

pytestmark = pytest.mark.neb

HARTREE = 27.211386245988  # eV, CODATA 2018
BOHR = 0.529177210903  # angstrom, CODATA 2018

# A band of three images and two atoms in eV and angstrom.
POSITIONS = np.array([[[0, 0, 0], [0, 0, 1 + 0.3 * i]] for i in range(3)], dtype=float)
ENERGIES = np.array([-3.0, -2.5, -2.75])
FORCES = np.array([[[0, 3, 4 + i], [0, -3, -2.0 * i]] for i in range(3)], dtype=float)
PATH = np.array([0.0, 0.3, 0.6])
PARALLEL = np.array([0.25, -0.5, 0.125])
CURVATURES = np.array([-1.5, -0.75, 0.5])

NORMS = np.sqrt((FORCES**2).sum(axis=-1))


@pytest.fixture(
    params=[
        pytest.param(
            ({"length": "bohr", "energy": "hartree"}, BOHR, HARTREE, HARTREE / BOHR),
            id="atomic",
        ),
        pytest.param(
            (
                {"length": "angstrom", "energy": "eV", "force": "hartree/bohr"},
                1.0,
                1.0,
                HARTREE / BOHR,
            ),
            id="force-unit",
        ),
    ]
)
def scales(request):
    return request.param


@pytest.fixture
def frames(scales):
    declared, length, energy, force = scales
    band = []
    for bead in range(3):
        rows = zip(POSITIONS[bead] / length, FORCES[bead] / force, strict=True)
        atoms = [
            readcon.Atom("H", *xyz, atom_id=i, mass=1.0, fx=f[0], fy=f[1], fz=f[2])
            for i, (xyz, f) in enumerate(rows)
        ]
        metadata = {
            "units": declared,
            "pbc": [False] * 3,
            "energy": ENERGIES[bead] / energy,
            "neb_band": 0,
            "neb_bead": bead,
            "reaction_coordinate": PATH[bead] / length,
            "relative_energy": (ENERGIES[bead] - ENERGIES[0]) / energy,
            "parallel_force": PARALLEL[bead] / force,
        }
        band.append(
            readcon.ConFrame([20 / length] * 3, [90.0] * 3, atoms, metadata=metadata)
        )
    return band


@pytest.fixture
def path(frames, tmp_path):
    return write_con_frames(tmp_path / "band.con", frames)


def _close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0)


def test_a_band_record(path):
    band = load_band_record(path, relative_energy=False)
    _close(band.positions, POSITIONS)
    _close(band.energies, ENERGIES)
    _close(band.forces, FORCES)


def test_the_table_of_a_plotted_trajectory(path):
    trajectory = load_trajectory(path)
    _close(trajectory.energies, ENERGIES)
    _close(trajectory.table["fmax"], NORMS.max(axis=1))


def test_the_table_of_a_general_trajectory(path):
    trajectory = load_con_trajectory(path)
    _close(trajectory.energies, ENERGIES)
    _close(trajectory.table["fmax"], NORMS.max(axis=1))
    _close(trajectory.table["frms"], np.sqrt((NORMS**2).mean(axis=1)))
    replaced = [1.0, 2.0, -4.0]
    _close(trajectory.with_energies(replaced).energies, replaced)


def test_a_band_of_the_optimizer(path):
    band = read_band(path)
    _close(band.energies, ENERGIES)
    _close(band.gradients, -FORCES)


def test_stored_evaluations(frames, tmp_path):
    archive = tmp_path / "observations"
    store = readcon_db.ConCorpus(str(archive))
    store.append_trajectory_frames(1, frames)
    del store
    observations = read_observations(archive)
    _close(observations.energies, ENERGIES)
    _close(observations.gradients, -FORCES)


def test_the_force_along_a_path(frames, path):
    _close(neb_path_arrays(frames)["parallel_force"], PARALLEL)
    (step,) = read_neb_history(path)
    _close(step.parallel_force, PARALLEL)
    _close(step.distance, PATH)
    _close(step.energy, ENERGIES)


def test_the_metrics_of_a_search(scales, frames):
    _, length, energy, force = scales
    for i, frame in enumerate(frames):
        frame.metadata = {
            **frame.metadata,
            "frame_index": i,
            "step_size": PATH[i] / length,
            "delta_e": (ENERGIES[i] - ENERGIES[0]) / energy,
            "convergence": abs(PARALLEL[i]) / force,
            "eigenvalue": CURVATURES[i] * length**2 / energy,
            "lowest_eigenvalue": CURVATURES[i] * length**2 / energy,
            "torque": 0.5,
            "angle": 5.0,
            "rotations": 2,
        }
    climb = dimer_trajectory_from_frames(frames).dat_df
    descent = min_trajectory_from_frames(frames).dat_df
    for table in (climb, descent):
        _close(table["step_size"], PATH)
        _close(table["convergence"], abs(PARALLEL))
    _close(climb["delta_e"], ENERGIES - ENERGIES[0])
    _close(climb["eigenvalue"], CURVATURES)
    _close(climb["torque"], [0.5] * 3)
    _close(descent["energy"], ENERGIES)
    _close(neb_path_arrays(frames)["lowest_eigenvalue"], CURVATURES)


def test_a_table_beside_the_geometries_gets_the_unit_of_the_frames(
    scales, frames, tmp_path
):
    for frame in frames:
        frame.metadata = {"units": frame.metadata["units"]}
    write_con_frames(tmp_path / "neb_path_001.con", frames)
    table = np.column_stack([range(3), PATH, ENERGIES - ENERGIES[0], PARALLEL])
    np.savetxt(
        tmp_path / "neb_001.dat",
        table,
        header="img rxn_coord energy f_para",
        comments="",
    )
    (step,) = read_legacy_neb_history(tmp_path, energy_reference=ENERGIES[0], pbc=False)
    _close(step.parallel_force, PARALLEL)
    stored = [frame.metadata["parallel_force"] for frame in step.frames]
    _close(stored, PARALLEL / scales[3])
