# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT
"""Trajectories from the HDF5 record of a Gaussian process dimer."""

import numpy as np
import pytest

from tests.conftest import skip_if_not_env

skip_if_not_env("neb")

import h5py
from ase.build import molecule
from ase.calculators.lj import LennardJones
from ase.io.trajectory import Trajectory

from chemparseplot.parse.eon import gprd
from tests.parse._con_fixtures import write_ase_con

pytestmark = pytest.mark.neb

WATER = molecule("H2O", cell=[12.0, 12.0, 12.0], pbc=True)


def _positions(step):
    return WATER.positions + 0.01 * (step + 1)


def _gradients(step):
    return np.arange(9.0).reshape(3, 3) - step


def _store(group, positions, energies, gradients):
    group["positions"] = np.ravel(positions)
    group["energy"] = np.atleast_1d(energies)
    group["gradients"] = np.ravel(gradients)


@pytest.fixture
def start(tmp_path):
    return str(write_ase_con(tmp_path / "pos.con", WATER))


@pytest.fixture
def run(tmp_path):
    """Steps 0, 2 and 10 after two rotations of the starting dimer.

    A rotation stores its midpoint and its forward image in one row each.
    """
    path = tmp_path / "gprd.h5"
    with h5py.File(path, "w") as handle:
        for step in (10, 0, 2):
            group = handle.create_group(f"outer_loop/{step}")
            _store(group, _positions(step), -5.0 - step, _gradients(step))
        for turn in (1, 0):
            forward = _positions(50 + turn)
            _store(
                handle.create_group(f"initial_rotations/{turn}"),
                [_positions(20 + turn), forward],
                [-1.0 - turn, 7.0],
                [_gradients(20 + turn), np.ones((3, 3))],
            )
    return str(path)


def _geometry(run, out, start):
    gprd.create_geom_traj_from_hdf5(run, out, start)


def _full(run, out, start):
    gprd.create_full_traj_from_hdf5(run, out, start)


def _nwchem(run, out, start):
    gprd.create_nwchem_trajectory(WATER, run, out)


def _frames(path):
    with Trajectory(path) as frames:
        return list(frames)


def _assert_stored(frame, step, energy):
    np.testing.assert_allclose(frame.positions, _positions(step), rtol=0, atol=1e-15)
    assert frame.get_potential_energy() == energy
    np.testing.assert_array_equal(frame.get_forces(), -_gradients(step))


def test_the_steps_follow_their_number(run, start, tmp_path):
    out = str(tmp_path / "geometry.traj")
    _geometry(run, out, start)
    frames = _frames(out)
    assert len(frames) == 3
    for frame, step in zip(frames, (0, 2, 10), strict=True):
        _assert_stored(frame, step, -5.0 - step)


def test_the_full_record_repeats_its_first_and_last_evaluation(run, start, tmp_path):
    out = str(tmp_path / "full.traj")
    _full(run, out, start)
    frames = _frames(out)
    expected = [(20, -1.0), (20, -1.0), (21, -2.0)]
    expected += [(step, -5.0 - step) for step in (0, 2, 10, 10)]
    assert len(frames) == len(expected)
    for frame, (step, energy) in zip(frames, expected, strict=True):
        _assert_stored(frame, step, energy)


@pytest.mark.parametrize("name", ["energy", "gradients", "positions"])
@pytest.mark.parametrize(("create", "count"), [(_geometry, 2), (_full, 5)])
def test_a_step_that_was_not_evaluated_is_left_out(
    run, start, tmp_path, caplog, name, create, count
):
    """The run ended inside step 10, so no evaluation followed that step."""
    with h5py.File(run, "r+") as handle:
        del handle[f"outer_loop/10/{name}"]
    out = str(tmp_path / "short.traj")
    create(run, out, start)
    frames = _frames(out)
    assert len(frames) == count
    _assert_stored(frames[-1], 2, -7.0)
    assert "Skipping key 10" in caplog.text


@pytest.mark.parametrize("mult", [1, 2, 3])
def test_the_energies_of_another_method_at_the_steps(run, tmp_path, monkeypatch, mult):
    options = []

    def calculator(**kwargs):
        options.append(kwargs)
        return LennardJones()

    monkeypatch.setenv("NWCHEM_COMMAND", "nwchem")
    monkeypatch.setattr(gprd, "NWChem", calculator)
    out = str(tmp_path / "nwchem.traj")
    gprd.create_nwchem_trajectory(WATER, run, out, mult=mult)
    frames = _frames(out)
    assert len(frames) == 3
    for frame, step in zip(frames, (0, 2, 10), strict=True):
        there = WATER.copy()
        there.positions = _positions(step)
        there.calc = LennardJones()
        assert frame.get_potential_energy() == there.get_potential_energy()
        np.testing.assert_array_equal(frame.positions, there.positions)
    for kwargs in options:
        assert kwargs["scf"]["nopen"] == mult - 1
        assert ("uhf" in kwargs["scf"]) == (mult == 2)


@pytest.mark.parametrize("create", [_geometry, _full, _nwchem])
def test_an_error_leaves_the_run_closed(run, start, tmp_path, monkeypatch, create):
    monkeypatch.setenv("NWCHEM_COMMAND", "nwchem")
    with h5py.File(run, "r+") as handle:
        handle.move("outer_loop", "other_loop")
    with pytest.raises(KeyError) as held:
        create(run, str(tmp_path / "out.traj"), start)
    with h5py.File(run, "r+") as handle:
        assert "other_loop" in handle
    assert "outer_loop" in str(held.value)


def test_nothing_is_written_without_a_command(run, start, tmp_path, monkeypatch):
    monkeypatch.delenv("NWCHEM_COMMAND", raising=False)
    out = tmp_path / "nwchem.traj"
    with pytest.raises(KeyError, match="NWCHEM_COMMAND"):
        _nwchem(run, str(out), start)
    assert not out.exists()


@pytest.mark.parametrize("create", [_geometry, _full, _nwchem])
def test_a_missing_run_is_logged(start, tmp_path, monkeypatch, caplog, create):
    monkeypatch.setenv("NWCHEM_COMMAND", "nwchem")
    out = tmp_path / "out.traj"
    create(str(tmp_path / "absent.h5"), str(out), start)
    assert "absent.h5' not found" in caplog.text
    assert not out.exists()


@pytest.mark.parametrize("create", [_geometry, _full])
def test_a_missing_structure_is_logged(run, tmp_path, caplog, create):
    out = tmp_path / "out.traj"
    create(run, str(out), str(tmp_path / "absent.con"))
    assert "absent.con' not found" in caplog.text
    assert not out.exists()
    h5py.File(run, "r+").close()
