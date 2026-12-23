# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT
"""Stored oracle evaluations are read whole or refused with a reason."""

import numpy as np
import pytest

from tests.conftest import skip_if_not_env

skip_if_not_env("neb")

import h5py
import readcon

from chemparseplot.parse.surrogate.gpr_optim import _band_from_h5
from chemparseplot.parse.trajectory.band_h5 import (
    Observations,
    read_band,
    read_observations,
    write_observation_archive,
)

pytestmark = pytest.mark.neb

ROWS, DOF = 7, 6
_RNG = np.random.default_rng(5)
POSITIONS = _RNG.random((ROWS, DOF))
GRADIENTS = _RNG.random((ROWS, DOF))
ENERGIES = _RNG.random(ROWS)


def _write(path, *, flat, band=False, **changes):
    fields = {"positions": POSITIONS, "gradients": GRADIENTS, "energies": ENERGIES}
    if flat:
        fields |= {"n_rows": np.array([float(ROWS)]), "dof": np.array([float(DOF)])}
    fields |= changes
    with h5py.File(path, "w") as handle:
        group = handle.create_group("training")
        for name, values in fields.items():
            if values is not None:
                group[name] = np.ravel(values) if flat else values
        for image in range(3 if band else 0):
            handle[f"converged/{image}/positions"] = POSITIONS[image]
            handle[f"converged/{image}/energy"] = ENERGIES[image]
    return path


@pytest.fixture(params=[True, False], ids=["flat", "matrix"])
def write(request, tmp_path):
    return lambda **changes: _write(tmp_path / "band.h5", flat=request.param, **changes)


@pytest.mark.parametrize("used", [0, 5, ROWS])
def test_only_the_rows_in_use_are_read(write, used):
    observations = read_observations(write(n_rows=np.array([float(used)])))
    assert len(observations) == used
    np.testing.assert_array_equal(
        observations.positions.reshape(used, DOF), POSITIONS[:used]
    )
    np.testing.assert_array_equal(
        observations.gradients.reshape(used, DOF), GRADIENTS[:used]
    )
    np.testing.assert_array_equal(observations.energies, ENERGIES[:used])


def test_a_row_that_is_not_in_use_may_hold_anything(write):
    padded = POSITIONS.copy()
    padded[5:] = np.nan
    count = np.array([5.0])
    assert len(read_observations(write(n_rows=count, positions=padded))) == 5
    with pytest.raises(ValueError, match="/training/positions needs finite values"):
        read_observations(write(positions=padded))


def test_every_row_is_read_without_a_row_count(write):
    assert len(read_observations(write(n_rows=None))) == ROWS


@pytest.mark.parametrize("name", ["positions", "gradients", "energies"])
@pytest.mark.parametrize("count", [None, np.array([float(ROWS)])], ids=["", "counted"])
def test_an_array_that_lacks_a_row_is_refused(write, name, count):
    short = {"positions": POSITIONS, "gradients": GRADIENTS, "energies": ENERGIES}[name]
    with pytest.raises(ValueError, match="holds only 6 of its 7 evaluations"):
        read_observations(write(n_rows=count, **{name: short[:-1]}))


def test_flat_rows_need_their_length(tmp_path):
    with pytest.raises(ValueError, match="/training is missing dof"):
        read_observations(_write(tmp_path / "band.h5", flat=True, dof=None))


@pytest.mark.parametrize("dof", [4.0, 5.0, 2.5, 0.0])
def test_a_row_holds_whole_atoms(tmp_path, dof):
    with pytest.raises(ValueError, match="/training"):
        read_observations(_write(tmp_path / "band.h5", flat=True, dof=np.array([dof])))


@pytest.mark.parametrize("name", ["positions", "energies"])
def test_an_evaluation_needs_positions_and_energies(write, name):
    with pytest.raises(ValueError, match=f"/training is missing {name}"):
        read_observations(write(**{name: None}))


def test_gradients_that_were_not_stored_are_missing(write):
    observations = read_observations(write(gradients=None))
    assert observations.gradients.shape == (ROWS, DOF // 3, 3)
    assert np.isnan(observations.gradients).all()


def test_a_search_with_broken_evaluations_is_not_read_as_one_without(tmp_path):
    path = tmp_path / "band.h5"
    whole = _band_from_h5(_write(path, flat=False, band=True), ())
    assert len(whole.points.energy) == ROWS
    with pytest.raises(ValueError, match="holds only 6 of its 7 evaluations"):
        _band_from_h5(_write(path, flat=False, band=True, energies=ENERGIES[1:]), ())
    with h5py.File(_write(path, flat=False, band=True), "a") as handle:
        del handle["training"]
    assert _band_from_h5(path, ()).points is None


def test_the_atomic_numbers_of_the_caller_fit_the_stored_atoms(tmp_path):
    archive = tmp_path / "observations"
    rows = (ROWS, DOF // 3, 3)
    write_observation_archive(
        Observations(
            POSITIONS.reshape(rows), ENERGIES, GRADIENTS.reshape(rows), np.array([1, 8])
        ),
        archive,
    )
    band = tmp_path / "band.con"
    atoms = [readcon.Atom("H", 0.0, 0.0, float(i), atom_id=i, mass=1.0) for i in range(2)]
    readcon.write_con(str(band), [readcon.ConFrame([20.0] * 3, [90.0] * 3, atoms)])
    for read, source in ((read_observations, archive), (read_band, band)):
        np.testing.assert_array_equal(
            read(source, atomic_numbers=[6, 7]).atomic_numbers, [6, 7]
        )
        with pytest.raises(ValueError, match="3 atomic numbers for 2 atoms"):
            read(source, atomic_numbers=[6, 7, 8])
