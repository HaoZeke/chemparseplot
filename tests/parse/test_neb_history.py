# SPDX-License-Identifier: MIT
"""eOn and GPRidge frame records, native units and mixed trajectories."""

import numpy as np
import pytest
import readcon
from ase import units

from chemparseplot.parse.eon.con_io import write_con_frames, write_corpus_trajectory
from chemparseplot.parse.eon.neb_history import read_neb_history, write_neb_corpus


def _frame(bead, band=None, **extra):
    metadata = {
        "neb_bead": bead,
        "energy": -2 + 0.1 * bead,
        "units": {"energy": "hartree", "length": "bohr"},
        "pbc": [False] * 3,
        "relative_energy": 0.1 * bead,
        "reaction_coordinate": 0.4 * bead,
        "reaction_coordinate_mw": 0.8 * bead,
        "parallel_force": -0.2 * bead,
        **extra,
    }
    if band is not None:
        metadata["neb_band"] = band
    atoms = [
        readcon.Atom("H", 1.0, 0.0, 0.0, atom_id=70, fx=1, fy=2, fz=3),
        readcon.Atom("O", 2 + bead, 0.0, 0.0, atom_id=4, fx=4, fy=5, fz=6),
        readcon.Atom("H", 2.0, 1.0, 0.0, atom_id=50, fx=7, fy=8, fz=9),
    ]
    if bead == 1:
        atoms.reverse()
    return readcon.ConFrame([18] * 3, [90] * 3, atoms, metadata=metadata)


def _path(band):
    return [_frame(j, band) for j in (2, 0, 1)]


def test_corpus_follows_stamps_instead_of_hash_order_or_movie(tmp_path):
    db = tmp_path / "readcon.db"
    for trajectory, band in [(67, 21), (83, 2), (7, None)]:
        write_corpus_trajectory(
            db, trajectory, _path(band), metadata={"kind": "eOn", "run": 71}
        )
    write_corpus_trajectory(
        db, 3, [_frame(1, j, movie_kind="neb_maximage") for j in range(3)]
    )
    write_corpus_trajectory(
        db, 1, [readcon.ConFrame([5] * 3, [90] * 3, list(_frame(0).atoms))]
    )
    history = read_neb_history(db)
    assert [step.trajectory for step in history] == [83, 67, 7]
    assert [step.band for step in history] == [2, 21, None]
    assert history[0].metadata == {"kind": "eOn", "run": 71}
    assert [s.band for s in read_neb_history(db, trajectory_ids=[67])] == [21]
    with pytest.raises(KeyError, match="trajectory 44"):
        read_neb_history(db, trajectory_ids=[44])
    with pytest.raises(ValueError, match="not a stamped NEB"):
        read_neb_history(db, trajectory_ids=[3])
    copied = write_neb_corpus(tmp_path / "other", history)
    with pytest.raises(FileExistsError):
        write_neb_corpus(copied, history)
    steps = read_neb_history(copied)
    assert [s.band for s in steps] == [2, 21, None]
    assert [s.metadata for s in steps] == [s.metadata for s in history]
    for a, b in zip(history, steps, strict=True):
        np.testing.assert_array_equal(a.profile(), b.profile())
        for one, two in zip(a.atoms, b.atoms, strict=True):
            np.testing.assert_array_equal(one.positions, two.positions)
            np.testing.assert_array_equal(one.get_forces(), two.get_forces())


def test_coordinates_forces_and_energy_are_one_record(tmp_path):
    path = write_con_frames(tmp_path / "movie.con", _path(4) + _path(2))
    for steps in (read_neb_history(path), read_neb_history(_path(4) + _path(2))):
        assert [s.band for s in steps] == [2, 4]
        step = steps[0]
        np.testing.assert_array_equal(step.atoms[1].arrays["atom_id"], [4, 50, 70])
        np.testing.assert_allclose(step.atoms[1].positions[0], [3 * units.Bohr, 0, 0])
        np.testing.assert_allclose(
            step.atoms[1].get_forces(),
            np.array([[4, 5, 6], [7, 8, 9], [1, 2, 3]]) * units.Hartree / units.Bohr,
        )
        np.testing.assert_allclose(
            step.energy, np.array([-2, -1.9, -1.8]) * units.Hartree
        )
        np.testing.assert_allclose(step.relative, np.array([0, 0.1, 0.2]) * units.Hartree)
        np.testing.assert_allclose(step.distance, np.array([0, 0.4, 0.8]) * units.Bohr)
        np.testing.assert_allclose(
            step.profile(mass_weighted=True)[1], np.array([0, 0.8, 1.6]) * units.Bohr
        )
        np.testing.assert_allclose(
            step.parallel_force, np.array([0, -0.2, -0.4]) * units.Hartree / units.Bohr
        )
        np.testing.assert_array_equal(np.isnan(step.eigenvalue), [True] * 3)


def test_refuse_colliding_runs_and_broken_bead_sequences(tmp_path):
    paths = [write_con_frames(tmp_path / f"step-{i}.con", _path(6)) for i in [1, 2]]
    with pytest.raises(ValueError, match="Ambiguous"):
        read_neb_history(paths)
    with pytest.raises(ValueError, match="consecutive"):
        read_neb_history([_frame(0), _frame(2)])
    with pytest.raises(ValueError, match="Duplicate bead"):
        read_neb_history([*_path(1), _frame(1, 1)])
