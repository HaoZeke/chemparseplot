"""Metadata stays attached to the original row through CON and corpus I/O."""

import numpy as np
import pytest

pytestmark = pytest.mark.neb


def test_con_indices_do_not_mutate_source(tmp_path):
    import readcon

    from chemparseplot.parse.eon.con_io import read_first_frame, write_con_frames

    frame = readcon.ConFrame(
        [5.0] * 3, [90.0] * 3, [readcon.Atom("He", 1.0, 0.0, 1.0, atom_id=7)]
    )
    frame.set_scalar_metadata("neb_bead", 3)
    original = dict(frame.metadata)
    stored = read_first_frame(write_con_frames(tmp_path / "indices.con", [frame]))
    assert stored.metadata["neb_bead"] == 3
    assert isinstance(stored.metadata["neb_bead"], int)
    assert frame.metadata == original


def test_corpus_preserves_forces_and_units(tmp_path):
    import readcon
    from readcon_db import ConCorpus

    from chemparseplot.parse.eon.con_io import iter_corpus_frames

    atom = readcon.Atom("He", 1.0, 2.0, 3.0, atom_id=17, fx=1, fy=-2, fz=3)
    frame = readcon.ConFrame(
        [4.0] * 3,
        [90.0] * 3,
        [atom],
        metadata={"energy": -4.5, "units": {"energy": "hartree", "length": "bohr"}},
    )
    path = tmp_path / "corpus"
    db = ConCorpus(str(path))
    db.append_trajectory_frames(2, [frame])
    del db
    (stored,) = iter_corpus_frames(path, trajectory=2, require_forces=True)
    assert stored.energy == -4.5
    assert stored.metadata["units"]["energy"] == "hartree"
    assert stored.atoms[0].atom_id == 17
    np.testing.assert_array_equal(stored.forces_array(), [[1, -2, 3]])
