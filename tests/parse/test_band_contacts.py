# SPDX-License-Identifier: MIT
"""Cutoff changes on a path use persistent identifiers, including across a cell."""

import numpy as np
import pytest
from ase import Atoms

from chemparseplot.parse.eon.contacts import band_contacts


def _square():
    frame = Atoms("OHHO", positions=[[0, 0, 0], [1.5, 0, 0], [1.5, 1.5, 0], [0, 1.5, 0]])
    frame.set_array("atom_id", np.array([4, 97, 30, 2]))
    return frame


def test_cutoff_square_opens_and_closes_in_persistent_ids():
    square = _square()
    pulled = square.copy()
    pulled.positions[1, 0] = 2.5
    rows = band_contacts([square, pulled, square], cutoff=2)
    assert rows[0].pairs == ((2, 4), (2, 30), (4, 97), (30, 97))
    assert rows[0].rings == {4: 1}
    assert rows[0].left == rows[0].entered == ()
    assert rows[1].left == rows[2].entered == ((4, 97),)
    assert rows[1].entered == rows[2].left == ()
    assert rows[1].rings == {}
    assert rows[2].rings == rows[0].rings
    np.testing.assert_array_equal(square.cell.array, np.zeros((3, 3)))


@pytest.mark.parametrize("pbc", [[True, True, True], [True, False, False]])
def test_contacts_respect_periodic_axes(pbc):
    atoms = Atoms("HH", positions=[[0.2, 1, 1], [9.6, 1, 1]], cell=[10] * 3, pbc=pbc)
    assert band_contacts([atoms], cutoff=1.0)[0].pairs == ((0, 1),)
    atoms.pbc = False
    assert band_contacts([atoms], cutoff=1.0)[0].pairs == ()


def test_disallow_changed_identity_or_cutoff():
    square = _square()
    with pytest.raises(ValueError, match="order"):
        band_contacts([square, square[[1, 0, 2, 3]]], cutoff=2)
    with pytest.raises(ValueError, match="cutoff"):
        band_contacts([square], cutoff=np.nan)
    square.arrays["atom_id"][1] = 4
    with pytest.raises(ValueError, match="unique"):
        band_contacts([square], cutoff=2)
