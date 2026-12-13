# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT
"""Reference coordinates may come from a different electronic structure code."""

import numpy as np
import pytest

from chemparseplot.parse.eon.neb import ase_read


@pytest.mark.pure
@pytest.mark.parametrize("suffix", [".xyz", ".extxyz"])
def test_reference_preserves_species_order_and_angstrom_distances(tmp_path, suffix):
    path = tmp_path / f"reference{suffix}"
    path.write_text(
        "2\nreference\nC 0 0 0\nO 0.1 0.0 1.1\n"
        "2\nreplica\nC 0 0 0\nO 0.1 0.0 1.4\n"
    )
    ref = ase_read(path)
    assert ref.get_chemical_symbols() == ["C", "O"]
    np.testing.assert_allclose(ref.positions, [[0, 0, 0], [0.1, 0, 1.1]])
    series = ase_read(path, index=":")
    assert len(series) == 2
    np.testing.assert_allclose(series[1].positions[1], [0.1, 0.0, 1.4])
