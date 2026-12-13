"""Both graph interfaces receive the same bonds, including isolated atoms."""

import numpy as np

from chemparseplot.plot import rings


class CsrGraph:
    @staticmethod
    def primitive_rings(offsets, columns, *, max_size):
        np.testing.assert_array_equal(offsets, [0, 0, 2, 4, 6, 6])
        np.testing.assert_array_equal(columns, [2, 3, 1, 3, 1, 2])
        assert max_size == 5
        return [[1, 2, 3]]


def test_full_census_with_isolated_vertices(monkeypatch):
    monkeypatch.setattr(rings, "_import_pydseams", lambda: CsrGraph)
    report = rings.report_from_bonds(5, [(3, 1), (2, 3), (2, 1)], max_depth=5)
    assert report.census == {3: 1}
    assert report.rings == ((1, 2, 3),)
