# SPDX-License-Identifier: MIT
"""Spacing, units and direction of path derivatives."""

import numpy as np
import pytest

from chemparseplot.plot.optimization import estimate_parallel_force


def test_uneven_spacing_on_diagonal():
    s = np.array([0, 0.1, 0.2, 0.45, 1.0])
    e = 2.5 * s - 5
    np.testing.assert_allclose(estimate_parallel_force(0.6 * s, 0.8 * s, e), -2.5)
    np.testing.assert_allclose(estimate_parallel_force(6 * s, 8 * s, e), -0.25)
    np.testing.assert_allclose(estimate_parallel_force(s, s * 0, e[::-1])[0], 13.75)


def test_repeated_samples_and_missing_values():
    np.testing.assert_equal(estimate_parallel_force([1, 1], [3, 3], [4, 4]), [0, 0])
    with pytest.raises(ValueError, match="finite"):
        estimate_parallel_force([1, 2], [3, 4], [4, np.nan])
    with pytest.raises(ValueError, match="Each path"):
        estimate_parallel_force([1, 2], [3], [4, 4])
