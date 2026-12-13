# SPDX-License-Identifier: MIT
"""Profiles with partial derivatives, repeated coordinates and short bands."""

import numpy as np
import pytest

from chemparseplot.plot.neb import SmoothingParams, _energy_interpolant


@pytest.mark.parametrize("slopes", [None, [0.0, np.nan, -1.0, 0.0]])
def test_missing_slope_preserves_values_and_monotone_ranges(slopes):
    rc = np.arange(4.0)
    energy = [0.0, 0.8, 1.0, 0.1]
    x, y = _energy_interpolant(rc, energy, slopes, "hermite", None, 301)
    np.testing.assert_allclose(x[::100], rc)
    np.testing.assert_allclose(y[::100], energy)
    assert np.all(np.diff(y[:201]) >= 0)
    assert np.all(np.diff(y[200:]) <= 0)
    assert y[99] < y[100] < y[101]


def test_short_band_respects_supplied_slopes():
    rc = [2.0, 2.5, 3.0]
    _, y = _energy_interpolant(rc, np.square(rc), 2 * np.array(rc), "hermite",
                               SmoothingParams(), 31)
    np.testing.assert_allclose(y, np.square(np.linspace(2, 3, 31)), atol=1e-14)


def test_coincident_sites_keep_the_measured_path():
    rc = [4.1, 4.1, 4.7]
    energy = [0.2, 0.1, 1.0]
    x, y = _energy_interpolant(rc, energy, None, "hermite", None, 100)
    np.testing.assert_array_equal(x, rc)
    np.testing.assert_array_equal(y, energy)
