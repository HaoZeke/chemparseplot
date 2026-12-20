"""Check representative cell selection against exact integer distances."""

import numpy as np
import pytest

from chemparseplot.parse.types import LandfoldFesResult
from chemparseplot.plot.landfold import _fit_indices
from chemparseplot.plot.representer import farthest_indices


def _integer_order(xy):
    selected = [int(np.random.default_rng(0).integers(len(xy)))]
    while len(selected) < len(xy):
        delta = xy[:, None, :] - xy[selected]
        nearest = (delta**2).sum(axis=2).min(axis=1)
        selected.append(int(np.argmax(nearest)))
    return selected


@pytest.mark.parametrize("unit", [1e-200, 1.0, 1e200])
def test_farthest_retains_distance_order_across_units(unit):
    points = np.array([[0, 0], [0, 1], [5, 2], [9, 10], [2, 6], [6, 8]])
    np.testing.assert_array_equal(
        farthest_indices(points * unit, len(points)), _integer_order(points)
    )


def test_regular_grid_uses_physical_steps_for_ties_at_printed_precision():
    # The two bin widths in billionths give an integer distance oracle.
    steps = np.array([116478905, 222910713])
    cells = np.argwhere(np.ones((5, 7), dtype=bool))[:, ::-1]
    expected = _integer_order(cells * steps)
    x = -2.01 + np.arange(7) * steps[0] / 1e9
    y = 7.06 + np.arange(5) * steps[1] / 1e9
    z = np.ones((5, 7))
    for xs, ys, meta in (
        (x, y, {}),
        (x.round(8), y.round(8), {"source": "map.csv"}),
    ):
        grid = LandfoldFesResult(xs, ys, z, z, metadata=meta)
        chosen = _fit_indices(grid, xs[cells[:, 0]], ys[cells[:, 1]], 20)
        np.testing.assert_array_equal(chosen, expected[:20])


def test_irregular_grid_retains_physical_coordinates():
    x = np.array([0, 1, 2, 30])
    y = np.array([0, 1, 7])
    z = np.ones((len(y), len(x)))
    grid = LandfoldFesResult(x, y, z, z)
    sites = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)
    order = _fit_indices(grid, sites[:, 0], sites[:, 1], 6)
    np.testing.assert_array_equal(order, _integer_order(sites)[:6])
