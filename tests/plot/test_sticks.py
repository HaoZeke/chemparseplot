# SPDX-License-Identifier: MIT
"""Depth, half-colours and geometry of the orthographic sticks."""

import numpy as np
import pytest

from chemparseplot.plot.spheres import render_spheres


def test_cylinder_crosses_in_front_of_ball_and_behind_it_on_rotation():
    xyz = np.array([[-1.0, 0, 0], [1.0, 0, 0], [0, 0, 0.7]])
    options = {
        "radii": 0.25,
        "bonds": [(0, 1)],
        "colors": ["red", "blue", "lime"],
        "bond_radius": 0.1,
        "width": 3,
        "size": 301,
        "samples": 1,
    }
    front = render_spheres(xyz, **options)
    back = render_spheres(xyz * [1, 1, -1], **options)
    assert np.argmax(front[150, 152, :3]) == 1
    assert np.argmax(back[150, 152, :3]) == 2
    assert np.argmax(back[150, 148, :3]) == 0
    assert np.count_nonzero(front[:, 100, 3]) == 21
    np.testing.assert_array_equal(front[..., 3], back[..., 3])


def test_slope_preserves_projected_radius_and_index_order_has_no_effect():
    xyz = [[-1.0, 0, 1.4], [1.0, 0, -1.4]]
    options = {"width": 3, "size": 301, "samples": 1, "bond_radius": 0.1}
    image = render_spheres(xyz, bonds=[(0, 1)], **options)
    assert np.count_nonzero(image[:, 150, 3]) == 21
    reverse = render_spheres(xyz, bonds=[(1, 0)], **options)
    np.testing.assert_allclose(image, reverse, atol=1e-6)


@pytest.mark.parametrize("pairs", [[(1, 1)], [(-1, 1)], [(1, 2)], [(0.8, 1)], [0, 1]])
def test_bonds_require_distinct_valid_atom_indices(pairs):
    with pytest.raises(ValueError, match="atom indices"):
        render_spheres([[0, 0, 0], [1, 0, 0]], bonds=pairs)


def test_sticks_must_fit_the_endpoint_spheres():
    with pytest.raises(ValueError, match="radius"):
        render_spheres([[0, 0, 0], [1, 0, 0]], bonds=[(0, 1)], bond_radius=0.6)
