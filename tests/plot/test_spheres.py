# SPDX-License-Identifier: MIT
"""Analytic coverage and depth of the software sphere renderer."""

import numpy as np
import pytest

from chemparseplot.plot.spheres import render_spheres

pytestmark = pytest.mark.pure


def test_projected_area_and_antialiasing():
    image = render_spheres([[2, 3, 5]], size=100, width=2, radii=0.5, samples=4)
    assert image.dtype == np.float32
    assert image.shape == (100, 100, 4)
    assert 0 <= image.min() <= image.max() <= 1
    alpha = image[..., 3]
    assert alpha.sum() == pytest.approx(np.pi * 25**2, rel=0.002)
    assert np.any((alpha > 0) & (alpha < 1))
    assert alpha[0, 0] == 0


def test_nearest_surface_wins_regardless_of_input_order():
    xyz = np.array([[0, 0, -1], [0, 0, 1]])
    colors = ["red", "blue"]
    image = render_spheres(xyz, colors=colors, size=48)
    assert image[24, 24, 2] > image[24, 24, 0]
    reverse = render_spheres(xyz[::-1] + 3, colors=colors[::-1], size=48)
    np.testing.assert_array_equal(image, reverse)


@pytest.mark.parametrize(
    "kwargs", [{"radii": -1}, {"width": 0}, {"size": 0}, {"samples": 1.25}]
)
def test_bad_render_geometry(kwargs):
    with pytest.raises(ValueError):
        render_spheres([[0, 0, 0]], **kwargs)
