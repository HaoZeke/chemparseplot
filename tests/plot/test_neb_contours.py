# SPDX-License-Identifier: MIT
"""An uncertainty line can meet the boundary of the fitted grid."""

from types import SimpleNamespace

import numpy as np

from chemparseplot.plot import neb_map


def test_contour_on_both_boundaries_keeps_the_energy_and_endpoints(monkeypatch):
    x, y = np.meshgrid([-0.08, 0.4, 0.79], [-0.2, 0.12, 0.44])
    surface = SimpleNamespace(x=x, y=y, values=2 * x - y, relative_variance=x)
    left = np.nextafter(x.min(), -np.inf)
    right = np.nextafter(x.max(), np.inf)
    points = np.array([[left, 0.06], [0.4, 0.09], [right, 0.16]])
    generator = SimpleNamespace(lines=lambda level: [points] if level == 0.5 else [])
    monkeypatch.setattr(neb_map.contourpy, "contour_generator", lambda **kw: generator)
    (line,) = neb_map._variance_lines(surface)
    _, _, lifted = line
    np.testing.assert_array_equal(lifted[:, 0], x[0])
    np.testing.assert_array_equal(lifted[:, 1], points[:, 1])
    np.testing.assert_allclose(lifted[:, 2], 2 * x[0] - points[:, 1], atol=1e-14, rtol=0)


def test_full_variance_grid_has_no_display_mask():
    x, y = np.meshgrid(np.linspace(-1, 1, 9), np.linspace(0, 1, 7))
    surface = SimpleNamespace(x=x, y=y, values=2 * x - y, relative_variance=y)
    data = SimpleNamespace(field=surface, energy=np.array([-5, 6]), support_radius=None)
    values, alpha, norm = neb_map._field_display(data)
    np.testing.assert_array_equal(values, surface.values)
    np.testing.assert_array_equal(values.mask, np.zeros_like(x, dtype=bool))
    np.testing.assert_array_equal(alpha, np.ones_like(x))
    np.testing.assert_array_equal([norm.vmin, norm.vmax], [-5, 6])
    contours = list(neb_map._variance_lines(surface))
    np.testing.assert_array_equal([level for level, _, _ in contours], [0.05, 0.50, 0.95])
    for level, _, line in contours:
        np.testing.assert_allclose(line[:, 1], level, rtol=0, atol=1e-14)
        np.testing.assert_allclose(line[:, 2], 2 * line[:, 0] - level, rtol=0, atol=1e-14)
