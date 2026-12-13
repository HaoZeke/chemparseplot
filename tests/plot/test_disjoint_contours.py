# SPDX-License-Identifier: MIT
"""Disjoint arcs of a variance level share one label and a correct leader."""

import matplotlib.pyplot as plt
import numpy as np

from chemparseplot.plot.neb import _variance_labels


def test_two_arcs_per_level():
    x, y = np.meshgrid(np.linspace(-1, 1, 501), np.linspace(0, 1, 51))
    fig, ax = plt.subplots()
    try:
        levels = [0.05, 0.50, 0.95]
        contours = ax.contour(x, y, x**2, levels=levels)
        assert [len(arcs) for arcs in contours.allsegs] == [2, 2, 2]
        _variance_labels(ax, contours, x, y, np.array([[0, 0.5]]), str)
        fig.canvas.draw()
        assert [float(t.get_text()) for t in ax.texts] == levels
        for label in ax.texts:
            np.testing.assert_allclose(
                label.xy[0] ** 2, float(label.get_text()), rtol=0, atol=4e-6
            )
    finally:
        plt.close(fig)
