"""Font-dependent spacing stays legible at publication and screen resolution."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from chemparseplot.plot.journal import direct_labels


@pytest.mark.parametrize("dpi", [96, 150, 300])
def test_direct_math_labels_clear_multiline_text(dpi):
    fig, ax = plt.subplots(dpi=dpi, layout="constrained")
    ax.plot([0, 1], [1, 0.9], label="sample\nmean")
    ax.plot([0, 1], [0, 0.901], label=r"$\sigma_{xy}^{2}$")
    ax.plot([0, 1], [np.nan, np.nan], label="missing")
    labels = direct_labels(ax)
    fig.canvas.draw()
    assert len(labels) == 2
    a, b = [label.get_window_extent() for label in labels]
    assert a.y1 < b.y0
    plt.close(fig)


def test_direct_labels_with_no_observations():
    fig, ax = plt.subplots()
    ax.plot([0], [np.nan], label="missing")
    assert direct_labels(ax) == []
    plt.close(fig)
