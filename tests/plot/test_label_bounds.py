"""Font-dependent spacing stays legible at publication and screen resolution."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from chemparseplot.plot.journal import direct_labels
from chemparseplot.plot.neb import mark_saddle_point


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


def _label_frame(ax):
    ax.figure.draw_without_rendering()
    (label,) = ax.texts
    return label.get_bbox_patch().get_window_extent()


@pytest.mark.parametrize("dpi", [96, 300])
@pytest.mark.parametrize("font_size", [8, 12, 20])
def test_the_label_of_a_saddle_at_the_top_stays_inside_the_axes(dpi, font_size):
    fig, ax = plt.subplots(dpi=dpi)
    ax.plot([0, 1, 2], [0, 1, 0])
    bottom, _ = ax.get_ylim()
    mark_saddle_point(ax, 1, 1, font_size=font_size, vline=True)
    assert _label_frame(ax).y1 < ax.bbox.y1
    assert ax.get_ylim()[0] == pytest.approx(bottom)
    # Data that is added afterwards still widens the range.
    ax.plot([0, 2], [0, 9])
    assert ax.get_ylim()[1] > 9
    plt.close(fig)


def test_a_saddle_label_moves_no_other_range():
    fig, (profile, landscape) = plt.subplots(1, 2)
    profile.plot([0, 1, 2], [0, 1, 4])
    landscape.plot([0, 1, 2], [0, 1, 0])
    before = [ax.get_ylim() for ax in (profile, landscape)]
    mark_saddle_point(profile, 1, 1, vline=True)
    mark_saddle_point(landscape, 1, 1)
    np.testing.assert_allclose([profile.get_ylim(), landscape.get_ylim()], before)
    plt.close(fig)
