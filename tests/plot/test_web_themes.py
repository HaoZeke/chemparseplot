# SPDX-License-Identifier: MIT
"""Both renders share measurements and leave the caller's style in place."""

import matplotlib as mpl
import matplotlib.pyplot as plt
import pytest
from matplotlib.colors import to_hex

from chemparseplot.plot.theme import RUHI_DARK_THEME, RUHI_THEME, save_web_pair


def test_pair_preserves_axes_extent_and_caller_style(tmp_path):
    bounds = []
    caller = plt.figure()

    def draw(theme):
        fig, ax = plt.subplots(figsize=(3, 2))
        ax.plot([0, 1, 2], [0, 0.3, -0.2])
        ax.set_ylabel("Energy")
        assert to_hex(ax.get_facecolor()) == to_hex(theme.facecolor)
        assert to_hex(ax.yaxis.label.get_color()) == to_hex(theme.textcolor)
        bounds.append(ax.axis())
        return fig

    try:
        with mpl.rc_context({"text.color": "olive"}):
            day, night = save_web_pair(draw, tmp_path / "nested" / "band.v1")
            assert mpl.rcParams["text.color"] == "olive"
        assert day.name == "band.v1-web.png"
        assert night.name == "band.v1-web-dark.png"
        assert plt.imread(day).shape == plt.imread(night).shape
        assert bounds[0] == bounds[1]
        for path, theme in ((day, RUHI_THEME), (night, RUHI_DARK_THEME)):
            assert to_hex(plt.imread(path)[0, 0]) == to_hex(theme.facecolor)
        assert plt.gcf() is caller
    finally:
        plt.close(caller)


def test_export_failure_closes_both_figures(tmp_path, monkeypatch):
    before = plt.get_fignums()

    def failed_save(*args, **kwargs):
        raise OSError("Cannot save")

    def draw(theme):
        fig = plt.figure()
        if theme == RUHI_DARK_THEME:
            monkeypatch.setattr(fig, "savefig", failed_save)
        return fig

    with mpl.rc_context({"text.color": "olive"}):
        with pytest.raises(OSError, match="Cannot save"):
            save_web_pair(draw, tmp_path / "band")
        assert mpl.rcParams["text.color"] == "olive"
    assert plt.get_fignums() == before
