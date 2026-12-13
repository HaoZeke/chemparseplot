# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT

"""PLUMED FES plotting functions.

Provides publication-quality 1D and 2D Free Energy Surface plots
using the Ruhi theme and cmcrameri colormaps.
"""

import matplotlib.pyplot as plt

from chemparseplot.plot.theme import publication_style


@publication_style()
def plot_fes_2d(
    fes_result,
    minima_result=None,
    cmap=None,
    figsize=(8, 6),
    dpi=300,
    *,
    xlabel="Collective Variable 1",
    ylabel="Collective Variable 2",
    unit="kJ/mol",
):
    """Plot 2D Free Energy Surface with optional minima markers.

    Parameters
    ----------
    fes_result : dict
        Output from ``calculate_fes_from_hills``. Must contain keys
        ``fes``, ``x``, ``y``, and ``dimension == 2``.
    minima_result : dict or None
        Output from ``find_fes_minima``. If provided, minima are
        marked with red X markers and labeled.
    cmap : matplotlib colormap or None
        Colormap for the contour plot. Defaults to ``cmcrameri.cm.batlow``.
    figsize : tuple
        Figure size in inches.
    dpi : int
        Figure resolution.
    ylabel : str
        Second collective variable, including its unit.
    xlabel : str
        First collective variable, including its unit.
    unit : str
        Energy unit of the supplied hill heights. No conversion is applied.

    Returns
    -------
    matplotlib.figure.Figure
        The 2D FES contour figure.
    """
    if cmap is None:
        import cmcrameri.cm as cmc  # noqa: PLC0415  optional plotting dep stays lazy

        cmap = cmc.batlow

    fes_data = fes_result["fes"]
    x = fes_result["x"]
    y = fes_result["y"]

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    surface = ax.contourf(x, y, fes_data.T, levels=64, cmap=cmap)
    ax.contour(
        x,
        y,
        fes_data.T,
        levels=surface.levels[1:-1:4],
        colors="#102a39",
        linewidths=0.55,
        alpha=0.42,
    )
    bar = fig.colorbar(surface, ax=ax, label=f"Free energy ({unit})", pad=0.035)
    bar.outline.set_visible(False)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    _label_minima(ax, minima_result, "CV2")
    fig.tight_layout()
    return fig


@publication_style()
def plot_fes_1d(
    fes_result,
    minima_result=None,
    figsize=(8, 5),
    dpi=300,
    *,
    xlabel="Collective Variable 1",
    unit="kJ/mol",
):
    """Plot 1D Free Energy Surface with optional minima markers.

    Parameters
    ----------
    fes_result : dict
        Output from ``calculate_fes_from_hills``. Must contain keys
        ``fes``, ``x``, and ``dimension == 1``.
    minima_result : dict or None
        Output from ``find_fes_minima``. If provided, minima are
        marked with red X markers and labeled.
    figsize : tuple
        Figure size in inches.
    dpi : int
        Figure resolution.
    xlabel : str
        First collective variable, including its unit.
    unit : str
        Energy unit of the supplied hill heights. No conversion is applied.

    Returns
    -------
    matplotlib.figure.Figure
        The 1D FES line plot figure.
    """
    fes_data = fes_result["fes"]
    x = fes_result["x"]

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    ax.plot(x, fes_data, color="#006c70", lw=2.2)
    ax.fill_between(x, fes_data, min(fes_data), alpha=0.1, color="#008781")
    ax.set(xlabel=xlabel, ylabel=f"Free energy ({unit})")
    ax.margins(x=0.015, y=0.13)
    ax.grid(axis="y", alpha=0.18)
    _label_minima(ax, minima_result, "free_energy")
    fig.tight_layout()
    return fig


def _label_minima(ax, result, y_column):
    """Keep the minima identifiable over both light and dark backgrounds."""
    if result is None:
        return
    minima = result["minima"]
    ax.scatter(
        minima["CV1"],
        minima[y_column],
        s=40,
        zorder=5,
        color="#152b3c",
        edgecolors="white",
        linewidths=1.2,
    )
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    for _, row in minima.iterrows():
        x, y = row["CV1"], row[y_column]
        dx = -11 if x > xmin + 0.88 * (xmax - xmin) else 11
        dy = -11 if y > ymin + 0.88 * (ymax - ymin) else 11
        ax.annotate(
            row["letter"],
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            color="#152b3c",
            ha="center",
            va="center",
            fontsize=10,
            weight="bold",
            zorder=6,
            bbox={"boxstyle": "round,pad=0.16", "fc": "white", "ec": "none"},
        )
