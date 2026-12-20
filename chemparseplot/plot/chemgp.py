"""ChemGP visualization functions.

Mixed plotnine (for 1D line charts) and matplotlib (for 2D
contour surfaces) plotting functions for GP-based optimization
convergence, surfaces, and diagnostics.

Surface plots use matplotlib contourf with the RUHI colormap,
matching the Julia CairoMakie originals. Line charts use plotnine
for ggplot2 grammar; plotnine and pandas are imported when a line
chart is first drawn, so the surface plots need neither.

```{versionadded} 1.4.0
```
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import TYPE_CHECKING

import matplotlib.patheffects as mpe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.ticker import AutoLocator

from chemparseplot.plot.journal import DEFAULT_JOURNAL, apply_style, fit_height
from chemparseplot.plot.palette import RUHI_SEQUENTIAL, best_contrast
from chemparseplot.plot.theme import (
    RUHI_COLORS,
    get_theme,
    setup_publication_theme,
)

if TYPE_CHECKING:
    import pandas as pd
    from plotnine import ggplot

    from chemparseplot.plot.journal import JournalPreset

log = logging.getLogger(__name__)

# Ordered palette for method comparisons
_METHOD_PALETTE = [
    RUHI_COLORS["teal"],
    RUHI_COLORS["coral"],
    RUHI_COLORS["sky"],
    RUHI_COLORS["magenta"],
    RUHI_COLORS["sunshine"],
]

_STROKE = [mpe.withStroke(linewidth=1.5, foreground="black")]


@lru_cache(maxsize=1)
def _gg():
    import plotnine

    return plotnine


@lru_cache(maxsize=1)
def _jost_theme():
    gg = _gg()
    return gg.theme_minimal() + gg.theme(
        text=gg.element_text(family="Jost"),
        plot_title=gg.element_text(family="Jost", size=12),
        axis_title=gg.element_text(family="Jost", size=11),
        strip_text=gg.element_text(family="Jost", size=10),
    )


def _ensure_ruhi_cmap():
    """Ensure the ruhi_diverging colormap is registered."""
    try:
        plt.colormaps["ruhi_diverging"]
    except KeyError:
        from chemparseplot.plot.theme import build_cmap

        build_cmap(
            [
                RUHI_COLORS["teal"],
                RUHI_COLORS["sky"],
                RUHI_COLORS["magenta"],
                RUHI_COLORS["coral"],
                RUHI_COLORS["sunshine"],
            ],
            name="ruhi_diverging",
        )
    # Also register the reversed version
    try:
        plt.colormaps["ruhi_diverging_r"]
    except KeyError:
        cmap = plt.colormaps["ruhi_diverging"]
        plt.colormaps.register(cmap.reversed(), name="ruhi_diverging_r")


def _setup():
    """Common setup for matplotlib plots."""
    _ensure_ruhi_cmap()
    setup_publication_theme(get_theme("ruhi"))


# ---- Plotnine-based 1D line charts ----


def plot_convergence_curve(
    df: pd.DataFrame,
    x: str = "oracle_calls",
    y: str = "max_fatom",
    color: str = "method",
    log_y: bool = True,
    conv_tol: float | dict | None = None,
    width: float = 3.2,
    height: float = 2.5,
) -> ggplot:
    """Log-scale convergence: oracle calls vs force, colored by method.

    Parameters
    ----------
    df : pandas.DataFrame
        Long-form table with at least columns *x*, *y*, and *color*.
    x : str
        Column for the horizontal axis (default ``"oracle_calls"``).
    y : str
        Column for the vertical axis.  Auto-selects LaTeX label for
        ``ci_force``, ``max_fatom``, ``max_force``, ``force_norm``.
    color : str
        Column used to color lines by method.
    log_y : bool
        Apply log10 scale to the y axis.
    conv_tol : float or dict or None
        Single float draws one horizontal line. Dict mapping method name
        to threshold draws per-method dashed lines in matching colors.
    width, height : float
        Figure size in inches.

    Returns
    -------
    plotnine.ggplot
        A ggplot object.  Call ``.save()`` or assign to render.

    Examples
    --------
    >>> import pandas as pd
    >>> cols = {"oracle_calls": [1, 2, 3], "max_fatom": [1.0, 0.5, 0.1]}
    >>> cols["method"] = ["GP"] * 3
    >>> df = pd.DataFrame(cols)
    >>> fig = plot_convergence_curve(df, conv_tol=0.2)

    ```{versionadded} 1.4.0
    ```
    """
    gg = _gg()
    methods = list(df[color].unique())
    palette = {
        method: _METHOD_PALETTE[index % len(_METHOD_PALETTE)]
        for index, method in enumerate(methods)
    }

    y_label = {
        "ci_force": r"CI $|F|$ (eV/$\AA$)",
        "max_fatom": r"$|F|_{\max}$ (eV/$\AA$)",
        "max_force": r"$|F|_{\max}$ (eV/$\AA$)",
        "force_norm": r"$\|F\|$ (eV/$\AA$)",
    }.get(y, y)

    p = (
        gg.ggplot(df, gg.aes(x=x, y=y, color=color))
        + gg.geom_line(size=0.9)
        + gg.geom_point(size=1.5, alpha=0.7)
        + gg.scale_color_manual(values=palette)
        + gg.labs(
            x="Oracle calls",
            y=y_label,
            color="Method",
        )
        + _jost_theme()
        + gg.theme(figure_size=(width, height))
    )
    if log_y:
        p = p + gg.scale_y_log10()
    if conv_tol is not None:
        if isinstance(conv_tol, dict):
            for method_name, tol_val in conv_tol.items():
                method_color = palette.get(method_name, "grey")
                p = p + gg.geom_hline(
                    yintercept=tol_val,
                    linetype="dashed",
                    color=method_color,
                    size=0.4,
                    alpha=0.6,
                )
        else:
            p = p + gg.geom_hline(
                yintercept=conv_tol,
                linetype="dashed",
                color="grey",
                size=0.5,
            )
    return p


def plot_rff_quality(
    df: pd.DataFrame,
    exact_e_mae: float,
    exact_g_mae: float,
    width: float = 3.2,
    height: float = 2.5,
) -> ggplot:
    """Two-panel plot of energy and gradient MAE vs RFF dimension.

    Parameters
    ----------
    df : pandas.DataFrame
        Table with columns ``d_rff``, ``energy_mae``, ``gradient_mae``.
    exact_e_mae : float
        Exact GP energy MAE baseline (drawn as dashed horizontal line).
    exact_g_mae : float
        Exact GP gradient MAE baseline.
    width, height : float
        Figure size in inches.

    Returns
    -------
    plotnine.ggplot
        Two-facet plot: Energy MAE and Gradient MAE vs D_rff.

    Examples
    --------
    >>> import pandas as pd
    >>> cols = {"d_rff": [50, 100, 200], "energy_mae": [0.5, 0.2, 0.1]}
    >>> cols["gradient_mae"] = [1.0, 0.4, 0.2]
    >>> df = pd.DataFrame(cols)
    >>> fig = plot_rff_quality(df, exact_e_mae=0.05, exact_g_mae=0.1)

    ```{versionadded} 1.4.0
    ```
    """
    import pandas as pd

    gg = _gg()
    e_df = (
        df[["d_rff", "energy_mae"]]
        .rename(columns={"energy_mae": "mae"})
        .assign(metric="Energy MAE")
    )
    g_df = (
        df[["d_rff", "gradient_mae"]]
        .rename(columns={"gradient_mae": "mae"})
        .assign(metric="Gradient MAE")
    )
    long = pd.concat([e_df, g_df], ignore_index=True)

    baselines = pd.DataFrame(
        {
            "metric": ["Energy MAE", "Gradient MAE"],
            "exact": [exact_e_mae, exact_g_mae],
        }
    )

    p = (
        gg.ggplot(long, gg.aes(x="d_rff", y="mae"))
        + gg.geom_line(color=RUHI_COLORS["teal"], size=0.9)
        + gg.geom_point(color=RUHI_COLORS["teal"], size=1.5)
        + gg.geom_hline(
            data=baselines,
            mapping=gg.aes(yintercept="exact"),
            linetype="dashed",
            color=RUHI_COLORS["coral"],
            size=0.5,
        )
        + gg.facet_wrap("metric", ncol=2, scales="free_y")
        + gg.labs(x=r"$D_{\mathrm{RFF}}$", y="MAE")
        + _jost_theme()
        + gg.theme(figure_size=(width, height))
    )
    return p


def plot_hyperparameter_sensitivity(
    x_slice: np.ndarray,
    y_true: np.ndarray,
    panels: dict[str, dict],
    width: float = 10.5,
    height: float = 9.0,
) -> plt.Figure:
    """3x3 grid of 1D GP slices with confidence bands.

    Columns correspond to lengthscale values, rows to signal variance.
    Each panel shows the true surface (dashed), GP mean (teal), and a
    +/- 2 sigma confidence band (sky).

    Parameters
    ----------
    x_slice : numpy.ndarray
        Shared x coordinates for all panels.
    y_true : numpy.ndarray
        True surface values at *x_slice*.
    panels : dict[str, dict]
        ``{"gp_ls1_sv1": {"E_pred": array, "E_std": array}, ...}``
        for each of the 9 panels.  Keys follow the pattern
        ``gp_ls{col}_sv{row}`` with col, row in 1..3.
    width, height : float
        Figure size in inches.

    Returns
    -------
    matplotlib.figure.Figure
        The 3x3 figure with a shared legend below the grid.

    Examples
    --------
    >>> import numpy as np
    >>> x = np.linspace(-2, 2, 50)
    >>> panels = {"gp_ls1_sv1": {"E_pred": np.sin(x), "E_std": np.full_like(x, 0.1)}}
    >>> fig = plot_hyperparameter_sensitivity(x, np.sin(x), panels)

    ```{versionadded} 1.4.0
    ```
    """
    _setup()

    ls_labels = [r"$\ell = 0.05$", r"$\ell = 0.3$", r"$\ell = 2.0$"]
    sv_labels = [r"$\sigma_f = 0.1$", r"$\sigma_f = 1.0$", r"$\sigma_f = 100$"]

    fig, axes = plt.subplots(3, 3, figsize=(width, height), layout="constrained")

    for j in range(3):  # lengthscale (columns)
        for i in range(3):  # signal variance (rows)
            ax = axes[i][j]
            name = f"gp_ls{j + 1}_sv{i + 1}"
            if name not in panels:
                ax.set_visible(False)
                continue

            e_pred = np.asarray(panels[name]["E_pred"])
            e_std = np.asarray(panels[name]["E_std"])

            # Confidence band
            ax.fill_between(
                x_slice,
                e_pred - 2 * e_std,
                e_pred + 2 * e_std,
                color=RUHI_COLORS["sky"],
                alpha=0.3,
            )
            # True surface
            ax.plot(x_slice, y_true, color="black", linewidth=1.0, linestyle="--")
            # GP mean
            ax.plot(x_slice, e_pred, color=RUHI_COLORS["teal"], linewidth=1.5)

            ax.set_ylim(-250, 100)

            # Column title (top row only)
            if i == 0:
                ax.set_title(ls_labels[j], fontsize=11)
            # Row label (left column only)
            if j == 0:
                ax.set_ylabel(sv_labels[i], fontsize=11)
            else:
                ax.set_yticklabels([])
            # X label (bottom row only)
            if i == 2:
                ax.set_xlabel(r"$x$", fontsize=11)
            else:
                ax.set_xticklabels([])

    # Legend below the grid
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    handles = [
        Line2D([0], [0], color="black", linestyle="--", label="True surface"),
        Line2D([0], [0], color=RUHI_COLORS["teal"], linewidth=1.5, label="GP mean"),
        Patch(facecolor=RUHI_COLORS["sky"], alpha=0.3, label=r"$\pm 2\sigma$"),
    ]
    fig.legend(
        handles=handles,
        loc="outside lower center",
        ncol=3,
        fontsize=10,
    )

    return fig


def plot_trust_region(
    x_slice: np.ndarray,
    e_true: np.ndarray,
    e_pred: np.ndarray,
    e_std: np.ndarray,
    in_trust: np.ndarray,
    train_x: np.ndarray | None = None,
    width: float = 7.0,
    height: float = 5.0,
) -> plt.Figure:
    """Trust region illustration with confidence band, boundary markers,
    and hypothetical bad step + oracle fallback.

    Shows the GP mean, +/- 2 sigma band, true surface, trust boundary
    (magenta dotted), a bad GP step (coral X) outside the trust region,
    and the oracle fallback (teal star) at the true energy.

    Parameters
    ----------
    x_slice : numpy.ndarray
        X coordinates along the 1D slice.
    e_true : numpy.ndarray
        True energy values.
    e_pred : numpy.ndarray
        GP predicted energy values.
    e_std : numpy.ndarray
        GP standard deviation.
    in_trust : numpy.ndarray
        Boolean mask (1.0 for in trust, 0.0 for outside).
    train_x : numpy.ndarray or None
        X coordinates of training points (projected to true surface).
    width, height : float
        Figure size in inches.

    Returns
    -------
    matplotlib.figure.Figure
        Single-axis figure with trust region annotations.

    Examples
    --------
    >>> import numpy as np
    >>> x = np.linspace(-2, 2, 100)
    >>> trust = (np.abs(x) < 1).astype(float)
    >>> fig = plot_trust_region(x, np.sin(x), np.sin(x) * 0.9, np.full(100, 0.1), trust)

    ```{versionadded} 1.4.0
    ```
    """
    _setup()

    fig, ax = plt.subplots(figsize=(width, height))

    # Confidence band
    ax.fill_between(
        x_slice,
        e_pred - 2 * e_std,
        e_pred + 2 * e_std,
        color=RUHI_COLORS["sky"],
        alpha=0.25,
        label=r"$\pm 2\sigma$",
    )

    # True surface
    ax.plot(
        x_slice,
        e_true,
        color="black",
        linewidth=1.0,
        linestyle="--",
        label="True surface",
    )

    # GP mean
    ax.plot(x_slice, e_pred, color=RUHI_COLORS["teal"], linewidth=1.5, label="GP mean")

    # Trust boundary vertical lines
    trust_bool = np.asarray(in_trust) > 0.5
    boundary_idx = np.where(np.diff(trust_bool.astype(int)) != 0)[0]
    for bi in boundary_idx:
        ax.axvline(
            x_slice[bi], color=RUHI_COLORS["magenta"], linewidth=1.0, linestyle=":"
        )

    # Training points projected to true surface
    if train_x is not None and len(train_x) > 0:
        # Find closest slice index for each training x
        train_e = []
        for tx in train_x:
            idx = np.argmin(np.abs(x_slice - tx))
            train_e.append(e_true[idx])
        ax.scatter(train_x, train_e, c="black", s=36, zorder=30)

    # Hypothetical bad step outside trust region
    x_bad = 1.0
    idx_bad = np.argmin(np.abs(x_slice - x_bad))
    e_bad_pred = e_pred[idx_bad]
    e_bad_true = e_true[idx_bad]

    ax.scatter(
        [x_bad], [e_bad_pred], marker="X", s=100, c=RUHI_COLORS["coral"], zorder=31
    )
    ax.scatter([x_bad], [e_bad_true], marker="*", s=100, c=RUHI_COLORS["teal"], zorder=31)

    ax.annotate(
        "GP step",
        (x_bad, e_bad_pred),
        textcoords="offset points",
        xytext=(5, 8),
        fontsize=9,
        color=RUHI_COLORS["coral"],
    )
    ax.annotate(
        "Oracle fallback",
        (x_bad, e_bad_true),
        textcoords="offset points",
        xytext=(5, 8),
        fontsize=9,
        color=RUHI_COLORS["teal"],
    )

    # Trust boundary label
    if len(boundary_idx) > 0:
        bx = x_slice[boundary_idx[-1]]
        ax.annotate(
            "trust\nboundary",
            (bx, -50),
            textcoords="offset points",
            xytext=(5, 0),
            fontsize=8,
            color=RUHI_COLORS["magenta"],
        )

    ax.set_ylim(-250, 100)
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$E$ (a.u.)")
    ax.legend(loc="upper left", fontsize=9)

    fig.tight_layout()
    return fig


def plot_fps_projection(
    selected_pc1,
    selected_pc2,
    pruned_pc1,
    pruned_pc2,
    width: float = 3.2,
    height: float = 2.5,
) -> ggplot:
    """PCA scatter of FPS-selected (teal) vs pruned (grey) points.

    Parameters
    ----------
    selected_pc1, selected_pc2 : array-like
        PCA coordinates of the selected (retained) subset.
    pruned_pc1, pruned_pc2 : array-like
        PCA coordinates of the pruned (discarded) points.
    width, height : float
        Figure size in inches.

    Returns
    -------
    plotnine.ggplot
        Scatter plot with two groups colored by selection status.

    Examples
    --------
    >>> import numpy as np
    >>> fig = plot_fps_projection([0, 1, 2], [0, 1, 0], [0.5, 1.5], [0.3, 0.8])

    ```{versionadded} 1.4.0
    ```
    """
    import pandas as pd

    gg = _gg()
    sel_df = pd.DataFrame(
        {
            "pc1": np.asarray(selected_pc1),
            "pc2": np.asarray(selected_pc2),
            "group": "Selected",
        }
    )
    prn_df = pd.DataFrame(
        {
            "pc1": np.asarray(pruned_pc1),
            "pc2": np.asarray(pruned_pc2),
            "group": "Pruned",
        }
    )
    all_df = pd.concat([prn_df, sel_df], ignore_index=True)

    palette = {
        "Selected": RUHI_COLORS["teal"],
        "Pruned": "#AAAAAA",
    }

    p = (
        gg.ggplot(all_df, gg.aes(x="pc1", y="pc2", color="group"))
        + gg.geom_point(size=1.5, alpha=0.7)
        + gg.scale_color_manual(values=palette)
        + gg.labs(x=r"$\mathrm{PC}_1$", y=r"$\mathrm{PC}_2$", color="")
        + _jost_theme()
        + gg.theme(figure_size=(width, height))
    )
    return p


def plot_energy_profile(
    df: pd.DataFrame,
    x: str = "image",
    y: str = "energy",
    color: str = "method",
    width: float = 3.2,
    height: float = 2.5,
) -> ggplot:
    """NEB energy profile: image index vs relative energy, colored by method.

    Parameters
    ----------
    df : pandas.DataFrame
        Long-form table with columns *x*, *y*, and *color*.
    x : str
        Column for horizontal axis (default ``"image"``).
    y : str
        Column for vertical axis (default ``"energy"``).
    color : str
        Column used to color lines by method.
    width, height : float
        Figure size in inches.

    Returns
    -------
    plotnine.ggplot
        Line + point plot of NEB energy profile.

    Examples
    --------
    >>> import pandas as pd
    >>> cols = {"image": [0, 1, 2], "energy": [0.0, 0.5, 0.0], "method": ["NEB"] * 3}
    >>> df = pd.DataFrame(cols)
    >>> fig = plot_energy_profile(df)

    ```{versionadded} 1.4.0
    ```
    """
    gg = _gg()
    methods = list(df[color].unique())
    palette = {
        method: _METHOD_PALETTE[index % len(_METHOD_PALETTE)]
        for index, method in enumerate(methods)
    }

    p = (
        gg.ggplot(df, gg.aes(x=x, y=y, color=color))
        + gg.geom_line(size=0.9)
        + gg.geom_point(size=2.0)
        + gg.scale_color_manual(values=palette)
        + gg.labs(
            x="Image index",
            y=r"$\Delta E$ (eV)",
            color="Method",
        )
        + _jost_theme()
        + gg.theme(figure_size=(width, height))
    )
    return p


# ---- Matplotlib-based 2D surface plots ----


def plot_surface_contour(
    grid_x,
    grid_y,
    grid_z,
    paths: dict[str, tuple] | None = None,
    points: dict[str, tuple] | None = None,
    clamp_lo: float | None = None,
    clamp_hi: float | None = None,
    levels: int | np.ndarray | None = None,
    contour_step: float | None = None,
    _point_style: str = "star",
    width: float | None = None,
    height: float | None = None,
    *,
    journal: str | JournalPreset | None = None,
    columns: str = "single",
    cmap: str | None = None,
    xlabel: str = r"$x$",
    ylabel: str = r"$y$",
    zlabel: str = r"$E$ (eV)",
) -> plt.Figure:
    """2D filled contour with optional path and point overlays.

    Drawn in the style of :mod:`chemparseplot.plot.journal`: one column of
    ``journal`` wide and as tall as the equal-aspect map needs, filled with
    ``ruhi_diverging``. Filled bands, contour lines and colour-bar ticks
    share one set of levels, and each contour line is black or white,
    whichever contrasts more with the bands on either side. Paths are white
    lines with a dark outline through numbered sky-blue images. Minima are
    white circles (A, B, ...), saddles white crosses (S1, S2, ...) and other
    points sunshine stars.

    Parameters
    ----------
    grid_x, grid_y, grid_z : array-like
        2D meshgrid arrays for the surface.
    paths : dict or None
        ``{label: (xs, ys)}`` paths to overlay as lines.
    points : dict or None
        ``{label: (xs, ys)}`` scatter points to overlay.
        For "minima"/"saddles" keys, uses circle/x markers with labels.
        For "endpoints", uses star markers.
    clamp_lo, clamp_hi : float or None
        Value clamping for z data.
    levels : int or array or None
        Explicit contour levels. If None, the levels are the ticks
        matplotlib's automatic locator puts on the colour bar, which it
        spaces by the tick font size, so every band edge is labelled.
    contour_step : float or None
        Step between contour lines. If None, lines are drawn at the levels.
    point_style : str
        Default point style: "star" or "labeled".
    width, height : float or None
        Figure size in inches. Default: the ``columns`` width of
        ``journal`` and the height the map needs at that width.
    journal : str or JournalPreset or None
        Journal whose style goes into the global rcParams, so the figure
        saves in it (default ``"acs"``).
    columns : str
        Column span for the default width.
    cmap : str or None
        Colour map name (default ``"ruhi_diverging"``).
    xlabel, ylabel, zlabel : str
        Axis labels and colour-bar label.

    Returns
    -------
    matplotlib.figure.Figure
        Contour figure with optional overlays.

    Examples
    --------
    >>> import numpy as np
    >>> x = np.linspace(-2, 2, 50)
    >>> X, Y = np.meshgrid(x, x)
    >>> Z = np.sin(X) * np.cos(Y)
    >>> fig = plot_surface_contour(X, Y, Z, clamp_lo=-1, clamp_hi=1)

    ```{versionadded} 1.4.0
    ```

    ```{versionchanged} 1.14.0
    Journal style and size by default, the ``ruhi_diverging`` map, shared
    levels for bands, lines and colour bar; added *journal*,
    *columns*, *cmap*, *xlabel*, *ylabel* and *zlabel*.
    ```
    """
    _ensure_ruhi_cmap()
    style = apply_style(journal or DEFAULT_JOURNAL, theme="ruhi")
    cmap = cmap or "ruhi_diverging"

    gz = np.asarray(grid_z, dtype=float).copy()
    if clamp_lo is not None:
        gz = np.clip(gz, clamp_lo, None)
    if clamp_hi is not None:
        gz = np.clip(gz, None, clamp_hi)

    lo = clamp_lo if clamp_lo is not None else float(np.nanmin(gz))
    hi = clamp_hi if clamp_hi is not None else float(np.nanmax(gz))
    gx = np.asarray(grid_x, dtype=float)
    gy = np.asarray(grid_y, dtype=float)

    fig_w = style.width(columns) if width is None else width
    fig_h = height
    if fig_h is None:
        fig_h = fig_w * np.ptp(gy) / np.ptp(gx)
        if style.preset.max_height is not None:
            fig_h = min(fig_h, style.preset.max_height)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), layout="constrained")
    ax.set_xlim(gx.min(), gx.max())
    ax.set_ylim(gy.min(), gy.max())
    ax.set_aspect("equal")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    if levels is None:
        levels = _colorbar_levels(ax, lo, hi, cmap, zlabel)
    cf = ax.contourf(gx, gy, gz, levels=levels, cmap=cmap)
    cbar = fig.colorbar(cf, cax=_colorbar_axes(ax), label=zlabel)
    if contour_step is None:
        line_levels = np.asarray(cf.levels)
    else:
        line_levels = np.arange(lo, hi + contour_step, contour_step)
    inside = line_levels[(line_levels > np.nanmin(gz)) & (line_levels < np.nanmax(gz))]
    if len(inside):
        lines = ax.contour(
            gx,
            gy,
            gz,
            levels=inside,
            colors=_contour_line_colors(cf, inside, style),
            linewidths=style.narrow,
        )
        cbar.add_lines(lines)

    if paths is not None:
        outline = [
            mpe.Stroke(
                linewidth=style.wide + 2 * style.narrow, foreground=style.textcolor
            ),
            mpe.Normal(),
        ]
        offset = style.gap + style.marker / 2
        for _label, (xs, ys) in paths.items():
            xs = np.asarray(xs)
            ys = np.asarray(ys)
            ax.plot(
                xs,
                ys,
                color=style.facecolor,
                linewidth=style.wide,
                path_effects=outline,
                zorder=30,
            )
            ax.scatter(
                xs,
                ys,
                c=RUHI_COLORS["sky"],
                s=style.marker**2,
                marker="o",
                edgecolors=style.facecolor,
                linewidths=style.narrow,
                zorder=31,
            )
            # Image numbers go below the path, point labels above it, so the
            # two never cover each other where an image is a stationary point.
            for j in range(len(xs)):
                ax.annotate(
                    str(j + 1),
                    (xs[j], ys[j]),
                    textcoords="offset points",
                    xytext=(offset, -offset),
                    va="top",
                    fontsize=style.footnote,
                    color=style.facecolor,
                    path_effects=style.halo(),
                    zorder=32,
                )

    if points is not None:
        _min_labels = iter(["A", "B", "C", "D", "E"])
        _sad_labels = iter(["S1", "S2", "S3", "S4"])
        big = style.marker_large
        offset = style.gap + big / 2
        label_kw = {
            "textcoords": "offset points",
            "xytext": (offset, offset),
            "va": "bottom",
            "fontsize": style.body,
            "fontweight": "bold",
            "color": style.facecolor,
            "path_effects": style.halo(),
            "zorder": 34,
        }
        marker_kw = {
            "c": style.facecolor,
            "s": big**2,
            "edgecolors": style.textcolor,
            "linewidths": style.narrow,
            "zorder": 33,
        }

        for pname, (xs, ys) in points.items():
            xs = np.asarray(xs)
            ys = np.asarray(ys)

            if "minim" in pname.lower():
                ax.scatter(xs, ys, marker="o", **marker_kw)
                for k in range(len(xs)):
                    ax.annotate(next(_min_labels, f"M{k}"), (xs[k], ys[k]), **label_kw)
            elif "saddle" in pname.lower():
                ax.scatter(xs, ys, marker="X", **marker_kw)
                for k in range(len(xs)):
                    ax.annotate(next(_sad_labels, f"S{k}"), (xs[k], ys[k]), **label_kw)
            else:
                # A star fills half its box, so it gets twice the area.
                ax.scatter(
                    xs,
                    ys,
                    marker="*",
                    **{**marker_kw, "c": RUHI_COLORS["sunshine"], "s": 2 * big**2},
                )

    if height is None:
        fit_height(fig)
    return fig


# Matplotlib's colour-bar defaults (Figure.colorbar): gap to the parent of 0.05
# of its width, and length 20 times the thickness.
_CBAR_PAD = 0.05
_CBAR_ASPECT = 20.0


def _colorbar_axes(ax):
    """Colour-bar axes exactly as tall as the equal-aspect ``ax``.

    A colour bar attached with ``ax=`` spans the layout cell, which is taller
    than an equal-aspect map; this one is an inset on the map's own box, with
    matplotlib's default gap and aspect. Its width follows from the data
    aspect, which an equal-aspect box keeps, so no layout pass is needed.
    """
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    box_aspect = abs(y1 - y0) / abs(x1 - x0)
    return ax.inset_axes([1.0 + _CBAR_PAD, 0.0, box_aspect / _CBAR_ASPECT, 1.0])


def _colorbar_levels(ax, lo, hi, cmap, label) -> np.ndarray:
    """Levels at the ticks matplotlib's automatic locator puts on the colour
    bar of ``ax`` for ``[lo, hi]``, extended by one tick to cover the range."""
    fig = ax.figure
    probe = fig.colorbar(
        ScalarMappable(Normalize(lo, hi), cmap=cmap), cax=_colorbar_axes(ax), label=label
    )
    fig.draw_without_rendering()
    locator = AutoLocator()
    locator.set_axis(probe.ax.yaxis)
    levels = locator.tick_values(lo, hi)
    probe.remove()
    return levels


def _contour_line_colors(filled, line_levels, style) -> list[str]:
    """Text or background colour for each line, whichever contrasts more with
    the filled bands on both sides of it."""
    bounds = np.asarray(filled.levels)
    bands = filled.to_rgba(filled.cvalues)[:, :3]
    last = len(bands) - 1
    candidates = (style.textcolor, style.facecolor)
    colors = []
    for value in line_levels:
        below = int(np.clip(np.searchsorted(bounds, value, side="left") - 1, 0, last))
        above = int(np.clip(np.searchsorted(bounds, value, side="right") - 1, 0, last))
        colors.append(best_contrast(bands[[below, above]], candidates))
    return colors


def plot_gp_progression(
    grids: dict[int, dict],
    _true_energy,
    x_range,
    y_range,
    clamp_lo: float = -200.0,
    clamp_hi: float = 50.0,
    n_cols: int = 2,
    width: float = 10.0,
    height: float = 8.0,
) -> plt.Figure:
    """Faceted contour panels showing GP mean at different training sizes.

    Matches Julia: clamped energy, RUHI colormap, black contour lines,
    training points as black dots.

    Parameters
    ----------
    grids : dict
        ``{n_train: {"gp_mean": 2d_array, "train_x": array, "train_y": array}}``.
    true_energy : array-like
        2D array of the true energy surface.
    x_range, y_range : array-like
        1D coordinate arrays for the grid.
    clamp_lo, clamp_hi : float
        Energy clamping range.
    n_cols : int
        Number of columns in the panel layout.
    width, height : float
        Figure size in inches.

    Returns
    -------
    matplotlib.figure.Figure
        Multi-panel contour figure with shared colorbar.

    Examples
    --------
    >>> import numpy as np
    >>> x = np.linspace(-2, 2, 40)
    >>> X, Y = np.meshgrid(x, x)
    >>> gp_mean = np.sin(X) * np.cos(Y)
    >>> grids = {5: {"gp_mean": gp_mean, "train_x": [0, 1], "train_y": [0, 1]}}
    >>> fig = plot_gp_progression(grids, gp_mean, x, x)

    ```{versionadded} 1.4.0
    ```
    """
    _setup()

    sorted_grids = sorted(grids.items())
    n_panels = len(sorted_grids)
    n_rows = (n_panels + n_cols - 1) // n_cols

    xv, yv = np.meshgrid(x_range, y_range)
    levels = np.linspace(clamp_lo, clamp_hi, 25)
    contour_levels = np.arange(clamp_lo, clamp_hi + 25, 25)

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(width, height),
        squeeze=False,
        layout="constrained",
    )

    cf = None
    for idx, (n_train, data) in enumerate(sorted_grids):
        row, col = divmod(idx, n_cols)
        ax = axes[row][col]
        gp_mean = np.clip(np.asarray(data["gp_mean"]), clamp_lo, clamp_hi)

        cf = ax.contourf(xv, yv, gp_mean, levels=levels, cmap="ruhi_diverging")
        ax.contour(xv, yv, gp_mean, levels=contour_levels, colors="black", linewidths=0.3)

        # Training points
        if "train_x" in data and "train_y" in data:
            ax.scatter(
                data["train_x"],
                data["train_y"],
                c="black",
                s=15,
                marker="o",
                edgecolors="white",
                linewidths=0.5,
                zorder=30,
            )

        ax.set_title(f"$N = {n_train}$", fontsize=11)
        ax.set_aspect("equal")
        if row == n_rows - 1:
            ax.set_xlabel(r"$x$")
        if col == 0:
            ax.set_ylabel(r"$y$")

    # Hide unused axes
    for idx in range(n_panels, n_rows * n_cols):
        row, col = divmod(idx, n_cols)
        axes[row][col].set_visible(False)

    if cf is not None:
        fig.colorbar(cf, ax=axes.ravel().tolist(), label=r"$E$ (a.u.)", shrink=0.8)

    return fig


def plot_nll_landscape(
    grid_x,
    grid_y,
    grid_nll,
    grid_grad_norm=None,
    optimum: tuple[float, float] | None = None,
    width: float = 7.0,
    height: float = 5.0,
) -> plt.Figure:
    """NLL contour in (log sigma^2, log theta) space.

    Matches Julia: reversed RUHI colormap (low NLL = warm),
    quantile-clipped, gradient norm dashed overlay.

    Parameters
    ----------
    grid_x, grid_y : array-like
        2D meshgrid of log sigma^2 and log theta values.
    grid_nll : array-like
        2D array of NLL values.
    grid_grad_norm : array-like or None
        2D array of gradient norm values (dashed contour overlay).
    optimum : tuple or None
        (log_sigma2, log_theta) of the MAP optimum to mark.
    width, height : float
        Figure size in inches.

    Returns
    -------
    matplotlib.figure.Figure
        NLL contour with optional gradient norm overlay and optimum marker.

    Examples
    --------
    >>> import numpy as np
    >>> x = np.linspace(-3, 3, 25)
    >>> X, Y = np.meshgrid(x, x)
    >>> nll = (X - 0.5)**2 + (Y + 1)**2
    >>> fig = plot_nll_landscape(X, Y, nll, optimum=(0.5, -1.0))

    ```{versionadded} 1.4.0
    ```
    """
    _setup()

    fig, ax = plt.subplots(figsize=(width, height))
    gx = np.asarray(grid_x)
    gy = np.asarray(grid_y)
    gz = np.asarray(grid_nll)

    # Log-scale shifted NLL to reveal basin structure.
    # NLL ranges from ~-300 to ~40000; linear colormap hides the basin.
    finite = gz[np.isfinite(gz)]
    nll_min = float(np.min(finite))
    # Shift so minimum = 1, then log10
    gz_shifted = np.where(np.isfinite(gz), gz - nll_min + 1.0, np.nan)
    gz_log = np.log10(gz_shifted)

    # Clip top 2% of log values for clean colorbar
    log_finite = gz_log[np.isfinite(gz_log)]
    hi = float(np.quantile(log_finite, 0.98))
    gz_clipped = np.clip(gz_log, 0, hi)

    # Reversed sequential map: low NLL is light and warm.
    cf = ax.contourf(gx, gy, gz_clipped, levels=20, cmap=f"{RUHI_SEQUENTIAL}_r")
    fig.colorbar(
        cf,
        ax=ax,
        label=r"$\log_{10}(\mathcal{L}_{\mathrm{MAP}} - \mathcal{L}_{\min} + 1)$",
        shrink=0.8,
    )

    # Gradient norm overlay (dashed black contours)
    if grid_grad_norm is not None:
        gg = np.asarray(grid_grad_norm)
        g_finite = gg[np.isfinite(gg)]
        if len(g_finite) > 0:
            g_lo = np.quantile(g_finite, 0.05)
            g_hi = np.quantile(g_finite, 0.80)
            gg_clipped = np.clip(gg, g_lo, g_hi)
            ax.contour(
                gx,
                gy,
                gg_clipped,
                levels=8,
                colors="black",
                linewidths=0.5,
                linestyles="--",
            )

    ax.set_xlabel(r"$\ln\,\sigma^2$")
    ax.set_ylabel(r"$\ln\,\theta$")

    if optimum is not None:
        ax.plot(
            optimum[0],
            optimum[1],
            marker="*",
            color=RUHI_COLORS["coral"],
            markersize=15,
            markeredgecolor="white",
            markeredgewidth=0.8,
            zorder=30,
        )

    fig.tight_layout()
    return fig


def plot_variance_overlay(
    grid_x,
    grid_y,
    grid_energy,
    grid_variance,
    train_points: tuple | None = None,
    stationary: dict | None = None,
    clamp_lo: float = -200.0,
    clamp_hi: float = 50.0,
    width: float = 7.0,
    height: float = 5.0,
) -> plt.Figure:
    """Energy surface with hatched high-variance regions.

    Matches Julia: clamped energy contourf as base, diagonal hatching
    for high-variance regions, magenta boundary contour, labeled
    stationary points.

    Parameters
    ----------
    grid_x, grid_y : array-like
        2D meshgrid arrays.
    grid_energy : array-like
        2D array of energy values (shown as contourf).
    grid_variance : array-like
        2D array of variance values (hatching + boundary).
    train_points : tuple or None
        ``(xs, ys)`` of training data locations.
    stationary : dict or None
        ``{"min0": (x,y), "saddle0": (x,y), ...}`` labeled
        stationary points.
    clamp_lo, clamp_hi : float
        Energy clamping range for display.
    width, height : float
        Figure size in inches.

    Returns
    -------
    matplotlib.figure.Figure
        Energy contour with hatched high-variance overlay and legend.

    Examples
    --------
    >>> import numpy as np
    >>> x = np.linspace(-2, 2, 40)
    >>> X, Y = np.meshgrid(x, x)
    >>> E = np.sin(X) * np.cos(Y) * 100
    >>> V = np.exp(-X**2 - Y**2)
    >>> fig = plot_variance_overlay(X, Y, E, V, clamp_lo=-100, clamp_hi=50)

    ```{versionadded} 1.4.0
    ```
    """
    _setup()

    fig, ax = plt.subplots(figsize=(width, height))
    gx = np.asarray(grid_x)
    gy = np.asarray(grid_y)
    ge = np.clip(np.asarray(grid_energy), clamp_lo, clamp_hi)
    gv = np.asarray(grid_variance)

    levels = np.linspace(clamp_lo, clamp_hi, 25)
    contour_step = (clamp_hi - clamp_lo) / 10.0
    contour_levels = np.arange(clamp_lo, clamp_hi + contour_step, contour_step)

    # Energy surface as filled contour (shows basins clearly)
    cf = ax.contourf(gx, gy, ge, levels=levels, cmap="ruhi_diverging")
    ax.contour(gx, gy, ge, levels=contour_levels, colors="black", linewidths=0.3)
    fig.colorbar(cf, ax=ax, label="Energy", shrink=0.8)

    # Hatching for high-variance regions (75th percentile of positive values)
    positive_var = gv[gv > 0]
    if len(positive_var) > 0:
        high_thresh = np.quantile(positive_var, 0.75)

        # Use contourf with hatching for the high-variance region
        ax.contourf(
            gx,
            gy,
            gv,
            levels=[high_thresh, gv.max() * 1.1],
            colors="none",
            hatches=["//"],
            alpha=0.0,
        )

        # Magenta boundary contour at the threshold
        ax.contour(
            gx,
            gy,
            gv,
            levels=[high_thresh],
            colors=[RUHI_COLORS["magenta"]],
            linewidths=1.2,
        )

    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y$")

    # Training points
    if train_points is not None:
        xs, ys = train_points
        ax.scatter(
            xs,
            ys,
            c="black",
            s=20,
            marker="o",
            edgecolors="white",
            linewidths=0.5,
            zorder=30,
        )

    # Stationary points with labels matching Julia (A/B/C for minima, S1/S2 for saddles)
    if stationary is not None:
        min_labels = iter(["A", "B", "C", "D"])
        sad_labels = iter(["S1", "S2", "S3"])

        for pname, (sx, sy) in stationary.items():
            if "min" in pname:
                lbl = next(min_labels, pname)
                ax.plot(
                    sx,
                    sy,
                    marker="o",
                    color="white",
                    markersize=10,
                    markeredgecolor="black",
                    markeredgewidth=1.5,
                    zorder=31,
                )
            else:
                lbl = next(sad_labels, pname)
                ax.plot(
                    sx,
                    sy,
                    marker="x",
                    color="white",
                    markersize=12,
                    markeredgecolor="black",
                    markeredgewidth=1.5,
                    zorder=31,
                )
            ax.annotate(
                lbl,
                (sx, sy),
                textcoords="offset points",
                xytext=(6, 6),
                fontsize=12,
                fontweight="bold",
                color="white",
                path_effects=_STROKE,
                zorder=32,
            )

    # Legend
    from matplotlib.lines import Line2D

    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="black",
            markeredgecolor="white",
            markersize=5,
            label="Training",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="white",
            markeredgecolor="black",
            markersize=8,
            label="Minima",
        ),
        Line2D(
            [0],
            [0],
            marker="x",
            color="white",
            markeredgecolor="black",
            markersize=10,
            markeredgewidth=1.5,
            label="Saddles",
        ),
        Line2D(
            [0],
            [0],
            color=RUHI_COLORS["magenta"],
            linewidth=1.2,
            label=r"High $\sigma^2$ boundary",
        ),
    ]
    ax.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=4,
        fontsize=9,
    )

    fig.tight_layout()
    return fig


# ---- Utility functions for ChemGP plotting ----


def safe_plot(func):
    """Decorator for graceful error handling in plot generation.

    Catches common errors and logs helpful messages.
    """
    import functools

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except FileNotFoundError as e:
            log.error("Input file not found: %s", e.filename)
            raise
        except KeyError as e:
            log.error("Missing HDF5 group or key: %s", e)
            raise
        except Exception as e:
            log.error("Plot generation failed: %s", type(e).__name__)
            raise

    return wrapper


# MB surfaces need [-200, 50], LEPS need [-5, 5]
_CLAMP_PRESETS = {
    "mb": (-200.0, 50.0, 25.0),  # (lo, hi, contour_step)
    "leps": (-5.0, 5.0, 0.5),
}


@lru_cache(maxsize=128)
def detect_clamp(filename: str):
    """Detect energy clamping preset from filename.

    Returns
    -------
    tuple
        (clamp_lo, clamp_hi, contour_step) or (None, None, None)
    """
    stem = filename.lower()
    for prefix, (lo, hi, step) in _CLAMP_PRESETS.items():
        if prefix in stem:
            return lo, hi, step
    return None, None, None


def save_plot(fig, output, dpi=300):
    """Save a plotnine ggplot or matplotlib Figure to file.

    Parameters
    ----------
    fig
        A matplotlib Figure or plotnine ggplot object.
    output : pathlib.Path
        Output file path.
    dpi : int
        Resolution in dots per inch.
    """
    from pathlib import Path

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(fig, plt.Figure):
        fig.savefig(str(output), dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    else:
        # plotnine ggplot
        fig.save(str(output), dpi=dpi, verbose=False)
