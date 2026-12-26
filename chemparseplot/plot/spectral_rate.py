"""Plot the report of a spectral-instanton rate calculation.

The axes functions draw one view of a report each: the tunnelling factor, the
rate constants, the parts of the error bar and the calls of the surface.
:func:`plot_rate_figure` puts three of them into one figure in the format of a
journal.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import matplotlib as mpl
import numpy as np

from chemparseplot.parse.spectral_rate import BAR_PARTS

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.container import ErrorbarContainer
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    from chemparseplot.parse.spectral_rate import RateReport, RateRow

_INVERSE_LABEL = r"$1000\,\mathrm{K}/T$"
_TEMPERATURE_LABEL = "Temperature (K)"
_CROSSOVER_LABEL = r"$T_\mathrm{c}$"
#: Share of the total error bar below which a part is left out of a figure.
NEGLIGIBLE_SHARE = 1e-6
#: Names of the parts of the error bar in a figure.
_PART_LABELS = {
    "continuum_estimate": "continuum",
    "determinant": "determinant",
    "orbit": "orbit",
    "roundoff": "rounding",
    "symmetry": "symmetry",
    "interpolation": "interpolation",
    "products": "Hessian products",
}
#: The rate constants of a row in the order of their series, with their names
#: in a figure.
_CONSTANTS = (
    ("harmonic_tst", "harmonic TST"),
    ("plain_instanton", "plain instanton"),
    ("recommended", "recommended"),
)
#: Units of the rate constants as the report names them, in mathtext.
_UNIT_LABELS = {"cm3/s": r"\mathrm{cm}^{3}\,\mathrm{s}^{-1}", "1/s": r"\mathrm{s}^{-1}"}


def _kelvin(rows: tuple[RateRow, ...]) -> np.ndarray:
    return np.array([row.temperature.to("kelvin").magnitude for row in rows], dtype=float)


def _rated(report: RateReport) -> tuple[RateRow, ...]:
    rows = report.rated()
    if not rows:
        msg = "the report has no temperature with a rate"
        raise ValueError(msg)
    return rows


def _positive(values: list[float | None]) -> np.ndarray:
    """Values for a logarithmic axis: what is empty or not positive is left out."""
    shown = np.array(
        [np.nan if value is None else value for value in values], dtype=float
    )
    shown[~(shown > 0)] = np.nan
    return shown


def plot_ln_kappa(ax: Axes, report: RateReport, **kwargs: Any) -> ErrorbarContainer:
    r"""Plot ln κ with its error bar against inverse temperature.

    Refused temperatures are left out. A row whose bar the report leaves empty
    is drawn without one. Where the report has the crossover temperature, a
    vertical line with the label ``$T_\mathrm{c}$`` marks it. Matplotlib style
    arguments are forwarded to the points.

    ```{versionadded} 1.21.0
    ```
    """
    rows = _rated(report)
    # errorbar keeps a list as an array of objects, so it gets arrays of floats.
    ln_kappa = np.array([row.ln_kappa for row in rows], dtype=float)
    bars = np.array([row.bar or 0.0 for row in rows], dtype=float)
    options = {"marker": "o", "capsize": 2, **kwargs}
    container = ax.errorbar(1000 / _kelvin(rows), ln_kappa, yerr=bars, **options)
    if report.crossover is not None:
        ax.axvline(
            1000 / report.crossover.to("kelvin").magnitude,
            color="0.5",
            linewidth=ax.spines["left"].get_linewidth(),
            zorder=1,
            label=_CROSSOVER_LABEL,
        )
    ax.set_xlabel(_INVERSE_LABEL)
    ax.set_ylabel(r"$\ln\kappa$")
    return container


def plot_rate_constants(
    ax: Axes, report: RateReport, **kwargs: Any
) -> list[ErrorbarContainer]:
    r"""Plot the rate constants of a report against inverse temperature.

    The ordinate is the base-ten logarithm of each constant in the unit of the
    report, taken from the logarithms that the report holds, so a constant below
    the range of binary64 is drawn as well. The series are harmonic transition
    state theory, the plain instanton rate and the recommended rate, each at the
    temperatures where the report has it. An error bar is the estimated error
    that the report gives. A constant without one, as the harmonic rate, has
    none.

    ```{versionadded} 1.21.0
    ```
    """
    from chemparseplot.plot.journal import series_style  # noqa: PLC0415

    rows = tuple(row for row in report.rows if row.rate_constant is not None)
    if not rows:
        msg = "the report has no rate constants"
        raise ValueError(msg)
    unit = rows[0].rate_constant.unit
    containers = []
    for index, (name, label) in enumerate(_CONSTANTS):
        pairs = [(row, getattr(row.rate_constant, name)) for row in rows]
        pairs = [(row, constant) for row, constant in pairs if constant is not None]
        if not pairs:
            continue
        options = {
            "label": label,
            "marker": "o",
            "capsize": 2,
            **series_style(index, ax.get_facecolor()),
            **kwargs,
        }
        ln_values = np.array([constant.ln_value for _, constant in pairs], dtype=float)
        bars = np.array([constant.bar or 0.0 for _, constant in pairs], dtype=float)
        containers.append(
            ax.errorbar(
                1000 / _kelvin(tuple(row for row, _ in pairs)),
                ln_values / math.log(10),
                yerr=bars / math.log(10),
                **options,
            )
        )
    ax.set_xlabel(_INVERSE_LABEL)
    ax.set_ylabel(rf"$\log_{{10}}(k/{_UNIT_LABELS[unit]})$")
    return containers


def plot_bar_budget(
    ax: Axes, report: RateReport, *, smallest_share: float = 0.0, **kwargs: Any
) -> list[Line2D]:
    r"""Plot the parts of the error bar of ln κ against temperature.

    The ordinate is logarithmic, so the part that limits the rate at each
    temperature is the highest line. A part that is zero or absent at every
    temperature has no line, nor has one that never exceeds ``smallest_share``
    of the total bar. The last line is the total bar.

    ```{versionadded} 1.21.0
    ```
    """
    import matplotlib as mpl  # noqa: PLC0415

    from chemparseplot.plot.journal import series_style  # noqa: PLC0415

    rows = _rated(report)
    kelvin = _kelvin(rows)
    total = _positive([row.bar for row in rows])
    least = np.nan_to_num(smallest_share * total)
    lines: list[Line2D] = []
    for part in BAR_PARTS:
        shares = _positive([row.bar_parts.get(part) for row in rows])
        if not (shares > least).any():
            continue
        options = {
            "label": _PART_LABELS[part],
            "marker": "o",
            **series_style(len(lines), ax.get_facecolor()),
            **kwargs,
        }
        lines += ax.plot(kelvin, shares, **options)
    lines += ax.plot(
        kelvin,
        total,
        color=mpl.rcParams["text.color"],
        linestyle="-",
        marker="o",
        label="total",
    )
    ax.set_yscale("log")
    ax.set_xlabel(_TEMPERATURE_LABEL)
    ax.set_ylabel(r"Error bar of $\ln\kappa$")
    return lines


def plot_surface_calls(ax: Axes, report: RateReport, **kwargs: Any) -> list[Line2D]:
    """Plot the forces and the Hessian-vector products of every temperature.

    Refused temperatures are drawn too, because their calls were spent. The
    ordinate is logarithmic, and a count of zero has no point.

    ```{versionadded} 1.21.0
    ```
    """
    from chemparseplot.plot.journal import series_style  # noqa: PLC0415

    rows = report.rows
    if not rows:
        msg = "the report has no temperature"
        raise ValueError(msg)
    kelvin = _kelvin(rows)
    lines: list[Line2D] = []
    for index, (label, name) in enumerate(
        (("forces", "forces"), ("Hessian-vector products", "hvps"))
    ):
        options = {
            "label": label,
            "marker": "o",
            **series_style(index, ax.get_facecolor()),
            **kwargs,
        }
        lines += ax.plot(
            kelvin, _positive([getattr(row, name) for row in rows]), **options
        )
    ax.set_yscale("log")
    ax.set_xlabel(_TEMPERATURE_LABEL)
    ax.set_ylabel("Surface calls")
    return lines


def plot_rates(ax: Axes, report: RateReport) -> None:
    """Plot the rate constants of a report, or its tunnelling factor.

    A report with rate constants gets :func:`plot_rate_constants` with a label
    on each line. Another report gets :func:`plot_ln_kappa` with the name of the
    crossover temperature above its line.

    ```{versionadded} 1.21.0
    ```
    """
    from chemparseplot.plot.journal import label_lines, series_style  # noqa: PLC0415
    from chemparseplot.plot.palette import readable_color  # noqa: PLC0415

    if any(row.rate_constant is not None for row in report.rows):
        plot_rate_constants(ax, report)
        label_lines(ax)
        return
    plot_ln_kappa(ax, report, **series_style(0))
    for line in ax.get_lines():
        if line.get_label() == _CROSSOVER_LABEL:
            ax.annotate(
                _CROSSOVER_LABEL,
                xy=(line.get_xdata()[0], 1),
                xycoords=line.get_transform(),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                color=readable_color(line.get_color(), ax.get_facecolor()),
                fontsize=mpl.rcParams["legend.fontsize"],
            )


def plot_rate_figure(
    report: RateReport, *, journal: str = "acs", columns: str = "double"
) -> tuple[Figure, np.ndarray]:
    """Journal figure of a report: rates, error bar and calls of the surface.

    Panel (a) is :func:`plot_rates`, (b) :func:`plot_bar_budget` without the
    parts below :data:`NEGLIGIBLE_SHARE`, and (c) :func:`plot_surface_calls`.
    Panels (b) and (c) share the temperature axis, one above the other beside
    (a). In a single column all three stand one below the other. The figure has
    the exact width and the lettering of ``journal``. Save it with
    :func:`chemparseplot.plot.journal.save_figure`.

    ```{versionadded} 1.21.0
    ```
    """
    from chemparseplot.plot.journal import (  # noqa: PLC0415
        journal_figure,
        label_lines,
        label_panels,
    )

    if columns == "single":
        fig, (rates, budget, calls) = journal_figure(
            journal, columns, nrows=3, aspect=0.6
        )
    else:
        # The right column holds its own tick labels and names, so it is wider.
        fig, (rates, place) = journal_figure(
            journal, columns, ncols=2, aspect=0.9, width_ratios=(2, 3)
        )
        # Room for the labels at the ends of the lines of a panel.
        fig.get_layout_engine().set(wspace=0.05)
        grid = place.get_subplotspec().subgridspec(2, 1)
        place.remove()
        budget, calls = grid.subplots(sharex=True)
    plot_rates(rates, report)
    plot_bar_budget(budget, report, smallest_share=NEGLIGIBLE_SHARE)
    for line in plot_surface_calls(calls, report):
        # A name in two lines leaves the panel more of the width.
        line.set_label(line.get_label().replace(" ", "\n"))
    if columns != "single":
        budget.set_xlabel("")
    for ax in (budget, calls):
        # Whole markers at the ends of a small panel.
        ax.margins(x=0.1, y=0.12)
    fig.align_ylabels((budget, calls))
    label_lines(budget)
    label_lines(calls)
    label_panels(fig)
    return fig, np.array([rates, budget, calls])
