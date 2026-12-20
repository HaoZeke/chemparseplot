"""Temperature-resolved evaluation counts for a ladder of rate calculations."""

from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


def plot_evaluation_costs(records):
    """Draw search, full attempt, cumulative, and phase-resolved median counts.

    Each record represents one attempt, with method, temperature_K, outcome,
    search, output and rate counts. Failed attempts contribute to cumulative
    work. Medians describe successful attempts. Electronic Hessian calls are
    excluded from all gradient totals.
    """
    series = defaultdict(list)
    hessians = defaultdict(list)
    boundaries = {}
    phases = ("search", "output", "rate")
    for row in records:
        values = np.array([float(row[k]) for k in phases])
        t = float(row["temperature_K"])
        if (
            not np.isfinite(t)
            or t <= 0
            or not np.isfinite(values).all()
            or (values < 0).any()
            or (values != np.floor(values)).any()
        ):
            msg = (
                "temperature must be positive and finite; "
                "counts must be nonnegative integers"
            )
            raise ValueError(msg)
        if row["outcome"] not in ("returned_rate", "refused"):
            msg = f"unknown attempt outcome {row['outcome']!r}"
            raise ValueError(msg)
        method = row["method"]
        boundary = row.get("boundary", "")
        if boundaries.setdefault(method, boundary) != boundary:
            msg = f"mixed counting boundaries for {method}"
            raise ValueError(msg)
        raw_hessians = row.get("electronic_hessians")
        if row["outcome"] == "returned_rate" and raw_hessians not in (None, ""):
            hessian_count = float(raw_hessians)
            if (
                not np.isfinite(hessian_count)
                or hessian_count < 0
                or hessian_count != np.floor(hessian_count)
            ):
                msg = "electronic_hessians must be a nonnegative integer"
                raise ValueError(msg)
            hessians[method].append(int(hessian_count))
        series[row["method"]].append((t, values, row["outcome"]))
    if not series:
        msg = "expected at least one attempt"
        raise ValueError(msg)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    search_ax, flux_ax, cumulative_ax, median_ax = axes.flat
    colors = plt.get_cmap("tab10").colors
    handles = []
    for i, (method, attempts) in enumerate(series.items()):
        attempts.sort(key=lambda item: -item[0])
        temperatures = np.array([r[0] for r in attempts])
        phases_at_t = np.stack([r[1] for r in attempts])
        success = np.array([r[2] == "returned_rate" for r in attempts])
        total = phases_at_t.sum(axis=1)
        color = colors[i % len(colors)]
        for axis, values in ((search_ax, phases_at_t[:, 0]), (flux_ax, total)):
            axis.plot(temperatures, np.where(success, values, np.nan), ".-", color=color)
            axis.scatter(
                temperatures[~success], values[~success], marker="x", color=color
            )
        cumulative_ax.plot(temperatures, total.cumsum(), ".-", color=color)
        if success.any():
            # Select an actual median-total run (two middle runs for even N).
            ordered = phases_at_t[success][np.argsort(total[success], kind="stable")]
            middle = (len(ordered) - 1) // 2
            breakdown = ordered[middle : len(ordered) // 2 + 1].mean(axis=0)
            left = 0
            for value, shade in zip(
                breakdown, ("#427493", "#dfaa56", "#95496d"), strict=True
            ):
                median_ax.barh(i, value, left=left, color=shade)
                left += value
        boundary_label = {
            "worker_request_geometry": "surface requests",
            "accepted_component_geometry": "accepted evaluations",
            "gradient_callback_request": "callback requests",
        }.get(boundaries[method], boundaries[method])
        label = f"{method}: {boundary_label}" if boundary_label else method
        handles.append(Line2D([], [], color=color, marker=".", label=label))
    for ax, title in zip(
        axes.flat,
        (
            "(a) Orbit search",
            "(b) Whole attempt",
            "(c) Work down the temperature ladder",
            "(d) Median successful attempt",
        ),
        strict=True,
    ):
        ax.set_title(title, loc="left")
    for ax in (search_ax, flux_ax, cumulative_ax):
        ax.set_xlabel("Temperature (K)")
        ax.set_ylabel("Gradient evaluations or requests")
    cumulative_ax.invert_xaxis()
    median_ax.set_yticks(
        range(len(series)),
        [
            f"{m}\n{np.median(hessians[m]):g} electronic Hessians" if hessians[m] else m
            for m in series
        ],
    )
    median_ax.invert_yaxis()
    median_ax.set_xlabel("Gradient evaluations or requests")
    median_ax.legend(
        handles=[
            Patch(color=c, label=s.title())
            for s, c in zip(phases, ("#427493", "#dfaa56", "#95496d"), strict=True)
        ],
        fontsize="small",
    )
    if any(r[2] == "refused" for attempts in series.values() for r in attempts):
        handles.append(
            Line2D(
                [], [], color="black", marker="x", linestyle="", label="Refused attempt"
            )
        )
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False)
    return fig
