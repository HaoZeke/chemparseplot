# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT
"""Publication figures for Riemannian descriptor-space PES exploration.

Every function consumes generic :class:`pandas.DataFrame` tables or
:class:`chemparseplot.parse.descriptor.BandRecord` objects loaded natively via
``readcon`` / ``readcon-db``, applies :mod:`chemparseplot.plot.journal` and the
WCAG-verified :mod:`chemparseplot.plot.palette` Ruhi scheme, and returns a
:class:`matplotlib.figure.Figure`. Colour is never the sole encoding: series
always pair hue with distinct markers, line styles, or direct labels.

```{versionadded} 1.17.0
```
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

from chemparseplot._geometry import path_distance
from chemparseplot._numerics import blue_norm2, blue_norm2_rows, dot2
from chemparseplot.parse.descriptor import BandRecord, load_band_record
from chemparseplot.plot.benchmark import _plain_log_ticks, _sparse_log_ticks
from chemparseplot.plot.journal import (
    JournalPreset,
    apply_style,
    cm,
    direct_labels,
    journal_figure,
    label_hline,
    label_panels,
    series_style,
)
from chemparseplot.plot.neb import (
    compute_projection_basis,
    landscape_colorbar,
    mark_saddle_point,
    plot_landscape_surface,
    plot_neb_profile,
    plot_structure_strip,
    project_to_sd,
)
from chemparseplot.plot.palette import (
    RUHI_COLORS,
    WCAG_GRAPHICS_CONTRAST,
    readable_color,
)
from chemparseplot.plot.reaction import align_reaction, changed_bonds, plot_bonding_atlas
from chemparseplot.plot.surrogate import rmsd_gradients
from chemparseplot.plot.theme import get_theme

if TYPE_CHECKING:
    import pandas as pd

__all__ = [
    "DESCRIPTOR_PALETTE",
    "plot_band_ablation",
    "plot_descriptor_scaling",
    "plot_dual_reaction_landscape",
    "plot_mep_profile_grid",
    "plot_method_ladder",
    "plot_multisaddle_discovery",
    "plot_paired_neb_costs",
    "plot_performance_profiles",
    "plot_pullback_conditioning",
    "plot_reaction_bonding_atlas",
    "plot_relaxation_comparison",
    "plot_sparse_jacobian_scaling",
    "plot_spectral_kernel_bench",
]

# Canonical WCAG-checked Ruhi roles shared across all descriptor-space figures.
DESCRIPTOR_PALETTE: dict[str, str] = {
    "teal": RUHI_COLORS["teal"],
    "sky": RUHI_COLORS["sky"],
    "magenta": RUHI_COLORS["magenta"],
    "coral": readable_color(RUHI_COLORS["coral"], ratio=WCAG_GRAPHICS_CONTRAST),
    "ochre": readable_color(RUHI_COLORS["sunshine"], ratio=WCAG_GRAPHICS_CONTRAST),
    "neutral": "#5B6570",
}


def _apply_theme_and_journal(journal: str | JournalPreset, theme: str) -> None:
    apply_style(journal, theme=get_theme(theme))


# ---------------------------------------------------------------------------
# 1. O(N) descriptor scaling & analytic Jacobian overhead
# ---------------------------------------------------------------------------


def plot_descriptor_scaling(
    df: pd.DataFrame,
    *,
    geometry: str = "fcc_pbc",
    journal: str | JournalPreset = "natcompsci",
    theme: str = "ruhi",
) -> Figure:
    """Plot O(N) wall-time scaling and analytic Jacobian-to-evaluation ratio."""
    _apply_theme_and_journal(journal, theme)
    sub = df[df["geometry"] == geometry] if "geometry" in df.columns else df
    fig, (ax1, ax2) = journal_figure(journal, "double", nrows=1, ncols=2, height=cm(7.2))
    n_values = (
        sub["n_atoms"].to_numpy(dtype=float)
        if len(sub) and "n_atoms" in sub.columns
        else np.asarray([], dtype=float)
    )
    n_values = n_values[np.isfinite(n_values) & (n_values > 0)]
    if n_values.size == 0:
        for axis in (ax1, ax2):
            axis.text(0.5, 0.5, "No scaling data", transform=axis.transAxes, ha="center")
        label_panels([ax1, ax2])
        return fig

    pretty = {
        ("soap", "n4_l4_rc4.5"): "SOAP (n4, l4)",
        ("soap", "n6_l6_rc4.5"): "SOAP (n6, l6)",
        ("ace", "n3_l3_rc4.5"): "ACE (n3, l3)",
        ("steinhardt", "q4q6_rc3.2"): "Steinhardt (q4, q6)",
    }

    for idx, ((desc, var), grp) in enumerate(sub.groupby(["descriptor", "variant"])):
        ordered = grp.sort_values("n_atoms")
        st = series_style(idx)
        label = pretty.get((desc, var), f"{desc} ({var})")
        x = ordered["n_atoms"].to_numpy(dtype=float)
        y_jac = ordered["jac_ms"].to_numpy(dtype=float)
        y_ratio = ordered["jac_over_eval"].to_numpy(dtype=float)
        jac_ok = np.isfinite(x) & np.isfinite(y_jac) & (x > 0) & (y_jac > 0)
        ratio_ok = np.isfinite(x) & np.isfinite(y_ratio) & (x > 0)
        if jac_ok.any():
            ax1.loglog(x[jac_ok], y_jac[jac_ok], label=label, **st)
        if ratio_ok.any():
            ax2.semilogx(x[ratio_ok], y_ratio[ratio_ok], label=label, **st)

    n_max = float(n_values.max())
    x_hi = max(n_max * 3.1, 12.6)
    n_ref = np.array([16.0, n_max])
    slope_ref = 1.0 * (n_ref / 16.0)
    ax1.loglog(n_ref, slope_ref, color=DESCRIPTOR_PALETTE["neutral"], ls=":", lw=0.9)
    ax1.annotate(
        r"$\mathcal{O}(N)$",
        xy=(np.sqrt(16.0 * n_max), 1.0 * (np.sqrt(16.0 * n_max) / 16.0)),
        xytext=(0, -10),
        textcoords="offset points",
        ha="center",
        color=DESCRIPTOR_PALETTE["neutral"],
    )
    ax1.set_xlabel("Number of atoms $N$ (periodic supercell)")
    ax1.set_ylabel("Analytic Jacobian wall time (ms)")
    ax1.set_xlim(12, x_hi)
    _plain_log_ticks(ax1.xaxis, 12, x_hi)
    jac_values = sub["jac_ms"].to_numpy(dtype=float)
    jac_values = jac_values[np.isfinite(jac_values) & (jac_values > 0)]
    jac_hi = float(jac_values.max()) * 2.5 if jac_values.size else 1.0
    _plain_log_ticks(ax1.yaxis, 0.2, max(jac_hi, 0.21))
    direct_labels(ax1)

    hline = ax2.axhline(2.0, color=DESCRIPTOR_PALETTE["neutral"], ls="--", lw=0.8)
    label_hline(ax2, hline, r"$2\times$ bound")
    ax2.set_xlabel("Number of atoms $N$ (periodic supercell)")
    ax2.set_ylabel(r"Jacobian / value time ratio ($t_J / t_Z$)")
    ax2.set_xlim(12, x_hi)
    ratio_values = sub["jac_over_eval"].to_numpy(dtype=float)
    ratio_values = ratio_values[np.isfinite(ratio_values)]
    ratio_hi = float(ratio_values.max()) * 1.15 if ratio_values.size else 2.6
    ax2.set_ylim(0.7, max(2.6, ratio_hi))
    _plain_log_ticks(ax2.xaxis, 12, x_hi)
    direct_labels(ax2)

    label_panels([ax1, ax2])
    return fig


# ---------------------------------------------------------------------------
# 2. Scale-normalized Tikhonov pullback conditioning
# ---------------------------------------------------------------------------


def plot_pullback_conditioning(
    df: pd.DataFrame,
    *,
    journal: str | JournalPreset = "natcompsci",
    theme: str = "ruhi",
) -> Figure:
    """Compare raw vs scale-normalized pullback Tikhonov residuals across charts."""
    _apply_theme_and_journal(journal, theme)
    fig, (ax1, ax2) = journal_figure(journal, "double", nrows=1, ncols=2, height=cm(7.0))

    color_map = {
        "soap": DESCRIPTOR_PALETTE["teal"],
        "ace": DESCRIPTOR_PALETTE["sky"],
        "morse_pair": DESCRIPTOR_PALETTE["coral"],
        "inv_dist": DESCRIPTOR_PALETTE["magenta"],
    }
    marker_map = {"soap": "o", "ace": "s", "morse_pair": "^", "inv_dist": "D"}
    pretty = {
        "soap": "SOAP",
        "ace": "ACE",
        "morse_pair": "MorsePair",
        "inv_dist": "InvDist",
    }

    for ax, mode, title in [
        (ax1, "raw", "Raw pullback ($G = J_Z^\\top J_Z + \\lambda I$)"),
        (
            ax2,
            "normalized",
            "Scale-normalized ($\\lambda_{\\mathrm{eff}} = \\lambda\\|J_Z\\|_F^2/k$)",
        ),
    ]:
        sub = df[
            df["mode"].isin(
                [mode, "scale_normalized"] if mode == "normalized" else [mode]
            )
        ]
        for desc, grp in sub.groupby("descriptor"):
            agg = (
                grp.groupby("lambda", as_index=False)["rel_res"]
                .median()
                .sort_values("lambda")
            )
            lam = agg["lambda"].to_numpy(dtype=float)
            res = agg["rel_res"].to_numpy(dtype=float)
            keep = np.isfinite(lam) & np.isfinite(res) & (lam > 0) & (res > 0)
            agg = agg.loc[keep]
            if agg.empty:
                continue
            col = color_map.get(desc, DESCRIPTOR_PALETTE["neutral"])
            mk = marker_map.get(desc, "o")
            ax.loglog(
                agg["lambda"],
                agg["rel_res"],
                color=col,
                marker=mk,
                ls="-" if mode == "normalized" else "--",
                label=pretty.get(desc, desc),
            )
        ax.set_title(title)
        ax.set_xlabel(r"Dimensionless damping $\lambda$")
        ax.set_ylabel(r"Relative residual $\|J_Z \Delta x - \Delta Z\| / \|\Delta Z\|$")
        ax.set_ylim(1e-7, 1.5)
        ax.grid(True, which="major", alpha=0.22, lw=0.4)

    ax2.legend(frameon=False, loc="lower right")
    label_panels([ax1, ax2])
    return fig


# ---------------------------------------------------------------------------
# 3. Paired NEB force-call & failure-visible horizontal comparison
# ---------------------------------------------------------------------------


def plot_paired_neb_costs(
    df: pd.DataFrame,
    *,
    systems: Sequence[tuple[str, str]] | None = None,
    methods: Sequence[tuple[str, str, str, str]] | None = None,
    journal: str | JournalPreset = "natcompsci",
    theme: str = "ruhi",
    title: str | None = None,
) -> Figure:
    """Horizontal log-scale paired NEB cost chart keeping non-converged runs visible."""
    _apply_theme_and_journal(journal, theme)

    if systems is None:
        systems = [(s, s) for s in df["system"].drop_duplicates().tolist()]

    if methods is None:
        methods = [
            ("cartesian_cineb", "Cartesian CI-NEB", DESCRIPTOR_PALETTE["magenta"], "s"),
            ("soap", "Riemannian SOAP", DESCRIPTOR_PALETTE["teal"], "o"),
            ("ace", "Riemannian ACE", DESCRIPTOR_PALETTE["sky"], "^"),
            ("morse_pair", "Riemannian MorsePair", DESCRIPTOR_PALETTE["coral"], "D"),
        ]

    n_sys = len(systems)
    n_m = len(methods)
    fig, ax = journal_figure(
        journal, "double", nrows=1, ncols=1, height=cm(max(5.8, 1.25 * n_sys + 2.2))
    )

    y_positions = np.arange(n_sys, dtype=float)
    offsets = np.linspace(-0.28, 0.28, max(n_m, 1))
    all_calls: list[float] = []

    for m_idx, (m_key, m_label, color, marker) in enumerate(methods):
        for s_idx, (s_key, _) in enumerate(systems):
            sub = df[df["system"] == s_key]
            if m_key == "cartesian_cineb":
                row = sub[sub["method"] == "cartesian_cineb"]
            else:
                row = sub[
                    (sub["method"] != "cartesian_cineb") & (sub["descriptor"] == m_key)
                ]
            if row.empty:
                continue
            r = row.sort_values("force_calls").iloc[0]
            calls = float(r["force_calls"])
            if not np.isfinite(calls) or calls <= 0.0:
                continue
            conv = bool(r["converged"])
            all_calls.append(calls)
            y = y_positions[s_idx] + offsets[m_idx]
            ax.hlines(
                y,
                1.0,
                calls,
                color=color,
                lw=1.2 if conv else 0.9,
                ls="-" if conv else ":",
            )
            if conv:
                ax.scatter(
                    [calls],
                    [y],
                    color=color,
                    marker=marker,
                    s=34,
                    zorder=5,
                    label=m_label if s_idx == 0 else None,
                )
            else:
                ax.scatter(
                    [calls],
                    [y],
                    color=color,
                    marker="x",
                    s=40,
                    linewidths=1.4,
                    zorder=6,
                    label=m_label if s_idx == 0 else None,
                )
            ax.annotate(
                f"{round(calls)}" + ("" if conv else " (NC)"),
                xy=(calls, y),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=6.2,
                color=color,
            )

    ax.set_xscale("log")
    lo = max(10.0, min(all_calls) * 0.7) if all_calls else 10.0
    hi = max(all_calls) * 1.9 if all_calls else 2000.0
    if not (np.isfinite(lo) and np.isfinite(hi) and hi > lo > 0.0):
        lo, hi = 10.0, 2000.0
    ax.set_xlim(lo, hi)
    _sparse_log_ticks(ax.xaxis, lo, hi)
    ax.set_yticks(y_positions)
    ax.set_yticklabels([lbl for _, lbl in systems])
    ax.invert_yaxis()
    ax.set_xlabel("Force evaluations (open $\\times$ = non-converged at budget cap)")
    if title:
        ax.set_title(title)
    ax.grid(True, axis="x", alpha=0.22, lw=0.4)

    handles = [
        Line2D([0], [0], color=c, marker=mk, lw=1.3, ms=5.0, label=lbl)
        for _, lbl, c, mk in methods
    ]
    ax.legend(
        handles=handles,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.15),
        ncol=min(4, n_m),
    )
    return fig


# ---------------------------------------------------------------------------
# 4. Multi-panel force-informed Hermite NEB profile grid (native readcon-db)
# ---------------------------------------------------------------------------


def _force_along_path(band: BandRecord) -> np.ndarray:
    """Force along the path per unit of ``band.arc_length`` at every image.

    The direction at an image is the chord between its neighbours, and at an
    end the chord to its only neighbour. An image without forces, or whose
    neighbours coincide, gives NaN.
    """
    n = len(band.positions)
    along = np.full(n, np.nan)
    path = np.asarray(band.positions, dtype=float).reshape(n, -1)
    forces = np.asarray(band.forces, dtype=float).reshape(path.shape)
    for i in range(n):
        chord = path[min(i + 1, n - 1)] - path[max(i - 1, 0)]
        length = blue_norm2(chord)
        if length > 0:
            along[i] = dot2(forces[i], chord / length)
    # ``arc_length`` is a fraction of the path, the forces are per angstrom.
    span = band.arc_length[-1] - band.arc_length[0]
    return along * (path_distance(path)[-1] / span) if span > 0 else along


def plot_mep_profile_grid(
    panels: Sequence[Mapping[str, Any]],
    *,
    journal: str | JournalPreset = "natcompsci",
    theme: str = "ruhi",
) -> Figure:
    """Plot force-informed Hermite NEB profiles from ``readcon-db`` or ``.con``.

    The slope of a curve at an image is minus the measured force along the
    chord between its neighbours. A band with a missing force is interpolated
    through its energies alone.
    """
    _apply_theme_and_journal(journal, theme)
    if len(panels) == 0:
        fig, ax0 = journal_figure(journal, "double", nrows=1, ncols=1, height=cm(5.6))
        ax0.text(0.5, 0.5, "No profiles", transform=ax0.transAxes, ha="center")
        ax0.set_axis_off()
        return fig
    n_p = len(panels)
    ncols = min(3, max(1, n_p))
    nrows = int(np.ceil(n_p / ncols))
    fig, axes = journal_figure(
        journal, "double", nrows=nrows, ncols=ncols, height=cm(5.6 * nrows)
    )
    axes_list = list(np.atleast_1d(axes).ravel())

    for ax, spec in zip(axes_list, panels, strict=False):
        band: BandRecord = (
            spec["band"]
            if isinstance(spec.get("band"), BandRecord)
            else load_band_record(spec["source"], key=spec.get("key"))
        )
        if len(band.energies) == 0:
            ax.text(0.5, 0.5, "Empty band", transform=ax.transAxes, ha="center")
            ax.set_axis_off()
            continue
        plot_neb_profile(
            band.arc_length,
            band.energies,
            _force_along_path(band),
            ax=ax,
            journal=journal,
            color=spec.get("color", DESCRIPTOR_PALETTE["teal"]),
            label=None,
            xlabel="Normalized reaction progress $s$",
            ylabel=r"$\Delta E$ (eV)",
        )
        # Tag primary line for a unified figure legend without duplicate end labels
        if ax.get_lines():
            ax.get_lines()[0].set_label(spec.get("label", "Riemannian SOAP CI-NEB"))
        if "ref_source" in spec:
            ref = load_band_record(spec["ref_source"], key=spec.get("ref_key"))
            ax.plot(
                ref.arc_length,
                ref.energies,
                color=DESCRIPTOR_PALETTE["magenta"],
                ls="--",
                marker="s",
                ms=3.5,
                lw=1.1,
                label=spec.get("ref_label", "Cartesian CI-NEB"),
            )
        y_lo, y_hi = ax.get_ylim()
        ax.set_ylim(y_lo, y_hi + 0.16 * max(y_hi - y_lo, 0.5))
        ax.set_title(spec.get("title", band.name))
        ax.set_xlabel("Normalized reaction progress $s$")
        ax.set_ylabel(r"$\Delta E$ (eV)")

    for ax in axes_list[n_p:]:
        ax.set_visible(False)
    handles, labels = axes_list[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles, labels, frameon=False, loc="outside upper center", ncol=len(handles)
        )
    label_panels(axes_list[:n_p])
    return fig


# ---------------------------------------------------------------------------
# 5. Vector reaction bonding atlas (native readcon-db / .con)
# ---------------------------------------------------------------------------


def _pauling_bond_orders(
    symbols: Sequence[str], positions: np.ndarray
) -> dict[tuple[int, int], float]:
    """One-based Pauling bond-order mapping matching ``chemparseplot.plot.reaction``."""
    from ase.data import atomic_numbers, covalent_radii

    n = len(symbols)
    bo: dict[tuple[int, int], float] = {}
    for i in range(n):
        ri = covalent_radii[atomic_numbers[symbols[i]]]
        for j in range(i + 1, n):
            rj = covalent_radii[atomic_numbers[symbols[j]]]
            d = float(blue_norm2(positions[i] - positions[j]))
            r0 = ri + rj
            if d < r0 + 1.35:
                val = float(np.exp(-(d - r0) / 0.30))
                if val >= 0.08:
                    bo[(i + 1, j + 1)] = min(val, 3.0)
    return bo


def _band_frame_to_atoms(rec: BandRecord, idx: int) -> Any:
    """Construct a clean non-periodic ASE Atoms object from a BandRecord frame."""
    from ase import Atoms

    return Atoms(symbols=list(rec.symbols), positions=rec.positions[idx])


def plot_reaction_bonding_atlas(
    bands: Sequence[Mapping[str, Any]],
    *,
    journal: str | JournalPreset = "natcompsci",
    theme: str = "ruhi",
) -> Figure:
    """Draw a vector molecular bonding atlas from ``readcon-db`` or ``.con`` bands."""
    _apply_theme_and_journal(journal, theme)
    cases = []
    for spec in bands:
        rec = (
            spec["band"]
            if isinstance(spec.get("band"), BandRecord)
            else load_band_record(spec["source"], key=spec.get("key"))
        )
        i_r, i_p = 0, len(rec.energies) - 1
        i_ts = int(np.nanargmax(rec.energies))
        atoms_list = [_band_frame_to_atoms(rec, idx) for idx in (i_r, i_ts, i_p)]
        aligned = align_reaction(atoms_list, reference=1, weights="mass")
        orders = spec.get("bond_orders") or [
            _pauling_bond_orders(rec.symbols, a.get_positions()) for a in aligned
        ]
        changed = changed_bonds(aligned[0], aligned[-1], limit=3)
        stage_labels = spec.get(
            "stage_labels", ("Reactant", "Transition state", "Product")
        )
        energies = [
            float(rec.energies[i_r]),
            float(rec.energies[i_ts]),
            float(rec.energies[i_p]),
        ]
        states = []
        for s_lbl, atoms, bo, en in zip(
            stage_labels, aligned, orders, energies, strict=True
        ):
            pos = atoms.get_positions()
            bond_notes = []
            for a1, a2 in changed:
                d_val = float(blue_norm2(pos[a1 - 1] - pos[a2 - 1]))
                key = (min(a1, a2), max(a1, a2))
                bond_notes.append(
                    {
                        "pair": key,
                        "label": f"{rec.symbols[a1 - 1]}{a1}-{rec.symbols[a2 - 1]}{a2}",
                        "distance_A": d_val,
                        "wbo": bo.get(key),
                    }
                )
            states.append(
                {
                    "title": s_lbl,
                    "subtitle": f"{en:+.2f} eV",
                    "symbols": list(rec.symbols),
                    "positions": pos,
                    "bond_orders": bo,
                    "bonds": bond_notes,
                }
            )
        cases.append({"title": spec.get("title", rec.name), "states": states})

    return plot_bonding_atlas(
        cases,
        width=cm(18.3),
        cmap="ruhi_bond_order",
        highlight_column=-1,
    )


# ---------------------------------------------------------------------------
# 6. Dolan-More performance profiles & acceptance curves
# ---------------------------------------------------------------------------


def plot_performance_profiles(
    df: pd.DataFrame,
    *,
    method_styles: Mapping[str, tuple[str, str, str, str]] | None = None,
    journal: str | JournalPreset = "natcompsci",
    theme: str = "ruhi",
) -> Figure:
    """Plot Dolan-More performance profiles and convergence-acceptance curves."""
    _apply_theme_and_journal(journal, theme)
    fig, (ax1, ax2) = journal_figure(journal, "double", nrows=1, ncols=2, height=cm(7.4))

    default_styles = {
        "cartesian_cineb": ("Cartesian CI-NEB", DESCRIPTOR_PALETTE["magenta"], "s", "--"),
        "cartesian_ocineb": ("Cartesian OCI-NEB", DESCRIPTOR_PALETTE["coral"], "v", "-."),
        "descriptor_cineb_soap": (
            "Riemannian SOAP CI-NEB",
            DESCRIPTOR_PALETTE["teal"],
            "o",
            "-",
        ),
        "riemannian_soap_cineb": (
            "Riemannian SOAP CI-NEB",
            DESCRIPTOR_PALETTE["teal"],
            "o",
            "-",
        ),
        "descriptor_cineb_ace": (
            "Riemannian ACE CI-NEB",
            DESCRIPTOR_PALETTE["ochre"],
            "D",
            ":",
        ),
        "descriptor_cineb_morse_pair": (
            "Riemannian MorsePair CI-NEB",
            DESCRIPTOR_PALETTE["neutral"],
            "P",
            "-.",
        ),
        "riemannian_soap_ocineb": (
            "Riemannian SOAP OCI-NEB",
            DESCRIPTOR_PALETTE["sky"],
            "^",
            "-",
        ),
        "riemannian_ace_ocineb": (
            "Riemannian ACE OCI-NEB",
            DESCRIPTOR_PALETTE["ochre"],
            "D",
            "-",
        ),
        "gpridge": ("GPRidge v1.1.1 (SOAP)", DESCRIPTOR_PALETTE["ochre"], "D", "-"),
    }
    styles = dict(method_styles or default_styles)

    work = df.copy()
    if "problem" not in work.columns:
        init_col = (
            work["init_kind"].astype(str) if "init_kind" in work.columns else "default"
        )
        work["problem"] = work["system"].astype(str) + "|" + init_col
    if "method_key" not in work.columns:

        def _mk(row: pd.Series) -> str:
            m = str(row.get("method", ""))
            d = str(row.get("descriptor", "none"))
            if m == "descriptor_cineb" and d and d != "none":
                return f"descriptor_cineb_{d}"
            return m

        work["method_key"] = work.apply(_mk, axis=1)
    if "calls_or_inf" not in work.columns:
        import pandas as pd

        conv = work["converged"].astype(str).str.lower().isin({"true", "1", "yes"})
        work["calls_or_inf"] = np.where(
            conv, pd.to_numeric(work["force_calls"], errors="coerce"), np.inf
        )
    # Keep canonical methods present in styles when unfiltered
    keep = [c for c in work["method_key"].unique() if c in styles]
    if keep:
        work = work[work["method_key"].isin(keep)]

    # Panel a: Dolan-More performance profile on converged force calls
    piv = work.pivot_table(
        index="problem", columns="method_key", values="calls_or_inf", aggfunc="min"
    )
    best = piv.min(axis=1).to_numpy(dtype=float)
    tau_grid = np.geomspace(1.0, 20.0, 240)
    for col in piv.columns:
        lbl, color, mk, ls = styles.get(
            col, (col, DESCRIPTOR_PALETTE["neutral"], "o", "-")
        )
        col_vals = piv[col].to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            r_vals = np.where(
                np.isfinite(col_vals) & np.isfinite(best),
                col_vals / np.maximum(best, 1.0),
                np.inf,
            )
        frac = [float(np.mean(r_vals <= t)) for t in tau_grid]
        ax1.semilogx(tau_grid, frac, color=color, ls=ls, lw=1.6, label=lbl)
        # Mark every 40th point with marker for non-color readability
        ax1.scatter(
            tau_grid[::48],
            [frac[i] for i in range(0, len(frac), 48)],
            color=color,
            marker=mk,
            s=22,
        )

    ax1.set_xlabel(r"Performance ratio $\tau$ (calls / best method)")
    ax1.set_ylabel(r"Fraction of reactions solved $\rho(\tau)$")
    ax1.set_ylim(-0.03, 1.06)
    _plain_log_ticks(ax1.xaxis, 1.0, 20.0)
    ax1.grid(True, alpha=0.22, lw=0.4)

    # Panel b: Empirical CDF of absolute force calls
    call_grid = np.geomspace(20.0, 2000.0, 240)
    for col in piv.columns:
        lbl, color, mk, ls = styles.get(
            col, (col, DESCRIPTOR_PALETTE["neutral"], "o", "-")
        )
        vals = piv[col].to_numpy(dtype=float)
        frac = [float(np.mean(vals <= c)) for c in call_grid]
        ax2.semilogx(call_grid, frac, color=color, ls=ls, lw=1.6, label=lbl)
        ax2.scatter(
            call_grid[::48],
            [frac[i] for i in range(0, len(frac), 48)],
            color=color,
            marker=mk,
            s=22,
        )

    ax2.set_xlabel("Force-evaluation budget $B$")
    ax2.set_ylabel("Certified index-1 saddle fraction")
    ax2.set_ylim(-0.03, 1.06)
    _plain_log_ticks(ax2.xaxis, 20.0, 2000.0)
    ax2.grid(True, alpha=0.22, lw=0.4)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="outside upper center", ncol=3)
    label_panels([ax1, ax2])
    return fig


# ---------------------------------------------------------------------------
# 7. Authentic MethodsX 2026 Grad-Matern (s, d) reaction-valley landscapes
# ---------------------------------------------------------------------------


def plot_dual_reaction_landscape(
    panels: Sequence[Mapping[str, Any]],
    *,
    journal: str | JournalPreset = "natcompsci",
    theme: str = "ruhi",
) -> Figure:
    """Render MethodsX 2026 gradient-Matern (s, d) landscapes + Paton structure strips.

    Reads every band natively from ``readcon-db`` or ``.con`` via
    :func:`chemparseplot.parse.descriptor.load_band_record`.
    """
    _apply_theme_and_journal(journal, theme)
    plot_theme = get_theme(theme)
    n_p = len(panels)
    fig = plt.figure(figsize=(cm(18.3), cm(11.6)))
    gs = GridSpec(
        2,
        n_p,
        height_ratios=[3.6, 1.35],
        hspace=0.34,
        wspace=0.44,
        top=0.88,
        bottom=0.05,
        left=0.08,
        right=0.91,
        figure=fig,
    )

    surf_axes = []
    for col_idx, spec in enumerate(panels):
        ax_s = fig.add_subplot(gs[0, col_idx])
        ax_strip = fig.add_subplot(gs[1, col_idx])
        surf_axes.append(ax_s)

        soap_band = load_band_record(spec["source"], key=spec["soap_key"])
        cart_band = load_band_record(spec["source"], key=spec["cart_key"])
        oci_band = (
            load_band_record(spec["source"], key=spec["oci_key"])
            if spec.get("oci_key")
            else None
        )

        r_pos, p_pos = soap_band.positions[0], soap_band.positions[-1]
        n_at = r_pos.shape[0]
        root_n = float(np.sqrt(n_at))
        r_flat, p_flat = r_pos.ravel(), p_pos.ravel()

        def _band_rmsd(
            band: BandRecord,
            reactant: np.ndarray = r_flat,
            product: np.ndarray = p_flat,
            scale: float = root_n,
        ) -> tuple[np.ndarray, np.ndarray]:
            pos_f = band.positions.reshape(len(band.positions), -1)
            along_r = blue_norm2_rows(pos_f - reactant[None, :]) / scale
            along_p = blue_norm2_rows(pos_f - product[None, :]) / scale
            return along_r, along_p

        soap_r, soap_p = _band_rmsd(soap_band)
        basis = compute_projection_basis(soap_r, soap_p)

        # Combine converged band frames for authentic MethodsX 2026 grad-Matern GP fit
        r_list, p_list, gr_list, gp_list, e_list = [], [], [], [], []
        for band in [soap_band, cart_band, *([oci_band] if oci_band else [])]:
            br, bp = _band_rmsd(band)
            pos_f = band.positions.reshape(len(band.positions), -1)
            grd_f = -band.forces.reshape(len(band.forces), -1)
            gr_v, gp_v = rmsd_gradients(pos_f, grd_f, r_flat, p_flat)
            r_list.append(br)
            p_list.append(bp)
            gr_list.append(np.asarray(gr_v, dtype=float))
            gp_list.append(np.asarray(gp_v, dtype=float))
            e_list.append(band.energies)

        all_r = np.concatenate(r_list)
        all_p = np.concatenate(p_list)
        all_gr = np.concatenate(gr_list)
        all_gp = np.concatenate(gp_list)
        all_e = np.concatenate(e_list)

        plot_landscape_surface(
            ax_s,
            all_r,
            all_p,
            all_gr,
            all_gp,
            all_e,
            method="grad_matern",
            cmap=plot_theme.cmap_landscape,
            show_pts=False,
            project_path=True,
            basis=basis,
            variance_label=lambda x: f"v={x:.2g}",
        )
        for txt in list(ax_s.texts):
            txt.set_fontsize(5.5)
            txt.set_alpha(0.85)
        ax_s.set_box_aspect(None)
        ax_s.set_aspect("auto")

        # Overlay Cartesian, SOAP, and OCI-NEB bands in rotated (s, d) valley frame
        for band, col, mk, ls, lbl in [
            (cart_band, DESCRIPTOR_PALETTE["magenta"], "s", "--", "Cartesian CI-NEB"),
            (soap_band, DESCRIPTOR_PALETTE["teal"], "o", "-", "Riemannian SOAP CI-NEB"),
            *(
                [
                    (
                        oci_band,
                        DESCRIPTOR_PALETTE["sky"],
                        "^",
                        ":",
                        "Riemannian SOAP OCI-NEB",
                    )
                ]
                if oci_band is not None
                else []
            ),
        ]:
            br, bp = _band_rmsd(band)
            bs, bd = project_to_sd(br, bp, basis)
            ax_s.plot(
                bs,
                bd,
                color=col,
                linestyle=ls,
                marker=mk,
                ms=4.0,
                lw=1.5,
                label=lbl,
                zorder=5,
            )
            i_ts = int(np.nanargmax(band.energies))
            if band is soap_band:
                mark_saddle_point(
                    ax_s, float(bs[i_ts]), float(bd[i_ts]), font_size=6.5, annotate=False
                )

        landscape_colorbar(ax_s, r"$\Delta E$ (eV)")
        ax_s.set_title(spec.get("title", soap_band.name))
        ax_s.set_xlabel(r"Reaction progress $s$ ($\mathrm{\AA}$)")
        ax_s.set_ylabel(r"Orthogonal deviation $d$ ($\mathrm{\AA}$)")

        # Paton-style structure strip (R, TS, P)
        i_ts = int(np.nanargmax(soap_band.energies))
        key_atoms = [
            _band_frame_to_atoms(soap_band, k)
            for k in (0, i_ts, len(soap_band.frames) - 1)
        ]
        key_labels = [
            f"R\n({soap_band.energies[0]:+.2f} eV)",
            f"TS\n({soap_band.energies[i_ts]:+.2f} eV)",
            f"P\n({soap_band.energies[-1]:+.2f} eV)",
        ]
        plot_structure_strip(
            ax_strip,
            key_atoms,
            labels=key_labels,
            zoom=0.26,
            col_spacing=2.1,
            xyzrender_config="paton",
        )
        for txt in ax_strip.texts:
            txt.set_fontsize(6.6)
            txt.set_fontweight("normal")

    handles, labels = surf_axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            frameon=False,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.99),
            ncol=len(handles),
            markerscale=0.55,
        )
    label_panels(surf_axes)
    return fig


# ---------------------------------------------------------------------------
# 8. Modular descriptor tangent x spring x DNEB ablation matrix
# ---------------------------------------------------------------------------


def plot_band_ablation(
    df: pd.DataFrame,
    *,
    journal: str | JournalPreset = "natcompsci",
    theme: str = "ruhi",
) -> Figure:
    """Plot modular band tangent x spring x DNEB convergence and call matrix."""
    _apply_theme_and_journal(journal, theme)
    fig, (ax1, ax2) = journal_figure(journal, "double", nrows=1, ncols=2, height=cm(7.4))

    order = [
        ("improved_dneb", "Improved + DNEB"),
        ("improved_ew_high", "Improved + EW-High"),
        ("improved_ew_low", "Improved + EW-Low"),
        ("improved_uniform", "Improved + Uniform"),
        ("simple_ew_high", "Simple + EW-High"),
        ("spline_ew_high", "Spline + EW-High"),
    ]
    present = [(k, lbl) for k, lbl in order if k in set(df["variant"])]
    if not present:
        present = [(k, k) for k in df["variant"].drop_duplicates()]

    # Panel a: convergence rate + median force calls
    y = np.arange(len(present))
    rates = []
    med_calls = []
    for k, _ in present:
        sub = df[df["variant"] == k]
        rates.append(100.0 * float(sub["converged"].mean()))
        conv_sub = sub[sub["converged"]]
        med_calls.append(
            float(conv_sub["force_calls"].median()) if not conv_sub.empty else np.nan
        )

    bar_colors = [
        DESCRIPTOR_PALETTE["teal"]
        if r >= 99.9
        else (DESCRIPTOR_PALETTE["sky"] if r >= 80.0 else DESCRIPTOR_PALETTE["magenta"])
        for r in rates
    ]
    bars = ax1.barh(y, rates, color=bar_colors, height=0.62, edgecolor="black", lw=0.5)
    ax1.set_yticks(y)
    ax1.set_yticklabels([lbl for _, lbl in present])
    ax1.invert_yaxis()
    ax1.set_xlim(0, 122)
    ax1.set_xlabel("Certified index-1 saddle convergence (%)")
    ax1.set_title("Modular band convergence (48 runs)")
    for bar, r, mc in zip(bars, rates, med_calls, strict=True):
        variant = present[round(bar.get_y() + 0.31)][0]
        sub_n = df[df["variant"] == variant]["converged"].sum()
        tot_n = (df["variant"] == variant).sum()
        if np.isfinite(mc):
            txt = f"{sub_n}/{tot_n} (med. {round(mc)})"
        else:
            txt = f"{sub_n}/{tot_n}"
        ax1.text(
            r + 2.0, bar.get_y() + bar.get_height() / 2.0, txt, va="center", fontsize=6.4
        )

    # Panel b: heatmap of force calls by system x variant
    sys_keys = list(df["system"].drop_duplicates())
    mat = np.full((len(present), len(sys_keys)), np.nan)
    conv_mat = np.zeros((len(present), len(sys_keys)), dtype=bool)
    for i, (vk, _) in enumerate(present):
        for j, sk in enumerate(sys_keys):
            sub = df[(df["variant"] == vk) & (df["system"] == sk)]
            if not sub.empty:
                mat[i, j] = float(sub["force_calls"].iloc[0])
                conv_mat[i, j] = bool(sub["converged"].iloc[0])

    im = ax2.imshow(np.log10(np.maximum(mat, 1.0)), cmap="ruhi_seq_r", aspect="auto")
    ax2.set_xticks(np.arange(len(sys_keys)))
    ax2.set_xticklabels(
        [s.replace("uma_", "UMA ").replace("metatomic_", "PET ") for s in sys_keys],
        rotation=30,
        ha="right",
        fontsize=6.2,
    )
    ax2.set_yticks(y)
    ax2.set_yticklabels(["" for _ in present])
    ax2.set_title("Force calls per reaction (NC = cap hit)")
    for i in range(len(present)):
        for j in range(len(sys_keys)):
            if np.isfinite(mat[i, j]):
                val = f"{round(mat[i, j])}" + ("" if conv_mat[i, j] else "*")
                ax2.text(
                    j,
                    i,
                    val,
                    ha="center",
                    va="center",
                    fontsize=5.8,
                    color="white" if mat[i, j] > 450 else "black",
                    fontweight="bold" if conv_mat[i, j] else "normal",
                )
    cb = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cb.set_label(r"$\log_{10}(\mathrm{force\ calls})$")

    label_panels([ax1, ax2])
    return fig


# ---------------------------------------------------------------------------
# 9. Four-tier OCI-NEB / GPRidge cost ladder + sparse Jacobian scaling
# ---------------------------------------------------------------------------


def plot_sparse_jacobian_scaling(
    sparse_df: pd.DataFrame,
    *,
    journal: str | JournalPreset = "natcompsci",
    theme: str = "ruhi",
) -> Figure:
    """Plot active-region sparse SOAP Jacobian speedup & entry reduction."""
    _apply_theme_and_journal(journal, theme)
    fig, (ax1, ax2) = journal_figure(journal, "double", nrows=1, ncols=2, height=cm(6.8))
    group_col = "active_frac" if "active_frac" in sparse_df.columns else "n_moving"
    for idx, (gval, grp) in enumerate(sparse_df.groupby(group_col)):
        ordered = grp.sort_values("n_atoms")
        st = series_style(idx)
        lbl = (
            f"Active {100.0 * float(gval):.1f}%"
            if group_col == "active_frac"
            else f"$N_{{\\mathrm{{mov}}}}={int(gval)}$"
        )
        ax1.semilogx(ordered["n_atoms"], ordered["speedup"], label=lbl, **st)
        ax2.semilogx(
            ordered["n_atoms"],
            100.0 * (1.0 - ordered["sparsity_ratio"]),
            label=lbl,
            **st,
        )
    ax1.axhline(1.0, color=DESCRIPTOR_PALETTE["neutral"], ls=":", lw=0.8)
    ax1.set_xlabel("Total atoms $N$")
    ax1.set_ylabel("Sparse / dense Jacobian speedup")
    _plain_log_ticks(ax1.xaxis, 12, 260)
    ax2.set_xlabel("Total atoms $N$")
    ax2.set_ylabel("Jacobian entries eliminated (%)")
    ax2.set_ylim(0, 90)
    _plain_log_ticks(ax2.xaxis, 12, 260)
    ax1.legend(frameon=False, fontsize=6.4, loc="lower left")
    ax1.grid(True, alpha=0.22, lw=0.4)
    ax2.grid(True, alpha=0.22, lw=0.4)
    label_panels([ax1, ax2])
    return fig


def plot_method_ladder(
    neb_df: pd.DataFrame,
    ocineb_df: pd.DataFrame,
    gpridge_df: pd.DataFrame,
    sparse_df: pd.DataFrame,
    gpridge_desc_df: pd.DataFrame | None = None,
    *,
    journal: str | JournalPreset = "natcompsci",
    theme: str = "ruhi",
) -> Figure:
    """Plot the search-cost ladder, paired GPRidge SOAP calls, and sparse scaling."""
    _apply_theme_and_journal(journal, theme)
    has_desc = gpridge_desc_df is not None and not gpridge_desc_df.empty
    ncols = 3 if has_desc else 2
    fig, axes = journal_figure(
        journal, "double", nrows=1, ncols=ncols, height=cm(7.0 if has_desc else 7.4)
    )
    axes_list = list(np.atleast_1d(axes).ravel())
    ax1 = axes_list[0]

    focal = [
        ("01_hcn", "HCN"),
        ("03_h2co", r"H$_2$CO"),
        ("14_vinyl_alcohol", "Vinyl alc."),
        ("19_hnccs", "HNCCS"),
        ("09_parentdielsalder", "Diels-Alder"),
        ("17_claisen", "Claisen"),
    ]
    if has_desc:
        # Prefer Matern-5/2 SOAP arm if present and converged, else SE SOAP residual arm
        arms_avail = set(gpridge_desc_df["arm"].astype(str))
        soap_arm = (
            "rgdesc_soap_matern52"
            if "rgdesc_soap_matern52" in arms_avail
            else "rgdesc_soap_resid"
        )
        soap_lbl = (
            "GPRidge + rgdesc SOAP (M5/2)"
            if soap_arm == "rgdesc_soap_matern52"
            else "GPRidge + rgdesc SOAP"
        )
        tiers = [
            ("Cartesian CI-NEB", DESCRIPTOR_PALETTE["magenta"], "s"),
            ("Riem. SOAP CI-NEB", DESCRIPTOR_PALETTE["teal"], "o"),
            ("Riem. SOAP OCI-NEB", DESCRIPTOR_PALETTE["sky"], "^"),
            ("GPRidge (pair)", DESCRIPTOR_PALETTE["ochre"], "D"),
            (soap_lbl, DESCRIPTOR_PALETTE["coral"], "P"),
        ]
        width = 0.16
        offset_center = 2.0
    else:
        soap_arm = ""
        tiers = [
            ("Cartesian CI-NEB", DESCRIPTOR_PALETTE["magenta"], "s"),
            ("Riemannian SOAP CI-NEB", DESCRIPTOR_PALETTE["teal"], "o"),
            ("Riemannian SOAP OCI-NEB", DESCRIPTOR_PALETTE["sky"], "^"),
            ("GPRidge (pair)", DESCRIPTOR_PALETTE["ochre"], "D"),
        ]
        width = 0.19
        offset_center = 1.5

    x = np.arange(len(focal))
    for t_idx, (t_lbl, color, mk) in enumerate(tiers):
        vals = []
        for fkey, _ in focal:
            sys_uma = f"uma_{fkey}"
            if t_idx == 0:
                sub = neb_df[
                    (neb_df["system"] == sys_uma)
                    & (neb_df["method"] == "cartesian_cineb")
                ]
                v = float(sub["force_calls"].iloc[0]) if not sub.empty else np.nan
            elif t_idx == 1:
                sub = neb_df[
                    (neb_df["system"] == sys_uma) & (neb_df["descriptor"] == "soap")
                ]
                v = float(sub["force_calls"].iloc[0]) if not sub.empty else np.nan
            elif t_idx == 2:
                sub = ocineb_df[
                    (ocineb_df["system"] == sys_uma)
                    & (ocineb_df["method"] == "riemannian_soap_ocineb")
                ]
                v = float(sub["force_calls"].iloc[0]) if not sub.empty else np.nan
            elif t_idx == 3:
                if has_desc:
                    sub = gpridge_desc_df[
                        (gpridge_desc_df["label"] == fkey)
                        & (gpridge_desc_df["arm"] == "vanilla_pair")
                        & (gpridge_desc_df["converged"].astype(str).str.lower() == "true")
                    ]
                    if not sub.empty:
                        v = float(sub["oracle_calls"].iloc[0])
                    else:
                        sub_ref = gpridge_df[gpridge_df["label"] == fkey]
                        v = (
                            float(sub_ref["search_calls_median"].iloc[0])
                            if not sub_ref.empty
                            else np.nan
                        )
                else:
                    sub = gpridge_df[gpridge_df["label"] == fkey]
                    v = (
                        float(sub["search_calls_median"].iloc[0])
                        if not sub.empty
                        else np.nan
                    )
            else:
                sub = gpridge_desc_df[
                    (gpridge_desc_df["label"] == fkey)
                    & (gpridge_desc_df["arm"] == soap_arm)
                    & (gpridge_desc_df["converged"].astype(str).str.lower() == "true")
                ]
                v = float(sub["oracle_calls"].iloc[0]) if not sub.empty else np.nan
            vals.append(v)
        xpos = x + (t_idx - offset_center) * width
        ax1.bar(
            xpos,
            vals,
            width=width * 0.9,
            color=color,
            edgecolor="black",
            lw=0.4,
            label=t_lbl,
        )
        ax1.scatter(
            xpos, vals, color=color, edgecolors="white", marker=mk, s=13, zorder=4
        )

    ax1.set_yscale("log")
    ax1.set_ylim(10.0, 9500.0 if has_desc else 2600.0)
    _plain_log_ticks(ax1.yaxis, 10.0, 5000.0 if has_desc else 2600.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in focal], rotation=22, ha="right", fontsize=5.8)
    ax1.set_ylabel("Force evaluations (UMA-S-1.1)")
    ax1.set_title("Five-tier cost ladder" if has_desc else "Four-tier cost ladder")
    ax1.legend(
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="none",
        fontsize=4.7 if has_desc else 6.0,
        loc="upper center" if has_desc else "upper left",
        ncol=2,
        columnspacing=0.6,
        handlelength=1.2,
    )
    ax1.grid(True, axis="y", alpha=0.22, lw=0.4)

    if has_desc:
        ax_pair = axes_list[1]
        v_df = gpridge_desc_df[gpridge_desc_df["arm"] == "vanilla_pair"].set_index(
            "label"
        )
        s_df = gpridge_desc_df[gpridge_desc_df["arm"] == soap_arm].set_index("label")
        common = [lbl for lbl in v_df.index if lbl in s_df.index]
        vx, sy, lbls = [], [], []
        for lbl in common:
            v_ok = str(v_df.loc[lbl, "converged"]).lower() == "true"
            s_ok = str(s_df.loc[lbl, "converged"]).lower() == "true"
            if v_ok and s_ok:
                vx.append(float(v_df.loc[lbl, "oracle_calls"]))
                sy.append(float(s_df.loc[lbl, "oracle_calls"]))
                lbls.append(lbl)
        lo = max(8.0, min(vx + sy) * 0.8) if vx else 10.0
        hi = max(vx + sy) * 1.25 if vx else 120.0
        ax_pair.plot(
            [lo, hi], [lo, hi], color=DESCRIPTOR_PALETTE["neutral"], ls="--", lw=0.8
        )
        ax_pair.fill_between(
            [lo, hi], [lo, lo], [lo, hi], color=DESCRIPTOR_PALETTE["teal"], alpha=0.07
        )
        for xv, yv, lbl in zip(vx, sy, lbls, strict=True):
            if yv < xv:
                col, mk = DESCRIPTOR_PALETTE["teal"], "o"
            elif yv == xv:
                col, mk = DESCRIPTOR_PALETTE["neutral"], "s"
            else:
                col, mk = DESCRIPTOR_PALETTE["magenta"], "^"
            ax_pair.scatter(
                [xv],
                [yv],
                color=col,
                marker=mk,
                s=26,
                edgecolors="black",
                linewidths=0.35,
                zorder=4,
            )
            if abs(yv - xv) >= 4 or lbl in (
                "03_h2co",
                "05_cyclopropyl",
                "09_parentdielsalder",
                "17_claisen",
                "18_silylene_insertion",
                "23_hcn_h2",
            ):
                short = (
                    lbl.split("_", 1)[1]
                    .replace("parentdielsalder", "Diels-Alder")
                    .replace("ethane_h2_abstraction", "Ethane H2")
                    .replace("silylene_insertion", "Silylene")
                    .replace("cyclopropyl", "Cycloprop.")
                    .replace("h2co", "H2CO")
                    .replace("hcn_h2", "HCN+H2")
                    .replace("claisen", "Claisen")
                    .replace("hf_abstraction", "HF abst.")
                    .replace("h2cnh", "H2CNH")
                )
                if lbl == "03_h2co":
                    dx, dy, ha = -3, -9, "right"
                elif lbl == "12_ethane_h2_abstraction":
                    dx, dy, ha = -4, 4, "right"
                elif lbl == "23_hcn_h2":
                    dx, dy, ha = 5, -3, "left"
                elif lbl == "05_cyclopropyl":
                    dx, dy, ha = -2, -10, "center"
                elif yv < xv:
                    dx, dy, ha = 4, -6, "left"
                else:
                    dx, dy, ha = -4, 4, "right"
                ax_pair.annotate(
                    short,
                    xy=(xv, yv),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    fontsize=4.8,
                    ha=ha,
                    color=col,
                )
        ax_pair.set_xscale("log")
        ax_pair.set_yscale("log")
        ax_pair.set_xlim(lo, hi)
        ax_pair.set_ylim(lo, hi)
        _plain_log_ticks(ax_pair.xaxis, lo, hi)
        _plain_log_ticks(ax_pair.yaxis, lo, hi)
        ax_pair.set_xlabel("Vanilla GPRidge pair calls")
        ax_pair.set_ylabel(
            "GPRidge + SOAP (M5/2) calls"
            if soap_arm == "rgdesc_soap_matern52"
            else "GPRidge + rgdesc SOAP calls"
        )
        ax_pair.set_title(f"Paired Baker-24 ({len(vx)} conv.)")
        sum_v = round(sum(vx))
        sum_s = round(sum(sy))
        pct = 100.0 * (sum_s - sum_v) / max(sum_v, 1)
        ax_pair.text(
            0.04,
            0.94,
            (
                f"Total: {sum_s} vs {sum_v} ({pct:+.1f}%)\n"
                "Hard ($\\geq$30): "
                f"{round(sum(b for a, b in zip(vx, sy, strict=True) if a >= 30))} vs "
                f"{round(sum(a for a in vx if a >= 30))}"
            ),
            transform=ax_pair.transAxes,
            va="top",
            fontsize=4.9,
            bbox={
                "boxstyle": "round,pad=0.22",
                "fc": "white",
                "ec": DESCRIPTOR_PALETTE["neutral"],
                "lw": 0.5,
                "alpha": 0.92,
            },
        )
        ax_pair.grid(True, alpha=0.22, lw=0.4)
        ax2 = axes_list[2]
    else:
        ax2 = axes_list[1]

    # Final panel: sparse SOAP active-region Jacobian entry reduction
    group_col = "active_frac" if "active_frac" in sparse_df.columns else "n_moving"
    for idx, (gval, grp) in enumerate(sparse_df.groupby(group_col)):
        ordered = grp.sort_values("n_atoms")
        st = series_style(idx)
        lbl = (
            f"Active {100.0 * float(gval):.1f}%"
            if group_col == "active_frac"
            else f"$N_{{\\mathrm{{mov}}}}={int(gval)}$"
        )
        ax2.semilogx(
            ordered["n_atoms"],
            100.0 * (1.0 - ordered["sparsity_ratio"]),
            label=lbl,
            **st,
        )
    ax2.set_xlabel("Total atoms $N$ (periodic supercell)")
    ax2.set_ylabel("Jacobian entries eliminated (%)")
    ax2.set_ylim(0, 92)
    _plain_log_ticks(ax2.xaxis, 12, 260)
    ax2.set_title("Active-region Jacobian sparsity")
    ax2.legend(frameon=False, fontsize=5.6 if has_desc else 6.4, loc="upper left")
    ax2.grid(True, alpha=0.22, lw=0.4)

    label_panels(axes_list)
    return fig


# ---------------------------------------------------------------------------
# 10. Euclidean vs Riemannian local minimization (rgmin)
# ---------------------------------------------------------------------------


def plot_relaxation_comparison(
    rgmin_df: pd.DataFrame,
    *,
    journal: str | JournalPreset = "natcompsci",
    theme: str = "ruhi",
) -> Figure:
    """Compare Euclidean, Lindh, naive SOAP, and retracted manifold L-BFGS."""
    _apply_theme_and_journal(journal, theme)
    fig, (ax1, ax2) = journal_figure(journal, "double", nrows=1, ncols=2, height=cm(7.2))

    solver_specs = [
        ("lbfgs_euclidean", "Euclidean L-BFGS", DESCRIPTOR_PALETTE["magenta"], "s"),
        ("lbfgs_lindh", "Lindh-precon. L-BFGS", DESCRIPTOR_PALETTE["ochre"], "D"),
        (
            "rlbfgs_rigid",
            "Rigid-quotient RLBFGS",
            DESCRIPTOR_PALETTE["neutral"],
            "v",
        ),
        (
            "lbfgs_soap_precon",
            "SOAP-precon. L-BFGS",
            DESCRIPTOR_PALETTE["sky"],
            "^",
        ),
        (
            "lbfgs_morse_precon",
            "Morse-precon. L-BFGS",
            DESCRIPTOR_PALETTE["ochre"],
            "p",
        ),
        (
            "rlbfgs_soap_manifold",
            "Riemannian SOAP L-BFGS",
            DESCRIPTOR_PALETTE["teal"],
            "o",
        ),
        (
            "rlbfgs_morse_manifold",
            "Riemannian Morse L-BFGS",
            DESCRIPTOR_PALETTE["coral"],
            "D",
        ),
        (
            "rcg_soap_manifold",
            "Riemannian SOAP CG",
            DESCRIPTOR_PALETTE["sky"],
            "^",
        ),
    ]
    present = [s for s in solver_specs if s[0] in set(rgmin_df["solver"])]

    # Panel a: convergence counts + median evals
    y = np.arange(len(present))
    counts = []
    totals = []
    meds = []
    for key, _, _, _ in present:
        sub = rgmin_df[rgmin_df["solver"] == key]
        counts.append(int(sub["converged"].sum()))
        totals.append(len(sub))
        csub = sub[sub["converged"]]
        meds.append(float(csub["evals"].median()) if not csub.empty else np.nan)

    ax1.barh(
        y,
        [100.0 * c / max(t, 1) for c, t in zip(counts, totals, strict=True)],
        color=[c for _, _, c, _ in present],
        height=0.62,
        edgecolor="black",
        lw=0.45,
    )
    ax1.set_yticks(y)
    ax1.set_yticklabels([lbl for _, lbl, _, _ in present], fontsize=6.2)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 140)
    ax1.set_xlabel("Relaxation convergence rate (%)")
    ax1.set_title("Local minimization robustness (12 tasks)")
    for yi, c, t, m in zip(y, counts, totals, meds, strict=True):
        pct = 100.0 * c / max(t, 1)
        if np.isfinite(m):
            m_str = f"{m:.1f}" if abs(m - round(m)) > 1e-6 else f"{round(m)}"
            label = f"{c}/{t} (med. {m_str})"
        else:
            label = f"{c}/{t}"
        ax1.text(pct + 2.0, yi, label, va="center", fontsize=6.0)

    # Panel b: paired force evaluations, Euclidean against Riemannian L-BFGS.
    eucl = rgmin_df[rgmin_df["solver"] == "lbfgs_euclidean"].set_index(
        ["backend", "system"]
    )
    series_cfg = [
        (
            "rlbfgs_soap_manifold",
            "Riemannian SOAP",
            DESCRIPTOR_PALETTE["teal"],
            "o",
        ),
    ]
    if "rlbfgs_morse_manifold" in set(rgmin_df["solver"]):
        series_cfg.insert(
            0,
            (
                "rlbfgs_morse_manifold",
                "Riemannian Morse",
                DESCRIPTOR_PALETTE["coral"],
                "D",
            ),
        )

    all_vals: list[float] = []
    plotted_series = []
    for skey, slabel, scolor, smarker in series_cfg:
        riem = rgmin_df[rgmin_df["solver"] == skey].set_index(["backend", "system"])
        common = eucl.index.intersection(riem.index)
        e_vals = [float(eucl.loc[idx, "evals"]) for idx in common]
        r_vals = [float(riem.loc[idx, "evals"]) for idx in common]
        both_conv = [
            bool(eucl.loc[idx, "converged"]) and bool(riem.loc[idx, "converged"])
            for idx in common
        ]
        all_vals.extend(e_vals + r_vals)
        plotted_series.append(
            (skey, slabel, scolor, smarker, common, e_vals, r_vals, both_conv)
        )

    lo = max(4.0, min(all_vals) * 0.7) if all_vals else 5.0
    hi = max(all_vals) * 1.4 if all_vals else 100.0
    ax2.loglog([lo, hi], [lo, hi], color=DESCRIPTOR_PALETTE["neutral"], ls="--", lw=0.8)
    ax2.fill_between(
        [lo, hi], [lo, lo], [lo, hi], color=DESCRIPTOR_PALETTE["teal"], alpha=0.06
    )
    for (
        skey,
        slabel,
        scolor,
        smarker,
        common,
        e_vals,
        r_vals,
        both_conv,
    ) in plotted_series:
        first_ok = True
        for ev, rv, ok, idx in zip(e_vals, r_vals, both_conv, common, strict=True):
            lbl = slabel if (ok and first_ok) else None
            if ok:
                first_ok = False
            ax2.scatter(
                [ev],
                [rv],
                color=scolor if ok else DESCRIPTOR_PALETTE["magenta"],
                marker=smarker if ok else "x",
                s=30,
                edgecolors="black" if ok else None,
                linewidths=0.35 if ok else 0.8,
                label=lbl,
                zorder=5 if skey == "rlbfgs_morse_manifold" else 4,
            )
            if (
                not ok
                or (skey == "rlbfgs_morse_manifold" and rv <= ev * 0.65)
                or (len(plotted_series) == 1 and rv < ev * 0.75)
            ):
                short_sys = (
                    str(idx[1]).split("_", 1)[-1].replace("parentdielsalder", "DA")
                )
                ax2.annotate(
                    f"{idx[0][:3]}:{short_sys}",
                    xy=(ev, rv),
                    xytext=(4, -6 if rv < ev else 4),
                    textcoords="offset points",
                    fontsize=5.2,
                    color=DESCRIPTOR_PALETTE["magenta"] if not ok else scolor,
                )
    ax2.set_xlim(lo, hi)
    ax2.set_ylim(lo, hi)
    _plain_log_ticks(ax2.xaxis, lo, hi)
    _plain_log_ticks(ax2.yaxis, lo, hi)
    ax2.set_xlabel("Euclidean L-BFGS evaluations")
    ax2.set_ylabel(
        "Riemannian L-BFGS evaluations"
        if len(plotted_series) > 1
        else "Riemannian SOAP L-BFGS evaluations"
    )
    ax2.set_title("Paired evaluation cost")
    if len(plotted_series) > 1:
        ax2.legend(frameon=False, fontsize=5.6, loc="upper left")
    ax2.grid(True, alpha=0.22, lw=0.4)

    label_panels([ax1, ax2])
    return fig


# ---------------------------------------------------------------------------
# 11. Multi-saddle aKMC / Lanczos discovery & Sylvester Morse-index check
# ---------------------------------------------------------------------------


def plot_multisaddle_discovery(
    ms_df: pd.DataFrame,
    sylv_df: pd.DataFrame,
    *,
    journal: str | JournalPreset = "natcompsci",
    theme: str = "ruhi",
) -> Figure:
    """Plot LJ7 multi-saddle Lanczos discovery + Sylvester Morse-index conditioning."""
    _apply_theme_and_journal(journal, theme)
    fig, (ax1, ax2) = journal_figure(journal, "double", nrows=1, ncols=2, height=cm(7.2))

    policies = [
        (
            "cartesian_random",
            "Cartesian random (eOn)",
            DESCRIPTOR_PALETTE["magenta"],
            "s",
            "--",
        ),
        (
            "riemannian_g_inv",
            r"Riemannian $G_\lambda^{-1}$-shaped",
            DESCRIPTOR_PALETTE["sky"],
            "^",
            "-.",
        ),
        (
            "riemannian_deflated",
            r"Riemannian $G_\lambda^{-1}$ + SOAP deflation",
            DESCRIPTOR_PALETTE["teal"],
            "o",
            "-",
        ),
    ]
    for pkey, plbl, color, mk, ls in policies:
        sub = ms_df[ms_df["policy"] == pkey].sort_values("launch_idx")
        if sub.empty:
            continue
        ax1.step(
            sub["cum_force_calls"] / 1000.0,
            sub["cum_unique_mechanisms"],
            where="post",
            color=color,
            ls=ls,
            lw=1.7,
            label=f"{plbl} ({int(sub['is_index1'].sum())}/{len(sub)} idx-1)",
        )
        # Mark launches where a new mechanism was found
        new_m = sub[sub["is_new_mechanism"]]
        ax1.scatter(
            new_m["cum_force_calls"] / 1000.0,
            new_m["cum_unique_mechanisms"],
            color=color,
            marker=mk,
            s=36,
            zorder=5,
        )

    ax1.set_xlabel(r"Cumulative force evaluations ($\times 10^3$)")
    ax1.set_ylabel("Unique certified index-1 saddles")
    ax1.set_title(r"$\mathrm{LJ}_7$ ($D_{5h}$) multi-saddle discovery")
    ax1.set_ylim(-0.2, 5.7)
    ax1.set_yticks(range(0, 6))
    ax1.legend(frameon=False, fontsize=6.2, loc="lower right")
    ax1.grid(True, alpha=0.22, lw=0.4)

    # Panel b: Sylvester Hessian conditioning ratio on UMA saddles
    sylv = sylv_df.copy()
    y = np.arange(len(sylv))
    pretty_sys = {
        "uma_03_h2co": r"H$_2$CO (4 at.)",
        "uma_14_vinyl_alcohol": "Vinyl alc. (7 at.)",
        "uma_17_claisen": "Claisen (14 at.)",
        "uma_09_parentdielsalder": "Diels-Alder (16 at.)",
    }
    ax2.barh(
        y - 0.17,
        sylv["kappa_pos_eucl"],
        height=0.32,
        color=DESCRIPTOR_PALETTE["magenta"],
        edgecolor="black",
        lw=0.45,
        label=r"Euclidean $\kappa_+(H_E)$",
    )
    ax2.barh(
        y + 0.17,
        sylv["kappa_pos_riem"],
        height=0.32,
        color=DESCRIPTOR_PALETTE["teal"],
        edgecolor="black",
        lw=0.45,
        label=r"Riemannian $\kappa_+(G_\lambda^{-1/2} H_E G_\lambda^{-1/2})$",
    )
    ax2.set_xscale("log")
    ax2.set_yticks(y)
    ax2.set_yticklabels([pretty_sys.get(s, s) for s in sylv["system"]])
    ax2.invert_yaxis()
    ax2.set_xlabel(r"Positive Hessian condition number $\kappa_+$")
    ax2.set_title("Sylvester index invariance (4/4 exact)")
    for yi, row in enumerate(sylv.itertuples()):
        hi = max(float(row.kappa_pos_eucl), float(row.kappa_pos_riem))
        ax2.text(
            hi * 1.15,
            yi,
            f"{row.cond_ratio:.2f}x",
            va="center",
            fontsize=6.5,
            fontweight="bold" if row.cond_ratio > 1.0 else "normal",
            color=DESCRIPTOR_PALETTE["teal"]
            if row.cond_ratio > 1.0
            else DESCRIPTOR_PALETTE["neutral"],
        )
    ax2.set_xlim(
        10.0, max(sylv["kappa_pos_eucl"].max(), sylv["kappa_pos_riem"].max()) * 4.5
    )
    ax2.set_ylim(len(sylv) - 0.35, -1.15)
    _plain_log_ticks(ax2.xaxis, 10.0, 5000.0)
    ax2.legend(frameon=False, fontsize=5.6, loc="upper right")
    ax2.grid(True, axis="x", alpha=0.22, lw=0.4)

    label_panels([ax1, ax2])
    return fig


# ---------------------------------------------------------------------------
# 12. SpectralMaternPullbackKernel + rgsafemath::dd64 conditioning + RFF
# ---------------------------------------------------------------------------


def plot_spectral_kernel_bench(
    bench_df: pd.DataFrame,
    rff_df: pd.DataFrame,
    safemath_df: pd.DataFrame | None = None,
    *,
    journal: str | JournalPreset = "natcompsci",
    theme: str = "ruhi",
) -> Figure:
    """Plot Bochner-Matern LOO error, dd64 conditioning, and RFF error."""
    _apply_theme_and_journal(journal, theme)
    ncols = 3 if safemath_df is not None else 2
    fig, axes = journal_figure(journal, "double", nrows=1, ncols=ncols, height=cm(7.0))
    axes_list = list(np.atleast_1d(axes).ravel())

    # Panel a: LOO Energy MAE on Claisen & Diels-Alder
    ax_loo = axes_list[0]
    order = [
        ("cart_matern52", "Cartesian Matérn-5/2", DESCRIPTOR_PALETTE["neutral"]),
        ("se_pullback_raw", "SE Pullback (unreg.)", DESCRIPTOR_PALETTE["magenta"]),
        ("matern52_pullback_raw", "Matérn-5/2 (unreg.)", DESCRIPTOR_PALETTE["coral"]),
        (
            "matern52_spectral",
            r"Spectral Matérn-5/2 $+\sigma_\perp^2$",
            DESCRIPTOR_PALETTE["teal"],
        ),
        (
            "matern72_spectral",
            r"Spectral Matérn-7/2 $+\sigma_\perp^2$",
            DESCRIPTOR_PALETTE["sky"],
        ),
    ]
    y = np.arange(len(order))
    cl = bench_df[bench_df["system"] == "uma_17_claisen"].set_index("variant")
    da = bench_df[bench_df["system"] == "uma_09_parentdielsalder"].set_index("variant")
    cl_e = [float(cl.loc[k, "loo_e_mae_meV"]) for k, _, _ in order]
    da_e = [float(da.loc[k, "loo_e_mae_meV"]) for k, _, _ in order]

    ax_loo.barh(
        y - 0.17,
        cl_e,
        height=0.32,
        color=[c for _, _, c in order],
        edgecolor="black",
        lw=0.45,
        label="Claisen (14 at.)",
    )
    ax_loo.barh(
        y + 0.17,
        da_e,
        height=0.32,
        color=[c for _, _, c in order],
        alpha=0.48,
        edgecolor="black",
        lw=0.45,
        hatch="///",
        label="Diels-Alder (16 at.)",
    )
    ax_loo.set_yticks(y)
    ax_loo.set_yticklabels([lbl for _, lbl, _ in order], fontsize=6.1)
    ax_loo.invert_yaxis()
    ax_loo.set_xlabel("LOO energy MAE (meV)")
    ax_loo.set_title("Joint $[E;G]$ accuracy")
    for yi, ve in enumerate(cl_e):
        ax_loo.text(ve + 1.5, yi - 0.17, f"{ve:.1f}", va="center", fontsize=5.8)
    ax_loo.set_xlim(0, max(cl_e + da_e) * 1.24)
    ax_loo.legend(frameon=False, fontsize=5.8, loc="center right")
    ax_loo.grid(True, axis="x", alpha=0.22, lw=0.4)

    # Panel b, when safemath_df is present: fp64 vs dd64 residual against jitter.
    if safemath_df is not None:
        ax_sm = axes_list[1]
        sub_c = safemath_df[
            (safemath_df["reaction"] == "Claisen") & (safemath_df["jitter"] > 0.0)
        ]
        se_row = cl.loc["se_pullback_raw"] if "se_pullback_raw" in cl.index else None
        if se_row is not None and "rank_eff" in cl.columns and "total_dim" in cl.columns:
            se_lbl = f"SE (rank {int(se_row['rank_eff'])}/{int(se_row['total_dim'])})"
        else:
            se_lbl = "SE (singular)"
        for k_key, lbl, color, mk in [
            ("SE_pullback", se_lbl, DESCRIPTOR_PALETTE["magenta"], "s"),
            (
                "Spectral_Matern52",
                r"Spectral M5/2 $+\sigma_\perp^2$",
                DESCRIPTOR_PALETTE["teal"],
                "o",
            ),
        ]:
            g = sub_c[sub_c["kernel"] == k_key].sort_values("jitter")
            ok64 = g[g["f64_chol_ok"] == 1]
            okdd = g[g["dd64_chol_ok"] == 1]
            ax_sm.loglog(
                ok64["jitter"],
                ok64["f64_rel_res"],
                color=color,
                ls="--",
                marker=mk,
                ms=3.5,
                lw=1.2,
                label=f"fp64: {lbl}",
            )
            ax_sm.loglog(
                okdd["jitter"],
                okdd["dd64_rel_res"],
                color=color,
                ls="-",
                marker=mk,
                ms=3.5,
                lw=1.5,
                label=f"dd64: {lbl}",
            )

        ax_sm.invert_xaxis()
        ax_sm.set_xlabel(r"Diagonal jitter $\eta$ (decreasing $\rightarrow$)")
        ax_sm.set_ylabel(r"Relative residual $\|K_\eta \alpha - y\| / \|y\|$")
        ax_sm.set_title("fp64 vs rgsafemath::dd64")
        pos_dd = sub_c["dd64_rel_res"].dropna()
        pos_dd = pos_dd[pos_dd > 0.0]
        ymin = (
            10.0 ** (np.floor(np.log10(float(pos_dd.min()))) - 1.5)
            if not pos_dd.empty
            else 1e-32
        )
        ax_sm.set_ylim(ymin, 1e4)
        zero_spec = safemath_df[
            (safemath_df["reaction"] == "Claisen")
            & (safemath_df["kernel"] == "Spectral_Matern52")
            & (safemath_df["jitter"] == 0.0)
            & (safemath_df["dd64_chol_ok"] == 1)
        ]
        if not zero_spec.empty:
            zval = float(zero_spec.iloc[0]["dd64_rel_res"])
            zexp = int(np.floor(np.log10(zval)))
            zmant = zval / (10.0**zexp)
            zero_txt = rf"Spectral $\sigma_\perp^2>0$: ${zmant:.1f}\times 10^{{{zexp}}}$"
        else:
            zero_txt = r"Spectral $\sigma_\perp^2>0$: full rank"
        ax_sm.text(
            0.03,
            0.33,
            r"$\eta=0$: SE singular even in dd64" + "\n" + zero_txt,
            transform=ax_sm.transAxes,
            fontsize=4.9,
            va="center",
            color=DESCRIPTOR_PALETTE["teal"],
            bbox={
                "boxstyle": "round,pad=0.20",
                "fc": "white",
                "ec": DESCRIPTOR_PALETTE["teal"],
                "lw": 0.6,
                "alpha": 0.96,
            },
        )
        ax_sm.legend(
            frameon=True,
            facecolor="white",
            framealpha=0.92,
            edgecolor="none",
            fontsize=4.8,
            loc="upper left",
        )
        ax_sm.grid(True, alpha=0.22, lw=0.4)
        ax_rff = axes_list[2]
    else:
        ax_rff = axes_list[1]

    # Panel c: Bochner Student-t RFF O(M^-1/2) convergence
    for k_key, lbl, color, mk in [
        ("matern52", r"Student-$t$ RFF ($\nu=5/2$)", DESCRIPTOR_PALETTE["teal"], "o"),
        ("matern72", r"Student-$t$ RFF ($\nu=7/2$)", DESCRIPTOR_PALETTE["sky"], "^"),
    ]:
        g = rff_df[rff_df["smoothness"] == k_key].sort_values("n_features")
        if g.empty:
            continue
        ax_rff.loglog(
            g["n_features"],
            g["rel_frob_err_mean"],
            color=color,
            marker=mk,
            lw=1.5,
            ms=4.2,
            label=lbl,
        )
        ax_rff.fill_between(
            g["n_features"],
            np.maximum(g["rel_frob_err_mean"] - g["rel_frob_err_std"], 1e-4),
            g["rel_frob_err_mean"] + g["rel_frob_err_std"],
            color=color,
            alpha=0.16,
        )
    m_ref = np.array([64.0, 2048.0])
    ax_rff.loglog(
        m_ref,
        0.85 * np.sqrt(64.0 / m_ref),
        color=DESCRIPTOR_PALETTE["neutral"],
        ls=":",
        lw=1.0,
        label=r"$\mathcal{O}(M^{-1/2})$",
    )
    ax_rff.set_xlabel("Bochner random features $M$")
    ax_rff.set_ylabel(r"$\|\Psi\Psi^\top - K_{EG}\|_F / \|K_{EG}\|_F$")
    ax_rff.set_title("Bochner RFF convergence")
    _plain_log_ticks(ax_rff.xaxis, 50.0, 2500.0)
    ax_rff.legend(frameon=False, fontsize=5.8, loc="lower left")
    ax_rff.grid(True, alpha=0.22, lw=0.4)

    label_panels(axes_list)
    return fig
