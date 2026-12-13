#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "chemparseplot[plot,neb]", "rgpycrumbs", "numpy", "matplotlib", "scipy", "jax",
# ]
# [tool.uv.sources.chemparseplot]
# git = "https://github.com/HaoZeke/chemparseplot"
# rev = "4a4bad30757657a4b7c044bd84f2cabcb07a5558"
# [tool.uv.sources.rgpycrumbs]
# git = "https://github.com/HaoZeke/rgpycrumbs"
# rev = "de87b87a6d6781fd59cb842ef33adf2fa7c98a9e"
# ///
"""Estimate a missing energy on the public Diels-Alder path.

Supply the directory containing neb_014.dat and neb_path_014.con. All
geometries and arc lengths are known. Withhold the energy and force of
one interior image at a time. Endpoints remain fixed in every fit.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import jax
import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from rgpycrumbs.surfaces import GradientIMQ, InverseDistanceSurface
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator

from chemparseplot.parse.eon.con_io import read_con_as_ase
from chemparseplot.parse.representation import from_path_forces

INK = "#132c42"
DARK = "#354e61"
TEAL = "#006c68"
GOLD = "#a54116"
PAPER = "#fcfaf4"
GRID = "#d4d9d7"
METHODS = ("IDW", "Gradient IMQ", "PCHIP", "Hermite")
MIN_IMAGES = 5


def rmsd(xyz, reference):
    """Align corresponding atoms by a proper rotation, excluding reflections."""
    u, _, vt = np.linalg.svd(xyz.transpose(0, 2, 1) @ reference)
    u[:, :, -1] *= np.linalg.det(u @ vt)[:, None]
    error = xyz @ u @ vt - reference
    return np.sqrt(np.mean(np.sum(error**2, axis=2), axis=1))


def measurements(data):
    band = read_con_as_ase(data / "neb_path_014.con")
    xyz = np.array([a.get_positions() for a in band])
    xyz -= xyz.mean(axis=1, keepdims=True)
    table = np.loadtxt(data / "neb_014.dat", skiprows=1, ndmin=2)
    if len(xyz) < MIN_IMAGES or table.shape != (len(xyz), 4):
        msg = "Expected a four-column row for each of at least five structures"
        raise ValueError(msg)
    image, length, energy, force = table.T
    if not np.array_equal(image, np.arange(len(energy))):
        msg = "The band and its profile must share zero-based image order"
        raise ValueError(msg)
    if any(not np.array_equal(atoms.numbers, band[0].numbers) for atoms in band):
        msg = "The profile requires matching species in file order"
        raise ValueError(msg)
    r, p = rmsd(xyz, xyz[0]), rmsd(xyz, xyz[-1])
    path = from_path_forces(r, p, energy, force, path_length=length, smooth=False)
    gradient = np.column_stack((path.grad_x, path.grad_y))
    xy = np.column_stack((r, p))
    # Retain geometry only at the omitted site. Each gradient uses its own force.
    work = np.sum(gradient * np.gradient(xy, length, axis=0), axis=1)
    np.testing.assert_allclose(work, -force, atol=1e-12, equal_nan=False)
    return xy, length, energy, force, gradient


def holdouts(xy, length, energy, force, gradient):
    """Return one signed error per interior image and estimator, in eV."""
    spacing = np.median(np.linalg.norm(np.diff(xy, axis=0), axis=1))
    errors = []
    for i in range(1, len(energy) - 1):
        keep = np.arange(len(energy)) != i
        plane = InverseDistanceSurface(xy[keep], energy[keep])
        gp = GradientIMQ(
            x=xy[keep],
            y=energy[keep],
            gradients=gradient[keep],
            length_scale=spacing,
            optimize=False,
            smoothing=1e-4,
        )
        curve = PchipInterpolator(length[keep], energy[keep])
        hermite = CubicHermiteSpline(length[keep], energy[keep], -force[keep])
        site = xy[i : i + 1]
        estimates = plane(site)[0], gp(site)[0], curve(length[i]), hermite(length[i])
        errors.append(np.asarray(estimates) - energy[i])
    return np.asarray(errors)


def headline(fig, x, y, label, size, color=INK, **options):
    fig.text(x, y, label, fontsize=size, color=color, va="center", **options)


def rule(fig, y):
    fig.add_artist(Line2D([0.048, 0.952], [y, y], color=GRID, lw=1))


def draw(length, energy, force, errors):
    """Show the omitted peak and place it in the context of all holdouts."""
    high = int(np.argmax(energy))
    if high in (0, len(energy) - 1):
        msg = "This illustration needs an interior maximum"
        raise ValueError(msg)
    peak = length[high]
    keep = np.arange(len(length)) != high
    curve = PchipInterpolator(length[keep], energy[keep])
    hermite = CubicHermiteSpline(length[keep], energy[keep], -force[keep])
    sample = np.linspace(length.min(), length.max(), 501)
    fig = Figure(figsize=(12, 7.1), facecolor=PAPER)
    headline(
        fig,
        0.048,
        0.94,
        "DIELS\u2013ALDER     /     REACTION PATH",
        12,
        TEAL,
        weight="bold",
    )
    headline(
        fig, 0.952, 0.94, f"{len(energy)} images    /    Band 14", 12, DARK, ha="right"
    )
    headline(
        fig,
        0.046,
        0.852,
        "What if the highest image were missing?",
        33,
        family="STIXGeneral",
    )
    rule(fig, 0.782)
    headline(fig, 0.048, 0.73, f"Withhold image {high}", 17, weight="bold")
    headline(fig, 0.572, 0.73, "Withhold each interior image in turn", 16, weight="bold")
    ax = fig.add_axes((0.106, 0.266, 0.405, 0.36), facecolor=PAPER)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.tick_params(length=0, pad=6, labelsize=11, colors=DARK)
    ax.set(xlabel="Path length (Å)", ylabel="Energy (eV)")
    ax.axvspan(length[high - 1], length[high + 1], color="#f0e2c6", lw=0)
    ax.plot(sample, curve(sample), color=GOLD, lw=2.2, ls=(0, (3, 2)), label="PCHIP")
    ax.plot(sample, hermite(sample), color=TEAL, lw=2, label="Hermite")
    ax.scatter(length[keep], energy[keep], s=28, c=INK, edgecolor=PAPER, zorder=5)
    ax.scatter(peak, energy[high], s=110, c=PAPER, edgecolor=INK, linewidth=2, zorder=7)
    ax.set(xlim=(length.min() - 0.1, length.max() + 0.08), ylim=(-2.1, 1.14))
    ax.set_yticks([-2, -1.5, -1, -0.5, 0, 0.5, 1])
    ax.annotate(
        f"{energy[high]:.3f} eV",
        xy=(peak, energy[high]),
        xytext=(-53, 5),
        textcoords="offset points",
        ha="right",
        color=INK,
        fontsize=12,
        weight="bold",
        bbox={"facecolor": PAPER, "edgecolor": "none", "pad": 2},
        arrowprops={"arrowstyle": "-", "color": INK, "shrinkB": 6},
    )
    ax.legend(loc="lower left", fontsize=11, frameon=False, handlelength=2.5)
    headline(
        fig, 0.048, 0.67, "Fit the filled points. Compare with the open circle.", 11, DARK
    )
    headline(fig, 0.572, 0.67, "Signed error by image", 11, DARK)
    headline(fig, 0.951, 0.67, "MAE (meV)", 11, DARK, ha="right")
    span = max(1.0, 1000 * np.max(abs(errors)))
    for j, (name, delta) in enumerate(zip(METHODS, 1000 * errors.T, strict=True)):
        y = 0.59 - 0.103 * j
        hue = DARK if j < 2 else (GOLD if j == 2 else TEAL)
        headline(fig, 0.572, y, name, 12, hue, weight="bold")
        headline(
            fig,
            0.951,
            y,
            f"{np.mean(abs(delta)):.1f}",
            14,
            hue,
            weight="bold",
            ha="right",
        )
        row = fig.add_axes((0.705, y - 0.044, 0.174, 0.088), facecolor=PAPER)
        row.axvspan(high - 0.5, high + 0.5, color="#f0e2c6", lw=0)
        row.axhline(0, color="#8f9da3", lw=0.8)
        row.bar(np.arange(1, len(delta) + 1), delta, color=hue, width=0.71)
        row.set(xlim=(0.5, len(delta) + 0.5), ylim=(-span, span))
        row.set_axis_off()
    headline(
        fig,
        0.572,
        0.191,
        f"Each strip spans \N{PLUS-MINUS SIGN}{span:.0f} meV. Gold marks image {high}.",
        11,
        DARK,
    )

    for index in (1, high, len(errors)):
        x = 0.705 + 0.174 * (index - 0.5) / len(errors)
        headline(fig, x, 0.227, str(index), 9, DARK, ha="center")
    rule(fig, 0.146)
    headline(fig, 0.048, 0.095, "Fix the geometry.", 13, weight="bold")
    headline(
        fig,
        0.225,
        0.095,
        "Each fit omits one energy and its force. "
        "Gradient IMQ and Hermite use the other forces.",
        12,
        DARK,
    )
    headline(
        fig,
        0.048,
        0.044,
        "IDW and IMQ use both endpoint distances. "
        "PCHIP and Hermite use distance along this path.",
        12,
        DARK,
    )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    inputs = measurements(args.data)
    errors = holdouts(*inputs)
    _, length, energy, force, _ = inputs
    args.output.mkdir(parents=True, exist_ok=True)
    report = np.column_stack(
        (np.arange(1, len(energy) - 1), length[1:-1], energy[1:-1], errors)
    )
    np.savetxt(
        args.output / "errors.csv",
        report,
        delimiter=",",
        comments="",
        header="image,length_A,energy_eV,idw_eV,grad_imq_eV,pchip_eV,hermite_eV",
    )
    with mpl.rc_context(
        {
            "font.family": ["Atkinson Hyperlegible", "DejaVu Sans"],
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.labelsize": 12,
            "pdf.fonttype": 42,
        }
    ):
        fig = draw(length, energy, force, errors)
        for extension in ("png", "pdf", "svg"):
            fig.savefig(args.output / f"holdouts.{extension}", dpi=200)


if __name__ == "__main__":
    main()
