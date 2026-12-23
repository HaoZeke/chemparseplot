# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT
"""Descriptor-space figures from small tables and one in-memory band."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure

from chemparseplot.parse.descriptor import BandRecord
from chemparseplot.plot import descriptor as plots
from chemparseplot.plot.palette import contrast_ratio

pytestmark = pytest.mark.filterwarnings("ignore:.*constrained_layout.*:UserWarning")


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def _band() -> BandRecord:
    positions = np.array(
        [
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            [[0.1, 0.0, 0.0], [1.2, 0.2, 0.0]],
            [[0.3, 0.0, 0.0], [1.6, 0.0, 0.0]],
        ]
    )
    return BandRecord(
        name="hcn",
        frames=(None, None, None),
        positions=positions,
        energies=np.array([0.0, 0.4, 0.1]),
        forces=np.zeros_like(positions),
        arc_length=np.array([0.0, 0.5, 1.0]),
        symbols=("H", "C"),
        metadata={},
    )


def _assert_figure(fig: Figure, n_axes: int) -> None:
    assert isinstance(fig, Figure)
    assert len(fig.axes) >= n_axes


def test_public_names_and_palette():
    for name in plots.__all__:
        assert hasattr(plots, name)
    assert set(plots.DESCRIPTOR_PALETTE) == {
        "teal",
        "sky",
        "magenta",
        "coral",
        "ochre",
        "neutral",
    }
    for color in plots.DESCRIPTOR_PALETTE.values():
        assert contrast_ratio(color, "white") >= 3.0


def test_scaling_conditioning_and_costs_draw():
    pd = pytest.importorskip("pandas")
    scaling = pd.DataFrame(
        {
            "geometry": ["fcc_pbc", "fcc_pbc", "cluster"],
            "descriptor": ["soap", "soap", "soap"],
            "variant": ["n4_l4_rc4.5", "n4_l4_rc4.5", "n4_l4_rc4.5"],
            "n_atoms": [16, 64, 16],
            "jac_ms": [1.0, 4.0, 1.5],
            "jac_over_eval": [1.2, 1.5, 1.1],
        }
    )
    fig = plots.plot_descriptor_scaling(scaling, journal="natcompsci")
    _assert_figure(fig, 2)
    with pytest.raises(ValueError, match="Unknown journal"):
        plots.plot_descriptor_scaling(scaling, journal="not-a-journal")

    rows = []
    for mode in ("raw", "normalized"):
        for descriptor in ("soap", "ace"):
            for lam in (1e-4, 1e-2):
                rows.append(
                    {
                        "mode": mode,
                        "descriptor": descriptor,
                        "lambda": lam,
                        "rel_res": 1e-2 if mode == "normalized" else 0.2,
                    }
                )
    _assert_figure(plots.plot_pullback_conditioning(pd.DataFrame(rows)), 2)

    costs = pd.DataFrame(
        {
            "system": ["hcn", "hcn"],
            "method": ["cartesian_cineb", "descriptor_cineb"],
            "descriptor": ["none", "soap"],
            "force_calls": [120, 40],
            "converged": [True, False],
        }
    )
    _assert_figure(plots.plot_paired_neb_costs(costs), 1)


def test_profiles_sparse_ablation_and_mep_draw():
    pd = pytest.importorskip("pandas")
    profiles = pd.DataFrame(
        {
            "system": ["a", "a", "b", "b"],
            "method": [
                "cartesian_cineb",
                "descriptor_cineb",
                "cartesian_cineb",
                "descriptor_cineb",
            ],
            "descriptor": ["none", "soap", "none", "soap"],
            "force_calls": [80, 40, 90, 50],
            "converged": [True, True, True, False],
        }
    )
    _assert_figure(plots.plot_performance_profiles(profiles), 2)

    sparse = pd.DataFrame(
        {
            "active_frac": [0.25, 0.25, 0.5, 0.5],
            "n_atoms": [16, 64, 16, 64],
            "speedup": [1.2, 2.4, 1.1, 1.6],
            "sparsity_ratio": [0.8, 0.55, 0.9, 0.7],
        }
    )
    _assert_figure(plots.plot_sparse_jacobian_scaling(sparse), 2)

    ablation = pd.DataFrame(
        {
            "variant": ["improved_dneb", "improved_dneb"],
            "system": ["uma_03_h2co", "uma_17_claisen"],
            "converged": [True, False],
            "force_calls": [40, 800],
        }
    )
    _assert_figure(plots.plot_band_ablation(ablation), 2)

    fig = plots.plot_mep_profile_grid(
        [{"band": _band(), "label": "SOAP", "title": "HCN"}],
        journal="nature",
    )
    _assert_figure(fig, 1)


# Fractions of a straight path, and an energy along it that is steep at both ends.
FRACTIONS = np.array([0.0, 0.15, 0.4, 0.8, 1.0])
CUBIC = np.polynomial.Polynomial([0.0, 1.5, 2.0, -3.0])


def _straight_band(length: float, energy=CUBIC) -> BandRecord:
    """Two atoms that move together, with the forces of ``energy``."""
    direction = np.array([[1.0, 2.0, 2.0], [0.0, 3.0, -4.0]])
    direction /= np.linalg.norm(direction)
    slopes = energy.deriv()(FRACTIONS) / length
    return BandRecord(
        name="line",
        frames=(None,) * len(FRACTIONS),
        positions=length * FRACTIONS[:, None, None] * direction,
        energies=energy(FRACTIONS),
        forces=-slopes[:, None, None] * direction,
        arc_length=FRACTIONS,
        symbols=("H", "H"),
        metadata={},
    )


def _profile_curve(band: BandRecord) -> tuple[np.ndarray, np.ndarray]:
    curve = plots.plot_mep_profile_grid([{"band": band}]).axes[0].lines[0]
    return curve.get_xdata(), curve.get_ydata()


@pytest.mark.parametrize("length", [0.5, 1.0, 4.0])
def test_a_profile_has_the_slopes_of_the_measured_forces(length):
    progress, energy = _profile_curve(_straight_band(length))
    np.testing.assert_allclose(energy, CUBIC(progress), rtol=0, atol=1e-14)


@pytest.mark.parametrize("missing", range(len(FRACTIONS)))
def test_a_profile_with_a_missing_force_keeps_to_the_energies(missing):
    line = np.polynomial.Polynomial([0.0, 2.0])
    band = _straight_band(3.0, line)
    band.forces[missing] = np.nan
    progress, energy = _profile_curve(band)
    np.testing.assert_allclose(energy, line(progress), rtol=0, atol=1e-14)


def test_a_path_that_turns_back_has_no_direction_there():
    band = _straight_band(1.0)
    band.positions[2] = band.positions[0]
    slopes = plots._force_along_path(band)
    assert np.isnan(slopes[1])
    assert np.isfinite(slopes[[0, 2, 3, 4]]).all()


def test_bonding_atlas_draws_without_pandas():
    pytest.importorskip("ase")
    band = BandRecord(
        name="hcn",
        frames=(None, None, None),
        positions=np.array(
            [
                [[0.0, 0.0, 0.0], [1.15, 0.0, 0.0], [-1.06, 0.0, 0.0]],
                [[0.0, 0.0, 0.0], [1.20, 0.0, 0.0], [0.50, 1.10, 0.0]],
                [[0.0, 0.0, 0.0], [1.17, 0.0, 0.0], [2.17, 0.0, 0.0]],
            ]
        ),
        energies=np.array([0.0, 1.8, 0.6]),
        forces=np.zeros((3, 3, 3)),
        arc_length=np.array([0.0, 0.5, 1.0]),
        symbols=("C", "N", "H"),
        metadata={},
    )
    fig = plots.plot_reaction_bonding_atlas(
        [{"band": band, "title": "HCN -> HNC"}], journal="nature"
    )
    _assert_figure(fig, 3)


def test_ladder_relax_multisaddle_and_spectral_draw():
    pd = pytest.importorskip("pandas")

    neb = pd.DataFrame(
        {
            "system": ["uma_01_hcn", "uma_01_hcn", "uma_03_h2co", "uma_03_h2co"],
            "method": [
                "cartesian_cineb",
                "descriptor_cineb",
                "cartesian_cineb",
                "descriptor_cineb",
            ],
            "descriptor": ["none", "soap", "none", "soap"],
            "force_calls": [220, 95, 310, 140],
        }
    )
    ocineb = pd.DataFrame(
        {
            "system": ["uma_01_hcn", "uma_03_h2co"],
            "method": ["riemannian_soap_ocineb", "riemannian_soap_ocineb"],
            "force_calls": [60, 88],
        }
    )
    gpridge = pd.DataFrame(
        {
            "label": ["01_hcn", "03_h2co"],
            "search_calls_median": [28, 35],
        }
    )
    sparse = pd.DataFrame(
        {
            "active_frac": [0.25, 0.25],
            "n_atoms": [16, 64],
            "speedup": [1.3, 2.5],
            "sparsity_ratio": [0.75, 0.45],
        }
    )
    gpridge_desc = pd.DataFrame(
        {
            "label": ["01_hcn", "01_hcn", "03_h2co", "03_h2co"],
            "arm": [
                "vanilla_pair",
                "rgdesc_soap_matern52",
                "vanilla_pair",
                "rgdesc_soap_matern52",
            ],
            "converged": [True, True, True, True],
            "oracle_calls": [28, 22, 36, 30],
        }
    )
    _assert_figure(plots.plot_method_ladder(neb, ocineb, gpridge, sparse), 2)
    _assert_figure(
        plots.plot_method_ladder(neb, ocineb, gpridge, sparse, gpridge_desc), 3
    )

    rgmin = pd.DataFrame(
        {
            "backend": ["uma", "uma", "uma", "uma", "uma", "uma"],
            "system": ["hcn", "hcn", "hcn", "h2co", "h2co", "h2co"],
            "solver": [
                "lbfgs_euclidean",
                "rlbfgs_soap_manifold",
                "rlbfgs_morse_manifold",
                "lbfgs_euclidean",
                "rlbfgs_soap_manifold",
                "rlbfgs_morse_manifold",
            ],
            "converged": [True, True, True, False, True, True],
            "evals": [80, 38, 22, 200, 55, 30],
        }
    )
    _assert_figure(plots.plot_relaxation_comparison(rgmin), 2)

    ms = pd.DataFrame(
        {
            "policy": [
                "cartesian_random",
                "cartesian_random",
                "riemannian_deflated",
                "riemannian_deflated",
            ],
            "launch_idx": [0, 1, 0, 1],
            "cum_force_calls": [400, 900, 350, 750],
            "cum_unique_mechanisms": [1, 2, 1, 3],
            "is_index1": [True, True, True, True],
            "is_new_mechanism": [True, True, True, True],
        }
    )
    sylv = pd.DataFrame(
        {
            "system": ["uma_03_h2co", "uma_17_claisen"],
            "kappa_pos_eucl": [420.0, 1800.0],
            "kappa_pos_riem": [150.0, 520.0],
            "cond_ratio": [2.8, 3.46],
        }
    )
    _assert_figure(plots.plot_multisaddle_discovery(ms, sylv), 2)

    variants = [
        "cart_matern52",
        "se_pullback_raw",
        "matern52_pullback_raw",
        "matern52_spectral",
        "matern72_spectral",
    ]
    bench = pd.DataFrame(
        [
            {"system": sys_name, "variant": var, "loo_e_mae_meV": 10.0 + idx}
            for sys_name in ("uma_17_claisen", "uma_09_parentdielsalder")
            for idx, var in enumerate(variants)
        ]
    )
    rff = pd.DataFrame(
        {
            "smoothness": ["matern52", "matern52", "matern72", "matern72"],
            "n_features": [64, 512, 64, 512],
            "rel_frob_err_mean": [0.4, 0.14, 0.35, 0.12],
            "rel_frob_err_std": [0.05, 0.02, 0.04, 0.02],
        }
    )
    safemath = pd.DataFrame(
        {
            "reaction": ["Claisen"] * 4,
            "kernel": [
                "SE_pullback",
                "SE_pullback",
                "Spectral_Matern52",
                "Spectral_Matern52",
            ],
            "jitter": [1e-6, 1e-10, 1e-6, 1e-10],
            "f64_chol_ok": [1, 1, 1, 1],
            "dd64_chol_ok": [1, 1, 1, 1],
            "f64_rel_res": [1e-8, 1e-4, 1e-10, 1e-9],
            "dd64_rel_res": [1e-20, 1e-18, 1e-24, 1e-23],
        }
    )
    _assert_figure(plots.plot_spectral_kernel_bench(bench, rff), 2)
    _assert_figure(plots.plot_spectral_kernel_bench(bench, rff, safemath), 3)
