# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT
"""QMCPACK figures: what the axes hold, on QMCPACK reference outputs.

The fixtures are described in ``tests/parse/qmcpack``. Run records and
time-step data are synthetic.
"""

from pathlib import Path

import matplotlib as mpl
import numpy as np
import pytest

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from chemparseplot.parse.qmcpack import (
    RunRecord,
    TimerNode,
    parse_dmc_dat,
    parse_scalar_dat,
    read_timers,
    reblock,
    scaling_series,
)
from chemparseplot.plot import qmcpack as qp

FIX = Path(__file__).parent.parent / "fixtures" / "qmcpack"


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def boxes(ax):
    return {
        p.get_gid(): p for p in ax.patches if isinstance(p, Rectangle) and p.get_gid()
    }


def test_layout_puts_children_inside_the_parent():
    root = read_timers(FIX / "h4_hybrid_timers.out")
    placed = {path: (d, x0, w) for path, d, x0, w, _ in qp.timer_layout(root)}
    assert placed["Total"] == (0, 0.0, pytest.approx(1285.5208))
    assert placed["Total/QMCLinearOptimizeBatched"] == (1, 0.0, pytest.approx(73.5442))
    assert placed["Total/QMCLinearOptimizeBatched/VMCBatched"][:2] == (2, 0.0)
    assert placed["Total/Startup"][1] == pytest.approx(73.5442)
    assert placed["Total/VMCBatched"][1] == pytest.approx(73.5442 + 0.0360)
    for path, (_, x0, w) in placed.items():
        parent = path.rsplit("/", 1)[0]
        if parent != path:
            _, px, pw = placed[parent]
            assert px <= x0
            assert x0 + w <= px + pw + 1e-3


def test_icicle_widths_are_inclusive_seconds():
    root = read_timers(FIX / "h4_hybrid_timers.out")
    fig = qp.plot_timer_icicle(root, title="H4", highlight=["startup"])
    ax = fig.axes[0]
    rects = [p for p in ax.patches if isinstance(p, Rectangle)]
    assert len(rects) == 5
    assert sorted(r.get_width() for r in rects) == pytest.approx(
        sorted([1285.5208, 73.5442, 73.5244, 0.0360, 1211.9394])
    )
    assert {r.get_y() for r in rects} == {0, 1, 2}
    assert ax.get_xlim() == (0, pytest.approx(1285.5208))
    assert ax.get_xlabel() == "inclusive seconds"
    marked = boxes(ax)["Startup"]
    assert mpl.colors.to_hex(marked.get_facecolor()) == qp.DECISION.lower()
    texts = [t.get_text() for t in ax.texts]
    assert "Total" in texts
    assert "Startup" not in texts  # 0.036 s of 1285 s is too narrow for a name


def test_icicle_reads_info_xml_and_refuses_an_empty_root():
    fig = qp.plot_timer_icicle(read_timers(FIX / "vmc.info.xml"))
    assert len(fig.axes[0].patches) == 3
    with pytest.raises(ValueError, match="no inclusive time"):
        qp.plot_timer_icicle(TimerNode("Total", 0.0, 0.0, 1))


def test_diff_bars_are_inclusive_deltas_ranked_by_size():
    before = read_timers(FIX / "acforce_vmc_timers.out")
    after = read_timers(FIX / "h4_hybrid_timers.out")
    fig = qp.plot_timer_diff(before, after, labels=("acforce", "h4"))
    ax = fig.axes[0]
    bars = boxes(ax)
    assert set(bars) == {
        "Total",
        "Total/Startup",
        "Total/VMC",
        "Total/QMCLinearOptimizeBatched",
        "Total/QMCLinearOptimizeBatched/VMCBatched",
        "Total/VMCBatched",
    }
    assert bars["Total"].get_width() == pytest.approx(1285.5208 - 0.1169)
    assert bars["Total/Startup"].get_width() == pytest.approx(0.0360 - 0.0611)
    # largest change on top
    assert bars["Total"].get_y() < bars["Total/VMCBatched"].get_y()
    assert bars["Total/VMCBatched"].get_y() < bars["Total/Startup"].get_y()
    # one-sided paths are open and hatched, matched ones filled
    assert bars["Total/VMC"].get_hatch() == "////"
    assert bars["Total/VMCBatched"].get_hatch() == "////"
    assert bars["Total"].get_hatch() is None
    notes = [t.get_text() for t in ax.texts]
    assert "only in acforce" in notes
    assert notes.count("only in h4") == 3
    assert "inclusive" in ax.get_xlabel()
    assert ax.get_xlabel().endswith("h4 less acforce")


def test_diff_shows_no_gain_for_a_region_that_only_gained_a_child_timer():
    """Synthetic trees; see the same pair in tests/parse/qmcpack."""
    coarse = TimerNode("Total", 12.0, 2.0, 1, [TimerNode("Region", 10.0, 10.0, 4)])
    fine = TimerNode(
        "Total",
        12.0,
        2.0,
        1,
        [TimerNode("Region", 10.0, 2.0, 4, [TimerNode("Kernel", 8.0, 8.0, 400)])],
    )
    bars = boxes(qp.plot_timer_diff(coarse, fine).axes[0])
    assert set(bars) == {"Total/Region/Kernel"}
    assert bars["Total/Region/Kernel"].get_hatch() == "////"


def test_diff_options_and_the_empty_case():
    before = read_timers(FIX / "acforce_vmc_timers.out")
    after = read_timers(FIX / "h4_hybrid_timers.out")
    assert len(boxes(qp.plot_timer_diff(before, after, top=2).axes[0])) == 2
    kept = boxes(qp.plot_timer_diff(before, after, min_delta_s=1.0).axes[0])
    assert "Total/Startup" not in kept
    assert "Total/VMC" not in kept
    with pytest.raises(ValueError, match="no timer differs"):
        qp.plot_timer_diff(before, before)


def test_energy_trace_on_a_real_scalar_dat():
    s = parse_scalar_dat(FIX / "dmc.s001.scalar.dat")
    fig = qp.plot_energy_trace(s.index, s.energy, equil=4, min_blocks=3)
    trace, plateau = fig.axes
    lines = {ln.get_gid(): ln for ln in trace.lines if ln.get_gid()}
    np.testing.assert_array_equal(lines["trace"].get_ydata(), s.energy)
    r = reblock(s.energy[4:], min_blocks=3)
    means = lines["block-means"].get_ydata()
    assert len(means) == 12 // r.block_size
    assert means[0] == pytest.approx(s.energy[4 : 4 + r.block_size].mean())
    assert means.mean() == pytest.approx(
        s.energy[4 : 4 + len(means) * r.block_size].mean()
    )
    assert f"{r.mean:.6f}" in trace.get_title(loc="left")
    assert any(p.get_gid() == "equilibration" for p in trace.patches)
    assert trace.get_ylabel() == "local energy (Ha)"
    ring = next(ln for ln in plateau.lines if ln.get_gid() == "plateau")
    assert ring.get_xdata()[0] == r.block_size
    assert ring.get_ydata()[0] == pytest.approx(r.error)
    curve = plateau.lines[0]
    np.testing.assert_allclose(curve.get_ydata(), r.errors)
    np.testing.assert_array_equal(curve.get_xdata(), r.block_sizes)
    assert plateau.get_xscale() == "log"


def test_energy_trace_says_when_there_is_no_plateau():
    rng = np.random.default_rng(3)
    walk = np.cumsum(rng.standard_normal(512)) * 1e-3 - 10.0
    fig = qp.plot_energy_trace(np.arange(512), walk)
    assert fig.axes[1].get_title(loc="left") == "no plateau: lower bound"
    white = rng.standard_normal(4096)
    fig = qp.plot_energy_trace(np.arange(4096), white)
    assert fig.axes[1].get_title(loc="left") == "plateau"
    assert not any(p.get_gid() == "equilibration" for p in fig.axes[0].patches)


def test_energy_trace_checks_its_input():
    s = parse_scalar_dat(FIX / "dmc.s001.scalar.dat")
    with pytest.raises(ValueError, match="equal-length"):
        qp.plot_energy_trace(s.index[:-1], s.energy)
    with pytest.raises(ValueError, match="equil=16 is outside the 16 samples"):
        qp.plot_energy_trace(s.index, s.energy, equil=16)
    with pytest.raises(ValueError, match="blocking covers 16 samples"):
        qp.plot_energy_trace(
            s.index, s.energy, equil=4, blocking=reblock(s.energy, min_blocks=4)
        )


def test_population_on_a_real_dmc_dat():
    d = parse_dmc_dat(FIX / "ts-h2o.s001.dmc.dat")
    fig = qp.plot_population(d, equil=5)
    top, bottom = fig.axes
    np.testing.assert_array_equal(top.lines[0].get_ydata(), d["NumOfWalkers"])
    assert top.get_ylabel() == "walkers"
    trial = next(ln for ln in bottom.lines if ln.get_gid() == "trial")
    np.testing.assert_array_equal(trial.get_ydata(), d["TrialEnergy"])
    assert trial.get_linestyle() == "--"
    np.testing.assert_array_equal(bottom.lines[0].get_ydata(), d.energy)
    assert bottom.get_xlabel() == "step"


def test_population_needs_dmc_columns():
    s = parse_scalar_dat(FIX / "dmc.s001.scalar.dat")
    with pytest.raises(KeyError, match="no column 'NumOfWalkers'"):
        qp.plot_population(s)


def runs():
    out = []
    for layout, slow in (("24x8", 1.0), ("8x24", 1.2)):
        for nodes, walls in ((1, (90.0, 110.0)), (2, (50.0, 62.5)), (4, (40.0,))):
            for i, wall in enumerate(walls):
                out.append(
                    RunRecord(
                        case="nio",
                        layout=layout,
                        walkers=256 * nodes,
                        crowds=8,
                        nodes=nodes,
                        wall_s=wall * slow,
                        timers={"DMCBatched": 0.8 * wall + i, "Startup": 3.0},
                    )
                )
    return out


def test_scaling_panels_carry_repeat_bars_and_the_ideal_line():
    series = scaling_series(runs(), kind="strong")
    fig = qp.plot_scaling_panels(series)
    speed, eff = fig.axes
    assert speed.get_ylabel() == "speedup"
    assert eff.get_ylabel() == "strong scaling efficiency"
    assert speed.get_xscale() == "log"
    assert [t.get_text() for t in speed.get_xticklabels()] == ["1", "2", "4"]
    first = speed.containers[0]
    np.testing.assert_allclose(first.lines[0].get_ydata(), series[0].speedup)
    np.testing.assert_array_equal(first.lines[0].get_xdata(), [1, 2, 4])
    segs = first.lines[2][0].get_segments()
    assert segs[1][1][1] - segs[1][0][1] == pytest.approx(2 * series[0].speedup_sd[1])
    assert segs[2][1][1] == segs[2][0][1]  # one run, no bar
    markers = {c.lines[0].get_marker() for c in speed.containers}
    assert len(markers) == 2
    labels = speed.get_legend_handles_labels()[1]
    assert set(labels) == {"nio 24x8", "nio 8x24", "ideal"}
    np.testing.assert_allclose(
        eff.containers[0].lines[0].get_ydata(), series[0].efficiency
    )


def test_scaling_panels_label_weak_scaling_and_refuse_a_mix():
    weak = scaling_series(runs(), kind="weak")
    fig = qp.plot_scaling_panels(weak)
    assert fig.axes[0].get_ylabel() == "scaled speedup"
    assert fig.axes[1].get_ylabel() == "weak scaling efficiency"
    with pytest.raises(ValueError, match="mix scaling kinds"):
        qp.plot_scaling_panels([*weak, *scaling_series(runs(), kind="strong")])
    with pytest.raises(ValueError, match="no scaling series"):
        qp.plot_scaling_panels([])


def test_timestep_extrapolation_draws_points_fit_band_and_proposals():
    tau = np.array([0.005, 0.01, 0.02, 0.04])
    energy = -17.2 - 0.5 * tau
    err = np.array([4e-4, 3e-4, 2e-4, 2e-4])
    grid = np.linspace(0, 0.04, 9)
    mean, sd = -17.2 - 0.5 * grid, 1e-4 + 1e-3 * grid
    fig = qp.plot_timestep_extrapolation(
        tau, energy, err, fit_tau=grid, fit_mean=mean, fit_std=sd, next_tau=[0.0025, 0.03]
    )
    ax = fig.axes[0]
    points = ax.containers[0]
    np.testing.assert_array_equal(points.lines[0].get_xdata(), tau)
    np.testing.assert_array_equal(points.lines[0].get_ydata(), energy)
    segs = points.lines[2][0].get_segments()
    assert segs[0][1][1] - segs[0][0][1] == pytest.approx(2 * err[0])
    fit = next(ln for ln in ax.lines if ln.get_gid() == "fit")
    np.testing.assert_array_equal(fit.get_ydata(), mean)
    band = next(c for c in ax.collections if c.get_gid() == "band")
    ys = band.get_paths()[0].vertices[:, 1]
    assert ys.min() == pytest.approx((mean - sd).min())
    assert ys.max() == pytest.approx((mean + sd).max())
    proposed = [ln for ln in ax.lines if ln.get_gid() == "proposed"]
    assert [ln.get_xdata()[0] for ln in proposed] == [0.0025, 0.03]
    assert proposed[1].get_ydata()[0] == pytest.approx(-17.2 - 0.5 * 0.03)
    assert ax.get_xlim()[0] == 0.0
    assert ax.get_xlabel() == "time step (1/Ha)"
    assert {"measured", "fit, 1 sd band", "proposed"} == set(
        ax.get_legend_handles_labels()[1]
    )


def test_timestep_extrapolation_without_a_fit_and_with_bad_input():
    tau = np.array([0.01, 0.02])
    fig = qp.plot_timestep_extrapolation(
        tau, [-1.0, -1.1], [0.01, 0.01], next_tau=[0.005]
    )
    ax = fig.axes[0]
    assert not any(ln.get_gid() == "fit" for ln in ax.lines)
    assert len([ln for ln in ax.lines if ln.get_gid() == "proposed"]) == 1
    with pytest.raises(ValueError, match="must match"):
        qp.plot_timestep_extrapolation(tau, [-1.0], [0.01, 0.01])
    with pytest.raises(ValueError, match="together or none"):
        qp.plot_timestep_extrapolation(tau, [-1.0, -1.1], [0.01, 0.01], fit_tau=tau)
    with pytest.raises(ValueError, match="one shape"):
        qp.plot_timestep_extrapolation(
            tau, [-1.0, -1.1], [0.01, 0.01], fit_tau=tau, fit_mean=[1.0], fit_std=tau
        )


def test_timers_by_walkers_is_one_panel_per_timer():
    fig = qp.plot_timers_by_walkers(runs(), ncols=2)
    panels = [ax for ax in fig.axes if ax.get_visible()]
    assert [ax.get_title(loc="left") for ax in panels] == ["DMCBatched", "Startup"]
    big = panels[0]
    assert len(big.containers) == 2
    line = big.containers[0].lines[0]
    np.testing.assert_array_equal(line.get_xdata(), [256, 512, 1024])
    np.testing.assert_allclose(line.get_ydata(), [80.5, 45.5, 32.0])
    assert big.get_xscale() == "log"
    assert big.get_ylim()[0] == 0
    assert {c.lines[0].get_marker() for c in big.containers} == {"o", "s"}
    assert [t.get_text() for t in fig.legends[0].get_texts()] == ["24x8", "8x24"]


def test_timers_by_walkers_selects_and_refuses():
    fig = qp.plot_timers_by_walkers(runs(), timers=["Startup"], case="nio")
    assert [ax.get_title(loc="left") for ax in fig.axes] == ["Startup"]
    with pytest.raises(ValueError, match=r"none of the timers \['J2'\]"):
        qp.plot_timers_by_walkers(runs(), timers=["J2"])
    with pytest.raises(ValueError, match="none of the timers"):
        qp.plot_timers_by_walkers(runs(), case="co2")
