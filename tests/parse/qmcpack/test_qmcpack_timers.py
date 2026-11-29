# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT
"""QMCPACK timer trees from standard output and info.xml.

The fixtures under ``tests/fixtures/qmcpack`` are reference outputs of the
QMCPACK source tree (https://github.com/QMCPACK/qmcpack, UIUC/NCSA licence),
cut to the timer table:

- ``h4_hybrid_timers.out``: ``tests/molecules/H4_ae/batched-hybrid_ref/qmcpack.out``
  as added by commit 67e39c2b2
- ``acforce_vmc_timers.out``: ``tests/estimator/acforce/qmc-ref/vmc.fast.out``
- ``vmc.info.xml``: the whole of ``vmc/vmc.info.xml`` under
  ``nexus/nexus/tests/test_qdens_radial_files/diamond_twist``
"""

from pathlib import Path

import pytest

from chemparseplot.parse.qmcpack import (
    TimerNode,
    diff_timers,
    parse_timer_text,
    parse_timer_xml,
    read_timers,
)

pytestmark = pytest.mark.pure

FIX = Path(__file__).parent.parent.parent / "fixtures" / "qmcpack"


def test_stdout_tree_keeps_a_recurring_name_apart_by_path():
    root = read_timers(FIX / "h4_hybrid_timers.out")
    assert root.name == "Total"
    assert root.inclusive_s == pytest.approx(1285.5208)
    assert root.exclusive_s == pytest.approx(0.0012)
    assert root.calls == 1
    assert [c.name for c in root.children] == [
        "QMCLinearOptimizeBatched",
        "Startup",
        "VMCBatched",
    ]
    nodes = root.by_path()
    assert list(nodes) == [
        "Total",
        "Total/QMCLinearOptimizeBatched",
        "Total/QMCLinearOptimizeBatched/VMCBatched",
        "Total/Startup",
        "Total/VMCBatched",
    ]
    inner = nodes["Total/QMCLinearOptimizeBatched/VMCBatched"]
    outer = nodes["Total/VMCBatched"]
    assert (inner.inclusive_s, inner.calls) == (pytest.approx(73.5244), 9)
    assert (outer.inclusive_s, outer.calls) == (pytest.approx(1211.9394), 1)
    assert root.depth == 2


def test_exclusive_is_inclusive_less_the_children_in_the_real_tree():
    root = read_timers(FIX / "h4_hybrid_timers.out")
    for _, _, node in root.walk():
        if node.children:
            inside = sum(c.inclusive_s for c in node.children)
            assert node.exclusive_s == pytest.approx(node.inclusive_s - inside, abs=2e-4)


def test_info_xml_tree():
    root = read_timers(FIX / "vmc.info.xml")
    assert root.name == "Total"
    assert root.inclusive_s == pytest.approx(24.3006)
    assert root.exclusive_s == pytest.approx(0.000340613)
    assert [(c.name, c.inclusive_s, c.calls) for c in root.children] == [
        ("Startup", pytest.approx(5.0709), 1),
        ("VMC", pytest.approx(19.2294), 1),
    ]


def test_walk_reports_depth_in_print_order():
    root = read_timers(FIX / "h4_hybrid_timers.out")
    assert [(p.rsplit("/", 1)[-1], d) for p, d, _ in root.walk()] == [
        ("Total", 0),
        ("QMCLinearOptimizeBatched", 1),
        ("VMCBatched", 2),
        ("Startup", 1),
        ("VMCBatched", 1),
    ]


def test_last_table_wins_and_names_may_hold_spaces():
    text = (FIX / "acforce_vmc_timers.out").read_text() + (
        "Timer        Inclusive_time  Exclusive_time  Calls       Time_per_call\n"
        "Total           2.0000     0.5000              1       2.000000000\n"
        "  Two words     1.5000     1.5000              3       0.500000000\n"
    )
    root = parse_timer_text(text)
    assert root.inclusive_s == 2.0
    assert root.find("Total/Two words").calls == 3


def test_several_roots_get_one_parent():
    text = (
        "Timer  Inclusive_time  Exclusive_time  Calls  Time_per_call\n"
        "A   1.0  1.0  1  1.0\n"
        "B   2.0  2.0  1  2.0\n"
    )
    root = parse_timer_text(text)
    assert root.name == "(all)"
    assert root.inclusive_s == 3.0
    assert [c.name for c in root.children] == ["A", "B"]


def test_no_table_is_an_error_naming_the_file(tmp_path):
    f = tmp_path / "run.out"
    f.write_text("QMCPACK execution completed successfully\n")
    with pytest.raises(ValueError, match=r"no stack timer profile in .*run\.out"):
        read_timers(f)


def test_info_xml_without_timing_is_an_error():
    with pytest.raises(ValueError, match="no stack timer profile"):
        parse_timer_xml("<resources><hardware><mpi>true</mpi></hardware></resources>")


def test_a_row_that_skips_a_level_is_an_error():
    text = (
        "Timer  Inclusive_time  Exclusive_time  Calls  Time_per_call\n"
        "Total   1.0  1.0  1  1.0\n"
        "      Deep   1.0  1.0  1  1.0\n"
    )
    with pytest.raises(ValueError, match="levels deep"):
        parse_timer_text(text)


def test_find_names_the_known_paths():
    root = read_timers(FIX / "acforce_vmc_timers.out")
    with pytest.raises(KeyError, match="Total/Startup"):
        root.find("Total/DMC")


def test_diff_of_two_real_runs_matches_by_path_on_inclusive_time():
    before = read_timers(FIX / "acforce_vmc_timers.out")
    after = read_timers(FIX / "h4_hybrid_timers.out")
    rows = {d.path: d for d in diff_timers(before, after)}
    assert rows["Total"].matched
    assert rows["Total"].delta_s == pytest.approx(1285.5208 - 0.1169)
    assert rows["Total/Startup"].delta_s == pytest.approx(0.0360 - 0.0611)
    only_before = rows["Total/VMC"]
    assert not only_before.matched
    assert only_before.after_s is None
    assert only_before.delta_s == pytest.approx(-0.0558)
    only_after = rows["Total/QMCLinearOptimizeBatched/VMCBatched"]
    assert only_after.before_s is None
    assert only_after.calls_after == 9
    assert [d.path for d in diff_timers(before, after)][:3] == [
        "Total",
        "Total/Startup",
        "Total/VMC",
    ]


def test_inclusive_diff_is_blind_to_a_timer_added_inside_a_region():
    """Synthetic pair: the same 10 s region, timed coarsely and finely.

    The exclusive column of the region drops from 10 s to 2 s when a child
    timer is added. The inclusive diff of the matched path is zero.
    """
    coarse = TimerNode("Total", 12.0, 2.0, 1, [TimerNode("Region", 10.0, 10.0, 4)])
    fine = TimerNode(
        "Total",
        12.0,
        2.0,
        1,
        [TimerNode("Region", 10.0, 2.0, 4, [TimerNode("Kernel", 8.0, 8.0, 400)])],
    )
    rows = {d.path: d for d in diff_timers(coarse, fine)}
    assert rows["Total/Region"].delta_s == 0.0
    assert rows["Total"].delta_s == 0.0
    assert rows["Total/Region/Kernel"].before_s is None
    assert rows["Total/Region/Kernel"].delta_s == 8.0
    assert not hasattr(rows["Total/Region"], "exclusive_delta_s")


def test_siblings_sharing_a_name_add_up():
    root = TimerNode(
        "Total", 3.0, 0.0, 1, [TimerNode("A", 1.0, 1.0, 2), TimerNode("A", 2.0, 2.0, 3)]
    )
    a = root.by_path()["Total/A"]
    assert (a.inclusive_s, a.exclusive_s, a.calls) == (3.0, 3.0, 5)
