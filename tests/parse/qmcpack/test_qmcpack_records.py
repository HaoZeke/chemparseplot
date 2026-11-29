# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT
"""JSON-lines run records and the scaling reduction over repeats.

The records are synthetic: written here with round numbers so the expected
speedups can be read off.
"""

import json

import numpy as np
import pytest

from chemparseplot.parse.qmcpack import (
    RunRecord,
    read_run_records,
    scaling_series,
    timer_series,
)

pytestmark = pytest.mark.pure


def rec(nodes, wall, *, case="nio", layout="24x8", walkers=1536, timers=None, **kw):
    return {
        "case": case,
        "layout": layout,
        "walkers": walkers,
        "crowds": 8,
        "nodes": nodes,
        "wall_s": wall,
        "energy": -2969.6,
        "energy_err": 0.3,
        "timers": timers or {},
        **kw,
    }


def write(tmp_path, rows):
    f = tmp_path / "runs.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return f


def test_fields_and_types(tmp_path):
    f = write(
        tmp_path,
        [
            rec(1, 100.0, timers={"DMCBatched": 80, "Startup": 5.5}, host="dropped"),
            {**rec(2, 55.0), "energy": None, "energy_err": None, "timers": None},
        ],
    )
    a, b = read_run_records(f)
    assert a == RunRecord(
        case="nio",
        layout="24x8",
        walkers=1536,
        crowds=8,
        nodes=1,
        wall_s=100.0,
        energy=-2969.6,
        energy_err=0.3,
        timers={"DMCBatched": 80.0, "Startup": 5.5},
    )
    assert isinstance(a.walkers, int)
    assert isinstance(a.timers["DMCBatched"], float)
    assert (b.energy, b.energy_err, b.timers) == (None, None, {})


def test_blank_lines_are_skipped(tmp_path):
    f = tmp_path / "runs.jsonl"
    f.write_text("\n" + json.dumps(rec(1, 1.0)) + "\n\n" + json.dumps(rec(2, 1.0)) + "\n")
    assert [r.nodes for r in read_run_records(f)] == [1, 2]


@pytest.mark.parametrize(
    ("line", "match"),
    [
        ("{not json", r"runs\.jsonl:2: not JSON"),
        ("[1, 2]", r"runs\.jsonl:2: a record is a JSON object, got list"),
        ('{"case": "a", "layout": "1x1", "walkers": 4}', r":2: record lacks \['crowds'"),
        (json.dumps({**rec(1, 1.0), "timers": [1]}), r":2: timers is an object"),
    ],
)
def test_a_bad_line_is_named(tmp_path, line, match):
    f = tmp_path / "runs.jsonl"
    f.write_text(json.dumps(rec(1, 1.0)) + "\n" + line + "\n")
    with pytest.raises(ValueError, match=match):
        read_run_records(f)


def test_an_empty_file_is_an_error(tmp_path):
    f = tmp_path / "runs.jsonl"
    f.write_text("\n")
    with pytest.raises(ValueError, match="holds no run record"):
        read_run_records(f)


def records(tmp_path, rows):
    return read_run_records(write(tmp_path, rows))


def test_strong_scaling_over_repeats(tmp_path):
    rs = records(
        tmp_path,
        [rec(1, 90.0), rec(1, 110.0), rec(2, 50.0), rec(2, 62.5), rec(4, 40.0)],
    )
    (s,) = scaling_series(rs, kind="strong")
    assert (s.case, s.layout, s.kind, s.label) == ("nio", "24x8", "strong", "nio 24x8")
    assert s.nodes.tolist() == [1, 2, 4]
    assert s.repeats.tolist() == [2, 2, 1]
    np.testing.assert_allclose(s.wall_s, [100.0, 56.25, 40.0])
    np.testing.assert_allclose(s.wall_sd, [np.std([90, 110], ddof=1), 8.8388347648, 0.0])
    # per-run ratios against the mean baseline of 100 s
    np.testing.assert_allclose(s.speedup, [np.mean([100 / 90, 100 / 110]), 1.8, 2.5])
    np.testing.assert_allclose(s.speedup_sd[1], np.std([2.0, 1.6], ddof=1))
    assert s.speedup_sd[2] == 0.0
    np.testing.assert_allclose(s.efficiency, s.speedup / [1, 2, 4])
    np.testing.assert_allclose(s.efficiency_sd, s.speedup_sd / [1, 2, 4])


def test_weak_scaling_efficiency_is_the_time_ratio(tmp_path):
    rs = records(
        tmp_path,
        [
            rec(2, 100.0, walkers=512),
            rec(4, 125.0, walkers=1024),
            rec(8, 200.0, walkers=2048),
        ],
    )
    (s,) = scaling_series(rs, kind="weak")
    np.testing.assert_allclose(s.efficiency, [1.0, 0.8, 0.5])
    np.testing.assert_allclose(s.speedup, [1.0, 1.6, 2.0])


def test_series_split_by_case_and_layout(tmp_path):
    rs = records(
        tmp_path,
        [
            rec(1, 10.0),
            rec(2, 5.0),
            rec(1, 12.0, layout="8x24"),
            rec(1, 99.0, case="co2"),
        ],
    )
    assert [s.label for s in scaling_series(rs)] == ["nio 24x8", "nio 8x24", "co2 24x8"]
    assert [s.label for s in scaling_series(rs, case="co2")] == ["co2 24x8"]


def test_scaling_refuses_an_unknown_kind_and_an_empty_selection(tmp_path):
    rs = records(tmp_path, [rec(1, 10.0)])
    with pytest.raises(ValueError, match="kind is one of"):
        scaling_series(rs, kind="amdahl")
    with pytest.raises(ValueError, match="no run record to scale for case 'h2o'"):
        scaling_series(rs, case="h2o")


def test_timer_series_against_walkers(tmp_path):
    rs = records(
        tmp_path,
        [
            rec(1, 1.0, walkers=128, timers={"J2": 2.0, "Det": 1.0}),
            rec(1, 1.0, walkers=128, timers={"J2": 4.0}),
            rec(1, 1.0, walkers=64, timers={"J2": 1.0}),
            rec(1, 1.0, walkers=64, layout="8x24", timers={"J2": 9.0}),
            rec(1, 1.0, walkers=256),
        ],
    )
    got = timer_series(rs, "J2")
    assert list(got) == ["24x8", "8x24"]
    w, mean, sd = got["24x8"]
    assert w.tolist() == [64, 128]
    np.testing.assert_allclose(mean, [1.0, 3.0])
    np.testing.assert_allclose(sd, [0.0, np.sqrt(2.0)])
    assert list(timer_series(rs, "Det")) == ["24x8"]
    assert timer_series(rs, "absent") == {}
