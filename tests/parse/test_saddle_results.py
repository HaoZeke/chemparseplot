# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT

"""Focused tests for eOn saddle ``results.dat`` parsing."""

from pathlib import Path

import pytest

pytestmark = pytest.mark.pure


def test_read_results_dat_success(tmp_path: Path):
    from chemparseplot.parse.eon.saddle_search import _read_results_dat

    (tmp_path / "results.dat").write_text(
        "0 termination_reason\n"
        "100 total_force_calls\n"
        "50 iterations\n"
        "-123.450000 potential_energy_saddle\n"
    )

    result = _read_results_dat(tmp_path)

    assert result is not None
    assert result.termination_status == "GOOD"
    assert result.pes_calls == 100
    assert result.iter_steps == 50
    assert result.saddle_energy == pytest.approx(-123.45)
    assert result.terminal_only is False


def test_read_results_dat_failure_status_only(tmp_path: Path):
    from chemparseplot.parse.eon.saddle_search import _read_results_dat

    (tmp_path / "results.dat").write_text("5 termination_reason\n")

    result = _read_results_dat(tmp_path)

    assert result is not None
    assert result.termination_status == "BAD_MAX_ITERATIONS"
    assert result.terminal_only is True
    assert result.pes_calls is None


@pytest.mark.parametrize(
    ("code", "name", "description"),
    [
        (19, "OPTIMIZER_ERROR", "Optimizer error."),
        (20, "DIMER_LOST_MODE", "Dimer lost mode"),
        (21, "DIMER_RESTORED_BEST", "Dimer restored best"),
        (22, "BAD_ARTN_ERROR", "ARTn error"),
        (23, "KNOWN_SADDLE", "Climb reached a known saddle"),
        (24, "UNKNOWN", "Unknown status"),
    ],
)
def test_the_reason_a_search_stopped_has_a_name(tmp_path, code, name, description):
    from chemparseplot.parse.eon.saddle_search import (
        EONSaddleStatus,
        _read_results_dat,
    )

    (tmp_path / "results.dat").write_text(f"{code} termination_reason\n")
    assert _read_results_dat(tmp_path).termination_status == name
    assert EONSaddleStatus.from_value(code).description == description
