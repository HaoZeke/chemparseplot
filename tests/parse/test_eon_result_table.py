"""Saddle summaries from eOn jobs with self-contained result tables."""

import math

import pytest

from chemparseplot.basetypes import SpinID
from chemparseplot.parse.eon.saddle_search import parse_eon_saddle

pytestmark = pytest.mark.pure


def test_saddle_without_debug_log(tmp_path):
    (tmp_path / "config.ini").write_text("[Main]\njob = saddle_search\n")
    (tmp_path / "results.dat").write_text(
        "0 termination_reason\nSuccess termination_reason_text\n"
        "157 total_force_calls\n38 iterations\n"
        "-1.99520385e2 potential_energy_saddle\n"
        "-199.632814 potential_energy_reactant\n"
        "time_seconds 11.8157\n"
    )
    summary = parse_eon_saddle(tmp_path, SpinID(1, "singlet"))
    assert summary.success
    assert summary.barrier == pytest.approx(0.112429)
    assert summary.iter_steps == 38
    assert summary.pes_calls == 157
    assert summary.tot_time == pytest.approx(11.8157)
    assert math.isnan(summary.saddle_fmax)
    assert summary.method == "unspecified"


def test_incomplete_measurement_cannot_claim_a_barrier(tmp_path):
    (tmp_path / "results.dat").write_text(
        "0 termination_reason\n1 total_force_calls\n0 iterations\n"
        "0 potential_energy_saddle\n"
    )
    summary = parse_eon_saddle(tmp_path, SpinID(1, "singlet"))
    assert not summary.success
    assert math.isnan(summary.barrier)
    assert math.isnan(summary.init_energy)
    assert math.isnan(summary.tot_time)


def test_failed_job_preserves_status_without_a_log(tmp_path):
    (tmp_path / "results.dat").write_text("5 termination_reason\n")
    summary = parse_eon_saddle(tmp_path, SpinID(1, "singlet"))
    assert not summary.success
    assert summary.termination_status == "BAD_MAX_ITERATIONS"
