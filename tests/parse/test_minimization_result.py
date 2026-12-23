# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT
"""Tests for eOn minimization result parsing."""

import pytest

from chemparseplot.parse.eon.minimization import min_e_result


def test_min_e_result_reads_good_run(tmp_path):
    results = tmp_path / "results.dat"
    results.write_text("GOOD termination_reason\n-12.345 potential_energy\n")
    assert min_e_result(tmp_path) == -12.345


def test_min_e_result_returns_none_for_missing_file(tmp_path):
    assert min_e_result(tmp_path) is None


def test_min_e_result_returns_none_for_failed_run(tmp_path):
    results = tmp_path / "results.dat"
    results.write_text("BAD termination_reason\n-12.345 potential_energy\n")
    assert min_e_result(tmp_path) is None


@pytest.mark.parametrize(
    ("number", "name", "expected"),
    [(0, "GOOD", -1.2345e-05), (1, "FAIL_MAX_ITERATIONS", None)],
)
def test_min_e_result_reads_the_numbered_status(tmp_path, number, name, expected):
    # The layout of the 3.x clients.
    (tmp_path / "results.dat").write_text(
        f"{number} termination_reason\n"
        f"{name} termination_reason_text\n"
        "minimization job_type\n"
        "lj potential_type\n"
        "23 total_force_calls\n"
        "-1.234500000000e-05 potential_energy\n"
        "3.100000000000e-02 time_seconds\n"
    )
    assert min_e_result(tmp_path) == expected


@pytest.mark.parametrize(
    "text",
    [
        "-12.345 potential_energy\n",
        "GOOD termination_reason\n",
        "GOOD termination_reason\nlow potential_energy\n",
    ],
)
def test_min_e_result_refuses_an_incomplete_table(tmp_path, text):
    (tmp_path / "results.dat").write_text(text)
    with pytest.raises(ValueError, match="minimization result"):
        min_e_result(tmp_path)
