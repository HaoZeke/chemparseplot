# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT

"""Parsers for QMCPACK output: timers, scalar tables, blocking and run records."""

from chemparseplot.parse.qmcpack.blocking import BlockingResult, reblock
from chemparseplot.parse.qmcpack.records import (
    RunRecord,
    ScalingSeries,
    read_run_records,
    scaling_series,
    timer_series,
)
from chemparseplot.parse.qmcpack.scalars import (
    ScalarSeries,
    parse_dmc_dat,
    parse_scalar_dat,
)
from chemparseplot.parse.qmcpack.timers import (
    TimerDelta,
    TimerNode,
    diff_timers,
    parse_timer_text,
    parse_timer_xml,
    read_timers,
)

__all__ = [
    "BlockingResult",
    "RunRecord",
    "ScalarSeries",
    "ScalingSeries",
    "TimerDelta",
    "TimerNode",
    "diff_timers",
    "parse_dmc_dat",
    "parse_scalar_dat",
    "parse_timer_text",
    "parse_timer_xml",
    "read_run_records",
    "read_timers",
    "reblock",
    "scaling_series",
    "timer_series",
]
