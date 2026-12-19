# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT

"""Parsers for ChemGP JSONL output formats.

ChemGP Rust examples produce JSONL files with method comparison data,
GP quality grids, and RFF approximation benchmarks. This module provides
structured parsing into typed containers for downstream plotting.

```{versionadded} 1.5.0
```
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from chemparseplot.parse.types import ParserAttrs


def _jsonl_records(path: str | Path):
    with open(path) as handle:
        for lineno, line in enumerate(handle, 1):
            text = line.strip()
            if not text:
                continue
            try:
                payload = json.loads(text)
            except json.JSONDecodeError as exc:
                msg = f"{path}:{lineno}: malformed JSON"
                raise ValueError(msg) from exc
            if not isinstance(payload, dict):
                msg = f"{path}:{lineno}: expected a JSON object"
                raise ValueError(msg)
            yield ParserAttrs(data=payload)


def _finite_float(value, key: str) -> float:
    if isinstance(value, bool) or value is None:
        msg = f"{key} must be a finite number"
        raise ValueError(msg)
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        msg = f"{key} must be a finite number"
        raise ValueError(msg) from exc
    if not math.isfinite(number):
        msg = f"{key} must be a finite number"
        raise ValueError(msg)
    return number


def _optional_finite(rec: ParserAttrs, key: str) -> float | None:
    if key not in rec or rec[key] is None:
        return None
    return _finite_float(rec[key], key)


def _required_int(value, key: str) -> int:
    number = _finite_float(value, key)
    if not number.is_integer():
        msg = f"{key} must be an integer"
        raise ValueError(msg)
    return int(number)


def _aligned(series, value, n_steps: int):
    if value is None and series is None:
        return None
    out = [] if series is None else series
    missing = n_steps - 1 - len(out)
    if missing > 0:
        out.extend([math.nan] * missing)
    out.append(math.nan if value is None else value)
    return out


@dataclass(frozen=True, slots=True)
class ComparisonRecord:
    """One optimizer-step record from a comparison JSONL."""

    method: str
    oracle_calls: int
    step: int | None = None
    energy: float | None = None
    force: float | None = None
    max_force: float | None = None

    @classmethod
    def from_mapping(cls, rec: ParserAttrs) -> ComparisonRecord:
        return cls(
            method=str(rec["method"]),
            oracle_calls=_required_int(rec["oracle_calls"], "oracle_calls"),
            step=(
                None
                if "step" not in rec or rec["step"] is None
                else _required_int(rec["step"], "step")
            ),
            energy=_optional_finite(rec, "energy"),
            force=_optional_finite(rec, "force"),
            max_force=_optional_finite(rec, "max_force"),
        )


@dataclass(slots=True)
class OptimizerTrace:
    """Single optimizer trace from a comparison JSONL.

    Attributes
    ----------
    method : str
        Optimizer name (e.g. ``"gp_minimize"``, ``"neb"``, ``"otgpd"``).
    steps : list[int]
        Step indices.
    oracle_calls : list[int]
        Cumulative oracle call counts.
    energies : list[float] | None
        Energy at each step, with NaN gaps when only some steps report energy.
    forces : list[float] | None
        Reported force norms (dimer: ``force``, NEB: ``max_force``), or None
        if the optimizer reports no forces.
    force_steps : list[int]
        Step indices corresponding to the measured forces. For a convergence
        plot use ``ax.plot(trace.force_steps, trace.forces)`` when forces exist.
    """

    method: str
    steps: list[int] = field(default_factory=list)
    oracle_calls: list[int] = field(default_factory=list)
    energies: list[float] | None = None
    forces: list[float] | None = None
    force_steps: list[int] = field(default_factory=list)

    def add_record(self, rec: ComparisonRecord) -> None:
        """Accumulate one typed optimizer record into the trace."""

        self.steps.append(rec.step if rec.step is not None else len(self.steps))
        self.oracle_calls.append(rec.oracle_calls)
        self.energies = _aligned(self.energies, rec.energy, len(self.steps))
        force_value = rec.force if rec.force is not None else rec.max_force
        if force_value is not None:
            if self.forces is None:
                self.forces = []
            self.forces.append(force_value)
            self.force_steps.append(self.steps[-1])


@dataclass(slots=True)
class ComparisonData:
    """Parsed optimizer comparison from a single JSONL file.

    Attributes
    ----------
    traces : dict[str, OptimizerTrace]
        Keyed by method name.
    summary : ParserAttrs | None
        Summary record if present.
    """

    traces: dict[str, OptimizerTrace] = field(default_factory=dict)
    summary: ParserAttrs | None = None

    def ensure_trace(self, method: str) -> OptimizerTrace:
        """Return the named optimizer trace, creating it if needed."""

        if method not in self.traces:
            self.traces[method] = OptimizerTrace(method=method)
        return self.traces[method]


def parse_comparison_jsonl(path: str | Path) -> ComparisonData:
    """Parse a ChemGP optimizer comparison JSONL file.

    Handles minimize, dimer, and NEB comparison formats. Each line is a
    JSON object with a ``method`` field (or ``summary: true``).

    Parameters
    ----------
    path
        Path to the JSONL file.

    Returns
    -------
    ComparisonData
        Parsed traces keyed by method name.
    """
    data = ComparisonData()
    for rec in _jsonl_records(path):
        if rec.get("summary"):
            data.summary = rec
            continue
        record = ComparisonRecord.from_mapping(rec)
        data.ensure_trace(record.method).add_record(record)
    return data


@dataclass(frozen=True, slots=True)
class RFFExactRecord:
    """Exact-GP benchmark reference record."""

    energy_mae: float
    gradient_mae: float

    @classmethod
    def from_mapping(cls, rec: ParserAttrs) -> RFFExactRecord:
        return cls(
            energy_mae=_finite_float(rec["energy_mae"], "energy_mae"),
            gradient_mae=_finite_float(rec["gradient_mae"], "gradient_mae"),
        )


@dataclass(frozen=True, slots=True)
class RFFApproxRecord:
    """One random-feature approximation benchmark record."""

    d_rff: int
    energy_mae_vs_true: float
    gradient_mae_vs_true: float
    energy_mae_vs_gp: float
    gradient_mae_vs_gp: float

    @classmethod
    def from_mapping(cls, rec: ParserAttrs) -> RFFApproxRecord:
        return cls(
            d_rff=_required_int(rec["d_rff"], "d_rff"),
            energy_mae_vs_true=_finite_float(
                rec["energy_mae_vs_true"], "energy_mae_vs_true"
            ),
            gradient_mae_vs_true=_finite_float(
                rec["gradient_mae_vs_true"], "gradient_mae_vs_true"
            ),
            energy_mae_vs_gp=_finite_float(rec["energy_mae_vs_gp"], "energy_mae_vs_gp"),
            gradient_mae_vs_gp=_finite_float(
                rec["gradient_mae_vs_gp"], "gradient_mae_vs_gp"
            ),
        )


@dataclass(slots=True)
class RFFQualityData:
    """Parsed RFF approximation quality data.

    Attributes
    ----------
    exact_energy_mae : float
        Exact GP energy MAE vs true surface.
    exact_gradient_mae : float
        Exact GP gradient MAE vs true surface.
    d_rff_values : list[int]
        RFF feature counts tested.
    energy_mae_vs_true : list[float]
        RFF energy MAE vs true surface.
    gradient_mae_vs_true : list[float]
        RFF gradient MAE vs true surface.
    energy_mae_vs_gp : list[float]
        RFF energy MAE vs exact GP.
    gradient_mae_vs_gp : list[float]
        RFF gradient MAE vs exact GP.
    """

    exact_energy_mae: float = 0.0
    exact_gradient_mae: float = 0.0
    d_rff_values: list[int] = field(default_factory=list)
    energy_mae_vs_true: list[float] = field(default_factory=list)
    gradient_mae_vs_true: list[float] = field(default_factory=list)
    energy_mae_vs_gp: list[float] = field(default_factory=list)
    gradient_mae_vs_gp: list[float] = field(default_factory=list)

    def add_exact_gp(self, rec: RFFExactRecord) -> None:
        """Store the exact-GP reference metrics."""

        self.exact_energy_mae = rec.energy_mae
        self.exact_gradient_mae = rec.gradient_mae

    def add_rff(self, rec: RFFApproxRecord) -> None:
        """Store one RFF approximation record."""

        self.d_rff_values.append(rec.d_rff)
        self.energy_mae_vs_true.append(rec.energy_mae_vs_true)
        self.gradient_mae_vs_true.append(rec.gradient_mae_vs_true)
        self.energy_mae_vs_gp.append(rec.energy_mae_vs_gp)
        self.gradient_mae_vs_gp.append(rec.gradient_mae_vs_gp)


def parse_rff_quality_jsonl(path: str | Path) -> RFFQualityData:
    """Parse a ChemGP RFF quality JSONL file.

    Parameters
    ----------
    path
        Path to the JSONL file.

    Returns
    -------
    RFFQualityData
        Parsed exact GP and RFF metrics.
    """
    data = RFFQualityData()
    for rec in _jsonl_records(path):
        kind = rec.get("type")
        if kind == "exact_gp":
            data.add_exact_gp(RFFExactRecord.from_mapping(rec))
        elif kind == "rff":
            data.add_rff(RFFApproxRecord.from_mapping(rec))
        elif kind is None:
            msg = "JSONL record missing type"
            raise ValueError(msg)
    return data


@dataclass(slots=True)
class GPQualityGrid:
    """GP quality grid data for a single training set size.

    Attributes
    ----------
    n_train : int
        Number of training points.
    nx : int
        Grid x resolution.
    ny : int
        Grid y resolution.
    x : list[list[float]]
        Grid x coordinates (ny x nx).
    y : list[list[float]]
        Grid y coordinates (ny x nx).
    true_e : list[list[float]]
        True energy on grid.
    gp_e : list[list[float]]
        GP predicted energy on grid.
    gp_var : list[list[float]]
        GP variance on grid.
    train_x : list[float]
        Training point x coordinates.
    train_y : list[float]
        Training point y coordinates.
    train_e : list[float]
        Training point energies.
    """

    n_train: int = 0
    nx: int = 0
    ny: int = 0
    x: list[list[float]] = field(default_factory=list)
    y: list[list[float]] = field(default_factory=list)
    true_e: list[list[float]] = field(default_factory=list)
    gp_e: list[list[float]] = field(default_factory=list)
    gp_var: list[list[float]] = field(default_factory=list)
    train_x: list[float] = field(default_factory=list)
    train_y: list[float] = field(default_factory=list)
    train_e: list[float] = field(default_factory=list)

    @classmethod
    def from_records(
        cls,
        *,
        n_train: int,
        meta: ParserAttrs,
        records: list[GPGridRecord],
        train_points: TrainingPointSet | None = None,
    ) -> GPQualityGrid:
        """Build a typed grid from JSONL records and parsed metadata."""

        nx = int(meta["nx"]) if "nx" in meta else 0
        ny = int(meta["ny"]) if "ny" in meta else 0
        if records and (nx < 1 or ny < 1):
            msg = f"grid metadata nx/ny missing for n_train={n_train}"
            raise ValueError(msg)
        grid = cls(n_train=n_train, nx=nx, ny=ny)
        blank = math.nan
        grid.x = [[blank] * nx for _ in range(ny)]
        grid.y = [[blank] * nx for _ in range(ny)]
        grid.true_e = [[blank] * nx for _ in range(ny)]
        grid.gp_e = [[blank] * nx for _ in range(ny)]
        grid.gp_var = [[blank] * nx for _ in range(ny)]

        for rec in records:
            if not (0 <= rec.ix < nx and 0 <= rec.iy < ny):
                msg = f"grid index ({rec.ix}, {rec.iy}) outside nx={nx}, ny={ny}"
                raise ValueError(msg)
            grid.x[rec.iy][rec.ix] = rec.x
            grid.y[rec.iy][rec.ix] = rec.y
            grid.true_e[rec.iy][rec.ix] = rec.true_e
            grid.gp_e[rec.iy][rec.ix] = rec.gp_e
            grid.gp_var[rec.iy][rec.ix] = rec.gp_var

        if train_points is not None:
            grid.train_x = list(train_points.x)
            grid.train_y = list(train_points.y)
            grid.train_e = list(train_points.e)
        return grid


@dataclass(frozen=True, slots=True)
class GPGridRecord:
    """One grid-sample record from the GP-quality JSONL."""

    ix: int
    iy: int
    x: float
    y: float
    true_e: float
    gp_e: float
    gp_var: float

    @classmethod
    def from_mapping(cls, rec: ParserAttrs) -> GPGridRecord:
        return cls(
            ix=_required_int(rec["ix"], "ix"),
            iy=_required_int(rec["iy"], "iy"),
            x=_finite_float(rec["x"], "x"),
            y=_finite_float(rec["y"], "y"),
            true_e=_finite_float(rec["true_e"], "true_e"),
            gp_e=_finite_float(rec["gp_e"], "gp_e"),
            gp_var=_finite_float(rec["gp_var"], "gp_var"),
        )


@dataclass(slots=True)
class TrainingPointSet:
    """Accumulated training points for a single ``n_train`` value."""

    x: list[float] = field(default_factory=list)
    y: list[float] = field(default_factory=list)
    e: list[float] = field(default_factory=list)

    def append(self, *, x: float, y: float, energy: float) -> None:
        self.x.append(x)
        self.y.append(y)
        self.e.append(energy)


@dataclass(frozen=True, slots=True)
class StationaryPoint:
    """A stationary point (minimum or saddle) on the PES."""

    kind: str  # "minimum" or "saddle"
    id: int
    x: float
    y: float
    energy: float


@dataclass(slots=True)
class GPQualityData:
    """Complete GP quality data from mb_gp_quality.jsonl.

    Attributes
    ----------
    meta : ParserAttrs
        Grid metadata (nx, ny, x_min, x_max, y_min, y_max).
    stationary : list[StationaryPoint]
        Minima and saddle points.
    grids : dict[int, GPQualityGrid]
        Grid data keyed by n_train.
    """

    meta: ParserAttrs = field(default_factory=ParserAttrs)
    stationary: list[StationaryPoint] = field(default_factory=list)
    grids: dict[int, GPQualityGrid] = field(default_factory=dict)


def parse_gp_quality_jsonl(path: str | Path) -> GPQualityData:
    """Parse a ChemGP GP quality JSONL file.

    Parameters
    ----------
    path
        Path to the JSONL file (e.g. ``mb_gp_quality.jsonl``).

    Returns
    -------
    GPQualityData
        Structured grid data with metadata and stationary points.
    """
    data = GPQualityData()
    train_points = defaultdict(TrainingPointSet)
    grid_records = defaultdict(list)

    for rec in _jsonl_records(path):
        t = rec.get("type")
        if t == "grid_meta":
            data.meta = rec
        elif t in ("minimum", "saddle"):
            data.stationary.append(
                StationaryPoint(
                    kind=t,
                    id=_required_int(rec["id"], "id"),
                    x=_finite_float(rec["x"], "x"),
                    y=_finite_float(rec["y"], "y"),
                    energy=_finite_float(rec["energy"], "energy"),
                )
            )
        elif t == "train_point":
            n = _required_int(rec["n_train"], "n_train")
            train_points[n].append(
                x=_finite_float(rec["x"], "x"),
                y=_finite_float(rec["y"], "y"),
                energy=_finite_float(rec["energy"], "energy"),
            )
        elif t == "grid":
            grid_records[_required_int(rec["n_train"], "n_train")].append(
                GPGridRecord.from_mapping(rec)
            )
        elif t is None:
            msg = "JSONL record missing type"
            raise ValueError(msg)

    for n_train, records in grid_records.items():
        data.grids[n_train] = GPQualityGrid.from_records(
            n_train=n_train,
            meta=data.meta,
            records=records,
            train_points=train_points.get(n_train),
        )

    return data
