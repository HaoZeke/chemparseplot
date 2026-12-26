"""Read the report of a spectral-instanton rate calculation.

``spectral-instanton rate``, ``scan`` and ``orbit`` print one JSON report. It
has a row for every temperature: the tunnelling factor ln κ, the parts of its
error bar, the calls of the surface and, where the configuration names the
reactants, absolute rate constants. :func:`read_rate_report` reads the report
into typed rows and keeps the whole document beside them.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pint import Quantity

from chemparseplot.units import Q_

#: Version of the report schema that this reader understands.
REPORT_SCHEMA = 1

#: Parts of the error bar of ln κ, in the order of the report.
BAR_PARTS = (
    "continuum_estimate",
    "determinant",
    "orbit",
    "roundoff",
    "symmetry",
    "interpolation",
    "products",
)

#: Fields on which the reports of one calculation agree.
_SHARED = ("system", "pes", "strictness", "kb_convention")

#: Units of the rate constants as the report names them, in the spelling of pint.
_RATE_UNITS = {"cm3/s": "cm**3/s", "1/s": "1/s"}


def _require(condition: Any, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _number(value: Any, what: str) -> float:
    _require(
        isinstance(value, (int, float)) and not isinstance(value, bool),
        f"{what} is not a number",
    )
    _require(math.isfinite(value), f"{what} is not finite")
    return float(value)


def _optional(value: Any, what: str) -> float | None:
    return None if value is None else _number(value, what)


def _count(value: Any, what: str) -> int:
    _require(
        isinstance(value, int) and not isinstance(value, bool) and value >= 0,
        f"{what} is not a count",
    )
    return value


def _table(value: Any, what: str) -> Mapping[str, Any]:
    _require(isinstance(value, Mapping), f"{what} is not a table")
    return value


@dataclass(frozen=True)
class RateConstant:
    """A rate constant with its error bars.

    ``ln_value`` is the natural logarithm of the constant in ``unit``, the unit
    as the report names it. ``bar`` is the estimated error of that logarithm, of
    the approximation as well as of the calculation. It is ``None`` where the
    report measures no approximation, as for the harmonic rate.
    ``numerical_bar`` is the error of the calculation alone. ``value``,
    ``lower`` and ``upper`` are NaN where the report leaves them empty: the ends
    of a constant without a ``bar``, and what binary64 cannot hold.
    """

    value: Quantity
    lower: Quantity
    upper: Quantity
    ln_value: float
    bar: float | None
    numerical_bar: float
    unit: str


@dataclass(frozen=True)
class RowRateConstants:
    """The rate constants of one temperature.

    ``recommended`` follows the rate that the report recommends for the row and
    is the one to use. ``plain_instanton`` is the usual instanton rate of one
    orbit, the one to compare with published instanton rates. Either is ``None``
    where the row has no such rate. ``harmonic_tst`` is the harmonic
    transition-state rate, without tunnelling.
    """

    unit: str
    harmonic_tst: RateConstant
    recommended: RateConstant | None
    plain_instanton: RateConstant | None


@dataclass(frozen=True)
class Recommendation:
    """The rate that the program recommends at one temperature, and why."""

    formula: str
    ln_kappa: float
    bar: float | None
    reason: str


@dataclass(frozen=True)
class RateRow:
    """One temperature of a rate report.

    ``bar`` is the total error bar of ``ln_kappa`` and ``bar_parts`` holds the
    parts the report gives, by their names in :data:`BAR_PARTS`. ``hvp_parts``
    splits the Hessian-vector products into those of the saddle, the orbit and
    the determinant. ``rate_constant`` has the rate constants where the
    configuration names the reactants. A refused row has no ``ln_kappa`` and
    says why in ``refusal``. ``raw`` is the row as the report has it.
    """

    temperature: Quantity
    status: str
    formula: str | None
    ln_kappa: float | None
    bar: float | None
    bar_parts: Mapping[str, float]
    forces: int
    hvps: int
    hvp_parts: Mapping[str, int]
    wall: Quantity
    recommended: Recommendation | None
    rate_constant: RowRateConstants | None
    refusal: str | None
    raw: Mapping[str, Any]


@dataclass(frozen=True)
class RateReport:
    """A report of ``spectral-instanton``.

    ``crossover`` is the crossover temperature where the report has one.
    ``raw`` is the whole document, for the fields that have no attribute here.
    """

    command: str
    system: str
    pes: str
    strictness: str
    kb_convention: str
    crate_version: str
    git_sha: str
    crossover: Quantity | None
    rows: tuple[RateRow, ...]
    raw: Mapping[str, Any]

    def rated(self) -> tuple[RateRow, ...]:
        """Rows that have a tunnelling factor."""
        return tuple(row for row in self.rows if row.ln_kappa is not None)


def _rate_constant(table: Any, unit: str, what: str) -> RateConstant:
    table = _table(table, what)

    def end(key: str) -> Quantity:
        value = table.get(key)
        number = math.nan if value is None else _number(value, f"{what} {key}")
        return Q_(number, _RATE_UNITS[unit])

    bar = _optional(table.get("bar"), f"the bar of {what}")
    numerical = _number(table.get("numerical_bar"), f"the numerical bar of {what}")
    _require(numerical >= 0 and (bar is None or bar >= 0), f"a bar of {what} is negative")
    return RateConstant(
        value=end("value"),
        lower=end("lower"),
        upper=end("upper"),
        ln_value=_number(table.get("ln_value"), f"the logarithm of {what}"),
        bar=bar,
        numerical_bar=numerical,
        unit=unit,
    )


def _rate_constants(table: Any, what: str) -> RowRateConstants:
    table = _table(table, f"the rate constants of {what}")
    unit = table.get("unit")
    _require(
        unit in _RATE_UNITS,
        f"the rate constants of {what} have the unknown unit {unit!r}",
    )

    def constant(key: str, name: str) -> RateConstant | None:
        if table.get(key) is None:
            return None
        return _rate_constant(table[key], unit, f"the {name} constant of {what}")

    harmonic = constant("harmonic_tst", "harmonic")
    _require(harmonic is not None, f"{what} has rate constants without the harmonic one")
    return RowRateConstants(
        unit=unit,
        harmonic_tst=harmonic,
        recommended=constant("recommended", "recommended"),
        plain_instanton=constant("plain_instanton", "plain instanton"),
    )


def _row(row: Any, index: int) -> RateRow:
    what = f"row {index}"
    row = _table(row, what)
    kelvin = _number(row.get("temperature_k"), f"the temperature of {what}")
    _require(kelvin > 0, f"the temperature of {what} is not positive")
    what = f"the row at {kelvin:g} K"
    status = row.get("status")
    _require(isinstance(status, str), f"{what} has no status")
    bars = _table(row.get("stopping_bar"), f"the error bar of {what}")
    parts = {
        part: _number(bars[part], f"the {part} share of {what}")
        for part in BAR_PARTS
        if bars.get(part) is not None
    }
    _require(
        all(share >= 0 for share in parts.values()),
        f"{what} has a negative share of its error bar",
    )
    calls = _table(row.get("evaluations"), f"the evaluations of {what}")
    recommended = row.get("recommended")
    if recommended is not None:
        recommended = _table(recommended, f"the recommendation of {what}")
        recommended = Recommendation(
            formula=str(recommended.get("formula")),
            ln_kappa=_number(
                recommended.get("ln_kappa"), f"the recommended ln κ of {what}"
            ),
            bar=_optional(recommended.get("bar"), f"the recommended bar of {what}"),
            reason=str(recommended.get("reason", "")),
        )
    constants = row.get("rate_constant")
    if constants is not None:
        constants = _rate_constants(constants, what)
    refusal = row.get("refusal")
    if refusal is not None:
        refusal = _table(refusal, f"the refusal of {what}")
        refusal = f"{refusal.get('kind')}: {refusal.get('reason')}"
    ln_kappa = _optional(row.get("ln_kappa"), f"ln κ of {what}")
    _require(
        ln_kappa is not None or refusal is not None,
        f"{what} has neither a rate nor a refusal",
    )
    formula = row.get("formula")
    return RateRow(
        temperature=Q_(kelvin, "kelvin"),
        status=status,
        formula=None if formula is None else str(formula),
        ln_kappa=ln_kappa,
        bar=_optional(bars.get("total"), f"the error bar of {what}"),
        bar_parts=parts,
        forces=_count(calls.get("forces"), f"the forces of {what}"),
        hvps=_count(calls.get("hvps"), f"the Hessian-vector products of {what}"),
        hvp_parts={
            part: _count(calls[f"{part}_hvps"], f"the {part} products of {what}")
            for part in ("saddle", "orbit", "determinant")
            if calls.get(f"{part}_hvps") is not None
        },
        wall=Q_(_number(row.get("wall_seconds"), f"the wall time of {what}"), "second"),
        recommended=recommended,
        rate_constant=constants,
        refusal=refusal,
        raw=row,
    )


def read_rate_report(source: str | Path | Mapping[str, Any]) -> RateReport:
    """Read a report that ``spectral-instanton`` printed with ``--format json``.

    ``source`` is the path of the report, or the document itself as a mapping.
    A report of another schema version is refused, and so is a row without a
    positive temperature, with a number that is not finite, or with neither a
    rate nor a refusal.

    ```{versionadded} 1.21.0
    ```
    """
    if isinstance(source, Mapping):
        document = source
    else:
        document = json.loads(Path(source).read_text(encoding="utf-8"))
    document = _table(document, "the report")
    version = document.get("schema_version")
    _require(
        version == REPORT_SCHEMA,
        f"the report has schema {version!r}; this reader understands {REPORT_SCHEMA}",
    )
    results = document.get("results")
    _require(isinstance(results, list), "the report has no list of results")
    provenance = _table(document.get("provenance"), "the provenance of the report")
    crossover = document.get("crossover")
    kelvin = (
        None
        if crossover is None
        else _table(crossover, "the crossover").get("temperature_k")
    )
    return RateReport(
        command=str(document.get("command")),
        system=str(document.get("system")),
        pes=str(document.get("pes")),
        strictness=str(document.get("strictness")),
        kb_convention=str(document.get("kb_convention")),
        crate_version=str(provenance.get("crate_version")),
        git_sha=str(provenance.get("git_sha")),
        crossover=(
            None
            if kelvin is None
            else Q_(_number(kelvin, "the crossover temperature"), "kelvin")
        ),
        rows=tuple(_row(row, index) for index, row in enumerate(results)),
        raw=document,
    )


def merge_rate_reports(reports: Iterable[RateReport]) -> RateReport:
    """Join reports of one calculation into one, with their rows in the order given.

    A run that keeps its orbits in a corpus stores one report with one row
    beside each orbit. This function puts those rows into one report again, so
    that a plot of a report shows the whole run. Reports that differ in the
    system, the surface, the strictness or the convention for the Boltzmann
    constant are refused.

    ``command``, ``crate_version`` and ``git_sha`` name every value the reports
    have, once each and separated by commas. The crossover temperature is that
    of the first report that has one. ``raw`` is the document of the first
    report with the rows of all.

    ```{versionadded} 1.21.0
    ```
    """
    reports = tuple(reports)
    _require(reports, "there is no report to join")
    first = reports[0]
    for name in _SHARED:
        values = sorted({getattr(report, name) for report in reports})
        _require(len(values) == 1, f"the reports differ in {name}: {', '.join(values)}")

    def every(name: str) -> str:
        return ", ".join(dict.fromkeys(getattr(report, name) for report in reports))

    rows = tuple(row for report in reports for row in report.rows)
    return RateReport(
        command=every("command"),
        system=first.system,
        pes=first.pes,
        strictness=first.strictness,
        kb_convention=first.kb_convention,
        crate_version=every("crate_version"),
        git_sha=every("git_sha"),
        crossover=next(
            (report.crossover for report in reports if report.crossover is not None),
            None,
        ),
        rows=rows,
        raw={**first.raw, "results": [row.raw for row in rows]},
    )
