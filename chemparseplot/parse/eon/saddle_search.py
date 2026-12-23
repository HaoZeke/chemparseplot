import gzip
import logging
import os
import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np

from chemparseplot import please_cite
from chemparseplot.basetypes import DimerOpt, MolGeom, SaddleMeasure, SpinID

try:
    from rgpycrumbs.parsers.bless import BLESS_LOG
    from rgpycrumbs.parsers.common import _NUM
    from rgpycrumbs.search.helpers import tail
except ImportError:
    BLESS_LOG = _NUM = tail = None

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class EonSaddleResults:
    """Parsed subset of ``results.dat`` needed for saddle post-processing."""

    termination_status: str
    pes_calls: int | None = None
    iter_steps: int | None = None
    saddle_energy: float | None = None
    reactant_energy: float | None = None
    time_seconds: float | None = None

    @property
    def terminal_only(self) -> bool:
        return (
            self.pes_calls is None
            and self.iter_steps is None
            and self.saddle_energy is None
        )


class EONSaddleStatus(Enum):
    """Status codes returned by eOn saddle point searches.

    ```{versionadded} 0.0.3
    ```
    """

    # See the Status enum in MinModeSaddleSearch.h for the ordering. ARTn
    # searches (ARTnSaddleSearch.h) use the codes of that enum and add 22.
    # (numerical_status, descriptive_string)
    GOOD = 0, "Success"
    INIT = 1, "Initial"  # Should never show up, before run
    BAD_NO_CONVEX = 2, "Initial displacement unable to reach convex region"
    BAD_HIGH_ENERGY = 3, "Barrier too high"
    BAD_MAX_CONCAVE_ITERATIONS = 4, "Too many iterations in concave region"
    BAD_MAX_ITERATIONS = 5, "Too many iterations"
    BAD_NOT_CONNECTED = 6, "Saddle is not connected to initial state"
    BAD_PREFACTOR = 7, "Prefactors not within window"
    BAD_HIGH_BARRIER = 8, "Energy barrier not within window"
    BAD_MINIMA = 9, "Minimizations from saddle did not converge"
    FAILED_PREFACTOR = 10, "Hessian calculation failed"
    POTENTIAL_FAILED = 11, "Potential failed"
    NONNEGATIVE_ABORT = 12, "Nonnegative initial mode, aborting"
    NONLOCAL_ABORT = 13, "Nonlocal abort"
    NEGATIVE_BARRIER = 14, "Negative barrier detected"
    BAD_MD_TRAJECTORY_TOO_SHORT = 15, "No reaction found during MD trajectory"
    BAD_NO_NEGATIVE_MODE_AT_SADDLE = (
        16,
        "Converged to stationary point with zero negative modes",
    )
    BAD_NO_BARRIER = 17, "No forward barrier was found along minimized band"
    ZEROMODE_ABORT = 18, "Zero mode abort."
    OPTIMIZER_ERROR = 19, "Optimizer error."
    DIMER_LOST_MODE = 20, "Dimer lost mode"
    DIMER_RESTORED_BEST = 21, "Dimer restored best"
    BAD_ARTN_ERROR = 22, "ARTn error"
    KNOWN_SADDLE = 23, "Climb reached a known saddle"
    UNKNOWN = -1, "Unknown status"

    def __new__(cls, value, description):
        obj = object.__new__(cls)
        obj._value_ = value
        obj.description = description
        return obj

    @classmethod
    def from_value(cls, value):
        for member in cls:
            if member.value == value:
                return member
        return cls.UNKNOWN


def extract_saddle_gprd(log: list[str]):
    """Extract saddle point geometry from GPRD log lines.

    ```{versionadded} 0.0.3
    ```
    """
    logdata = [BLESS_LOG.search(x).group("logdata").strip() for x in log]
    numdat = []
    for line in logdata:
        if line.isdigit() or (line.startswith("-") and line[1:].isdigit()):
            numdat.append(float(line))
        if _NUM.match(line):
            numdat.append(np.array(_NUM.findall(line), dtype=float))
    # TODO(rg): There's got to be a cleaner way..
    # assert len(numdat) == 3, f"numdat: {numdat} for log:\n{log}"
    return MolGeom(pos=numdat[0], energy=numdat[1], forces=numdat[2])


def _read_results_dat(eresp: Path) -> EonSaddleResults | None:
    """Reads and parses the results.dat file.

    Args:
        eresp: Path to the eOn results directory.

    Returns:
        Parsed results data, or ``None`` if the file does not exist.
    """
    respth = eresp / "results.dat"
    if not respth.exists():
        return None

    # eOn writes value first for result fields and key first for timings.
    data = {}
    for line in respth.read_text().splitlines():
        fields = line.split()
        match fields:
            case ["time_seconds", value]:
                data["time_seconds"] = value
            case [value, key]:
                data[key] = value

    try:
        status = EONSaddleStatus.from_value(int(data["termination_reason"]))
        if status != EONSaddleStatus.GOOD:
            return EonSaddleResults(termination_status=status.name)

        return EonSaddleResults(
            termination_status=status.name,
            pes_calls=int(data["total_force_calls"]),
            iter_steps=int(data["iterations"]),
            saddle_energy=float(data["potential_energy_saddle"]),
            reactant_energy=(
                float(data["potential_energy_reactant"])
                if "potential_energy_reactant" in data
                else None
            ),
            time_seconds=float(data["time_seconds"]) if "time_seconds" in data else None,
        )
    except (ValueError, KeyError) as exc:
        msg = f"Invalid or missing saddle result in {respth}: {exc}"
        raise ValueError(msg) from exc


def _tail_lines(path: Path, n: int) -> list[str] | None:
    """Last ``n`` lines, or None when the file cannot be read.

    Uses ``rgpycrumbs`` ``tail`` when that package is installed. Otherwise
    reads the gzip or plain file with the standard library so a missing
    optional dependency does not crash the log search.
    """
    try:
        if tail is not None:
            return tail(path, n)
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as handle:
            lines = handle.readlines()
        if n <= 0:
            return []
        return [line.rstrip("\r\n") for line in lines[-n:]]
    except (OSError, UnicodeDecodeError):
        return None


def _find_log_file(eresp: Path) -> Path | None:
    """Finds the most recent, valid log file within the eOn results directory.

    Args:
        eresp: Path to the eOn results directory.

    Returns:
        Path to the chosen log file, or None if no suitable log file is found.
    """
    log_files = list(eresp.glob("*.log.gz"))
    if not log_files:
        log.warning("*.log.gz not found for %s", eresp)
        return None

    # Sort log files by modification time (most recent first)
    log_files.sort(key=os.path.getmtime, reverse=True)

    for f in log_files:
        last_lines = _tail_lines(f, 5)  # Get the last 5 lines
        if not last_lines:  # if tail fails, move onto next file.
            continue
        fcheck = [x for x in last_lines if "Fail" in x]
        if not fcheck:  # If "Fail" is NOT in any of the last 5 lines
            return f

    log.warning("No valid log files found in %s", eresp)
    return None


def _extract_total_time(log_data: list[str]) -> float:
    """Extracts the total run time from the log data.

    Args:
        log_data: A list of strings representing the lines of the log file.

    Returns:
        The total run time in seconds as a float, or 0.0 if not found.
    """
    try:
        tot_time = float(
            re.search(
                r"INFO] real\s*(?P<realtime>\d*\.+\d*)",
                " ".join(log_data[-5:]),
            ).group("realtime")
        )
    except (AttributeError, TypeError):
        tot_time = 0.0
    return tot_time


def _extract_initial_energy(log_data: list[str]) -> float:
    """Extracts the initial energy from the log data.

    Args:
        log_data: A list of strings representing the lines of the log file.

    Returns:
        The initial energy as a float, or None if not found.
    """
    start_saddle_line = next(
        (line for line in log_data if "Saddle point search started from" in line), None
    )
    if start_saddle_line:
        init_energy = float(
            re.search(
                r"Saddle point search started from reactant with energy (-?\d+\.\d+) eV.",
                start_saddle_line,
            ).group(1)
        )
        return init_energy
    return None


def _extract_saddle_info(
    log_data: list[str], eresp: Path, *, is_gprd: bool
) -> tuple[float, str]:
    """Extracts saddle point information (saddle_fmax and method) from the log data.

    Args:
        log_data: A list of strings representing the lines of the log file.
        eresp: Path to the eOn results directory.
        is_gprd: Boolean flag indicating whether the GPRD method was used.

    Returns:
        A tuple containing:
        - saddle_fmax: The maximum force at the saddle point.
    """
    start_line = next(
        (i + 1 for i, line in enumerate(log_data) if "Elapsed time" in line), None
    )
    end_line = next(
        (
            i - 1
            for i, line in enumerate(log_data)
            if "timing information" in line.strip()
        ),
        None,
    )

    if (
        is_gprd
        and start_line is not None
        and end_line is not None
        and BLESS_LOG is not None
        and _NUM is not None
    ):
        saddle = extract_saddle_gprd(log_data[start_line:end_line])
        saddle_fmax = np.abs(np.max(saddle.forces))
    elif not is_gprd:
        try:
            # Expected header: Step, Step Size, Delta E, ||Force||
            # ||Force|| is the 5th element (index 4)
            saddle_fmax = float(
                (eresp / "client_spdlog.log")
                .read_text()
                .strip()
                .split("\n")[-5:][0]
                .split()[4]
            )
        except (FileNotFoundError, IndexError):
            saddle_fmax = 0.0
    else:
        saddle_fmax = 0.0

    return saddle_fmax


_EXPLICIT_STATUSES = {
    "explicitlySet",
    "layeredOverride",
    "mutatedMidRun",
    "deprecatedAlias",
}

# Canonical rgconf enum -> legacy eOn token stored on DimerOpt.
_SADDLE_DISPLAY = {
    "gprDimer": "gprdimer",
    "dimer": "dimer",
    "improvedDimer": "improved_dimer",
    "lanczos": "lanczos",
    "davidson": "davidson",
    "artn": "artn",
    "sella": "sella",
    "exactHessian": "exact_hessian",
}

_OPTIMIZER_DISPLAY = {
    "steepestDescent": "sd",
    "quickMin": "qm",
    "lbfgs": "lbfgs",
    "cg": "cg",
    "fire": "fire",
    "fire2": "fire2",
}

_DIMER_FAMILY = {"dimer", "improvedDimer"}


def _is_explicit(slot: object) -> bool:
    return isinstance(slot, dict) and slot.get("status") in _EXPLICIT_STATUSES


def _resolution_fields(detailed: dict) -> dict:
    """Accept a flat slot map or the wrapped ``{"fields": ...}`` payload."""
    fields = detailed.get("fields")
    if isinstance(fields, dict) and (
        not fields
        or any(isinstance(slot, dict) and "status" in slot for slot in fields.values())
    ):
        return fields
    return detailed


def _optimizer_label(slot: object, fallback: str) -> str:
    if not isinstance(slot, dict) or not _is_explicit(slot):
        return fallback
    value = slot.get("value")
    if not isinstance(value, str) or not value:
        return fallback
    return _OPTIMIZER_DISPLAY.get(value, value)


def _import_rgconf():
    """Import rgconf via rgpycrumbs ensure_import (uv / AUTO_DEPS), then normal import."""
    try:
        from rgpycrumbs.api import ensure_import

        return ensure_import("rgconf")
    except ImportError:
        pass
    try:
        import rgconf
    except ImportError as exc:
        msg = (
            "rgconf>=0.6.0 is required to parse eOn config.ini files. "
            "Install with: pip install 'rgconf>=0.6.0' "
            "(or set RGPKGS_AUTO_DEPS=1 so rgpycrumbs ensure_import stages it via uv)."
        )
        raise ImportError(msg) from exc
    return rgconf


def _without_debug_movies(text: str) -> str:
    """Keep rgconf line numbers intact when reading legacy movie output settings."""
    lines = text.splitlines(keepends=True)
    debug = False
    for index, line in enumerate(lines):
        if section := re.match(r"\s*\[([^]]+)\]", line):
            debug = section[1].strip().casefold() == "debug"
        elif debug and re.match(r"\s*write_movies(?:_interval)?\s*=", line, re.I):
            lines[index] = "\n"
    return "".join(lines)


def _get_methods(eresp: Path) -> DimerOpt:
    ini_path = eresp / "config.ini"
    if not ini_path.is_file():
        return DimerOpt(saddle="unspecified", rot="n/a", trans="n/a")
    rgconf = _import_rgconf()
    source = ini_path.read_text(encoding="utf-8")
    try:
        detailed = rgconf.resolve_ini_detailed("eonLegacyIni", source, str(ini_path))
    except ValueError as exc:
        # Some schemas lack the movie writer settings. Neither selects an estimator.
        if not re.search(
            r"\[Debug\] write_movies(?:_interval)?: unknown parameter", str(exc), re.I
        ):
            raise
        detailed = rgconf.resolve_ini_detailed(
            "eonLegacyIni", _without_debug_movies(source), str(ini_path)
        )
    fields = _resolution_fields(detailed)
    method_slot = fields.get("saddleSearch.estimator")
    if not _is_explicit(method_slot):
        return DimerOpt(saddle="unspecified", rot="n/a", trans="n/a")
    canonical = method_slot.get("value") if isinstance(method_slot, dict) else None
    if not isinstance(canonical, str) or canonical not in _SADDLE_DISPLAY:
        errmsg = f"Unrecognized saddle min_mode_method: {canonical}"
        raise ValueError(errmsg)
    if canonical == "gprDimer":
        return DimerOpt(
            saddle=_SADDLE_DISPLAY[canonical],
            rot=_optimizer_label(
                fields.get("saddleSearch.gprDimer.rotationOptMethod"),
                "n/a",
            ),
            trans=_optimizer_label(
                fields.get("saddleSearch.gprDimer.translationOptMethod"),
                "n/a",
            ),
        )
    if canonical in _DIMER_FAMILY:
        return DimerOpt(
            saddle=_SADDLE_DISPLAY[canonical],
            rot=_optimizer_label(
                fields.get("saddleSearch.dimer.rotationOptimizer"),
                "cg",
            ),
            trans=_optimizer_label(fields.get("optimizer.method"), "n/a"),
        )
    # lanczos, davidson, artn, sella, and exactHessian have no dimer axes.
    return DimerOpt(
        saddle=_SADDLE_DISPLAY[canonical],
        rot="n/a",
        trans="n/a",
    )


def parse_eon_saddle(eresp: Path, rloc: "SpinID") -> "SaddleMeasure":
    """Parses eOn saddle point search results from a directory.

    ```{versionadded} 0.0.3
    ```

    Args:
        eresp: Path to the directory containing eOn results.
        rloc: A SpinID object.

    Returns:
        A SaddleMeasure object.
    """
    meth = _get_methods(eresp)
    is_gprd = meth.saddle.lower() == "gprdimer"
    # 1. Read results.dat
    results_data = _read_results_dat(eresp)
    if results_data is None:
        return SaddleMeasure(
            mol_id=getattr(rloc, "mol_id", None),
            spin=getattr(rloc, "spin", None),
            success=False,
            method=meth.saddle,
            dimer_rot=meth.rot,
            dimer_trans=meth.trans,
        )

    please_cite("eon")
    if is_gprd:
        please_cite("gp_dimer")

    if results_data.terminal_only:
        return SaddleMeasure(
            mol_id=getattr(rloc, "mol_id", None),
            spin=getattr(rloc, "spin", None),
            success=False,
            method=meth.saddle,
            dimer_rot=meth.rot,
            dimer_trans=meth.trans,
            termination_status=results_data.termination_status,
        )

    # 2. Find the log file
    log_file = _find_log_file(eresp)
    if log_file is None:
        # A self-contained results table supplies both endpoints in eV.
        reactant = results_data.reactant_energy
        saddle = results_data.saddle_energy
        measured = (
            reactant is not None
            and saddle is not None
            and np.isfinite(reactant)
            and np.isfinite(saddle)
        )
        return SaddleMeasure(
            pes_calls=results_data.pes_calls,
            iter_steps=results_data.iter_steps,
            saddle_energy=results_data.saddle_energy,
            tot_time=(
                results_data.time_seconds
                if results_data.time_seconds is not None
                else np.nan
            ),
            init_energy=reactant if reactant is not None else np.nan,
            barrier=saddle - reactant if measured else np.nan,
            success=bool(measured),
            method=meth.saddle,
            dimer_rot=meth.rot,
            dimer_trans=meth.trans,
            mol_id=getattr(rloc, "mol_id", None),
            spin=getattr(rloc, "spin", None),
            termination_status=results_data.termination_status,
        )

    # 3. Parse the log file
    with gzip.open(log_file, "rt") as f:
        log_data = f.readlines()

    # 4. Extract data from the log file
    tot_time = _extract_total_time(log_data)
    init_energy = _extract_initial_energy(log_data)
    saddle_fmax = _extract_saddle_info(log_data, eresp, is_gprd=is_gprd)

    # 5. Construct and return SaddleMeasure
    if tot_time <= 0.0 and meth.saddle in ("dimer", "improved_dimer"):
        return SaddleMeasure(
            mol_id=getattr(rloc, "mol_id", None),
            spin=getattr(rloc, "spin", None),
            success=False,
            method=meth.saddle,
            dimer_rot=meth.rot,
            dimer_trans=meth.trans,
            pes_calls=results_data.pes_calls,
            iter_steps=results_data.iter_steps,
            saddle_energy=results_data.saddle_energy,
            termination_status=results_data.termination_status,
        )

    return SaddleMeasure(
        pes_calls=results_data.pes_calls,
        iter_steps=results_data.iter_steps,
        tot_time=tot_time,
        saddle_energy=results_data.saddle_energy,
        saddle_fmax=saddle_fmax,
        success=True,
        method=meth.saddle,
        dimer_rot=meth.rot,
        dimer_trans=meth.trans,
        init_energy=init_energy,
        barrier=(
            results_data.saddle_energy - init_energy if init_energy is not None else None
        ),
        mol_id=getattr(rloc, "mol_id", None),
        spin=getattr(rloc, "spin", None),
        termination_status=results_data.termination_status,
    )
