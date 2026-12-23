#!/usr/bin/env python3

from pathlib import Path

from chemparseplot import please_cite
from chemparseplot.parse.eon._results import result_entries

# Clients before 2.13 wrote the name of the final status, later ones write its number.
_CONVERGED = ("GOOD", "0")


def min_e_result(eresp: Path) -> float | None:
    """Reads and parses the results.dat file.

    ```{versionadded} 0.0.3
    ```

    Args:
        eresp: Path to the eOn results directory.

    Returns:
        The minimized energy from ``results.dat``, or ``None`` if the file does not
        exist or the run did not terminate successfully.

    Raises:
        ValueError: If a finished run lacks its status or its energy.
    """
    entries = result_entries(eresp)
    if entries is None:
        return None
    data = dict(entries)
    try:
        if data["termination_reason"] not in _CONVERGED:
            return None
        min_energy = float(data["potential_energy"])
    except (KeyError, ValueError) as exc:
        msg = f"Invalid or missing minimization result in {eresp / 'results.dat'}: {exc}"
        raise ValueError(msg) from exc
    please_cite("eon")
    return min_energy
