# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT
"""
For parsing outputs from input files like this:
!OPT UHF def2-SVP
%geom Scan
  B 0 1 = 7.5589039543, 0.2116708996, 33
 end
end
*xyzfile 0 1 h2_base.xyz
"""

import math
import re
from itertools import takewhile

import numpy as np

from chemparseplot.units import Q_

_SCAN = re.compile(
    r"^\s*(Bond|Angle|Dihedral)\s*\([\d,\s]+\)\s*:\s*range\s*=",
    re.MULTILINE | re.IGNORECASE,
)


def _number(field: str) -> float | None:
    try:
        return float(field)
    except ValueError:
        return None


def _surface_rows(text: str) -> list[list[float]]:
    """Rows of the surface table at the start of ``text``.

    ORCA closes the table with a blank line, so each line above it has to be a
    row. The list is empty when no number follows the heading.
    """
    lines = list(takewhile(str.strip, text.lstrip().splitlines()))
    if not lines or _number(lines[0].split()[0]) is None:
        return []
    coordinates = len(lines[0].split()) - 1
    if coordinates > 1:
        msg = f"The surface table scans {coordinates} coordinates instead of one"
        raise ValueError(msg)
    rows = []
    for line in lines:
        match [_number(field) for field in line.split()]:
            case [float(x), float(y)] if math.isfinite(x) and math.isfinite(y):
                rows.append([x, y])
            case _:
                msg = f"Cannot read {line.strip()!r} as a row of the surface table"
                raise ValueError(msg)
    return rows


def extract_energy_data(
    data: str, energy_type: str, *, coordinate_unit: str | None = None
) -> tuple[Q_, Q_]:
    """Read a one-dimensional ORCA surface table and attach units.

    The relaxed scan header identifies distances in angstroms and angles
    in degrees. Tables pasted without the header retain the legacy bohr
    convention. Pass an explicit unit for other headerless data.

    Args:
        data: ORCA output including the calculated surface table.
        energy_type: Text in the table heading, such as 'Actual' or 'SCF'.
        coordinate_unit: Unit of the values as printed, without rescaling.

    Returns:
        Scan coordinates and hartree energies, empty for an absent table.

    Raises:
        ValueError: If the table scans several coordinates, or if a line in it is
            not a coordinate and a finite energy.
    """
    rows: list[list[float]] = []
    prefix = data
    for heading in re.finditer(rf"Calculated Surface.*?{re.escape(energy_type)}.*", data):
        rows = _surface_rows(data[heading.end() :])
        if rows:
            prefix = data[: heading.start()]
            break
    if coordinate_unit is None:
        scans = _SCAN.findall(prefix)
        coordinate_unit = "bohr"
        if scans:
            coordinate_unit = "angstrom" if scans[-1].lower() == "bond" else "degree"
    values = np.array(rows, dtype=float).reshape(-1, 2)
    return Q_(values[:, 0], coordinate_unit), Q_(values[:, 1], "hartree")
