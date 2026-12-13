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

import re

import chemparseplot.parse.converter as conv
import chemparseplot.parse.patterns as pat
from chemparseplot.units import Q_


_SCAN = re.compile(
    r"^\s*(Bond|Angle|Dihedral)\s*\([\d,\s]+\)\s*:\s*range\s*=",
    re.MULTILINE | re.IGNORECASE,
)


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
    """
    pattern = rf"Calculated Surface.*?{re.escape(energy_type)}.*?" + pat.TWO_COL_NUM
    match = re.search(pattern, data, re.MULTILINE)
    if coordinate_unit is None:
        prefix = data[: match.start()] if match else data
        scans = _SCAN.findall(prefix)
        coordinate_unit = "bohr"
        if scans:
            coordinate_unit = "angstrom" if scans[-1].lower() == "bond" else "degree"
    if not match:
        return Q_([], coordinate_unit), Q_([], "hartree")
    values = conv.np_txt(match.group("twocolnum")).reshape(-1, 2)
    return Q_(values[:, 0], coordinate_unit), Q_(values[:, 1], "hartree")
