# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT
"""For parsing .interp files from ORCA NEB calculations.

```{versionadded} 0.0.2
```

For parsing .interp files from inputs like:
!B3LYP def2-SVP NEB-CI
%neb
nimages = 7
Product "prod.xyz"
end
*xyzfile 0 1 react.xyz
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import numpy as np

from chemparseplot.units import Q_

if TYPE_CHECKING:
    from chemparseplot.basetypes import nebiter

_IMAGE_HEADER = re.compile(
    r"^[ \t]*Iteration:\s*(\d+)\s*\n\s*"
    r"Images:\s*Distance\s*\(Bohr\),\s*Energy\s*\(Eh\)[ \t]*\r?$",
    re.MULTILINE,
)
_N_COLUMNS = 3


def _image_rows(lines: str, iteration: int) -> np.ndarray:
    rows = []
    for line in lines.splitlines():
        stripped = line.strip()
        if not stripped:
            if rows:
                break
            continue
        if stripped[0].isalpha() and not stripped.lower().startswith(("nan", "inf")):
            break
        fields = stripped.replace("D", "E").replace("d", "e").split()
        if len(fields) != _N_COLUMNS:
            msg = f"Incomplete ORCA image in iteration {iteration}: {stripped!r}"
            raise ValueError(msg)
        rows.append([float(value) for value in fields])
    if not rows or not np.isfinite(rows).all():
        msg = f"Missing or non-finite ORCA image data in iteration {iteration}"
        raise ValueError(msg)
    return np.asarray(rows)


def extract_interp_points(text: str) -> list[nebiter]:
    """Read the measured images for each iteration in Bohr and Hartree.

    The interpolation table under each image block is a fitted curve.
    Only the images carry independent energy measurements.
    """
    from chemparseplot.basetypes import nebiter, nebpath

    data = []
    headers = list(_IMAGE_HEADER.finditer(text))
    for index, match in enumerate(headers):
        iteration = int(match[1])
        end = headers[index + 1].start() if index + 1 < len(headers) else len(text)
        rows = _image_rows(text[match.end() : end], iteration)
        path = nebpath(
            norm_dist=Q_(rows[:, 0], "dimensionless"),
            arc_dist=Q_(rows[:, 1], "bohr"),
            energy=Q_(rows[:, 2], "hartree"),
        )
        data.append(nebiter(iteration=iteration, nebpath=path))
    return data
