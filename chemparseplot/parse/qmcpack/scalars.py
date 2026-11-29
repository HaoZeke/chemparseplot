# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT

"""QMCPACK ``scalar.dat`` and ``dmc.dat`` tables as named arrays.

``<project>.sNNN.scalar.dat`` has one row per block and
``<project>.sNNN.dmc.dat`` one row per DMC step. Both open with a ``#`` line
of column names, and the first column counts rows. QMCPACK writes energies in
hartree and ``BlockCPU`` in seconds.

```{versionadded} 1.15.0
```
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = ["ScalarSeries", "parse_dmc_dat", "parse_scalar_dat"]

# Energy-valued columns of the two tables, in hartree.
_ENERGY = {
    "LocalEnergy",
    "LocalPotential",
    "Kinetic",
    "ElecElec",
    "IonIon",
    "LocalECP",
    "NonLocalECP",
    "MPC",
    "KEcorr",
    "TrialEnergy",
}
_UNITS = {
    **dict.fromkeys(_ENERGY, "hartree"),
    "LocalEnergy_sq": "hartree**2",
    "Variance": "hartree**2",
    "BlockCPU": "second",
}
_INDEX = "index"


@dataclass
class ScalarSeries:
    """Columns of one ``scalar.dat`` or ``dmc.dat``.

    ``index`` is the first column (block or step number) as integers.
    ``columns`` maps every other column name to a float array, in file order.
    Index the series by a column name for the bare array, or call
    :meth:`quantity` for a pint quantity.
    """

    index: np.ndarray
    columns: dict[str, np.ndarray]
    kind: str
    source: str = ""

    def __getitem__(self, name: str) -> np.ndarray:
        try:
            return self.columns[name]
        except KeyError:
            msg = f"{self.source or 'series'} has no column {name!r}; it has {self.names}"
            raise KeyError(msg) from None

    def __contains__(self, name: str) -> bool:
        return name in self.columns

    def __len__(self) -> int:
        return len(self.index)

    @property
    def names(self) -> list[str]:
        """Column names in file order, without the index."""
        return list(self.columns)

    @property
    def energy(self) -> np.ndarray:
        """``LocalEnergy`` in hartree."""
        return self["LocalEnergy"]

    @property
    def variance(self) -> np.ndarray:
        """Local-energy variance in hartree squared.

        The ``Variance`` column of a ``dmc.dat``, or ``LocalEnergy_sq -
        LocalEnergy**2`` of a ``scalar.dat``.
        """
        if "Variance" in self.columns:
            return self.columns["Variance"]
        return self["LocalEnergy_sq"] - self["LocalEnergy"] ** 2

    def unit(self, name: str) -> str:
        """Pint unit of a column: hartree for energies, else dimensionless."""
        self[name]
        return _UNITS.get(name, "dimensionless")

    def quantity(self, name: str):
        """Column ``name`` as a pint quantity in the unit QMCPACK wrote."""
        from chemparseplot.units import Q_

        return Q_(self[name], self.unit(name))


def _read_table(path: str | Path, kind: str) -> ScalarSeries:
    p = Path(path)
    names: list[str] | None = None
    rows: list[list[float]] = []
    with p.open() as fh:
        for lineno, raw in enumerate(fh, 1):
            line = raw.strip()
            if not line:
                continue
            if line.startswith("#"):
                if names is None:
                    names = line.lstrip("#").split()
                continue
            if names is None:
                msg = f"{p}:{lineno}: data before the '#' line of column names"
                raise ValueError(msg)
            parts = line.split()
            if len(parts) != len(names):
                msg = (
                    f"{p}:{lineno}: {len(parts)} values for {len(names)} columns; "
                    "a run killed while writing leaves a short last row"
                )
                raise ValueError(msg)
            rows.append([float(x) for x in parts])
    if not names or names[0].lower() != _INDEX:
        msg = f"{p} does not open with a '# index ...' line of column names"
        raise ValueError(msg)
    if not rows:
        msg = f"{p} names {len(names) - 1} columns and holds no rows"
        raise ValueError(msg)
    data = np.asarray(rows, dtype=float)
    return ScalarSeries(
        index=data[:, 0].astype(np.int64),
        columns={n: data[:, i] for i, n in enumerate(names) if i > 0},
        kind=kind,
        source=str(p),
    )


def parse_scalar_dat(path: str | Path) -> ScalarSeries:
    """Read ``<project>.sNNN.scalar.dat``, one row per block.

    The columns are those the run wrote: ``LocalEnergy``, ``LocalEnergy_sq``,
    the Hamiltonian components, ``BlockWeight``, ``BlockCPU`` and
    ``AcceptRatio``, plus any estimator the input added.

    Raises
    ------
    ValueError
        When the file lacks the header line, holds no rows, or has a row
        whose length differs from the header.
    """
    return _read_table(path, "scalar")


def parse_dmc_dat(path: str | Path) -> ScalarSeries:
    """Read ``<project>.sNNN.dmc.dat``, one row per DMC step.

    The columns are ``LocalEnergy``, ``Variance``, ``Weight``,
    ``NumOfWalkers``, ``AvgSentWalkers``, ``TrialEnergy``, ``DiffEff`` and
    ``LivingFraction`` at the QMCPACK revision the fixture comes from; a
    column the run did not write is absent from the result.

    Raises
    ------
    ValueError
        As :func:`parse_scalar_dat`.
    """
    return _read_table(path, "dmc")
