# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT

"""HDF5 file I/O utilities for ChemGP data.

This module provides functions for reading structured data from ChemGP HDF5
output files. The HDF5 layout mirrors the Julia common_plot.jl helpers.

HDF5 Layout
-----------
- ``grids/<name>``: 2D arrays with attrs x_range, y_range, x_length, y_length
- ``table/<name>``: group of same-length 1D arrays
- ``paths/<name>``: point sequences (x, y or rAB, rBC)
- ``points/<name>``: point sets (x, y or pc1, pc2)
- Root attrs: metadata scalars

```{versionadded} 1.7.0
```
    Extracted from chemgp.plt_gp to standalone module.
"""

from typing import Any

import numpy as np

from chemparseplot.parse.types import ArrayGroup, ParserAttrs


def _as_column(arr: Any) -> list[Any]:
    """Return one HDF5 dataset as a Python column, with bytes decoded."""
    if arr.dtype.kind == "S":
        text = np.char.decode(np.atleast_1d(arr), "utf-8")
        return [item.rstrip("\x00") for item in text.tolist()]
    if arr.dtype.kind == "O":
        decoded = []
        for item in np.atleast_1d(arr).tolist():
            if isinstance(item, (bytes, bytearray)):
                decoded.append(item.decode("utf-8", "replace").rstrip("\x00"))
            else:
                decoded.append(item)
        return decoded
    return arr.tolist()


def _axis_coords(attrs: Any, range_key: str, length_key: str, label: str):
    if range_key not in attrs or length_key not in attrs:
        return None
    lo, hi = (float(value) for value in attrs[range_key])
    n = int(attrs[length_key])
    if n < 1 or not np.isfinite(lo) or not np.isfinite(hi):
        msg = f"{label} axis needs a positive length and a finite range"
        raise ValueError(msg)
    return np.linspace(lo, hi, n)


def read_h5_table(f: Any, name: str = "table") -> Any:
    """Read a group of same-length vectors as a DataFrame.

    Parameters
    ----------
    f
        Open HDF5 file object
    name
        Name of the table group (default: "table")

    Returns
    -------
    DataFrame
        DataFrame with columns from the HDF5 group
    """
    import pandas as pd

    g = f[name]
    cols = {}
    for k in g.keys():
        cols[k] = _as_column(g[k][()])
    return pd.DataFrame(cols)


def read_h5_grid(
    f: Any, name: str
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Read a 2D grid with optional axis ranges.

    Parameters
    ----------
    f
        Open HDF5 file object
    name
        Name of the grid dataset

    Returns
    -------
    tuple
        (data, x_coords, y_coords) where x_coords and y_coords may be None
        if axis range attributes are not present
    """
    ds = f[f"grids/{name}"]
    data = ds[()]
    x_coords = None
    y_coords = None

    x_coords = _axis_coords(ds.attrs, "x_range", "x_length", f"{name} x")
    y_coords = _axis_coords(ds.attrs, "y_range", "y_length", f"{name} y")
    return data, x_coords, y_coords


def read_h5_path(f: Any, name: str) -> ArrayGroup:
    """Read a path (ordered point sequence).

    Parameters
    ----------
    f
        Open HDF5 file object
    name
        Name of the path dataset

    Returns
    -------
    ArrayGroup
        Named mapping of coordinate names to arrays
    """
    g = f[f"paths/{name}"]
    return ArrayGroup(data={k: g[k][()] for k in g.keys()})


def read_h5_points(f: Any, name: str) -> ArrayGroup:
    """Read a point set.

    Parameters
    ----------
    f
        Open HDF5 file object
    name
        Name of the points dataset

    Returns
    -------
    ArrayGroup
        Named mapping of coordinate names to arrays
    """
    g = f[f"points/{name}"]
    return ArrayGroup(data={k: g[k][()] for k in g.keys()})


def read_h5_metadata(f: Any) -> ParserAttrs:
    """Read root-level metadata attributes.

    Parameters
    ----------
    f
        Open HDF5 file object

    Returns
    -------
    ParserAttrs
        Named mapping of metadata attributes
    """
    return ParserAttrs(data={k: f.attrs[k] for k in f.attrs.keys()})


def validate_hdf5_structure(
    f: Any, required_groups: list[str] | None = None
) -> list[str]:
    """Validate HDF5 file has expected structure.

    Parameters
    ----------
    f
        Open HDF5 file object
    required_groups
        List of required group names (default: ["grids", "table"])

    Returns
    -------
    list[str]
        List of missing groups (empty if all present)

    Raises
    ------
    ValueError
        If required groups are missing
    """
    if required_groups is None:
        required_groups = ["grids", "table"]

    missing = [g for g in required_groups if g not in f]
    if missing:
        msg = f"Invalid HDF5 structure. Missing groups: {missing}"
        raise ValueError(msg)
    return missing
