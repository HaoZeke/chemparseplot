# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT
"""Load landfold FES artifacts for chemparseplot.

Landfold owns ``F = -kT ln(rho/rhomax)``. This module only reads the
``landfold.fes.v1`` dict and the CSV from ``landfold fes --csv``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from chemparseplot.parse.types import LANDFOLD_FES_SCHEMA, LandfoldFesResult

LANDFOLD_PROVENANCE_SCHEMA = "landfold.provenance.v1"
_SCHEMA_HEADER_PREFIX = "# landfold-schema:"
_KT_HEADER_PREFIX = "# landfold-kt:"
_PROVENANCE_HEADER_PREFIX = "# landfold-provenance:"

__all__ = [
    "LANDFOLD_FES_SCHEMA",
    "LANDFOLD_PROVENANCE_SCHEMA",
    "LandfoldFesResult",
    "load_fes_csv",
    "load_fes_result",
]


def load_fes_result(data: Mapping[str, Any]) -> LandfoldFesResult:
    """Validate a ``landfold.fes.v1`` mapping from ``fes_xy_result``."""
    return LandfoldFesResult.from_mapping(data)


def _parse_fes_csv_headers(path: Path) -> tuple[str | None, float | None, dict[str, Any] | None]:
    """Parse versioned ``# landfold-*`` comment headers from a landfold FES CSV."""
    header_schema: str | None = None
    header_kt: float | None = None
    provenance: dict[str, Any] | None = None

    with path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            if not line.startswith("#"):
                break
            if line.startswith(_SCHEMA_HEADER_PREFIX):
                schema_val = line[len(_SCHEMA_HEADER_PREFIX) :].strip()
                if schema_val != LANDFOLD_FES_SCHEMA:
                    msg = (
                        f"{path}: expected CSV schema {LANDFOLD_FES_SCHEMA}, "
                        f"got {schema_val!r}"
                    )
                    raise ValueError(msg)
                header_schema = schema_val
            elif line.startswith(_KT_HEADER_PREFIX):
                kt_text = line[len(_KT_HEADER_PREFIX) :].strip()
                try:
                    kt_val = float(kt_text)
                except ValueError as exc:
                    msg = f"{path}: invalid # landfold-kt header value {kt_text!r}"
                    raise ValueError(msg) from exc
                if not math.isfinite(kt_val) or kt_val <= 0.0:
                    msg = f"{path}: # landfold-kt must be finite and positive, got {kt_val!r}"
                    raise ValueError(msg)
                header_kt = kt_val
            elif line.startswith(_PROVENANCE_HEADER_PREFIX):
                prov_text = line[len(_PROVENANCE_HEADER_PREFIX) :].strip()
                try:
                    parsed = json.loads(prov_text)
                except json.JSONDecodeError as exc:
                    msg = f"{path}: malformed JSON in # landfold-provenance header"
                    raise ValueError(msg) from exc
                if not isinstance(parsed, dict):
                    msg = f"{path}: # landfold-provenance header must decode to a JSON object"
                    raise ValueError(msg)
                prov_schema = parsed.get("schema")
                if prov_schema != LANDFOLD_PROVENANCE_SCHEMA:
                    msg = (
                        f"{path}: expected provenance schema {LANDFOLD_PROVENANCE_SCHEMA}, "
                        f"got {prov_schema!r}"
                    )
                    raise ValueError(msg)
                provenance = parsed

    return header_schema, header_kt, provenance


def load_fes_csv(path: str | Path, *, kt: float | None = None) -> LandfoldFesResult:
    """Read the four-column ``# x y F rho`` grid written by ``landfold fes``.

    Rows are ``iy``-major, ``ix``-minor, with a blank line after each
    ``y`` row. Empty bins are ``nan`` in ``F``. When versioned
    ``# landfold-schema``, ``# landfold-kt``, and ``# landfold-provenance``
    comment headers are present, their schema and provenance metadata are
    validated and preserved on ``result.metadata``.
    """
    path = Path(path)
    header_schema, header_kt, provenance = _parse_fes_csv_headers(path)
    raw = np.loadtxt(path, comments="#", dtype=float)
    if raw.ndim != 2 or raw.shape[1] < 3:
        msg = f"{path} is not a landfold FES CSV (need columns x y F [rho])"
        raise ValueError(msg)
    if raw.shape[0] == 0:
        msg = f"{path} has no FES samples"
        raise ValueError(msg)
    xs = _unique_appearance(raw[:, 0])
    ys = _unique_appearance(raw[:, 1])
    nx, ny = xs.size, ys.size
    if nx * ny != raw.shape[0]:
        msg = (
            f"{path} is not a regular grid: {raw.shape[0]} rows, "
            f"{nx} unique x, {ny} unique y"
        )
        raise ValueError(msg)
    fes = raw[:, 2].reshape(ny, nx)
    if raw.shape[1] >= 4:
        rho = raw[:, 3].reshape(ny, nx)
    else:
        rho = np.zeros_like(fes)

    resolved_kt = kt if kt is not None else (header_kt if header_kt is not None else 1.0)
    metadata: dict[str, Any] = {"source": str(path)}
    if header_schema is not None:
        metadata["csv_schema"] = header_schema
    if provenance is not None:
        metadata["provenance"] = provenance

    return LandfoldFesResult.from_mapping(
        {
            "schema": header_schema or LANDFOLD_FES_SCHEMA,
            "x": xs,
            "y": ys,
            "free_energy": fes,
            "density": rho,
            "kt": resolved_kt,
            "metadata": metadata,
        }
    )


def _unique_appearance(values: np.ndarray) -> np.ndarray:
    """Unique values in first-seen order (grid centres, not sorted unique)."""
    _, index = np.unique(np.round(values, decimals=12), return_index=True)
    return values[np.sort(index)]
