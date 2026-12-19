# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT
"""Native ``readcon`` and ``readcon-db`` parsers for descriptor-space studies.

Every reaction path, transition-state band, relaxation trajectory, and multi-saddle
archive is read natively through :mod:`chemparseplot.parse.eon.con_io` (backed by
``readcon`` and ``readcon-db``). Callers may pass either a ``readcon-db`` corpus
directory (``ConCorpus`` / ``ArchiveReader``) or a standalone ``.con`` / ``.convel``
file.

```{versionadded} 1.17.0
```
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from chemparseplot._geometry import path_distance
from chemparseplot.parse.eon.con_io import (
    frame_energy_ev,
    frame_positions_angstrom,
    frame_unit_scales,
    is_con_path,
    iter_corpus_trajectories,
    read_con_frames,
    read_corpus_trajectory,
    write_corpus_trajectory,
)

if TYPE_CHECKING:
    import pandas as pd

__all__ = [
    "BandRecord",
    "iter_corpus_bands",
    "load_band_frames",
    "load_band_record",
    "pack_con_directory_to_corpus",
    "read_benchmark_table",
    "resolve_corpus_or_con",
]


@dataclass(frozen=True)
class BandRecord:
    """In-memory view of a reaction band loaded from ``readcon`` or ``readcon-db``."""

    name: str
    frames: tuple[Any, ...]
    positions: np.ndarray
    energies: np.ndarray
    forces: np.ndarray
    arc_length: np.ndarray
    symbols: tuple[str, ...]
    metadata: dict[str, Any]


def _is_corpus_dir(path: Path) -> bool:
    return path.is_dir() and (
        (path / "data.mdb").is_file()
        or (path / "observations.rdb").is_file()
        or (path / "readcon.db").is_dir()
    )


def resolve_corpus_or_con(
    source: str | Path, key: str | None = None
) -> tuple[Path, bool]:
    """Resolve *source* to either a ``readcon-db`` corpus directory or a ``.con`` file."""
    path = Path(source)
    if path.is_file() and is_con_path(path):
        return path, False
    if (path / "readcon.db").is_dir():
        return path / "readcon.db", True
    if _is_corpus_dir(path):
        return path, True
    if path.is_dir() and key is not None:
        candidate = path / (key if key.endswith(".con") else f"{key}.con")
        if candidate.is_file():
            return candidate, False
    msg = f"Expected a readcon-db corpus or .con file, got {source!r}"
    raise FileNotFoundError(msg)


def iter_corpus_bands(
    corpus_dir: str | Path,
) -> Iterator[tuple[int, str, dict[str, Any], list[Any]]]:
    """Yield ``(traj_id, source, metadata, frames)`` for every trajectory in a corpus."""
    root, is_corpus = resolve_corpus_or_con(corpus_dir)
    if not is_corpus:
        frames = read_con_frames(root)
        yield 0, root.stem, {"source": root.name}, frames
        return

    yield from iter_corpus_trajectories(root)


def load_band_frames(
    source: str | Path,
    *,
    key: str | None = None,
    trajectory: int | None = None,
) -> tuple[list[Any], dict[str, Any]]:
    """Load CON frames natively from a ``readcon-db`` corpus or ``.con`` file.

    When *source* is a ``readcon-db`` corpus directory:
    - if *trajectory* is given, reads that numeric trajectory id directly;
    - if *key* is given, matches trajectory ``source`` or ``metadata["name"]``;
    - otherwise reads the first trajectory.
    """
    resolved, is_corpus = resolve_corpus_or_con(source, key=key)
    if not is_corpus:
        frames = read_con_frames(resolved)
        return frames, {"source": resolved.name, "name": resolved.stem}

    if trajectory is not None or key is None:
        frames, meta = read_corpus_trajectory(resolved, trajectory=trajectory)
        return frames, dict(meta or {})

    want = key.removesuffix(".con")
    for tid, raw_src, meta, frames in iter_corpus_trajectories(resolved):
        src = raw_src.removesuffix(".con")
        meta_name = str(meta.get("name", "")).removesuffix(".con")
        if want in {src, Path(src).stem, meta_name}:
            meta.setdefault("source", src)
            meta.setdefault("trajectory_id", tid)
            return frames, meta

    # Graceful fallback if a sibling .con file exists next to the corpus.
    parent_con = resolved.parent / f"{want}.con"
    if parent_con.is_file():
        return read_con_frames(parent_con), {"source": parent_con.name, "name": want}
    msg = f"Trajectory {key!r} not found in readcon-db corpus {resolved}"
    raise KeyError(msg)


def _frame_forces_ev_ang(frame: Any) -> np.ndarray:
    getter = getattr(frame, "forces_array", None)
    arr = getter() if callable(getter) else getter
    if arr is None:
        arr = [
            [
                float(getattr(a, "fx", 0.0) or 0.0),
                float(getattr(a, "fy", 0.0) or 0.0),
                float(getattr(a, "fz", 0.0) or 0.0),
            ]
            for a in frame.atoms
        ]
    forces = np.asarray(arr, dtype=np.float64)
    if forces.ndim == 1:
        if forces.size % 3 != 0:
            msg = "forces length is not a multiple of 3"
            raise ValueError(msg)
        forces = forces.reshape(-1, 3)
    elif forces.ndim != 2 or forces.shape[1] != 3:  # noqa: PLR2004
        msg = f"forces must have shape (n, 3), got {forces.shape}"
        raise ValueError(msg)
    length_scale, energy_scale = frame_unit_scales(frame)
    if not length_scale:
        msg = "length unit scale must be nonzero"
        raise ValueError(msg)
    return forces * (energy_scale / length_scale)


def load_band_record(
    source: str | Path,
    *,
    key: str | None = None,
    trajectory: int | None = None,
    relative_energy: bool = True,
) -> BandRecord:
    """Parse a CON band from ``readcon`` or ``readcon-db`` into numeric arrays."""
    frames, meta = load_band_frames(source, key=key, trajectory=trajectory)
    if not frames:
        msg = f"Empty band for source={source!r}, key={key!r}"
        raise ValueError(msg)

    pos = np.stack([frame_positions_angstrom(f) for f in frames], axis=0)
    energies = np.array(
        [float(e) if (e := frame_energy_ev(f)) is not None else np.nan for f in frames],
        dtype=np.float64,
    )
    if relative_energy and np.isfinite(energies[0]):
        energies = energies - energies[0]
    forces = np.stack([_frame_forces_ev_ang(f) for f in frames], axis=0)
    symbols = tuple(str(a.symbol) for a in frames[0].atoms)

    # Arc length is a fraction of the band, independent of its length unit.
    # An exactly stationary band has no direction and stays at zero.
    arc = path_distance(pos)
    if arc[-1] > 0.0:
        arc /= arc[-1]

    name = key or str(meta.get("name") or meta.get("source") or Path(source).stem)
    return BandRecord(
        name=name,
        frames=tuple(frames),
        positions=pos,
        energies=energies,
        forces=forces,
        arc_length=arc,
        symbols=symbols,
        metadata=meta,
    )


def pack_con_directory_to_corpus(
    con_dir: str | Path,
    corpus_dir: str | Path,
    *,
    pattern: str = "*.con",
    extra_metadata: Mapping[str, Mapping[str, Any]] | None = None,
) -> int:
    """Ingest all ``.con`` trajectories in *con_dir* into a ``readcon-db`` corpus.

    Returns the number of trajectories stored. Existing corpus entries are left
    untouched when *corpus_dir* is empty or newly created; callers wanting a clean
    rebuild should pass a fresh directory.
    """
    src_dir = Path(con_dir)
    out_dir = Path(corpus_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(src_dir.glob(pattern))
    count = 0
    for tid, path in enumerate(files, start=1):
        frames = read_con_frames(path)
        if not frames:
            continue
        meta: dict[str, Any] = {
            "name": path.stem,
            "filename": path.name,
            "n_frames": len(frames),
        }
        if extra_metadata and path.stem in extra_metadata:
            meta.update(dict(extra_metadata[path.stem]))
        write_corpus_trajectory(
            out_dir,
            trajectory=tid,
            frames=frames,
            source=path.stem,
            metadata=meta,
        )
        count += 1
    return count


def read_benchmark_table(path: str | Path) -> pd.DataFrame:
    """Read a CSV or Parquet benchmark table with consistent column normalization."""
    import pandas as pd

    p = Path(path)
    if p.suffix.lower() == ".parquet":
        return pd.read_parquet(p)
    return pd.read_csv(p)
