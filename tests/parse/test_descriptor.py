# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT
"""readcon and readcon-db band readers for descriptor-space studies."""

from __future__ import annotations

import numpy as np
import pytest
import readcon

from chemparseplot.parse import descriptor as desc
from chemparseplot.parse.eon.con_io import write_con_frames


def _frames():
    metadata = {
        "energy": -1.0,
        "units": {"energy": "eV", "length": "angstrom"},
        "pbc": [False, False, False],
    }
    shifted = {**metadata, "energy": -0.4}

    def atoms(x, fx):
        return [
            readcon.Atom("H", 0.0, 0.0, 0.0, atom_id=0, fx=fx, fy=0.0, fz=0.0),
            readcon.Atom("O", x, 0.0, 0.0, atom_id=1, fx=-fx, fy=0.0, fz=0.0),
        ]

    return [
        readcon.ConFrame([12.0] * 3, [90.0] * 3, atoms(1.0, 0.2), metadata=metadata),
        readcon.ConFrame([12.0] * 3, [90.0] * 3, atoms(2.0, 0.1), metadata=shifted),
    ]


def test_resolve_con_file_corpus_dir_and_missing(tmp_path):
    frames = _frames()
    con = write_con_frames(tmp_path / "alpha.con", frames)
    path, is_corpus = desc.resolve_corpus_or_con(con)
    assert path == con
    assert is_corpus is False

    loose = tmp_path / "loose"
    loose.mkdir()
    sibling = write_con_frames(loose / "beta.con", frames)
    path, is_corpus = desc.resolve_corpus_or_con(loose, key="beta")
    assert path == sibling
    assert is_corpus is False

    job = tmp_path / "job"
    (job / "readcon.db").mkdir(parents=True)
    path, is_corpus = desc.resolve_corpus_or_con(job)
    assert path == job / "readcon.db"
    assert is_corpus is True

    with pytest.raises(FileNotFoundError, match="readcon-db corpus"):
        desc.resolve_corpus_or_con(tmp_path / "missing")


def test_load_band_record_normalizes_energy_and_arc(tmp_path):
    path = write_con_frames(tmp_path / "band.con", _frames())
    relative = desc.load_band_record(path)
    absolute = desc.load_band_record(path, relative_energy=False)

    assert relative.name == "band"
    assert relative.symbols == ("H", "O")
    assert relative.positions.shape == (2, 2, 3)
    assert relative.forces.shape == (2, 2, 3)
    assert relative.energies[0] == pytest.approx(0.0)
    assert absolute.energies[0] == pytest.approx(-1.0)
    assert relative.energies[1] == pytest.approx(
        absolute.energies[1] - absolute.energies[0]
    )
    assert relative.arc_length[0] == pytest.approx(0.0)
    assert relative.arc_length[-1] == pytest.approx(1.0)
    np.testing.assert_allclose(relative.forces[0, 0], [0.2, 0.0, 0.0])


def test_empty_band_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(desc, "load_band_frames", lambda *args, **kwargs: ([], {}))
    with pytest.raises(ValueError, match="Empty band"):
        desc.load_band_record(tmp_path / "empty.con")


def test_pack_corpus_round_trip(tmp_path):
    src = tmp_path / "cons"
    src.mkdir()
    write_con_frames(src / "alpha.con", _frames())
    corpus = tmp_path / "corpus"
    assert desc.pack_con_directory_to_corpus(src, corpus) == 1

    record = desc.load_band_record(corpus, key="alpha")
    assert record.name == "alpha"
    assert record.positions.shape[0] == 2
    bands = list(desc.iter_corpus_bands(corpus))
    assert len(bands) == 1
    assert bands[0][0] == 1

    with pytest.raises(KeyError, match="missing"):
        desc.load_band_record(corpus, key="missing")


def test_read_benchmark_table_csv_and_parquet_route(tmp_path, monkeypatch):
    pd = pytest.importorskip("pandas")
    csv_path = tmp_path / "bench.csv"
    csv_path.write_text("system,force_calls\nhcn,12\n", encoding="utf-8")
    table = desc.read_benchmark_table(csv_path)
    assert list(table.columns) == ["system", "force_calls"]
    assert table.loc[0, "force_calls"] == 12

    seen = {}

    def fake_parquet(path):
        seen["path"] = path
        return pd.DataFrame({"a": [1]})

    monkeypatch.setattr(pd, "read_parquet", fake_parquet)
    out = desc.read_benchmark_table(tmp_path / "bench.parquet")
    assert seen["path"].name == "bench.parquet"
    assert out.loc[0, "a"] == 1
