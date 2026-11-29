# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT
"""QMCPACK scalar.dat and dmc.dat tables.

The fixtures are the first rows of reference outputs of the QMCPACK source
tree (https://github.com/QMCPACK/qmcpack, UIUC/NCSA licence):

- ``dmc.s001.scalar.dat``: header and 16 blocks of
  ``nexus/nexus/tests/test_qmcpack_analyzer_files/diamond_gamma/dmc/dmc.s001.scalar.dat``
- ``ts-h2o.s001.dmc.dat``: header and 32 steps of
  ``labs/lab3_advanced_molecules/exercises_ref/ex1_first-run-hartree-fock/dmc_timestep/ts-h2o.s001.dmc.dat``
"""

from pathlib import Path

import numpy as np
import pytest

from chemparseplot.parse.qmcpack import parse_dmc_dat, parse_scalar_dat

pytestmark = pytest.mark.pure

FIX = Path(__file__).parent.parent.parent / "fixtures" / "qmcpack"


def test_scalar_dat_columns_and_values():
    s = parse_scalar_dat(FIX / "dmc.s001.scalar.dat")
    assert s.kind == "scalar"
    assert len(s) == 16
    assert s.index.dtype == np.int64
    assert s.index.tolist() == list(range(16))
    assert s.names == [
        "LocalEnergy",
        "LocalEnergy_sq",
        "LocalPotential",
        "Kinetic",
        "ElecElec",
        "IonIon",
        "LocalECP",
        "NonLocalECP",
        "MPC",
        "BlockWeight",
        "BlockCPU",
        "AcceptRatio",
    ]
    assert s.energy[0] == pytest.approx(-1.0528137704e01, rel=1e-12)
    assert s["LocalEnergy"][1] == pytest.approx(-1.0529364335e01, rel=1e-12)
    assert s["BlockWeight"][0] == pytest.approx(1.02671e05)
    assert s["AcceptRatio"][1] == pytest.approx(9.8801436543e-01)
    assert "Variance" not in s
    assert "AcceptRatio" in s


def test_scalar_dat_variance_is_derived_from_the_square():
    s = parse_scalar_dat(FIX / "dmc.s001.scalar.dat")
    assert s.variance[0] == pytest.approx(1.1123320530e02 - 1.0528137704e01**2)
    assert (s.variance > 0).all()


def test_dmc_dat_columns_and_values():
    d = parse_dmc_dat(FIX / "ts-h2o.s001.dmc.dat")
    assert d.kind == "dmc"
    assert len(d) == 32
    assert d.index.tolist() == list(range(32))
    assert d.names == [
        "LocalEnergy",
        "Variance",
        "Weight",
        "NumOfWalkers",
        "AvgSentWalkers",
        "TrialEnergy",
        "DiffEff",
        "LivingFraction",
    ]
    assert d.energy[0] == pytest.approx(-1.7311517478e01, rel=1e-12)
    assert d.variance[0] == pytest.approx(6.4367438271e-01)
    assert d["Weight"][1] == pytest.approx(1.3131333675e03)
    assert d["NumOfWalkers"][2] == 1293.0
    assert d["TrialEnergy"][2] == pytest.approx(-1.7598831807e01)
    assert "AcceptRatio" not in d


def test_units_are_those_qmcpack_writes():
    s = parse_scalar_dat(FIX / "dmc.s001.scalar.dat")
    e = s.quantity("LocalEnergy")
    assert str(e.units) == "hartree"
    assert e.to("eV").magnitude[0] == pytest.approx(
        -1.0528137704e01 * 27.211386, rel=1e-6
    )
    assert str(s.quantity("BlockCPU").units) == "second"
    assert s.unit("LocalEnergy_sq") == "hartree**2"
    assert s.quantity("AcceptRatio").dimensionless
    d = parse_dmc_dat(FIX / "ts-h2o.s001.dmc.dat")
    assert str(d.quantity("TrialEnergy").units) == "hartree"
    assert d.quantity("NumOfWalkers").dimensionless


def test_a_missing_column_names_those_present():
    s = parse_scalar_dat(FIX / "dmc.s001.scalar.dat")
    with pytest.raises(KeyError, match="no column 'TrialEnergy'.*LocalEnergy"):
        s["TrialEnergy"]
    with pytest.raises(KeyError):
        s.unit("TrialEnergy")


def test_a_short_last_row_is_an_error_with_its_line(tmp_path):
    lines = (FIX / "ts-h2o.s001.dmc.dat").read_text().splitlines()
    f = tmp_path / "cut.s001.dmc.dat"
    f.write_text("\n".join([*lines[:5], lines[5][:60]]) + "\n")
    with pytest.raises(
        ValueError, match=r"cut\.s001\.dmc\.dat:6: .* values for 9 columns"
    ):
        parse_dmc_dat(f)


def test_a_file_without_the_header_is_an_error(tmp_path):
    f = tmp_path / "x.scalar.dat"
    f.write_text("0 -1.0 1.0\n")
    with pytest.raises(ValueError, match="data before"):
        parse_scalar_dat(f)
    f.write_text("# LocalEnergy Variance\n")
    with pytest.raises(ValueError, match="does not open with"):
        parse_scalar_dat(f)


def test_a_header_with_no_rows_is_an_error(tmp_path):
    f = tmp_path / "x.scalar.dat"
    f.write_text("#   index    LocalEnergy\n")
    with pytest.raises(ValueError, match="holds no rows"):
        parse_scalar_dat(f)
