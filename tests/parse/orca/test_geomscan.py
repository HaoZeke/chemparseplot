# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT
import numpy as np
import pytest

from chemparseplot.parse.orca.geomscan import extract_energy_data
from chemparseplot.units import Q_

# Sample data snippet
sample_data = """
The Calculated Surface using the 'Actual Energy'
   7.55890395  -0.74239862
   7.32930292  -0.74349939
   7.09970189  -0.74467446

The Calculated Surface using the SCF energy
   7.55890395  -0.74239862
   7.32930292  -0.74349939
   7.09970189  -0.74467446
"""


def test_extract_actual_energy():
    x_expected = Q_([7.55890395, 7.32930292, 7.09970189], "bohr")
    y_expected = Q_([-0.74239862, -0.74349939, -0.74467446], "hartree")

    x_actual, y_actual = extract_energy_data(sample_data, "Actual Energy")

    assert np.allclose(x_actual.magnitude, x_expected.magnitude)
    assert np.allclose(y_actual.magnitude, y_expected.magnitude)
    assert x_actual.units == x_expected.units
    assert y_actual.units == y_expected.units


def test_extract_scf_energy():
    x_expected = Q_([7.55890395, 7.32930292, 7.09970189], "bohr")
    y_expected = Q_([-0.74239862, -0.74349939, -0.74467446], "hartree")

    x_scf, y_scf = extract_energy_data(sample_data, "SCF energy")

    assert np.allclose(x_scf.magnitude, x_expected.magnitude)
    assert np.allclose(y_scf.magnitude, y_expected.magnitude)
    assert x_scf.units == x_expected.units
    assert y_scf.units == y_expected.units


def test_empty_data():
    x_empty, y_empty = extract_energy_data("", "Actual Energy")
    assert x_empty.size == 0 and y_empty.size == 0


def test_malformed_data():
    malformed_data = "Some random text"
    x_malformed, y_malformed = extract_energy_data(malformed_data, "Actual Energy")
    assert x_malformed.size == 0 and y_malformed.size == 0


@pytest.mark.parametrize(
    "broken",
    [
        "   0.80000000          nan",
        "   0.80000000",
        "   0.80000000  -1.14639979  -1.10836349",
        "   0.80000000  ************",
        "ORCA finished by error termination in GTOInt",
    ],
)
def test_a_broken_row_is_an_error(broken):
    # The rows around it are those of a scan of H2 with ORCA 6.1.0.
    output = f"""
The Calculated Surface using the 'Actual Energy'
   0.60000000  -1.12693046
   0.70000000  -1.14606202
{broken}
   0.90000000  -1.13710765

"""
    with pytest.raises(ValueError, match="Cannot read .* as a row"):
        extract_energy_data(output, "Actual")


def test_a_surface_over_two_coordinates_is_refused():
    # ORCA 6.1.0, both bond lengths of water.
    output = """
The Calculated Surface using the 'Actual Energy'
   0.80000000   0.90000000 -75.52374303
   0.80000000   1.00000000 -75.53101808
   0.90000000   0.90000000 -75.56174637
   0.90000000   1.00000000 -75.56876043

"""
    with pytest.raises(ValueError, match="scans 2 coordinates instead of one"):
        extract_energy_data(output, "Actual")


def test_a_heading_without_rows_is_passed_over():
    output = """
The Calculated Surface using the 'Actual Energy'

                        *******************************
                        *   FIT OF THE ACT-ENERGY PES *
                        *******************************

The Calculated Surface using the 'Actual Energy'
   1.30000000 -2560.60635235
   1.40000000 -2560.61504461

"""
    x, energy = extract_energy_data(output, "Actual")
    np.testing.assert_array_equal(x.magnitude, [1.3, 1.4])
    np.testing.assert_array_equal(energy.magnitude, [-2560.60635235, -2560.61504461])
