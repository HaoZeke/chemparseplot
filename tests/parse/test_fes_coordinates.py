"""Grid and table readers keep sample identities and thermal metadata."""

import numpy as np
import pytest

from chemparseplot.parse.landfold import load_fes_csv
from chemparseplot.parse.representation import load_energy_table

pytestmark = pytest.mark.pure


def test_coordinate_order_and_mask(tmp_path):
    grid = tmp_path / "shuffled.csv"
    grid.write_text(
        "# landfold-kt: 0.168\n# x y F rho\n"
        "1 5 1 11\n0 4 0 10\n0 5 nan 0\n1 4 2 12\n"
    )
    result = load_fes_csv(grid, kt=0.25)
    np.testing.assert_array_equal(result.x, [0, 1])
    np.testing.assert_array_equal(result.y, [4, 5])
    np.testing.assert_array_equal(result.free_energy, [[0, 2], [np.nan, 1]])
    np.testing.assert_array_equal(result.density, [[10, 12], [0, 11]])
    assert result.kt == 0.25
    assert result.metadata["csv_kt"] == 0.168
    with pytest.raises(ValueError, match="load_fes_csv"):
        load_energy_table(grid)


def test_single_cell_and_subpicounit_spacing(tmp_path):
    grid = tmp_path / "small.csv"
    grid.write_text("0 1 3\n")
    np.testing.assert_array_equal(load_fes_csv(grid).free_energy, [[3]])
    grid.write_text("0 1 3\n1e-14 1 2\n")
    np.testing.assert_array_equal(load_fes_csv(grid).free_energy, [[3, 2]])


@pytest.mark.parametrize(
    ("body", "error"),
    [
        ("0 0 1\n1 0 1\n1 1 2\n1 1 3\n", "duplicate coordinate"),
        ("nan 0 1 1\n", "coordinates"),
        ("0 1 inf 0\n", "free energy"),
        ("0 1 0 -1\n", "density"),
        ("0 1 0 inf\n", "density"),
        ("# landfold-kt: 1\n# landfold-kt: 2\n", "duplicate"),
        ("# landfold-schema: landfold.fes.v1\n" * 2, "duplicate"),
        ('# landfold-provenance: {"schema":"landfold.provenance.v1"}\n' * 2, "duplicate"),
    ],
)
def test_invalid_grid(tmp_path, body, error):
    grid = tmp_path / "invalid.csv"
    grid.write_text(body)
    with pytest.raises(ValueError, match=error):
        load_fes_csv(grid)


def test_plain_fes_is_not_a_force_table(tmp_path):
    path = tmp_path / "bare.csv"
    path.write_text("# x y F rho\n0 1 3 2\n")
    with pytest.raises(ValueError, match="load_fes_csv"):
        load_energy_table(path)
