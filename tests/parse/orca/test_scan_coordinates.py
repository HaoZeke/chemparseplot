"""Verify the surface table against each pair of hydrogen coordinates."""

import gzip
import re
from pathlib import Path

import numpy as np
import pytest

from chemparseplot.api import extract_orca_geomscan_energy


def test_surface_axis_matches_all_hydrogen_separations():
    path = Path(__file__).parents[3] / "docs/source/tutorials/orca/data/scanuhf.gz"
    with gzip.open(path, "rt") as source:
        output = source.read()
    points, energy = extract_orca_geomscan_energy(output, "Actual")
    steps = re.split(r"RELAXED SURFACE SCAN STEP\s+\d+", output)[1:]
    assert len(steps) == len(points) == len(energy) == 33
    distances = []
    for step in steps:
        geometry = step.split("CARTESIAN COORDINATES (ANGSTROEM)", 1)[1]
        rows = re.findall(r"^ +H +([0-9. -]+)$", geometry, re.MULTILINE)[:2]
        xyz = np.array([row.split() for row in rows], dtype=float)
        assert xyz.shape == (2, 3)
        distances.append(np.linalg.norm(xyz[0] - xyz[1]))
    np.testing.assert_allclose(
        points.to("angstrom").magnitude, distances, atol=1e-6, rtol=0
    )


@pytest.mark.parametrize("kind", ["Angle", "Dihedral"])
def test_angles_and_headerless_override(kind):
    table = (
        "The Calculated Surface using the SCF energy\n"
        "   1.0000  -0.75\n   2.0000  -0.76\n"
    )
    header = f" {kind} (  1,   0,   2): range= 1 .. 2  steps = 2\n"
    angle, _ = extract_orca_geomscan_energy(header + table, "SCF")
    np.testing.assert_allclose(angle.to("radian").magnitude, np.deg2rad([1, 2]))
    distance, _ = extract_orca_geomscan_energy(table, "SCF", coordinate_unit="angstrom")
    np.testing.assert_array_equal(distance.to("angstrom").magnitude, [1, 2])
