---
name: chemparseplot-orca-scan
description: Read a relaxed surface scan from the quantum chemistry program (ORCA), a `%geom Scan` over a bond, with chemparseplot and plot its energy curve. Covers `chemparseplot.parse.orca.geomscan.extract_energy_data`, the two surface tables ORCA prints, the unit of the distances, the table name it matches case by case, and `chemparseplot.plot.geomscan.plot_energy_paths`, which needs sorted distances and the compute extra. Use when asked for the energies, the minimum or a figure of an ORCA scan, or when a scan comes out 1.89 times too short.
license: See LICENSE in the chemparseplot repository
compatibility: scripts/scan_table.py needs chemparseplot alone (numpy and pint). scripts/plot_scan.py also needs the plot and compute extras. Python 3.11 or newer. Checked on Linux against ORCA 5.0.4 output.
---

# ORCA relaxed surface scans with chemparseplot

## What ORCA writes

The ORCA tutorial of chemparseplot, `docs/source/tutorials/orca/geomscan.md`, scans the bond of H2 with

```text
!OPT UHF def2-SVP
%geom Scan
 B 0 1 = 7.5589039543, 0.2116708996, 33
 end
end
*xyzfile 0 1 h2_base.xyz
```

`B 0 1` is the bond between atoms 0 and 1 (ORCA counts from 0), stepped from the first value to the second in 33 constrained optimisations.
Near the end of the output ORCA prints two tables with one row per step, the coordinate and then the energy in hartree.

```text
The Calculated Surface using the 'Actual Energy'
   7.55890395  -0.74239862
   7.32930292  -0.74349939
...
The Calculated Surface using the SCF energy
...
```

The output of that run is in the repository as `docs/source/tutorials/orca/data/scanuhf.gz`.

## Read it

`extract_energy_data` takes the text of the output as a string, and the table name, `"Actual"` or `"SCF"`.
It returns two pint quantities:

```python
import gzip

from chemparseplot.parse.orca import geomscan

with gzip.open("../../docs/source/tutorials/orca/data/scanuhf.gz", "rt") as fh:
    text = fh.read()
distance, energy = geomscan.extract_energy_data(text, "Actual")
print(len(distance), distance.units, energy.units)
assert len(distance) == 33
```

which prints `33 angstrom hartree`.
Run from this directory in a chemparseplot checkout, the block reads the tutorial run.
`chemparseplot.api.extract_orca_geomscan_energy(text)` is the same function with `"Actual Energy"` as the default table.

## The length unit

The header of the scan says what ORCA scanned, so the distances of a bond scan come back in ångström, as ORCA printed them.
At step 1 the Cartesian coordinates in the output put the two atoms 7.558904 Å apart, and the first row of the table is 7.55890395.

A table without its header comes back as bohr, so state the unit of such a table:

```python norun
distance, energy = geomscan.extract_energy_data(table, "Actual", coordinate_unit="angstrom")
```

`scripts/scan_table.py` does not take the label on trust.
It rebuilds the scanned bond from the geometry of step 1 and keeps the unit that matches the first row, to 1e-3 Å, and it stops when neither ångström nor bohr matches.
Only bond scans were checked.

## Which table

- The name is pasted into a regular expression and matched as written: `"actual"`, `"ACTUAL"` and `"scf"` find nothing.
  A name that matches nothing returns two empty arrays, with no error or warning, so check the length.
- `"Actual"` is the total energy the optimiser used and `"SCF"` the self-consistent field (SCF) energy alone.
  In the tutorial run, plain unrestricted Hartree-Fock (UHF), the two tables are the same.
  `scripts/scan_table.py` compares them.
- Only one-coordinate scans were checked.
  The pattern reads two numbers per row.

## Plot it

```python norun
import numpy as np

from chemparseplot.plot.geomscan import plot_energy_paths
from chemparseplot.plot.structs import EnergyPath

order = np.argsort(distance.magnitude)
plotter = plot_energy_paths(
    [EnergyPath("H2 scan", distance[order], energy[order])],
    {"distance": "angstrom", "energy": "eV"},
)
plotter.fig.savefig("scan.png")
```

`plot_energy_paths` takes a list of `EnergyPath(label, distance, energy)`, converts each to the units given, draws a spline through the points and returns a `BasePlotter` with `.fig` and `.ax`.

- Sort first.
  ORCA scans run in the order of the input, here from long to short, and the spline then fails with `ValueError: Error on input data`.
- It imports `rgpycrumbs.interpolation` when called, and that needs scipy.
  The compute extra installs both:

  ```bash
  pip install "chemparseplot[plot,compute]"
  ```

- `BasePlotter` calls `plt.style.use("bmh")`, which changes the matplotlib style for every later figure of the session.
- `TwoDimPlot`, which the tutorial uses next, takes `XYData(label, x, y)`, not `EnergyPath`.
  Given an `EnergyPath` it raises `AttributeError: 'EnergyPath' object has no attribute 'x'`.

## Check

```bash
python scripts/scan_table.py [ORCA_OUTPUT]
python scripts/plot_scan.py [ORCA_OUTPUT [PNG]]
```

Both read the tutorial run when no file is given, plain or gzipped.
`scripts/scan_table.py` prints how it settled the unit, then the scan in ångström, hartree and eV above the lowest point.

```text
step 1: atoms 1 and 0 are 7.558904 angstrom apart
table, first row: 7.55890395, so the column is in angstrom
chemparseplot labels it angstrom
33 points; the SCF table is the same
step  r / angstrom    E / hartree  E - Emin / eV
   1      7.558904    -0.74239862      10.384969
...
  31      0.670873    -1.12403918       0.000000  <- lowest
```

`scripts/plot_scan.py` sorts the points, draws them with `plot_energy_paths` and checks that the file is a Portable Network Graphics (PNG) image.
Without the PNG argument it draws into a temporary directory, which is how CI runs it.
