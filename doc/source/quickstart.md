# From a scan to a figure

The [quantum chemistry program (ORCA) example](tutorials/orca/geomscan.md) contains 33 calculations on
a pair of hydrogen atoms. Which one has the lowest energy?

![A 33 point scan of the hydrogen bond distance. The lowest sampled energy occurs at 0.671 Å.](/_figures/atlas/hydrogen-web.png)

## Open the example

Start at the root of a checkout so both the scan and the saddle search
sit on disk. The plot extra supplies Matplotlib, and the nudged elastic band (NEB)
extra includes the trajectory readers. The compute extra supplies the
rgpycrumbs interpolator, which uses SciPy.

```bash
git clone https://github.com/HaoZeke/chemparseplot
cd chemparseplot
uv run --extra plot --extra neb --extra compute --with scipy python
```

For use with your own files, `uv pip install 'chemparseplot[plot,neb,compute]' scipy`
installs the same plotting tools into an active environment.

## Read the energy table

```python
import gzip
from pathlib import Path
import numpy as np
from chemparseplot.api import extract_orca_geomscan_energy

data = Path("doc/source/tutorials")
with gzip.open(data / "orca/data/scanuhf.gz", "rt") as source:
    distance, energy = extract_orca_geomscan_energy(source.read())

lowest = int(energy.argmin())
print(len(distance), distance.units, energy.units)
print(f"{distance[lowest].to('angstrom').magnitude:.3f} Å")
```

```text
33 angstrom hartree
0.671 Å
```

The parser reads the scan header. If you have only the two columns,
pass `coordinate_unit="angstrom"` for this scan. The difference matters.
Treating 7.5589 as bohr would put the first two atoms about 4 Å apart,
even though their printed coordinates put them 7.5589 Å apart.

## Draw the curve

The calculation proceeds from large to small separation. Sort by distance
for the interpolant, then use the same permutation for the energies.
The subtraction sets the lowest sample to zero before unit conversion.

```python
from chemparseplot.plot.structs import TwoDimPlot, XYData

order = np.argsort(distance.magnitude)
relative = energy - energy[lowest]
plot = TwoDimPlot(figsize=(6, 3.8))
plot.set_labels("H–H distance", "Energy above the lowest sample")
plot.set_units("angstrom", "electron_volt")
plot.add_data(XYData("UHF scan", distance[order], relative[order]))
plot.fig.savefig("hydrogen.pdf")
```

Open `hydrogen.pdf`. The curve rises sharply at small distances. Only the
dots correspond to electronic structure calculations.

## Compare the ends of a saddle search

The [ethane example](tutorials/eon/saddle.md) has a different energy
reference. Here the barrier is measured from the initial minimum.

```python
from chemparseplot.basetypes import SpinID
from chemparseplot.parse.eon.saddle_search import parse_eon_saddle

job = data / "eon/data"
result = parse_eon_saddle(job, SpinID(mol_id=1, spin="singlet"))
print(f"{result.barrier:.6f} eV")
```

The barrier is 0.112429 eV. Compare it with the peak of the optimizer
trace below. A high-energy step on the way to a saddle need not be the
saddle itself.

![Ethane dimer search with a high early maximum and negative final curvature](/_figures/atlas/saddle-web.png)

[Choose another calculation](tutorials/index.md) or
[prepare a journal figure](tutorials/journal_figure.rst).
