---
jupytext:
  formats: ipynb,md:myst
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.15.2
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3

---

```{code-cell} ipython3
%matplotlib inline
import gzip
from pathlib import Path
from ase.build import molecule
import matplotlib.pyplot as plt

from chemparseplot.parse.orca import geomscan
```

# Geometry scan

![Hydrogen distance and the 33 energies measured with the quantum chemistry program (ORCA)](/_figures/atlas/hydrogen-web.png)

Often it is of interest to scan for energies over a particular aspect of
molecular geometry. Here we consider the example of scanning over the bond
length of the H2 molecule.

## System construction

For simplicity, we will just use `ase` for this:

```{code-cell} ipython3
h2 = molecule("H2")
print(h2.get_chemical_formula(), h2.get_distance(0, 1))
```

The example includes the coordinates in `data/h2_base.xyz`. Open them with `ase gui data/h2_base.xyz` or similar, to see[^1]:

![H2 Molecule](./img/h2mol.png)

Note that for `ORCA`, we need the "plain" `.xyz` file, so we need to remove the
metadata added by `ase`, hence the newline comment.

+++

### ORCA input

To run `orca`, we can use an input file such as:

```yaml
!OPT UHF def2-SVP
%geom Scan
 # B <atmid1> <atmid2> = init, final, npoints
 # The two limits are H–H distances in angstroms.
 B 0 1 = 7.5589039543, 0.2116708996, 33
 end
end
*xyzfile 0 1 h2_base.xyz
```

## Execution

Following standard ORCA execution steps, we run[^2]:

```bash
export PATH=$PATH:/blah/orca_5_0_4_linux_x86-64_openmpi411/
mkdir uhf
cp orca.inp h2_base.xyz uhf
cd uhf
"$(command -v orca)" orca.inp 2>&1 | tee scan_uhf
```

Also because it is annoying to keep blobs of text, and because it is large:

```bash
gzip -9 -c scan_uhf > scanuhf.gz
mv scanuhf.gz ../data/
```

## Analysis with `chemparseplot`

Now we can finally get to the good bit. Rather than painstakingly parsing "by
eye" the `scan_uhf` file, we will simply use `chemparseplot`:

```{code-cell} ipython3
orcaout = gzip.open(Path("data/scanuhf.gz"), 'rt').read()
act_energy = geomscan.extract_energy_data(orcaout, "Actual")
print(act_energy)
```

After parsing the file with `chemparseplot`, check the first distance against the coordinates printed for step 1. The two
hydrogen atoms have z coordinates of +3.779452 and -3.779452 Å. Their
separation is 7.558904 Å, the number in the first column of the surface
table. The bond scan header lets the parser attach angstroms. A table
copied without that header needs `coordinate_unit="angstrom"` to carry
the same information.

```{code-cell} ipython3
print(act_energy[0][0], act_energy[0][0].to('bohr'))
```

### Plot the scan

The lowest sampled energy occurs at about 0.671 Å. The spacing between
samples is 0.230 Å, so that grid point leaves a 0.230 Å bound on the
equilibrium distance.
The scan runs from long to short distances, so put the distances in increasing
order for the interpolating spline. Subtract the smallest sampled energy before
converting to electron volts.

```{code-cell} ipython3
import numpy as np
from chemparseplot.plot.structs import TwoDimPlot, XYData

distance, energy = act_energy
order = np.argsort(distance.magnitude)
minimum = energy.argmin()
print(f"Lowest sample at {distance[minimum].to('angstrom'):.4f}")
relative = energy - energy[minimum]
scan = TwoDimPlot(figsize=(6, 3.8))
scan.set_labels("H–H distance", "Energy above the lowest sample")
scan.set_units("angstrom", "electron_volt")
scan.add_data(XYData("UHF scan", distance[order], relative[order]))
plt.show()
```

In the scan plot, the dots show the geometries evaluated by ORCA.
The interpolating line connects them.
A minimum between the dots would require another electronic structure calculation to check.

[^1]: I use [ChemCraft](https://chemcraftprog.com/) for visualization
[^2]: Discussed in more detail in computational chemistry documentation
