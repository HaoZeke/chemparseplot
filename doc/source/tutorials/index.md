# Choose a calculation

## Count the rings in a carbon cage

![A carbon cage with its twelve pentagons and twenty hexagons](/_figures/atlas/cage-web.png)

ASE supplies the positions of 60 atoms. Join neighbours within 1.65 Å and
ask d-SEAMS for the primitive rings up to size six. From a checkout run
`uv run --extra rings --extra neb --extra plot python` and enter the following.

```python
from ase.build import molecule
from chemparseplot.plot.rings import ring_report

carbon = molecule("C60")
report = ring_report(carbon.get_chemical_symbols(), carbon.positions,
                     cutoff=1.65, max_depth=6)
print(len(report.bonds), report.census)
```

```text
90 {5: 12, 6: 20}
```

Each bond edge in the 60-atom cage belongs to two ring faces. Counting the edges around the faces
gives 12 * 5 + 20 * 6 = 180, twice the number of bonds.
The [plate source](https://github.com/HaoZeke/rgpycrumbs/tree/main/examples/plot_atlas)
uses the returned ring indices to draw the polygons.

## Follow the energy

- [Read a quantum chemistry program (ORCA) geometry scan](orca/geomscan.md) and check which units the output carries.
- [Inspect an ethane saddle search](eon/saddle.md) and compare the endpoint barrier with the optimization history.
- [Set a band to journal width](journal_figure.rst) and check the size of the exported PDF.

![The profile of a Diels-Alder reaction and its two forming bonds](/_figures/atlas/reaction-web.png)

## Work with a grid

Compare a [Landfold histogram](../howto/create_landfold_fes.rst) with the
[surfaces in ChemGP](chemgp/surfaces.md). The first retains empty cells.
The second uses models to interpolate between observations.

![A periodic bias map on a flat grid and on the corresponding torus](/_figures/atlas/hills-web.png)

In this [periodic example](https://github.com/HaoZeke/rgpycrumbs/blob/main/examples/plot_atlas/observations.py)
the two edges of each angle represent the same point. Summing 96 synthetic
PLUMED hills illustrates the wrapping. The colour is in units of one hill
height.

```{toctree}
:maxdepth: 2
:caption: Worked calculations

chemgp/index
orca/geomscan
eon/saddle
```
