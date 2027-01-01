---
jupytext:
  formats: ipynb,md:myst
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3

---

# How high is the barrier to rotating ethane?

The dimer search in [this eOn run](https://github.com/HaoZeke/rgpycrumbs/tree/6ac8e3e2e1c8b355da5d1cfb9a4677a87f491f43/docs/orgmode/tutorials/data/ethane/saddle_search)
uses GFN2-xTB. The highest energy the optimizer visits is over 1 eV above the
minimum. Using that number as a barrier would be a sizeable mistake.

This dimer run includes `results.dat` with both endpoint energies in eV,
`pos.con` with the minimum, `saddle.con` with the saddle and `climb.con` with
the iteration history. [The generator](https://github.com/HaoZeke/rgpycrumbs/blob/6ac8e3e2e1c8b355da5d1cfb9a4677a87f491f43/docs/generate_singleended_data.py)
also minimizes on both sides of the saddle.

![Structure of ethane with the energy and curvature of each dimer iteration](/_figures/atlas/saddle-web.png)

## Compare the endpoints

Install `chemparseplot[neb]` to read the coordinates and the
`config.ini` next to them. The parser asks [rgconf](https://github.com/OmniPotentRPC/rgconf)
which estimator the run selected. A missing setting leaves the estimator
unspecified.

```{code-cell} ipython3
from pathlib import Path
from chemparseplot.basetypes import SpinID
from chemparseplot.parse.eon.saddle_search import parse_eon_saddle

job = Path("data")
result = parse_eon_saddle(job, SpinID(mol_id=1, spin="singlet"))
print(result.termination_status, result.iter_steps, result.pes_calls)
print(f"{result.saddle_energy:.6f} − ({result.init_energy:.6f}) = {result.barrier:.6f} eV")
```

The estimator run took 38 steps and 157 force evaluations.
Subtracting the energy of the minimum from that of the saddle gives **0.112429 eV**.
An incomplete results file can still report the number of calls.
Check `success` and the termination status before including a run in a comparison.

## Follow the search

The movie carries the energy change and the lowest curvature in its frame headers.
Use these measurements to see how the search reached the saddle.

```{code-cell} ipython3
%matplotlib inline
import matplotlib.pyplot as plt
from chemparseplot.parse.eon.dimer_trajectory import load_dimer_trajectory

history = load_dimer_trajectory(job).dat_df
step = history["iteration"].to_numpy()
fig, (a, b) = plt.subplots(2, 1, sharex=True, figsize=(7, 5), layout="constrained")
a.plot(step, history["delta_e"], color="#005e56", lw=2)
a.axhline(result.barrier, color="#a84220", ls="--", label="Barrier from the endpoints")
a.legend(frameon=False)
a.set_ylabel("Relative energy (eV)")
b.plot(step, history["eigenvalue"], color="#394891", lw=2)
b.axhline(0, color="0.5", lw=0.8)
b.set(xlabel="Dimer iteration", ylabel="Curvature (eV/Å²)")
plt.show()
```

The last curvature in the movie is negative, about -0.31 eV/Å².
A full Hessian would be needed to count unstable modes.
The peak in the upper trace describes the route the optimizer took to reach the saddle.

Data from [rgpycrumbs](https://github.com/HaoZeke/rgpycrumbs/blob/6ac8e3e2e1c8b355da5d1cfb9a4677a87f491f43/LICENSE), © Rohit Goswami, Massachusetts Institute of Technology (MIT).
