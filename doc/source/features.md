# Features

::::{grid} 1 2 2 4
:gutter: 2

:::{grid-item-card} Parse
:class-card: sd-shadow-sm

Extract structured tables and ASE structures from engine outputs.
:::

:::{grid-item-card} Units
:class-card: sd-shadow-sm

`pint` quantities across parsers and plotters prevent silent eV/kcal mix-ups.
:::

:::{grid-item-card} Surfaces
:class-card: sd-shadow-sm

Gradient-enhanced GPs via `rgpycrumbs.surfaces`, optional `SurfaceFitConfig`.
:::

:::{grid-item-card} CLI suite
:class-card: sd-shadow-sm

Call from `rgpycrumbs eon plt-*` with Tom's Obvious Minimal Language (TOML) `--config` for dense option sets.

:::

:::{grid-item-card} Configuration (CON) I/O
:class-card: sd-shadow-sm

[readcon-core](https://github.com/lode-org/readcon-core) (PyPI: [readcon](https://pypi.org/project/readcon/)) via `chemparseplot.parse.con`.
:::

:::{grid-item-card} Primitive rings
:class-card: sd-shadow-sm

`rgpycrumbs geom plt-rings` draws the faces `ringNetwork` returns, and the bridges between them, through `chemparseplot.plot.rings` and xyzrender. `rgpycrumbs geom plt-rings-track` labels a centre on each frame and counts hops of the terminal ring.
:::
::::

## Data flow

```{mermaid}
flowchart LR
  OUT[Engine outputs] --> PARSE[chemparseplot.parse]
  PARSE --> COORDS[RMSD / energy arrays]
  COORDS --> FIT{SurfaceFitConfig auto_thin?}
  FIT -->|default off| FULL[Full cloud fit]
  FIT -->|opt-in| THIN[Even subsample + endpoints]
  FULL --> GP[rgpycrumbs.surfaces]
  THIN --> GP
  GP --> FIG[Publication figure]
```

```{important}
`auto_thin` defaults to **false**. Enable via `SurfaceFitConfig` or the
matching keys in rgpycrumbs plot TOML when dense force-eval movies make
`grad_imq` non-finite.
```

- **Parsing** computational chemistry output files into structured data
- **Plotting** with [scientific color maps](https://www.fabiocrameri.ch/colourmaps/)
  (camera-ready)
- **Journal figures** at the exact column widths and text sizes of five journals, in the Ruhi palette
- **Unit preserving** throughout via `pint`
- **Computation** delegated to [`rgpycrumbs`](https://github.com/HaoZeke/rgpycrumbs)
  for surface fitting, interpolation, and structure analysis
- **Concurrent** root-mean-square deviation (RMSD) landscape calculations via `ThreadPoolExecutor`

## Journal figures

Figures sized and styled for the journal they go to (`chemparseplot.plot.journal`, `chemparseplot.plot.palette`):

- **Presets**: column widths, LaTeX text sizes, smallest lettering, thinnest line and raster resolution
  - `acs`: Journal of Chemical Theory and Computation, Journal of Chemical Information and Modeling
  - `aip`: The Journal of Chemical Physics
  - `elsevier`: Computer Physics Communications
  - `rsc`: Physical Chemistry Chemical Physics
- **Derived style**: line widths, tick lengths, gaps and marker sizes from the text size
- **Standards**: proportions from ISO 3098-1 and ISO 128-2 of the International Organization for Standardization (ISO)
- **Annotations**: direct line labels, legends placed off the data and panel letters
- **Numbers**: plain from 0.1 to 1000, and log scales for relative errors
- **Colour**: the Ruhi palette and the perceptually ordered `ruhi_seq` and `ruhi_div` maps
- **Contrast**: checked against the Web Content Accessibility Guidelines
- **Colour-vision deficiency**: CIEDE2000 separation checked under simulated protan, deutan and tritan vision
- **Figures**: nudged elastic band (NEB) energy profile with earlier bands, energy landscape and convergence panels
- **Output**: PDF, SVG and raster files at the exact figure size with TrueType fonts embedded

## Supported engines

Parsers and plotters support the quantum chemistry program (ORCA), eOn, Sella, and ChemGP.

### ORCA (5.x)

- Geometry scan (`OPT`) energy profiles
- Nudged elastic band (`NEB`) path visualization over the linearized reaction
  coordinate

### eOn

- Saddle search parsing tracks optimizer status across Dimer, Gaussian process regression dimer (GPRD), and limited-memory Broyden-Fletcher-Goldfarb-Shanno (LBFGS) runs
- NEB path energy profiles with RMSD landscape projections

### Sella

- Saddle point optimization result parsing

### ChemGP

GP-based optimization visualization from HDF5 output (`chemparseplot.plot.chemgp`):

- **1D plotnine charts**: convergence curves, random Fourier features (RFF) quality sweeps, NEB energy
  profiles, farthest point sampling (FPS) subset scatter (principal component analysis (PCA) projection)
- **2D matplotlib maps**: potential energy surface (PES) contour with NEB path overlay, GP surrogate
  progression panels, maximum a posteriori negative log-likelihood (MAP-NLL) landscape, variance overlay with hatching,
  trust region illustration, hyperparameter sensitivity grid

plotnine and pandas are imported when a line chart is first drawn, so the surfaces need only matplotlib.

### Surrogate-assisted searches

Records and figures for searches that spend a counted number of oracle calls
and answer the rest from a fitted surrogate
(`chemparseplot.parse.surrogate`, `chemparseplot.plot.surrogate`):

- **Records**: band history, search history by oracle call, single-ended
  (dimer) history, campaign table; filled by a gpr_optim campaign parser and
  an ASE/CatLearn ML-NEB parser
- **Figures**: draw energy profiles with posterior mean and true evaluations, band
  evolution, and convergence against oracle calls with acquisition events. Additional panels show model
  diagnostics, reaction-valley views, dimer curvature and force, campaign dumbbells, pass matrices, wall time, scaling, and efficiency.
- **Output**: `chemparseplot.plot.provenance.save_with_provenance` writes
  byte-reproducible Portable Network Graphics (PNG), PDF and SVG that embed the SHA-256 of the inputs

### Trajectory formats

- HDF5 trajectories from ChemGP output (pre-computed forces and reaction
  coordinates)
- Generic ASE-readable formats (extxyz, `.traj`) for NEB analysis with
  tangent force computation and RMSD landscape coordinates

- **eOn ConFrame series** (`parse.eon.frame_series`): energies and trajectory data transfer object (DTO) values from recorded frames for object-plot adapters.

## Cite the figure and the method

We report the software citation for the version we compute figures with.
The [five-site projection](tutorials/neb-corpus) uses the two-dimensional
RMSD construction. Search for **RMSD** in the collection to find the
paper and export its BibTeX alongside the software record.

```{ookcite-cite}
:cff: ../../CITATION.cff
:collection: eon
```

```{ookcite-collection} eon
:title: eOn and the analysis of reaction paths
:group: year
:facets: true
```

```{ookcite-bib} eon
:collapsed: true
```
