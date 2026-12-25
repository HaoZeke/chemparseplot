# chemparseplot

The highest image on this Grignard path sits 1.223 eV above the reactant.
Turn the molecule, compare the Birkholz structure and follow the band
across a Gaussian process fitted to 4,120 observations.

[![The measured Grignard path rises to 1.223 eV. Steep peaks in the fitted surface lie away from the band. The Birkholz structure sits above the path in the plan.](https://huggingface.co/datasets/HaoZeke/plot-docs/resolve/c455351b1a0e42cc9cf0674a5226416b7066dbf7/methods/grignard-height-web.png)](https://chemparseplot.rgoswami.me/grignard.html)

[Turn the molecule](https://chemparseplot.rgoswami.me/grignard.html) | [Print the plate](https://huggingface.co/datasets/HaoZeke/plot-docs/resolve/c455351b1a0e42cc9cf0674a5226416b7066dbf7/methods/grignard-height.pdf) | [Make a map from Python](https://chemparseplot.rgoswami.me/tutorials/neb-corpus.html) | [Reproduce three MethodsX paths](https://rgpycrumbs.rgoswami.me/tutorials/neb-examples.html)

A carbon cage closes with twelve pentagons and twenty hexagons.
Given just the atomic positions, can we recover all 32 rings?

[![A carbon cage with the twelve pentagons in gold and the twenty hexagons in teal](https://huggingface.co/datasets/HaoZeke/plot-docs/resolve/8b9739e6946cd01ffa137db6d5064d98d557aee0/atlas/cage-web.png)](https://huggingface.co/datasets/HaoZeke/plot-docs/resolve/8b9739e6946cd01ffa137db6d5064d98d557aee0/atlas/cage.pdf)

[Count the rings](https://chemparseplot.rgoswami.me/tutorials/index.html) | [Watch the film (80 s)](https://huggingface.co/datasets/HaoZeke/plot-docs/resolve/8b9739e6946cd01ffa137db6d5064d98d557aee0/atlas/molecular-landscapes.mp4) | [Odysee](https://odysee.com/@rgvids/molecular-landscapes) | [Make a journal figure](https://chemparseplot.rgoswami.me/tutorials/journal_figure.html)

`chemparseplot` reads electronic structure, reaction path and molecular
simulation output into Python. Keep units on the data, plot the measured
points, then decide which interpolation the calculation supports.

The [quickstart](https://chemparseplot.rgoswami.me/quickstart.html) takes a 33 point ORCA scan to a PDF. The lowest sampled
energy is at 0.671 Å. The spacing between samples limits how precisely
we can locate the minimum.

[![Repulsive wall and measured energies in a scan of the hydrogen molecule](https://huggingface.co/datasets/HaoZeke/plot-docs/resolve/8b9739e6946cd01ffa137db6d5064d98d557aee0/atlas/hydrogen-web.png)](https://huggingface.co/datasets/HaoZeke/plot-docs/resolve/8b9739e6946cd01ffa137db6d5064d98d557aee0/atlas/hydrogen.pdf)

![chemparseplot](https://raw.githubusercontent.com/HaoZeke/chemparseplot/main/branding/logo/chemparseplot_logo.png)

[![Tests](https://github.com/HaoZeke/chemparseplot/actions/workflows/build_test.yml/badge.svg)](https://github.com/HaoZeke/chemparseplot/actions/workflows/build_test.yml) [![Policy](https://github.com/HaoZeke/chemparseplot/actions/workflows/policy.yml/badge.svg)](https://github.com/HaoZeke/chemparseplot/actions/workflows/policy.yml) [![Docs](https://github.com/HaoZeke/chemparseplot/actions/workflows/docs.yml/badge.svg)](https://github.com/HaoZeke/chemparseplot/actions/workflows/docs.yml) [![PyPI](https://img.shields.io/pypi/v/chemparseplot)](https://pypi.org/project/chemparseplot/) [![Python](https://img.shields.io/pypi/pyversions/chemparseplot)](https://pypi.org/project/chemparseplot/) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT) [![One Good Tutorial docs checklist v1: adopted](https://onegoodtutorial.org/badge/adopted-v1.svg)](https://onegoodtutorial.org/about/badge/?v=1) [![Hatch project](https://img.shields.io/badge/%F0%9F%A5%9A-Hatch-blueviolet.svg)](https://github.com/pypa/hatch) [![DOI](https://zenodo.org/badge/725730118.svg)](https://doi.org/10.5281/zenodo.18529752)

A **pure-python**[^1] parsing and plotting library for computational chemistry outputs.
`chemparseplot` extracts structured data from the output of the quantum chemistry program (ORCA), eOn, Sella and ChemGP.
It produces publication-quality, unit-aware visualizations with [scientific color maps](https://www.fabiocrameri.ch/colourmaps/).

Install the core for NumPy and Pint. Surface fitting and interpolation
use [rgpycrumbs](https://github.com/HaoZeke/rgpycrumbs) through the `compute` extra. The trajectory readers and
structure strips are in `neb`.

## Installation

```bash
pip install chemparseplot
```

The settings are shared with rgpycrumbs, so there is no `~/.config/chemparseplot`:

```toml
# ~/.config/rgpkgs/config.toml  or  ./rgpkgs.toml
# [pins] lock = "uv.lock"
# [pins.packages] ...
```

For the bond scan and reaction path examples, use the plotting and
compute extras. The compute extra includes ASE and SciPy.

```bash
uv pip install "chemparseplot[plot,neb,compute]"
```

For development:

```bash
git clone https://github.com/HaoZeke/chemparseplot
cd chemparseplot
uv sync --all-extras
```

The [installation guide](https://chemparseplot.rgoswami.me/howto/install.html)
maps the imports in the archived saddle searches to the current rgpycrumbs
routines. The [five-site example](https://chemparseplot.rgoswami.me/tutorials/neb-corpus.html)
starts with a band and produces an interactive energy map.

## Ecosystem Overview

`chemparseplot` is part of the `rgpkgs` suite of interlinked libraries (hub: `rgpycrumbs`).

- Hub / CLI: [`rgpycrumbs`](https://github.com/HaoZeke/rgpycrumbs)
- Inputs: [`pychum`](https://github.com/HaoZeke/pychum)
- CON/convel I/O: [`readcon-core`](https://github.com/lode-org/readcon-core) (PyPI: [`readcon`](https://pypi.org/project/readcon/))
- Engine: [eOn](https://eondocs.org)

![pychum writes the input of eOn and ORCA, and chemparseplot reads their output for the tools of rgpycrumbs](https://raw.githubusercontent.com/HaoZeke/chemparseplot/main/branding/logo/ecosystem.png)

## Features

- **Parsing** computational chemistry output files into structured data.
- **Plotting** with [scientific color maps](https://www.fabiocrameri.ch/colourmaps/) (camera-ready).
- **Unit preserving** throughout via `pint`.
- **Optional computation** via [`rgpycrumbs`](https://github.com/HaoZeke/rgpycrumbs) for surface fitting, interpolation, and structure analysis (not a hard dependency).
- **NEB stitching** (`stitch_neb_segments`) for continuous multi-segment bands across chained minimizations (v1.8+).
- **Metadata-native eOn** `.con` frames ([readcon-core](https://github.com/lode-org/readcon-core); prefer JSON metadata energies over `.dat` tables) and typed parser results for NEB and single-ended tools.
- **Unit-aware NEB/optimization plot helpers** (`convert_neb_values`, shared strip rendering) used by `rgpycrumbs` CLIs.

### Supported Engines

- ORCA (**5.x**)
  - Geometry scan (`OPT`) energy profiles.
  - Nudged elastic band (NEB) path visualization.
- eOn
  - Saddle search parsing for the dimer and Gaussian process regression dimer (GPRD) methods, with their optimizers such as `lbfgs`.
  - NEB energy profiles and 2D surface projections of the path.
- Sella
  - Saddle point optimization result parsing.
- GPRidge and gprn
  - Final bands, measured force calls and selected outer iterations in HDF5.
- Landfold
  - Occupancy grids with the original cell boundaries and missing cells intact.
- PLUMED
  - Direct reconstruction of a bias on periodic coordinates.
- Trajectory formats
  - HDF5 trajectories (ChemGP output with pre-computed forces).
  - Generic ASE-readable formats (extxyz, .traj) for NEB analysis.

## Documentation

Full documentation is at <https://chemparseplot.rgoswami.me>.
This includes:

- A [quickstart guide](https://chemparseplot.rgoswami.me/quickstart.html)
- [Tutorials](https://chemparseplot.rgoswami.me/tutorials/index.html) for common workflows
- [API reference](https://chemparseplot.rgoswami.me/apidocs/index.html)

[llms.txt](https://chemparseplot.rgoswami.me/llms.txt) lists the pages with a line on what each covers, and [llms-full.txt](https://chemparseplot.rgoswami.me/llms-full.txt) has their text in one file.
The [worked examples](https://github.com/HaoZeke/chemparseplot/tree/main/skills) cover reading an ORCA scan, adding a parser and finding the source of a documentation page.

## Contributing

Contributions are welcome.
See [CONTRIBUTING.md](https://github.com/HaoZeke/chemparseplot/blob/main/CONTRIBUTING.md) for development setup and guidelines, and the [Code of Conduct](https://github.com/HaoZeke/chemparseplot/blob/main/CODE_OF_CONDUCT.md).

For bug reports or questions, open an issue on [GitHub](https://github.com/HaoZeke/chemparseplot/issues).

## Releases

The version comes from the newest git tag, so no file states it for the build.
A change that a user notices adds a file to `doc/release/upcoming_changes`.
A maintainer releases as the [shared guide](https://github.com/stackhands/.github/blob/main/RELEASING.md) describes.

## License

`chemparseplot` is released under the Massachusetts Institute of Technology (MIT) License.
This is an academic resource, so **please cite** it as much as possible via:

- The [Zenodo digital object identifier (DOI)](https://doi.org/10.5281/zenodo.18529752) for general use.
- The `wailord` paper for ORCA usage.

## Acknowledgments

This project builds on work supported by the University of Iceland and the Icelandic Research Fund.
`chemparseplot` relies on [`rgpycrumbs`](https://github.com/HaoZeke/rgpycrumbs) for computational modules.

[^1]: To distinguish it from my other thin-python wrapper projects
