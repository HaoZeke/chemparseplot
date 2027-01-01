# chemparseplot

The highest image on this Grignard path sits 1.223 eV above the reactant.
Turn the molecule, compare the Birkholz structure and follow the band
across a Gaussian process fitted to 4,120 observations.

[![The measured Grignard path rises to 1.223 eV. Steep peaks in the fitted surface lie away from the band. The Birkholz structure sits above the path in the plan.](https://huggingface.co/datasets/HaoZeke/plot-docs/resolve/c455351b1a0e42cc9cf0674a5226416b7066dbf7/methods/grignard-height-web.png)](https://chemparseplot.rgoswami.me/grignard.html)

[Turn the molecule](https://chemparseplot.rgoswami.me/grignard.html) · [Print the plate](https://huggingface.co/datasets/HaoZeke/plot-docs/resolve/c455351b1a0e42cc9cf0674a5226416b7066dbf7/methods/grignard-height.pdf) · [Make a map from Python](https://chemparseplot.rgoswami.me/tutorials/neb-corpus.html) · [Reproduce three MethodsX paths](https://rgpycrumbs.rgoswami.me/tutorials/neb-examples.html)

A carbon cage closes with twelve pentagons and twenty hexagons.
Given just the atomic positions, can we recover all 32 rings?

[![A carbon cage with the twelve pentagons in gold and the twenty hexagons in teal](https://huggingface.co/datasets/HaoZeke/plot-docs/resolve/8b9739e6946cd01ffa137db6d5064d98d557aee0/atlas/cage-web.png)](https://huggingface.co/datasets/HaoZeke/plot-docs/resolve/8b9739e6946cd01ffa137db6d5064d98d557aee0/atlas/cage.pdf)

[Count the rings](https://chemparseplot.rgoswami.me/tutorials/index.html) · [Watch the film (80 s)](https://huggingface.co/datasets/HaoZeke/plot-docs/resolve/8b9739e6946cd01ffa137db6d5064d98d557aee0/atlas/molecular-landscapes.mp4) · [Odysee](https://odysee.com/@rgvids/molecular-landscapes) · [Make a journal figure](https://chemparseplot.rgoswami.me/tutorials/journal_figure.html)

`chemparseplot` reads electronic structure, reaction path and molecular
simulation output into Python. Keep units on the data, plot the measured
points, then decide which interpolation the calculation supports.

For an electronic structure example, the [quickstart](https://chemparseplot.rgoswami.me/quickstart.html) takes a 33 point ORCA scan to a PDF. The lowest sampled
energy is at 0.671 Å. The spacing between samples limits how precisely
we can locate the minimum.

[![Repulsive wall and measured energies in a scan of the hydrogen molecule](https://huggingface.co/datasets/HaoZeke/plot-docs/resolve/8b9739e6946cd01ffa137db6d5064d98d557aee0/atlas/hydrogen-web.png)](https://huggingface.co/datasets/HaoZeke/plot-docs/resolve/8b9739e6946cd01ffa137db6d5064d98d557aee0/atlas/hydrogen.pdf)


# Table of Contents

-   [About](#about)
    -   [Installation](#installation)
    -   [Ecosystem overview](#ecosystem-overview)
    -   [Features](#features)
        -   [Supported engines](#supported-engines)
    -   [Documentation](#documentation)
    -   [Contributing](#contributing)
    -   [Release process](#release-process)
-   [License](#license)
-   [Acknowledgments](#acknowledgments)


<a id="about"></a>

# About

![img](https://raw.githubusercontent.com/HaoZeke/chemparseplot/main/branding/logo/chemparseplot_logo.png)

[![Tests](https://github.com/HaoZeke/chemparseplot/actions/workflows/build_test.yml/badge.svg)](https://github.com/HaoZeke/chemparseplot/actions/workflows/build_test.yml) [![Linting](https://github.com/HaoZeke/chemparseplot/actions/workflows/ci_prek.yml/badge.svg)](https://github.com/HaoZeke/chemparseplot/actions/workflows/ci_prek.yml) [![Docs](https://github.com/HaoZeke/chemparseplot/actions/workflows/build_docs.yml/badge.svg)](https://github.com/HaoZeke/chemparseplot/actions/workflows/build_docs.yml) [![PyPI](https://img.shields.io/pypi/v/chemparseplot)](https://pypi.org/project/chemparseplot/) [![Python](https://img.shields.io/pypi/pyversions/chemparseplot)](https://pypi.org/project/chemparseplot/) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT) [![One Good Tutorial docs checklist v1: adopted](https://onegoodtutorial.org/badge/adopted-v1.svg)](https://onegoodtutorial.org/about/badge/?v=1) [![Hatch project](https://img.shields.io/badge/%F0%9F%A5%9A-Hatch-blueviolet.svg)](https://github.com/pypa/hatch) [![DOI](https://zenodo.org/badge/725730118.svg)](https://doi.org/10.5281/zenodo.18529752)

A **pure-python**<sup><a id="fnr.butwhy" class="footref" href="#fn.butwhy" role="doc-backlink">1</a></sup> parsing and plotting library for computational chemistry outputs.
`chemparseplot` extracts structured data from the output of the quantum chemistry program (ORCA), eOn, Sella and ChemGP.
It produces publication-quality, unit-aware visualizations with [scientific color maps](https://www.fabiocrameri.ch/colourmaps/).

Install the core for NumPy and Pint. Surface fitting and interpolation
use [rgpycrumbs](https://github.com/HaoZeke/rgpycrumbs) through the `compute` extra. The trajectory readers and
structure strips are in `neb`.


<a id="installation"></a>

## Installation

    pip install chemparseplot

Suite config (shared with rgpycrumbs; **no** `~/.config/chemparseplot`):

    # ~/.config/rgpkgs/config.toml  or  ./rgpkgs.toml
    # [pins] lock = "uv.lock"
    # [pins.packages] …

For the bond scan and reaction path examples, use the plotting and
compute extras. The compute extra includes ASE and SciPy.

    uv pip install "chemparseplot[plot,neb,compute]"

For development:

    git clone https://github.com/HaoZeke/chemparseplot
    cd chemparseplot
    uv sync --all-extras

The [installation guide](https://chemparseplot.rgoswami.me/howto/install.html)
maps the imports in the archived saddle searches to the current rgpycrumbs
routines. The [five-site example](https://chemparseplot.rgoswami.me/tutorials/neb-corpus.html)
starts with a band and produces an interactive energy map.


<a id="ecosystem-overview"></a>

## Ecosystem overview

`chemparseplot` is part of the `rgpkgs` suite of interlinked libraries (hub: `rgpycrumbs`).

-   Hub / CLI: [`rgpycrumbs`](https://github.com/HaoZeke/rgpycrumbs)
-   Inputs: [`pychum`](https://github.com/HaoZeke/pychum)
-   Configuration (CON)/convel I/O: [`readcon-core`](https://github.com/lode-org/readcon-core) (PyPI: [`readcon`](https://pypi.org/project/readcon/))
-   Engine: [eOn](https://eondocs.org)

![img](branding/logo/ecosystem.png)


<a id="features"></a>

## Features

-   **Parsing** computational chemistry output files into structured data.
-   **Plotting** with [scientific color maps](https://www.fabiocrameri.ch/colourmaps/) (camera-ready).
-   **Unit preserving** throughout via `pint`.
-   **Optional computation** via [`rgpycrumbs`](https://github.com/HaoZeke/rgpycrumbs) for surface fitting, interpolation, and structure analysis (not a hard dependency).
-   **NEB stitching** (`stitch_neb_segments`) for continuous multi-segment bands across chained minimizations (v1.8+).
-   **Metadata-native eOn** `.con` frames ([readcon-core](https://github.com/lode-org/readcon-core); prefer JSON metadata energies over `.dat` tables) and typed parser results for NEB and single-ended tools.
-   **Unit-aware NEB/optimization plot helpers** (`convert_neb_values`, shared strip rendering) used by `rgpycrumbs` CLIs.


<a id="supported-engines"></a>

### Supported engines

-   ORCA (**5.x**)
    -   Geometry scan (`OPT`) energy profiles.
    -   Nudged elastic band (NEB) path visualization.
-   eOn
    -   Saddle search parsing for the dimer and Gaussian process regression dimer (GPRD) methods, with their optimizers such as `lbfgs`.
    -   NEB energy profiles and 2D surface projections of the path.
-   Sella
    -   Saddle point optimization result parsing.
-   GPRidge and gprn
    -   Final bands, measured force calls and selected outer iterations in HDF5.
-   Landfold
    -   Occupancy grids with the original cell boundaries and missing cells intact.
-   PLUMED
    -   Direct reconstruction of a bias on periodic coordinates.
-   Trajectory formats
    -   HDF5 trajectories (ChemGP output with pre-computed forces).
    -   Generic ASE-readable formats (extxyz, .traj) for NEB analysis.


<a id="documentation"></a>

## Documentation

Full documentation is at <https://chemparseplot.rgoswami.me>.
This includes:

-   A [quickstart guide](https://chemparseplot.rgoswami.me/quickstart.html)
-   [Tutorials](https://chemparseplot.rgoswami.me/tutorials/index.html) for common workflows
-   [API reference](https://chemparseplot.rgoswami.me/apidocs/index.html)

The map of the site, [llms.txt](https://chemparseplot.rgoswami.me/llms.txt), lists the pages with a line on what each covers, and [llms-full.txt](https://github.com/HaoZeke/chemparseplot/blob/main/llms-full.txt) has the manual in one Markdown file and names what it leaves out.
The [worked examples](https://github.com/HaoZeke/chemparseplot/tree/main/skills) cover reading an ORCA scan, adding a parser and finding the source of a documentation page.


<a id="contributing"></a>

## Contributing

Contributions are welcome.
See [CONTRIBUTING.md](https://github.com/HaoZeke/chemparseplot/blob/main/CONTRIBUTING.md) for development setup and guidelines, and the [Code of Conduct](https://github.com/HaoZeke/chemparseplot/blob/main/CODE_OF_CONDUCT.md).

For bug reports or questions, open an issue on [GitHub](https://github.com/HaoZeke/chemparseplot/issues).


<a id="release-process"></a>

## Release process

Versions are derived automatically from Git tags via `hatch-vcs`.
We keep `towncrier` for release-note aggregation and use `cocogitto` (`cog`) for the semantic version/tag step.
The actual publish step is already handled by the tag-triggered `.github/workflows/release.yml` workflow.

Run the block as one bash script, since it exits at the first failing command.

    set -euo pipefail

    # 1. Run the same checks the tag workflow expects
    #    --frozen uses uv.lock as committed and never rewrites it
    uv sync --frozen --extra test --extra plot --extra lint --extra doc --extra release
    uv run --frozen pytest --cov=chemparseplot tests
    uv run --frozen ruff check .
    uv run --frozen ruff format --check .
    # Emacs 30 writes doc/source/index.rst. Sphinx reads that file.
    (cd docs && emacs --batch --load export.el)
    uv run --no-project python docs/fetch_figures.py --output doc/source/_figures
    uv run --frozen --extra doc --group manual sphinx-build -W doc/source/ doc/build

    # 2. Preview the next semantic version from Conventional Commits
    #    towncrier headings use X.Y.Z, while the git tag stays vX.Y.Z
    if ! NEXT="$(cog bump --dry-run --auto)"; then
      echo "release: cog bump --dry-run --auto failed, stopping" >&2
      exit 1
    fi
    if [[ ! "$NEXT" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
      echo "release: cog gave '$NEXT', not vX.Y.Z, stopping" >&2
      exit 1
    fi
    NEXT="${NEXT#v}"

    # 3. Aggregate towncrier fragments into the changelog
    uvx towncrier build --version "$NEXT"

    # 4. Commit the release notes (historically: release: vX.Y.Z)
    #    towncrier stages CHANGELOG.md and git-removes the consumed fragments;
    #    --ignore-unmatch keeps git rm from failing once that removal is staged
    git add CHANGELOG.md
    git rm -r -q --ignore-unmatch doc/release/upcoming_changes
    git commit -m "release: v$NEXT"

    # 5. Apply the release tag (hatch-vcs reads the version from tags)
    cog bump --auto

    # 6. Push main and tags; CI publishes from the tag
    git push origin main --tags


<a id="license"></a>

# License

`chemparseplot` is released under the Massachusetts Institute of Technology (MIT) License.
This library is an academic resource, so **please cite** it as much as possible via:

-   The [Zenodo digital object identifier (DOI)](https://doi.org/10.5281/zenodo.18529752) for general use.
-   The `wailord` paper for ORCA usage.


<a id="acknowledgments"></a>

# Acknowledgments

This project builds on work supported by the University of Iceland and the Icelandic Research Fund.
`chemparseplot` relies on [`rgpycrumbs`](https://github.com/HaoZeke/rgpycrumbs) for computational modules.


# Footnotes

<sup><a id="fn.1" href="#fnr.1">1</a></sup> To distinguish it from my other thin-python wrapper projects
