# Working on chemparseplot

Notes for changing or scripting against chemparseplot.
The manual is published at <https://chemparseplot.rgoswami.me/>, built from Org pages under `docs/orgmode/` and MyST Markdown pages under `docs/source/`.
Task guides with scripts that CI runs are under `skills/`.

## What chemparseplot is

- Parsers that turn the output of computational chemistry codes into numpy arrays, pint quantities and small dataclasses.
  For eOn they read nudged elastic band (NEB) runs, saddle searches, minimisations and `.con` frames (through readcon).
  For the quantum chemistry program (ORCA) they read relaxed surface scans, and NEB runs through orca-pi or `.interp` files.
  They also read Sella, ChemGP output in HDF5 and JSON Lines files, PLUMED, and surrogate-assisted searches (gpr_optim, ML-NEB).
- Plotting functions under `chemparseplot.plot`, on matplotlib, and on plotnine for `chemparseplot.plot.chemgp`.
- `chemparseplot.api` collects the entry points meant to stay stable: `parse_xyz`, `parse_orca_final_energy`, `extract_orca_geomscan_energy`, `load_trajectory`, `plot_con_overview`, `plot_con_overlay`, `suite_pins`.
- The command-line tools that draw these figures (`rgpycrumbs eon plt-neb` and the rest) and the surface fits live in rgpycrumbs, which chemparseplot imports inside a few plotting functions.

## Layout

- `chemparseplot/parse/`: the parsers, with a directory for each code that has more than one (`eon`, `orca`, `sella`, `surrogate`, `trajectory`, `grammar`).
- `chemparseplot/plot/`: the plotting functions.
  `structs.py` defines `EnergyPath`, `XYData`, `BasePlotter` and `TwoDimPlot`.
- `chemparseplot/units.py`: the pint registry, with `Q_`, `ureg` and the energy-unit helpers.
- `tests/`: the pytest suite, with small outputs in `tests/fixtures/`.
- `docs/orgmode/`: the Org pages of the manual.
- `docs/source/`: `conf.py`, the MyST pages and the notebooks.
  The build writes the `.rst` files and `apidocs/` there, and git ignores them.
- `skills/`: the task guides `chemparseplot-orca-scan`, `chemparseplot-add-parser` and `chemparseplot-docs`.
- `doc/release/upcoming_changes/`: the fragments that a release moves into `CHANGELOG.md`.

## Install

- `pip install chemparseplot` installs numpy, pint and rgsafemath, which is enough for the parsers.
  `chemparseplot.plot` needs matplotlib (the `plot` extra).
- The extras are `plot`, `neb`, `xyzrender`, `solvis`, `rings`, `opi`, `grammar`, `compute`, `all` (those eight), `test`, `lint` and `release`.
  `compute` and `test` install rgpycrumbs.
  No extra installs pandas or plotnine, which `chemparseplot.plot.chemgp` needs.
- For development, as CI does: `uv sync --all-extras` (Python 3.11 or 3.12).

## Test

- `uv run pytest tests` runs the suite.
  CI runs `uv run pytest --cov=chemparseplot tests` on Python 3.11 and 3.12.
- Run pytest through `uv run`, or with `.venv/bin` on `PATH`.
  `test_xyzrender_not_installed` takes a missing `xyzrender` command to mean that xyzrender is not installed, so with the extra installed `.venv/bin/python -m pytest` alone makes it fail.
- Most tests have no marker, so `pytest -m pure` runs a small part of the suite.
- The pandas and plotnine tests run in the pixi environments of `pixi.toml` (`test`, `plot`, `chemgp`, `plumed`).
  The Coverage workflow combines those runs, and `pixi run cov` does the same locally.
- The Doctest Tutorials workflow runs the examples of `docs/orgmode/tutorials/*.org` with a script of the [shared tools](https://github.com/stackhands/.github/tree/main/tools).
  It computes the band that the examples read first.

## Lint

- `uvx prek run -a` runs the hooks of `prek.toml`, as the lints workflow does.
  They are the whitespace and end-of-file fixes, the `check-yaml` and `check-toml` hooks, ruff (with `--fix`), ruff-format, taplo-format and codespell.
  `uvx prek run --files FILE...` checks just the files you changed.
- The ruff rules are in `pyproject.toml`.
  `skills/ruff.toml` extends them with the allowances `scripts/` and `tests/` already have.

## Docs

```bash
pixi run -e docs docbld
```

- It fetches the figures that `docs/figures.pin` names, exports the Org files, runs the five notebooks and builds the site in `docs/build`.
  A warning stops the build, and so does a cell that fails.
- `python skills/chemparseplot-docs/scripts/where_is.py PAGE` names the file behind a page.
- Links in the README must be absolute, since PyPI shows it too.

## Changelog, commits, versions

- One fragment per change, in `doc/release/upcoming_changes/`: `ISSUE.TYPE.md`, or `+NAME.TYPE.md` without an issue, with `TYPE` one of `removed`, `deprecated`, `added`, `changed`, `fixed`, `misc`.
  Preview with `uv run towncrier build --draft --version X.Y.Z`.
- Commit subjects are Conventional Commits with the types in `cog.toml`.
  The next version follows from the types since the latest tag.
- The version comes from the git tag through hatch-vcs and is written to the ignored `_version.py`.
  A maintainer releases as the [shared guide](https://github.com/stackhands/.github/blob/main/RELEASING.md) describes.

## Common tasks

- Read an ORCA scan, check its length unit and plot it with the `chemparseplot-orca-scan` skill.
- Add a parser with its tests, fragment and docs by following the `chemparseplot-add-parser` skill.
- Fix or add a docs page with the `chemparseplot-docs` skill.

## Pitfalls

- `geomscan.extract_energy_data` reads the unit of the distances from the scan header.
  A table pasted without its header counts as bohr, so pass `coordinate_unit="angstrom"` for a bond scan.
- `extract_energy_data(text, energy_type)` matches the table name as written (`"Actual"`, `"SCF"`).
  `"actual"` returns two empty arrays and no error.
- `Q_(e, "hartree").to("kcal/mol")` raises `DimensionalityError`: pint's kcal/mol is per mole.
  Use `"kcal_mol"`, which chemparseplot defines, or `chemparseplot.units.convert_energy_magnitude`.
- `chemparseplot.plot.geomscan.plot_energy_paths` imports `rgpycrumbs.interpolation`, which needs scipy, and wants increasing distances.
- `TwoDimPlot.add_data` takes `XYData`, not `EnergyPath`.
- `BasePlotter` calls `plt.style.use("bmh")` for the whole session.
- `chemgp.plot_gp_progression` takes the true surface as its second positional argument, `_true_energy`.
