# chemparseplot agent reference

Extended layout, documentation caveats, and pitfalls complementing the root contributor guide.

## Repository layout

- `chemparseplot/parse/`: parsers (`eon`, `orca`, `sella`, `surrogate`, `trajectory`, `grammar`).
- `chemparseplot/plot/`: plotting helpers (`structs.py` defines `EnergyPath`, `XYData`, `BasePlotter`, `TwoDimPlot`).
- `chemparseplot/units.py`: pint registry (`Q_`, `ureg`, energy-unit helpers).
- `tests/`, `tests/fixtures/`: pytest suite and sample outputs.
- `docs/orgmode/`, `docs/export.el`: Org manual sources and export script.
- `doc/source/`: Sphinx config (`conf.py`), MyST pages/notebooks, and hand-written `llms.txt` (exported `.rst` and `apidocs/` are generated and ignored).
- `readme_src.org`, `README.md`: README source and PyPI Markdown export.
- `scripts/manual/`: `llms-full.txt` generator, `manual.toml`, and tests.
- `scripts/skills/run_skills.py`, `skills/`: task guides (`chemparseplot-orca-scan`, `chemparseplot-add-parser`, `chemparseplot-docs`).
- `doc/release/upcoming_changes/`: towncrier fragments (directory may be absent right after a release until the next fragment is added).

## Documentation and release notes

- `uv.lock` pins older `rgpycrumbs` and can drift from `main`; restoring `uv.lock` avoids hatch-vcs writing a `.dev0` dirty version into docs builds.
- The Doctest Tutorials workflow runs `scripts/run_org_doctests.py` on `docs/orgmode/tutorials/*.org` (blocks marked `SKIP-DOCTEST`).
- Emacs 30 requires removing any Emacs-29-compiled `~/.emacs.d/elpa/ox-rst-*` (or using a fresh `HOME`).
- Sphinx executes five notebooks (`tutorials/chemgp/*`, `tutorials/eon/saddle`, `tutorials/orca/geomscan`, `worklog/graphTrials`); cell failures emit warnings and tracebacks under `doc/build/html/reports/` without failing the build.
- The live site serves `llms.txt`, returns Cloudflare 403 to non-browser fetches on subpages, and serves the home page with HTTP 200 on unknown paths; read pages from the repo or `llms-full.txt`.
- `CHANGELOG.md` has releases 1.9.17..1.9.13 above `<!-- towncrier release notes start -->` and newer entries below.
- `version` in `pixi.toml` and `current` in `tbump.toml` are stale (1.8.0) and unused by builds; `doc/source/conf.py` falls back to 1.11.0 if `chemparseplot` is not installed.

## Pitfalls

- `geomscan.extract_energy_data` labels ORCA scan distances as `bohr`, though ORCA prints them in angstrom; calling `.to("angstrom")` shrinks them by 1.89x. Relabel instead.
- `extract_energy_data(text, energy_type)` matches exact table names (`"Actual"`, `"SCF"`); `"actual"` silently returns empty arrays.
- `Q_(e, "hartree").to("kcal/mol")` raises `DimensionalityError`; use `"kcal_mol"` or `chemparseplot.units.convert_energy_magnitude`.
- `chemparseplot.plot.geomscan.plot_energy_paths` imports `rgpycrumbs.interpolation` (needs scipy) and requires strictly increasing distances (decreasing raises `ValueError: Error on input data`).
- `TwoDimPlot.add_data` takes `XYData`, not `EnergyPath`.
- `BasePlotter` calls `plt.style.use("bmh")` globally for the session.
- `import chemparseplot.plot.chemgp` requires `pandas` and `plotnine`.
- `chemgp.plot_gp_progression` takes the true surface as its second positional argument `_true_energy`; passing `true_energy=...` raises `TypeError`.
- Known stale doc statements to watch out for:
  - `doc/source/installation.md` and `quickstart.md` misstate `rgpycrumbs` and `xyzrender` extras.
  - Quickstart `parse_eon_saddle(eresp=..., rloc=...)` is outdated; it takes a `Path` and `rgpycrumbs.basetypes.SpinID` and returns `SaddleMeasure` with `saddle_energy` and `termination_status`.
  - `ARCHITECTURE.md` shows outdated `extract_energy_data` arity and `.to("kcal/mol")`.
  - `docs/orgmode/dev/contributing.org` lists outdated test placement, undeclared `plot` marker, and `rgpycrumbs._aux.ensure_import`.
  - `howto/install`, `howto/faq`, and `tutorials/orca_neb` mention Python 3.10, while `requires-python` is `>=3.11`.
  - `howto/dev_testing` misstates `pixi run cov` threshold and `parallel = true` (CI fails below 70%; `pyproject.toml` sets `parallel = false`).
- Org links `[[file:page.org][...]]` export to `page.rst`; use the export snippet from `skills/chemparseplot-docs/`.
- Root `CONTRIBUTING.md` is empty; the contributor guide is `docs/orgmode/dev/contributing.org`.
