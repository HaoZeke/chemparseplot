# Working on chemparseplot

Notes for changing or scripting against `chemparseplot`. The manual is built from `docs/orgmode/` and `doc/source/`, mapped by `doc/source/llms.txt`, and aggregated in `llms-full.txt`. Task guides with CI-tested scripts live under `skills/`. Extended layout, docs/notebook caveats, and pitfalls live in `docs/maintainer/agent-reference.md`.

## What chemparseplot is

- Parsers turning computational chemistry outputs (eOn NEB/saddle/minimization/`.con` via `readcon`, ORCA scans and NEB, Sella, ChemGP HDF5/JSONL, PLUMED, `gpr_optim`/ML-NEB) into NumPy arrays, pint quantities, and dataclasses.
- Plotting under `chemparseplot.plot` (matplotlib, plus plotnine for `chemparseplot.plot.chemgp`).
- Stable entry points in `chemparseplot.api`: `parse_xyz`, `parse_orca_final_energy`, `extract_orca_geomscan_energy`, `load_trajectory`, `plot_con_overview`, `plot_con_overlay`, `suite_pins`.
- CLI plotting tools (`rgpycrumbs eon plt-neb`, etc.) and surface fits live in `rgpycrumbs`.

## Install

- Base `pip install chemparseplot` requires only `numpy` and `pint` (enough for `chemparseplot.parse*` and `chemparseplot.api`). `chemparseplot.plot` needs matplotlib (`plot` extra).
- Extras: `plot`, `neb`, `xyzrender`, `rings`, `opi`, `grammar`, `all` (those six), `doc`, `test`, `lint`, `release`. Only `test` installs `rgpycrumbs`; none installs `pandas` or `plotnine`.
- Development (Python 3.11 or 3.12): `uv sync --all-extras`. Note `uv.lock` on `main` may be rewritten by `uv sync` / `uv run`; restore with `git checkout -- uv.lock` unless changing dependencies (a dirty tree also changes hatch-vcs version strings).

## Test and lint

- `uv run pytest tests` (CI uses `--cov=chemparseplot` on Python 3.11/3.12). Run via `uv run` or with `.venv/bin` on `PATH` so `test_xyzrender_not_installed` sees `xyzrender` accurately.
- Markers: `pure` (`pytest -m pure` for a fast subset), `neb`, `grammar`; most tests have no marker.
- `pandas` and `plotnine` tests run under `pixi.toml` environments (`test`, `plot`, `chemgp`, `plumed`) and `pixi run cov`.
- Lint: `uvx prek run -a` (or `--files FILE...`) runs `prek.toml` hooks (whitespace/EOF, YAML/TOML, ruff, ruff-format, taplo-format, codespell). Ruff rules live in `pyproject.toml` and `skills/ruff.toml`.

## Docs

```bash
uv sync --extra doc
(cd docs && emacs --batch --load export.el)
uv run sphinx-build doc/source doc/build/html
```

- Org export requires Emacs 30 (Org 9.7); Emacs 29 or ox-rst compiled under Emacs 29 fails.
- After editing pages or `skills/`, run `python scripts/manual/build_manual.py` to refresh `llms-full.txt` (CI checks with `--check`; generator tests: `python -m unittest discover -s scripts/manual -p "test_*.py"`).
- `README.md` is exported from `readme_src.org` (`bash scripts/org_to_md.sh readme_src.org README.md`) and must use absolute links for PyPI.

## Changelog, commits, versions

- One towncrier fragment per change in `doc/release/upcoming_changes/` (`ISSUE.TYPE.md` or `+NAME.TYPE.md`; `TYPE` in `removed`, `deprecated`, `added`, `changed`, `fixed`, `misc`). Preview: `uv run towncrier build --draft --version X.Y.Z`.
- Conventional Commits with `cog` default types (`feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`, `revert`); release commits are `release: vX.Y.Z` via `cog bump --auto`.
- Version comes from git tags via hatch-vcs (`_version.py`, gitignored); `v*` tags publish to PyPI.

## Common tasks

- ORCA scan parsing/units/plotting: `skills/chemparseplot-orca-scan/`.
- Add a parser (tests, fragment, docs): `skills/chemparseplot-add-parser/`.
- Docs pages: `skills/chemparseplot-docs/` (`python skills/chemparseplot-docs/scripts/where_is.py PAGE`).
- Validate skills: `uv run python scripts/skills/run_skills.py` (`--no-run` for frontmatter/links only).

See `docs/maintainer/agent-reference.md` for repository layout, notebook/site details, and API/doc pitfalls.
