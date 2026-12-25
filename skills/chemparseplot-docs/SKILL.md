---
name: chemparseplot-docs
description: Find, edit and rebuild a page of the chemparseplot manual. Covers the Org pages under docs/orgmode/, the MyST Markdown pages and notebooks under docs/source/, the API reference that sphinx-autodoc2 builds from docstrings, links between pages, pictures and the build. Use when asked to fix or add a docs page, when the file behind a page cannot be found, or when the docs build fails.
license: See LICENSE in the chemparseplot repository
compatibility: scripts/where_is.py needs Python 3 and nothing else (checked with 3.12). Building the site needs pixi and network access.
---

# The chemparseplot manual

## Which file is a page

| Pages | Source |
|---|---|
| `index`, `howto/`, `explanation/`, `reference/`, `dev/`, `release`, `used_by`, most of `tutorials/` | `docs/orgmode/PAGE.org` |
| `quickstart`, `installation`, `features`, `tutorials/index` and the notebooks | `docs/source/PAGE.md` |
| `apidocs/` | docstrings under `chemparseplot/`, private modules included |
| `changelog` | `CHANGELOG.md` |

`python scripts/where_is.py PAGE` prints the source of one page, given its address, its name (`howto/install`) or a file under `docs/source/`.

Never edit `docs/source/**/*.rst`.
The build writes them from the Org files and git ignores them.

## Navigation and links

- The toctrees are in the `#+begin_export rst` block at the end of `docs/orgmode/index.org`, one per section.
  `docs/source/tutorials/index.md` and `docs/source/tutorials/chemgp/index.md` hold MyST toctrees for their pages.
  The section pages such as `docs/orgmode/howto/index.org` are tables of links, not toctrees.
  A page in no toctree stops the build.
- An Org link to another page is `[[file:install.org][text]]`.
- Pictures that are too large for the repository are listed in `docs/figures.pin` with their checksums.
  The build fetches them, and a page names one as `/_figures/NAME.png`.

## Build

```bash
pixi run -e docs docbld
```

The site is then in `docs/build`.
A warning stops the build.
The build runs the notebooks, which are the pages with `{code-cell}` blocks.
A cell that fails stops the build too, and its traceback is in `docs/build/reports/`.

## Check

```bash
python scripts/where_is.py
```

The script lists every page that has a file of its own.
