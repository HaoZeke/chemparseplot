"""Find the file to edit for a page of the chemparseplot manual.

    python scripts/where_is.py [PAGE ...]

PAGE is an address on https://chemparseplot.rgoswami.me/ (with or
without .html), a page name such as howto/install, or a file under
docs/source/ or docs/orgmode/. For each one the script prints the file in
the checkout and what turns it into the page, and exits 1 when there is
none. Without PAGE it lists every page that has a file of its own.
Standard library only.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ORG = ROOT / "docs/orgmode"
MYST = ROOT / "docs/source"
PREFIXES = ("https://chemparseplot.rgoswami.me/", "docs/source/", "docs/orgmode/", "/")
SUFFIXES = (".html", ".rst", ".md", ".org", ".ipynb")


def page_name(arg: str) -> str:
    page = arg.split("#", 1)[0].split("?", 1)[0]
    for prefix in PREFIXES:
        page = page.removeprefix(prefix)
    for suffix in SUFFIXES:
        page = page.removesuffix(suffix)
    if not page or page.endswith("/"):
        page += "index"
    return page


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def locate(page: str) -> str | None:
    """Source of PAGE and how it is built, or None when there is none."""
    if page == "changelog":
        return "CHANGELOG.md (a release writes it from doc/release/upcoming_changes/)"
    if page.startswith("apidocs/"):
        dotted = page.rsplit("/", 1)[-1]
        if not dotted.startswith("chemparseplot"):
            return "written by sphinx-autodoc2 from the package; nothing to edit"
        base = ROOT.joinpath(*dotted.split("."))
        for path in (base.with_suffix(".py"), base / "__init__.py"):
            if path.is_file():
                return f"{rel(path)} (docstrings, read by sphinx-autodoc2)"
        return None
    org, md = ORG / f"{page}.org", MYST / f"{page}.md"
    if org.is_file():
        return f"{rel(org)} (Org)"
    if md.is_file():
        run = "{code-cell}" in md.read_text(encoding="utf-8")
        return f"{rel(md)} ({'run by myst-nb' if run else 'MyST Markdown'})"
    return None


def main(argv: list[str]) -> int:
    pages = [page_name(arg) for arg in argv] or sorted(
        path.relative_to(tree).with_suffix("").as_posix()
        for tree, kind in ((ORG, "org"), (MYST, "md"))
        for path in tree.rglob(f"*.{kind}")
    )
    found = {page: locate(page) for page in pages}
    for page, where in found.items():
        print(f"{page}: {where or 'no source found'}")
    return 0 if all(found.values()) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
