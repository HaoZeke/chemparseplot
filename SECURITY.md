# Security policy

## Supported versions

Security fixes are released on the newest `vX.Y.Z` tag of `main` and on PyPI.
Please upgrade to the newest release before you report a problem that
`CHANGELOG.md` already lists as fixed.

## Reporting a vulnerability

Report an unfixed vulnerability privately instead of opening a public GitHub issue.
Write to the maintainer, Rohit Goswami, at `rgoswami@ieee.org` with the affected version, tag, or commit, the steps or minimal example that reproduce the problem, the observed effect, and any proposed fix.

Each email report describing the problem and its reproduction steps is answered within two working days and receives a first assessment within
five working days.

## Scope

In scope are problems that a calculation file from somebody else can cause
through the parsers and the plotting functions: running code, reading or
writing outside the paths that the caller gave, or starting another program
with arguments taken from the file.

Out of scope is a file that makes a parser raise an exception, or that needs
memory in proportion to its size.
