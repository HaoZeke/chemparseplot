"""Spline sampling for the plotting scripts in archived calculations."""

from importlib import import_module


def spline_interp(x, y, num: int = 100, knots: int = 3):
    """Evaluate the rgpycrumbs spline on the archived 100-point grid by default."""
    interpolation = import_module("rgpycrumbs.interpolation")
    return interpolation.spline_interp(x, y, num=num, knots=knots)
