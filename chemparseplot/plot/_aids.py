"""Spline sampling for the plotting scripts in archived calculations."""


def spline_interp(x, y, num: int = 100, knots: int = 3):
    """Evaluate the rgpycrumbs spline on the archived 100-point grid by default."""
    from rgpycrumbs.interpolation import spline_interp as interpolate

    return interpolate(x, y, num=num, knots=knots)
