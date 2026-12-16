"""One representative case from a noise or seed sweep stays in the default run.

The other values are marked ``slow``. ``pytest -m slow`` runs those, and the
weekly workflow runs the whole suite.
"""
import shutil

import pytest


def sweep(values):
    """Keep the first value. Mark every later value slow."""
    first, *rest = values
    return [first, *(pytest.param(value, marks=pytest.mark.slow) for value in rest)]


HAS_OPENSCAD = shutil.which("openscad") is not None


def scad_fits(q, limit, volume_pct=1.0):
    """True when the OpenSCAD render is inside the limits.

    ``to_openscad`` returns no quality when the ``openscad`` CLI is not on PATH,
    so there is nothing to compare. Without OpenSCAD this passes; with it, a
    missing quality is a failure.
    """
    if q is None:
        return not HAS_OPENSCAD
    if q["max_deviation"] > limit:
        return False
    return volume_pct is None or q["volume_error_pct"] <= volume_pct
