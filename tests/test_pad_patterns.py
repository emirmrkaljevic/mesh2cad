"""Rows, grids, and bolt circles of through-holes that go through a rectangular pad."""
import math

import pytest

pytest.importorskip("cadquery")

from mesh2cad.params import GeometryError, check_edit, edit_script, load  # noqa: E402
from test_pad_hole_edits import _hole, _pad, _plate, _write  # noqa: E402


@pytest.mark.parametrize("kind,points", [
    ("row", [(15.0, 20.0), (23.0, 20.0), (31.0, 20.0)]),
    ("grid", [(15.0, 16.0), (31.0, 16.0), (15.0, 24.0), (31.0, 24.0)]),
    ("circle", [(29.0, 20.0), (23.0, 26.0), (17.0, 20.0), (23.0, 14.0)]),
])
def test_hole_pattern_through_a_pad_is_one_pattern(tmp_path, kind, points):
    solid = _pad(_plate(), x=23.0, w=30.0, l=24.0)
    for x, y in points:
        solid = _hole(solid, x, y=y, d=3.0)
    # A separate hole of the same diameter beside the pad stays individual.
    solid = _hole(solid, 53.0, y=5.0, d=3.0)
    paths = _write(tmp_path, solid)
    for path in paths.values():
        text = path.read_text()
        assert f"hole_{kind}_1_d" in text
        assert "base_t + pad_1_h + 2" in text
        assert f"hole_{kind}_2_d" not in text
        assert "hole_2_d" not in text
    result = edit_script(str(paths["py"]), {"pad_1_h": 6.0}, in_place=True)
    assert result["valid_solid"]
    removed = 2 * len(points) * math.pi * 1.5 ** 2
    assert result["after"]["volume"] == pytest.approx(
        result["before"]["volume"] + 30 * 24 * 2 - removed, abs=0.01)


def test_patterns_on_two_pads_and_the_plate_stay_separate(tmp_path):
    solid = _pad(_plate(), x=12.0, w=20.0, l=36.0)
    solid = _pad(solid, x=48.0, w=20.0, l=36.0, h=2.0)
    for x in (12.0, 30.0, 48.0):
        for y in (12.0, 20.0, 28.0):
            solid = _hole(solid, x, y=y, d=3.0)
    paths = _write(tmp_path, solid)
    for path in paths.values():
        text = path.read_text()
        for i in (1, 2, 3):
            assert f"hole_row_{i}_d" in text
        assert "base_t + pad_1_h + 2" in text
        assert "base_t + pad_2_h + 2" in text
        assert "hole_grid_1_d" not in text
        sc = load(str(path)).scalars()
        row = {x: next(i for i in (1, 2, 3) if abs(sc[f"hole_row_{i}_x"] - x) < 0.01)
               for x in (12, 30, 48)}
        left_pad = next(i for i in (1, 2) if abs(sc[f"pad_{i}_x"] - 12.0) < 0.01)
        right_pad = 3 - left_pad
        left = f"hole_row_{row[12]}"
        right = f"hole_row_{row[48]}"
        middle = f"hole_row_{row[30]}"
        check_edit(str(path), {f"{left}_x": 13.0})
        # Off both pads the longer cutter still makes through holes.
        check_edit(str(path), {f"{left}_x": 26.0})
        # The left row moved into the right pad would not cut through it.
        with pytest.raises(GeometryError, match=rf"{left}_d ends up inside pad_{right_pad}"):
            check_edit(str(path), {f"{left}_x": 54.0, f"{right}_x": 30.0, f"{middle}_x": 26.0})
