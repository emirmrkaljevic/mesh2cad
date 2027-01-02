"""Countersinks that open on the bottom face of a hole through a rectangular pad."""
import math
import re

import pytest

pytest.importorskip("cadquery")
import cadquery as cq  # noqa: E402

from mesh2cad.cadquery_code import run_script, to_cadquery  # noqa: E402
from mesh2cad.convert import convert_mesh  # noqa: E402
from mesh2cad.freecad_code import to_freecad  # noqa: E402
from mesh2cad.openscad_code import to_openscad  # noqa: E402
from parts import to_mesh  # noqa: E402


def _params(code):
    return {k: float(v) for k, v in re.findall(r"^(\w+)\s*=\s*([-\d.]+)", code, re.M)}


def _part(angle=90.0, d=4.0, outer=10.0, y=20.0):
    plate = cq.Workplane("XY").box(60, 40, 10, centered=(False, False, False))
    solid = plate.union(cq.Workplane("XY", origin=(30.0, 20.0, 10)).rect(24, 16).extrude(4))
    solid = solid.cut(cq.Workplane("XY", origin=(30.0, y, -1)).circle(d / 2).extrude(16))
    slope = math.tan(math.radians(angle / 2.0))
    height = (outer - d) / 2.0 / slope
    cone = cq.Solid.makeCone(outer / 2.0 + slope, d / 2.0, height + 1.0,
                             cq.Vector(30.0, y, -1.0), cq.Vector(0, 0, 1))
    return solid.cut(cq.Workplane().add(cone))


def _scripts(solid):
    res = convert_mesh(to_mesh(solid), tol=0.01, with_report=False)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    scad = to_openscad(res.mesh, res.regions, res.tol)[0]
    macro = to_freecad(res.mesh, res.regions, res.tol)[0]
    return code, scad, macro, q


@pytest.mark.parametrize("angle,outer", [(90.0, 10.0), (120.0, 18.0), (50.0, 14.0)])
def test_bottom_countersink_through_a_pad(angle, outer):
    # 90 degrees stays in the plate; the 18 mm mouth is wider than the pad.
    # 50 degrees with a 14 mm mouth reaches 10.7 mm, into the pad.
    solid = _part(angle=angle, outer=outer)
    code, scad, macro, q = _scripts(solid)
    for text in (code, scad, macro):
        p = _params(text)
        assert p["pad_1_h"] == pytest.approx(4.0, abs=0.01)
        assert p["hole_1_d"] == pytest.approx(4.0, abs=0.01)
        assert p["hole_1_csk_d"] == pytest.approx(outer, abs=0.02)
        assert p["hole_1_csk_angle"] == pytest.approx(angle, abs=0.1)
        assert "countersink diameter on the bottom face, through pad_1" in text
        assert "base_t + pad_1_h + 2" in text
    assert q is not None and q["max_deviation"] < 0.05
    rebuilt = run_script(code)
    assert rebuilt.volume == pytest.approx(solid.val().Volume(), rel=0.002)
    # The wide mouth must be on the bottom, not on the pad top.
    assert not rebuilt.contains([[32.3, 20.0, 0.1]])[0]
    assert rebuilt.contains([[32.3, 20.0, 13.9]])[0]


def test_deep_bottom_countersink_wider_than_the_room_in_the_pad_is_refused():
    from mesh2cad.parametric import Unsupported, extract

    plate = cq.Workplane("XY").box(60, 40, 2, centered=(False, False, False))
    solid = plate.union(cq.Workplane("XY", origin=(30.0, 20.0, 2)).rect(24, 16).extrude(8))
    solid = solid.cut(cq.Workplane("XY", origin=(30.0, 20.0, -1)).circle(2).extrude(12))
    # A 90 degree Ø22 mouth is Ø18 where the 2 mm plate meets the 16 mm pad.
    cone = cq.Solid.makeCone(12, 2, 10, cq.Vector(30, 20, -1), cq.Vector(0, 0, 1))
    solid = solid.cut(cq.Workplane().add(cone))
    res = convert_mesh(to_mesh(solid), tol=0.01, with_report=False)
    with pytest.raises(Unsupported, match="countersink from the bottom face is wider"):
        extract(res.mesh, res.regions, res.tol)

def test_edit_bottom_countersink_through_a_pad(tmp_path):
    from mesh2cad.params import GeometryError, check_edit

    code, scad, macro, _ = _scripts(_part())
    for ext, text in (("py", code), ("scad", scad), ("FCMacro", macro)):
        path = tmp_path / f"bottom.{ext}"
        path.write_text(text)
        check_edit(str(path), {"pad_1_h": 5.0, "hole_1_x": 31.0})
        # A wide, shallow countersink stays in the plate and may be wider than the pad.
        check_edit(str(path), {"hole_1_csk_d": 18.0, "hole_1_csk_angle": 120.0})
        # Ø4 to Ø10: 11.2 mm deep at 30 degrees, 13.5 mm at 25, 16.2 mm at 21.
        check_edit(str(path), {"hole_1_csk_angle": 30.0})
        with pytest.raises(GeometryError, match=r"break through the part \(base_t \+ pad_1_h"):
            check_edit(str(path), {"hole_1_csk_angle": 21.0})
        with pytest.raises(GeometryError, match=r"break through the part \(base_t \+ pad_1_h"):
            check_edit(str(path), {"hole_1_csk_angle": 30.0, "pad_1_h": 1.0})
        with pytest.raises(GeometryError, match=r"must stay inside pad_1"):
            check_edit(str(path), {"hole_1_x": 49.0})
        with pytest.raises(GeometryError, match=r"pad_1"):
            check_edit(str(path), {"hole_1_y": 25.0, "hole_1_csk_d": 28.0})


def test_edit_rebuilds_bottom_countersink_into_the_pad():
    code, _, _, _ = _scripts(_part())
    edited, count = re.subn(r"^(hole_1_csk_angle\s*=\s*)[-\d.]+", r"\g<1>50.0", code, flags=re.M)
    assert count == 1
    edited, count = re.subn(r"^(hole_1_csk_d\s*=\s*)[-\d.]+", r"\g<1>14.0", edited, flags=re.M)
    assert count == 1
    rebuilt = run_script(edited)
    expected = _part(angle=50.0, outer=14.0)
    assert rebuilt.volume == pytest.approx(expected.val().Volume(), rel=0.002)
    assert not rebuilt.contains([[32.3, 20.0, 0.1]])[0]
