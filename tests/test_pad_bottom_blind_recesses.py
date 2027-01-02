"""Recesses on blind holes drilled up from the bottom face of a plate with pads."""
import math
import re

import pytest

pytest.importorskip("cadquery")
import cadquery as cq  # noqa: E402

from mesh2cad.cadquery_code import run_script, to_cadquery  # noqa: E402
from mesh2cad.convert import convert_mesh  # noqa: E402
from mesh2cad.freecad_code import to_freecad  # noqa: E402
from mesh2cad.openscad_code import to_openscad  # noqa: E402
from mesh2cad.parametric import Unsupported, extract  # noqa: E402
from mesh2cad.params import GeometryError, check_edit, edit_script  # noqa: E402
from parts import to_mesh  # noqa: E402


def _params(code):
    return {k: float(v) for k, v in re.findall(r"^(\w+)\s*=\s*([-\d.]+)", code, re.M)}


def _part(x=30.0, depth=8.0, outer=10.0, angle=90.0, plate_t=10.0, pad_h=4.0):
    solid = cq.Workplane("XY").box(60, 40, plate_t, centered=(False, False, False))
    solid = solid.union(cq.Workplane("XY", origin=(30.0, 20.0, plate_t)).rect(24, 16).extrude(pad_h))
    solid = solid.cut(cq.Workplane("XY", origin=(x, 20.0, -1)).circle(2).extrude(depth + 1))
    slope = math.tan(math.radians(angle / 2.0))
    height = (outer - 4.0) / 2.0 / slope
    cone = cq.Solid.makeCone(outer / 2.0 + slope, 2.0, height + 1.0,
                             cq.Vector(x, 20.0, -1.0), cq.Vector(0, 0, 1))
    return solid.cut(cq.Workplane().add(cone))


def _scripts(solid):
    res = convert_mesh(to_mesh(solid), tol=0.01, with_report=False)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    scad = to_openscad(res.mesh, res.regions, res.tol)[0]
    macro = to_freecad(res.mesh, res.regions, res.tol)[0]
    return code, scad, macro, q


@pytest.mark.parametrize("x,outer,angle", [(30.0, 10.0, 90.0), (8.0, 8.0, 120.0), (30.0, 18.0, 120.0)])
def test_bottom_countersink_on_a_blind_hole_in_the_plate(x, outer, angle):
    solid = _part(x=x, outer=outer, angle=angle)
    code, scad, macro, q = _scripts(solid)
    for text in (code, scad, macro):
        p = _params(text)
        assert p["pad_1_h"] == pytest.approx(4.0, abs=0.01)
        assert p["hole_1_d"] == pytest.approx(4.0, abs=0.01)
        assert p["hole_1_depth"] == pytest.approx(8.0, abs=0.01)
        assert p["hole_1_csk_d"] == pytest.approx(outer, abs=0.02)
        assert p["hole_1_csk_angle"] == pytest.approx(angle, abs=0.1)
        assert "blind depth from bottom face" in text
        assert "countersink diameter on the bottom face of a blind hole" in text
    assert q is not None and q["max_deviation"] < 0.05
    rebuilt = run_script(code)
    assert rebuilt.volume == pytest.approx(solid.val().Volume(), rel=0.002)
    assert not rebuilt.contains([[x + 2.3, 20.0, 0.1]])[0]
    assert not rebuilt.contains([[x, 20.0, 7.7]])[0]
    assert rebuilt.contains([[x, 20.0, 8.3]])[0]


def test_edit_bottom_countersink_on_a_blind_hole(tmp_path):
    code, scad, macro, _ = _scripts(_part())
    for ext, text in (("py", code), ("scad", scad), ("FCMacro", macro)):
        path = tmp_path / f"blind.{ext}"
        out = tmp_path / f"edited.{ext}"
        path.write_text(text)
        check_edit(str(path), {"hole_1_x": 8.0})
        check_edit(str(path), {"hole_1_depth": 9.0})
        with pytest.raises(GeometryError, match="countersink"):
            check_edit(str(path), {"hole_1_depth": 2.0})
        # Beside the pad, the hole cannot go deeper than the plate.
        with pytest.raises(GeometryError, match="breaks through the plate"):
            check_edit(str(path), {"hole_1_x": 8.0, "hole_1_depth": 12.0})
        edit_script(str(path), {"hole_1_depth": 12.0}, output_script=str(out))
        assert _params(out.read_text())["hole_1_depth"] == pytest.approx(12.0)
        # A deep cone cuts the pad too.
        check_edit(str(out), {"hole_1_csk_angle": 30.0})
        with pytest.raises(GeometryError, match=r"hole_1_csk_d reaches above the plate"):
            check_edit(str(out), {"hole_1_y": 24.0, "base_t": 5.0, "pad_1_h": 8.0, "hole_1_csk_d": 14.0, "hole_1_csk_angle": 60.0})
        with pytest.raises(GeometryError, match=r"base_t \+ pad_1_h"):
            check_edit(str(out), {"hole_1_depth": 14.0})


@pytest.mark.parametrize("outer,angle,plate_t", [(10.0, 90.0, 10.0), (14.0, 60.0, 6.0)])
def test_bottom_countersink_on_a_blind_hole_ending_inside_a_pad(outer, angle, plate_t):
    depth = plate_t + 4.0
    solid = _part(depth=depth, outer=outer, angle=angle, plate_t=plate_t, pad_h=8.0)
    code, scad, macro, q = _scripts(solid)
    for text in (code, scad, macro):
        p = _params(text)
        assert p["hole_1_depth"] == pytest.approx(depth, abs=0.01)
        assert p["hole_1_csk_d"] == pytest.approx(outer, abs=0.02)
        assert p["hole_1_csk_angle"] == pytest.approx(angle, abs=0.1)
        assert "blind depth from bottom face, ending inside pad_1" in text
    assert q is not None and q["max_deviation"] < 0.05
    rebuilt = run_script(code)
    assert rebuilt.volume == pytest.approx(solid.val().Volume(), rel=0.002)
    assert not rebuilt.contains([[30.0, 20.0, depth - 0.3]])[0]
    assert rebuilt.contains([[30.0, 20.0, depth + 0.3]])[0]


def test_blind_bottom_countersink_cutting_the_side_of_a_pad_is_refused():
    # The 22 mm mouth of the 90 degree cone is 18 mm where the 2 mm plate meets the 16 mm pad.
    solid = _part(depth=10.0, outer=22.0, angle=90.0, plate_t=2.0, pad_h=10.0)
    res = convert_mesh(to_mesh(solid), tol=0.01, with_report=False)
    with pytest.raises(Unsupported, match="wider than the room in the pad"):
        extract(res.mesh, res.regions, res.tol)


def test_edit_bottom_countersink_inside_a_pad(tmp_path):
    code, scad, macro, _ = _scripts(
        _part(depth=10.0, outer=14.0, angle=60.0, plate_t=6.0, pad_h=8.0))
    for ext, text in (("py", code), ("scad", scad), ("FCMacro", macro)):
        path = tmp_path / f"inside.{ext}"
        path.write_text(text)
        check_edit(str(path), {"hole_1_depth": 11.0})
        with pytest.raises(GeometryError, match=r"base_t \+ pad_1_h is 14"):
            check_edit(str(path), {"hole_1_depth": 14.0})
        with pytest.raises(GeometryError, match="pad_1"):
            check_edit(str(path), {"hole_1_x": 50.0})
        # Lowering the plate makes the cone wider where it enters the pad.
        with pytest.raises(GeometryError, match="hole_1_csk_d reaches above the plate"):
            check_edit(str(path), {"base_t": 3.0, "pad_1_h": 11.0, "hole_1_y": 24.0})
        check_edit(str(path), {"hole_1_depth": 7.0, "hole_1_csk_angle": 120.0, "hole_1_y": 24.0})


def _bottom_cbore_part(x=30.0, y=20.0, depth=8.0, outer=10.0, recess=3.0):
    solid = cq.Workplane("XY").box(60, 40, 10, centered=(False, False, False))
    solid = solid.union(cq.Workplane("XY", origin=(30.0, 20.0, 10)).rect(24, 16).extrude(6))
    solid = solid.cut(cq.Workplane("XY", origin=(x, y, -1)).circle(2).extrude(depth + 1))
    return solid.cut(cq.Workplane("XY", origin=(x, y, -1)).circle(outer / 2).extrude(recess + 1))


@pytest.mark.parametrize("x,depth,outer,recess", [
    (30.0, 8.0, 18.0, 3.0),
    (8.0, 8.0, 8.0, 3.0),
    (30.0, 14.0, 10.0, 3.0),
    (30.0, 14.0, 10.0, 11.5),
])
def test_bottom_counterbore_on_a_blind_hole(x, depth, outer, recess):
    solid = _bottom_cbore_part(x=x, depth=depth, outer=outer, recess=recess)
    code, scad, macro, q = _scripts(solid)
    for text in (code, scad, macro):
        p = _params(text)
        assert p["hole_1_d"] == pytest.approx(4.0, abs=0.01)
        assert p["hole_1_depth"] == pytest.approx(depth, abs=0.01)
        assert p["hole_1_cbore_d"] == pytest.approx(outer, abs=0.02)
        assert p["hole_1_cbore_depth"] == pytest.approx(recess, abs=0.02)
        assert "blind depth from bottom face" in text
    assert q is not None and q["max_deviation"] < 0.05
    rebuilt = run_script(code)
    assert rebuilt.volume == pytest.approx(solid.val().Volume(), rel=0.002)
    assert not rebuilt.contains([[x + 3.0, 20.0, recess - 0.3]])[0]
    assert rebuilt.contains([[x + 3.0, 20.0, recess + 0.3]])[0]
    assert rebuilt.contains([[x, 20.0, depth + 0.3]])[0]


def test_blind_bottom_counterbore_cutting_the_side_of_a_pad_is_refused():
    solid = _bottom_cbore_part(depth=14.0, outer=18.0, recess=11.5)
    res = convert_mesh(to_mesh(solid), tol=0.01, with_report=False)
    with pytest.raises(Unsupported, match="wider than the room in the pad"):
        extract(res.mesh, res.regions, res.tol)


def test_edit_bottom_counterbore_on_a_blind_hole(tmp_path):
    code, scad, macro, _ = _scripts(_bottom_cbore_part())
    for ext, text in (("py", code), ("scad", scad), ("FCMacro", macro)):
        path = tmp_path / f"cbore.{ext}"
        path.write_text(text)
        check_edit(str(path), {"hole_1_cbore_d": 18.0, "hole_1_cbore_depth": 5.0})
        check_edit(str(path), {"hole_1_depth": 14.0, "hole_1_cbore_depth": 12.0})
        with pytest.raises(GeometryError, match="blind depth"):
            check_edit(str(path), {"hole_1_cbore_depth": 8.0})
        with pytest.raises(GeometryError, match="hole_1_cbore_d reaches above the plate"):
            check_edit(str(path), {"hole_1_depth": 14.0, "hole_1_cbore_depth": 12.0,
                                   "hole_1_cbore_d": 18.0})
        with pytest.raises(GeometryError, match="breaks through the plate"):
            check_edit(str(path), {"hole_1_x": 8.0, "hole_1_depth": 10.0})
