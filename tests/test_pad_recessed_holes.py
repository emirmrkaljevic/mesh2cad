"""Counterbores and countersinks that open on the top of a rectangular pad."""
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


def _plate(pad_h=4.0):
    plate = cq.Workplane("XY").box(60, 40, 10, centered=(False, False, False))
    return plate.union(cq.Workplane("XY", origin=(30.0, 20.0, 10)).rect(24, 16).extrude(pad_h))


def _cyl(solid, x, y, z0, z1, d):
    return solid.cut(cq.Workplane("XY", origin=(x, y, z0)).circle(d / 2).extrude(z1 - z0))


def _cbore(solid, x=30.0, y=20.0, depth=3.0, top=14.0):
    solid = _cyl(solid, x, y, -1, top + 1, 4.0)
    return _cyl(solid, x, y, top - depth, top + 1, 7.0)


def _scripts(solid):
    res = convert_mesh(to_mesh(solid), tol=0.01, with_report=False)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    scad = to_openscad(res.mesh, res.regions, res.tol)[0]
    macro = to_freecad(res.mesh, res.regions, res.tol)[0]
    return code, scad, macro, q


@pytest.mark.parametrize("depth", [3.0, 7.0])
def test_counterbore_on_a_pad_top(depth):
    # The pad is 4 mm tall: 3 mm stops in the pad, 7 mm goes into the plate.
    solid = _cbore(_plate(), depth=depth)
    code, scad, macro, q = _scripts(solid)
    for text in (code, scad, macro):
        p = _params(text)
        assert p["pad_1_h"] == pytest.approx(4.0, abs=0.01)
        assert p["hole_1_d"] == pytest.approx(4.0, abs=0.01)
        assert p["hole_1_cbore_d"] == pytest.approx(7.0, abs=0.01)
        assert p["hole_1_cbore_depth"] == pytest.approx(depth, abs=0.01)
        assert "counterbore depth from top of pad_1" in text
        assert "top + pad_1_h - hole_1_cbore_depth" in text
        assert "base_t + pad_1_h + 2" in text
    assert q is not None and q["max_deviation"] < 0.05
    rebuilt = run_script(code)
    assert rebuilt.volume == pytest.approx(solid.val().Volume(), rel=0.002)


def test_counterbores_on_a_pad_and_on_the_plate_beside_it():
    solid = _plate()
    for x in (25.0, 35.0):
        solid = _cbore(solid, x=x)
    solid = _cyl(solid, 52.0, 8.0, -1, 11, 4.0)
    solid = _cyl(solid, 52.0, 8.0, 8.0, 11, 7.0)
    code, _, _, q = _scripts(solid)
    p = _params(code)
    assert code.count("top + pad_1_h - hole_") == 2
    assert code.count("counterbore depth from the top face") == 1
    for i in (1, 2, 3):
        if abs(p[f"hole_{i}_x"] - 52.0) < 0.1:
            assert f"origin=(hole_{i}_x, hole_{i}_y, top - hole_{i}_cbore_depth)" in code
    assert q is not None and q["max_deviation"] < 0.05


def test_counterbores_on_pads_of_different_heights():
    solid = _plate().union(cq.Workplane("XY", origin=(51.0, 20.0, 10)).rect(12, 12).extrude(7))
    solid = _cbore(solid, x=30.0)
    solid = _cbore(solid, x=51.0, depth=5.0, top=17.0)
    code, _, _, q = _scripts(solid)
    p = _params(code)
    for i in (1, 2):
        if abs(p[f"hole_{i}_x"] - 51.0) < 0.1:
            pad = 1 if abs(p["pad_1_x"] - 51.0) < 0.1 else 2
            assert p[f"hole_{i}_cbore_depth"] == pytest.approx(5.0, abs=0.01)
        else:
            pad = 1 if abs(p["pad_1_x"] - 30.0) < 0.1 else 2
            assert p[f"hole_{i}_cbore_depth"] == pytest.approx(3.0, abs=0.01)
        assert f"top + pad_{pad}_h - hole_{i}_cbore_depth" in code
    assert q is not None and q["max_deviation"] < 0.05


def _csk(solid, x=30.0, y=20.0, floor=None, angle=90.0, d=4.0, outer=10.0):
    slope = math.tan(math.radians(angle / 2.0))
    height = (outer - d) / 2.0 / slope
    solid = _cyl(solid, x, y, -1 if floor is None else floor, 15.0, d)
    cone = cq.Solid.makeCone(d / 2.0, outer / 2.0 + slope, height + 1.0,
                             cq.Vector(x, y, 14.0 - height), cq.Vector(0, 0, 1))
    return solid.cut(cq.Workplane().add(cone))


@pytest.mark.parametrize("floor,angle", [(None, 90.0), (None, 120.0), (6.0, 90.0)])
def test_countersink_on_a_pad_top(floor, angle):
    solid = _csk(_plate(), floor=floor, angle=angle)
    code, scad, macro, q = _scripts(solid)
    assert "cq.Vector(hole_1_x, hole_1_y, top + pad_1_h - _h)" in code
    assert "translate([hole_1_x, hole_1_y, top + pad_1_h - hole_1_csk_h])" in scad
    assert "App.Vector(hole_1_x, hole_1_y, top + pad_1_h - _h)" in macro
    for text in (code, scad, macro):
        p = _params(text)
        assert p["hole_1_d"] == pytest.approx(4.0, abs=0.01)
        assert p["hole_1_csk_d"] == pytest.approx(10.0, abs=0.02)
        assert p["hole_1_csk_angle"] == pytest.approx(angle, abs=0.1)
        assert "countersink diameter on top of pad_1" in text
        if floor is None:
            assert "hole_1_depth" not in p
            assert "base_t + pad_1_h + 2" in text
        else:
            assert p["hole_1_depth"] == pytest.approx(14.0 - floor, abs=0.01)
            assert "top + pad_1_h - hole_1_depth" in text
    assert q is not None and q["max_deviation"] < 0.05
    rebuilt = run_script(code)
    assert rebuilt.volume == pytest.approx(solid.val().Volume(), rel=0.002)


def test_countersink_that_crosses_the_pad_edge_is_refused():
    from mesh2cad.parametric import Unsupported

    # The Ø4 hole fits in the pad (y 12..28); the Ø10 countersink does not.
    res = convert_mesh(to_mesh(_csk(_plate(), y=24.0)), tol=0.01, with_report=False)
    with pytest.raises(Unsupported):
        to_cadquery(res.mesh, res.regions, res.tol)


@pytest.mark.parametrize("kind", ["counterbore", "countersink"])
def test_edit_recess_on_a_pad_top(tmp_path, kind):
    from mesh2cad.params import GeometryError, check_edit

    solid = _cbore(_plate()) if kind == "counterbore" else _csk(_plate())
    code, scad, macro, _ = _scripts(solid)
    for ext, text in (("py", code), ("scad", scad), ("FCMacro", macro)):
        path = str(tmp_path / f"pad.{ext}")
        with open(path, "w") as f:
            f.write(text)
        check_edit(path, {"hole_1_x": 32.0, "pad_1_h": 5.0})
        owner = "hole_1_cbore_d" if kind == "counterbore" else "hole_1_csk_d"
        # Move the hole, and then the pad, so the recess ends up off the pad.
        for changes in ({"hole_1_y": 5.0}, {"pad_1_x": 10.0, "pad_1_w": 18.0}):
            with pytest.raises(GeometryError, match=rf"{owner} opens on the top of pad_1"):
                check_edit(path, changes)
        with pytest.raises(GeometryError, match=rf"{owner} overlaps pad_1"):
            check_edit(path, {"hole_1_y": 25.0})
        if kind == "counterbore":
            # 12 mm is more than the plate alone and less than plate plus pad.
            check_edit(path, {"hole_1_cbore_depth": 12.0})
            for changes in ({"hole_1_cbore_depth": 14.0},
                            {"hole_1_cbore_depth": 12.0, "pad_1_h": 2.0}):
                with pytest.raises(GeometryError, match=r"breaks through the part \(base_t \+ pad_1_h"):
                    check_edit(path, changes)
        else:
            # At 30 degrees a Ø4 to Ø10 countersink is 11.2 mm deep; at 25, 13.5 mm.
            check_edit(path, {"hole_1_csk_angle": 30.0})
            with pytest.raises(GeometryError, match=r"break through the part \(base_t \+ pad_1_h"):
                check_edit(path, {"hole_1_csk_angle": 20.0})
            with pytest.raises(GeometryError, match=r"break through the part \(base_t \+ pad_1_h"):
                check_edit(path, {"hole_1_csk_angle": 30.0, "pad_1_h": 1.0})


def test_edit_rebuilds_a_deeper_pad_counterbore():
    solid = _cbore(_plate(), depth=3.0)
    code, _, _, _ = _scripts(solid)
    edited, count = re.subn(r"^(hole_1_cbore_depth\s*=\s*)[-\d.]+", r"\g<1>12.0", code, flags=re.M)
    assert count == 1
    expected = _cbore(_plate(), depth=12.0)
    assert run_script(edited).volume == pytest.approx(expected.val().Volume(), rel=0.002)


@pytest.mark.parametrize("depth,outer", [(3.0, 7.0), (12.0, 7.0), (3.0, 20.0)])
def test_counterbore_from_bottom_through_a_pad(tmp_path, depth, outer):
    from mesh2cad.params import GeometryError, check_edit

    solid = _cyl(_plate(), 30.0, 20.0, -1, 15, 4.0)
    solid = _cyl(solid, 30.0, 20.0, -1, depth, outer)
    code, scad, macro, q = _scripts(solid)
    assert q is not None and q["max_deviation"] < 0.05
    assert run_script(code).volume == pytest.approx(solid.val().Volume(), rel=0.002)
    for ext, text in (("py", code), ("scad", scad), ("FCMacro", macro)):
        p = _params(text)
        assert p["hole_1_cbore_depth"] == pytest.approx(depth, abs=0.01)
        assert p["hole_1_cbore_d"] == pytest.approx(outer, abs=0.01)
        assert "counterbore depth from the bottom face, through pad_1" in text
        assert "base_t + pad_1_h + 2" in text
        path = tmp_path / f"bottom.{ext}"
        path.write_text(text)
        check_edit(str(path), {"pad_1_h": 5.0})
        check_edit(str(path), {"hole_1_x": 31.0})
        with pytest.raises(GeometryError, match=r"must stay inside pad_1"):
            check_edit(str(path), {"hole_1_x": 49.0})
        with pytest.raises(GeometryError, match=r"breaks through the part \(base_t \+ pad_1_h"):
            check_edit(str(path), {"hole_1_cbore_depth": 14.0, "hole_1_cbore_d": 7.0})
        if outer > 16.0:
            with pytest.raises(GeometryError, match=r"hole_1_cbore_d overlaps pad_1"):
                check_edit(str(path), {"hole_1_cbore_depth": 12.0})
        else:
            check_edit(str(path), {"hole_1_cbore_depth": 13.0})
    if outer > 16.0:
        # The same wide counterbore cannot reach into the narrow pad.
        from mesh2cad.parametric import Unsupported, extract

        deep = _cyl(_plate(), 30.0, 20.0, -1, 15, 4.0)
        deep = _cyl(deep, 30.0, 20.0, -1, 12.0, outer)
        res = convert_mesh(to_mesh(deep), tol=0.01, with_report=False)
        with pytest.raises(Unsupported, match="from the bottom face"):
            extract(res.mesh, res.regions, res.tol)
