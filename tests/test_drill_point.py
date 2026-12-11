"""Blind round holes whose floor is a drill point.

``hole_N_depth`` is the cylindrical part, measured from the face the hole
opens on. ``hole_N_tip_angle`` is the included angle of the cone, in degrees.
The point length is ``(hole_N_d / 2) / tan(hole_N_tip_angle / 2)`` and is not
part of ``hole_N_depth``.
"""
import math
import re
import shutil

import pytest

from marks import sweep

pytest.importorskip("cadquery")
import cadquery as cq  # noqa: E402

from mesh2cad.cadquery_code import check as cq_check  # noqa: E402
from mesh2cad.cadquery_code import run_script, to_cadquery  # noqa: E402
from mesh2cad.convert import convert_mesh  # noqa: E402
from mesh2cad.freecad_code import to_freecad  # noqa: E402
from mesh2cad.io import add_noise  # noqa: E402
from mesh2cad.mcp_server import edit_params, list_params  # noqa: E402
from mesh2cad.openscad_code import check as scad_check  # noqa: E402
from mesh2cad.openscad_code import to_openscad  # noqa: E402
from mesh2cad.parametric import Unsupported  # noqa: E402
from mesh2cad.params import GeometryError, edit_script  # noqa: E402
from parts import to_mesh  # noqa: E402

OUTLINE = [(0.0, 0.0), (48.0, 0.0), (48.0, 18.0), (18.0, 18.0), (18.0, 40.0), (0.0, 40.0)]
ANGLE = 118.0
RADIUS = 2.0
TIP_H = RADIUS / math.tan(math.radians(ANGLE / 2.0))


def _params(code):
    return {k: float(v) for k, v in re.findall(r"^(\w+)\s*=\s*([-\d.]+)", code, re.M)}


def _plate(thickness):
    return cq.Workplane("XY").polyline(OUTLINE).close().extrude(thickness)


def _tip_down(depth, z_open, x=10.0, y=9.0):
    """Cylinder of ``depth`` opening at ``z_open``, plus a 118 degree point below it."""
    wall = cq.Solid.makeCylinder(
        RADIUS, depth, cq.Vector(x, y, z_open - depth), cq.Vector(0, 0, 1))
    point = cq.Solid.makeCone(
        0.0, RADIUS, TIP_H, cq.Vector(x, y, z_open - depth - TIP_H), cq.Vector(0, 0, 1))
    return wall, point


def _tip_up(depth, z_open, x=10.0, y=9.0):
    """Cylinder of ``depth`` opening at ``z_open``, plus a 118 degree point above it."""
    wall = cq.Solid.makeCylinder(RADIUS, depth, cq.Vector(x, y, z_open), cq.Vector(0, 0, 1))
    point = cq.Solid.makeCone(
        RADIUS, 0.0, TIP_H, cq.Vector(x, y, z_open + depth), cq.Vector(0, 0, 1))
    return wall, point


def _case(name):
    """``(solid, expect)``. ``where`` is the depth note."""
    common = {"hole_d": 4.0, "angle": ANGLE, "x": 10.0, "y": 9.0}
    if name == "top":
        wall, point = _tip_down(4.0, 10.0)
        solid = _plate(10).cut(cq.Workplane().add(wall)).cut(cq.Workplane().add(point))
        return solid, {**common, "depth": 4.0, "where": "the top face", "side": None,
                       "boss": None, "thickness": 10.0}
    if name == "bottom":
        wall, point = _tip_up(4.0, 0.0, x=24.0)
        solid = _plate(10).cut(cq.Workplane().add(wall)).cut(cq.Workplane().add(point))
        return solid, {**common, "x": 24.0, "depth": 4.0, "where": "the bottom face",
                       "side": None, "boss": None, "thickness": 10.0}
    if name == "top_boss":
        boss = cq.Solid.makeCylinder(6.0, 8.0, cq.Vector(10.0, 9.0, 6.0), cq.Vector(0, 0, 1))
        wall, point = _tip_down(5.0, 14.0)
        solid = (_plate(6).union(cq.Workplane().add(boss))
                 .cut(cq.Workplane().add(wall)).cut(cq.Workplane().add(point)))
        return solid, {**common, "depth": 5.0, "where": "the free end of boss_1",
                       "side": None, "boss": (12.0, 8.0), "thickness": 6.0}
    if name == "bottom_boss":
        foot = cq.Solid.makeCylinder(6.0, 8.0, cq.Vector(10.0, 9.0, -8.0), cq.Vector(0, 0, 1))
        wall, point = _tip_up(5.0, -8.0)
        solid = (_plate(6).union(cq.Workplane().add(foot))
                 .cut(cq.Workplane().add(wall)).cut(cq.Workplane().add(point)))
        return solid, {**common, "depth": 5.0, "where": "the free end of boss_1",
                       "side": -1.0, "boss": (12.0, 8.0), "thickness": 6.0}
    raise AssertionError(name)


def _fit(name, sigma, seed):
    solid, expect = _case(name)
    ref = to_mesh(solid)
    tol = max(sigma, 0.01)
    mesh = add_noise(ref, sigma, seed=seed) if sigma else ref
    res = convert_mesh(mesh, tol=tol, with_report=False)
    return ref, res, expect


def _expect(code, expect, tol):
    params = _params(code)
    assert params["extrude_len"] == pytest.approx(expect["thickness"], abs=tol)
    assert params["hole_1_d"] == pytest.approx(expect["hole_d"], abs=tol)
    assert params["hole_1_x"] == pytest.approx(expect["x"], abs=tol)
    assert params["hole_1_y"] == pytest.approx(expect["y"], abs=tol)
    assert params["hole_1_depth"] == pytest.approx(expect["depth"], abs=tol)
    assert params["hole_1_tip_angle"] == pytest.approx(expect["angle"], abs=1.0 if tol <= 0.05 else 3.0)
    assert f"cylindrical depth from {expect['where']}" in code
    assert "included angle of the drill point" in code
    assert "hole_1_tip_h" in code
    if expect["boss"] is None:
        assert "boss_1_d" not in params
    else:
        diameter, height = expect["boss"]
        assert params["boss_1_d"] == pytest.approx(diameter, abs=tol)
        assert params["boss_1_h"] == pytest.approx(height, abs=tol)
    if expect["side"] is None:
        assert "boss_1_side" not in params
    else:
        assert params["boss_1_side"] == expect["side"]
    return params


def _refuse(solid):
    mesh = to_mesh(solid)
    res = convert_mesh(mesh, tol=0.01, with_report=False)
    with pytest.raises(Unsupported) as caught:
        to_cadquery(res.mesh, res.regions, res.tol)
    return str(caught.value)


def _written(fn, res):
    """The script when the gate passes, or None when the fit is refused.

    At 0.05 mm a short drill point sits near the gate. Which seed crosses it
    is not stable, so a refusal is kept and a written script is checked.
    With no noise the script is required.
    """
    try:
        return fn(res.mesh, res.regions, res.tol)
    except Unsupported:
        return None


@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
@pytest.mark.parametrize("name", ["top", "bottom", "top_boss", "bottom_boss"])
def test_drill_point_passes_the_gate(name, sigma, seed, tmp_path):
    ref, res, expect = _fit(name, sigma, seed)
    limit = max(4 * res.tol, 0.1)
    tol = 0.05 if sigma == 0.0 else 0.15
    got = _written(to_cadquery, res)
    if sigma == 0.0:
        assert got is not None
    if got is None:
        return
    code, q = got
    assert q["max_deviation"] <= limit
    assert q["volume_error_pct"] <= 1.0
    _expect(code, expect, tol)
    against = cq_check(code, ref)
    assert against["max_deviation"] <= (0.05 if sigma == 0.0 else 0.25)
    assert against["volume_error_pct"] <= 1.0
    macro_got = _written(to_freecad, res)
    if sigma == 0.0:
        assert macro_got is not None
    if macro_got is not None:
        macro, qm = macro_got
        assert qm is None or (qm["max_deviation"] <= limit and qm["volume_error_pct"] <= 1.0)
        _expect(macro, expect, tol)
        assert "Part.makeCone(" in macro
        assert "hole_1_tip_h" in macro
    if shutil.which("openscad"):
        scad_got = _written(to_openscad, res)
        if sigma == 0.0:
            assert scad_got is not None
        if scad_got is None:
            return
        scad, qs = scad_got
        assert qs["max_deviation"] <= limit
        assert qs["volume_error_pct"] <= 1.0
        _expect(scad, expect, tol)
        assert "cylinder(h=hole_1_tip_h, r1=" in scad
        opened = scad_check(scad, ref, tmp_path)
        assert opened["max_deviation"] <= (0.05 if sigma == 0.0 else 0.25)
        assert opened["volume_error_pct"] <= 1.0


def test_tip_that_continues_into_the_plate():
    """The cylinder ends at the plate top. The point continues into the plate."""
    boss = cq.Solid.makeCylinder(6.0, 8.0, cq.Vector(10.0, 9.0, 6.0), cq.Vector(0, 0, 1))
    wall, point = _tip_down(8.0, 14.0)
    solid = (_plate(6).union(cq.Workplane().add(boss))
             .cut(cq.Workplane().add(wall)).cut(cq.Workplane().add(point)))
    ref = to_mesh(solid)
    res = convert_mesh(ref, tol=0.01, with_report=False)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    assert q["max_deviation"] <= 0.1
    assert q["volume_error_pct"] <= 1.0
    params = _params(code)
    assert params["hole_1_depth"] == pytest.approx(8.0, abs=0.05)
    assert params["hole_1_tip_angle"] == pytest.approx(ANGLE, abs=0.5)
    assert "cylindrical depth from the free end of boss_1" in code


def test_drill_point_in_a_top_frustum():
    free_d = 12.0 - 16.0 * math.tan(math.radians(8.0))
    frustum = cq.Solid.makeCone(
        6.0, free_d / 2.0, 8.0, cq.Vector(10.0, 9.0, 6.0), cq.Vector(0, 0, 1))
    wall, point = _tip_down(5.0, 14.0)
    solid = (_plate(6).union(cq.Workplane().add(frustum))
             .cut(cq.Workplane().add(wall)).cut(cq.Workplane().add(point)))
    ref = to_mesh(solid)
    res = convert_mesh(ref, tol=0.01, with_report=False)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    assert q["max_deviation"] <= 0.1
    assert q["volume_error_pct"] <= 1.0
    params = _params(code)
    assert params["boss_1_top_d"] == pytest.approx(free_d, abs=0.05)
    assert params["hole_1_depth"] == pytest.approx(5.0, abs=0.05)
    assert params["hole_1_tip_angle"] == pytest.approx(ANGLE, abs=0.5)


def test_rectangular_plate_is_an_outline():
    """A rectangle has no box name for a drill point, so it stays an extrusion."""
    wall, point = _tip_down(4.0, 10.0, x=20.0, y=15.0)
    solid = (cq.Workplane("XY").rect(40, 30, centered=False).extrude(10)
             .cut(cq.Workplane().add(wall)).cut(cq.Workplane().add(point)))
    ref = to_mesh(solid)
    res = convert_mesh(ref, tol=0.01, with_report=False)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    assert q["max_deviation"] <= 0.1
    params = _params(code)
    assert "base_x" not in params
    assert params["extrude_len"] == pytest.approx(10.0, abs=0.05)
    assert params["hole_1_depth"] == pytest.approx(4.0, abs=0.05)
    assert params["hole_1_tip_angle"] == pytest.approx(ANGLE, abs=0.5)
    assert "cylindrical depth from the top face" in code


def test_edit_angle_and_refuse_a_bad_tip(tmp_path):
    _ref, res, _expect_row = _fit("top", 0.0, 0)
    code, _q = to_cadquery(res.mesh, res.regions, res.tol, verify=False)
    script = tmp_path / "plate.py"
    script.write_text(code, encoding="utf-8")
    listed = {item["name"]: item for item in list_params(str(script))["parameters"]}
    assert listed["hole_1_depth"]["kind"] == "depth"
    assert listed["hole_1_depth"]["unit"] == "mm"
    assert "cylindrical depth from the top face" in listed["hole_1_depth"]["note"]
    assert listed["hole_1_tip_angle"]["kind"] == "angle"
    assert listed["hole_1_tip_angle"]["unit"] == "deg"
    assert listed["hole_1_d"]["kind"] == "diameter"
    before = abs(run_script(code).volume)
    edit_params(str(script), {"hole_1_tip_angle": 90}, output_path=str(tmp_path / "out.step"))
    text = script.read_text(encoding="utf-8")
    assert re.search(r"^hole_1_tip_angle\s*=\s*90\.0", text, re.M)
    # the point grows from 1.2017 mm to 2 mm; the cylinder is unchanged
    longer = TIP_H
    shorter = RADIUS / math.tan(math.radians(45.0))
    assert before - abs(run_script(text).volume) == pytest.approx(
        math.pi * RADIUS ** 2 * (shorter - longer) / 3.0, rel=0.02)
    raw = script.read_bytes()
    for bad in (0, -1, 180):
        with pytest.raises(GeometryError, match="must be greater than 0 and less than 180"):
            edit_script(str(script), {"hole_1_tip_angle": bad}, output_path=str(tmp_path / "no.step"))
        refused = edit_params(str(script), {"hole_1_tip_angle": bad}, output_path=str(tmp_path / "no.step"))
        assert "must be greater than 0 and less than 180" in refused["error"]
        assert script.read_bytes() == raw
    with pytest.raises(GeometryError, match="breaks through the plate"):
        edit_script(str(script), {"hole_1_tip_angle": 20}, output_path=str(tmp_path / "no.step"))
    assert script.read_bytes() == raw
    with pytest.raises(GeometryError, match="breaks through the plate"):
        edit_script(str(script), {"hole_1_depth": 9}, output_path=str(tmp_path / "no.step"))
    assert script.read_bytes() == raw
    assert not (tmp_path / "no.step").exists()


def test_edit_boss_depth_keeps_the_point_and_refuses_breakthrough(tmp_path):
    _ref, res, _expect_row = _fit("top_boss", 0.0, 0)
    code, _q = to_cadquery(res.mesh, res.regions, res.tol, verify=False)
    script = tmp_path / "plate.py"
    script.write_text(code, encoding="utf-8")
    before = abs(run_script(code).volume)
    edit_params(str(script), {"hole_1_depth": 8}, output_path=str(tmp_path / "out.step"))
    text = script.read_text(encoding="utf-8")
    assert before - abs(run_script(text).volume) == pytest.approx(math.pi * RADIUS ** 2 * 3.0, rel=0.02)
    raw = script.read_bytes()
    with pytest.raises(GeometryError, match="breaks through the plate"):
        edit_script(str(script), {"hole_1_depth": 13}, output_path=str(tmp_path / "no.step"))
    refused = edit_params(str(script), {"hole_1_depth": 13}, output_path=str(tmp_path / "no.step"))
    assert "breaks through the plate" in refused["error"]
    assert script.read_bytes() == raw
    with pytest.raises(GeometryError, match="breaks through the plate"):
        edit_script(str(script), {"hole_1_tip_angle": 20}, output_path=str(tmp_path / "no.step"))
    assert script.read_bytes() == raw


def test_drill_point_from_the_plate_bottom_into_a_top_boss():
    """The cylinder enters the boss. The point stays short of the free end.

    ``hole_1_depth`` is the cylinder, measured from the plate bottom.
    """
    boss = cq.Solid.makeCylinder(6.0, 8.0, cq.Vector(10.0, 9.0, 6.0), cq.Vector(0, 0, 1))
    wall, point = _tip_up(8.0, 0.0)
    solid = (_plate(6).union(cq.Workplane().add(boss))
             .cut(cq.Workplane().add(wall)).cut(cq.Workplane().add(point)))
    ref = to_mesh(solid)
    res = convert_mesh(ref, tol=0.01, with_report=False)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    assert q["max_deviation"] <= 0.1
    assert q["volume_error_pct"] <= 1.0
    params = _params(code)
    assert params["hole_1_depth"] == pytest.approx(8.0, abs=0.05)
    assert params["hole_1_tip_angle"] == pytest.approx(ANGLE, abs=0.5)
    assert params["boss_1_h"] == pytest.approx(8.0, abs=0.05)
    assert "cylindrical depth from the bottom face, inside boss_1" in code
    assert "extrude_0 - 1" in code
    assert "hole_1_tip_h" in code
    macro, _qm = to_freecad(res.mesh, res.regions, res.tol, verify=False)
    assert "Part.makeCone(" in macro
    assert _params(macro)["hole_1_tip_angle"] == params["hole_1_tip_angle"]


def test_drill_point_from_the_plate_top_into_a_bottom_boss(tmp_path):
    """The cylinder enters the foot. The point stays short of the free end.

    ``hole_1_depth`` is the cylinder, measured from the plate top. The cutter
    is the same one a top-opening blind hole uses.
    """
    foot = cq.Solid.makeCylinder(6.0, 8.0, cq.Vector(10.0, 9.0, -8.0), cq.Vector(0, 0, 1))
    wall, point = _tip_down(8.0, 6.0)
    solid = (_plate(6).union(cq.Workplane().add(foot))
             .cut(cq.Workplane().add(wall)).cut(cq.Workplane().add(point)))
    ref = to_mesh(solid)
    res = convert_mesh(ref, tol=0.01, with_report=False)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    assert q["max_deviation"] <= 0.1
    assert q["volume_error_pct"] <= 1.0
    params = _params(code)
    assert params["hole_1_depth"] == pytest.approx(8.0, abs=0.05)
    assert params["hole_1_tip_angle"] == pytest.approx(ANGLE, abs=0.5)
    assert params["boss_1_h"] == pytest.approx(8.0, abs=0.05)
    assert params["boss_1_side"] == -1.0
    assert "cylindrical depth from the top face, inside boss_1" in code
    assert "((extrude_0 + extrude_len) - hole_1_depth)" in code
    assert "(hole_1_depth + 1)" in code
    assert "hole_1_tip_h" in code
    macro, _qm = to_freecad(res.mesh, res.regions, res.tol, verify=False)
    assert "Part.makeCone(" in macro
    assert _params(macro)["hole_1_tip_angle"] == params["hole_1_tip_angle"]
    assert "((extrude_0 + extrude_len) - hole_1_depth)" in macro
    scad, _qs = to_openscad(res.mesh, res.regions, res.tol, verify=False)
    assert _params(scad)["hole_1_depth"] == params["hole_1_depth"]
    assert _params(scad)["hole_1_tip_angle"] == params["hole_1_tip_angle"]
    assert "cylinder(h=(hole_1_depth + 1), d=hole_1_d);" in scad
    assert "cylinder(h=hole_1_tip_h, r1=0, r2=hole_1_d / 2);" in scad
    script = tmp_path / "plate.py"
    script.write_text(code, encoding="utf-8")
    before = abs(run_script(code).volume)
    edit_script(str(script), {"hole_1_depth": 10}, output_path=str(tmp_path / "out.step"), in_place=True)
    text = script.read_text(encoding="utf-8")
    assert before - abs(run_script(text).volume) == pytest.approx(math.pi * RADIUS ** 2 * 2.0, rel=0.02)
    raw = script.read_bytes()
    with pytest.raises(GeometryError, match="breaks through the plate"):
        edit_script(str(script), {"hole_1_depth": 13}, output_path=str(tmp_path / "no.step"))
    refused = edit_params(str(script), {"hole_1_depth": 13}, output_path=str(tmp_path / "no.step"))
    assert "boss_1_h + extrude_len is 14.0 mm" in refused["error"]
    assert script.read_bytes() == raw


def test_exporters_share_the_tip_angle():
    _ref, res, expect = _fit("top", 0.0, 0)
    cq, _ = to_cadquery(res.mesh, res.regions, res.tol, verify=False)
    scad, _ = to_openscad(res.mesh, res.regions, res.tol, verify=False)
    macro, _ = to_freecad(res.mesh, res.regions, res.tol, verify=False)
    assert _params(scad)["hole_1_tip_angle"] == _params(cq)["hole_1_tip_angle"] == _params(macro)["hole_1_tip_angle"]
    assert _params(scad)["hole_1_depth"] == _params(cq)["hole_1_depth"] == _params(macro)["hole_1_depth"]
    assert _params(scad) == _params(cq) == _params(macro)
    _expect(scad, expect, 0.05)
    assert "cylinder(h=(hole_1_depth + 1), d=hole_1_d);" in scad
    assert "cylinder(h=hole_1_tip_h, r1=0, r2=hole_1_d / 2);" in scad
