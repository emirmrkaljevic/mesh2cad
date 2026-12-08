"""Cone-frustum bosses on the bottom face of one Z extrusion.

``boss_N_d`` is the diameter where the boss meets the face. ``boss_N_top_d``
is the free end. ``boss_N_side`` is -1, and 1 moves that frustum onto the top
face. A straight bottom boss does not grow ``boss_N_top_d``.
"""
import math
import re

import pytest

from marks import sweep

pytest.importorskip("cadquery")
import cadquery as cq  # noqa: E402

from mesh2cad.cadquery_code import check as cq_check  # noqa: E402
from mesh2cad.cadquery_code import run_script, to_cadquery  # noqa: E402
from mesh2cad.convert import convert_mesh  # noqa: E402
from mesh2cad.freecad_code import to_freecad  # noqa: E402
from mesh2cad.io import add_noise  # noqa: E402
from mesh2cad.openscad_code import check as scad_check  # noqa: E402
from mesh2cad.openscad_code import to_openscad  # noqa: E402
from mesh2cad.parametric import Unsupported  # noqa: E402
from mesh2cad.params import GeometryError, edit_script, list_parameters  # noqa: E402
from parts import orthogonal_intersection, to_mesh  # noqa: E402

OUTLINE = [(0.0, 0.0), (48.0, 0.0), (48.0, 18.0), (18.0, 18.0), (18.0, 40.0), (0.0, 40.0)]
# Ø12 at the face, 8 mm tall, 8 degrees. Free end is Ø12 - 16·tan(8°) = 9.75 mm.
FREE_D = 12.0 - 16.0 * math.tan(math.radians(8.0))


def _params(code):
    return {k: float(v) for k, v in re.findall(r"^(\w+)\s*=\s*([-\d.]+)", code, re.M)}


def _frustum(r0, r1, height):
    return math.pi * height * (r0 * r0 + r0 * r1 + r1 * r1) / 3.0


def _bottom_cone(r_face, r_free, height, x, y, z_face=0.0):
    """Frustum with ``r_face`` on ``z_face`` and the free end along -Z."""
    return cq.Solid.makeCone(
        r_free, r_face, height, cq.Vector(x, y, z_face - height), cq.Vector(0, 0, 1))


def _l_taper(hole=False):
    """L plate, 6 mm, with the drafted foot at (10, 9).

    ``hole`` cuts an Ø4 cylinder through the foot and the plate.
    """
    r_free = 6.0 - 8.0 * math.tan(math.radians(8.0))
    solid = (cq.Workplane("XY").polyline(OUTLINE).close().extrude(6)
             .union(cq.Workplane().add(_bottom_cone(6.0, r_free, 8.0, 10.0, 9.0))))
    if hole:
        cutter = cq.Solid.makeCylinder(2.0, 30.0, cq.Vector(10.0, 9.0, -12.0), cq.Vector(0, 0, 1))
        solid = solid.cut(cq.Workplane().add(cutter))
    return solid


def _fit(solid, sigma, seed):
    ref = to_mesh(solid)
    tol = max(sigma, 0.01)
    mesh = add_noise(ref, sigma, seed=seed) if sigma else ref
    res = convert_mesh(mesh, tol=tol, with_report=False)
    return ref, res


def _expect_frustum(code, tol, hole=None):
    params = _params(code)
    assert params["extrude_len"] == pytest.approx(6.0, abs=tol)
    assert params["boss_1_d"] == pytest.approx(12.0, abs=tol)
    assert params["boss_1_h"] == pytest.approx(8.0, abs=tol)
    assert params["boss_1_top_d"] == pytest.approx(FREE_D, abs=tol)
    assert params["boss_1_x"] == pytest.approx(10.0, abs=tol)
    assert params["boss_1_y"] == pytest.approx(9.0, abs=tol)
    assert params["boss_1_side"] == -1.0
    assert "boss_1_draft_deg" not in params
    if hole is None:
        assert "hole_1_d" not in params
    else:
        assert params["hole_1_d"] == pytest.approx(hole, abs=tol)
        assert "min(0, boss_1_side) * boss_1_h" in code
        assert "max(0, boss_1_side) * boss_1_h" in code
    return params


def _expect_writers(code, scad, macro):
    low = "(boss_1_top_d if boss_1_side < 0 else boss_1_d) / 2"
    high = "(boss_1_d if boss_1_side < 0 else boss_1_top_d) / 2"
    assert f"Solid.makeCone({low}, {high}, boss_1_h," in code
    assert "boss_1_side * boss_1_h if boss_1_side < 0 else extrude_len" in code
    assert (".circle(boss_1_d / 2).extrude(boss_1_h)" not in code)
    assert ("cylinder(h=boss_1_h, d1=(boss_1_side < 0 ? boss_1_top_d : boss_1_d), "
            "d2=(boss_1_side < 0 ? boss_1_d : boss_1_top_d));") in scad
    assert "boss_1_side < 0 ? boss_1_side * boss_1_h : extrude_len" in scad
    assert f"Part.makeCone({low}, {high}, boss_1_h," in macro
    assert "boss_1_side * boss_1_h if boss_1_side < 0 else extrude_len" in macro


def _refuse(solid):
    mesh = to_mesh(solid)
    res = convert_mesh(mesh, tol=0.01, with_report=False)
    with pytest.raises(Unsupported) as caught:
        to_cadquery(res.mesh, res.regions, res.tol)
    return str(caught.value)


@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
def test_tapered_bottom_boss_on_an_l(sigma, seed, tmp_path):
    ref, res = _fit(_l_taper(), sigma, seed)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    scad, qs = to_openscad(res.mesh, res.regions, res.tol)
    macro, qm = to_freecad(res.mesh, res.regions, res.tol)
    limit = max(4 * res.tol, 0.1)
    assert q["max_deviation"] <= limit and q["volume_error_pct"] <= 1.0
    assert qs["max_deviation"] <= limit and qs["volume_error_pct"] <= 1.0
    assert qm is None or (qm["max_deviation"] <= limit and qm["volume_error_pct"] <= 1.0)
    near = 0.05 if sigma == 0.0 else 0.15
    for text in (code, scad, macro):
        _expect_frustum(text, near)
    _expect_writers(code, scad, macro)
    against = scad_check(scad, ref, tmp_path)
    assert against["max_deviation"] < (0.08 if sigma == 0.0 else 0.25)
    assert against["volume_error_pct"] < 0.5


@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
def test_hole_through_a_tapered_bottom_boss(sigma, seed):
    """Ø4 through the foot and the plate. The cutter follows boss_1_side."""
    ref, res = _fit(_l_taper(hole=True), sigma, seed)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    scad, qs = to_openscad(res.mesh, res.regions, res.tol)
    macro, qm = to_freecad(res.mesh, res.regions, res.tol)
    limit = max(4 * res.tol, 0.1)
    assert q["max_deviation"] <= limit and q["volume_error_pct"] <= 1.0
    assert qs["max_deviation"] <= limit and qs["volume_error_pct"] <= 1.0
    assert qm is None or (qm["max_deviation"] <= limit and qm["volume_error_pct"] <= 1.0)
    near = 0.05 if sigma == 0.0 else 0.15
    for text in (code, scad, macro):
        _expect_frustum(text, near, hole=4.0)
    _expect_writers(code, scad, macro)
    against = cq_check(code, ref)
    assert against["max_deviation"] < (0.08 if sigma == 0.0 else 0.25)
    assert against["volume_error_pct"] < 0.5


def test_exporters_share_tapered_bottom_parameters():
    _ref, res = _fit(_l_taper(), 0.0, 0)
    cq_code, _ = to_cadquery(res.mesh, res.regions, res.tol, verify=False)
    scad, _ = to_openscad(res.mesh, res.regions, res.tol, verify=False)
    macro, _ = to_freecad(res.mesh, res.regions, res.tol, verify=False)
    assert _params(scad) == _params(cq_code) == _params(macro)
    assert _params(cq_code)["boss_1_side"] == -1.0
    assert "boss_1_top_d" in _params(cq_code)


def test_rectangular_plate_with_a_tapered_foot_is_an_outline():
    """A rectangle is an outline. The box vocabulary has no bottom boss."""
    plate = cq.Workplane("XY").polyline([(0, 0), (40, 0), (40, 30), (0, 30)]).close().extrude(6)
    r_free = 5.0 - 8.0 * math.tan(math.radians(8.0))
    solid = plate.union(cq.Workplane().add(_bottom_cone(5.0, r_free, 8.0, 12.0, 10.0)))
    ref = to_mesh(solid)
    res = convert_mesh(ref, tol=0.01, with_report=False)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    assert q["max_deviation"] <= max(4 * res.tol, 0.1)
    assert q["volume_error_pct"] <= 1.0
    params = _params(code)
    assert "base_x" not in params
    assert params["boss_1_side"] == -1.0
    assert params["boss_1_d"] == pytest.approx(10.0, abs=0.05)
    assert params["boss_1_h"] == pytest.approx(8.0, abs=0.05)
    assert params["boss_1_top_d"] == pytest.approx(2.0 * r_free, abs=0.05)
    scad, qs = to_openscad(res.mesh, res.regions, res.tol, verify=False)
    macro, qm = to_freecad(res.mesh, res.regions, res.tol, verify=False)
    assert _params(scad)["boss_1_side"] == _params(macro)["boss_1_side"] == -1.0
    assert qs is None or qs["max_deviation"] <= 0.1
    assert qm is None or qm["max_deviation"] <= 0.1


def test_edit_top_diameter_and_side(tmp_path):
    _ref, res = _fit(_l_taper(), 0.0, 0)
    code, _ = to_cadquery(res.mesh, res.regions, res.tol, verify=False)
    script = tmp_path / "plate.py"
    script.write_text(code, encoding="utf-8")
    listed = {item["name"]: item for item in list_parameters(str(script))["parameters"]}
    assert listed["boss_1_top_d"]["kind"] == "diameter"
    assert listed["boss_1_top_d"]["unit"] == "mm"
    assert listed["boss_1_side"]["kind"] == "direction"
    assert listed["boss_1_side"]["value"] == -1.0
    raw = script.read_bytes()
    before = abs(run_script(code).volume)
    edited = edit_script(str(script), {"boss_1_top_d": 8.0}, output_path=str(tmp_path / "out.step"),
                         in_place=True)
    assert edited["valid_solid"] is True
    text = script.read_text(encoding="utf-8")
    assert re.search(r"^boss_1_top_d\s*=\s*8\.0", text, re.M)
    old_r = listed["boss_1_top_d"]["value"] / 2.0
    delta = _frustum(6.0, 4.0, 8.0) - _frustum(6.0, old_r, 8.0)
    assert abs(run_script(text).volume) - before == pytest.approx(delta, rel=0.02)
    flipped = edit_script(str(script), {"boss_1_side": 1}, output_path=str(tmp_path / "top.step"),
                          in_place=True)
    assert flipped["valid_solid"] is True
    # the same frustum, moved from the bottom face to the top face
    assert flipped["delta"]["volume"] == pytest.approx(0.0, abs=1.0)
    script.write_bytes(raw)
    missing = tmp_path / "no.step"
    for bad in (0, -1):
        with pytest.raises(GeometryError, match="boss_1_top_d"):
            edit_script(str(script), {"boss_1_top_d": bad}, output_path=str(missing))
        assert script.read_bytes() == raw
        assert not missing.exists()
    with pytest.raises(GeometryError, match="does not fit"):
        edit_script(str(script), {"boss_1_top_d": 40}, output_path=str(missing))
    assert script.read_bytes() == raw
    assert not missing.exists()
    with pytest.raises(GeometryError, match="boss_1_side"):
        edit_script(str(script), {"boss_1_side": 0}, output_path=str(missing))
    assert script.read_bytes() == raw
    assert not missing.exists()
    moved = edit_script(str(script), {"boss_1_side": 1}, output_path=str(tmp_path / "moved.step"))
    assert moved["valid_solid"] is True
    assert moved["delta"]["volume"] == pytest.approx(0.0, abs=1.0)
    assert script.read_bytes() == raw


def test_mcp_lists_and_refuses_a_bottom_top_diameter(tmp_path):
    pytest.importorskip("mcp")
    from mesh2cad.mcp_server import edit_params, list_params

    _ref, res = _fit(_l_taper(), 0.0, 0)
    code, _ = to_cadquery(res.mesh, res.regions, res.tol, verify=False)
    script = tmp_path / "plate.py"
    script.write_text(code, encoding="utf-8")
    listed = {item["name"]: item for item in list_params(str(script))["parameters"]}
    assert listed["boss_1_top_d"]["kind"] == "diameter"
    assert listed["boss_1_side"]["kind"] == "direction"
    raw = script.read_bytes()
    refused = edit_params(str(script), {"boss_1_top_d": 0})
    assert "error" in refused and "boss_1_top_d" in refused["error"]
    assert script.read_bytes() == raw
    refused = edit_params(str(script), {"boss_1_top_d": 40})
    assert "error" in refused and "boss_1_top_d" in refused["error"]
    assert script.read_bytes() == raw
    edited = edit_params(str(script), {"boss_1_top_d": 8}, str(tmp_path / "out.step"))
    assert edited.get("valid_solid") is True
    assert re.search(r"^boss_1_top_d\s*=\s*8\.0", script.read_text(encoding="utf-8"), re.M)


def test_tapered_foot_partly_outside_the_outline_is_refused():
    r_free = 6.0 - 8.0 * math.tan(math.radians(8.0))
    solid = (cq.Workplane("XY").polyline(OUTLINE).close().extrude(6)
             .union(cq.Workplane().add(_bottom_cone(6.0, r_free, 8.0, 18.0, 18.0))))
    assert "a boss is partly outside the extruded outline" in _refuse(solid)


def test_hole_through_the_plate_only_under_a_tapered_foot_is_refused():
    r_free = 6.0 - 8.0 * math.tan(math.radians(8.0))
    plate = (cq.Workplane("XY").polyline(OUTLINE).close().extrude(6)
             .cut(cq.Workplane().add(
                 cq.Solid.makeCylinder(2.0, 20.0, cq.Vector(10.0, 9.0, -1.0), cq.Vector(0, 0, 1)))))
    solid = plate.union(cq.Workplane().add(_bottom_cone(6.0, r_free, 8.0, 10.0, 9.0)))
    assert "a hole meets a boss but does not pass through it" in _refuse(solid)


def test_hole_that_stops_inside_a_tapered_foot():
    """An Ø4 hole from the free end stops inside the frustum. Depth is 4."""
    r_free = 6.0 - 8.0 * math.tan(math.radians(8.0))
    plate = (cq.Workplane("XY").polyline(OUTLINE).close().extrude(6)
             .union(cq.Workplane().add(_bottom_cone(6.0, r_free, 8.0, 10.0, 9.0))))
    hole = cq.Solid.makeCylinder(2.0, 6.0, cq.Vector(10.0, 9.0, -10.0), cq.Vector(0, 0, 1))
    ref = to_mesh(plate.cut(cq.Workplane().add(hole)))
    res = convert_mesh(ref, tol=0.01, with_report=False)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    assert q["max_deviation"] <= max(4 * res.tol, 0.1)
    assert q["volume_error_pct"] <= 1.0
    params = _params(code)
    assert params["hole_1_d"] == pytest.approx(4.0, abs=0.05)
    assert params["hole_1_depth"] == pytest.approx(4.0, abs=0.05)
    assert params["boss_1_side"] == -1.0
    assert params["boss_1_top_d"] == pytest.approx(2.0 * r_free, abs=0.05)


def test_tapered_boss_on_a_combined_extrusion_is_still_refused():
    r_free = 4.0 - 6.0 * math.tan(math.radians(8.0))
    solid = orthogonal_intersection().union(cq.Workplane().add(
        _bottom_cone(4.0, r_free, 6.0, 10.0, 10.0, z_face=0.0)))
    assert "a countersink, chamfer or draft on a combined extrusion is not supported yet" in _refuse(solid)
