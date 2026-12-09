"""Straight round bosses on the bottom face of one Z extrusion.

The boss points along -Z. ``boss_N_side`` is -1. The other names are the top
boss names: ``boss_N_d``, ``boss_N_h``, ``boss_N_x``, ``boss_N_y``.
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
from mesh2cad.openscad_code import check as scad_check  # noqa: E402
from mesh2cad.openscad_code import to_openscad  # noqa: E402
from mesh2cad.parametric import Unsupported  # noqa: E402
from mesh2cad.params import GeometryError, edit_script, list_parameters  # noqa: E402
from parts import orthogonal_intersection, to_mesh  # noqa: E402

needs_openscad = pytest.mark.skipif(shutil.which("openscad") is None, reason="openscad is not installed")

OUTLINE = [(0.0, 0.0), (48.0, 0.0), (48.0, 18.0), (18.0, 18.0), (18.0, 40.0), (0.0, 40.0)]
T_OUTLINE = [(16.0, 0.0), (34.0, 0.0), (34.0, 28.0), (50.0, 28.0), (50.0, 42.0),
             (0.0, 42.0), (0.0, 28.0), (16.0, 28.0)]


def _params(code):
    return {k: float(v) for k, v in re.findall(r"^(\w+)\s*=\s*([-\d.]+)", code, re.M)}


def _l():
    return cq.Workplane("XY").polyline(OUTLINE).close().extrude(6)


def _bottom(radius, height, x, y):
    """Cylinder of ``height`` whose top sits on z=0 and which points along -Z."""
    return cq.Solid.makeCylinder(radius, height, cq.Vector(x, y, -height), cq.Vector(0, 0, 1))


def l_plate_with_bottom_bosses():
    """The L plate with two feet. One is drilled through the foot and the plate.

    Foot at (10, 9): diameter 12, 8 mm tall, with a diameter 5 hole. Foot at
    (34, 9): diameter 10, 6 mm tall, solid. Both circles sit inside the outline.
    """
    drilled = _bottom(6.0, 8.0, 10.0, 9.0)
    solid = _bottom(5.0, 6.0, 34.0, 9.0)
    hole = cq.Solid.makeCylinder(2.5, 24.0, cq.Vector(10.0, 9.0, -10.0), cq.Vector(0, 0, 1))
    return (_l().union(cq.Workplane().add(drilled)).union(cq.Workplane().add(solid))
            .cut(cq.Workplane().add(hole)))


def _plate_mesh(sigma, seed, solid=None):
    ref = to_mesh(solid if solid is not None else l_plate_with_bottom_bosses())
    tol = max(sigma, 0.01)
    mesh = add_noise(ref, sigma, seed=seed) if sigma else ref
    return ref, mesh, tol


def _expect_bosses(code, tol):
    params = _params(code)
    assert params["extrude_len"] == pytest.approx(6.0, abs=tol)
    assert params["boss_1_d"] == pytest.approx(12.0, abs=tol)
    assert params["boss_1_h"] == pytest.approx(8.0, abs=tol)
    assert params["boss_1_x"] == pytest.approx(10.0, abs=tol)
    assert params["boss_1_y"] == pytest.approx(9.0, abs=tol)
    assert params["boss_1_side"] == -1.0
    assert params["boss_2_d"] == pytest.approx(10.0, abs=tol)
    assert params["boss_2_h"] == pytest.approx(6.0, abs=tol)
    assert params["boss_2_x"] == pytest.approx(34.0, abs=tol)
    assert params["boss_2_y"] == pytest.approx(9.0, abs=tol)
    assert params["boss_2_side"] == -1.0
    assert params["hole_1_d"] == pytest.approx(5.0, abs=tol)
    assert params["hole_1_x"] == pytest.approx(10.0, abs=tol)
    assert params["hole_1_y"] == pytest.approx(9.0, abs=tol)
    assert "top_d" not in code
    assert "min(0, boss_1_side) * boss_1_h" in code
    assert "max(0, boss_1_side) * boss_1_h" in code
    return params


def _refuse(solid):
    mesh = to_mesh(solid)
    res = convert_mesh(mesh, tol=0.01, with_report=False)
    with pytest.raises(Unsupported) as caught:
        to_cadquery(res.mesh, res.regions, res.tol)
    return str(caught.value)


@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
def test_cadquery_bottom_bosses_on_an_l(sigma, seed):
    ref, mesh, tol = _plate_mesh(sigma, seed)
    res = convert_mesh(mesh, tol=tol, with_report=False)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    limit = max(4 * res.tol, 0.1)
    assert q["max_deviation"] <= limit
    assert q["volume_error_pct"] <= 1.0
    _expect_bosses(code, 0.05 if sigma == 0.0 else 0.15)
    assert ".circle(boss_1_d / 2).extrude(boss_1_h)" in code
    assert "boss_1_side * boss_1_h if boss_1_side < 0 else extrude_len" in code
    against = cq_check(code, ref)
    assert against["max_deviation"] < (0.05 if sigma == 0.0 else 0.25)
    assert against["volume_error_pct"] < 0.5


@needs_openscad
@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
def test_openscad_bottom_bosses_on_an_l(sigma, seed, tmp_path):
    ref, mesh, tol = _plate_mesh(sigma, seed)
    res = convert_mesh(mesh, tol=tol, with_report=False)
    code, q = to_openscad(res.mesh, res.regions, res.tol)
    assert q["max_deviation"] <= max(4 * res.tol, 0.1)
    assert q["volume_error_pct"] <= 1.0
    _expect_bosses(code, 0.05 if sigma == 0.0 else 0.15)
    assert "/* [Bosses] */" in code
    assert "cylinder(h=boss_1_h, d=boss_1_d);" in code
    assert "boss_1_side < 0 ? boss_1_side * boss_1_h : extrude_len" in code
    against = scad_check(code, ref, tmp_path)
    assert against["max_deviation"] < (0.05 if sigma == 0.0 else 0.25)
    assert against["volume_error_pct"] < 0.5


@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
def test_freecad_macro_fuses_bottom_bosses_on_an_l(sigma, seed):
    """The macro is written when the same gate passes.

    ``freecadcmd`` is not required: without it the check is CadQuery's, and
    the returned measurement is None.
    """
    _ref, mesh, tol = _plate_mesh(sigma, seed)
    res = convert_mesh(mesh, tol=tol, with_report=False)
    code, q = to_freecad(res.mesh, res.regions, res.tol)
    assert q is None or q["max_deviation"] <= max(4 * res.tol, 0.1)
    _expect_bosses(code, 0.05 if sigma == 0.0 else 0.15)
    assert "result.fuse(Part.makeCylinder(boss_1_d / 2, boss_1_h," in code
    assert "boss_1_side * boss_1_h if boss_1_side < 0 else extrude_len" in code
    assert code.index("result.fuse(Part.makeCylinder(boss_1_d / 2, boss_1_h,") < code.index("hole_1_d / 2")


def test_exporters_share_bottom_boss_parameters():
    _ref, mesh, tol = _plate_mesh(0.0, 0)
    res = convert_mesh(mesh, tol=tol, with_report=False)
    cq, _ = to_cadquery(res.mesh, res.regions, res.tol, verify=False)
    scad, _ = to_openscad(res.mesh, res.regions, res.tol, verify=False)
    macro, _ = to_freecad(res.mesh, res.regions, res.tol, verify=False)
    assert _params(scad) == _params(cq) == _params(macro)
    assert _params(cq)["boss_1_side"] == -1.0
    assert _params(cq)["boss_2_side"] == -1.0


def test_edit_bottom_boss_height_and_refuses_bad_values(tmp_path):
    _ref, mesh, tol = _plate_mesh(0.0, 0)
    res = convert_mesh(mesh, tol=tol, with_report=False)
    code, _ = to_cadquery(res.mesh, res.regions, res.tol, verify=False)
    script = tmp_path / "plate.py"
    script.write_text(code, encoding="utf-8")
    listed = {item["name"]: item for item in list_parameters(str(script))["parameters"]}
    assert listed["boss_1_side"]["kind"] == "direction"
    assert listed["boss_1_side"]["unit"] is None
    assert listed["boss_1_side"]["value"] == -1.0
    assert listed["boss_2_h"]["kind"] == "length"
    assert listed["boss_1_d"]["kind"] == "diameter"
    before = abs(run_script(code).volume)
    # the drilled foot grows by a tube (the hole keeps going through it)
    drilled = edit_script(str(script), {"boss_1_h": 12}, output_path=str(tmp_path / "out.step"),
                          in_place=True)
    assert drilled["valid_solid"] is True
    assert drilled["delta"]["volume"] == pytest.approx(math.pi * (6.0 ** 2 - 2.5 ** 2) * 4.0, abs=0.1)
    text = script.read_text(encoding="utf-8")
    assert re.search(r"^boss_1_h\s*=\s*12\.0", text, re.M)
    edited = edit_script(str(script), {"boss_2_h": 9}, output_path=str(tmp_path / "solid.step"),
                         in_place=True)
    assert edited["valid_solid"] is True
    text = script.read_text(encoding="utf-8")
    assert re.search(r"^boss_2_h\s*=\s*9\.0", text, re.M)
    # the solid foot grows by a cylinder; the drilled foot stays at the new height
    assert abs(run_script(text).volume) - before == pytest.approx(
        math.pi * (6.0 ** 2 - 2.5 ** 2) * 4.0 + math.pi * 5.0 ** 2 * 3.0, rel=0.01)
    missing = tmp_path / "no.step"
    with pytest.raises(GeometryError, match="boss_2_h"):
        edit_script(str(script), {"boss_2_h": 0}, output_path=str(missing))
    assert not missing.exists()
    with pytest.raises(GeometryError, match="boss_1_side"):
        edit_script(str(script), {"boss_1_side": 0}, output_path=str(missing))
    with pytest.raises(GeometryError, match="boss_1_side"):
        edit_script(str(script), {"boss_1_side": 2}, output_path=str(missing))
    with pytest.raises(GeometryError, match="boss_2_d"):
        edit_script(str(script), {"boss_2_x": 47}, output_path=str(missing))
    flipped = edit_script(str(script), {"boss_2_side": 1}, output_path=str(tmp_path / "top.step"))
    assert flipped["valid_solid"] is True
    # the same cylinder, moved from the bottom face to the top face
    assert flipped["delta"]["volume"] == pytest.approx(0.0, abs=1.0)


def _rect_with_foot():
    """40×30×6 plate, not a centered box, with one Ø10 foot, 8 mm tall, at (12, 10)."""
    plate = cq.Workplane("XY").polyline([(0, 0), (40, 0), (40, 30), (0, 30)]).close().extrude(6)
    return plate.union(cq.Workplane().add(_bottom(5.0, 8.0, 12.0, 10.0)))


def _centered_plate_with_foot():
    """A CadQuery box is centered. The foot still has to become an outline script."""
    plate = cq.Workplane().box(40, 40, 6)
    foot = cq.Solid.makeCylinder(5.0, 8.0, cq.Vector(0.0, 0.0, -3.0 - 8.0), cq.Vector(0, 0, 1))
    return plate.union(cq.Workplane().add(foot))


@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
def test_bottom_boss_on_a_rectangular_plate(sigma, seed, tmp_path):
    """A rectangle is an outline, not ``base_x``, because the box path has no bottom boss."""
    ref, mesh, tol = _plate_mesh(sigma, seed, _rect_with_foot())
    res = convert_mesh(mesh, tol=tol, with_report=False)
    limit = max(4 * res.tol, 0.1)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    assert q["max_deviation"] <= limit and q["volume_error_pct"] <= 1.0
    params = _params(code)
    assert "base_x" not in params
    assert params["boss_1_side"] == -1.0
    assert params["boss_1_d"] == pytest.approx(10.0, abs=0.05 if sigma == 0.0 else 0.15)
    assert params["boss_1_h"] == pytest.approx(8.0, abs=0.05 if sigma == 0.0 else 0.15)
    assert params["extrude_len"] == pytest.approx(6.0, abs=0.05 if sigma == 0.0 else 0.15)
    scad, qs = to_openscad(res.mesh, res.regions, res.tol)
    macro, qm = to_freecad(res.mesh, res.regions, res.tol)
    assert qs["max_deviation"] <= limit and qs["volume_error_pct"] <= 1.0
    assert qm is None or (qm["max_deviation"] <= limit and qm["volume_error_pct"] <= 1.0)
    assert _params(scad)["boss_1_side"] == _params(macro)["boss_1_side"] == -1.0
    if shutil.which("openscad"):
        against = scad_check(scad, ref, tmp_path)
        assert against["max_deviation"] <= limit


def test_bottom_boss_on_a_centered_box_is_an_outline():
    ref = to_mesh(_centered_plate_with_foot())
    res = convert_mesh(ref, tol=0.01, with_report=False)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    assert q["max_deviation"] <= max(4 * res.tol, 0.1)
    params = _params(code)
    assert "base_x" not in params
    assert params["boss_1_side"] == -1.0
    assert params["boss_1_d"] == pytest.approx(10.0, abs=0.05)
    assert params["boss_1_h"] == pytest.approx(8.0, abs=0.05)
    assert params["boss_1_x"] == pytest.approx(0.0, abs=0.05)
    assert params["boss_1_y"] == pytest.approx(0.0, abs=0.05)


def test_bottom_boss_on_a_t_outline():
    plate = cq.Workplane("XY").polyline(T_OUTLINE).close().extrude(6)
    solid = plate.union(cq.Workplane().add(_bottom(4.0, 5.0, 25.0, 12.0)))
    ref = to_mesh(solid)
    res = convert_mesh(ref, tol=0.01, with_report=False)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    assert q["max_deviation"] <= 0.1
    assert q["volume_error_pct"] <= 1.0
    params = _params(code)
    assert params["boss_1_side"] == -1.0
    assert params["boss_1_d"] == pytest.approx(8.0, abs=0.05)
    assert params["boss_1_h"] == pytest.approx(5.0, abs=0.05)
    assert params["boss_1_x"] == pytest.approx(25.0, abs=0.05)
    assert params["boss_1_y"] == pytest.approx(12.0, abs=0.05)
    scad, qs = to_openscad(res.mesh, res.regions, res.tol, verify=False)
    macro, _qm = to_freecad(res.mesh, res.regions, res.tol, verify=False)
    assert _params(scad)["boss_1_side"] == _params(macro)["boss_1_side"] == -1.0
    assert qs is None or qs["max_deviation"] <= 0.1


def test_bottom_boss_partly_outside_the_outline_is_refused():
    solid = _l().union(cq.Workplane().add(_bottom(6.0, 8.0, 18.0, 18.0)))
    assert "a boss is partly outside the extruded outline" in _refuse(solid)


def test_hole_through_the_plate_only_under_a_bottom_boss_is_refused():
    """A solid foot covering a hole that stops at the plate is not rewritten."""
    plate = _l().cut(cq.Workplane().add(
        cq.Solid.makeCylinder(2.5, 20.0, cq.Vector(10.0, 9.0, -1.0), cq.Vector(0, 0, 1))))
    solid = plate.union(cq.Workplane().add(_bottom(6.0, 8.0, 10.0, 9.0)))
    assert "a hole meets a boss but does not pass through it" in _refuse(solid)


def test_hole_that_stops_inside_a_bottom_boss():
    """The hole leaves the free end and stops inside the foot.

    The cutter starts 2 mm below the free end, so the wall in the mesh runs
    from z=-8 to z=-4. ``hole_1_depth`` is 4, measured from that free end.
    """
    plate = _l().union(cq.Workplane().add(_bottom(6.0, 8.0, 10.0, 9.0)))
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
    assert "hole_1_depth" in code


def test_top_and_bottom_boss_on_one_outline():
    """One foot and one top boss on the same L, at different centers."""
    top = cq.Solid.makeCylinder(4.0, 5.0, cq.Vector(34.0, 9.0, 6.0), cq.Vector(0, 0, 1))
    solid = _l().union(cq.Workplane().add(_bottom(5.0, 8.0, 10.0, 9.0))).union(cq.Workplane().add(top))
    ref = to_mesh(solid)
    res = convert_mesh(ref, tol=0.01, with_report=False)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    assert q["max_deviation"] <= 0.1
    params = _params(code)
    assert params["boss_1_side"] == -1.0
    assert params["boss_1_x"] == pytest.approx(10.0, abs=0.05)
    assert "boss_2_side" not in params
    assert params["boss_2_h"] == pytest.approx(5.0, abs=0.05)
    assert params["boss_2_x"] == pytest.approx(34.0, abs=0.05)
    assert "extrude_0 + extrude_len" in code


def test_cylinder_that_leaves_both_faces_is_refused():
    """One wall through the plate, out the top and the bottom, is not two bosses."""
    top = cq.Solid.makeCylinder(5.0, 8.0, cq.Vector(10.0, 9.0, 6.0), cq.Vector(0, 0, 1))
    solid = _l().union(cq.Workplane().add(_bottom(5.0, 8.0, 10.0, 9.0))).union(cq.Workplane().add(top))
    assert "a boss on an extruded outline is not supported yet" in _refuse(solid)


def test_bottom_boss_on_a_combined_extrusion_is_named():
    """A foot under the intersection is boss_1_side, the same name as one outline."""
    solid = orthogonal_intersection().union(cq.Workplane().add(
        cq.Solid.makeCylinder(4.0, 6.0, cq.Vector(10.0, 10.0, -6.0), cq.Vector(0, 0, 1))))
    mesh = to_mesh(solid)
    res = convert_mesh(mesh, tol=0.01, with_report=False)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    assert q["max_deviation"] <= 0.1
    assert q["volume_error_pct"] <= 1.0
    params = _params(code)
    assert params["boss_1_side"] == -1.0
    assert params["boss_1_d"] == pytest.approx(8.0, abs=0.05)
    assert params["boss_1_h"] == pytest.approx(6.0, abs=0.05)
