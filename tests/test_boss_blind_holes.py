"""Flat blind holes from the free end of a round boss on one Z extrusion.

The diameter stays ``hole_N_d``. ``hole_N_depth`` is measured from the free
end, the same way a side-boss blind hole measures ``boss_N_hole_depth``. The
floor may sit inside the boss or continue into the plate.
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
from parts import to_mesh  # noqa: E402

OUTLINE = [(0.0, 0.0), (48.0, 0.0), (48.0, 18.0), (18.0, 18.0), (18.0, 40.0), (0.0, 40.0)]
# Ø12 at the face, 8 mm tall, 8 degrees. Free end is Ø12 - 16·tan(8°).
FREE_D = 12.0 - 16.0 * math.tan(math.radians(8.0))


def _params(code):
    return {k: float(v) for k, v in re.findall(r"^(\w+)\s*=\s*([-\d.]+)", code, re.M)}


def _plate():
    return cq.Workplane("XY").polyline(OUTLINE).close().extrude(6)


def _top_cylinder(radius, height, x, y):
    return cq.Solid.makeCylinder(radius, height, cq.Vector(x, y, 6.0), cq.Vector(0, 0, 1))


def _bottom_cylinder(radius, height, x, y):
    return cq.Solid.makeCylinder(radius, height, cq.Vector(x, y, -height), cq.Vector(0, 0, 1))


def _top_frustum():
    """Ø12 at the plate, 8 mm tall, drafted 8 degrees. Free end is Ø9.75."""
    return cq.Solid.makeCone(6.0, FREE_D / 2.0, 8.0, cq.Vector(10.0, 9.0, 6.0), cq.Vector(0, 0, 1))


def _bottom_frustum():
    """The same frustum hanging from the plate. Free end is the small end."""
    return cq.Solid.makeCone(FREE_D / 2.0, 6.0, 8.0, cq.Vector(10.0, 9.0, -8.0), cq.Vector(0, 0, 1))


def _blind_down(depth, x=10.0, y=9.0, radius=2.0, z_open=14.0):
    """Cylinder of ``depth`` opening at ``z_open`` and running toward -Z."""
    return cq.Solid.makeCylinder(
        radius, depth, cq.Vector(x, y, z_open - depth), cq.Vector(0, 0, 1))


def _blind_up(depth, x=10.0, y=9.0, radius=2.0, z_open=-8.0):
    """Cylinder of ``depth`` opening at ``z_open`` and running toward +Z."""
    return cq.Solid.makeCylinder(radius, depth, cq.Vector(x, y, z_open), cq.Vector(0, 0, 1))


def _case(name):
    """``(solid, expect)``. ``expect`` is the nominal parameter set."""
    boss = _top_cylinder(6.0, 8.0, 10.0, 9.0)
    foot = _bottom_cylinder(6.0, 8.0, 10.0, 9.0)
    common = {"boss_d": 12.0, "boss_h": 8.0, "x": 10.0, "y": 9.0, "hole_d": 4.0}
    if name == "top_inside":
        solid = _plate().union(cq.Workplane().add(boss)).cut(cq.Workplane().add(_blind_down(5.0)))
        return solid, {**common, "depth": 5.0, "side": None, "top_d": None}
    if name == "top_plate":
        # free end z=14, depth 10, floor at z=4, inside the 6 mm plate
        solid = _plate().union(cq.Workplane().add(boss)).cut(cq.Workplane().add(_blind_down(10.0)))
        return solid, {**common, "depth": 10.0, "side": None, "top_d": None}
    if name == "top_frustum":
        solid = _plate().union(cq.Workplane().add(_top_frustum())).cut(cq.Workplane().add(_blind_down(5.0)))
        return solid, {**common, "depth": 5.0, "side": None, "top_d": FREE_D}
    if name == "bottom_inside":
        solid = _plate().union(cq.Workplane().add(foot)).cut(cq.Workplane().add(_blind_up(5.0)))
        return solid, {**common, "depth": 5.0, "side": -1.0, "top_d": None}
    if name == "bottom_plate":
        solid = _plate().union(cq.Workplane().add(foot)).cut(cq.Workplane().add(_blind_up(10.0)))
        return solid, {**common, "depth": 10.0, "side": -1.0, "top_d": None}
    if name == "bottom_frustum":
        solid = _plate().union(cq.Workplane().add(_bottom_frustum())).cut(
            cq.Workplane().add(_blind_up(5.0)))
        return solid, {**common, "depth": 5.0, "side": -1.0, "top_d": FREE_D}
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
    assert params["extrude_len"] == pytest.approx(6.0, abs=tol)
    assert params["boss_1_d"] == pytest.approx(expect["boss_d"], abs=tol)
    assert params["boss_1_h"] == pytest.approx(expect["boss_h"], abs=tol)
    assert params["boss_1_x"] == pytest.approx(expect["x"], abs=tol)
    assert params["boss_1_y"] == pytest.approx(expect["y"], abs=tol)
    assert params["hole_1_d"] == pytest.approx(expect["hole_d"], abs=tol)
    assert params["hole_1_x"] == pytest.approx(expect["x"], abs=tol)
    assert params["hole_1_y"] == pytest.approx(expect["y"], abs=tol)
    assert params["hole_1_depth"] == pytest.approx(expect["depth"], abs=tol)
    assert "blind depth from the free end of boss_1" in code
    if expect["side"] is None:
        assert "boss_1_side" not in params
        assert "(extrude_0 + extrude_len + boss_1_h) - hole_1_depth" in code
    else:
        assert params["boss_1_side"] == expect["side"]
        assert "boss_1_side" in code.split("hole_1_depth", 1)[-1]
    if expect["top_d"] is None:
        assert "boss_1_top_d" not in params
    else:
        assert params["boss_1_top_d"] == pytest.approx(expect["top_d"], abs=tol)
    return params


def _refuse(solid):
    mesh = to_mesh(solid)
    res = convert_mesh(mesh, tol=0.01, with_report=False)
    with pytest.raises(Unsupported) as caught:
        to_cadquery(res.mesh, res.regions, res.tol)
    return str(caught.value)


@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
@pytest.mark.parametrize("name", [
    "top_inside", "top_plate", "top_frustum", "bottom_inside", "bottom_plate", "bottom_frustum",
])
def test_blind_hole_in_a_boss_passes_the_gate(name, sigma, seed, tmp_path):
    ref, res, expect = _fit(name, sigma, seed)
    limit = max(4 * res.tol, 0.1)
    tol = 0.05 if sigma == 0.0 else 0.15
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    assert q["max_deviation"] <= limit
    assert q["volume_error_pct"] <= 1.0
    _expect(code, expect, tol)
    against = cq_check(code, ref)
    assert against["max_deviation"] <= (0.05 if sigma == 0.0 else 0.25)
    assert against["volume_error_pct"] <= 1.0
    macro, qm = to_freecad(res.mesh, res.regions, res.tol)
    assert qm is None or (qm["max_deviation"] <= limit and qm["volume_error_pct"] <= 1.0)
    _expect(macro, expect, tol)
    assert "Part.makeCylinder(hole_1_d / 2" in macro
    if shutil.which("openscad"):
        scad, qs = to_openscad(res.mesh, res.regions, res.tol)
        assert qs["max_deviation"] <= limit
        assert qs["volume_error_pct"] <= 1.0
        _expect(scad, expect, tol)
        opened = scad_check(scad, ref, tmp_path)
        assert opened["max_deviation"] <= (0.05 if sigma == 0.0 else 0.25)
        assert opened["volume_error_pct"] <= 1.0


def test_offset_hole_inside_the_boss_is_still_hole_1():
    """The circle sits inside the boss without sharing its axis."""
    boss = _top_cylinder(6.0, 8.0, 10.0, 9.0)
    hole = _blind_down(5.0, x=11.5)
    ref = to_mesh(_plate().union(cq.Workplane().add(boss)).cut(cq.Workplane().add(hole)))
    res = convert_mesh(ref, tol=0.01, with_report=False)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    assert q["max_deviation"] <= 0.1
    assert q["volume_error_pct"] <= 1.0
    params = _params(code)
    assert params["hole_1_d"] == pytest.approx(4.0, abs=0.05)
    assert params["hole_1_depth"] == pytest.approx(5.0, abs=0.05)
    assert params["hole_1_x"] == pytest.approx(11.5, abs=0.05)
    assert params["boss_1_x"] == pytest.approx(10.0, abs=0.05)


def test_blind_hole_on_one_of_two_bosses():
    """The solid boss stays solid. The drilled one carries hole_1_depth."""
    drilled = _top_cylinder(6.0, 8.0, 10.0, 9.0)
    solid = _top_cylinder(5.0, 6.0, 34.0, 9.0)
    part = (_plate().union(cq.Workplane().add(drilled)).union(cq.Workplane().add(solid))
            .cut(cq.Workplane().add(_blind_down(5.0))))
    ref = to_mesh(part)
    res = convert_mesh(ref, tol=0.01, with_report=False)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    assert q["max_deviation"] <= 0.1
    params = _params(code)
    assert params["boss_1_x"] == pytest.approx(10.0, abs=0.05)
    assert params["boss_2_d"] == pytest.approx(10.0, abs=0.05)
    assert "boss_2_hole" not in code
    assert params["hole_1_depth"] == pytest.approx(5.0, abs=0.05)
    assert "boss_2" not in code.split("hole_1_depth", 1)[-1].split("result", 1)[0]


def test_edit_depth_changes_the_solid_and_refuses_a_breakthrough(tmp_path):
    _ref, res, _expect_row = _fit("top_inside", 0.0, 0)
    code, _q = to_cadquery(res.mesh, res.regions, res.tol, verify=False)
    script = tmp_path / "plate.py"
    script.write_text(code, encoding="utf-8")
    listed = {item["name"]: item for item in list_parameters(str(script))["parameters"]}
    assert listed["hole_1_depth"]["kind"] == "depth"
    assert listed["hole_1_depth"]["unit"] == "mm"
    assert listed["hole_1_d"]["kind"] == "diameter"
    assert "free end of boss_1" in listed["hole_1_depth"]["note"]
    before = abs(run_script(code).volume)
    edit_script(str(script), {"hole_1_depth": 8}, output_path=str(tmp_path / "out.step"), in_place=True)
    text = script.read_text(encoding="utf-8")
    assert re.search(r"^hole_1_depth\s*=\s*8\.0", text, re.M)
    # three extra millimetres of an Ø4 hole
    assert before - abs(run_script(text).volume) == pytest.approx(math.pi * 2.0 ** 2 * 3.0, rel=0.02)
    raw = script.read_bytes()
    for bad in (0, -1):
        with pytest.raises(GeometryError, match="must be greater than 0"):
            edit_script(str(script), {"hole_1_depth": bad}, output_path=str(tmp_path / "no.step"))
        assert script.read_bytes() == raw
    with pytest.raises(GeometryError, match="breaks through the plate"):
        edit_script(str(script), {"hole_1_depth": 14}, output_path=str(tmp_path / "no.step"))
    assert script.read_bytes() == raw
    assert not (tmp_path / "no.step").exists()


def test_edit_bottom_depth_follows_the_free_end(tmp_path):
    _ref, res, _expect_row = _fit("bottom_inside", 0.0, 0)
    code, _q = to_cadquery(res.mesh, res.regions, res.tol, verify=False)
    script = tmp_path / "plate.py"
    script.write_text(code, encoding="utf-8")
    before = abs(run_script(code).volume)
    edit_script(str(script), {"hole_1_depth": 8}, output_path=str(tmp_path / "out.step"), in_place=True)
    text = script.read_text(encoding="utf-8")
    assert before - abs(run_script(text).volume) == pytest.approx(math.pi * 2.0 ** 2 * 3.0, rel=0.02)
    with pytest.raises(GeometryError, match="breaks through the plate"):
        edit_script(str(script), {"hole_1_depth": 14}, output_path=str(tmp_path / "no.step"))


def test_truncated_inner_cone_in_a_top_boss_is_refused():
    """A cone that does not close to a point stays refused."""
    boss = _top_cylinder(6.0, 8.0, 10.0, 9.0)
    wall = cq.Solid.makeCylinder(2.0, 4.0, cq.Vector(10.0, 9.0, 10.0), cq.Vector(0, 0, 1))
    tip = cq.Solid.makeCone(0.8, 2.0, 1.5, cq.Vector(10.0, 9.0, 8.5), cq.Vector(0, 0, 1))
    solid = (_plate().union(cq.Workplane().add(boss))
             .cut(cq.Workplane().add(wall)).cut(cq.Workplane().add(tip)))
    assert "a drill point on a blind hole is not supported yet" in _refuse(solid)


def test_hole_from_the_plate_bottom_that_stops_in_the_boss():
    """Entering from the bottom and stopping inside the boss is hole_1_depth.

    The cutter used to build the solid starts 1 mm below the plate, so the
    wall in the mesh runs from z=0 to z=9. The depth is measured from the
    bottom face.
    """
    boss = _top_cylinder(6.0, 8.0, 10.0, 9.0)
    hole = cq.Solid.makeCylinder(2.0, 10.0, cq.Vector(10.0, 9.0, -1.0), cq.Vector(0, 0, 1))
    solid = _plate().union(cq.Workplane().add(boss)).cut(cq.Workplane().add(hole))
    ref = to_mesh(solid)
    res = convert_mesh(ref, tol=0.01, with_report=False)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    assert q["max_deviation"] <= 0.1
    assert q["volume_error_pct"] <= 1.0
    params = _params(code)
    assert params["hole_1_d"] == pytest.approx(4.0, abs=0.05)
    assert params["hole_1_depth"] == pytest.approx(9.0, abs=0.05)
    assert "blind depth from the bottom face, inside boss_1" in code
    assert "extrude_0 - 1" in code


def test_exporters_share_blind_depth():
    _ref, res, expect = _fit("top_inside", 0.0, 0)
    cq, _ = to_cadquery(res.mesh, res.regions, res.tol, verify=False)
    scad, _ = to_openscad(res.mesh, res.regions, res.tol, verify=False)
    macro, _ = to_freecad(res.mesh, res.regions, res.tol, verify=False)
    assert _params(scad)["hole_1_depth"] == _params(cq)["hole_1_depth"] == _params(macro)["hole_1_depth"]
    assert _params(scad) == _params(cq) == _params(macro)
    _expect(scad, expect, 0.05)
    assert "cylinder(h=(hole_1_depth + 1), d=hole_1_d);" in scad
