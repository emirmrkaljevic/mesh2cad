"""Straight round bosses on a flat side wall of one Z extrusion."""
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

needs_openscad = pytest.mark.skipif(shutil.which("openscad") is None, reason="openscad is not installed")

# 40 x 30 plate, 12 mm thick, with a notch so it is an outline rather than a box.
# The +X wall runs y from 0 to 30. An Ø8 circle fits at mid-thickness.
PLATE = [(0.0, 0.0), (14.0, 0.0), (14.0, 6.0), (26.0, 6.0), (26.0, 0.0),
         (40.0, 0.0), (40.0, 30.0), (0.0, 30.0)]
# L, 12 mm thick. The bottom wall faces -Y and runs x from 0 to 48.
ELL = [(0.0, 0.0), (48.0, 0.0), (48.0, 18.0), (18.0, 18.0), (18.0, 40.0), (0.0, 40.0)]


def _params(code):
    return {k: float(v) for k, v in re.findall(r"^(\w+)\s*=\s*([-\d.]+)", code, re.M)}


def _point_block(code, name):
    matched = re.search(rf"{name}\s*=\s*\[", code)
    assert matched, name
    depth = 1
    end = matched.end()
    while end < len(code) and depth:
        depth += (code[end] == "[") - (code[end] == "]")
        end += 1
    nums = [float(x) for x in re.findall(r"[-+]?\d+(?:\.\d+)?", code[matched.end():end - 1])]
    return list(zip(nums[0::2], nums[1::2]))


def _plate():
    solid = cq.Workplane("XY").polyline(PLATE).close().extrude(12)
    pin = cq.Solid.makeCylinder(4.0, 10.0, cq.Vector(40.0, 15.0, 6.0), cq.Vector(1, 0, 0))
    return solid.union(cq.Workplane().add(pin))


def _ell():
    solid = cq.Workplane("XY").polyline(ELL).close().extrude(12)
    pin = cq.Solid.makeCylinder(4.0, 10.0, cq.Vector(24.0, 0.0, 6.0), cq.Vector(0, -1, 0))
    return solid.union(cq.Workplane().add(pin))


def _mesh(solid, sigma, seed):
    ref = to_mesh(solid)
    tol = max(sigma, 0.01)
    mesh = add_noise(ref, sigma, seed=seed) if sigma else ref
    return ref, mesh, tol


def _expect_plate(code, tol):
    params = _params(code)
    assert params["extrude_len"] == pytest.approx(12.0, abs=tol)
    assert params["boss_1_d"] == pytest.approx(8.0, abs=tol)
    assert params["boss_1_h"] == pytest.approx(10.0, abs=tol)
    assert params["boss_1_z"] == pytest.approx(6.0, abs=tol)
    assert params["boss_1_y"] == pytest.approx(15.0, abs=tol)
    assert params["boss_1_dir"] == 1.0
    assert "boss_1_x" not in params
    assert "boss_1_side" not in params
    return params


def _expect_ell(code, tol):
    params = _params(code)
    assert params["extrude_len"] == pytest.approx(12.0, abs=tol)
    assert params["boss_1_d"] == pytest.approx(8.0, abs=tol)
    assert params["boss_1_h"] == pytest.approx(10.0, abs=tol)
    assert params["boss_1_z"] == pytest.approx(6.0, abs=tol)
    assert params["boss_1_x"] == pytest.approx(24.0, abs=tol)
    assert params["boss_1_dir"] == -2.0
    assert "boss_1_y" not in params
    return params


def _refuse(solid):
    mesh = to_mesh(solid)
    res = convert_mesh(mesh, tol=0.01, with_report=False)
    with pytest.raises(Unsupported) as caught:
        to_cadquery(res.mesh, res.regions, res.tol)
    return str(caught.value)


@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
def test_cadquery_side_boss_on_a_plate(sigma, seed):
    ref, mesh, tol = _mesh(_plate(), sigma, seed)
    res = convert_mesh(mesh, tol=tol, with_report=False)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    limit = max(4 * res.tol, 0.1)
    assert q["max_deviation"] <= limit
    assert q["volume_error_pct"] <= 1.0
    _expect_plate(code, 0.05 if sigma == 0.0 else 0.15)
    got = _point_block(code, "outline")
    slack = 0.05 if sigma == 0.0 else 0.25
    for point in PLATE:
        assert any(abs(point[0] - x) <= slack and abs(point[1] - y) <= slack for x, y in got)
    assert "makeCylinder(boss_1_d / 2, boss_1_h" in code
    assert "boss_1_dir" in code
    against = cq_check(code, ref)
    assert against["max_deviation"] < (0.05 if sigma == 0.0 else 0.25)
    assert against["volume_error_pct"] < 0.5


@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
def test_cadquery_side_boss_on_an_l(sigma, seed):
    ref, mesh, tol = _mesh(_ell(), sigma, seed)
    res = convert_mesh(mesh, tol=tol, with_report=False)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    assert q["max_deviation"] <= max(4 * res.tol, 0.1)
    assert q["volume_error_pct"] <= 1.0
    _expect_ell(code, 0.05 if sigma == 0.0 else 0.15)
    assert "0, (1.0 if boss_1_dir > 0 else -1.0), 0" in code
    against = cq_check(code, ref)
    assert against["max_deviation"] < (0.05 if sigma == 0.0 else 0.25)
    assert against["volume_error_pct"] < 0.5


@needs_openscad
@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
@pytest.mark.parametrize("builder, expect", [(_plate, _expect_plate), (_ell, _expect_ell)])
def test_openscad_side_boss(builder, expect, sigma, seed, tmp_path):
    ref, mesh, tol = _mesh(builder(), sigma, seed)
    res = convert_mesh(mesh, tol=tol, with_report=False)
    code, q = to_openscad(res.mesh, res.regions, res.tol)
    assert q["max_deviation"] <= max(4 * res.tol, 0.1)
    assert q["volume_error_pct"] <= 1.0
    expect(code, 0.05 if sigma == 0.0 else 0.15)
    assert "cylinder(h=boss_1_h, d=boss_1_d);" in code
    assert "_side_wall(outline, boss_1_dir" in code
    against = scad_check(code, ref, tmp_path)
    assert against["max_deviation"] < (0.05 if sigma == 0.0 else 0.25)
    assert against["volume_error_pct"] < 0.5


@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
def test_freecad_macro_fuses_a_side_boss(sigma, seed):
    """The macro is written when the same gate passes.

    ``freecadcmd`` is not required: without it the check is CadQuery's, and
    the returned measurement is None.
    """
    _ref, mesh, tol = _mesh(_plate(), sigma, seed)
    res = convert_mesh(mesh, tol=tol, with_report=False)
    code, q = to_freecad(res.mesh, res.regions, res.tol)
    assert q is None or q["max_deviation"] <= max(4 * res.tol, 0.1)
    _expect_plate(code, 0.05 if sigma == 0.0 else 0.15)
    assert "Part.makeCylinder(boss_1_d / 2, boss_1_h," in code
    assert "boss_1_dir" in code
    assert "def _side_wall" in code


def test_exporters_share_side_boss_parameters():
    _ref, mesh, tol = _mesh(_ell(), 0.0, 0)
    res = convert_mesh(mesh, tol=tol, with_report=False)
    cq, _ = to_cadquery(res.mesh, res.regions, res.tol, verify=False)
    scad, _ = to_openscad(res.mesh, res.regions, res.tol, verify=False)
    macro, _ = to_freecad(res.mesh, res.regions, res.tol, verify=False)
    assert _params(scad) == _params(cq) == _params(macro)


def test_two_side_bosses_on_an_l():
    solid = cq.Workplane("XY").polyline(ELL).close().extrude(12)
    left = cq.Solid.makeCylinder(4.0, 10.0, cq.Vector(24.0, 0.0, 6.0), cq.Vector(0, -1, 0))
    right = cq.Solid.makeCylinder(3.0, 8.0, cq.Vector(48.0, 9.0, 6.0), cq.Vector(1, 0, 0))
    mesh = to_mesh(solid.union(cq.Workplane().add(left)).union(cq.Workplane().add(right)))
    res = convert_mesh(mesh, tol=0.01, with_report=False)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    assert q["max_deviation"] <= max(4 * res.tol, 0.1)
    params = _params(code)
    assert params["boss_1_dir"] == -2.0
    assert params["boss_1_d"] == pytest.approx(8.0, abs=0.05)
    assert params["boss_2_dir"] == 1.0
    assert params["boss_2_d"] == pytest.approx(6.0, abs=0.05)
    assert params["boss_2_y"] == pytest.approx(9.0, abs=0.05)


def test_rectangular_plate_with_a_side_boss_stays_a_box():
    """The box vocabulary already writes this. It does not become an outline."""
    box = cq.Workplane("XY").box(40, 30, 12)
    pin = cq.Solid.makeCylinder(4.0, 10.0, cq.Vector(20.0, 0.0, 0.0), cq.Vector(1, 0, 0))
    mesh = to_mesh(box.union(cq.Workplane().add(pin)))
    res = convert_mesh(mesh, tol=0.01, with_report=False)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    assert q["max_deviation"] <= max(4 * res.tol, 0.1)
    params = _params(code)
    assert params["base_x"] == pytest.approx(40.0, abs=0.05)
    assert "extrude_len" not in params
    assert "boss_1_dir" not in params
    assert params["boss_1_d"] == pytest.approx(8.0, abs=0.05)


def test_edit_lists_and_checks_a_side_boss(tmp_path):
    _ref, mesh, tol = _mesh(_plate(), 0.0, 0)
    res = convert_mesh(mesh, tol=tol, with_report=False)
    code, _ = to_cadquery(res.mesh, res.regions, res.tol, verify=False)
    script = tmp_path / "plate.py"
    script.write_text(code, encoding="utf-8")
    listed = {item["name"]: item for item in list_parameters(str(script))["parameters"]}
    assert listed["boss_1_d"]["kind"] == "diameter"
    assert listed["boss_1_h"]["kind"] == "length"
    assert listed["boss_1_z"]["kind"] == "position"
    assert listed["boss_1_y"]["kind"] == "position"
    assert listed["boss_1_dir"]["kind"] == "direction"
    assert listed["boss_1_dir"]["unit"] is None
    before = abs(run_script(code).volume)
    edit_script(str(script), {"boss_1_h": 14}, output_path=str(tmp_path / "out.step"), in_place=True)
    text = script.read_text(encoding="utf-8")
    assert re.search(r"^boss_1_h\s*=\s*14\.0", text, re.M)
    assert abs(run_script(text).volume) - before == pytest.approx(math.pi * 4.0 ** 2 * 4.0, rel=0.01)
    edit_script(str(script), {"boss_1_dir": -1}, in_place=True)
    flipped = abs(run_script(script.read_text(encoding="utf-8")).volume)
    # same cylinder, on the opposite wall
    assert flipped - before == pytest.approx(math.pi * 4.0 ** 2 * 4.0, rel=0.01)
    with pytest.raises(GeometryError, match="must be greater than 0"):
        edit_script(str(script), {"boss_1_h": 0})
    with pytest.raises(GeometryError, match="boss_1_d=-1.0 must be greater than 0"):
        edit_script(str(script), {"boss_1_d": -1})
    with pytest.raises(GeometryError, match="must be -2"):
        edit_script(str(script), {"boss_1_dir": 0})
    with pytest.raises(GeometryError, match="must be -2"):
        edit_script(str(script), {"boss_1_dir": 3})
    with pytest.raises(GeometryError, match="points along Y"):
        edit_script(str(script), {"boss_1_dir": -2})
    with pytest.raises(GeometryError, match="boss_1_y=-1.0 does not fit"):
        edit_script(str(script), {"boss_1_y": -1})
    with pytest.raises(GeometryError, match="boss_1_z=1.0 does not fit"):
        edit_script(str(script), {"boss_1_z": 1})


def _holed(solid, radius, length, origin, direction):
    hole = cq.Solid.makeCylinder(radius, length, cq.Vector(*origin), cq.Vector(*direction))
    return solid.cut(cq.Workplane().add(hole))


def _plate_blind(depth=6.0):
    """Ø4 hole, ``depth`` mm from the boss end face (x = 50)."""
    return _holed(_plate(), 2.0, depth, (50.0 - depth, 15.0, 6.0), (1, 0, 0))


def _plate_through():
    """Ø4 hole through the boss and out the far side of the plate."""
    return _holed(_plate(), 2.0, 52.0, (-1.0, 15.0, 6.0), (1, 0, 0))


def _ell_blind(depth=6.0):
    """Ø4 hole, ``depth`` mm from the boss end face (y = -10)."""
    return _holed(_ell(), 2.0, depth, (24.0, -10.0, 6.0), (0, 1, 0))


def _ell_through():
    """Ø4 hole through the boss and out the far side of the foot."""
    return _holed(_ell(), 2.0, 30.0, (24.0, -11.0, 6.0), (0, 1, 0))


_HOLES = {
    ("plate", "blind"): (_plate_blind, _expect_plate, 6.0),
    ("plate", "through"): (_plate_through, _expect_plate, None),
    ("ell", "blind"): (_ell_blind, _expect_ell, 6.0),
    ("ell", "through"): (_ell_through, _expect_ell, None),
}


def _expect_hole(code, tol, depth):
    params = _params(code)
    assert params["boss_1_hole_d"] == pytest.approx(4.0, abs=tol)
    if depth is None:
        assert "boss_1_hole_depth" not in params
    else:
        assert params["boss_1_hole_depth"] == pytest.approx(depth, abs=tol)
    assert "hole_1_d" not in params
    return params


@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
@pytest.mark.parametrize("shape, kind", [("plate", "blind"), ("plate", "through"),
                                          ("ell", "blind"), ("ell", "through")])
def test_cadquery_side_boss_hole(shape, kind, sigma, seed):
    builder, expect, depth = _HOLES[(shape, kind)]
    ref, mesh, tol = _mesh(builder(), sigma, seed)
    res = convert_mesh(mesh, tol=tol, with_report=False)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    limit = max(4 * res.tol, 0.1)
    assert q["max_deviation"] <= limit
    assert q["volume_error_pct"] <= 1.0
    slack = 0.05 if sigma == 0.0 else 0.15
    expect(code, slack)
    _expect_hole(code, slack, depth)
    assert "makeCylinder(boss_1_hole_d / 2," in code
    if depth is None:
        assert "_side_far(outline, boss_1_dir" in code
        assert "boss_1_hole_depth" not in code
    else:
        assert "boss_1_hole_depth" in code
    against = cq_check(code, ref)
    assert against["max_deviation"] < (0.05 if sigma == 0.0 else 0.25)
    assert against["volume_error_pct"] < 0.5


def _export(fn, res):
    """The script when the gate passes, or None when the fit is refused."""
    try:
        return fn(res.mesh, res.regions, res.tol)
    except Unsupported:
        return None


@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
def test_cadquery_blind_hole_continues_into_the_wall(sigma, seed):
    """Depth is measured from the end face, so it may pass the boss and stop in the wall.

    At 0.05 mm one seed is not this vocabulary. Which tessellation crosses that
    line is the fitter's, so a refusal is kept and a written script is checked.
    """
    ref, mesh, tol = _mesh(_plate_blind(14.0), sigma, seed)
    res = convert_mesh(mesh, tol=tol, with_report=False)
    got = _export(to_cadquery, res)
    if sigma == 0.0:
        assert got is not None
    if got is None:
        return
    code, q = got
    assert q["max_deviation"] <= max(4 * res.tol, 0.1)
    assert q["volume_error_pct"] <= 1.0
    slack = 0.05 if sigma == 0.0 else 0.15
    _expect_plate(code, slack)
    _expect_hole(code, slack, 14.0)
    against = cq_check(code, ref)
    assert against["max_deviation"] < (0.05 if sigma == 0.0 else 0.25)
    assert against["volume_error_pct"] < 0.5


@needs_openscad
@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
@pytest.mark.parametrize("shape, kind", [("plate", "blind"), ("plate", "through"),
                                          ("ell", "blind"), ("ell", "through")])
def test_openscad_side_boss_hole(shape, kind, sigma, seed, tmp_path):
    builder, expect, depth = _HOLES[(shape, kind)]
    ref, mesh, tol = _mesh(builder(), sigma, seed)
    res = convert_mesh(mesh, tol=tol, with_report=False)
    code, q = to_openscad(res.mesh, res.regions, res.tol)
    assert q["max_deviation"] <= max(4 * res.tol, 0.1)
    assert q["volume_error_pct"] <= 1.0
    slack = 0.05 if sigma == 0.0 else 0.15
    expect(code, slack)
    _expect_hole(code, slack, depth)
    assert "d=boss_1_hole_d);" in code
    if depth is None:
        assert "_side_far(outline, boss_1_dir" in code
    against = scad_check(code, ref, tmp_path)
    assert against["max_deviation"] < (0.05 if sigma == 0.0 else 0.25)
    assert against["volume_error_pct"] < 0.5


@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
@pytest.mark.parametrize("shape, kind", [("plate", "blind"), ("ell", "through")])
def test_freecad_macro_cuts_a_side_boss_hole(shape, kind, sigma, seed):
    """The macro is written when the same gate passes.

    ``freecadcmd`` is not required: without it the check is CadQuery's, and
    the returned measurement is None.
    """
    builder, expect, depth = _HOLES[(shape, kind)]
    _ref, mesh, tol = _mesh(builder(), sigma, seed)
    res = convert_mesh(mesh, tol=tol, with_report=False)
    code, q = to_freecad(res.mesh, res.regions, res.tol)
    assert q is None or q["max_deviation"] <= max(4 * res.tol, 0.1)
    slack = 0.05 if sigma == 0.0 else 0.15
    expect(code, slack)
    _expect_hole(code, slack, depth)
    assert "Part.makeCylinder(boss_1_hole_d / 2," in code
    if depth is None:
        assert "def _side_far" in code


def test_exporters_share_side_boss_hole_parameters():
    _ref, mesh, tol = _mesh(_plate_blind(), 0.0, 0)
    res = convert_mesh(mesh, tol=tol, with_report=False)
    cq, _ = to_cadquery(res.mesh, res.regions, res.tol, verify=False)
    scad, _ = to_openscad(res.mesh, res.regions, res.tol, verify=False)
    macro, _ = to_freecad(res.mesh, res.regions, res.tol, verify=False)
    assert _params(scad) == _params(cq) == _params(macro)
    assert _params(cq)["boss_1_hole_depth"] == pytest.approx(6.0, abs=0.05)


def test_edit_lists_and_checks_a_side_boss_hole(tmp_path):
    _ref, mesh, tol = _mesh(_plate_blind(), 0.0, 0)
    res = convert_mesh(mesh, tol=tol, with_report=False)
    code, _ = to_cadquery(res.mesh, res.regions, res.tol, verify=False)
    script = tmp_path / "plate.py"
    script.write_text(code, encoding="utf-8")
    listed = {item["name"]: item for item in list_parameters(str(script))["parameters"]}
    assert listed["boss_1_hole_d"]["kind"] == "diameter"
    assert listed["boss_1_hole_d"]["unit"] == "mm"
    assert listed["boss_1_hole_depth"]["kind"] == "depth"
    assert listed["boss_1_hole_depth"]["unit"] == "mm"
    before = abs(run_script(code).volume)
    edit_script(str(script), {"boss_1_hole_depth": 9}, output_path=str(tmp_path / "out.step"),
                in_place=True)
    text = script.read_text(encoding="utf-8")
    assert re.search(r"^boss_1_hole_depth\s*=\s*9\.0", text, re.M)
    # three more millimetres of a Ø4 hole
    assert before - abs(run_script(text).volume) == pytest.approx(math.pi * 2.0 ** 2 * 3.0, rel=0.01)
    with pytest.raises(GeometryError, match="boss_1_hole_d=8.0 must be smaller than boss_1_d"):
        edit_script(str(script), {"boss_1_hole_d": 8})
    with pytest.raises(GeometryError, match="boss_1_hole_d=0.0 must be greater than 0"):
        edit_script(str(script), {"boss_1_hole_d": 0})
    with pytest.raises(GeometryError, match="boss_1_hole_depth=-1.0 must be greater than 0"):
        edit_script(str(script), {"boss_1_hole_depth": -1})
    with pytest.raises(GeometryError, match="boss_1_hole_depth=60.0 breaks through the far wall"):
        edit_script(str(script), {"boss_1_hole_depth": 60})


def test_hole_on_a_side_boss_that_is_not_coaxial_is_refused():
    """The hole cuts the boss, but its axis is parallel and offset."""
    plate = _plate()
    hole = cq.Solid.makeCylinder(1.5, 52.0, cq.Vector(-1.0, 16.5, 6.0), cq.Vector(1, 0, 0))
    message = _refuse(plate.cut(cq.Workplane().add(hole)))
    assert "a hole on a side boss is not coaxial" in message


def test_boss_on_a_slanted_wall_is_refused():
    """A wall that is not perpendicular to X or Y stays refused."""
    tri = cq.Workplane("XY").polyline([(0, 0), (40, 0), (0, 30)]).close().extrude(12)
    # outward normal of the hypotenuse, for a counter-clockwise triangle
    boss = cq.Solid.makeCylinder(3.0, 8.0, cq.Vector(20.0, 15.0, 6.0), cq.Vector(0.6, 0.8, 0))
    message = _refuse(tri.union(cq.Workplane().add(boss)))
    assert "aligned" in message.lower()


def test_side_boss_on_a_filleted_outline():
    plate = (cq.Workplane("XY").polyline(PLATE).close().extrude(12).edges("|Z").fillet(2))
    pin = cq.Solid.makeCylinder(4.0, 10.0, cq.Vector(40.0, 15.0, 6.0), cq.Vector(1, 0, 0))
    mesh = to_mesh(plate.union(cq.Workplane().add(pin)))
    res = convert_mesh(mesh, tol=0.01, with_report=False)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    assert q["max_deviation"] <= max(4 * res.tol, 0.1)
    params = _params(code)
    assert params["outline_fillet_r"] == pytest.approx(2.0, abs=0.05)
    assert params["boss_1_dir"] == 1.0
    assert params["boss_1_d"] == pytest.approx(8.0, abs=0.05)
