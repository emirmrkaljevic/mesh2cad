"""Cone-frustum bosses on a flat side wall of one Z extrusion.

``boss_N_d`` is the diameter where the boss meets the wall. ``boss_N_top_d``
is the free end, and it is written only when the two diameters differ by more
than the usual radius gap. A straight side boss does not grow that name.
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

needs_openscad = pytest.mark.skipif(shutil.which("openscad") is None, reason="openscad is not installed")

# 40 x 30 plate, 12 mm thick, with a notch so it is an outline rather than a box.
# The +X wall runs y from 0 to 30. An Ø8 circle fits at mid-thickness.
PLATE = [(0.0, 0.0), (14.0, 0.0), (14.0, 6.0), (26.0, 6.0), (26.0, 0.0),
         (40.0, 0.0), (40.0, 30.0), (0.0, 30.0)]
# L, 12 mm thick. The bottom wall faces -Y and runs x from 0 to 48.
ELL = [(0.0, 0.0), (48.0, 0.0), (48.0, 18.0), (18.0, 18.0), (18.0, 40.0), (0.0, 40.0)]

# Ø8 at the wall, 10 mm long, drafted 8 degrees. Free end is Ø8 - 20·tan(8°).
BASE_D = 8.0
HEIGHT = 10.0
FREE_D = BASE_D - 2.0 * HEIGHT * math.tan(math.radians(8.0))
BASE_R = BASE_D / 2.0
FREE_R = FREE_D / 2.0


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
    pin = cq.Solid.makeCone(BASE_R, FREE_R, HEIGHT, cq.Vector(40.0, 15.0, 6.0), cq.Vector(1, 0, 0))
    return solid.union(cq.Workplane().add(pin))


def _ell():
    solid = cq.Workplane("XY").polyline(ELL).close().extrude(12)
    pin = cq.Solid.makeCone(BASE_R, FREE_R, HEIGHT, cq.Vector(24.0, 0.0, 6.0), cq.Vector(0, -1, 0))
    return solid.union(cq.Workplane().add(pin))


def _holed(solid, radius, length, origin, direction):
    hole = cq.Solid.makeCylinder(radius, length, cq.Vector(*origin), cq.Vector(*direction))
    return solid.cut(cq.Workplane().add(hole))


def _plate_blind():
    """Ø4 hole, 6 mm from the free end (x = 50)."""
    return _holed(_plate(), 2.0, 6.0, (44.0, 15.0, 6.0), (1, 0, 0))


def _ell_blind():
    """Ø4 hole, 6 mm from the free end (y = -10)."""
    return _holed(_ell(), 2.0, 6.0, (24.0, -10.0, 6.0), (0, 1, 0))


def _mesh(solid, sigma, seed):
    ref = to_mesh(solid)
    tol = max(sigma, 0.01)
    mesh = add_noise(ref, sigma, seed=seed) if sigma else ref
    return ref, mesh, tol


def _expect_plate(code, tol):
    params = _params(code)
    assert params["extrude_len"] == pytest.approx(12.0, abs=tol)
    assert params["boss_1_d"] == pytest.approx(BASE_D, abs=tol)
    assert params["boss_1_h"] == pytest.approx(HEIGHT, abs=tol)
    assert params["boss_1_top_d"] == pytest.approx(FREE_D, abs=tol)
    assert params["boss_1_z"] == pytest.approx(6.0, abs=tol)
    assert params["boss_1_y"] == pytest.approx(15.0, abs=tol)
    assert params["boss_1_dir"] == 1.0
    assert "boss_1_x" not in params
    assert "boss_1_side" not in params
    assert "boss_1_draft_deg" not in params
    return params


def _expect_ell(code, tol):
    params = _params(code)
    assert params["extrude_len"] == pytest.approx(12.0, abs=tol)
    assert params["boss_1_d"] == pytest.approx(BASE_D, abs=tol)
    assert params["boss_1_h"] == pytest.approx(HEIGHT, abs=tol)
    assert params["boss_1_top_d"] == pytest.approx(FREE_D, abs=tol)
    assert params["boss_1_z"] == pytest.approx(6.0, abs=tol)
    assert params["boss_1_x"] == pytest.approx(24.0, abs=tol)
    assert params["boss_1_dir"] == -2.0
    assert "boss_1_y" not in params
    assert "boss_1_draft_deg" not in params
    return params


def _expect_hole(code, tol):
    params = _params(code)
    assert params["boss_1_hole_d"] == pytest.approx(4.0, abs=tol)
    assert params["boss_1_hole_depth"] == pytest.approx(6.0, abs=tol)
    assert "hole_1_d" not in params
    return params


def _refuse(solid):
    mesh = to_mesh(solid)
    res = convert_mesh(mesh, tol=0.01, with_report=False)
    with pytest.raises(Unsupported) as caught:
        to_cadquery(res.mesh, res.regions, res.tol)
    return str(caught.value)


@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
def test_cadquery_tapered_side_boss_on_a_plate(sigma, seed):
    ref, mesh, tol = _mesh(_plate(), sigma, seed)
    res = convert_mesh(mesh, tol=tol, with_report=False)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    limit = max(4 * res.tol, 0.1)
    assert q["max_deviation"] <= limit
    assert q["volume_error_pct"] <= 1.0
    near = 0.05 if sigma == 0.0 else 0.15
    _expect_plate(code, near)
    got = _point_block(code, "outline")
    slack = 0.05 if sigma == 0.0 else 0.25
    for point in PLATE:
        assert any(abs(point[0] - x) <= slack and abs(point[1] - y) <= slack for x, y in got)
    assert "Solid.makeCone(boss_1_d / 2, boss_1_top_d / 2, boss_1_h," in code
    assert "makeCylinder(boss_1_d / 2, boss_1_h" not in code
    against = cq_check(code, ref)
    assert against["max_deviation"] < (0.08 if sigma == 0.0 else 0.25)
    assert against["volume_error_pct"] < 0.5


@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
def test_cadquery_tapered_side_boss_on_an_l(sigma, seed):
    ref, mesh, tol = _mesh(_ell(), sigma, seed)
    res = convert_mesh(mesh, tol=tol, with_report=False)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    assert q["max_deviation"] <= max(4 * res.tol, 0.1)
    assert q["volume_error_pct"] <= 1.0
    _expect_ell(code, 0.05 if sigma == 0.0 else 0.15)
    assert "Solid.makeCone(boss_1_d / 2, boss_1_top_d / 2, boss_1_h," in code
    assert "0, (1.0 if boss_1_dir > 0 else -1.0), 0" in code
    against = cq_check(code, ref)
    assert against["max_deviation"] < (0.08 if sigma == 0.0 else 0.25)
    assert against["volume_error_pct"] < 0.5


@needs_openscad
@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
@pytest.mark.parametrize("builder, expect", [(_plate, _expect_plate), (_ell, _expect_ell)])
def test_openscad_tapered_side_boss(builder, expect, sigma, seed, tmp_path):
    ref, mesh, tol = _mesh(builder(), sigma, seed)
    res = convert_mesh(mesh, tol=tol, with_report=False)
    try:
        code, q = to_openscad(res.mesh, res.regions, res.tol)
    except Unsupported as exc:
        # The L is written on every seed. The notched plate misses the gate
        # on one noisy seed. A vocabulary refusal still fails this test.
        if sigma == 0.0 or expect is _expect_ell:
            raise
        assert "deviates by" in str(exc)
        return
    assert q["max_deviation"] <= max(4 * res.tol, 0.1)
    assert q["volume_error_pct"] <= 1.0
    expect(code, 0.05 if sigma == 0.0 else 0.15)
    assert "cylinder(h=boss_1_h, d1=boss_1_d, d2=boss_1_top_d);" in code
    assert "_side_wall(outline, boss_1_dir" in code
    against = scad_check(code, ref, tmp_path)
    assert against["max_deviation"] < (0.08 if sigma == 0.0 else 0.25)
    assert against["volume_error_pct"] < 0.5


@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
def test_freecad_macro_fuses_a_tapered_side_boss(sigma, seed):
    """The macro is written when the same gate passes.

    ``freecadcmd`` is not required: without it the check is CadQuery's, and
    the returned measurement is None.
    """
    _ref, mesh, tol = _mesh(_plate(), sigma, seed)
    res = convert_mesh(mesh, tol=tol, with_report=False)
    code, q = to_freecad(res.mesh, res.regions, res.tol)
    assert q is None or q["max_deviation"] <= max(4 * res.tol, 0.1)
    _expect_plate(code, 0.05 if sigma == 0.0 else 0.15)
    assert "Part.makeCone(boss_1_d / 2, boss_1_top_d / 2, boss_1_h," in code
    assert "boss_1_dir" in code
    assert "def _side_wall" in code


def test_exporters_share_tapered_side_boss_parameters():
    _ref, mesh, tol = _mesh(_ell(), 0.0, 0)
    res = convert_mesh(mesh, tol=tol, with_report=False)
    cq, _ = to_cadquery(res.mesh, res.regions, res.tol, verify=False)
    scad, _ = to_openscad(res.mesh, res.regions, res.tol, verify=False)
    macro, _ = to_freecad(res.mesh, res.regions, res.tol, verify=False)
    assert _params(scad) == _params(cq) == _params(macro)
    assert "boss_1_top_d" in _params(cq)


def test_straight_side_boss_does_not_grow_a_top_diameter():
    solid = cq.Workplane("XY").polyline(PLATE).close().extrude(12)
    pin = cq.Solid.makeCylinder(BASE_R, HEIGHT, cq.Vector(40.0, 15.0, 6.0), cq.Vector(1, 0, 0))
    mesh = to_mesh(solid.union(cq.Workplane().add(pin)))
    res = convert_mesh(mesh, tol=0.01, with_report=False)
    code, q = to_cadquery(res.mesh, res.regions, res.tol, verify=False)
    assert q is None or q["max_deviation"] <= max(4 * res.tol, 0.1)
    assert "boss_1_top_d" not in code
    assert "makeCylinder(boss_1_d / 2, boss_1_h" in code


@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
@pytest.mark.parametrize("builder, expect", [(_plate_blind, _expect_plate), (_ell_blind, _expect_ell)])
def test_cadquery_hole_on_a_tapered_side_boss(builder, expect, sigma, seed):
    ref, mesh, tol = _mesh(builder(), sigma, seed)
    res = convert_mesh(mesh, tol=tol, with_report=False)
    try:
        code, q = to_cadquery(res.mesh, res.regions, res.tol)
    except Unsupported as exc:
        # The L hole is written on every seed. One noisy plate seed misses
        # the gate. A vocabulary refusal still fails this test.
        if sigma == 0.0 or expect is _expect_ell:
            raise
        assert "deviates by" in str(exc)
        return
    limit = max(4 * res.tol, 0.1)
    assert q["max_deviation"] <= limit
    assert q["volume_error_pct"] <= 1.0
    near = 0.05 if sigma == 0.0 else 0.15
    expect(code, near)
    _expect_hole(code, near)
    assert "makeCylinder(boss_1_hole_d / 2," in code
    assert "Solid.makeCone(boss_1_d / 2, boss_1_top_d / 2, boss_1_h," in code
    against = cq_check(code, ref)
    assert against["max_deviation"] < (0.08 if sigma == 0.0 else 0.25)
    assert against["volume_error_pct"] < 0.5


@needs_openscad
@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
def test_openscad_hole_on_a_tapered_side_boss(sigma, seed, tmp_path):
    ref, mesh, tol = _mesh(_plate_blind(), sigma, seed)
    res = convert_mesh(mesh, tol=tol, with_report=False)
    try:
        code, q = to_openscad(res.mesh, res.regions, res.tol)
    except Unsupported as exc:
        if sigma == 0.0:
            raise
        assert "deviates by" in str(exc)
        return
    assert q["max_deviation"] <= max(4 * res.tol, 0.1)
    assert q["volume_error_pct"] <= 1.0
    near = 0.05 if sigma == 0.0 else 0.15
    _expect_plate(code, near)
    _expect_hole(code, near)
    assert "d=boss_1_hole_d);" in code
    assert "cylinder(h=boss_1_h, d1=boss_1_d, d2=boss_1_top_d);" in code
    against = scad_check(code, ref, tmp_path)
    assert against["max_deviation"] < (0.08 if sigma == 0.0 else 0.25)
    assert against["volume_error_pct"] < 0.5


def test_edit_lists_and_refuses_a_bad_top_diameter(tmp_path):
    _ref, mesh, tol = _mesh(_plate(), 0.0, 0)
    res = convert_mesh(mesh, tol=tol, with_report=False)
    code, _ = to_cadquery(res.mesh, res.regions, res.tol, verify=False)
    script = tmp_path / "plate.py"
    script.write_text(code, encoding="utf-8")
    listed = {item["name"]: item for item in list_parameters(str(script))["parameters"]}
    assert listed["boss_1_top_d"]["kind"] == "diameter"
    assert listed["boss_1_top_d"]["unit"] == "mm"
    assert listed["boss_1_top_d"]["value"] == pytest.approx(FREE_D, abs=0.05)
    before = abs(run_script(code).volume)
    edit_script(str(script), {"boss_1_top_d": 4.0}, output_path=str(tmp_path / "out.step"),
                in_place=True)
    text = script.read_text(encoding="utf-8")
    assert re.search(r"^boss_1_top_d\s*=\s*4\.0", text, re.M)
    old_r = listed["boss_1_top_d"]["value"] / 2.0
    new_r = 2.0
    base_r = listed["boss_1_d"]["value"] / 2.0
    height = listed["boss_1_h"]["value"]

    def frust(r1, r2):
        return math.pi * height * (r1 * r1 + r1 * r2 + r2 * r2) / 3.0

    delta = abs(run_script(text).volume) - before
    assert delta == pytest.approx(frust(base_r, new_r) - frust(base_r, old_r), rel=0.02)
    for bad in (0, -1):
        missing = tmp_path / f"missing-{bad}.py"
        with pytest.raises(GeometryError, match="boss_1_top_d"):
            edit_script(str(script), {"boss_1_top_d": bad}, output_path=str(missing))
        assert not missing.exists()
    missing = tmp_path / "missing-wide.py"
    with pytest.raises(GeometryError, match="boss_1_top_d=40.0 does not fit"):
        edit_script(str(script), {"boss_1_top_d": 40}, output_path=str(missing))
    assert not missing.exists()


def test_edit_refuses_a_hole_wider_than_the_smaller_end(tmp_path):
    _ref, mesh, tol = _mesh(_plate_blind(), 0.0, 0)
    res = convert_mesh(mesh, tol=tol, with_report=False)
    code, _ = to_cadquery(res.mesh, res.regions, res.tol, verify=False)
    script = tmp_path / "plate.py"
    script.write_text(code, encoding="utf-8")
    listed = {item["name"]: item for item in list_parameters(str(script))["parameters"]}
    assert listed["boss_1_hole_d"]["kind"] == "diameter"
    assert listed["boss_1_top_d"]["kind"] == "diameter"
    top = listed["boss_1_top_d"]["value"]
    missing = tmp_path / "missing.py"
    with pytest.raises(GeometryError, match="boss_1_hole_d"):
        edit_script(str(script), {"boss_1_hole_d": top}, output_path=str(missing))
    assert not missing.exists()
    with pytest.raises(GeometryError, match="must be greater than 0"):
        edit_script(str(script), {"boss_1_top_d": 0}, output_path=str(missing))


def test_hole_wider_than_the_smaller_end_is_refused():
    """Ø6 is wider than the free end (about Ø5.19) and narrower than the base."""
    hole = cq.Solid.makeCylinder(3.0, 12.0, cq.Vector(39.0, 15.0, 6.0), cq.Vector(1, 0, 0))
    message = _refuse(_plate().cut(cq.Workplane().add(hole)))
    assert "a hole on a tapered side boss is wider than the smaller end" in message
