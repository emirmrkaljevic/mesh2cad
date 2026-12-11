"""A straight round boss on a flat side wall of a combined extrusion.

The names are the ones a side boss on one Z extrusion already uses:
``boss_N_d``, ``boss_N_h``, ``boss_N_z``, ``boss_N_dir``, and ``boss_N_y`` or
``boss_N_x``. A coaxial through-hole is ``boss_N_hole_d``. A circle that leaves
the wall, and a size that is not positive, stay refused.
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
from mesh2cad.freecad_code import freecad_bin, to_freecad  # noqa: E402
from mesh2cad.io import add_noise  # noqa: E402
from mesh2cad.openscad_code import check as scad_check  # noqa: E402
from mesh2cad.openscad_code import to_openscad  # noqa: E402
from mesh2cad.parametric import Unsupported  # noqa: E402
from mesh2cad.params import GeometryError, edit_script, list_parameters  # noqa: E402
from parts import orthogonal_intersection, to_mesh  # noqa: E402

needs_openscad = pytest.mark.skipif(shutil.which("openscad") is None, reason="openscad is not installed")
needs_freecad = pytest.mark.skipif(freecad_bin() is None, reason="freecadcmd is not installed")

# L plate, 6 mm, with a 4 mm step on the upright. The boss stands on the
# step's +Y wall, so the fit is the partial-depth union.
L_OUTLINE = [(0.0, 0.0), (48.0, 0.0), (48.0, 18.0), (18.0, 18.0), (18.0, 40.0), (0.0, 40.0)]
STEP = [(2.0, 24.0), (14.0, 24.0), (14.0, 36.0), (2.0, 36.0)]
STEP_BOSS = (8.0, 36.0, 8.0)


def _params(code):
    return {k: float(v) for k, v in re.findall(r"^(\w+)\s*=\s*([-\d.]+)", code, re.M)}


def _l():
    return cq.Workplane("XY").polyline(L_OUTLINE).close().extrude(6)


def _union(hole=False):
    """The stepped L with an Ø3 boss, 5 mm tall, on the step's +Y wall."""
    step = cq.Workplane("XY").polyline(STEP).close().extrude(4).translate((0, 0, 6))
    boss = cq.Solid.makeCylinder(1.5, 5.0, cq.Vector(*STEP_BOSS), cq.Vector(0, 1, 0))
    solid = _l().union(step).union(cq.Workplane().add(boss))
    if hole:
        drill = cq.Solid.makeCylinder(1.0, 22.0, cq.Vector(8.0, 22.0, 8.0), cq.Vector(0, 1, 0))
        solid = solid.cut(cq.Workplane().add(drill))
    return solid


def _intersection():
    """The orthogonal intersection with an Ø6 boss, 6 mm tall, on the y=0 wall."""
    boss = cq.Solid.makeCylinder(3.0, 6.0, cq.Vector(20.0, 0.0, 6.0), cq.Vector(0, -1, 0))
    return orthogonal_intersection().union(cq.Workplane().add(boss))


def _intersection_hole():
    """Z ∩ X, no other hole, with the same Ø6 boss and an Ø3 hole through it."""
    z_outline = [(0, 0), (40, 0), (40, 16), (28, 28), (0, 28)]
    z_solid = cq.Workplane("XY").polyline(z_outline).close().extrude(12)
    yz = [(0, -2), (28, -2), (28, 6), (18, 6), (18, 20), (0, 20)]
    x_solid = (cq.Workplane(cq.Plane(origin=cq.Vector(-4, 0, 0),
                                      xDir=cq.Vector(0, 1, 0),
                                      normal=cq.Vector(1, 0, 0)))
               .polyline(yz).close().extrude(48))
    boss = cq.Solid.makeCylinder(3.0, 6.0, cq.Vector(20.0, 0.0, 6.0), cq.Vector(0, -1, 0))
    drill = cq.Solid.makeCylinder(1.5, 40.0, cq.Vector(20.0, -6.0, 6.0), cq.Vector(0, 1, 0))
    return z_solid.intersect(x_solid).union(cq.Workplane().add(boss)).cut(cq.Workplane().add(drill))


def _fit(solid, sigma, seed):
    ref = to_mesh(solid)
    tol = max(sigma, 0.01)
    mesh = add_noise(ref, sigma, seed=seed) if sigma else ref
    res = convert_mesh(mesh, tol=tol, with_report=False)
    return ref, res


def _expect_union(code, tol):
    params = _params(code)
    assert params["boss_1_d"] == pytest.approx(3.0, abs=tol)
    assert params["boss_1_h"] == pytest.approx(5.0, abs=tol)
    assert params["boss_1_x"] == pytest.approx(8.0, abs=tol)
    assert params["boss_1_z"] == pytest.approx(8.0, abs=tol)
    assert params["boss_1_dir"] == 2.0
    assert "boss_1_y" not in params
    assert "boss_1_side" not in params
    assert "length outward from the +Y wall" in code
    assert "_side_wall(outline_z2, boss_1_dir, boss_1_x, boss_1_d / 2)" in code
    return params


def _expect_intersection(code, tol):
    params = _params(code)
    assert params["boss_1_d"] == pytest.approx(6.0, abs=tol)
    assert params["boss_1_h"] == pytest.approx(6.0, abs=tol)
    assert params["boss_1_x"] == pytest.approx(20.0, abs=tol)
    assert params["boss_1_z"] == pytest.approx(6.0, abs=tol)
    assert params["boss_1_dir"] == -2.0
    assert "boss_1_y" not in params
    assert params["hole_1_d"] == pytest.approx(6.0, abs=tol)
    assert "length outward from the -Y wall" in code
    assert "_side_wall(outline_z, boss_1_dir, boss_1_x, boss_1_d / 2)" in code
    return params


def _refuse(solid):
    mesh = to_mesh(solid)
    res = convert_mesh(mesh, tol=0.01, with_report=False)
    with pytest.raises(Unsupported) as caught:
        to_cadquery(res.mesh, res.regions, res.tol)
    return str(caught.value)


@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
def test_cadquery_boss_on_a_partial_union(seed):
    ref, res = _fit(_union(), 0.0, seed)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    limit = max(4 * res.tol, 0.1)
    assert q["max_deviation"] <= limit
    assert q["volume_error_pct"] <= 1.0
    _expect_union(code, 0.05)
    assert "makeCylinder(boss_1_d / 2, boss_1_h" in code
    against = cq_check(code, ref)
    assert against["max_deviation"] <= limit


@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
def test_cadquery_noisy_union_boss_is_refused(seed):
    """0.05 mm noise puts every seed over the gate. The message names the miss."""
    _ref, res = _fit(_union(), 0.05, seed)
    with pytest.raises(Unsupported) as caught:
        to_cadquery(res.mesh, res.regions, res.tol)
    assert "combined extrusion deviates by" in str(caught.value)
    assert "limit 0.200" in str(caught.value)


@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
def test_cadquery_boss_on_an_intersection(sigma, seed):
    ref, res = _fit(_intersection(), sigma, seed)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    limit = max(4 * res.tol, 0.1)
    assert q["max_deviation"] <= limit
    assert q["volume_error_pct"] <= 1.0
    _expect_intersection(code, 0.05 if sigma == 0.0 else 0.2)
    against = cq_check(code, ref)
    assert against["max_deviation"] <= limit


@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
def test_cadquery_through_hole_on_the_union(seed):
    ref, res = _fit(_union(hole=True), 0.0, seed)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    limit = max(4 * res.tol, 0.1)
    assert q["max_deviation"] <= limit
    assert q["volume_error_pct"] <= 1.0
    params = _expect_union(code, 0.05)
    assert params["boss_1_hole_d"] == pytest.approx(2.0, abs=0.05)
    assert "boss_1_hole_d" in code
    assert "_side_far(outline_z2, boss_1_dir, boss_1_x)" in code
    against = cq_check(code, ref)
    assert against["max_deviation"] <= limit


@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
def test_cadquery_noisy_union_hole_is_refused(seed):
    _ref, res = _fit(_union(hole=True), 0.05, seed)
    with pytest.raises(Unsupported) as caught:
        to_cadquery(res.mesh, res.regions, res.tol)
    assert "combined extrusion deviates by" in str(caught.value)
    assert "limit 0.200" in str(caught.value)


@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
def test_cadquery_through_hole_on_an_intersection(seed):
    ref, res = _fit(_intersection_hole(), 0.0, seed)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    limit = max(4 * res.tol, 0.1)
    assert q["max_deviation"] <= limit
    assert q["volume_error_pct"] <= 1.0
    params = _params(code)
    assert params["boss_1_d"] == pytest.approx(6.0, abs=0.05)
    assert params["boss_1_h"] == pytest.approx(6.0, abs=0.05)
    assert params["boss_1_dir"] == -2.0
    assert params["boss_1_hole_d"] == pytest.approx(3.0, abs=0.05)
    assert "_side_far(outline_z, boss_1_dir, boss_1_x)" in code
    against = cq_check(code, ref)
    assert against["max_deviation"] <= limit


@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
def test_cadquery_noisy_intersection_hole_is_refused(seed):
    _ref, res = _fit(_intersection_hole(), 0.05, seed)
    with pytest.raises(Unsupported) as caught:
        to_cadquery(res.mesh, res.regions, res.tol)
    text = str(caught.value)
    if seed == 2:
        assert "a rounded edge is not part of an editable outline" in text
    else:
        assert "a boss circle does not lie inside the side wall" in text


@needs_openscad
@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
def test_openscad_boss_on_a_partial_union(seed, tmp_path):
    ref, res = _fit(_union(), 0.0, seed)
    code, q = to_openscad(res.mesh, res.regions, res.tol)
    limit = max(4 * res.tol, 0.1)
    assert q["max_deviation"] <= limit
    assert q["volume_error_pct"] <= 1.0
    _expect_union(code, 0.05)
    assert "cylinder(h=boss_1_h, d=boss_1_d);" in code
    against = scad_check(code, ref, tmp_path)
    assert against["max_deviation"] <= limit


@needs_openscad
@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
def test_openscad_noisy_union_boss_is_refused(seed):
    _ref, res = _fit(_union(), 0.05, seed)
    with pytest.raises(Unsupported) as caught:
        to_openscad(res.mesh, res.regions, res.tol)
    assert "combined extrusion deviates by" in str(caught.value)
    assert "limit 0.200" in str(caught.value)


@needs_openscad
@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
def test_openscad_boss_on_an_intersection(sigma, seed, tmp_path):
    ref, res = _fit(_intersection(), sigma, seed)
    code, q = to_openscad(res.mesh, res.regions, res.tol)
    limit = max(4 * res.tol, 0.1)
    assert q["max_deviation"] <= limit
    _expect_intersection(code, 0.05 if sigma == 0.0 else 0.2)
    against = scad_check(code, ref, tmp_path)
    assert against["max_deviation"] <= limit


@needs_openscad
@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
def test_openscad_through_hole_on_the_union(seed, tmp_path):
    ref, res = _fit(_union(hole=True), 0.0, seed)
    code, q = to_openscad(res.mesh, res.regions, res.tol)
    limit = max(4 * res.tol, 0.1)
    assert q["max_deviation"] <= limit
    params = _expect_union(code, 0.05)
    assert params["boss_1_hole_d"] == pytest.approx(2.0, abs=0.05)
    assert "d=boss_1_hole_d" in code
    against = scad_check(code, ref, tmp_path)
    assert against["max_deviation"] <= limit


@needs_openscad
@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
def test_openscad_noisy_union_hole_is_refused(seed):
    _ref, res = _fit(_union(hole=True), 0.05, seed)
    with pytest.raises(Unsupported) as caught:
        to_openscad(res.mesh, res.regions, res.tol)
    assert "combined extrusion deviates by" in str(caught.value)
    assert "limit 0.200" in str(caught.value)


@needs_openscad
@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
def test_openscad_through_hole_on_an_intersection(seed, tmp_path):
    ref, res = _fit(_intersection_hole(), 0.0, seed)
    code, q = to_openscad(res.mesh, res.regions, res.tol)
    limit = max(4 * res.tol, 0.1)
    assert q["max_deviation"] <= limit
    params = _params(code)
    assert params["boss_1_hole_d"] == pytest.approx(3.0, abs=0.05)
    assert params["boss_1_dir"] == -2.0
    against = scad_check(code, ref, tmp_path)
    assert against["max_deviation"] <= limit


@needs_openscad
@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
def test_openscad_noisy_intersection_hole_is_refused(seed):
    _ref, res = _fit(_intersection_hole(), 0.05, seed)
    with pytest.raises(Unsupported) as caught:
        to_openscad(res.mesh, res.regions, res.tol)
    text = str(caught.value)
    if seed == 2:
        assert "a rounded edge is not part of an editable outline" in text
    else:
        assert "a boss circle does not lie inside the side wall" in text


def test_freecad_macro_uses_the_side_boss_names():
    """The macro text is checked even when freecadcmd is absent."""
    _ref, res = _fit(_union(), 0.0, 0)
    code, q = to_freecad(res.mesh, res.regions, res.tol)
    if freecad_bin() is None:
        assert q is None
    else:
        assert q["max_deviation"] <= 0.1
    assert "boss_1_d" in code and "boss_1_h" in code and "boss_1_dir" in code
    assert "Part.makeCylinder(boss_1_d / 2, boss_1_h," in code
    assert "_side_wall(outline_z2, boss_1_dir, boss_1_x, boss_1_d / 2)" in code
    assert "length outward from the +Y wall" in code


def test_a_circle_that_leaves_the_step_wall_is_refused():
    """The circle hangs off the step. The message names the side wall."""
    step = cq.Workplane("XY").polyline(STEP).close().extrude(4).translate((0, 0, 6))
    boss = cq.Solid.makeCylinder(1.5, 5.0, cq.Vector(2.0, 36.0, 8.0), cq.Vector(0, 1, 0))
    message = _refuse(_l().union(step).union(cq.Workplane().add(boss)))
    assert "a boss circle does not lie inside the side wall" in message


def test_edit_union_boss_height_and_refuse_a_circle_that_leaves(tmp_path):
    _ref, res = _fit(_union(), 0.0, 0)
    code, _q = to_cadquery(res.mesh, res.regions, res.tol)
    script = tmp_path / "plate.py"
    script.write_text(code, encoding="utf-8")
    listed = {item["name"]: item for item in list_parameters(str(script))["parameters"]}
    assert listed["boss_1_d"]["kind"] == "diameter"
    assert listed["boss_1_d"]["unit"] == "mm"
    assert listed["boss_1_h"]["kind"] == "length"
    assert listed["boss_1_z"]["kind"] == "position"
    assert listed["boss_1_x"]["kind"] == "position"
    assert listed["boss_1_dir"]["kind"] == "direction"
    assert listed["boss_1_dir"]["unit"] is None
    v0 = abs(run_script(code).volume)
    taller = edit_script(
        str(script), {"boss_1_h": 9.0}, output_path=str(tmp_path / "out.step"), in_place=True,
    )
    assert taller["valid_solid"] is True
    v1 = abs(run_script(script.read_text(encoding="utf-8")).volume)
    assert v1 - v0 == pytest.approx(math.pi * 1.5 ** 2 * 4.0, rel=0.02)
    raw = script.read_bytes()
    with pytest.raises(GeometryError, match="must be greater than 0"):
        edit_script(str(script), {"boss_1_h": 0})
    with pytest.raises(GeometryError, match="must be greater than 0"):
        edit_script(str(script), {"boss_1_d": -1})
    with pytest.raises(GeometryError, match="must be -2"):
        edit_script(str(script), {"boss_1_dir": 0})
    with pytest.raises(GeometryError, match="leaves the side wall"):
        edit_script(str(script), {"boss_1_x": 1.0})
    with pytest.raises(GeometryError, match="leaves the side wall"):
        edit_script(str(script), {"boss_1_z": 6.0})
    assert script.read_bytes() == raw


def test_edit_through_hole_refuses_a_diameter_that_is_not_smaller(tmp_path):
    _ref, res = _fit(_union(hole=True), 0.0, 0)
    code, _q = to_cadquery(res.mesh, res.regions, res.tol)
    script = tmp_path / "plate.py"
    script.write_text(code, encoding="utf-8")
    listed = {item["name"]: item for item in list_parameters(str(script))["parameters"]}
    assert listed["boss_1_hole_d"]["kind"] == "diameter"
    raw = script.read_bytes()
    with pytest.raises(GeometryError, match="must be greater than 0"):
        edit_script(str(script), {"boss_1_hole_d": 0})
    with pytest.raises(GeometryError, match="must be smaller than boss_1_d"):
        edit_script(str(script), {"boss_1_hole_d": 3.0})
    assert script.read_bytes() == raw


def test_mcp_lists_and_refuses_a_combined_side_boss(tmp_path):
    from mesh2cad.mcp_server import edit_params, list_params

    _ref, res = _fit(_union(), 0.0, 0)
    code, _q = to_cadquery(res.mesh, res.regions, res.tol)
    script = tmp_path / "plate.py"
    script.write_text(code, encoding="utf-8")
    listed = {item["name"]: item for item in list_params(str(script))["parameters"]}
    assert listed["boss_1_d"]["kind"] == "diameter"
    assert listed["boss_1_dir"]["kind"] == "direction"
    assert listed["boss_1_h"]["unit"] == "mm"
    raw = script.read_bytes()
    refused = edit_params(str(script), {"boss_1_d": 0})
    assert "error" in refused and "boss_1_d" in refused["error"]
    assert script.read_bytes() == raw
    refused = edit_params(str(script), {"boss_1_x": 1.0})
    assert "leaves the side wall" in refused["error"]
    assert script.read_bytes() == raw
    refused = edit_params(str(script), {"boss_1_dir": 3})
    assert "error" in refused and "boss_1_dir" in refused["error"]
    assert script.read_bytes() == raw
    edited = edit_params(str(script), {"boss_1_h": 9.0}, str(tmp_path / "out.step"))
    assert "error" not in edited
    assert edited["valid_solid"] is True
