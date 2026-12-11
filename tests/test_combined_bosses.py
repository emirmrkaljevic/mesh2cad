"""Straight round bosses on a flat face perpendicular to Z of a combined extrusion.

The names are the ones a top boss already uses: ``boss_N_d``, ``boss_N_h``,
``boss_N_x``, ``boss_N_y``. A top boss stands on ``extrude_z1_0 + extrude_z1_len``
(or ``extrude_z`` on an intersection). A bottom boss hangs from ``extrude_z1_0``
(or ``extrude_z_0``) and adds ``boss_N_side`` -1. A circle that leaves that
face stays refused.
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

# L plate, 6 mm. The step sits on the upright. The boss sits on the foot.
L_OUTLINE = [(0.0, 0.0), (48.0, 0.0), (48.0, 18.0), (18.0, 18.0), (18.0, 40.0), (0.0, 40.0)]
STEP = [(2.0, 24.0), (14.0, 24.0), (14.0, 36.0), (2.0, 36.0)]
BOSS_XY = (30.0, 9.0)


def _params(code):
    return {k: float(v) for k, v in re.findall(r"^(\w+)\s*=\s*([-\d.]+)", code, re.M)}


def _l():
    return cq.Workplane("XY").polyline(L_OUTLINE).close().extrude(6)


def _stepped(hole=False):
    """Lower L, 6 mm, a 4 mm step on the upright, and an Ø8 boss, 5 mm tall, on the foot."""
    step = (cq.Workplane("XY").polyline(STEP).close().extrude(4).translate((0, 0, 6)))
    boss = cq.Solid.makeCylinder(4.0, 5.0, cq.Vector(*BOSS_XY, 6.0), cq.Vector(0, 0, 1))
    solid = _l().union(step).union(cq.Workplane().add(boss))
    if hole:
        drill = cq.Solid.makeCylinder(2.0, 16.0, cq.Vector(*BOSS_XY, -1.0), cq.Vector(0, 0, 1))
        solid = solid.cut(cq.Workplane().add(drill))
    return solid


def _intersection(hole=False):
    """The orthogonal intersection with an Ø8 boss, 6 mm tall, on the z=12 face."""
    boss = cq.Solid.makeCylinder(4.0, 6.0, cq.Vector(10.0, 10.0, 12.0), cq.Vector(0, 0, 1))
    solid = orthogonal_intersection().union(cq.Workplane().add(boss))
    if hole:
        drill = cq.Solid.makeCylinder(2.0, 22.0, cq.Vector(10.0, 10.0, -1.0), cq.Vector(0, 0, 1))
        solid = solid.cut(cq.Workplane().add(drill))
    return solid


def _stepped_bottom(hole=False):
    """The stepped L with the Ø8 boss, 5 mm tall, under the foot at (30, 9)."""
    step = (cq.Workplane("XY").polyline(STEP).close().extrude(4).translate((0, 0, 6)))
    boss = cq.Solid.makeCylinder(4.0, 5.0, cq.Vector(*BOSS_XY, -5.0), cq.Vector(0, 0, 1))
    solid = _l().union(step).union(cq.Workplane().add(boss))
    if hole:
        drill = cq.Solid.makeCylinder(2.0, 14.0, cq.Vector(*BOSS_XY, -6.0), cq.Vector(0, 0, 1))
        solid = solid.cut(cq.Workplane().add(drill))
    return solid


def _intersection_bottom(hole=False):
    """The orthogonal intersection with an Ø8 boss, 6 mm tall, under the z=0 face."""
    boss = cq.Solid.makeCylinder(4.0, 6.0, cq.Vector(10.0, 10.0, -6.0), cq.Vector(0, 0, 1))
    solid = orthogonal_intersection().union(cq.Workplane().add(boss))
    if hole:
        drill = cq.Solid.makeCylinder(2.0, 20.0, cq.Vector(10.0, 10.0, -7.0), cq.Vector(0, 0, 1))
        solid = solid.cut(cq.Workplane().add(drill))
    return solid


def _fit(solid, sigma, seed):
    ref = to_mesh(solid)
    tol = max(sigma, 0.01)
    mesh = add_noise(ref, sigma, seed=seed) if sigma else ref
    res = convert_mesh(mesh, tol=tol, with_report=False)
    return ref, res


def _expect_step_boss(code, tol):
    params = _params(code)
    assert params["boss_1_d"] == pytest.approx(8.0, abs=tol)
    assert params["boss_1_h"] == pytest.approx(5.0, abs=tol)
    assert params["boss_1_x"] == pytest.approx(BOSS_XY[0], abs=tol)
    assert params["boss_1_y"] == pytest.approx(BOSS_XY[1], abs=tol)
    assert "height above extrude_z" in code
    return params


def _expect_step_bottom(code, tol):
    params = _params(code)
    assert params["boss_1_d"] == pytest.approx(8.0, abs=tol)
    assert params["boss_1_h"] == pytest.approx(5.0, abs=tol)
    assert params["boss_1_x"] == pytest.approx(BOSS_XY[0], abs=tol)
    assert params["boss_1_y"] == pytest.approx(BOSS_XY[1], abs=tol)
    assert params["boss_1_side"] == -1.0
    assert "height below extrude_z" in code
    return params


def _expect_intersection_bottom(code, tol):
    params = _params(code)
    assert params["boss_1_d"] == pytest.approx(8.0, abs=tol)
    assert params["boss_1_h"] == pytest.approx(6.0, abs=tol)
    assert params["boss_1_x"] == pytest.approx(10.0, abs=tol)
    assert params["boss_1_y"] == pytest.approx(10.0, abs=tol)
    assert params["boss_1_side"] == -1.0
    assert "height below extrude_z" in code
    return params


def _expect_intersection_boss(code, tol):
    params = _params(code)
    assert params["boss_1_d"] == pytest.approx(8.0, abs=tol)
    assert params["boss_1_h"] == pytest.approx(6.0, abs=tol)
    assert params["boss_1_x"] == pytest.approx(10.0, abs=tol)
    assert params["boss_1_y"] == pytest.approx(10.0, abs=tol)
    assert "height above extrude_z" in code
    return params


def _refuse(solid):
    mesh = to_mesh(solid)
    res = convert_mesh(mesh, tol=0.01, with_report=False)
    with pytest.raises(Unsupported) as caught:
        to_cadquery(res.mesh, res.regions, res.tol)
    return str(caught.value)


@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
def test_cadquery_boss_on_the_lower_step(sigma, seed):
    ref, res = _fit(_stepped(), sigma, seed)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    limit = max(4 * res.tol, 0.1)
    assert q["max_deviation"] <= limit
    assert q["volume_error_pct"] <= 1.0
    _expect_step_boss(code, 0.05 if sigma == 0.0 else 0.2)
    assert ".circle(boss_1_d / 2).extrude(boss_1_h + 0.02)" in code
    against = cq_check(code, ref)
    assert against["max_deviation"] <= limit


@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
def test_cadquery_boss_on_an_intersection(sigma, seed):
    ref, res = _fit(_intersection(), sigma, seed)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    limit = max(4 * res.tol, 0.1)
    assert q["max_deviation"] <= limit
    assert q["volume_error_pct"] <= 1.0
    _expect_intersection_boss(code, 0.05 if sigma == 0.0 else 0.2)
    against = cq_check(code, ref)
    assert against["max_deviation"] <= limit


def test_cadquery_hole_through_a_step_boss():
    ref, res = _fit(_stepped(hole=True), 0.0, 0)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    assert q["max_deviation"] <= 0.1
    assert q["volume_error_pct"] <= 1.0
    params = _expect_step_boss(code, 0.05)
    assert params["hole_1_d"] == pytest.approx(4.0, abs=0.05)
    assert "boss_1_h" in code.split("hole_1_d", 1)[-1]
    against = cq_check(code, ref)
    assert against["max_deviation"] <= 0.1


@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
def test_cadquery_hole_through_a_step_boss_with_noise(seed):
    """Seed 0 sits over the gate. Seeds 1 and 2 are written."""
    ref, res = _fit(_stepped(hole=True), 0.05, seed)
    try:
        code, q = to_cadquery(res.mesh, res.regions, res.tol)
    except Unsupported as exc:
        assert seed == 0
        assert "deviates by" in str(exc)
        return
    assert seed != 0
    limit = max(4 * res.tol, 0.1)
    assert q["max_deviation"] <= limit
    assert q["volume_error_pct"] <= 1.0
    params = _expect_step_boss(code, 0.2)
    assert params["hole_1_d"] == pytest.approx(4.0, abs=0.2)
    against = cq_check(code, ref)
    assert against["max_deviation"] <= limit


def test_cadquery_hole_through_an_intersection_boss():
    ref, res = _fit(_intersection(hole=True), 0.0, 0)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    assert q["max_deviation"] <= 0.1
    assert q["volume_error_pct"] <= 1.0
    params = _expect_intersection_boss(code, 0.05)
    z_ids = [
        matched.group(1) for name in params
        if (matched := re.fullmatch(r"hole_(\d+)_x", name)) and f"hole_{matched.group(1)}_y" in params
    ]
    assert z_ids == ["2"]
    assert params["hole_2_d"] == pytest.approx(4.0, abs=0.05)
    assert "boss_1_h" in code
    against = cq_check(code, ref)
    assert against["max_deviation"] <= 0.1


@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
def test_noisy_intersection_hole_is_refused(seed):
    """Noise turns a face into a cone that is not a 45 degree chamfer."""
    _ref, res = _fit(_intersection(hole=True), 0.05, seed)
    with pytest.raises(Unsupported, match="countersink, chamfer or draft"):
        to_cadquery(res.mesh, res.regions, res.tol)


@needs_openscad
@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
def test_openscad_boss_on_the_lower_step(sigma, seed, tmp_path):
    ref, res = _fit(_stepped(), sigma, seed)
    code, q = to_openscad(res.mesh, res.regions, res.tol)
    limit = max(4 * res.tol, 0.1)
    assert q["max_deviation"] <= limit
    assert q["volume_error_pct"] <= 1.0
    _expect_step_boss(code, 0.05 if sigma == 0.0 else 0.2)
    assert "cylinder(h=boss_1_h + 0.02, d=boss_1_d)" in code
    against = scad_check(code, ref, tmp_path)
    assert against["max_deviation"] <= limit


@needs_openscad
@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
def test_openscad_boss_on_an_intersection(sigma, seed, tmp_path):
    ref, res = _fit(_intersection(), sigma, seed)
    code, q = to_openscad(res.mesh, res.regions, res.tol)
    limit = max(4 * res.tol, 0.1)
    assert q["max_deviation"] <= limit
    _expect_intersection_boss(code, 0.05 if sigma == 0.0 else 0.2)
    against = scad_check(code, ref, tmp_path)
    assert against["max_deviation"] <= limit


def test_freecad_macro_uses_the_boss_names():
    """The macro text is checked even when freecadcmd is absent."""
    _ref, res = _fit(_stepped(), 0.0, 0)
    code, q = to_freecad(res.mesh, res.regions, res.tol)
    if freecad_bin() is None:
        assert q is None
    else:
        assert q["max_deviation"] <= 0.1
    assert "boss_1_d" in code and "boss_1_h" in code
    assert "Part.makeCylinder(boss_1_d / 2, boss_1_h + 0.02," in code
    assert "height above extrude_z" in code


def test_boss_that_leaves_the_lower_step_is_refused():
    """The circle hangs off the foot. The message says it leaves the face."""
    step = (cq.Workplane("XY").polyline(STEP).close().extrude(4).translate((0, 0, 6)))
    boss = cq.Solid.makeCylinder(4.0, 5.0, cq.Vector(2.0, 2.0, 6.0), cq.Vector(0, 0, 1))
    message = _refuse(_l().union(step).union(cq.Workplane().add(boss)))
    assert "a boss is partly outside the face it sits on" in message


@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
def test_cadquery_bottom_boss_on_the_lower_step(sigma, seed):
    """Seed 2 at 0.05 mm sits on the gate. The others are written."""
    ref, res = _fit(_stepped_bottom(), sigma, seed)
    limit = max(4 * res.tol, 0.1)
    try:
        code, q = to_cadquery(res.mesh, res.regions, res.tol)
    except Unsupported as exc:
        assert sigma == 0.05 and seed == 2
        assert "deviates by" in str(exc)
        return
    assert q["max_deviation"] <= limit
    assert q["volume_error_pct"] <= 1.0
    _expect_step_bottom(code, 0.05 if sigma == 0.0 else 0.2)
    assert "boss_1_side < 0" in code
    assert ".circle(boss_1_d / 2).extrude(boss_1_h + 0.02)" in code
    against = cq_check(code, ref)
    assert against["max_deviation"] <= limit


@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
def test_cadquery_bottom_boss_on_an_intersection(sigma, seed):
    ref, res = _fit(_intersection_bottom(), sigma, seed)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    limit = max(4 * res.tol, 0.1)
    assert q["max_deviation"] <= limit
    assert q["volume_error_pct"] <= 1.0
    _expect_intersection_bottom(code, 0.05 if sigma == 0.0 else 0.2)
    against = cq_check(code, ref)
    assert against["max_deviation"] <= limit


def test_cadquery_hole_through_a_bottom_step_boss():
    ref, res = _fit(_stepped_bottom(hole=True), 0.0, 0)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    assert q["max_deviation"] <= 0.1
    assert q["volume_error_pct"] <= 1.0
    params = _expect_step_bottom(code, 0.05)
    assert params["hole_1_d"] == pytest.approx(4.0, abs=0.05)
    assert "min(0, boss_1_side) * boss_1_h" in code
    against = cq_check(code, ref)
    assert against["max_deviation"] <= 0.1


def test_cadquery_hole_through_a_bottom_intersection_boss():
    ref, res = _fit(_intersection_bottom(hole=True), 0.0, 0)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    assert q["max_deviation"] <= 0.1
    assert q["volume_error_pct"] <= 1.0
    params = _expect_intersection_bottom(code, 0.05)
    z_ids = [
        matched.group(1) for name in params
        if (matched := re.fullmatch(r"hole_(\d+)_x", name)) and f"hole_{matched.group(1)}_y" in params
    ]
    assert "2" in z_ids
    assert params["hole_2_d"] == pytest.approx(4.0, abs=0.05)
    assert "min(0, boss_1_side) * boss_1_h" in code
    against = cq_check(code, ref)
    assert against["max_deviation"] <= 0.1


@needs_openscad
@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
def test_openscad_bottom_boss_on_the_lower_step(sigma, seed, tmp_path):
    ref, res = _fit(_stepped_bottom(), sigma, seed)
    code, q = to_openscad(res.mesh, res.regions, res.tol)
    limit = max(4 * res.tol, 0.1)
    assert q["max_deviation"] <= limit
    assert q["volume_error_pct"] <= 1.0
    _expect_step_bottom(code, 0.05 if sigma == 0.0 else 0.2)
    assert "cylinder(h=boss_1_h + 0.02, d=boss_1_d)" in code
    assert "boss_1_side < 0" in code
    against = scad_check(code, ref, tmp_path)
    assert against["max_deviation"] <= limit


@needs_openscad
@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
def test_openscad_bottom_boss_on_an_intersection(sigma, seed, tmp_path):
    ref, res = _fit(_intersection_bottom(), sigma, seed)
    code, q = to_openscad(res.mesh, res.regions, res.tol)
    limit = max(4 * res.tol, 0.1)
    assert q["max_deviation"] <= limit
    _expect_intersection_bottom(code, 0.05 if sigma == 0.0 else 0.2)
    against = scad_check(code, ref, tmp_path)
    assert against["max_deviation"] <= limit


def test_freecad_macro_uses_the_bottom_boss_names():
    """The macro text is checked even when freecadcmd is absent."""
    _ref, res = _fit(_stepped_bottom(), 0.0, 0)
    code, q = to_freecad(res.mesh, res.regions, res.tol)
    if freecad_bin() is None:
        assert q is None
    else:
        assert q["max_deviation"] <= 0.1
    assert "boss_1_d" in code and "boss_1_h" in code and "boss_1_side" in code
    assert "Part.makeCylinder(boss_1_d / 2, boss_1_h + 0.02," in code
    assert "boss_1_side < 0" in code
    assert "height below extrude_z" in code


def test_bottom_boss_that_leaves_the_lower_step_is_refused():
    """The circle hangs off the foot. The message says it leaves the face."""
    step = (cq.Workplane("XY").polyline(STEP).close().extrude(4).translate((0, 0, 6)))
    boss = cq.Solid.makeCylinder(4.0, 5.0, cq.Vector(2.0, 2.0, -5.0), cq.Vector(0, 0, 1))
    message = _refuse(_l().union(step).union(cq.Workplane().add(boss)))
    assert "a boss is partly outside the face it sits on" in message


def test_side_boss_that_leaves_the_wall_is_refused():
    """The circle hangs off the +X wall of the foot. The message names the wall."""
    step = (cq.Workplane("XY").polyline(STEP).close().extrude(4).translate((0, 0, 6)))
    boss = cq.Solid.makeCylinder(3.0, 8.0, cq.Vector(48.0, 2.0, 3.0), cq.Vector(1, 0, 0))
    message = _refuse(_l().union(step).union(cq.Workplane().add(boss)))
    assert "a boss circle does not lie inside the side wall" in message


def test_edit_step_boss_height_and_refuse_a_circle_that_leaves(tmp_path):
    _ref, res = _fit(_stepped(), 0.0, 0)
    code, _q = to_cadquery(res.mesh, res.regions, res.tol)
    script = tmp_path / "plate.py"
    script.write_text(code, encoding="utf-8")
    listed = {item["name"]: item for item in list_parameters(str(script))["parameters"]}
    assert listed["boss_1_d"]["kind"] == "diameter"
    assert listed["boss_1_d"]["unit"] == "mm"
    assert listed["boss_1_h"]["kind"] == "length"
    assert listed["boss_1_x"]["kind"] == "position"
    v0 = abs(run_script(code).volume)
    taller = edit_script(
        str(script), {"boss_1_h": 9.0}, output_path=str(tmp_path / "out.step"), in_place=True,
    )
    assert taller["valid_solid"] is True
    v1 = abs(run_script(script.read_text(encoding="utf-8")).volume)
    assert v1 - v0 == pytest.approx(math.pi * 16.0 * 4.0, rel=0.02)
    raw = script.read_bytes()
    with pytest.raises(GeometryError, match="must be greater than 0"):
        edit_script(str(script), {"boss_1_h": 0})
    with pytest.raises(GeometryError, match="must be greater than 0"):
        edit_script(str(script), {"boss_1_d": -1})
    with pytest.raises(GeometryError, match="leaves the face it sits on"):
        edit_script(str(script), {"boss_1_x": 2.0})
    assert script.read_bytes() == raw


def test_edit_bottom_boss_height_and_refuse_a_circle_that_leaves(tmp_path):
    """The stepped plate is an intersection. ``side`` 1 aims at the top of
    ``extrude_z``, and the X and Y profiles clip that face away at the foot.
    """
    _ref, res = _fit(_stepped_bottom(), 0.0, 0)
    code, _q = to_cadquery(res.mesh, res.regions, res.tol)
    script = tmp_path / "plate.py"
    script.write_text(code, encoding="utf-8")
    listed = {item["name"]: item for item in list_parameters(str(script))["parameters"]}
    assert listed["boss_1_d"]["kind"] == "diameter"
    assert listed["boss_1_d"]["unit"] == "mm"
    assert listed["boss_1_h"]["kind"] == "length"
    assert listed["boss_1_side"]["kind"] == "direction"
    assert listed["boss_1_side"]["unit"] is None
    v0 = abs(run_script(code).volume)
    taller = edit_script(
        str(script), {"boss_1_h": 9.0}, output_path=str(tmp_path / "out.step"), in_place=True,
    )
    assert taller["valid_solid"] is True
    v1 = abs(run_script(script.read_text(encoding="utf-8")).volume)
    assert v1 - v0 == pytest.approx(math.pi * 16.0 * 4.0, rel=0.02)
    raw = script.read_bytes()
    with pytest.raises(GeometryError, match="must be greater than 0"):
        edit_script(str(script), {"boss_1_h": 0})
    with pytest.raises(GeometryError, match="must be greater than 0"):
        edit_script(str(script), {"boss_1_d": -1})
    with pytest.raises(GeometryError, match="must be -1"):
        edit_script(str(script), {"boss_1_side": 0})
    with pytest.raises(GeometryError, match="leaves the face it sits on"):
        edit_script(str(script), {"boss_1_side": 1})
    with pytest.raises(GeometryError, match="leaves the face it sits on"):
        edit_script(str(script), {"boss_1_x": 2.0})
    assert script.read_bytes() == raw


def test_edit_intersection_bottom_boss_side_moves_it_onto_the_top(tmp_path):
    """On the intersection the top of ``extrude_z`` is exposed, so side 1 moves the foot there."""
    _ref, res = _fit(_intersection_bottom(), 0.0, 0)
    code, _q = to_cadquery(res.mesh, res.regions, res.tol)
    script = tmp_path / "plate.py"
    script.write_text(code, encoding="utf-8")
    v0 = abs(run_script(code).volume)
    moved = edit_script(
        str(script), {"boss_1_side": 1.0}, output_path=str(tmp_path / "top.step"), in_place=True,
    )
    assert moved["valid_solid"] is True
    v1 = abs(run_script(script.read_text(encoding="utf-8")).volume)
    assert v1 == pytest.approx(v0, rel=0.001)


def test_mcp_lists_and_refuses_a_combined_bottom_boss(tmp_path):
    from mesh2cad.mcp_server import edit_params, list_params

    _ref, res = _fit(_stepped_bottom(), 0.0, 0)
    code, _q = to_cadquery(res.mesh, res.regions, res.tol)
    script = tmp_path / "plate.py"
    script.write_text(code, encoding="utf-8")
    listed = {item["name"]: item for item in list_params(str(script))["parameters"]}
    assert listed["boss_1_d"]["kind"] == "diameter"
    assert listed["boss_1_side"]["kind"] == "direction"
    assert listed["boss_1_h"]["unit"] == "mm"
    raw = script.read_bytes()
    refused = edit_params(str(script), {"boss_1_d": 0})
    assert "error" in refused and "boss_1_d" in refused["error"]
    assert script.read_bytes() == raw
    refused = edit_params(str(script), {"boss_1_x": 2.0})
    assert "leaves the face" in refused["error"]
    assert script.read_bytes() == raw
    refused = edit_params(str(script), {"boss_1_side": -2})
    assert "error" in refused and "boss_1_side" in refused["error"]
    assert script.read_bytes() == raw
    edited = edit_params(str(script), {"boss_1_h": 9.0}, str(tmp_path / "out.step"))
    assert "error" not in edited
    assert edited["valid_solid"] is True


def test_mcp_lists_and_refuses_a_combined_boss(tmp_path):
    from mesh2cad.mcp_server import edit_params, list_params

    _ref, res = _fit(_stepped(), 0.0, 0)
    code, _q = to_cadquery(res.mesh, res.regions, res.tol)
    script = tmp_path / "plate.py"
    script.write_text(code, encoding="utf-8")
    listed = {item["name"]: item for item in list_params(str(script))["parameters"]}
    assert listed["boss_1_d"]["kind"] == "diameter"
    assert listed["boss_1_h"]["unit"] == "mm"
    raw = script.read_bytes()
    refused = edit_params(str(script), {"boss_1_d": 0})
    assert "error" in refused and "boss_1_d" in refused["error"]
    assert script.read_bytes() == raw
    refused = edit_params(str(script), {"boss_1_x": 2.0})
    assert "leaves the face" in refused["error"]
    assert script.read_bytes() == raw
    edited = edit_params(str(script), {"boss_1_h": 9.0}, str(tmp_path / "out.step"))
    assert "error" not in edited
    assert edited["valid_solid"] is True
