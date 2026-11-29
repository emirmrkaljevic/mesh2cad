"""Cone-frustum bosses on a box and on one Z extrusion.

``boss_N_d`` is the diameter where the boss meets the face. ``boss_N_top_d``
is the free end, and it is written only when the two diameters differ by more
than the usual radius gap. A straight boss does not grow that name.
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
from parts import boss, l_plate_with_bosses, orthogonal_intersection, tapered_boss, to_mesh  # noqa: E402

OUTLINE = [(0.0, 0.0), (48.0, 0.0), (48.0, 18.0), (18.0, 18.0), (18.0, 40.0), (0.0, 40.0)]


def _params(code):
    return {k: float(v) for k, v in re.findall(r"^(\w+)\s*=\s*([-\d.]+)", code, re.M)}


def _l_taper(hole=False):
    """L plate, 6 mm, with an Ø12 boss 8 mm tall drafted 8 degrees at (10, 9).

    The free end is Ø12 - 16·tan(8°) = 9.75 mm. ``hole`` cuts an Ø4 cylinder
    through the boss and the plate.
    """
    solid = (cq.Workplane("XY").polyline(OUTLINE).close().extrude(6)
             .faces(">Z").workplane().center(10, 9).circle(6).extrude(8, taper=8))
    if hole:
        cutter = cq.Solid.makeCylinder(2.0, 30.0, cq.Vector(10.0, 9.0, -2.0), cq.Vector(0, 0, 1))
        solid = solid.cut(cq.Workplane().add(cutter))
    return solid


def _box_hole():
    """The drafted box boss with an Ø6 hole through the boss and the plate."""
    cutter = cq.Solid.makeCylinder(3.0, 20.0, cq.Vector(0.0, 0.0, -4.0), cq.Vector(0, 0, 1))
    return tapered_boss().cut(cq.Workplane().add(cutter))


def _fit(solid, sigma, seed):
    ref = to_mesh(solid)
    tol = max(sigma, 0.01)
    mesh = add_noise(ref, sigma, seed=seed) if sigma else ref
    res = convert_mesh(mesh, tol=tol, with_report=False)
    return ref, res


def _expect_frustum(code, base, top, height, tol):
    params = _params(code)
    assert params["boss_1_d"] == pytest.approx(base, abs=tol)
    assert params["boss_1_h"] == pytest.approx(height, abs=tol)
    assert params["boss_1_top_d"] == pytest.approx(top, abs=tol)
    assert "boss_1_draft_deg" not in params
    assert "boss_2_top_d" not in code
    return params


@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
def test_tapered_boss_on_a_box(sigma, seed):
    """40×40×5 plate, Ø16 boss, 10 mm tall, 10 degree draft. Top is Ø12.47."""
    ref, res = _fit(tapered_boss(), sigma, seed)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    scad, qs = to_openscad(res.mesh, res.regions, res.tol)
    macro, qm = to_freecad(res.mesh, res.regions, res.tol)
    limit = max(4 * res.tol, 0.1)
    assert q["max_deviation"] <= limit and q["volume_error_pct"] <= 1.0
    assert qs["max_deviation"] <= limit and qs["volume_error_pct"] <= 1.0
    assert qm is None or (qm["max_deviation"] <= limit and qm["volume_error_pct"] <= 1.0)
    near = 0.05 if sigma == 0.0 else 0.15
    for text in (code, scad, macro):
        params = _expect_frustum(text, 16.0, 12.47, 10.0, near)
        assert params["boss_1_x"] == pytest.approx(0.0, abs=near)
        assert params["boss_1_y"] == pytest.approx(0.0, abs=near)
    assert "Solid.makeCone(boss_1_d / 2, boss_1_top_d / 2, boss_1_h," in code
    assert "cylinder(h=boss_1_h, d1=boss_1_d, d2=boss_1_top_d);" in scad
    assert "Part.makeCone(boss_1_d / 2, boss_1_top_d / 2, boss_1_h," in macro
    against = cq_check(code, ref)
    assert against["max_deviation"] < (0.08 if sigma == 0.0 else 0.25)
    assert against["volume_error_pct"] < 0.5


@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
def test_tapered_boss_on_an_l_outline(sigma, seed, tmp_path):
    ref, res = _fit(_l_taper(), sigma, seed)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    scad, qs = to_openscad(res.mesh, res.regions, res.tol)
    macro, qm = to_freecad(res.mesh, res.regions, res.tol)
    limit = max(4 * res.tol, 0.1)
    assert q["max_deviation"] <= limit and q["volume_error_pct"] <= 1.0
    assert qs["max_deviation"] <= limit and qs["volume_error_pct"] <= 1.0
    assert qm is None or qm["max_deviation"] <= limit
    near = 0.05 if sigma == 0.0 else 0.15
    for text in (code, scad, macro):
        params = _expect_frustum(text, 12.0, 9.75, 8.0, near)
        assert params["extrude_len"] == pytest.approx(6.0, abs=near)
        assert params["boss_1_x"] == pytest.approx(10.0, abs=near)
        assert params["boss_1_y"] == pytest.approx(9.0, abs=near)
    assert "Solid.makeCone(boss_1_d / 2, boss_1_top_d / 2, boss_1_h," in code
    assert "cylinder(h=boss_1_h, d1=boss_1_d, d2=boss_1_top_d);" in scad
    assert "Part.makeCone(boss_1_d / 2, boss_1_top_d / 2, boss_1_h," in macro
    assert ".circle(boss_1_d / 2).extrude(boss_1_h)" not in code
    against = scad_check(scad, ref, tmp_path)
    assert against["max_deviation"] < (0.08 if sigma == 0.0 else 0.25)
    assert against["volume_error_pct"] < 0.5


def test_through_hole_on_a_tapered_box_boss():
    ref, res = _fit(_box_hole(), 0.0, 0)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    scad, qs = to_openscad(res.mesh, res.regions, res.tol)
    macro, _qm = to_freecad(res.mesh, res.regions, res.tol)
    assert q["max_deviation"] <= 0.1 and qs["max_deviation"] <= 0.1
    for text in (code, scad, macro):
        params = _expect_frustum(text, 16.0, 12.47, 10.0, 0.05)
        assert params["hole_1_d"] == pytest.approx(6.0, abs=0.05)
    assert "base_t + boss_1_h + 2" in code
    assert "base_t + boss_1_h + 2" in scad
    assert "base_t + boss_1_h + 2" in macro
    against = cq_check(code, ref)
    assert against["max_deviation"] < 0.08
    assert against["volume_error_pct"] < 0.5


def test_through_hole_on_a_tapered_outline_boss(tmp_path):
    ref, res = _fit(_l_taper(hole=True), 0.0, 0)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    scad, qs = to_openscad(res.mesh, res.regions, res.tol)
    macro, _qm = to_freecad(res.mesh, res.regions, res.tol)
    assert q["max_deviation"] <= 0.1 and qs["max_deviation"] <= 0.1
    for text in (code, scad, macro):
        params = _expect_frustum(text, 12.0, 9.75, 8.0, 0.05)
        assert params["hole_1_d"] == pytest.approx(4.0, abs=0.05)
        assert "extrude_len + boss_1_h" in text
    against = scad_check(scad, ref, tmp_path)
    assert against["max_deviation"] < 0.08
    assert against["volume_error_pct"] < 0.5


def _noisy_hole(solid, seed, base, top, height, hole, where):
    """Ø hole through a frustum, at 0.05 mm, still clears the usual gate."""
    ref, res = _fit(solid, 0.05, seed)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    scad, qs = to_openscad(res.mesh, res.regions, res.tol)
    macro, qm = to_freecad(res.mesh, res.regions, res.tol)
    limit = max(4 * res.tol, 0.1)
    assert q["max_deviation"] <= limit and q["volume_error_pct"] <= 1.0
    assert qs["max_deviation"] <= limit and qs["volume_error_pct"] <= 1.0
    assert qm is None or (qm["max_deviation"] <= limit and qm["volume_error_pct"] <= 1.0)
    for text in (code, scad, macro):
        params = _expect_frustum(text, base, top, height, 0.15)
        assert params["hole_1_d"] == pytest.approx(hole, abs=0.15)
        assert where in text
    against = cq_check(code, ref)
    assert against["max_deviation"] < 0.25
    assert against["volume_error_pct"] < 0.5


@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
def test_hole_through_a_tapered_outline_boss_at_005_mm(seed):
    _noisy_hole(_l_taper(hole=True), seed, 12.0, 9.75, 8.0, 4.0,
                "extrude_len + boss_1_h")


@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
def test_hole_through_a_tapered_box_boss_at_005_mm(seed):
    _noisy_hole(_box_hole(), seed, 16.0, 12.47, 10.0, 6.0,
                "base_t + boss_1_h")


def test_straight_bosses_do_not_grow_a_top_diameter():
    for fn, needle in (
        (boss, ".circle(boss_1_d / 2).extrude(boss_1_h)"),
        (l_plate_with_bosses, ".circle(boss_1_d / 2).extrude(boss_1_h)"),
    ):
        ref = to_mesh(fn())
        res = convert_mesh(ref, tol=0.01, with_report=False)
        code, _ = to_cadquery(res.mesh, res.regions, res.tol, verify=False)
        scad, _ = to_openscad(res.mesh, res.regions, res.tol, verify=False)
        macro, _ = to_freecad(res.mesh, res.regions, res.tol, verify=False)
        for text in (code, scad, macro):
            assert "top_d" not in text
            assert "draft_deg" not in text
        assert needle in code
        assert "cylinder(h=boss_1_h, d=boss_1_d);" in scad
        assert "Part.makeCylinder(boss_1_d / 2, boss_1_h," in macro


def _frustum(r0, r1, height):
    return math.pi * height * (r0 * r0 + r0 * r1 + r1 * r1) / 3.0


def test_edit_lists_and_refuses_a_bad_top_diameter(tmp_path):
    _ref, res = _fit(_l_taper(), 0.0, 0)
    code, _ = to_cadquery(res.mesh, res.regions, res.tol, verify=False)
    script = tmp_path / "plate.py"
    script.write_text(code, encoding="utf-8")
    listed = {item["name"]: item for item in list_parameters(str(script))["parameters"]}
    assert listed["boss_1_top_d"]["kind"] == "diameter"
    assert listed["boss_1_top_d"]["unit"] == "mm"
    assert listed["boss_1_top_d"]["value"] == pytest.approx(9.74, abs=0.02)
    raw = script.read_bytes()
    before = abs(run_script(code).volume)
    edit_script(str(script), {"boss_1_top_d": 8.0}, output_path=str(tmp_path / "out.step"),
                in_place=True)
    text = script.read_text(encoding="utf-8")
    assert re.search(r"^boss_1_top_d\s*=\s*8\.0", text, re.M)
    old_r = listed["boss_1_top_d"]["value"] / 2.0
    delta = _frustum(6.0, 4.0, 8.0) - _frustum(6.0, old_r, 8.0)
    assert abs(run_script(text).volume) - before == pytest.approx(delta, rel=0.02)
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


def test_mcp_lists_and_refuses_top_diameter(tmp_path):
    pytest.importorskip("mcp")
    from mesh2cad.mcp_server import edit_params, list_params

    _ref, res = _fit(_l_taper(), 0.0, 0)
    code, _ = to_cadquery(res.mesh, res.regions, res.tol, verify=False)
    script = tmp_path / "plate.py"
    script.write_text(code, encoding="utf-8")
    listed = {item["name"]: item for item in list_params(str(script))["parameters"]}
    assert listed["boss_1_top_d"]["kind"] == "diameter"
    raw = script.read_bytes()
    refused = edit_params(str(script), {"boss_1_top_d": 0})
    assert "error" in refused and "boss_1_top_d" in refused["error"]
    assert script.read_bytes() == raw
    refused = edit_params(str(script), {"boss_1_top_d": 40})
    assert "does not fit" in refused["error"]
    assert script.read_bytes() == raw
    edited = edit_params(str(script), {"boss_1_top_d": 8}, str(tmp_path / "out.step"))
    assert "error" not in edited
    assert edited["valid_solid"] is True
    assert re.search(r"^boss_1_top_d\s*=\s*8\.0", script.read_text(encoding="utf-8"), re.M)


def test_tapered_boss_on_a_combined_extrusion_is_refused():
    solid = orthogonal_intersection().union(cq.Workplane().add(
        cq.Solid.makeCone(3.0, 5.0, 6.0, cq.Vector(10.0, 10.0, 12.0), cq.Vector(0, 0, 1))))
    mesh = to_mesh(solid)
    res = convert_mesh(mesh, tol=0.01, with_report=False)
    with pytest.raises(Unsupported, match="not supported yet"):
        to_cadquery(res.mesh, res.regions, res.tol)
