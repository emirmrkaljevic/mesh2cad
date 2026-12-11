"""A flat blind hole drilled down from the plate top into a bottom boss.

``hole_N_d``, ``hole_N_x`` and ``hole_N_y`` stay the usual names.
``hole_N_depth`` is measured from the top face to the flat floor, the same
way a top-opening blind hole on a plate is measured. The floor sits below
the plate bottom, inside the boss, short of the free end. The cutter starts
at the mouth minus ``hole_N_depth`` and is ``hole_N_depth + 1`` long, so it
sticks out 1 mm past the top face.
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
from mesh2cad.mcp_server import edit_params  # noqa: E402
from mesh2cad.openscad_code import check as scad_check  # noqa: E402
from mesh2cad.openscad_code import to_openscad  # noqa: E402
from mesh2cad.params import GeometryError, edit_script, list_parameters  # noqa: E402
from parts import to_mesh  # noqa: E402

# Ø12 at the face, 8 mm tall, 8 degrees. Free end is Ø12 - 16·tan(8°).
FREE_D = 12.0 - 16.0 * math.tan(math.radians(8.0))


def _params(code):
    return {k: float(v) for k, v in re.findall(r"^(\w+)\s*=\s*([-\d.]+)", code, re.M)}


def _plate():
    return cq.Workplane("XY").rect(60, 40, centered=False).extrude(6)


def _case(name):
    """60×40×6 plate, foot at (22, 16), Ø4 hole 10 mm deep from the top.

    The floor is at z=-4: 4 mm below the plate and 4 mm short of the free end.
    """
    if name == "straight":
        boss = cq.Solid.makeCylinder(6.0, 8.0, cq.Vector(22.0, 16.0, -8.0), cq.Vector(0, 0, 1))
        top_d = None
    elif name == "frustum":
        boss = cq.Solid.makeCone(
            FREE_D / 2.0, 6.0, 8.0, cq.Vector(22.0, 16.0, -8.0), cq.Vector(0, 0, 1))
        top_d = FREE_D
    else:
        raise AssertionError(name)
    # Mouth on the plate top (z=6). The cylinder runs 10 mm toward -Z.
    hole = cq.Solid.makeCylinder(2.0, 10.0, cq.Vector(22.0, 16.0, 6.0 - 10.0), cq.Vector(0, 0, 1))
    solid = _plate().union(cq.Workplane().add(boss)).cut(cq.Workplane().add(hole))
    return solid, {"top_d": top_d, "x": 22.0}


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
    assert params["boss_1_d"] == pytest.approx(12.0, abs=tol)
    assert params["boss_1_h"] == pytest.approx(8.0, abs=tol)
    assert params["boss_1_x"] == pytest.approx(expect["x"], abs=tol)
    assert params["boss_1_y"] == pytest.approx(16.0, abs=tol)
    assert params["boss_1_side"] == -1.0
    assert params["hole_1_d"] == pytest.approx(4.0, abs=tol)
    assert params["hole_1_x"] == pytest.approx(expect["x"], abs=tol)
    assert params["hole_1_y"] == pytest.approx(16.0, abs=tol)
    assert params["hole_1_depth"] == pytest.approx(10.0, abs=tol)
    assert "blind depth from the top face, inside boss_1" in code
    assert "((extrude_0 + extrude_len) - hole_1_depth)" in code
    assert "(hole_1_depth + 1)" in code
    if expect["top_d"] is None:
        assert "boss_1_top_d" not in params
    else:
        assert params["boss_1_top_d"] == pytest.approx(expect["top_d"], abs=tol)
    return params


@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
@pytest.mark.parametrize("name", ["straight", "frustum"])
def test_top_hole_into_a_bottom_boss_passes_the_gate(name, sigma, seed, tmp_path):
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
    assert "((extrude_0 + extrude_len) - hole_1_depth)" in macro
    if shutil.which("openscad"):
        scad, qs = to_openscad(res.mesh, res.regions, res.tol)
        assert qs["max_deviation"] <= limit
        assert qs["volume_error_pct"] <= 1.0
        _expect(scad, expect, tol)
        opened = scad_check(scad, ref, tmp_path)
        assert opened["max_deviation"] <= (0.05 if sigma == 0.0 else 0.25)
        assert opened["volume_error_pct"] <= 1.0


def test_offset_hole_inside_the_foot():
    """The circle sits inside the foot without sharing its axis."""
    boss = cq.Solid.makeCylinder(6.0, 8.0, cq.Vector(22.0, 16.0, -8.0), cq.Vector(0, 0, 1))
    hole = cq.Solid.makeCylinder(2.0, 10.0, cq.Vector(23.5, 16.0, -4.0), cq.Vector(0, 0, 1))
    ref = to_mesh(_plate().union(cq.Workplane().add(boss)).cut(cq.Workplane().add(hole)))
    res = convert_mesh(ref, tol=0.01, with_report=False)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    assert q["max_deviation"] <= 0.1
    assert q["volume_error_pct"] <= 1.0
    params = _params(code)
    assert params["hole_1_d"] == pytest.approx(4.0, abs=0.05)
    assert params["hole_1_depth"] == pytest.approx(10.0, abs=0.05)
    assert params["hole_1_x"] == pytest.approx(23.5, abs=0.05)
    assert params["boss_1_x"] == pytest.approx(22.0, abs=0.05)
    assert params["boss_1_side"] == -1.0


def test_edit_depth_and_refuse_a_breakthrough(tmp_path):
    _ref, res, _expect_row = _fit("straight", 0.0, 0)
    code, _q = to_cadquery(res.mesh, res.regions, res.tol, verify=False)
    script = tmp_path / "plate.py"
    script.write_text(code, encoding="utf-8")
    listed = {item["name"]: item for item in list_parameters(str(script))["parameters"]}
    assert listed["hole_1_depth"]["kind"] == "depth"
    assert listed["hole_1_depth"]["unit"] == "mm"
    assert "top face" in listed["hole_1_depth"]["note"]
    assert "inside boss_1" in listed["hole_1_depth"]["note"]
    assert listed["hole_1_d"]["kind"] == "diameter"
    before = abs(run_script(code).volume)
    edit_script(str(script), {"hole_1_depth": 12}, output_path=str(tmp_path / "out.step"), in_place=True)
    text = script.read_text(encoding="utf-8")
    assert re.search(r"^hole_1_depth\s*=\s*12\.0", text, re.M)
    # two extra millimetres of an Ø4 hole
    assert before - abs(run_script(text).volume) == pytest.approx(math.pi * 2.0 ** 2 * 2.0, rel=0.02)
    raw = script.read_bytes()
    for bad in (0, -1):
        with pytest.raises(GeometryError, match="must be greater than 0"):
            edit_script(str(script), {"hole_1_depth": bad}, output_path=str(tmp_path / "no.step"))
        refused = edit_params(str(script), {"hole_1_depth": bad}, output_path=str(tmp_path / "no.step"))
        assert "must be greater than 0" in refused["error"]
        assert script.read_bytes() == raw
    with pytest.raises(GeometryError, match=r"breaks through the plate \(boss_1_h \+ extrude_len is 14\.0 mm\)"):
        edit_script(str(script), {"hole_1_depth": 14}, output_path=str(tmp_path / "no.step"))
    refused = edit_params(str(script), {"hole_1_depth": 14}, output_path=str(tmp_path / "no.step"))
    assert "boss_1_h + extrude_len is 14.0 mm" in refused["error"]
    assert script.read_bytes() == raw
    assert not (tmp_path / "no.step").exists()


def test_exporters_share_the_top_depth():
    _ref, res, expect = _fit("straight", 0.0, 0)
    cq_code, _ = to_cadquery(res.mesh, res.regions, res.tol, verify=False)
    scad, _ = to_openscad(res.mesh, res.regions, res.tol, verify=False)
    macro, _ = to_freecad(res.mesh, res.regions, res.tol, verify=False)
    assert _params(scad)["hole_1_depth"] == _params(cq_code)["hole_1_depth"] == _params(macro)["hole_1_depth"]
    assert _params(scad) == _params(cq_code) == _params(macro)
    _expect(scad, expect, 0.05)
    assert "cylinder(h=(hole_1_depth + 1), d=hole_1_d);" in scad
    assert "((extrude_0 + extrude_len) - hole_1_depth)" in scad
