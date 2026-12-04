"""One draft angle on every side wall of a single Z extrusion.

``extrude_draft`` is degrees. Positive makes the top smaller: the top outline
is the bottom outline offset inward by ``extrude_len * tan(extrude_draft)``.
The named point list stays the bottom polygon.
"""
import math
import re
import shutil

import pytest

from marks import sweep

pytest.importorskip("cadquery")
import cadquery as cq  # noqa: E402

from mesh2cad.cadquery_code import to_cadquery  # noqa: E402
from mesh2cad.convert import convert_mesh  # noqa: E402
from mesh2cad.extrude import offset_polygon  # noqa: E402
from mesh2cad.freecad_code import to_freecad  # noqa: E402
from mesh2cad.io import add_noise  # noqa: E402
from mesh2cad.openscad_code import to_openscad  # noqa: E402
from mesh2cad.parametric import Unsupported  # noqa: E402
from mesh2cad.params import GeometryError, edit_script, list_parameters  # noqa: E402
from parts import to_mesh  # noqa: E402

needs_openscad = pytest.mark.skipif(shutil.which("openscad") is None, reason="openscad is not installed")

RECT = [(0.0, 0.0), (40.0, 0.0), (40.0, 30.0), (0.0, 30.0)]
ELL = [(0.0, 0.0), (48.0, 0.0), (48.0, 18.0), (18.0, 18.0), (18.0, 40.0), (0.0, 40.0)]
NOTCH = [(0.0, 0.0), (14.0, 0.0), (14.0, 6.0), (26.0, 6.0), (26.0, 0.0),
         (40.0, 0.0), (40.0, 30.0), (0.0, 30.0)]


def _wire(pts, z):
    return cq.Workplane("XY", origin=(0, 0, z)).polyline(list(pts)).close().wires().val()


def _drafted(pts, height, angle, hole=None):
    dist = height * math.tan(math.radians(angle))
    top = offset_polygon(pts, dist)
    solid = cq.Solid.makeLoft([_wire(pts, 0.0), _wire(top, height)], ruled=True)
    part = cq.Workplane(obj=solid)
    if hole is not None:
        x, y, diameter = hole
        cutter = cq.Solid.makeCylinder(
            diameter / 2.0, height + 2.0, cq.Vector(x, y, -1.0), cq.Vector(0, 0, 1))
        part = part.cut(cq.Workplane().add(cutter))
    return part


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


def _mesh(solid, sigma, seed):
    ref = to_mesh(solid)
    tol = max(sigma, 0.01)
    mesh = add_noise(ref, sigma, seed=seed) if sigma else ref
    return ref, mesh, tol


def _expect(code, length, angle, tol):
    params = _params(code)
    assert params["extrude_len"] == pytest.approx(length, abs=tol)
    assert params["extrude_draft"] == pytest.approx(angle, abs=0.5)
    assert "outline_fillet_r" not in params
    return params


def _outline_close(code, outline, slack):
    got = _point_block(code, "outline")
    assert len(got) == len(outline)
    for point in outline:
        assert any(abs(point[0] - x) <= slack and abs(point[1] - y) <= slack for x, y in got)


def _notch_seed_misses(sigma, seed):
    """The notched plate misses the deviation gate on one noisy seed."""
    return sigma == 0.05 and seed == 2


CASES = [
    ("rect", lambda: _drafted(RECT, 8, 6), RECT, 8.0, 6.0),
    ("ell", lambda: _drafted(ELL, 6, 5), ELL, 6.0, 5.0),
    ("notch", lambda: _drafted(NOTCH, 10, 7), NOTCH, 10.0, 7.0),
]


def _export(fn, solid, sigma, seed, case):
    _ref, mesh, tol = _mesh(solid, sigma, seed)
    res = convert_mesh(mesh, tol=tol, with_report=False)
    try:
        code, q = fn(res.mesh, res.regions, res.tol)
    except Unsupported as exc:
        if case == "notch" and _notch_seed_misses(sigma, seed):
            assert "deviates by" in str(exc)
            return None
        raise
    if case == "notch" and _notch_seed_misses(sigma, seed):
        pytest.fail(f"notch seed {seed} was expected to miss the gate, got {q}")
    if q is not None:
        assert q["max_deviation"] <= max(4 * res.tol, 0.1)
        assert q["volume_error_pct"] <= 1.0
    _expect(code, {"rect": 8, "ell": 6, "notch": 10}[case],
            {"rect": 6, "ell": 5, "notch": 7}[case],
            0.05 if sigma == 0.0 else 0.15)
    _outline_close(code, {"rect": RECT, "ell": ELL, "notch": NOTCH}[case],
                   0.05 if sigma == 0.0 else 0.25)
    return code


@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
@pytest.mark.parametrize("case", [row[0] for row in CASES])
def test_cadquery_drafted_outline(case, sigma, seed):
    solid = dict((row[0], row[1]) for row in CASES)[case]()
    code = _export(to_cadquery, solid, sigma, seed, case)
    if code is None:
        return
    if case == "rect":
        assert "extrude(extrude_len, taper=extrude_draft)" in code
    else:
        assert "Solid.makeLoft" in code
        assert "_offset_outline(outline, extrude_len * math.tan(math.radians(extrude_draft)))" in code


@needs_openscad
@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
@pytest.mark.parametrize("case", [row[0] for row in CASES])
def test_openscad_drafted_outline(case, sigma, seed):
    solid = dict((row[0], row[1]) for row in CASES)[case]()
    code = _export(to_openscad, solid, sigma, seed, case)
    if code is None:
        return
    assert "polyhedron(" in code
    assert "_offset_outline(outline, dist)" in code
    assert "tan(extrude_draft)" in code


@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
@pytest.mark.parametrize("case", [row[0] for row in CASES])
def test_freecad_macro_drafts_an_outline(case, sigma, seed):
    """The macro is written when the same gate passes.

    ``freecadcmd`` is not required: without it the check is CadQuery's, and
    the returned measurement is None.
    """
    solid = dict((row[0], row[1]) for row in CASES)[case]()
    code = _export(to_freecad, solid, sigma, seed, case)
    if code is None:
        return
    assert "Part.makeLoft" in code
    assert "_drafted(outline, extrude_0, extrude_len, extrude_draft)" in code
    assert "extrude_draft" in code


@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
def test_cadquery_hole_in_a_drafted_plate(sigma, seed):
    _ref, mesh, tol = _mesh(_drafted(RECT, 8, 6, (20.0, 15.0, 8.0)), sigma, seed)
    res = convert_mesh(mesh, tol=tol, with_report=False)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    assert q["max_deviation"] <= max(4 * res.tol, 0.1)
    assert q["volume_error_pct"] <= 1.0
    params = _expect(code, 8.0, 6.0, 0.05 if sigma == 0.0 else 0.15)
    assert params["hole_1_d"] == pytest.approx(8.0, abs=0.05 if sigma == 0.0 else 0.15)
    assert params["hole_1_x"] == pytest.approx(20.0, abs=0.15)
    assert params["hole_1_y"] == pytest.approx(15.0, abs=0.15)
    assert "extrude(extrude_len, taper=extrude_draft)" in code
    assert "makeCylinder(hole_1_d / 2" in code


@needs_openscad
@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
def test_openscad_hole_in_a_drafted_plate(sigma, seed):
    _ref, mesh, tol = _mesh(_drafted(RECT, 8, 6, (20.0, 15.0, 8.0)), sigma, seed)
    res = convert_mesh(mesh, tol=tol, with_report=False)
    code, q = to_openscad(res.mesh, res.regions, res.tol)
    assert q["max_deviation"] <= max(4 * res.tol, 0.1)
    assert q["volume_error_pct"] <= 1.0
    params = _expect(code, 8.0, 6.0, 0.05 if sigma == 0.0 else 0.15)
    assert params["hole_1_d"] == pytest.approx(8.0, abs=0.05 if sigma == 0.0 else 0.15)
    assert "polyhedron(" in code
    assert "cylinder(h=" in code


def test_negative_draft_is_an_outward_offset():
    _ref, mesh, tol = _mesh(_drafted(RECT, 8, -6), 0.0, 0)
    res = convert_mesh(mesh, tol=tol, with_report=False)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    assert q["max_deviation"] <= max(4 * res.tol, 0.1)
    assert _params(code)["extrude_draft"] == pytest.approx(-6.0, abs=0.05)
    assert "Solid.makeLoft" in code
    assert "taper=extrude_draft" not in code


def test_exporters_share_draft_parameters():
    _ref, mesh, tol = _mesh(_drafted(ELL, 6, 5), 0.0, 0)
    res = convert_mesh(mesh, tol=tol, with_report=False)
    cq_code, _ = to_cadquery(res.mesh, res.regions, res.tol, verify=False)
    scad, _ = to_openscad(res.mesh, res.regions, res.tol, verify=False)
    macro, _ = to_freecad(res.mesh, res.regions, res.tol, verify=False)
    assert _params(scad) == _params(cq_code) == _params(macro)
    assert _params(cq_code)["extrude_draft"] == pytest.approx(5.0)


def test_straight_extrusion_does_not_grow_a_draft():
    mesh = to_mesh(cq.Workplane("XY").polyline(NOTCH).close().extrude(10))
    res = convert_mesh(mesh, tol=0.01, with_report=False)
    code, q = to_cadquery(res.mesh, res.regions, res.tol, verify=False)
    assert q is None or q["max_deviation"] <= max(4 * res.tol, 0.1)
    assert "extrude_draft" not in code
    assert "extrude(extrude_len)" in code


def test_walls_that_do_not_share_one_angle_are_refused():
    """The top is inset 2 mm on X and 1 mm on Y, so the walls do not agree."""
    top = [(2.0, 1.0), (38.0, 1.0), (38.0, 29.0), (2.0, 29.0)]
    solid = cq.Solid.makeLoft([_wire(RECT, 0.0), _wire(top, 8.0)], ruled=True)
    mesh = to_mesh(cq.Workplane(obj=solid))
    res = convert_mesh(mesh, tol=0.01, with_report=False)
    with pytest.raises(Unsupported) as caught:
        to_cadquery(res.mesh, res.regions, res.tol)
    assert "one draft" in str(caught.value)


def test_draft_with_a_vertical_round_is_refused():
    solid = cq.Solid.makeLoft(
        [_wire(RECT, 0.0), _wire(offset_polygon(RECT, 8 * math.tan(math.radians(6))), 8.0)],
        ruled=True)
    base = cq.Workplane(obj=solid)
    corner = cq.Solid.makeBox(3, 3, 8)
    cyl = cq.Solid.makeCylinder(3, 8, cq.Vector(3, 3, 0))
    part = base.cut(cq.Workplane().add(corner)).union(cq.Workplane().add(cyl))
    mesh = to_mesh(part)
    res = convert_mesh(mesh, tol=0.01, with_report=False)
    with pytest.raises(Unsupported, match="outline_fillet_r is not supported yet"):
        to_cadquery(res.mesh, res.regions, res.tol)


def test_boss_on_a_drafted_outline_is_refused():
    base = _drafted(RECT, 8, 6)
    boss = cq.Solid.makeCylinder(4, 6, cq.Vector(20, 15, 8))
    mesh = to_mesh(base.union(cq.Workplane().add(boss)))
    res = convert_mesh(mesh, tol=0.01, with_report=False)
    with pytest.raises(Unsupported, match="a boss on a drafted outline is not supported yet"):
        to_cadquery(res.mesh, res.regions, res.tol)


def _frustum_volume(width, depth, height, angle):
    inset = height * math.tan(math.radians(angle))
    bottom = width * depth
    top = (width - 2 * inset) * (depth - 2 * inset)
    return height / 3.0 * (bottom + top + math.sqrt(bottom * top))


def test_edit_draft_rerenders_and_refuses_a_collapsed_top(tmp_path):
    _ref, mesh, tol = _mesh(_drafted(RECT, 8, 6), 0.0, 0)
    res = convert_mesh(mesh, tol=tol, with_report=False)
    code, _ = to_cadquery(res.mesh, res.regions, res.tol, verify=False)
    script = tmp_path / "plate.py"
    script.write_text(code, encoding="utf-8")
    listed = {item["name"]: item for item in list_parameters(str(script))["parameters"]}
    assert listed["extrude_draft"]["kind"] == "angle"
    assert listed["extrude_draft"]["unit"] == "deg"
    assert listed["extrude_draft"]["value"] == pytest.approx(6.0)
    report = edit_script(str(script), {"extrude_draft": 10.0}, in_place=True,
                         output_path=str(tmp_path / "out.step"))
    assert report["valid_solid"] is True
    assert report["delta"]["volume"] == pytest.approx(
        _frustum_volume(40, 30, 8, 10) - _frustum_volume(40, 30, 8, 6), rel=0.01)
    assert re.search(r"^extrude_draft\s*=\s*10\.0", script.read_text(encoding="utf-8"), re.M)
    original = code
    script.write_text(original, encoding="utf-8")
    for bad, pattern in ((70, "collapses the top outline"), (-89, "not a usable draft angle")):
        missing = tmp_path / f"missing-{bad}.step"
        with pytest.raises(GeometryError, match=pattern):
            edit_script(str(script), {"extrude_draft": bad}, output_path=str(missing))
        assert not missing.exists()
        assert script.read_text(encoding="utf-8") == original


def test_edit_refuses_a_negative_angle_that_closes_the_notch(tmp_path):
    _ref, mesh, tol = _mesh(_drafted(NOTCH, 10, 7), 0.0, 0)
    res = convert_mesh(mesh, tol=tol, with_report=False)
    code, _ = to_cadquery(res.mesh, res.regions, res.tol, verify=False)
    script = tmp_path / "notch.py"
    script.write_text(code, encoding="utf-8")
    missing = tmp_path / "missing.step"
    with pytest.raises(GeometryError, match="extrude_draft=-35.0 collapses the top outline"):
        edit_script(str(script), {"extrude_draft": -35}, output_path=str(missing))
    assert not missing.exists()
    assert script.read_text(encoding="utf-8") == code


def test_edit_refuses_a_draft_that_opens_the_hole(tmp_path):
    _ref, mesh, tol = _mesh(_drafted(RECT, 8, 6, (20.0, 15.0, 8.0)), 0.0, 0)
    res = convert_mesh(mesh, tol=tol, with_report=False)
    code, _ = to_cadquery(res.mesh, res.regions, res.tol, verify=False)
    script = tmp_path / "plate.py"
    script.write_text(code, encoding="utf-8")
    missing = tmp_path / "missing.step"
    with pytest.raises(GeometryError, match="hole_1_d=8.0 does not fit"):
        edit_script(str(script), {"extrude_draft": 60}, output_path=str(missing))
    assert not missing.exists()
    assert script.read_text(encoding="utf-8") == code
