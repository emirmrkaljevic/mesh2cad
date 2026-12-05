"""A drafted Z extrusion whose vertical corners are rounded.

``outline_fillet_r`` is the radius at the bottom. The top outline is that
rounded outline offset inward by ``extrude_len * tan(extrude_draft)``. A
convex corner at the top has radius ``r - d`` and a concave corner has
``r + d``. The rounds are cones, because the radius changes with height.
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
from mesh2cad.mcp_server import edit_params, list_params  # noqa: E402
from mesh2cad.openscad_code import to_openscad  # noqa: E402
from mesh2cad.parametric import Unsupported  # noqa: E402
from mesh2cad.params import GeometryError, edit_script, list_parameters  # noqa: E402
from parts import to_mesh  # noqa: E402

needs_openscad = pytest.mark.skipif(shutil.which("openscad") is None, reason="openscad is not installed")

RECT = [(0.0, 0.0), (40.0, 0.0), (40.0, 30.0), (0.0, 30.0)]
# Sharp corners of the T, the same plate the outline-fillet tests use.
TEE = [(16.0, 0.0), (34.0, 0.0), (34.0, 28.0), (50.0, 28.0),
       (50.0, 42.0), (0.0, 42.0), (0.0, 28.0), (16.0, 28.0)]


def _turn(prev, corner, nxt):
    din = (corner[0] - prev[0], corner[1] - prev[1])
    dout = (nxt[0] - corner[0], nxt[1] - corner[1])
    lin, lout = math.hypot(*din), math.hypot(*dout)
    din = (din[0] / lin, din[1] / lin)
    dout = (dout[0] / lout, dout[1] / lout)
    cross = din[0] * dout[1] - din[1] * dout[0]
    dot = din[0] * dout[0] + din[1] * dout[1]
    return math.atan2(cross, max(-1.0, min(1.0, dot)))


def _frame(prev, corner, nxt, radius):
    din = (corner[0] - prev[0], corner[1] - prev[1])
    dout = (nxt[0] - corner[0], nxt[1] - corner[1])
    lin, lout = math.hypot(*din), math.hypot(*dout)
    din = (din[0] / lin, din[1] / lin)
    dout = (dout[0] / lout, dout[1] / lout)
    theta = _turn(prev, corner, nxt)
    half = abs(theta) / 2.0
    bis = (-din[1] - dout[1], din[0] + dout[0])
    bl = math.hypot(*bis)
    sign = 1.0 if theta > 0.0 else -1.0
    ux, uy = sign * bis[0] / bl, sign * bis[1] / bl
    centre = radius / math.sin(half)
    tang = radius / math.tan(half)
    t0 = (corner[0] - din[0] * tang, corner[1] - din[1] * tang)
    t1 = (corner[0] + dout[0] * tang, corner[1] + dout[1] * tang)
    center = (corner[0] + centre * ux, corner[1] + centre * uy)
    return t0, t1, center, theta


def _wire(pts, radii, z):
    n = len(pts)
    frames = [_frame(pts[i - 1], pts[i], pts[(i + 1) % n], radii[i]) for i in range(n)]
    edges = []
    for i in range(n):
        t0, t1, center, theta = frames[i]
        prev = frames[i - 1][1]
        if math.hypot(prev[0] - t0[0], prev[1] - t0[1]) > 1e-6:
            edges.append(cq.Edge.makeLine(cq.Vector(*prev, z), cq.Vector(*t0, z)))
        a0 = math.atan2(t0[1] - center[1], t0[0] - center[0])
        mid_a = a0 + theta / 2.0
        radius = radii[i]
        mid = (center[0] + radius * math.cos(mid_a), center[1] + radius * math.sin(mid_a))
        edges.append(cq.Edge.makeThreePointArc(
            cq.Vector(*t0, z), cq.Vector(*mid, z), cq.Vector(*t1, z)))
    return cq.Wire.assembleEdges(edges)


def _top_radii(outline, radius, dist):
    radii = []
    n = len(outline)
    for i, corner in enumerate(outline):
        theta = _turn(outline[i - 1], corner, outline[(i + 1) % n])
        radii.append(radius - dist if theta > 0.0 else radius + dist)
    return radii


def drafted_fillet(outline, radius, height, angle, hole=None):
    """Loft of the rounded bottom onto the offset rounded top."""
    dist = height * math.tan(math.radians(angle))
    top = offset_polygon(outline, dist)
    solid = cq.Solid.makeLoft([
        _wire(outline, [radius] * len(outline), 0.0),
        _wire(top, _top_radii(outline, radius, dist), height),
    ], ruled=True)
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


def _expect(code, length, angle, radius, outline, near, slack):
    params = _params(code)
    assert params["extrude_len"] == pytest.approx(length, abs=near)
    assert params["extrude_draft"] == pytest.approx(angle, abs=0.5)
    assert params["outline_fillet_r"] == pytest.approx(radius, abs=near)
    assert "base_x" not in params
    assert "fillet_r" not in params
    got = _point_block(code, "outline")
    assert len(got) == len(outline)
    for point in outline:
        assert any(abs(point[0] - x) <= slack and abs(point[1] - y) <= slack for x, y in got)
    return params


def _export(fn, solid, sigma, seed, length, angle, radius, outline, allow_refusal=False):
    _ref, mesh, tol = _mesh(solid, sigma, seed)
    res = convert_mesh(mesh, tol=tol, with_report=False)
    try:
        code, q = fn(res.mesh, res.regions, res.tol)
    except Unsupported:
        if allow_refusal and sigma > 0.0:
            return None
        raise
    if q is not None:
        assert q["max_deviation"] <= max(4 * res.tol, 0.1)
        assert q["volume_error_pct"] <= 1.0
    near = 0.05 if sigma == 0.0 else 0.2
    slack = 0.05 if sigma == 0.0 else 0.35
    _expect(code, length, angle, radius, outline, near, slack)
    return code


CASES = [
    ("rect", lambda: drafted_fillet(RECT, 3.0, 8.0, 5.0), RECT, 8.0, 5.0, 3.0),
    ("tee", lambda: drafted_fillet(TEE, 3.0, 6.0, 5.0), TEE, 6.0, 5.0, 3.0),
]


@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
@pytest.mark.parametrize("case", [row[0] for row in CASES])
def test_cadquery_drafted_fillet(case, sigma, seed):
    row = {item[0]: item for item in CASES}[case]
    # The T at 0.05 mm is not one drafted fillet on these seeds. A refusal is kept.
    code = _export(to_cadquery, row[1](), sigma, seed, row[3], row[4], row[5], row[2],
                   allow_refusal=(case == "tee"))
    if code is None:
        return
    assert "_drafted_fillet(" in code
    assert "taper=extrude_draft" not in code
    assert 'edges("|Z").fillet(outline_fillet_r)' not in code


@needs_openscad
@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
@pytest.mark.parametrize("case", [row[0] for row in CASES])
def test_openscad_drafted_fillet(case, sigma, seed):
    row = {item[0]: item for item in CASES}[case]
    code = _export(to_openscad, row[1](), sigma, seed, row[3], row[4], row[5], row[2],
                   allow_refusal=(case == "tee"))
    if code is None:
        return
    assert "_drafted_fillet();" in code
    assert "_df_loop(" in code
    assert "offset(r=outline_fillet_r)" not in code


@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
@pytest.mark.parametrize("case", [row[0] for row in CASES])
def test_freecad_macro_drafts_a_filleted_outline(case, sigma, seed):
    """The macro is written when the same gate passes.

    ``freecadcmd`` is not required: without it the check is CadQuery's, and
    the returned measurement is None.
    """
    row = {item[0]: item for item in CASES}[case]
    code = _export(to_freecad, row[1](), sigma, seed, row[3], row[4], row[5], row[2],
                   allow_refusal=(case == "tee"))
    if code is None:
        return
    assert "_drafted_fillet(outline, outline_fillet_r" in code
    assert "Part.makeLoft" in code
    assert "makeFillet(outline_fillet_r" not in code


def test_negative_draft_grows_the_convex_radius():
    _ref, mesh, tol = _mesh(drafted_fillet(RECT, 3.0, 8.0, -5.0), 0.0, 0)
    res = convert_mesh(mesh, tol=tol, with_report=False)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    assert q["max_deviation"] <= max(4 * res.tol, 0.1)
    assert q["volume_error_pct"] <= 1.0
    params = _expect(code, 8.0, -5.0, 3.0, RECT, 0.05, 0.05)
    assert params["extrude_draft"] < 0.0
    assert "_drafted_fillet(" in code


@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
def test_cadquery_hole_in_a_drafted_filleted_plate(sigma, seed):
    solid = drafted_fillet(RECT, 3.0, 8.0, 5.0, (20.0, 15.0, 8.0))
    code = _export(to_cadquery, solid, sigma, seed, 8.0, 5.0, 3.0, RECT, allow_refusal=True)
    if code is None:
        return
    near = 0.05 if sigma == 0.0 else 0.2
    params = _params(code)
    assert params["hole_1_d"] == pytest.approx(8.0, abs=near)
    assert params["hole_1_x"] == pytest.approx(20.0, abs=0.2)
    assert params["hole_1_y"] == pytest.approx(15.0, abs=0.2)
    assert "makeCylinder(hole_1_d / 2" in code


@needs_openscad
@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
def test_openscad_hole_in_a_drafted_filleted_plate(sigma, seed):
    solid = drafted_fillet(RECT, 3.0, 8.0, 5.0, (20.0, 15.0, 8.0))
    code = _export(to_openscad, solid, sigma, seed, 8.0, 5.0, 3.0, RECT, allow_refusal=True)
    if code is None:
        return
    near = 0.05 if sigma == 0.0 else 0.2
    assert _params(code)["hole_1_d"] == pytest.approx(8.0, abs=near)
    assert "cylinder(h=" in code


def test_edit_refuses_a_convex_top_radius_of_zero_or_less(tmp_path):
    _ref, mesh, tol = _mesh(drafted_fillet(RECT, 3.0, 8.0, 5.0), 0.0, 0)
    res = convert_mesh(mesh, tol=tol, with_report=False)
    code, _q = to_cadquery(res.mesh, res.regions, res.tol, verify=False)
    script = tmp_path / "plate.py"
    script.write_text(code, encoding="utf-8")
    listed = {item["name"]: item for item in list_parameters(str(script))["parameters"]}
    assert listed["extrude_draft"]["kind"] == "angle"
    assert listed["extrude_draft"]["unit"] == "deg"
    assert listed["outline_fillet_r"]["kind"] == "radius"
    assert listed["outline_fillet_r"]["unit"] == "mm"
    # 8 * tan(21°) is about 3.07, past the bottom radius, and the 30 mm side
    # has not closed yet.
    missing = tmp_path / "missing.step"
    with pytest.raises(GeometryError, match="convex top radius of 0 or less"):
        edit_script(str(script), {"extrude_draft": 21}, output_path=str(missing))
    assert not missing.exists()
    assert script.read_text(encoding="utf-8") == code
    with pytest.raises(GeometryError, match="convex top radius of 0 or less"):
        edit_script(str(script), {"outline_fillet_r": 0.5}, output_path=str(missing))
    assert not missing.exists()
    assert script.read_text(encoding="utf-8") == code


def test_edit_refuses_a_concave_top_radius_of_zero_or_less(tmp_path):
    _ref, mesh, tol = _mesh(drafted_fillet(TEE, 3.0, 6.0, 5.0), 0.0, 0)
    res = convert_mesh(mesh, tol=tol, with_report=False)
    code, _q = to_cadquery(res.mesh, res.regions, res.tol, verify=False)
    script = tmp_path / "tee.py"
    script.write_text(code, encoding="utf-8")
    # 6 * tan(30°) is about 3.46, so a concave corner at the top is below 0.
    missing = tmp_path / "missing.step"
    with pytest.raises(GeometryError, match="concave top radius of 0 or less"):
        edit_script(str(script), {"extrude_draft": -30}, output_path=str(missing))
    assert not missing.exists()
    assert script.read_text(encoding="utf-8") == code


def test_edit_draft_on_a_filleted_plate_rerenders(tmp_path):
    _ref, mesh, tol = _mesh(drafted_fillet(RECT, 3.0, 8.0, 5.0), 0.0, 0)
    res = convert_mesh(mesh, tol=tol, with_report=False)
    code, _q = to_cadquery(res.mesh, res.regions, res.tol, verify=False)
    script = tmp_path / "plate.py"
    script.write_text(code, encoding="utf-8")
    report = edit_script(str(script), {"extrude_draft": 8.0}, in_place=True,
                         output_path=str(tmp_path / "out.step"))
    assert report["valid_solid"] is True
    assert report["delta"]["volume"] < 0.0
    assert re.search(r"^extrude_draft\s*=\s*8\.0", script.read_text(encoding="utf-8"), re.M)
    assert re.search(r"^outline_fillet_r\s*=", script.read_text(encoding="utf-8"), re.M)


def test_mcp_lists_and_refuses_the_combination(tmp_path):
    _ref, mesh, tol = _mesh(drafted_fillet(RECT, 3.0, 8.0, 5.0), 0.0, 0)
    res = convert_mesh(mesh, tol=tol, with_report=False)
    code, _q = to_cadquery(res.mesh, res.regions, res.tol, verify=False)
    script = tmp_path / "plate.py"
    script.write_text(code, encoding="utf-8")
    listed = {item["name"]: item for item in list_params(str(script))["parameters"]}
    assert listed["extrude_draft"]["kind"] == "angle"
    assert listed["outline_fillet_r"]["kind"] == "radius"
    missing = tmp_path / "missing.step"
    refused = edit_params(str(script), {"extrude_draft": 21}, output_path=str(missing))
    assert "convex top radius of 0 or less" in refused["error"]
    assert not missing.exists()
    assert script.read_text(encoding="utf-8") == code


def test_straight_draft_does_not_grow_a_fillet():
    """A drafted plate with sharp corners stays on extrude_draft alone."""
    dist = 8.0 * math.tan(math.radians(6.0))
    top = offset_polygon(RECT, dist)
    solid = cq.Solid.makeLoft([
        cq.Workplane("XY").polyline(RECT).close().wires().val(),
        cq.Workplane("XY", origin=(0, 0, 8)).polyline(top).close().wires().val(),
    ], ruled=True)
    mesh = to_mesh(cq.Workplane(obj=solid))
    res = convert_mesh(mesh, tol=0.01, with_report=False)
    code, _q = to_cadquery(res.mesh, res.regions, res.tol, verify=False)
    assert "extrude_draft" in code
    assert "outline_fillet_r" not in code


def test_cylinder_round_on_a_draft_stays_refused():
    """A constant-radius cylinder is not the cone a drafted corner sweeps."""
    dist = 8.0 * math.tan(math.radians(6.0))
    solid = cq.Solid.makeLoft([
        cq.Workplane("XY").polyline(RECT).close().wires().val(),
        cq.Workplane("XY", origin=(0, 0, 8)).polyline(offset_polygon(RECT, dist)).close().wires().val(),
    ], ruled=True)
    base = cq.Workplane(obj=solid)
    corner = cq.Solid.makeBox(3, 3, 8)
    cyl = cq.Solid.makeCylinder(3, 8, cq.Vector(3, 3, 0))
    part = base.cut(cq.Workplane().add(corner)).union(cq.Workplane().add(cyl))
    mesh = to_mesh(part)
    res = convert_mesh(mesh, tol=0.01, with_report=False)
    with pytest.raises(Unsupported, match="outline_fillet_r is not supported yet"):
        to_cadquery(res.mesh, res.regions, res.tol)
