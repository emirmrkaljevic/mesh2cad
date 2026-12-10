"""Blind obround slots on a Z-up plate, as slot_N_depth.

Depth is measured from the face the slot opens on to the flat floor.
A through slot keeps slot_N_len / slot_N_w / slot_N_x / slot_N_y /
slot_N_angle and does not grow a depth. Ends of different diameters are
not averaged into one slot.
"""
import math
import re

import pytest

from marks import sweep

pytest.importorskip("cadquery")
import cadquery as cq  # noqa: E402

from mesh2cad.cadquery_code import run_script, to_cadquery  # noqa: E402
from mesh2cad.cli import main  # noqa: E402
from mesh2cad.convert import convert_mesh  # noqa: E402
from mesh2cad.freecad_code import to_freecad  # noqa: E402
from mesh2cad.io import add_noise  # noqa: E402
from mesh2cad.openscad_code import to_openscad  # noqa: E402
from mesh2cad.parametric import Unsupported  # noqa: E402
from mesh2cad.params import GeometryError, edit_script, list_parameters  # noqa: E402
from parts import to_mesh  # noqa: E402


def _obround(length, width, angle, x, y, depth, z0):
    """Cutter for one stadium. ``length`` is the centre distance."""
    radius = width / 2.0
    ang = math.radians(angle)
    dx = (length / 2.0) * math.cos(ang)
    dy = (length / 2.0) * math.sin(ang)
    c1 = cq.Solid.makeCylinder(radius, depth, cq.Vector(x - dx, y - dy, z0), cq.Vector(0, 0, 1))
    c2 = cq.Solid.makeCylinder(radius, depth, cq.Vector(x + dx, y + dy, z0), cq.Vector(0, 0, 1))
    ca, sa = math.cos(ang), math.sin(ang)
    px, py = -sa * radius, ca * radius
    pts = [
        (x - dx + px, y - dy + py),
        (x + dx + px, y + dy + py),
        (x + dx - px, y + dy - py),
        (x - dx - px, y - dy - py),
    ]
    bar = cq.Workplane("XY", origin=(0, 0, z0)).polyline(pts).close().extrude(depth).val()
    return c1, c2, bar


def _plate(length, width, angle, x, y, depth, opening, thick=6.0):
    """60 x 40 x thick plate. ``depth`` is from the opening face to the floor."""
    part = cq.Workplane().box(60, 40, thick).val()
    if opening == "top":
        z0, height = thick / 2.0 - depth, depth + 1.0
    elif opening == "bottom":
        z0, height = -thick / 2.0 - 1.0, depth + 1.0
    else:
        z0, height = -thick / 2.0 - 2.0, thick + 4.0
    for solid in _obround(length, width, angle, x, y, height, z0):
        part = part.cut(solid)
    return cq.Workplane(obj=part)


def _params(code):
    return {k: float(v) for k, v in re.findall(r"^(\w+)\s*=\s*([-\d.]+)", code, re.M)}


def _slot_area(length, width):
    radius = width / 2.0
    return length * width + math.pi * radius * radius


def _export(wp, sigma=0.0, seed=0):
    ref = to_mesh(wp)
    tol = max(sigma, 0.01)
    mesh = add_noise(ref, sigma, seed=seed) if sigma else ref
    res = convert_mesh(mesh, tol=tol, with_report=False)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    return ref, res, code, q


def _expect_slot(code, q, res, length, width, angle, x, y, depth, opening):
    limit = max(4 * res.tol, 0.1)
    assert q["max_deviation"] <= limit
    assert q["volume_error_pct"] <= 1.0
    params = _params(code)
    # Noisy ends move by about the noise. A clean mesh is exact.
    tol = 0.05 if res.tol <= 0.01 else max(0.25, 2 * res.tol)
    assert params["slot_1_len"] == pytest.approx(length, abs=tol)
    assert params["slot_1_w"] == pytest.approx(width, abs=tol)
    assert params["slot_1_angle"] == pytest.approx(angle, abs=0.5 if res.tol <= 0.01 else 1.0)
    assert params["slot_1_x"] == pytest.approx(x, abs=tol)
    assert params["slot_1_y"] == pytest.approx(y, abs=tol)
    assert params["slot_1_depth"] == pytest.approx(depth, abs=tol)
    assert "hole_1_d" not in params
    assert "extrude(base_t + 2)" not in code
    assert f"extrude(slot_1_depth + 1)" in code
    if opening == "top":
        assert "top - slot_1_depth" in code
        assert "blind depth from the top face" in code
    else:
        assert "origin=(slot_1_x, slot_1_y, base_z0 - 1)" in code
        assert "top - slot_1_depth" not in code
        assert "blind depth from the bottom face" in code
    return params


def test_top_blind_slot_is_named():
    _ref, res, code, q = _export(_plate(16.0, 6.0, 0.0, 0.0, 0.0, 4.0, "top"))
    _expect_slot(code, q, res, 16.0, 6.0, 0.0, 0.0, 0.0, 4.0, "top")
    solid = run_script(code)
    assert solid.is_watertight
    removed = _slot_area(16.0, 6.0) * 4.0
    assert abs(solid.volume) == pytest.approx(60 * 40 * 6 - removed, rel=0.002)


def test_bottom_blind_slot_is_named():
    _ref, res, code, q = _export(_plate(16.0, 6.0, 0.0, 8.0, -4.0, 4.0, "bottom"))
    _expect_slot(code, q, res, 16.0, 6.0, 0.0, 8.0, -4.0, 4.0, "bottom")
    solid = run_script(code)
    removed = _slot_area(16.0, 6.0) * 4.0
    assert abs(solid.volume) == pytest.approx(60 * 40 * 6 - removed, rel=0.002)


def test_angled_blind_slot_keeps_its_angle():
    _ref, res, code, q = _export(_plate(18.0, 6.0, 30.0, 0.0, 0.0, 4.0, "top"))
    _expect_slot(code, q, res, 18.0, 6.0, 30.0, 0.0, 0.0, 4.0, "top")


def test_shallow_top_slot_on_a_clean_mesh():
    """2.5 mm on a 6 mm plate. The floor is not confused with either face."""
    _ref, res, code, q = _export(_plate(16.0, 6.0, 0.0, 0.0, 0.0, 2.5, "top"))
    _expect_slot(code, q, res, 16.0, 6.0, 0.0, 0.0, 0.0, 2.5, "top")


def test_through_slot_has_no_depth():
    _ref, res, code, q = _export(_plate(20.0, 8.0, 0.0, 0.0, 0.0, 6.0, "through"))
    assert q["max_deviation"] <= 0.1
    params = _params(code)
    assert params["slot_1_len"] == pytest.approx(20.0)
    assert params["slot_1_w"] == pytest.approx(8.0)
    assert params["slot_1_angle"] == pytest.approx(0.0)
    assert "slot_1_depth" not in params
    assert "extrude(base_t + 2)" in code
    assert "slot_1_depth" not in code


def test_other_backends_name_the_blind_depth():
    ref = to_mesh(_plate(16.0, 6.0, 0.0, 0.0, 0.0, 4.0, "top"))
    res = convert_mesh(ref, tol=0.01, with_report=False)
    scad, sq = to_openscad(res.mesh, res.regions, res.tol)
    macro, _fq = to_freecad(res.mesh, res.regions, res.tol)
    for code in (scad, macro):
        params = _params(code)
        assert params["slot_1_len"] == pytest.approx(16.0)
        assert params["slot_1_w"] == pytest.approx(6.0)
        assert params["slot_1_depth"] == pytest.approx(4.0)
        assert "blind depth from the top face" in code
    assert "/* [Slots] */" in scad
    assert "top - slot_1_depth" in scad
    assert "cylinder(h=slot_1_depth + 1, d=slot_1_w);" in scad
    assert "h=base_t + 2" not in scad
    assert sq is not None and sq["max_deviation"] <= 0.1
    bottom = to_mesh(_plate(16.0, 6.0, 0.0, 8.0, -4.0, 4.0, "bottom"))
    bres = convert_mesh(bottom, tol=0.01, with_report=False)
    bscad, bsq = to_openscad(bres.mesh, bres.regions, bres.tol)
    bmacro, _bfq = to_freecad(bres.mesh, bres.regions, bres.tol)
    assert "blind depth from the bottom face" in bscad
    assert "base_z0 - 1" in bscad
    assert "top - slot_1_depth" not in bscad
    assert "top = base_z0 + base_t" not in bscad
    assert bsq is not None and bsq["max_deviation"] <= 0.1
    assert "_slot(slot_1_len, slot_1_w, slot_1_angle, slot_1_x, slot_1_y, top - slot_1_depth, slot_1_depth + 1)" in macro
    assert "_slot(slot_1_len, slot_1_w, slot_1_angle, slot_1_x, slot_1_y, base_z0 - 1, slot_1_depth + 1)" in bmacro


def test_edit_depth_changes_volume_and_refuses_a_breakout(tmp_path, capsys):
    _ref, _res, code, _q = _export(_plate(16.0, 6.0, 0.0, 0.0, 0.0, 4.0, "top"))
    script = tmp_path / "slot.py"
    script.write_text(code, encoding="utf-8")
    listed = list_parameters(str(script))
    by = {p["name"]: p for p in listed["parameters"]}
    assert by["slot_1_depth"]["kind"] == "depth" and by["slot_1_depth"]["unit"] == "mm"
    assert by["slot_1_depth"]["value"] == pytest.approx(4.0)

    deeper = edit_script(
        str(script), {"slot_1_depth": 5},
        output_path=str(tmp_path / "deeper.step"),
        output_script=str(tmp_path / "deeper.py"),
    )
    assert deeper["valid_solid"] is True
    assert deeper["rendered"] is True
    # One millimetre of the stadium, the plan shape stays put.
    assert deeper["before"]["volume"] - deeper["after"]["volume"] == pytest.approx(
        _slot_area(16.0, 6.0), rel=0.02)
    text = (tmp_path / "deeper.py").read_text(encoding="utf-8")
    assert re.search(r"^slot_1_depth\s*=\s*5\.0", text, re.M)
    assert re.search(r"^slot_1_depth\s*=\s*4\.0", script.read_text(encoding="utf-8"), re.M)
    assert run_script(text).is_watertight

    with pytest.raises(GeometryError, match="slot_1_depth=0.0 must be greater than 0"):
        edit_script(str(script), {"slot_1_depth": 0})
    with pytest.raises(GeometryError, match="slot_1_depth=-1.0 must be greater than 0"):
        edit_script(str(script), {"slot_1_depth": -1})
    with pytest.raises(GeometryError, match=r"slot_1_depth=6.0 breaks through the plate \(base_t is 6.0 mm\)"):
        edit_script(str(script), {"slot_1_depth": 6})
    with pytest.raises(GeometryError, match="breaks through the plate"):
        edit_script(str(script), {"slot_1_depth": 8})
    assert re.search(r"^slot_1_depth\s*=\s*4\.0", script.read_text(encoding="utf-8"), re.M)

    assert main(["params", str(script)]) == 0
    assert main(["edit", str(script), "--set", "slot_1_depth=5",
                 "--output-script", str(tmp_path / "cli.py"),
                 "-o", str(tmp_path / "cli.step")]) == 0
    cli = (tmp_path / "cli.py").read_text(encoding="utf-8")
    assert re.search(r"^slot_1_depth\s*=\s*5\.0", cli, re.M)
    assert main(["edit", str(script), "--set", "slot_1_depth=0",
                 "--output-script", str(tmp_path / "no.py")]) == 2
    err = capsys.readouterr().err
    assert "slot_1_depth=0.0 must be greater than 0" in err
    assert not (tmp_path / "no.py").exists()

    pytest.importorskip("mcp")
    from mesh2cad.mcp_server import edit_params, list_params

    names = list_params(str(script))
    assert any(p["name"] == "slot_1_depth" and p["kind"] == "depth" for p in names["parameters"])
    copy = tmp_path / "mcp.py"
    copy.write_text(script.read_text(encoding="utf-8"), encoding="utf-8")
    result = edit_params(str(copy), {"slot_1_depth": "+1"}, str(tmp_path / "mcp.step"))
    assert "error" not in result
    assert result["valid_solid"] is True
    assert result["before"]["volume"] - result["after"]["volume"] == pytest.approx(
        _slot_area(16.0, 6.0), rel=0.02)
    refused = edit_params(str(copy), {"slot_1_depth": "6"}, str(tmp_path / "mcp-no.step"))
    assert "breaks through the plate" in refused["error"]


def test_unequal_blind_ends_are_not_one_slot():
    """A blind stadium whose ends have different diameters is not slot_N_w."""
    part = cq.Workplane().box(60, 40, 6).val()
    z0, depth = -1.0, 5.0
    left = cq.Solid.makeCylinder(3.0, depth, cq.Vector(-8.0, 0.0, z0), cq.Vector(0, 0, 1))
    right = cq.Solid.makeCylinder(5.0, depth, cq.Vector(8.0, 0.0, z0), cq.Vector(0, 0, 1))
    bar = (cq.Workplane("XY", origin=(0, 0, z0))
           .polyline([(-8, 3), (8, 5), (8, -5), (-8, -3)]).close().extrude(depth).val())
    part = part.cut(left).cut(right).cut(bar)
    ref = to_mesh(cq.Workplane(obj=part))
    res = convert_mesh(ref, tol=0.01, with_report=False)
    with pytest.raises(Unsupported) as raised:
        to_cadquery(res.mesh, res.regions, res.tol)
    assert "slot_" not in str(raised.value)


def test_rectangular_pocket_is_not_a_slot():
    """A rectangular pocket stays a cut. It is not rewritten as slot_N_*."""
    part = cq.Workplane().box(60, 40, 6).val()
    cutter = cq.Workplane("XY", origin=(0, 0, -1)).rect(16, 6).extrude(5).val()
    ref = to_mesh(cq.Workplane(obj=part.cut(cutter)))
    res = convert_mesh(ref, tol=0.01, with_report=False)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    assert q["max_deviation"] <= 0.1
    assert q["volume_error_pct"] <= 1.0
    assert "slot_" not in code
    assert "cut_1" in code


@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
def test_shallow_slot_at_005_is_not_a_slot(seed):
    """A 2.5 mm wall is too short: noise glues the end to the wall as a sphere."""
    ref = to_mesh(_plate(16.0, 6.0, 0.0, 0.0, 0.0, 2.5, "top"))
    mesh = add_noise(ref, 0.05, seed=seed)
    res = convert_mesh(mesh, tol=0.05, with_report=False)
    with pytest.raises(Unsupported, match="sphere faces are not supported yet"):
        to_cadquery(res.mesh, res.regions, res.tol)


@pytest.mark.parametrize("kind", ["top", "bottom", "angled"])
@pytest.mark.parametrize("sigma", sweep([0.05]))
@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
def test_blind_slot_survives_noise(kind, sigma, seed):
    specs = {
        "top": (16.0, 6.0, 0.0, 0.0, 0.0, 4.0, "top"),
        "bottom": (16.0, 6.0, 0.0, 8.0, -4.0, 4.0, "bottom"),
        "angled": (18.0, 6.0, 30.0, 0.0, 0.0, 4.0, "top"),
    }
    length, width, angle, x, y, depth, opening = specs[kind]
    ref, res, code, q = _export(_plate(length, width, angle, x, y, depth, opening), sigma=sigma, seed=seed)
    _expect_slot(code, q, res, length, width, angle, x, y, depth, opening)
    solid = run_script(code)
    assert abs(solid.volume) == pytest.approx(abs(ref.volume), rel=0.01)
    scad, sq = to_openscad(res.mesh, res.regions, res.tol)
    assert sq is not None
    assert sq["max_deviation"] <= max(4 * res.tol, 0.1)
    assert sq["volume_error_pct"] <= 1.0
    assert _params(scad)["slot_1_depth"] == pytest.approx(depth, abs=max(0.25, 2 * sigma))
