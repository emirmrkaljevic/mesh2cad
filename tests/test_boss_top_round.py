"""Round on the free end of a straight round Z boss, as boss_N_top_r.

A 60×40×6 plate carries an Ø12 boss, 8 mm tall, with a 1.5 mm round on the
free end. The same boss with a hole through it, and with a fillet at the base
as well, stays inside the usual script gate. A cone frustum with that round
is covered in test_tapered_boss_round.py.
"""
import re

import cadquery as cq
import pytest

from marks import sweep

from mesh2cad.cadquery_code import run_script, to_cadquery
from mesh2cad.convert import convert_mesh
from mesh2cad.freecad_code import to_freecad
from mesh2cad.io import add_noise
from mesh2cad.openscad_code import openscad_bin, to_openscad
from mesh2cad.parametric import Unsupported
from mesh2cad.params import GeometryError, edit_script, list_parameters
from parts import filleted_boss, to_mesh

needs_openscad = pytest.mark.skipif(openscad_bin() is None, reason="openscad is not installed")

# Measured misses of the deviation gate. The other seeds of these sweeps pass.
REFUSED = {
    ("top", 0.05, 1),
    ("hole", 0.05, 0),
    ("hole", 0.05, 1),
    ("hole", 0.05, 2),
}


def _boss(hole=0.0, base_r=0.0, top_r=1.5, frustum=False):
    """60×40×6 plate, boss Ø12 × 8 mm. The box is centered, so the top is z=3."""
    plate = cq.Workplane().box(60, 40, 6)
    if frustum:
        cone = cq.Solid.makeCone(6.0, 4.0, 8.0, cq.Vector(0, 0, 3), cq.Vector(0, 0, 1))
        part = plate.union(cq.Workplane().add(cone))
        return part.edges(cq.NearestToPointSelector((0, 0, 11))).fillet(1.0)
    part = plate.faces(">Z").workplane().circle(6).extrude(8)
    if base_r:
        part = part.edges(cq.NearestToPointSelector((0, 0, 3))).fillet(base_r)
    if top_r:
        part = part.edges(cq.NearestToPointSelector((0, 0, 11))).fillet(top_r)
    if hole:
        cutter = cq.Solid.makeCylinder(hole / 2.0, 40.0, cq.Vector(0, 0, -15), cq.Vector(0, 0, 1))
        part = part.cut(cq.Workplane().add(cutter))
    return part


def _params(code):
    return {k: float(v) for k, v in re.findall(r"^(\w+)\s*=\s*([-\d.]+)", code, re.M)}


def _fit(wp, sigma, seed):
    ref = to_mesh(wp)
    tol = max(sigma, 0.01)
    mesh = add_noise(ref, sigma, seed) if sigma else ref
    res = convert_mesh(mesh, tol=tol, with_report=False)
    return ref, res


CASES = (
    ("top", dict()),
    ("hole", dict(hole=6.0)),
    ("both", dict(base_r=1.2)),
)


def _case(name):
    spec = dict(CASES)[name]
    return _boss(**spec)


@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
@pytest.mark.parametrize("name", ["top", "hole", "both"])
def test_cadquery_names_the_free_end_round(name, sigma, seed):
    _ref, res = _fit(_case(name), sigma, seed)
    if (name, sigma, seed) in REFUSED:
        with pytest.raises(Unsupported, match="deviates by"):
            to_cadquery(res.mesh, res.regions, res.tol)
        return
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    assert q["max_deviation"] <= max(4 * res.tol, 0.1)
    assert q["volume_error_pct"] <= 1.0
    params = _params(code)
    assert "boss_1_top_r" in params
    assert params["boss_1_h"] == pytest.approx(8.0, abs=0.15)
    assert params["boss_1_d"] == pytest.approx(12.0, abs=0.15)
    assert 0.8 <= params["boss_1_top_r"] <= 1.7
    assert "top + boss_1_h" in code
    assert "boss_1_top_r" in code
    if name == "hole":
        assert params["hole_1_d"] == pytest.approx(6.0, abs=0.15)
        assert "base_t + boss_1_h" in code
    if name == "both":
        assert params["boss_1_fillet"] == pytest.approx(1.2, abs=0.15)
    else:
        assert "boss_1_fillet" not in params


@needs_openscad
@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
@pytest.mark.parametrize("name", ["top", "hole", "both"])
def test_openscad_names_the_free_end_round(name, sigma, seed):
    _ref, res = _fit(_case(name), sigma, seed)
    if (name, sigma, seed) in REFUSED:
        with pytest.raises(Unsupported, match="deviates by"):
            to_openscad(res.mesh, res.regions, res.tol)
        return
    code, q = to_openscad(res.mesh, res.regions, res.tol)
    assert q["max_deviation"] <= max(4 * res.tol, 0.1)
    assert q["volume_error_pct"] <= 1.0
    params = _params(code)
    assert 0.8 <= params["boss_1_top_r"] <= 1.7
    assert "circle(r=boss_1_top_r)" in code
    assert "round on the free end of the boss" in code
    if name == "hole":
        assert "base_t + boss_1_h" in code


def test_freecad_macro_fillets_the_free_end():
    _ref, res = _fit(_boss(), 0.0, 0)
    code, _q = to_freecad(res.mesh, res.regions, res.tol, verify=False)
    params = _params(code)
    assert params["boss_1_top_r"] == pytest.approx(1.42, abs=0.05)
    assert "result.makeFillet(boss_1_top_r," in code
    assert "top + boss_1_h" in code


def test_a_base_fillet_alone_does_not_grow_a_top_round():
    ref = to_mesh(filleted_boss())
    res = convert_mesh(ref, tol=0.01, with_report=False)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    assert q["max_deviation"] <= max(4 * res.tol, 0.1)
    params = _params(code)
    assert "boss_1_fillet" in params
    assert "boss_1_top_r" not in params


def test_a_frustum_with_a_free_end_round_is_named():
    _ref, res = _fit(_boss(frustum=True, top_r=0.0), 0.0, 0)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    assert q["max_deviation"] <= max(4 * res.tol, 0.1)
    params = _params(code)
    assert "boss_1_top_r" in params
    assert "boss_1_top_d" in params


def _script(tmp_path, wp, name="plate.py"):
    _ref, res = _fit(wp, 0.0, 0)
    code, _q = to_cadquery(res.mesh, res.regions, res.tol)
    script = tmp_path / name
    script.write_text(code, encoding="utf-8")
    return script


def test_edit_refuses_a_top_round_that_does_not_fit(tmp_path):
    script = _script(tmp_path, _boss())
    listed = {p["name"]: p for p in list_parameters(str(script))["parameters"]}
    assert listed["boss_1_top_r"]["kind"] == "radius"
    assert listed["boss_1_top_r"]["unit"] == "mm"
    assert listed["boss_1_top_r"]["value"] == pytest.approx(1.42, abs=0.05)
    raw = script.read_bytes()
    missing = tmp_path / "no.step"
    for bad in (0, -1, 6, 9):
        with pytest.raises(GeometryError, match="boss_1_top_r"):
            edit_script(str(script), {"boss_1_top_r": bad}, output_path=str(missing))
        assert script.read_bytes() == raw
        assert not missing.exists()


def test_edit_grows_the_free_end_round(tmp_path):
    script = _script(tmp_path, _boss())
    before = run_script(script.read_text(encoding="utf-8"))
    result = edit_script(str(script), {"boss_1_top_r": 2.5}, output_path=str(tmp_path / "out.step"),
                         output_script=str(tmp_path / "edited.py"))
    after = run_script((tmp_path / "edited.py").read_text(encoding="utf-8"))
    # Inside the 1.42 mm round, outside the 2.5 mm round.
    assert bool(before.contains([[5.6, 0.0, 10.4]])[0])
    assert not bool(after.contains([[5.6, 0.0, 10.4]])[0])
    assert before.volume - after.volume == pytest.approx(30.26, abs=0.05)
    assert result["delta"]["volume"] == pytest.approx(-30.26, abs=0.05)
    assert result["valid_solid"] is True
    assert result["changes"][0]["new"] == pytest.approx(2.5)
    edited = (tmp_path / "edited.py").read_text(encoding="utf-8")
    assert re.search(r"^boss_1_top_r\s*=\s*2\.5", edited, re.M)


def test_edit_refuses_rounds_that_meet_inside_the_boss(tmp_path):
    script = _script(tmp_path, _boss(base_r=1.2))
    raw = script.read_bytes()
    missing = tmp_path / "no.step"
    with pytest.raises(GeometryError, match="do not both fit"):
        edit_script(str(script), {"boss_1_top_r": 7}, output_path=str(missing))
    assert script.read_bytes() == raw
    assert not missing.exists()
    with pytest.raises(GeometryError, match="do not both fit"):
        edit_script(str(script), {"boss_1_fillet": 7}, output_path=str(missing))
    assert script.read_bytes() == raw


def test_mcp_lists_and_refuses_the_free_end_round(tmp_path):
    pytest.importorskip("mcp")
    from mesh2cad.mcp_server import edit_params, list_params

    script = _script(tmp_path, _boss())
    listed = {item["name"]: item for item in list_params(str(script))["parameters"]}
    assert listed["boss_1_top_r"]["kind"] == "radius"
    assert listed["boss_1_top_r"]["unit"] == "mm"
    raw = script.read_bytes()
    refused = edit_params(str(script), {"boss_1_top_r": 0})
    assert "error" in refused and "boss_1_top_r" in refused["error"]
    assert script.read_bytes() == raw
    refused = edit_params(str(script), {"boss_1_top_r": 6})
    assert "error" in refused and "half of boss_1_d" in refused["error"]
    assert script.read_bytes() == raw
    refused = edit_params(str(script), {"boss_1_top_r": 9})
    assert "error" in refused and "half of boss_1_d" in refused["error"]
    assert script.read_bytes() == raw
    # Taller than the boss, still under half the diameter: shorten the boss first.
    refused = edit_params(str(script), {"boss_1_h": 3, "boss_1_top_r": 3.5})
    assert "error" in refused and "greater than the boss height" in refused["error"]
    assert script.read_bytes() == raw
    edited = edit_params(str(script), {"boss_1_top_r": 2.5}, str(tmp_path / "out.step"))
    assert "error" not in edited
    assert edited["valid_solid"] is True
    assert re.search(r"^boss_1_top_r\s*=\s*2\.5", script.read_text(encoding="utf-8"), re.M)
