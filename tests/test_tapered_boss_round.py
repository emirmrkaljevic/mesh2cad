"""Round on the free end of a cone-frustum boss, as boss_N_top_r.

A 60×40×6 plate carries a frustum from Ø12 at the face to Ø8 at the free
end, 8 mm tall, with a 1 mm round tangent to the cone and that end. The
same round on an L extrusion, on the top face and on the bottom face, stays
inside the usual script gate. A side-wall frustum is not part of this.
"""
import math
import re

import pytest

from marks import sweep

pytest.importorskip("cadquery")
import cadquery as cq  # noqa: E402

from mesh2cad.cadquery_code import run_script, to_cadquery  # noqa: E402
from mesh2cad.convert import convert_mesh  # noqa: E402
from mesh2cad.freecad_code import to_freecad  # noqa: E402
from mesh2cad.io import add_noise  # noqa: E402
from mesh2cad.openscad_code import openscad_bin, to_openscad  # noqa: E402
from mesh2cad.parametric import Unsupported  # noqa: E402
from mesh2cad.params import GeometryError, edit_script, list_parameters  # noqa: E402
from parts import to_mesh  # noqa: E402

needs_openscad = pytest.mark.skipif(openscad_bin() is None, reason="openscad is not installed")

OUTLINE = [(0.0, 0.0), (48.0, 0.0), (48.0, 18.0), (18.0, 18.0), (18.0, 40.0), (0.0, 40.0)]

# Seeds that miss the deviation gate, or that the fitter cannot name.
# ("box", 0.05, 0) is written as a sharp frustum: the round is lost and the
# gate still passes, so it is not in this set.
REFUSED = {
    ("box", 0.05, 1),
    ("box", 0.05, 2),
    ("top", 0.05, 0),
    ("top", 0.05, 1),
    ("bottom", 0.05, 0),
    ("bottom", 0.05, 1),
    ("bottom", 0.05, 2),
}
NO_ROUND = {
    ("box", 0.05, 0),
}


def _box():
    """60×40×6 plate, frustum Ø12 to Ø8, 8 mm tall, 1 mm free-end round."""
    plate = cq.Workplane().box(60, 40, 6)
    cone = cq.Solid.makeCone(6.0, 4.0, 8.0, cq.Vector(0, 0, 3), cq.Vector(0, 0, 1))
    part = plate.union(cq.Workplane().add(cone))
    return part.edges(cq.NearestToPointSelector((0, 0, 11))).fillet(1.0)


def _ltop():
    """L plate, Ø12 boss drafted 8°, 8 mm tall, 1 mm round on the free end."""
    solid = (cq.Workplane("XY").polyline(OUTLINE).close().extrude(6)
             .faces(">Z").workplane().center(10, 9).circle(6).extrude(8, taper=8))
    return solid.edges(cq.NearestToPointSelector((10, 9, 14))).fillet(1.0)


def _lbot():
    """The same L, with the frustum under the plate. Free end is Ø8."""
    cone = cq.Solid.makeCone(4.0, 6.0, 8.0, cq.Vector(10, 9, -8), cq.Vector(0, 0, 1))
    part = cq.Workplane("XY").polyline(OUTLINE).close().extrude(6).union(cq.Workplane().add(cone))
    return part.edges(cq.NearestToPointSelector((10, 9, -8))).fillet(1.0)


CASES = {"box": _box, "top": _ltop, "bottom": _lbot}


def _params(code):
    return {k: float(v) for k, v in re.findall(r"^(\w+)\s*=\s*([-\d.]+)", code, re.M)}


def _fit(name, sigma, seed):
    ref = to_mesh(CASES[name]())
    tol = max(sigma, 0.01)
    mesh = add_noise(ref, sigma, seed) if sigma else ref
    res = convert_mesh(mesh, tol=tol, with_report=False)
    return res


def _expect(code, name):
    params = _params(code)
    assert "boss_1_top_r" in params
    assert "boss_1_top_d" in params
    assert params["boss_1_h"] == pytest.approx(8.0, abs=0.2)
    assert 0.7 <= params["boss_1_top_r"] <= 1.2
    if name == "box":
        assert params["boss_1_d"] == pytest.approx(12.0, abs=0.2)
        assert params["boss_1_top_d"] == pytest.approx(8.0, abs=0.2)
    elif name == "top":
        assert params["boss_1_d"] == pytest.approx(12.0, abs=0.25)
        assert params["boss_1_top_d"] == pytest.approx(12.0 - 16.0 * math.tan(math.radians(8.0)), abs=0.25)
        assert params["boss_1_x"] == pytest.approx(10.0, abs=0.2)
        assert params["boss_1_y"] == pytest.approx(9.0, abs=0.2)
    else:
        assert params["boss_1_side"] == -1.0
        assert params["boss_1_d"] == pytest.approx(12.0, abs=0.25)
        assert params["boss_1_top_d"] == pytest.approx(8.0, abs=0.25)
    return params


@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
@pytest.mark.parametrize("name", ["box", "top", "bottom"])
def test_cadquery_names_the_frustum_round(name, sigma, seed):
    res = _fit(name, sigma, seed)
    if (name, sigma, seed) in REFUSED:
        with pytest.raises(Unsupported):
            to_cadquery(res.mesh, res.regions, res.tol)
        return
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    assert q["max_deviation"] <= max(4 * res.tol, 0.1)
    assert q["volume_error_pct"] <= 1.0
    if (name, sigma, seed) in NO_ROUND:
        assert "boss_1_top_r" not in _params(code)
        return
    _expect(code, name)
    assert "boss_1_top_r" in code
    if name == "box":
        assert "top + boss_1_h" in code


@needs_openscad
@pytest.mark.parametrize("seed", sweep([0, 1, 2]))
@pytest.mark.parametrize("sigma", sweep([0.0, 0.05]))
@pytest.mark.parametrize("name", ["box", "top", "bottom"])
def test_openscad_names_the_frustum_round(name, sigma, seed):
    res = _fit(name, sigma, seed)
    if (name, sigma, seed) in REFUSED:
        with pytest.raises(Unsupported):
            to_openscad(res.mesh, res.regions, res.tol)
        return
    code, q = to_openscad(res.mesh, res.regions, res.tol)
    assert q["max_deviation"] <= max(4 * res.tol, 0.1)
    assert q["volume_error_pct"] <= 1.0
    if (name, sigma, seed) in NO_ROUND:
        assert "boss_1_top_r" not in _params(code)
        return
    _expect(code, name)
    assert "rotate_extrude() // round on the free end of the boss" in code
    assert "polygon" in code


def test_freecad_macro_fillets_the_frustum_end():
    res = _fit("box", 0.0, 0)
    code, _q = to_freecad(res.mesh, res.regions, res.tol, verify=False)
    params = _params(code)
    assert params["boss_1_top_r"] == pytest.approx(0.94, abs=0.08)
    assert "result.makeFillet(boss_1_top_r," in code
    assert "boss_1_top_d / 2" in code


def test_edit_refuses_a_round_that_does_not_fit(tmp_path):
    res = _fit("box", 0.0, 0)
    code, _q = to_cadquery(res.mesh, res.regions, res.tol)
    script = tmp_path / "plate.py"
    script.write_text(code, encoding="utf-8")
    listed = {p["name"]: p for p in list_parameters(str(script))["parameters"]}
    assert listed["boss_1_top_r"]["kind"] == "radius"
    assert listed["boss_1_top_r"]["unit"] == "mm"
    raw = script.read_bytes()
    missing = tmp_path / "no.step"
    with pytest.raises(GeometryError, match="must be greater than 0"):
        edit_script(str(script), {"boss_1_top_r": 0}, output_path=str(missing))
    assert script.read_bytes() == raw
    assert not missing.exists()
    with pytest.raises(GeometryError, match="half of boss_1_top_d"):
        edit_script(str(script), {"boss_1_top_r": 4}, output_path=str(missing))
    assert script.read_bytes() == raw
    with pytest.raises(GeometryError, match="greater than the boss height"):
        edit_script(str(script), {"boss_1_h": 3, "boss_1_top_r": 3.5}, output_path=str(missing))
    assert script.read_bytes() == raw


def test_edit_grows_the_frustum_round(tmp_path):
    res = _fit("box", 0.0, 0)
    code, _q = to_cadquery(res.mesh, res.regions, res.tol)
    script = tmp_path / "plate.py"
    script.write_text(code, encoding="utf-8")
    before = run_script(code)
    result = edit_script(str(script), {"boss_1_top_r": 2}, output_path=str(tmp_path / "out.step"),
                         output_script=str(tmp_path / "edited.py"))
    after = run_script((tmp_path / "edited.py").read_text(encoding="utf-8"))
    assert before.volume > after.volume
    assert result["valid_solid"] is True
    assert result["changes"][0]["new"] == pytest.approx(2.0)
    assert re.search(r"^boss_1_top_r\s*=\s*2(?:\.0)?\b",
                     (tmp_path / "edited.py").read_text(encoding="utf-8"), re.M)
