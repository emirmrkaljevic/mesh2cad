"""Z holes that open on the top of a rectangular pad.

A through-hole that runs from the bottom of the plate out through the top of
a pad is the usual `hole_N_d`. Its cutter is `base_t + pad_N_h + 2` long,
so it clears the pad. A blind hole drilled down from the pad top adds
`hole_N_depth`, measured from that pad top. The cutter starts at
`top + pad_N_h - hole_N_depth`.
"""
import re

import pytest

pytest.importorskip("cadquery")
import cadquery as cq  # noqa: E402

from mesh2cad.cadquery_code import to_cadquery  # noqa: E402
from mesh2cad.convert import convert_mesh  # noqa: E402
from mesh2cad.freecad_code import to_freecad  # noqa: E402
from mesh2cad.openscad_code import to_openscad  # noqa: E402
from mesh2cad.params import GeometryError, check_edit, edit_script  # noqa: E402
from mesh2cad.parametric import Unsupported  # noqa: E402
from parts import to_mesh  # noqa: E402


def _params(code):
    return {k: float(v) for k, v in re.findall(r"^(\w+)\s*=\s*([-\d.]+)", code, re.M)}


def _plate():
    return cq.Workplane("XY").box(60, 40, 10, centered=(False, False, False))


def _pad(solid, w=16.0, l=12.0, h=4.0):
    return solid.union(cq.Workplane("XY", origin=(30.0, 20.0, 10)).rect(w, l).extrude(h))


def _through(solid, x=30.0, y=20.0, d=5.0):
    return solid.cut(cq.Workplane("XY", origin=(x, y, -1)).circle(d / 2).extrude(20))


def _blind(solid, floor, d=5.0):
    return solid.cut(cq.Workplane("XY", origin=(30.0, 20.0, floor)).circle(d / 2).extrude(16 - floor))


def _convert(solid):
    mesh = to_mesh(solid)
    return convert_mesh(mesh, tol=0.01, with_report=False)


def _scripts(solid):
    res = _convert(solid)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    scad = to_openscad(res.mesh, res.regions, res.tol)[0]
    macro = to_freecad(res.mesh, res.regions, res.tol)[0]
    return code, scad, macro, q


def test_through_hole_in_a_pad_is_a_pad_and_a_hole():
    code, scad, macro, q = _scripts(_through(_pad(_plate())))
    p = _params(code)
    assert p["pad_1_w"] == pytest.approx(16.0, abs=0.01)
    assert p["pad_1_h"] == pytest.approx(4.0, abs=0.01)
    assert p["hole_1_d"] == pytest.approx(5.0, abs=0.01)
    assert p["hole_1_x"] == pytest.approx(30.0, abs=0.01)
    assert "hole_1_depth" not in p
    if q is not None:
        assert q["max_deviation"] < 0.05
    for text in (code, scad, macro):
        assert "base_t + pad_1_h + 2" in text


def test_two_through_holes_in_one_pad_and_a_hole_beside_it():
    solid = _pad(_plate(), w=24.0, l=16.0)
    solid = _through(_through(solid, x=24.0, d=4.0), x=36.0, d=4.0)
    code, _, _, _ = _scripts(solid)
    assert code.count("base_t + pad_1_h + 2") == 2

    solid = _through(_through(_pad(_plate())), x=52.0, y=8.0, d=4.0)
    code, _, _, _ = _scripts(solid)
    assert code.count("base_t + pad_1_h + 2") == 1
    assert "extrude(base_t + 2)" in code


def test_through_hole_in_a_pad_on_a_plate_with_rounded_corners():
    plate = _plate().edges("|Z").fillet(5)
    code, _, _, _ = _scripts(_through(_pad(plate)))
    p = _params(code)
    assert p["fillet_r"] == pytest.approx(5.0, abs=0.01)
    assert "base_t + pad_1_h + 2" in code


@pytest.mark.parametrize("floor,depth", [(8.0, 6.0), (11.0, 3.0), (6.0, 8.0)])
def test_blind_hole_from_a_pad_top(floor, depth):
    code, scad, macro, q = _scripts(_blind(_pad(_plate()), floor))
    p = _params(code)
    assert p["hole_1_depth"] == pytest.approx(depth, abs=0.01)
    assert "blind depth from the top of pad_1" in code
    if q is not None:
        assert q["max_deviation"] < 0.05
    for text in (code, scad, macro):
        assert "top + pad_1_h - hole_1_depth" in text


def test_hole_that_crosses_the_pad_edge_is_still_refused():
    res = _convert(_through(_pad(_plate()), x=38.0))
    with pytest.raises(Unsupported):
        to_cadquery(res.mesh, res.regions, res.tol)


def test_edit_pad_blind_depth_against_plate_plus_pad(tmp_path):
    code, _, _, _ = _scripts(_blind(_pad(_plate()), 6.0))
    path = tmp_path / "pad.py"
    path.write_text(code)
    edit_script(str(path), {"hole_1_depth": 12.0}, output_script=str(tmp_path / "deeper.py"))
    assert "hole_1_depth = 12.0" in (tmp_path / "deeper.py").read_text()
    with pytest.raises(GeometryError, match=r"base_t \+ pad_1_h is 14"):
        edit_script(str(path), {"hole_1_depth": 14.0}, output_script=str(tmp_path / "through.py"))
    with pytest.raises(GeometryError, match=r"base_t \+ pad_1_h is 11"):
        edit_script(str(path), {"hole_1_depth": 12.0, "pad_1_h": 1.0},
                    output_script=str(tmp_path / "low.py"))


def _pad_blind_scripts(tmp_path):
    plate = _plate()
    solid = _blind(_pad(plate), 11.0)
    res = _convert(solid)
    out = {
        "py": to_cadquery(res.mesh, res.regions, res.tol)[0],
        "scad": to_openscad(res.mesh, res.regions, res.tol)[0],
        "FCMacro": to_freecad(res.mesh, res.regions, res.tol)[0],
    }
    paths = []
    for ext, text in out.items():
        path = tmp_path / f"pad_blind.{ext}"
        path.write_text(text)
        paths.append(str(path))
    return paths


def test_edit_blind_hole_moved_off_its_pad_is_refused(tmp_path):
    # The pad spans x 22..38 and y 14..26. A 3 mm blind hole from the pad top
    # starts above the plate, so off the pad it would cut nothing.
    for path in _pad_blind_scripts(tmp_path):
        edit_script(path, {"hole_1_x": 31.0}, output_script=str(tmp_path / "moved_ok" / "x"))
        for changes in ({"hole_1_x": 46.0}, {"pad_1_x": 46.0}, {"hole_1_y": 34.0},
                        {"pad_1_y": 4.0}):
            with pytest.raises(GeometryError, match=r"blind hole from the top of pad_1"):
                edit_script(path, changes, output_script=str(tmp_path / "off.py"))
        # Crossing the pad edge keeps the overlap refusal.
        with pytest.raises(GeometryError, match=r"hole_1_d overlaps pad_1"):
            edit_script(path, {"hole_1_x": 36.0}, output_script=str(tmp_path / "edge.py"))

@pytest.mark.parametrize("x", [30.0, 50.0])
def test_blind_hole_from_the_bottom_face_on_a_plate_with_a_pad(x):
    # Under the pad (x=30) and beside it (x=50). The floor is 6 mm up, inside the plate.
    solid = _pad(_plate()).cut(cq.Workplane("XY", origin=(x, 20.0, -1)).circle(2.0).extrude(7))
    code, scad, macro, q = _scripts(solid)
    p = _params(code)
    assert p["hole_1_d"] == pytest.approx(4.0, abs=0.01)
    assert p["hole_1_x"] == pytest.approx(x, abs=0.01)
    assert p["hole_1_depth"] == pytest.approx(6.0, abs=0.01)
    assert "blind depth from bottom face" in code
    if q is not None:
        assert q["max_deviation"] < 0.05
    for text in (code, scad, macro):
        assert "hole_1_x, hole_1_y, base_z0 - 1" in text.replace("[", "").replace("]", "")


def test_edit_bottom_blind_hole_on_a_plate_with_a_pad(tmp_path):
    solid = _pad(_plate()).cut(cq.Workplane("XY", origin=(50.0, 20.0, -1)).circle(2.0).extrude(7))
    code, _, _, _ = _scripts(solid)
    path = tmp_path / "bottom.py"
    path.write_text(code)
    edit_script(str(path), {"hole_1_depth": 8.0}, output_script=str(tmp_path / "deeper.py"))
    assert "hole_1_depth = 8.0" in (tmp_path / "deeper.py").read_text()
    with pytest.raises(GeometryError, match=r"breaks through the plate"):
        edit_script(str(path), {"hole_1_depth": 10.0}, output_script=str(tmp_path / "through.py"))


def _bottom_into_pad(x=30.0, depth=12.0, y=20.0):
    return _pad(_plate()).cut(
        cq.Workplane("XY", origin=(x, y, -1)).circle(2.0).extrude(depth + 1)
    )


@pytest.mark.parametrize("depth", [10.5, 12.0, 13.5])
def test_blind_hole_from_bottom_ends_inside_a_pad(depth):
    solid = _bottom_into_pad(depth=depth)
    code, scad, macro, q = _scripts(solid)
    p = _params(code)
    assert p["base_t"] == pytest.approx(10.0, abs=0.01)
    assert p["pad_1_h"] == pytest.approx(4.0, abs=0.01)
    assert p["hole_1_depth"] == pytest.approx(depth, abs=0.01)
    assert "blind depth from bottom face, ending inside pad_1" in code
    if q is not None:
        assert q["max_deviation"] < 0.05
    env = {}
    exec(compile(code, "bottom_into_pad.py", "exec"), env)
    result = env["result"]
    if isinstance(result, cq.Workplane):
        result = result.val()
    assert result.Volume() == pytest.approx(solid.val().Volume(), rel=0.001)
    assert result.isInside(cq.Vector(30, 20, depth + 0.1))
    assert not result.isInside(cq.Vector(30, 20, depth - 0.5))
    for text in (code, scad, macro):
        assert "hole_1_x, hole_1_y, base_z0 - 1" in text.replace("[", "").replace("]", "")


def test_edit_blind_hole_from_bottom_inside_a_pad(tmp_path):
    code, scad, macro, _ = _scripts(_bottom_into_pad(depth=12.0))
    for ext, text in (("py", code), ("scad", scad), ("FCMacro", macro)):
        path = tmp_path / f"bottom_pad.{ext}"
        path.write_text(text)
        out = tmp_path / f"out.{ext}"
        check_edit(str(path), {"hole_1_depth": 13.0, "hole_1_x": 32.0})
        for changes, message in (
            ({"hole_1_depth": 14.0}, r"base_t \+ pad_1_h is 14"),
            ({"pad_1_h": 2.0}, r"base_t \+ pad_1_h is 12"),
            ({"hole_1_x": 50.0}, r"hole_1 must stay inside pad_1"),
            ({"hole_1_x": 37.0}, r"hole_1 must stay inside pad_1"),
            ({"pad_1_x": 46.0}, r"hole_1 must stay inside pad_1"),
            ({"hole_1_d": 13.0}, r"hole_1 must stay inside pad_1"),
        ):
            with pytest.raises(GeometryError, match=message):
                edit_script(str(path), changes, output_script=str(out))
            assert not out.exists()
        # A shallower hole ends in the plate and may move away from the pad.
        edit_script(str(path), {"hole_1_depth": 6.0, "hole_1_x": 50.0}, output_script=str(out))
        assert _params(out.read_text())["hole_1_depth"] == pytest.approx(6.0)


def test_bottom_hole_ending_inside_a_pad_must_fit_in_that_pad():
    # The cylinder stops at z=12 but crosses the side of the pad.
    res = _convert(_bottom_into_pad(x=38.0, depth=12.0))
    with pytest.raises(Unsupported):
        to_cadquery(res.mesh, res.regions, res.tol)



def test_edit_deepens_a_bottom_hole_into_the_pad_above_it(tmp_path):
    solid = _bottom_into_pad(depth=6.0)
    code, scad, macro, _ = _scripts(solid)
    assert "ending inside pad_" not in code
    for ext, text in (("py", code), ("scad", scad), ("FCMacro", macro)):
        path = tmp_path / f"shallow.{ext}"
        path.write_text(text)
        out = tmp_path / f"deep.{ext}"
        edit_script(str(path), {"hole_1_depth": 12.0}, output_script=str(out))
        assert _params(out.read_text())["hole_1_depth"] == pytest.approx(12.0)
        if ext == "py":
            from mesh2cad.cadquery_code import run_script
            result = run_script(out.read_text())
            if isinstance(result, cq.Workplane):
                result = result.val()
            assert result.volume == pytest.approx(_bottom_into_pad(depth=12.0).val().Volume(), rel=0.001)
        # Lowering the plate also moves the floor into the pad.
        check_edit(str(path), {"base_t": 5.0, "hole_1_depth": 8.0})
        for changes in (
            {"hole_1_depth": 14.0},
            {"hole_1_depth": 12.0, "pad_1_h": 2.0},
            {"hole_1_depth": 12.0, "hole_1_x": 37.0},
            {"hole_1_depth": 12.0, "hole_1_x": 50.0},
            {"hole_1_depth": 12.0, "pad_1_y": 32.0},
        ):
            with pytest.raises(GeometryError, match="breaks through the plate"):
                check_edit(str(path), changes)
        # The saved edit keeps the same checks on a later move.
        with pytest.raises(GeometryError):
            check_edit(str(out), {"hole_1_x": 50.0})
        check_edit(str(out), {"hole_1_depth": 7.0, "hole_1_x": 50.0})
