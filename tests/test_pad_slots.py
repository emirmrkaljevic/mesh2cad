"""Obround slots on a plate that also has a rectangular pad.

A pad raises the highest face above the plate top. Slots beside the pad
stay `slot_N_*` parameters of the plate. A through slot that runs from the
bottom of the plate out through a pad top gets a cutter
`base_t + pad_N_h + 2` long. A blind slot drilled down from a pad top gets
`slot_N_depth`, measured from that pad top, and its cutter starts at
`top + pad_N_h - slot_N_depth`.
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


def _pad(solid, x=15.0, y=20.0, w=24.0, l=16.0, h=4.0):
    return solid.union(cq.Workplane("XY", origin=(x, y, 10)).rect(w, l).extrude(h))


def _slot(solid, x, y, z, height, angle=0):
    return solid.cut(cq.Workplane("XY", origin=(x, y, z)).slot2D(12, 4, angle).extrude(height))


def _scripts(solid):
    res = convert_mesh(to_mesh(solid), tol=0.01, with_report=False)
    code, q = to_cadquery(res.mesh, res.regions, res.tol)
    scad = to_openscad(res.mesh, res.regions, res.tol)[0]
    macro = to_freecad(res.mesh, res.regions, res.tol)[0]
    return code, scad, macro, q


def _assert_pad_and_slot(code, q):
    p = _params(code)
    assert "pad_1_w" in p
    assert p["slot_1_len"] == pytest.approx(8.0, abs=0.01)
    assert p["slot_1_w"] == pytest.approx(4.0, abs=0.01)
    assert "outline" not in code
    if q is not None:
        assert q["max_deviation"] < 0.05


def test_through_slot_beside_a_pad_keeps_slot_and_pad():
    code, _, _, q = _scripts(_slot(_pad(_plate()), 45.0, 20.0, -1, 20))
    _assert_pad_and_slot(code, q)
    assert "extrude(base_t + 2)" in code


def test_through_slot_beside_a_pad_flush_with_an_edge():
    solid = _pad(_plate(), x=8.0, y=20.0, w=16.0, l=40.0)
    code, _, _, q = _scripts(_slot(solid, 45.0, 20.0, -1, 20))
    _assert_pad_and_slot(code, q)


def test_blind_slots_beside_a_pad_keep_slot_and_pad():
    code, _, _, q = _scripts(_slot(_pad(_plate()), 45.0, 20.0, 6, 6))
    _assert_pad_and_slot(code, q)
    assert _params(code)["slot_1_depth"] == pytest.approx(4.0, abs=0.01)
    assert "blind depth from the top face" in code

    code, _, _, q = _scripts(_slot(_pad(_plate()), 45.0, 20.0, -1, 7))
    _assert_pad_and_slot(code, q)
    assert _params(code)["slot_1_depth"] == pytest.approx(6.0, abs=0.01)
    assert "blind depth from the bottom face" in code


def test_through_slot_in_a_pad():
    solid = _slot(_pad(_plate(), x=30.0), 30.0, 20.0, -1, 20)
    code, scad, macro, q = _scripts(solid)
    _assert_pad_and_slot(code, q)
    assert "slot_1_depth" not in _params(code)
    for text in (code, scad, macro):
        assert "base_t + pad_1_h + 2" in text


def test_through_slot_across_a_pad():
    solid = _slot(_pad(_plate(), x=30.0), 30.0, 20.0, -1, 20, angle=90)
    code, _, _, q = _scripts(solid)
    _assert_pad_and_slot(code, q)
    assert _params(code)["slot_1_angle"] == pytest.approx(90.0, abs=0.01)
    assert "base_t + pad_1_h + 2" in code


@pytest.mark.parametrize("floor,depth", [(11.0, 3.0), (6.0, 8.0)])
def test_blind_slot_from_a_pad_top(floor, depth):
    solid = _slot(_pad(_plate(), x=30.0), 30.0, 20.0, floor, 16 - floor)
    code, scad, macro, q = _scripts(solid)
    _assert_pad_and_slot(code, q)
    assert _params(code)["slot_1_depth"] == pytest.approx(depth, abs=0.01)
    assert "blind depth from the top of pad_1" in code
    for text in (code, scad, macro):
        assert "top + pad_1_h - slot_1_depth" in text


def test_through_slot_crossing_a_pad_edge_is_still_refused():
    solid = _slot(_pad(_plate(), x=30.0), 39.0, 20.0, -1, 20)
    res = convert_mesh(to_mesh(solid), tol=0.01, with_report=False)
    with pytest.raises(Unsupported):
        to_cadquery(res.mesh, res.regions, res.tol)


def _pad_blind_slot_scripts(tmp_path):
    solid = _slot(_pad(_plate(), x=30.0), 30.0, 20.0, 11.0, 5.0)
    res = convert_mesh(to_mesh(solid), tol=0.01, with_report=False)
    out = {
        "py": to_cadquery(res.mesh, res.regions, res.tol)[0],
        "scad": to_openscad(res.mesh, res.regions, res.tol)[0],
        "FCMacro": to_freecad(res.mesh, res.regions, res.tol)[0],
    }
    paths = []
    for ext, text in out.items():
        path = tmp_path / f"pad_blind_slot.{ext}"
        path.write_text(text)
        paths.append(str(path))
    return paths


def test_edit_blind_slot_moved_off_its_pad_is_refused(tmp_path):
    # The pad spans x 18..42 and y 12..28. A blind slot from the pad top
    # starts above the plate, so off the pad it would cut nothing.
    for path in _pad_blind_slot_scripts(tmp_path):
        edit_script(path, {"slot_1_x": 32.0}, output_script=str(tmp_path / "moved_ok" / "x"))
        for changes in ({"slot_1_x": 52.0}, {"slot_1_y": 36.0}, {"pad_1_y": 6.0}):
            with pytest.raises(GeometryError, match=r"blind slot from the top of pad_1"):
                edit_script(path, changes, output_script=str(tmp_path / "off.py"))
        # Crossing the pad edge keeps the overlap refusal.
        with pytest.raises(GeometryError, match=r"slot_1_w overlaps pad_1"):
            edit_script(path, {"slot_1_x": 38.0}, output_script=str(tmp_path / "edge.py"))


def test_edit_blind_slot_beside_a_pad_can_move_on_the_plate(tmp_path):
    solid = _slot(_pad(_plate()), 45.0, 20.0, 6, 6)
    res = convert_mesh(to_mesh(solid), tol=0.01, with_report=False)
    path = tmp_path / "beside.py"
    path.write_text(to_cadquery(res.mesh, res.regions, res.tol)[0])
    edit_script(str(path), {"slot_1_x": 48.0}, output_script=str(tmp_path / "moved.py"))


@pytest.mark.parametrize("floor,depth", [(11.0, 3.0), (6.0, 8.0)])
def test_edit_blind_slot_from_a_pad_top_may_pass_the_plate_thickness(tmp_path, floor, depth):
    # The plate is 10 mm thick and the pad is 4 mm high, so a blind slot from
    # the pad top may be up to but not including 14 mm deep.
    solid = _slot(_pad(_plate(), x=30.0), 30.0, 20.0, floor, 16 - floor)
    res = convert_mesh(to_mesh(solid), tol=0.01, with_report=False)
    for ext, text in (("py", to_cadquery(res.mesh, res.regions, res.tol)[0]),
                      ("scad", to_openscad(res.mesh, res.regions, res.tol)[0]),
                      ("FCMacro", to_freecad(res.mesh, res.regions, res.tol)[0])):
        path = tmp_path / f"deep.{ext}"
        path.write_text(text)
        assert _params(text)["slot_1_depth"] == pytest.approx(depth, abs=0.01)
        edit_script(str(path), {"slot_1_depth": 13.5}, output_script=str(tmp_path / f"ok.{ext}"))
        edit_script(str(path), {"base_t": 2.0, "slot_1_depth": 5.0},
                    output_script=str(tmp_path / f"thin.{ext}"))
        for changes in ({"slot_1_depth": 14.0}, {"slot_1_depth": 15.0}, {"pad_1_h": 1.0, "slot_1_depth": 11.0}):
            with pytest.raises(GeometryError, match=r"breaks through the plate \(base_t \+ pad_1_h is"):
                edit_script(str(path), changes, output_script=str(tmp_path / f"through.{ext}"))


def test_edit_blind_slot_beside_a_pad_still_stops_at_the_plate_thickness(tmp_path):
    solid = _slot(_pad(_plate()), 45.0, 20.0, 6, 6)
    res = convert_mesh(to_mesh(solid), tol=0.01, with_report=False)
    path = tmp_path / "beside_depth.py"
    path.write_text(to_cadquery(res.mesh, res.regions, res.tol)[0])
    with pytest.raises(GeometryError, match=r"breaks through the plate \(base_t is 10.0 mm\)"):
        edit_script(str(path), {"slot_1_depth": 10.0}, output_script=str(tmp_path / "deep.py"))


def _beside_scripts(tmp_path, z, height, name):
    solid = _slot(_pad(_plate()), 45.0, 20.0, z, height)
    res = convert_mesh(to_mesh(solid), tol=0.01, with_report=False)
    paths = []
    for ext, text in (("py", to_cadquery(res.mesh, res.regions, res.tol)[0]),
                      ("scad", to_openscad(res.mesh, res.regions, res.tol)[0]),
                      ("FCMacro", to_freecad(res.mesh, res.regions, res.tol)[0])):
        path = tmp_path / f"{name}.{ext}"
        path.write_text(text)
        paths.append(str(path))
    return paths


def test_edit_through_slot_moved_into_a_pad_is_refused(tmp_path):
    # The pad spans x 3..27. The through slot beside it has a cutter
    # base_t + 2 long, which stops 1 mm above the plate and inside the pad.
    for path in _beside_scripts(tmp_path, -1, 20, "beside_through"):
        edit_script(path, {"slot_1_x": 48.0}, output_script=str(tmp_path / "moved_ok" / "x"))
        for changes in ({"slot_1_x": 15.0}, {"pad_1_x": 45.0}):
            with pytest.raises(GeometryError, match=r"slot_1_w ends up inside pad_1"):
                edit_script(path, changes, output_script=str(tmp_path / "into.py"))


def test_edit_blind_slot_from_the_top_moved_into_a_pad_is_refused(tmp_path):
    for path in _beside_scripts(tmp_path, 6, 6, "beside_blind"):
        with pytest.raises(GeometryError, match=r"slot_1_w ends up inside pad_1"):
            edit_script(path, {"slot_1_x": 15.0}, output_script=str(tmp_path / "into.py"))


def test_edit_blind_slot_from_the_bottom_may_move_under_a_pad(tmp_path):
    for path in _beside_scripts(tmp_path, -1, 7, "beside_bottom"):
        edit_script(path, {"slot_1_x": 15.0}, output_script=str(tmp_path / "under" / "x"))


def test_edit_through_slot_in_its_pad_stays_allowed(tmp_path):
    solid = _slot(_pad(_plate(), x=30.0), 30.0, 20.0, -1, 20)
    res = convert_mesh(to_mesh(solid), tol=0.01, with_report=False)
    for ext, text in (("py", to_cadquery(res.mesh, res.regions, res.tol)[0]),
                      ("scad", to_openscad(res.mesh, res.regions, res.tol)[0]),
                      ("FCMacro", to_freecad(res.mesh, res.regions, res.tol)[0])):
        path = tmp_path / f"in_pad.{ext}"
        path.write_text(text)
        edit_script(str(path), {"slot_1_x": 31.0}, output_script=str(tmp_path / f"in_ok.{ext}"))
        # Moved off its pad, the longer cutter still cuts a through slot.
        edit_script(str(path), {"slot_1_x": 52.0}, output_script=str(tmp_path / f"off_ok.{ext}"))

def test_slot_cutter_reach_reads_plate_and_pad_cutters():
    from mesh2cad.params import _slot_cutter_reach

    plate = "s = slot(slot_1_x, slot_1_y,\n  d=slot_1_w, h=base_t + 2)"
    pad = "s = slot(slot_1_x, slot_1_y,\n  d=slot_1_w, h=base_t + pad_2_h + 2)"
    blind = "s = slot(slot_1_x, slot_1_y,\n  d=slot_1_w, z=top - slot_1_depth)"
    other = "s = slot(slot_1_x, slot_1_y,\n  d=slot_1_w, h=40)"
    assert _slot_cutter_reach(plate, "slot_1") == (True, set())
    assert _slot_cutter_reach(pad, "slot_1") == (False, {"pad_2"})
    assert _slot_cutter_reach(blind, "slot_1") == (True, set())
    assert _slot_cutter_reach(other, "slot_1") == (False, set())



@pytest.mark.parametrize("angle", [0, 90])
def test_blind_slot_from_bottom_ends_inside_a_pad(tmp_path, angle):
    solid = _slot(_pad(_plate(), x=30.0), 30.0, 20.0, -1, 13, angle=angle)
    code, scad, macro, q = _scripts(solid)
    _assert_pad_and_slot(code, q)
    p = _params(code)
    assert p["base_t"] == pytest.approx(10.0, abs=0.01)
    assert p["slot_1_depth"] == pytest.approx(12.0, abs=0.01)
    assert p["slot_1_angle"] == pytest.approx(float(angle), abs=0.01)
    for ext, text in (("py", code), ("scad", scad), ("FCMacro", macro)):
        assert "blind depth from the bottom face, ending inside pad_1" in text
        path = tmp_path / f"deep_slot.{ext}"
        path.write_text(text)
        check_edit(str(path), {"slot_1_depth": 13.0})
        with pytest.raises(GeometryError, match=r"base_t \+ pad_1_h is 14"):
            check_edit(str(path), {"slot_1_depth": 14.0})
        with pytest.raises(GeometryError, match=r"slot_1 must stay inside pad_1"):
            check_edit(str(path), {"pad_1_x": 48.0})
        check_edit(str(path), {"slot_1_depth": 6.0, "slot_1_x": 8.0})


def test_bottom_slot_crossing_a_pad_edge_above_the_plate_is_refused():
    solid = _slot(_pad(_plate(), x=30.0), 40.0, 20.0, -1, 13)
    res = convert_mesh(to_mesh(solid), tol=0.01, with_report=False)
    with pytest.raises(Unsupported):
        to_cadquery(res.mesh, res.regions, res.tol)



def test_edit_deepens_a_bottom_slot_into_the_pad_above_it(tmp_path):
    solid = _slot(_pad(_plate(), x=30.0), 30.0, 20.0, -1, 7, angle=30)
    code, scad, macro, _ = _scripts(solid)
    assert "blind depth from the bottom face" in code
    assert "ending inside pad_" not in code
    for ext, text in (("py", code), ("scad", scad), ("FCMacro", macro)):
        path = tmp_path / f"shallow_slot.{ext}"
        path.write_text(text)
        out = tmp_path / f"deep_slot.{ext}"
        edit_script(str(path), {"slot_1_depth": 12.0}, output_script=str(out))
        assert _params(out.read_text())["slot_1_depth"] == pytest.approx(12.0)
        check_edit(str(path), {"base_t": 5.0})
        for changes in (
            {"slot_1_depth": 14.0},
            {"slot_1_depth": 12.0, "pad_1_h": 2.0},
            {"slot_1_depth": 12.0, "slot_1_y": 25.0},
            {"slot_1_depth": 12.0, "slot_1_x": 50.0},
            {"slot_1_depth": 12.0, "slot_1_len": 28.0, "slot_1_angle": 0.0},
        ):
            with pytest.raises(GeometryError, match="breaks through the plate"):
                check_edit(str(path), changes)
        with pytest.raises(GeometryError):
            check_edit(str(out), {"pad_1_x": 50.0})
        check_edit(str(out), {"slot_1_depth": 5.0, "slot_1_x": 50.0})
    from mesh2cad.cadquery_code import run_script
    mesh = run_script((tmp_path / "deep_slot.py").read_text())
    expected = _slot(_pad(_plate(), x=30.0), 30.0, 20.0, -1, 13, angle=30)
    assert mesh.volume == pytest.approx(expected.val().Volume(), rel=0.002)
