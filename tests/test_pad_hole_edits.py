"""Edits that move holes into or out of rectangular pads on a plate."""
import pytest

pytest.importorskip("cadquery")
import cadquery as cq  # noqa: E402

from mesh2cad.cadquery_code import to_cadquery  # noqa: E402
from mesh2cad.convert import convert_mesh  # noqa: E402
from mesh2cad.freecad_code import to_freecad  # noqa: E402
from mesh2cad.openscad_code import to_openscad  # noqa: E402
from mesh2cad.params import GeometryError, check_edit, edit_script  # noqa: E402
from parts import to_mesh  # noqa: E402


def _plate():
    return cq.Workplane("XY").box(60, 40, 10, centered=(False, False, False))


def _pad(solid, x=15.0, w=24.0, l=16.0, h=4.0):
    return solid.union(cq.Workplane("XY", origin=(x, 20.0, 10)).rect(w, l).extrude(h))


def _hole(solid, x, y=20.0, z=-1.0, height=20.0, d=4.0):
    return solid.cut(cq.Workplane("XY", origin=(x, y, z)).circle(d / 2).extrude(height))


def _write(tmp_path, solid):
    res = convert_mesh(to_mesh(solid), tol=0.01, with_report=False)
    paths = {}
    for ext, fn in (("py", to_cadquery), ("scad", to_openscad), ("FCMacro", to_freecad)):
        path = tmp_path / f"part.{ext}"
        path.write_text(fn(res.mesh, res.regions, res.tol)[0])
        paths[ext] = path
    return paths


def test_edit_through_hole_moved_into_a_pad_is_refused(tmp_path):
    # The pad spans x 3..27. The hole beside it has a cutter base_t + 2 long,
    # which stops inside the pad.
    for path in _write(tmp_path, _hole(_pad(_plate()), 45.0)).values():
        before = path.read_text()
        check_edit(str(path), {"hole_1_x": 48.0})
        for changes in ({"hole_1_x": 15.0}, {"pad_1_x": 45.0}):
            with pytest.raises(GeometryError, match=r"hole_1_d ends up inside pad_1"):
                check_edit(str(path), changes)
        with pytest.raises(GeometryError, match=r"hole_1_d ends up inside pad_1"):
            edit_script(str(path), {"hole_1_x": 15.0}, in_place=True)
        assert path.read_text() == before


def test_edit_counterbored_hole_moved_into_a_pad_is_refused(tmp_path):
    solid = _hole(_hole(_pad(_plate()), 45.0, d=3.0), 45.0, z=8.0, height=4.0, d=6.0)
    for path in _write(tmp_path, solid).values():
        assert "hole_1_cbore_d" in path.read_text()
        with pytest.raises(GeometryError, match=r"hole_1_d ends up inside pad_1"):
            check_edit(str(path), {"hole_1_x": 15.0})


def test_edit_through_hole_in_its_pad_and_between_two_pads(tmp_path):
    solid = _pad(_pad(_plate(), x=15.0, w=20.0, h=2.0), x=45.0, w=20.0, h=4.0)
    solid = _hole(solid, 15.0)
    for path in _write(tmp_path, solid).values():
        assert "base_t + pad_2_h + 2" in path.read_text()
        check_edit(str(path), {"hole_1_x": 16.0})
        # Off both pads, the longer cutter still cuts a through hole.
        check_edit(str(path), {"hole_1_y": 5.0})
        with pytest.raises(GeometryError, match=r"hole_1_d ends up inside pad_1"):
            check_edit(str(path), {"hole_1_x": 45.0})


def test_edit_blind_hole_from_plate_top_moved_into_a_pad_is_refused(tmp_path):
    from mesh2cad.params import load

    solid = _hole(_pad(_plate()), 45.0, z=6.0, height=6.0)
    solid = _hole(solid, 10.0, z=11.0, height=5.0, d=3.0)
    for path in _write(tmp_path, solid).values():
        text = path.read_text()
        assert "blind depth from top face" in text
        assert "blind depth from the top of pad_1" in text
        sc = load(str(path)).scalars()
        plate_hole = "hole_1" if abs(sc["hole_1_x"] - 45.0) < 0.01 else "hole_2"
        pad_hole = "hole_2" if plate_hole == "hole_1" else "hole_1"
        check_edit(str(path), {f"{plate_hole}_x": 46.0, f"{pad_hole}_x": 12.0})
        for changes in ({f"{plate_hole}_x": 20.0}, {"pad_1_x": 30.0, "pad_1_w": 54.0}):
            with pytest.raises(GeometryError, match=rf"{plate_hole}_d ends up inside pad_1"):
                check_edit(str(path), changes)


@pytest.mark.parametrize("kind,points", [
    ("row", [(38.0, 20.0), (46.0, 20.0), (54.0, 20.0)]),
    ("grid", [(40.0, 16.0), (50.0, 16.0), (40.0, 24.0), (50.0, 24.0)]),
    ("circle", [(51.0, 20.0), (46.0, 25.0), (41.0, 20.0), (46.0, 15.0)]),
])
def test_edit_hole_pattern_covered_by_a_wider_pad_is_refused(tmp_path, kind, points):
    solid = _pad(_plate())
    for x, y in points:
        solid = _hole(solid, x, y=y, d=3.0)
    for path in _write(tmp_path, solid).values():
        assert f"hole_{kind}_1_d" in path.read_text()
        check_edit(str(path), {"pad_1_h": 5.0})
        with pytest.raises(GeometryError, match=rf"hole_{kind}_1_d ends up inside pad_1"):
            check_edit(str(path), {"pad_1_x": 31.0, "pad_1_w": 56.0, "pad_1_l": 24.0})
