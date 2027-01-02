"""Counterbores on blind holes drilled down from the top of a rectangular pad."""

import pytest

pytest.importorskip("cadquery")

from mesh2cad.parametric import Unsupported, extract  # noqa: E402
from mesh2cad.params import GeometryError, check_edit, edit_script  # noqa: E402
from mesh2cad.cadquery_code import run_script  # noqa: E402
from mesh2cad.convert import convert_mesh  # noqa: E402
from parts import to_mesh  # noqa: E402
from test_pad_recessed_holes import _cyl, _params, _plate, _scripts  # noqa: E402


def _part(floor=6.0, recess=2.0, y=20.0, outer=8.0):
    solid = _cyl(_plate(), 30.0, y, floor, 15.0, 4.0)
    return _cyl(solid, 30.0, y, 14.0 - recess, 15.0, outer)


@pytest.mark.parametrize("floor,recess", [(11.0, 1.5), (6.0, 2.0), (3.0, 7.0)])
def test_counterbore_on_a_blind_hole_from_a_pad_top(floor, recess):
    solid = _part(floor=floor, recess=recess)
    code, scad, macro, q = _scripts(solid)
    for text in (code, scad, macro):
        p = _params(text)
        assert p["hole_1_d"] == pytest.approx(4.0, abs=0.01)
        assert p["hole_1_depth"] == pytest.approx(14.0 - floor, abs=0.01)
        assert p["hole_1_cbore_d"] == pytest.approx(8.0, abs=0.02)
        assert p["hole_1_cbore_depth"] == pytest.approx(recess, abs=0.02)
        assert "blind depth from the top of pad_1" in text
        assert "counterbore depth from top of pad_1" in text
    assert q is not None and q["max_deviation"] < 0.05
    rebuilt = run_script(code)
    assert rebuilt.volume == pytest.approx(solid.val().Volume(), rel=0.002)
    assert not rebuilt.contains([[33.0, 20.0, 14.0 - recess + 0.3]])[0]
    assert rebuilt.contains([[33.0, 20.0, 14.0 - recess - 0.3]])[0]
    assert rebuilt.contains([[30.0, 20.0, floor - 0.3]])[0]


def test_blind_counterbore_crossing_the_pad_edge_is_not_written_as_a_pad():
    solid = _part(y=25.0)
    res = convert_mesh(to_mesh(solid), tol=0.01, with_report=False)
    with pytest.raises(Unsupported):
        extract(res.mesh, res.regions, res.tol)


def test_edit_counterbore_on_a_blind_hole_from_a_pad_top(tmp_path):
    code, scad, macro, _ = _scripts(_part())
    for ext, text in (("py", code), ("scad", scad), ("FCMacro", macro)):
        path = tmp_path / f"top.{ext}"
        out = tmp_path / f"edited.{ext}"
        path.write_text(text)
        check_edit(str(path), {"hole_1_cbore_depth": 5.0})
        with pytest.raises(GeometryError, match="blind depth"):
            check_edit(str(path), {"hole_1_cbore_depth": 8.0})
        with pytest.raises(GeometryError, match="pad_1"):
            check_edit(str(path), {"hole_1_y": 25.0})
        with pytest.raises(GeometryError, match="pad_1"):
            check_edit(str(path), {"hole_1_x": 50.0})
        with pytest.raises(GeometryError, match="base_t"):
            check_edit(str(path), {"hole_1_depth": 14.0})
        edit_script(str(path), {"pad_1_h": 6.0, "hole_1_cbore_depth": 4.0},
                    output_script=str(out))
        if ext == "py":
            rebuilt = run_script(out.read_text())
            # Pad 6 mm tall, hole 8 mm deep: from z=16 the floor is at z=8.
            expected = _cyl(_plate(pad_h=6.0), 30.0, 20.0, 8.0, 17.0, 4.0)
            expected = _cyl(expected, 30.0, 20.0, 12.0, 17.0, 8.0)
            assert rebuilt.volume == pytest.approx(expected.val().Volume(), rel=0.002)
            assert not rebuilt.contains([[33.0, 20.0, 15.7]])[0]
            assert rebuilt.contains([[33.0, 20.0, 11.7]])[0]
