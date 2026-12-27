"""Edit named parameters on scripts mesh2cad generated, then re-render."""
import json
import os
import re
import shutil
import time
import urllib.request
from pathlib import Path

import pytest

pytest.importorskip("cadquery")
from mesh2cad.cadquery_code import run_script  # noqa: E402
from mesh2cad.cli import main  # noqa: E402
from mesh2cad.convert import cadquery_file, freecad_file, openscad_file  # noqa: E402
from mesh2cad.fit import Cylinder  # noqa: E402
from mesh2cad.freecad_code import freecad_bin  # noqa: E402
from mesh2cad.io import clean  # noqa: E402
from mesh2cad.params import (GeometryError, ParamError, check_edit,  # noqa: E402
                             edit_script, list_parameters)
from mesh2cad.segment import segment  # noqa: E402
from parts import (boss, chamfered_boss, counterbored_plate, countersunk_plate,  # noqa: E402
                   cube, cut_block, filleted_bracket, filleted_plate, l_profile_y,
                   orthogonal_intersection, rounded_box, rounded_box_with_boss,
                   rounded_box_with_hole, plate_with_hole, ribbed_plate, side_hole_boss,
                   slanted_outline, slotted_plate, stepped_block, tapered_boss, to_mesh)

needs_openscad = pytest.mark.skipif(shutil.which("openscad") is None, reason="openscad is not installed")
needs_freecad = pytest.mark.skipif(freecad_bin() is None, reason="freecadcmd is not installed")

SYNTHETIC = {
    "cube": cube,
    "stepped_block": stepped_block,
    "plate_with_hole": plate_with_hole,
    "boss": boss,
    "ribbed_plate": ribbed_plate,
    "countersunk_plate": countersunk_plate,
    "tapered_boss": tapered_boss,
    "chamfered_boss": chamfered_boss,
    "filleted_plate": filleted_plate,
    "side_hole_boss": side_hole_boss,
    "l_profile_y": l_profile_y,
    "slanted_outline": slanted_outline,
    "slotted_plate": slotted_plate,
    "orthogonal_intersection": orthogonal_intersection,
    "cut_block": cut_block,
    "counterbored_plate": counterbored_plate,
}

PRUSA = (
    "plug-aligner",
    "endstop-block",
    "y-belt-idler",
    "y-belt-holder",
    "y-motor-holder",
    "y-rod-holder",
)
_PRUSA_PIN = "529e5ad6892ce3b25015b7cca7f0481b8335a76c"
_NUMBER = r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?"


def _mesh(tmp, fn, name):
    path = Path(tmp) / f"{name}.stl"
    to_mesh(fn()).export(path)
    return path


def _script(tmp, mesh, kind):
    suffix = {"cadquery": ".py", "openscad": ".scad", "freecad": ".FCMacro"}[kind]
    dest = Path(tmp) / f"part{suffix}"
    {"cadquery": cadquery_file, "openscad": openscad_file, "freecad": freecad_file}[kind](str(mesh), str(dest))
    return dest


def _prusa_stl(name):
    """Download one Prusa STL. Workers can ask for the same file at once."""
    cache = Path(__file__).resolve().parents[1] / "benchmarks" / ".cache"
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{name}.stl"
    if path.is_file() and path.stat().st_size > 0:
        return path
    lock = cache / f"{name}.stl.lock"
    url = (
        "https://raw.githubusercontent.com/prusa3d/Original-Prusa-i3/"
        f"{_PRUSA_PIN}/Printed-Parts/STL/{name}.stl"
    )
    while True:
        if path.is_file() and path.stat().st_size > 0:
            return path
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            time.sleep(0.2)
            continue
        try:
            if not path.is_file() or path.stat().st_size == 0:
                urllib.request.urlretrieve(url, path)
        finally:
            os.close(fd)
            lock.unlink(missing_ok=True)
        return path


def _blank_value(line):
    return re.sub(rf"(=\s*){_NUMBER}", r"\1#", line, count=1)


def _one_number_changed(before, after, name):
    b_lines, a_lines = before.splitlines(), after.splitlines()
    assert b_lines != a_lines
    assert len(b_lines) == len(a_lines)
    diffs = [(b, a) for b, a in zip(b_lines, a_lines) if b != a]
    assert len(diffs) == 1, diffs
    old, new = diffs[0]
    assert name in old and name in new
    assert _blank_value(old) == _blank_value(new)


def _candidates(info):
    params = {p["name"]: p for p in info["parameters"]}
    holes = [name for name in params if re.fullmatch(r"hole_\d+_d", name)]
    for name in holes:
        old = float(params[name]["value"])
        for new in (round(old + 1.0, 4), round(old + 0.5, 4), round(old - 0.5, 4), round(old - 1.0, 4)):
            if new > 0.4 and abs(new - old) >= 0.2:
                yield name, new
    for name in ("base_x", "base_y", "base_t", "extrude_len"):
        if name in params and isinstance(params[name]["value"], float):
            yield name, "+2"
            yield name, "+1"
    for name, param in params.items():
        if param["kind"] == "length" and name.endswith("_len") and name not in ("extrude_len",):
            yield name, "+1"


def _choose(path):
    info = list_parameters(str(path))
    for name, new in _candidates(info):
        try:
            rows = check_edit(str(path), {name: new})
        except (GeometryError, ParamError):
            continue
        return info, name, new, rows[0]["old"], rows[0]["new"]
    raise AssertionError(f"no safe edit for {path}")


def _length_axis(name, info):
    params = {p["name"]: p for p in info["parameters"]}
    if name == "base_x":
        return 0
    if name == "base_y":
        return 1
    if name == "base_t":
        return 2
    if name.startswith("extrude_x") and name.endswith("_len"):
        return 0
    if name.startswith("extrude_y") and name.endswith("_len"):
        return 1
    if name.startswith("extrude_z") and name.endswith("_len"):
        return 2
    if name == "extrude_len":
        note = (params.get("outline") or {}).get("note") or ""
        if "YZ" in note:
            return 0
        if "XZ" in note:
            return 1
        return 2
    return None


def _cylinder_radii(mesh):
    cleaned = clean(mesh)
    tol = max(0.05, 0.002 * float(cleaned.scale))
    regions = segment(cleaned, tol, cylinders=True, spheres=False, cones=False)
    return sorted(float(r.surface.radius) for r in regions if isinstance(r.surface, Cylinder))


def _assert_geometry(result, info, name, old, new, mesh):
    assert result["valid_solid"] is True
    if re.fullmatch(r"hole_\d+_d", name):
        assert abs(result["delta"]["volume"]) > 0.5
        if new > old:
            assert result["delta"]["volume"] < 0
        else:
            assert result["delta"]["volume"] > 0
        radii = _cylinder_radii(mesh)
        assert any(abs(radius - new / 2.0) <= 0.45 for radius in radii), (name, new, radii)
        return {"radii": radii}
    axis = _length_axis(name, info)
    assert axis is not None, name
    before = result["before"]["bbox_max"][axis] - result["before"]["bbox_min"][axis]
    after = result["after"]["bbox_max"][axis] - result["after"]["bbox_min"][axis]
    assert after - before == pytest.approx(new - old, abs=0.35)
    return {"bbox_span": [before, after], "axis": "XYZ"[axis]}


def _record(row):
    if not os.environ.get("MESH2CAD_EDIT_REPORT"):
        return
    path = Path(__file__).resolve().parents[1] / "benchmarks" / ".cache" / "param-edit-report.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")


def _run_edit(tmp, script, kind, part):
    info, name, raw, old, new = _choose(script)
    if any(p["name"] == "outline" for p in info["parameters"]):
        with pytest.raises(ParamError):
            check_edit(str(script), {"outline": 1})
    original = script.read_bytes()
    edited = Path(tmp) / f"edited{script.suffix}"
    # CadQuery writes an analytic STEP. OpenSCAD and FreeCAD are measured from STL.
    out = Path(tmp) / ("out.step" if kind == "cadquery" else "out.stl")
    result = edit_script(str(script), {name: raw}, output_path=str(out), output_script=str(edited))
    assert script.read_bytes() == original
    _one_number_changed(original.decode(), edited.read_text(encoding="utf-8"), name)
    assert out.is_file() and out.stat().st_size > 0
    if kind == "cadquery":
        mesh = run_script(edited.read_text(encoding="utf-8"))
        assert out.read_text(encoding="utf-8", errors="ignore").startswith("ISO-10303-21")
    else:
        import trimesh
        mesh = trimesh.load(str(out), force="mesh", process=True)
    measured = _assert_geometry(result, info, name, old, new, mesh)
    _record({
        "part": part,
        "backend": kind,
        "parameter": name,
        "old": old,
        "new": new,
        "volume_before": result["before"]["volume"],
        "volume_after": result["after"]["volume"],
        "bbox_before": [result["before"]["bbox_min"], result["before"]["bbox_max"]],
        "bbox_after": [result["after"]["bbox_min"], result["after"]["bbox_max"]],
        "measured": measured,
    })
    return result


@pytest.mark.parametrize("name", list(SYNTHETIC))
def test_cadquery_edit_changes_geometry(name, tmp_path):
    mesh = _mesh(tmp_path, SYNTHETIC[name], name)
    script = _script(tmp_path, mesh, "cadquery")
    _run_edit(tmp_path, script, "cadquery", name)


@pytest.mark.parametrize("name", list(SYNTHETIC))
@needs_openscad
def test_openscad_edit_changes_geometry(name, tmp_path):
    mesh = _mesh(tmp_path, SYNTHETIC[name], name)
    script = _script(tmp_path, mesh, "openscad")
    _run_edit(tmp_path, script, "openscad", name)


@pytest.mark.parametrize("name", list(SYNTHETIC))
@needs_freecad
def test_freecad_edit_changes_geometry(name, tmp_path):
    mesh = _mesh(tmp_path, SYNTHETIC[name], name)
    script = _script(tmp_path, mesh, "freecad")
    _run_edit(tmp_path, script, "freecad", name)


@pytest.mark.parametrize("name", PRUSA)
def test_prusa_cadquery_edit_changes_geometry(name, tmp_path):
    script = _script(tmp_path, _prusa_stl(name), "cadquery")
    _run_edit(tmp_path, script, "cadquery", name)


@pytest.mark.parametrize("name", PRUSA)
@needs_openscad
def test_prusa_openscad_edit_changes_geometry(name, tmp_path):
    script = _script(tmp_path, _prusa_stl(name), "openscad")
    _run_edit(tmp_path, script, "openscad", name)


@pytest.mark.parametrize("name", PRUSA)
@needs_freecad
def test_prusa_freecad_edit_changes_geometry(name, tmp_path):
    script = _script(tmp_path, _prusa_stl(name), "freecad")
    _run_edit(tmp_path, script, "freecad", name)


def test_params_lists_kind_and_edit_is_local(tmp_path, capsys):
    mesh = _mesh(tmp_path, plate_with_hole, "plate")
    script = _script(tmp_path, mesh, "cadquery")
    assert main(["params", str(script)]) == 0
    listed = capsys.readouterr().out
    assert "hole_1_d" in listed and "diameter" in listed and "mm" in listed
    assert "base_x" in listed and "length" in listed
    out = tmp_path / "out.step"
    edited = tmp_path / "edited.py"
    assert main(["edit", str(script), "--set", "hole_1_d=12", "--set", "base_x=+2",
                 "-o", str(out), "--output-script", str(edited)]) == 0
    report = capsys.readouterr().out
    assert "hole_1_d: 10.0 -> 12.0" in report
    assert "base_x: 40.0 -> 42.0" in report
    assert "valid solid: yes" in report
    assert "volume:" in report and "bbox min:" in report
    assert out.read_text(encoding="utf-8", errors="ignore").startswith("ISO-10303-21")
    text = edited.read_text(encoding="utf-8")
    assert "hole_1_d" in text and "12.0" in text
    original = script.read_text(encoding="utf-8")
    assert "hole_1_d" in original and "10.0" in original
    # two numbers change, everything else stays
    diffs = [(a, b) for a, b in zip(original.splitlines(), text.splitlines()) if a != b]
    assert len(diffs) == 2
    assert all(_blank_value(a) == _blank_value(b) for a, b in diffs)


def test_params_and_edit_print_json(tmp_path, capsys):
    mesh = _mesh(tmp_path, plate_with_hole, "plate")
    script = _script(tmp_path, mesh, "cadquery")
    assert main(["params", str(script), "--json"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["backend"] == "cadquery"
    rows = {p["name"]: p for p in info["parameters"]}
    assert rows["hole_1_d"]["kind"] == "diameter" and rows["hole_1_d"]["unit"] == "mm"
    assert rows["hole_1_d"]["value"] == 10.0
    edited = tmp_path / "edited.py"
    assert main(["edit", str(script), "--set", "hole_1_d=12",
                 "--output-script", str(edited), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    change = {c["name"]: c for c in report["changes"]}["hole_1_d"]
    assert change["old"] == 10.0 and change["new"] == 12.0
    assert report["rendered"] is True
    assert report["after"]["volume"] < report["before"]["volume"]


def test_relative_base_changes_bbox(tmp_path):
    mesh = _mesh(tmp_path, cube, "cube")
    script = _script(tmp_path, mesh, "cadquery")
    result = edit_script(str(script), {"base_x": "+2"}, output_path=str(tmp_path / "out.step"),
                         output_script=str(tmp_path / "edited.py"))
    before = result["before"]["bbox_max"][0] - result["before"]["bbox_min"][0]
    after = result["after"]["bbox_max"][0] - result["after"]["bbox_min"][0]
    assert after - before == pytest.approx(2.0, abs=1e-6)
    assert result["valid_solid"] is True


def test_unknown_parameter_and_oversized_hole_write_nothing(tmp_path, capsys):
    mesh = _mesh(tmp_path, plate_with_hole, "plate")
    script = _script(tmp_path, mesh, "cadquery")
    raw = script.read_bytes()
    out = tmp_path / "no.step"
    assert main(["edit", str(script), "--set", "not_a_param=1", "--in-place", "-o", str(out)]) == 2
    err = capsys.readouterr().err
    assert "unknown parameter" in err and "hole_1_d" in err and "base_x" in err
    assert script.read_bytes() == raw and not out.exists()
    assert main(["edit", str(script), "--set", "hole_1_d=80", "--in-place", "-o", str(out)]) == 2
    err = capsys.readouterr().err
    assert "larger than the wall" in err
    assert script.read_bytes() == raw and not out.exists()


def test_edge_fillet_is_listed_and_edited(tmp_path, capsys):
    mesh = _mesh(tmp_path, rounded_box, "round")
    script = _script(tmp_path, mesh, "cadquery")
    assert main(["params", str(script)]) == 0
    listed = capsys.readouterr().out
    assert "edge_fillet_r" in listed and "radius" in listed
    info = list_parameters(str(script))
    param = next(p for p in info["parameters"] if p["name"] == "edge_fillet_r")
    assert param["value"] == pytest.approx(3.0)
    assert param["kind"] == "radius" and param["unit"] == "mm"
    assert "base_x" in {p["name"] for p in info["parameters"]}
    raw = script.read_bytes()
    with pytest.raises(GeometryError, match="edge_fillet_r"):
        edit_script(str(script), {"edge_fillet_r": 10}, in_place=True)
    assert script.read_bytes() == raw
    out = tmp_path / "out.step"
    result = edit_script(str(script), {"edge_fillet_r": 4}, output_path=str(out), in_place=True)
    assert result["valid_solid"] is True
    assert result["changes"][0]["old"] == pytest.approx(3.0)
    assert result["changes"][0]["new"] == pytest.approx(4.0)
    assert out.is_file()
    assert "edge_fillet_r = 4.0" in script.read_text(encoding="utf-8")


def test_mcp_edits_edge_fillet(tmp_path):
    pytest.importorskip("mcp")
    from mesh2cad.mcp_server import edit_params, list_params
    mesh = _mesh(tmp_path, rounded_box, "round")
    script = _script(tmp_path, mesh, "cadquery")
    listed = list_params(str(script))
    param = next(p for p in listed["parameters"] if p["name"] == "edge_fillet_r")
    assert param["kind"] == "radius" and param["value"] == pytest.approx(3.0)
    out = tmp_path / "edited.step"
    result = edit_params(str(script), {"edge_fillet_r": 4}, str(out))
    assert "error" not in result
    assert result["valid_solid"] is True
    assert result["changes"][0]["new"] == pytest.approx(4.0)
    assert out.is_file()
    refused = edit_params(str(script), {"edge_fillet_r": 12})
    assert "edge_fillet_r" in refused["error"]
    assert "4.0" in script.read_text(encoding="utf-8")


def _holed_fillet_script(tmp_path):
    mesh = tmp_path / "holed.stl"
    to_mesh(rounded_box_with_hole(), tol=0.1, ang=0.4, max_edge=2.5).export(mesh)
    return _script(tmp_path, mesh, "cadquery")


def test_hole_on_filleted_box_is_listed_and_edited(tmp_path, capsys):
    script = _holed_fillet_script(tmp_path)
    assert main(["params", str(script)]) == 0
    listed = capsys.readouterr().out
    assert "edge_fillet_r" in listed and "hole_1_d" in listed
    info = list_parameters(str(script))
    names = {p["name"]: p for p in info["parameters"]}
    assert names["edge_fillet_r"]["kind"] == "radius"
    assert names["hole_1_d"]["kind"] == "diameter"
    assert names["edge_fillet_r"]["value"] == pytest.approx(3.0, abs=0.05)
    assert names["hole_1_d"]["value"] == pytest.approx(8.0, abs=0.05)
    raw = script.read_bytes()
    with pytest.raises(GeometryError, match="edge_fillet_r"):
        edit_script(str(script), {"edge_fillet_r": 12}, in_place=True)
    assert script.read_bytes() == raw
    with pytest.raises(GeometryError, match="hole_1_d"):
        edit_script(str(script), {"hole_1_d": 80}, in_place=True)
    assert script.read_bytes() == raw
    out = tmp_path / "out.step"
    wider = edit_script(str(script), {"hole_1_d": 10}, output_path=str(out), in_place=True)
    assert wider["valid_solid"] is True
    assert re.search(r"^hole_1_d\s*=\s*10\.0", script.read_text(encoding="utf-8"), re.M)
    rounder = edit_script(str(script), {"edge_fillet_r": 4}, output_path=str(tmp_path / "out2.step"),
                          in_place=True)
    assert rounder["valid_solid"] is True
    text = script.read_text(encoding="utf-8")
    assert re.search(r"^edge_fillet_r\s*=\s*4\.0", text, re.M)
    assert re.search(r"^hole_1_d\s*=\s*10\.0", text, re.M)


def test_mcp_edits_hole_on_filleted_box(tmp_path):
    pytest.importorskip("mcp")
    from mesh2cad.mcp_server import edit_params, list_params
    script = _holed_fillet_script(tmp_path)
    listed = list_params(str(script))
    names = {p["name"]: p for p in listed["parameters"]}
    assert names["edge_fillet_r"]["kind"] == "radius"
    assert names["hole_1_d"]["kind"] == "diameter"
    out = tmp_path / "edited.step"
    result = edit_params(str(script), {"hole_1_d": 10, "edge_fillet_r": 4}, str(out))
    assert "error" not in result
    assert result["valid_solid"] is True
    assert out.is_file()
    text = script.read_text(encoding="utf-8")
    assert re.search(r"^hole_1_d\s*=\s*10\.0", text, re.M)
    assert re.search(r"^edge_fillet_r\s*=\s*4\.0", text, re.M)
    refused = edit_params(str(script), {"edge_fillet_r": 12})
    assert "edge_fillet_r" in refused["error"]
    refused = edit_params(str(script), {"hole_1_d": 80})
    assert "hole_1_d" in refused["error"]


def _bossed_fillet_script(tmp_path):
    mesh = tmp_path / "bossed.stl"
    to_mesh(rounded_box_with_boss(), tol=0.1, ang=0.4, max_edge=2.5).export(mesh)
    return _script(tmp_path, mesh, "cadquery")


def test_boss_on_filleted_box_is_listed_and_edited(tmp_path, capsys):
    script = _bossed_fillet_script(tmp_path)
    assert main(["params", str(script)]) == 0
    listed = capsys.readouterr().out
    assert "edge_fillet_r" in listed and "boss_1_d" in listed and "boss_1_h" in listed
    info = list_parameters(str(script))
    names = {p["name"]: p for p in info["parameters"]}
    assert names["edge_fillet_r"]["kind"] == "radius"
    assert names["boss_1_d"]["kind"] == "diameter"
    assert names["boss_1_h"]["kind"] == "length"
    assert names["edge_fillet_r"]["value"] == pytest.approx(2.5, abs=0.05)
    assert names["boss_1_d"]["value"] == pytest.approx(10.0, abs=0.05)
    assert names["boss_1_h"]["value"] == pytest.approx(6.0, abs=0.05)
    raw = script.read_bytes()
    with pytest.raises(GeometryError, match="edge_fillet_r"):
        edit_script(str(script), {"edge_fillet_r": 12}, in_place=True)
    assert script.read_bytes() == raw
    out = tmp_path / "out.step"
    taller = edit_script(str(script), {"boss_1_h": 8}, output_path=str(out), in_place=True)
    assert taller["valid_solid"] is True
    assert re.search(r"^boss_1_h\s*=\s*8\.0", script.read_text(encoding="utf-8"), re.M)
    wider = edit_script(str(script), {"boss_1_d": 12}, output_path=str(tmp_path / "out2.step"),
                        in_place=True)
    assert wider["valid_solid"] is True
    rounder = edit_script(str(script), {"edge_fillet_r": 4}, output_path=str(tmp_path / "out3.step"),
                          in_place=True)
    assert rounder["valid_solid"] is True
    text = script.read_text(encoding="utf-8")
    assert re.search(r"^edge_fillet_r\s*=\s*4\.0", text, re.M)
    assert re.search(r"^boss_1_d\s*=\s*12\.0", text, re.M)
    assert re.search(r"^boss_1_h\s*=\s*8\.0", text, re.M)


def test_mcp_edits_boss_on_filleted_box(tmp_path):
    pytest.importorskip("mcp")
    from mesh2cad.mcp_server import edit_params, list_params
    script = _bossed_fillet_script(tmp_path)
    listed = list_params(str(script))
    names = {p["name"]: p for p in listed["parameters"]}
    assert names["edge_fillet_r"]["kind"] == "radius"
    assert names["boss_1_d"]["kind"] == "diameter"
    assert names["boss_1_h"]["kind"] == "length"
    out = tmp_path / "edited.step"
    result = edit_params(str(script), {"boss_1_d": 12, "boss_1_h": 8, "edge_fillet_r": 4}, str(out))
    assert "error" not in result
    assert result["valid_solid"] is True
    assert out.is_file()
    text = script.read_text(encoding="utf-8")
    assert re.search(r"^boss_1_d\s*=\s*12\.0", text, re.M)
    assert re.search(r"^boss_1_h\s*=\s*8\.0", text, re.M)
    assert re.search(r"^edge_fillet_r\s*=\s*4\.0", text, re.M)
    refused = edit_params(str(script), {"edge_fillet_r": 12})
    assert "edge_fillet_r" in refused["error"]


def test_bracket_fillet_is_listed_and_edited(tmp_path, capsys):
    mesh = _mesh(tmp_path, filleted_bracket, "bracket")
    script = _script(tmp_path, mesh, "cadquery")
    assert main(["params", str(script)]) == 0
    listed = capsys.readouterr().out
    assert "fillet_r" in listed and "leg_x" in listed and "radius" in listed
    info = list_parameters(str(script))
    names = {p["name"]: p for p in info["parameters"]}
    assert names["fillet_r"]["kind"] == "radius" and names["fillet_r"]["unit"] == "mm"
    assert names["leg_x"]["kind"] == "length" and names["leg_y"]["kind"] == "length"
    assert names["base_x"]["kind"] == "length" and names["base_t"]["kind"] == "length"
    assert names["fillet_r"]["value"] == pytest.approx(3.0)
    assert names["leg_x"]["value"] == pytest.approx(8.0)
    assert names["base_x"]["value"] == pytest.approx(40.0)
    assert names["base_t"]["value"] == pytest.approx(12.0)
    raw = script.read_bytes()
    with pytest.raises(GeometryError, match="fillet_r"):
        edit_script(str(script), {"fillet_r": 5}, in_place=True)
    assert script.read_bytes() == raw
    with pytest.raises(GeometryError, match="leg_x"):
        edit_script(str(script), {"leg_x": 40}, in_place=True)
    assert script.read_bytes() == raw
    out = tmp_path / "out.step"
    result = edit_script(str(script), {"fillet_r": 3.5}, output_path=str(out), in_place=True)
    assert result["valid_solid"] is True
    assert result["changes"][0]["old"] == pytest.approx(3.0)
    assert result["changes"][0]["new"] == pytest.approx(3.5)
    assert out.is_file()
    longer = edit_script(str(script), {"base_x": 44}, output_path=str(tmp_path / "out2.step"),
                         in_place=True)
    assert longer["valid_solid"] is True
    text = script.read_text(encoding="utf-8")
    assert re.search(r"^fillet_r\s*=\s*3\.5", text, re.M)
    assert re.search(r"^base_x\s*=\s*44\.0", text, re.M)


def test_mcp_edits_bracket_fillet(tmp_path):
    pytest.importorskip("mcp")
    from mesh2cad.mcp_server import edit_params, list_params
    mesh = _mesh(tmp_path, filleted_bracket, "bracket")
    script = _script(tmp_path, mesh, "cadquery")
    listed = list_params(str(script))
    names = {p["name"]: p for p in listed["parameters"]}
    assert names["fillet_r"]["kind"] == "radius" and names["fillet_r"]["value"] == pytest.approx(3.0)
    assert names["leg_x"]["kind"] == "length" and names["leg_y"]["kind"] == "length"
    assert names["base_x"]["value"] == pytest.approx(40.0)
    out = tmp_path / "edited.step"
    result = edit_params(str(script), {"fillet_r": 3.5, "leg_y": 9}, str(out))
    assert "error" not in result
    assert result["valid_solid"] is True
    assert out.is_file()
    text = script.read_text(encoding="utf-8")
    assert re.search(r"^fillet_r\s*=\s*3\.5", text, re.M)
    assert re.search(r"^leg_y\s*=\s*9\.0", text, re.M)
    refused = edit_params(str(script), {"fillet_r": 5})
    assert "fillet_r" in refused["error"]
    assert "3.5" in script.read_text(encoding="utf-8")


def test_fillet_that_collapses_the_base_is_refused(tmp_path):
    mesh = _mesh(tmp_path, filleted_plate, "fillet")
    script = _script(tmp_path, mesh, "cadquery")
    raw = script.read_bytes()
    with pytest.raises(GeometryError, match="fillet_r"):
        edit_script(str(script), {"fillet_r": 20}, in_place=True)
    assert script.read_bytes() == raw


def test_refuses_a_file_that_mesh2cad_did_not_write(tmp_path, capsys):
    script = tmp_path / "hand.py"
    script.write_text("hole_1_d = 4\n", encoding="utf-8")
    assert main(["params", str(script)]) == 2
    assert "not a script mesh2cad generated" in capsys.readouterr().err
    assert main(["edit", str(script), "--set", "hole_1_d=5", "--in-place"]) == 2
    assert script.read_text(encoding="utf-8") == "hole_1_d = 4\n"


def test_outline_is_listed_and_not_a_number(tmp_path):
    mesh = _mesh(tmp_path, slotted_plate, "slot")
    script = _script(tmp_path, mesh, "cadquery")
    info = list_parameters(str(script))
    outline = next(p for p in info["parameters"] if p["name"] == "outline")
    assert outline["kind"] == "points" and outline["count"] >= 4
    assert outline["unit"] is None
    with pytest.raises(ParamError, match="not a single number"):
        check_edit(str(script), {"outline": 1})


def test_missing_openscad_does_not_pretend_to_render(tmp_path, monkeypatch):
    mesh = _mesh(tmp_path, plate_with_hole, "plate")
    script = _script(tmp_path, mesh, "openscad")
    monkeypatch.setattr("mesh2cad.openscad_code.openscad_bin", lambda: None)
    edited = tmp_path / "edited.scad"
    result = edit_script(str(script), {"hole_1_d": 12}, output_script=str(edited))
    assert result["rendered"] is False
    assert result["valid_solid"] is None
    assert result["output_path"] is None
    assert any("not on PATH" in warning for warning in result["warnings"])
    assert "12.0" in edited.read_text(encoding="utf-8")
    out = tmp_path / "out.stl"
    with pytest.raises(ParamError, match="Nothing was written"):
        edit_script(str(script), {"hole_1_d": 12}, output_path=str(out), output_script=str(tmp_path / "no.scad"))
    assert not out.exists()
    assert not (tmp_path / "no.scad").exists()


def test_missing_freecad_is_reported(tmp_path, monkeypatch):
    mesh = _mesh(tmp_path, cube, "cube")
    script = _script(tmp_path, mesh, "freecad")
    monkeypatch.setattr("mesh2cad.freecad_code.freecad_bin", lambda: None)
    result = edit_script(str(script), {"base_x": "+2"}, output_script=str(tmp_path / "edited.FCMacro"))
    assert result["rendered"] is False
    assert any("freecadcmd" in warning for warning in result["warnings"])
    assert "base_x" in (tmp_path / "edited.FCMacro").read_text(encoding="utf-8")


def test_mcp_list_and_edit(tmp_path):
    pytest.importorskip("mcp")
    import asyncio

    from mesh2cad.mcp_server import edit_params, list_params, mcp
    names = {tool.name for tool in asyncio.run(mcp.list_tools())}
    assert {"list_params", "edit_params"} <= names
    mesh = _mesh(tmp_path, plate_with_hole, "plate")
    script = _script(tmp_path, mesh, "cadquery")
    listed = list_params(str(script))
    assert listed["backend"] == "cadquery"
    hole = next(p for p in listed["parameters"] if p["name"] == "hole_1_d")
    assert hole["value"] == pytest.approx(10.0)
    assert hole["kind"] == "diameter" and hole["unit"] == "mm"
    out = tmp_path / "edited.step"
    result = edit_params(str(script), {"hole_1_d": "+2"}, str(out))
    assert "error" not in result
    assert result["valid_solid"] is True
    assert result["changes"][0]["old"] == pytest.approx(10.0)
    assert result["changes"][0]["new"] == pytest.approx(12.0)
    assert result["delta"]["volume"] < 0
    assert out.is_file()
    assert "12.0" in script.read_text(encoding="utf-8")
    refused = edit_params(str(script), {"nope": 3})
    assert "unknown parameter" in refused["error"]
    assert "hole_1_d" in refused["valid_parameters"]
    untouched = script.read_text(encoding="utf-8")
    refused = edit_params(str(script), {"hole_1_d": 80})
    assert "larger than the wall" in refused["error"]
    assert script.read_text(encoding="utf-8") == untouched


def test_edit_bad_output_locations_are_plain_errors(tmp_path, capsys):
    stl = _mesh(tmp_path, cube, "cube")
    script = _script(tmp_path, stl, "cadquery")
    before = Path(script).read_text()
    blocker = tmp_path / "blocker.step"
    blocker.write_text("not a folder")
    folder = tmp_path / "folder"
    folder.mkdir()
    cases = [
        (["--output-script", str(blocker / "p.py")], "output script folder is a file"),
        (["-o", str(blocker / "o.step")], "output folder is a file"),
        (["--output-script", str(folder)], "output script is a directory"),
    ]
    for extra, message in cases:
        assert main(["edit", str(script), "--set", "base_x=+1", *extra]) == 2
        err = capsys.readouterr().err
        assert message in err and "Traceback" not in err
        assert Path(script).read_text() == before
    assert blocker.read_text() == "not a folder"
    # missing folders are still created
    assert main(["edit", str(script), "--set", "base_x=+1",
                 "--output-script", str(tmp_path / "new" / "deep" / "p.py")]) == 0
    assert (tmp_path / "new" / "deep" / "p.py").is_file()


def test_edit_output_script_does_not_replace_a_mesh_or_step(tmp_path, capsys):
    stl = _mesh(tmp_path, cube, "cube")
    script = _script(tmp_path, stl, "cadquery")
    before = Path(stl).read_bytes()
    step = tmp_path / "cube.step"
    step.write_text("ISO-10303-21;")
    for target, suffix in ((stl, ".stl"), (step, ".step"), (tmp_path / "X.STP", ".stp")):
        assert main(["edit", str(script), "--set", "base_x=+1", "--output-script", str(target)]) == 2
        err = capsys.readouterr().err
        assert f"--output-script writes a script, not a {suffix} file" in err
    assert Path(stl).read_bytes() == before
    assert step.read_text() == "ISO-10303-21;"
    assert not (tmp_path / "X.STP").exists()
    for name in ("copy.py", "copy"):
        assert main(["edit", str(script), "--set", "base_x=+1",
                     "--output-script", str(tmp_path / name)]) == 0
        assert (tmp_path / name).is_file()
    for bad in ("copy.scad", "copy.FCMacro"):
        target = tmp_path / bad
        assert main(["edit", str(script), "--set", "base_x=+1",
                     "--output-script", str(target)]) == 2
        err = capsys.readouterr().err
        assert "--output-script for cadquery cannot be a" in err
        assert not target.exists()


def test_params_and_edit_reject_binary_file_or_directory(tmp_path, capsys):
    stl = _mesh(tmp_path, cube, "cube")
    assert main(["params", str(stl)]) == 2
    err = capsys.readouterr().err
    assert "not a script mesh2cad generated" in err and "Traceback" not in err
    assert main(["edit", str(stl), "--set", "base_x=+1"]) == 2
    err = capsys.readouterr().err
    assert "not a script mesh2cad generated" in err and "Traceback" not in err
    assert main(["params", str(tmp_path)]) == 2
    err = capsys.readouterr().err
    assert "script path is a directory" in err and "Traceback" not in err
    assert main(["edit", str(tmp_path), "--set", "base_x=+1"]) == 2
    err = capsys.readouterr().err
    assert "script path is a directory" in err and "Traceback" not in err


def test_edit_default_render_path_directory_is_refused(tmp_path):
    stl = _mesh(tmp_path, cube, "cube")
    script = _script(tmp_path, stl, "cadquery")
    before = Path(script).read_text(encoding="utf-8")
    default_step = Path(script).with_suffix(".step")
    default_step.mkdir()
    with pytest.raises(ParamError, match="output is a directory"):
        edit_script(str(script), {"base_x": "+1"}, in_place=True, default_render=True)
    assert Path(script).read_text(encoding="utf-8") == before


def test_edit_conflicting_script_destinations_refused_before_rendering(tmp_path):
    stl = _mesh(tmp_path, cube, "cube")
    script = _script(tmp_path, stl, "cadquery")
    before = Path(script).read_text(encoding="utf-8")
    step = tmp_path / "out.step"
    other = tmp_path / "copy.py"
    with pytest.raises(ParamError, match="pass only one of --in-place and --output-script"):
        edit_script(str(script), {"base_x": "+1"}, output_path=str(step),
                    in_place=True, output_script=str(other))
    assert not step.exists()
    assert not other.exists()
    assert Path(script).read_text(encoding="utf-8") == before


def test_backend_prefers_generated_header_over_suffix(tmp_path):
    stl = _mesh(tmp_path, cube, "cube")
    script = _script(tmp_path, stl, "cadquery")
    renamed = tmp_path / "renamed.scad"
    renamed.write_text(Path(script).read_text(encoding="utf-8"), encoding="utf-8")
    info = list_parameters(str(renamed))
    assert info["backend"] == "cadquery"


def test_edit_output_script_refuses_mismatched_suffix_and_colliding_output(tmp_path):
    stl = _mesh(tmp_path, cube, "cube")
    scad = _script(tmp_path, stl, "openscad")
    keep = tmp_path / "keep.py"
    keep.write_text("# keep\n", encoding="utf-8")
    with pytest.raises(ParamError, match="--output-script for openscad cannot be a \\.py file"):
        edit_script(str(scad), {"base_x": "+1"}, output_script=str(keep))
    assert keep.read_text(encoding="utf-8") == "# keep\n"

    cq_script = _script(tmp_path, stl, "cadquery")
    renamed = tmp_path / "renamed.step"
    renamed.write_text(Path(cq_script).read_text(encoding="utf-8"), encoding="utf-8")
    before = renamed.read_text(encoding="utf-8")
    with pytest.raises(ParamError, match="output path is the input script"):
        edit_script(str(renamed), {"base_x": "+1"}, output_path=str(renamed))
    assert renamed.read_text(encoding="utf-8") == before


def test_edit_box_blind_hole_depth_cannot_break_through(tmp_path):
    script = tmp_path / "blind_plate.py"
    script.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "base_x       = 40.0\n"
        "base_y       = 30.0\n"
        "base_t       = 10.0\n"
        "base_cx      = 0.0\n"
        "base_cy      = 0.0\n"
        "base_z0      = 0.0\n"
        "hole_1_d     = 6.0\n"
        "hole_1_x     = 0.0\n"
        "hole_1_y     = 0.0\n"
        "hole_1_depth = 5.0\n"
        "hole_2_d     = 5.0\n"
        "hole_2_y     = 0.0\n"
        "hole_2_z     = 5.0\n"
        "hole_2_depth = 8.0\n\n"
        "# --- model ---\n"
        "top = base_z0 + base_t\n"
        "result = cq.Workplane('XY', origin=(base_cx, base_cy, base_z0)).box(base_x, base_y, base_t, centered=(True, True, False))\n",
        encoding="utf-8",
    )
    with pytest.raises(GeometryError, match=r"breaks through the plate.*base_t is 10\.0 mm"):
        check_edit(str(script), {"hole_1_depth": 10.0})
    with pytest.raises(GeometryError, match=r"breaks through the plate.*base_t is 5\.0 mm"):
        check_edit(str(script), {"base_t": 5.0})
    with pytest.raises(GeometryError, match=r"breaks through the plate.*base_x is 40\.0 mm"):
        check_edit(str(script), {"hole_2_depth": 40.0})
    rows = check_edit(str(script), {"hole_1_depth": 9.5, "hole_2_depth": 39.0})
    assert {r["name"]: r["new"] for r in rows} == {"hole_1_depth": 9.5, "hole_2_depth": 39.0}


def test_edit_counterbore_depth_cannot_break_through_or_pass_blind_floor(tmp_path):
    script = tmp_path / "cbore_plate.py"
    script.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "base_x             = 40.0\n"
        "base_y             = 30.0\n"
        "base_t             = 10.0\n"
        "base_cx            = 0.0\n"
        "base_cy            = 0.0\n"
        "base_z0            = 0.0\n"
        "hole_1_d           = 6.0\n"
        "hole_1_x           = -8.0\n"
        "hole_1_y           = 0.0\n"
        "hole_1_cbore_d     = 10.0\n"
        "hole_1_cbore_depth = 4.0\n"
        "hole_2_d           = 6.0\n"
        "hole_2_x           = 8.0\n"
        "hole_2_y           = 0.0\n"
        "hole_2_depth       = 7.0\n"
        "hole_2_cbore_d     = 10.0\n"
        "hole_2_cbore_depth = 3.0\n"
        "hole_3_d           = 5.0\n"
        "hole_3_y           = 0.0\n"
        "hole_3_z           = 5.0\n"
        "hole_3_cbore_d     = 8.0\n"
        "hole_3_cbore_depth = 4.0\n\n"
        "# --- model ---\n"
        "result = cq.Workplane('XY', origin=(base_cx, base_cy, base_z0)).box(base_x, base_y, base_t, centered=(True, True, False))\n",
        encoding="utf-8",
    )
    with pytest.raises(GeometryError, match=r"breaks through the part.*base_t is 10\.0 mm"):
        check_edit(str(script), {"hole_1_cbore_depth": 10.0})
    with pytest.raises(GeometryError, match=r"is at least the blind depth.*hole_2_depth is 7\.0 mm"):
        check_edit(str(script), {"hole_2_cbore_depth": 7.0})
    with pytest.raises(GeometryError, match=r"breaks through the part.*base_x is 40\.0 mm"):
        check_edit(str(script), {"hole_3_cbore_depth": 40.0})
    rows = check_edit(str(script), {"hole_1_cbore_depth": 9.0, "hole_2_cbore_depth": 6.5})
    assert {r["name"]: r["new"] for r in rows} == {"hole_1_cbore_depth": 9.0, "hole_2_cbore_depth": 6.5}


def test_edit_countersink_depth_cannot_break_through_or_pass_blind_floor(tmp_path):
    script = tmp_path / "csk_plate.py"
    script.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import math\nimport cadquery as cq\n\n"
        "# --- parameters ---\n"
        "base_x           = 40.0\n"
        "base_y           = 30.0\n"
        "base_t           = 6.0\n"
        "base_cx          = 0.0\n"
        "base_cy          = 0.0\n"
        "base_z0          = 0.0\n"
        "hole_1_d         = 6.0\n"
        "hole_1_x         = -8.0\n"
        "hole_1_y         = 0.0\n"
        "hole_1_csk_d     = 12.0\n"
        "hole_1_csk_angle = 90.0\n"
        "hole_2_d         = 6.0\n"
        "hole_2_x         = 8.0\n"
        "hole_2_y         = 0.0\n"
        "hole_2_depth     = 4.0\n"
        "hole_2_csk_d     = 10.0\n"
        "hole_2_csk_angle = 90.0\n\n"
        "# --- model ---\n"
        "result = cq.Workplane('XY', origin=(base_cx, base_cy, base_z0)).box(base_x, base_y, base_t, centered=(True, True, False))\n",
        encoding="utf-8",
    )
    # 90 deg angle: csk_depth = (csk_d - 6) / 2. At csk_d=18, depth=6 >= base_t(6).
    with pytest.raises(GeometryError, match=r"break through the part.*base_t is 6\.0 mm"):
        check_edit(str(script), {"hole_1_csk_d": 18.0})
    # Narrowing angle to 30 deg at csk_d=12 gives depth = 3 / tan(15 deg) ~= 11.2 >= base_t(6).
    with pytest.raises(GeometryError, match=r"break through the part.*base_t is 6\.0 mm"):
        check_edit(str(script), {"hole_1_csk_angle": 30.0})
    # Blind hole_2_depth=4: at csk_d=14 (90 deg), depth=4 >= 4.
    with pytest.raises(GeometryError, match=r"deeper than hole_2_depth \(4\.0 mm\)"):
        check_edit(str(script), {"hole_2_csk_d": 14.0})
    rows = check_edit(str(script), {"hole_1_csk_d": 14.0, "hole_2_csk_d": 12.0})
    assert {r["name"]: r["new"] for r in rows} == {"hole_1_csk_d": 14.0, "hole_2_csk_d": 12.0}


def test_edit_colliding_hole_rim_and_floor_fillets_are_refused(tmp_path):
    script = tmp_path / "filleted_holes.py"
    script.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "base_x           = 50.0\n"
        "base_y           = 40.0\n"
        "base_t           = 10.0\n"
        "base_cx          = 0.0\n"
        "base_cy          = 0.0\n"
        "base_z0          = 0.0\n"
        "hole_1_d         = 10.0\n"
        "hole_1_x         = -12.0\n"
        "hole_1_y         = 0.0\n"
        "hole_1_rim_r     = 2.0\n"
        "hole_1_bot_rim_r = 2.0\n"
        "hole_2_d         = 10.0\n"
        "hole_2_x         = 12.0\n"
        "hole_2_y         = 0.0\n"
        "hole_2_depth     = 6.0\n"
        "hole_2_rim_r     = 1.5\n"
        "hole_2_floor_r   = 1.5\n\n"
        "# --- model ---\n"
        "result = cq.Workplane('XY', origin=(base_cx, base_cy, base_z0)).box(base_x, base_y, base_t, centered=(True, True, False))\n",
        encoding="utf-8",
    )
    with pytest.raises(GeometryError, match=r"do not both fit in the base thickness \(10\.0 mm\)"):
        check_edit(str(script), {"hole_1_rim_r": 6.0, "hole_1_bot_rim_r": 4.0})
    with pytest.raises(GeometryError, match=r"is at least the blind depth \(6\.0 mm\)"):
        check_edit(str(script), {"hole_2_rim_r": 6.0})
    with pytest.raises(GeometryError, match=r"do not both fit in the blind depth \(6\.0 mm\)"):
        check_edit(str(script), {"hole_2_rim_r": 3.5, "hole_2_floor_r": 2.5})
    rows = check_edit(str(script), {"hole_1_rim_r": 4.0, "hole_1_bot_rim_r": 4.0, "hole_2_rim_r": 2.5, "hole_2_floor_r": 2.5})
    assert {r["name"]: r["new"] for r in rows} == {
        "hole_1_rim_r": 4.0, "hole_1_bot_rim_r": 4.0, "hole_2_rim_r": 2.5, "hole_2_floor_r": 2.5,
    }


def test_edit_colliding_boss_fillet_and_chamfer_are_refused(tmp_path):
    script = tmp_path / "boss_fillet_chamfer.py"
    script.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "base_x           = 60.0\n"
        "base_y           = 40.0\n"
        "base_t           = 10.0\n"
        "base_cx          = 0.0\n"
        "base_cy          = 0.0\n"
        "base_z0          = 0.0\n"
        "boss_1_d         = 16.0\n"
        "boss_1_h         = 10.0\n"
        "boss_1_fillet    = 2.0\n"
        "boss_1_x         = -15.0\n"
        "boss_1_y         = 0.0\n"
        "boss_1_chamfer   = 2.0\n"
        "boss_2_d         = 16.0\n"
        "boss_2_h         = 10.0\n"
        "boss_2_fillet    = 2.0\n"
        "boss_2_x         = 15.0\n"
        "boss_2_y         = 0.0\n"
        "boss_2_chamfer_h = 2.0\n"
        "boss_2_chamfer_w = 1.5\n\n"
        "# --- model ---\n"
        "result = cq.Workplane('XY', origin=(base_cx, base_cy, base_z0)).box(base_x, base_y, base_t, centered=(True, True, False))\n",
        encoding="utf-8",
    )
    with pytest.raises(GeometryError, match=r"do not both fit in the boss height \(10\.0 mm\)"):
        check_edit(str(script), {"boss_1_fillet": 6.0, "boss_1_chamfer": 4.0})
    with pytest.raises(GeometryError, match=r"do not both fit in the boss height \(10\.0 mm\)"):
        check_edit(str(script), {"boss_2_fillet": 5.5, "boss_2_chamfer_h": 4.5})
    rows = check_edit(str(script), {"boss_1_fillet": 4.0, "boss_1_chamfer": 4.0, "boss_2_fillet": 4.0, "boss_2_chamfer_h": 4.0})
    assert {r["name"]: r["new"] for r in rows} == {
        "boss_1_fillet": 4.0, "boss_1_chamfer": 4.0, "boss_2_fillet": 4.0, "boss_2_chamfer_h": 4.0,
    }



def test_edit_bottom_and_side_hole_rim_fillets_respect_axis_and_blind_depth(tmp_path):
    script = tmp_path / "side_and_bottom_rim_holes.py"
    script.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "base_x           = 12.0\n"
        "base_y           = 40.0\n"
        "base_t           = 40.0\n"
        "base_cx          = 0.0\n"
        "base_cy          = 0.0\n"
        "base_z0          = 0.0\n"
        "hole_1_d         = 6.0  # diameter (axis X)\n"
        "hole_1_y         = 0.0\n"
        "hole_1_z         = 20.0\n"
        "hole_1_rim_r     = 2.0\n"
        "hole_1_bot_rim_r = 2.0\n"
        "hole_2_d         = 6.0\n"
        "hole_2_x         = 0.0\n"
        "hole_2_y         = 12.0\n"
        "hole_2_depth     = 8.0\n"
        "hole_2_bot_rim_r = 1.5\n"
        "hole_2_floor_r   = 1.5\n\n"
        "# --- model ---\n"
        "result = cq.Workplane('XY', origin=(base_cx, base_cy, base_z0)).box(base_x, base_y, base_t, centered=(True, True, False))\n",
        encoding="utf-8",
    )
    with pytest.raises(GeometryError, match=r"is at least base_x \(12\.0 mm\)"):
        check_edit(str(script), {"hole_1_rim_r": 12.0})
    with pytest.raises(GeometryError, match=r"do not both fit in base_x \(12\.0 mm\)"):
        check_edit(str(script), {"hole_1_rim_r": 7.0, "hole_1_bot_rim_r": 5.0})
    with pytest.raises(GeometryError, match=r"is at least the blind depth \(8\.0 mm\)"):
        check_edit(str(script), {"hole_2_bot_rim_r": 8.0})
    with pytest.raises(GeometryError, match=r"do not both fit in the blind depth \(8\.0 mm\)"):
        check_edit(str(script), {"hole_2_bot_rim_r": 5.0, "hole_2_floor_r": 3.0})
    rows = check_edit(str(script), {
        "hole_1_rim_r": 4.0,
        "hole_1_bot_rim_r": 4.0,
        "hole_2_bot_rim_r": 2.5,
        "hole_2_floor_r": 2.5,
    })
    assert {r["name"]: r["new"] for r in rows} == {
        "hole_1_rim_r": 4.0,
        "hole_1_bot_rim_r": 4.0,
        "hole_2_bot_rim_r": 2.5,
        "hole_2_floor_r": 2.5,
    }


def test_edit_boss_draft_deg_out_of_range_is_refused(tmp_path):
    script = tmp_path / "tapered_boss.py"
    script.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "base_x           = 50.0\n"
        "base_y           = 40.0\n"
        "base_t           = 10.0\n"
        "base_cx          = 0.0\n"
        "base_cy          = 0.0\n"
        "base_z0          = 0.0\n"
        "boss_1_d         = 16.0\n"
        "boss_1_h         = 10.0\n"
        "boss_1_x         = 0.0\n"
        "boss_1_y         = 0.0\n"
        "boss_1_draft_deg = 5.0\n\n"
        "# --- model ---\n"
        "result = cq.Workplane('XY', origin=(base_cx, base_cy, base_z0)).box(base_x, base_y, base_t, centered=(True, True, False))\n",
        encoding="utf-8",
    )
    for bad in (89.0, 90.0, 120.0, -89.0, -120.0):
        with pytest.raises(GeometryError, match=r"is not a usable draft angle"):
            check_edit(str(script), {"boss_1_draft_deg": bad})
    rows = check_edit(str(script), {"boss_1_draft_deg": 10.0})
    assert {r["name"]: r["new"] for r in rows} == {"boss_1_draft_deg": 10.0}


def test_edit_hole_chamfer_limits_are_enforced(tmp_path):
    script = tmp_path / "chamfered_holes.py"
    script.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "base_x         = 50.0\n"
        "base_y         = 40.0\n"
        "base_t         = 10.0\n"
        "base_cx        = 0.0\n"
        "base_cy        = 0.0\n"
        "base_z0        = 0.0\n"
        "hole_1_d       = 8.0\n"
        "hole_1_x       = -12.0\n"
        "hole_1_y       = 0.0\n"
        "hole_1_chamfer = 1.0  # 45 degree chamfer from the +Z end\n"
        "hole_2_d       = 8.0\n"
        "hole_2_x       = 12.0\n"
        "hole_2_y       = 0.0\n"
        "hole_2_depth   = 6.0\n"
        "hole_2_chamfer = 1.0  # 45 degree chamfer from the +Z end\n"
        "hole_3_d       = 8.0\n"
        "hole_3_x       = 0.0\n"
        "hole_3_y       = 10.0\n"
        "hole_3_depth   = 7.0\n"
        "hole_3_chamfer = 1.0  # 45 degree taper at the inner end of the blind hole\n\n"
        "# --- model ---\n"
        "result = cq.Workplane('XY', origin=(base_cx, base_cy, base_z0)).box(base_x, base_y, base_t, centered=(True, True, False))\n",
        encoding="utf-8",
    )
    with pytest.raises(GeometryError, match=r"is at least the base thickness \(10\.0 mm\)"):
        check_edit(str(script), {"hole_1_chamfer": 10.0})
    with pytest.raises(GeometryError, match=r"is at least the blind depth \(6\.0 mm\)"):
        check_edit(str(script), {"hole_2_chamfer": 6.0})
    with pytest.raises(GeometryError, match=r"is at least the hole radius \(4\.0 mm\)"):
        check_edit(str(script), {"hole_3_chamfer": 4.0})
    with pytest.raises(GeometryError, match=r"breaks through the base thickness \(10\.0 mm\)"):
        check_edit(str(script), {"hole_3_chamfer": 3.0})
    rows = check_edit(str(script), {"hole_1_chamfer": 2.0, "hole_2_chamfer": 2.0, "hole_3_chamfer": 2.0})
    assert {r["name"]: r["new"] for r in rows} == {
        "hole_1_chamfer": 2.0, "hole_2_chamfer": 2.0, "hole_3_chamfer": 2.0,
    }


def test_edit_cbore_and_csk_collide_with_floor_or_bot_rim_fillet_are_refused(tmp_path):
    script = tmp_path / "cbore_csk_fillets.py"
    script.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "base_x             = 80.0\n"
        "base_y             = 40.0\n"
        "base_t             = 10.0\n"
        "base_cx            = 0.0\n"
        "base_cy            = 0.0\n"
        "base_z0            = 0.0\n"
        "hole_1_d           = 6.0\n"
        "hole_1_x           = -20.0\n"
        "hole_1_y           = 0.0\n"
        "hole_1_depth       = 6.0\n"
        "hole_1_floor_r     = 2.0\n"
        "hole_1_cbore_d     = 10.0\n"
        "hole_1_cbore_depth = 2.0\n"
        "hole_2_d           = 6.0\n"
        "hole_2_x           = -6.0\n"
        "hole_2_y           = 0.0\n"
        "hole_2_bot_rim_r   = 3.0\n"
        "hole_2_cbore_d     = 10.0\n"
        "hole_2_cbore_depth = 3.0\n"
        "hole_3_d           = 6.0\n"
        "hole_3_x           = 8.0\n"
        "hole_3_y           = 0.0\n"
        "hole_3_depth       = 6.0\n"
        "hole_3_floor_r     = 2.0\n"
        "hole_3_csk_d       = 10.0\n"
        "hole_3_csk_angle   = 90.0\n"
        "hole_4_d           = 6.0\n"
        "hole_4_x           = 22.0\n"
        "hole_4_y           = 0.0\n"
        "hole_4_bot_rim_r   = 4.0\n"
        "hole_4_csk_d       = 10.0\n"
        "hole_4_csk_angle   = 90.0\n\n"
        "# --- model ---\n"
        "result = cq.Workplane('XY', origin=(base_cx, base_cy, base_z0)).box(base_x, base_y, base_t, centered=(True, True, False))\n",
        encoding="utf-8",
    )
    with pytest.raises(GeometryError, match=r"do not both fit in the blind depth \(6\.0 mm\)"):
        check_edit(str(script), {"hole_1_cbore_depth": 4.0})
    with pytest.raises(GeometryError, match=r"do not both fit in base_t \(10\.0 mm\)"):
        check_edit(str(script), {"hole_2_cbore_depth": 7.0})
    with pytest.raises(GeometryError, match=r"collide with hole_3_floor_r=2\.0 in hole_3_depth \(6\.0 mm\)"):
        check_edit(str(script), {"hole_3_csk_d": 14.0})
    with pytest.raises(GeometryError, match=r"collide with hole_4_bot_rim_r=4\.0 in base_t \(10\.0 mm\)"):
        check_edit(str(script), {"hole_4_csk_d": 18.0})
    rows = check_edit(str(script), {
        "hole_1_cbore_depth": 3.0,
        "hole_2_cbore_depth": 5.0,
        "hole_3_csk_d": 12.0,
        "hole_4_csk_d": 14.0,
    })
    assert {r["name"]: r["new"] for r in rows} == {
        "hole_1_cbore_depth": 3.0,
        "hole_2_cbore_depth": 5.0,
        "hole_3_csk_d": 12.0,
        "hole_4_csk_d": 14.0,
    }


def test_edit_extrude_len_hole_rim_fillets_and_slot_depth_are_checked(tmp_path):
    script = tmp_path / "extrude_rim_and_slot.py"
    script.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "outline          = [(-30.0, -20.0), (30.0, -20.0), (30.0, 20.0), (-30.0, 20.0)]\n"
        "extrude_origin   = 0.0  # start along Z\n"
        "extrude_len      = 10.0\n"
        "hole_1_d         = 8.0\n"
        "hole_1_x         = -12.0\n"
        "hole_1_y         = 0.0\n"
        "hole_1_rim_r     = 2.0\n"
        "hole_1_bot_rim_r = 2.0\n"
        "slot_1_w         = 6.0\n"
        "slot_1_len       = 10.0\n"
        "slot_1_x         = 12.0\n"
        "slot_1_y         = 0.0\n"
        "slot_1_angle     = 0.0\n"
        "slot_1_depth     = 5.0\n\n"
        "# --- model ---\n"
        "result = cq.Workplane('XY').polyline(outline).close().extrude(extrude_len)\n",
        encoding="utf-8",
    )
    with pytest.raises(GeometryError, match=r"is at least extrude_len \(10\.0 mm\)"):
        check_edit(str(script), {"hole_1_rim_r": 10.0})
    with pytest.raises(GeometryError, match=r"do not both fit in extrude_len \(10\.0 mm\)"):
        check_edit(str(script), {"hole_1_rim_r": 6.0, "hole_1_bot_rim_r": 4.0})
    with pytest.raises(GeometryError, match=r"breaks through the plate \(extrude_len is 10\.0 mm\)"):
        check_edit(str(script), {"slot_1_depth": 10.0})
    rows = check_edit(str(script), {"hole_1_rim_r": 3.0, "hole_1_bot_rim_r": 3.0, "slot_1_depth": 7.0})
    assert {r["name"]: r["new"] for r in rows} == {
        "hole_1_rim_r": 3.0, "hole_1_bot_rim_r": 3.0, "slot_1_depth": 7.0,
    }


def test_edit_blind_hole_in_boss_must_stay_smaller_than_the_boss(tmp_path):
    outline = (
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "extrude_len  = 6.0\n"
        "extrude_0    = 0.0\n"
        "outline      = [[0.0, 0.0], [48.0, 0.0], [48.0, 18.0], [18.0, 18.0], [18.0, 40.0], [0.0, 40.0]]\n"
    )
    script = tmp_path / "boss_blind_hole.py"
    script.write_text(
        outline
        + "boss_1_d     = 12.0\n"
        "boss_1_h     = 8.0\n"
        "boss_1_x     = 10.0\n"
        "boss_1_y     = 9.0\n"
        "hole_1_d     = 4.0\n"
        "hole_1_x     = 10.0\n"
        "hole_1_y     = 9.0\n"
        "hole_1_depth = 5.0  # blind depth from the free end of boss_1\n\n"
        "# --- model ---\n"
        "result = None\n",
        encoding="utf-8",
    )
    with pytest.raises(GeometryError, match=r"hole_1_d=13.0 must be smaller than boss_1_d \(12.0\)"):
        check_edit(str(script), {"hole_1_d": 13.0})
    with pytest.raises(GeometryError, match=r"hole_1_d=4.0 must be smaller than boss_1_d \(3.0\)"):
        check_edit(str(script), {"boss_1_d": 3.0})
    rows = check_edit(str(script), {"hole_1_d": 11.0})
    assert {r["name"]: r["new"] for r in rows} == {"hole_1_d": 11.0}

    frustum = tmp_path / "bottom_frustum_blind_hole.py"
    frustum.write_text(
        outline
        + "boss_1_d     = 12.0\n"
        "boss_1_h     = 8.0\n"
        "boss_1_x     = 10.0\n"
        "boss_1_y     = 9.0\n"
        "boss_1_side  = -1.0\n"
        "boss_1_top_d = 9.75\n"
        "hole_1_d     = 4.0\n"
        "hole_1_x     = 10.0\n"
        "hole_1_y     = 9.0\n"
        "hole_1_depth = 5.0  # blind depth from the free end of boss_1\n\n"
        "# --- model ---\n"
        "result = None\n",
        encoding="utf-8",
    )
    with pytest.raises(GeometryError, match=r"hole_1_d=9.8 must be smaller than boss_1_top_d \(9.75\)"):
        check_edit(str(frustum), {"hole_1_d": 9.8})
    with pytest.raises(GeometryError, match=r"must be smaller than boss_1_top_d \(4.0\)"):
        check_edit(str(frustum), {"boss_1_top_d": 4.0})
    rows = check_edit(str(frustum), {"hole_1_d": 9.0})
    assert {r["name"]: r["new"] for r in rows} == {"hole_1_d": 9.0}

    plate_hole = tmp_path / "plate_hole_into_boss.py"
    plate_hole.write_text(
        outline
        + "boss_1_d     = 12.0\n"
        "boss_1_h     = 8.0\n"
        "boss_1_x     = 10.0\n"
        "boss_1_y     = 9.0\n"
        "hole_1_d     = 4.0\n"
        "hole_1_x     = 10.0\n"
        "hole_1_y     = 9.0\n"
        "hole_1_depth = 5.0  # blind depth from the bottom face, inside boss_1\n\n"
        "# --- model ---\n"
        "result = None\n",
        encoding="utf-8",
    )
    with pytest.raises(GeometryError, match=r"hole_1_d=12.0 must be smaller than boss_1_d \(12.0\)"):
        check_edit(str(plate_hole), {"hole_1_d": 12.0})

    drafted = tmp_path / "drafted_box_boss_blind_hole.py"
    drafted.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "base_x           = 50.0\n"
        "base_y           = 40.0\n"
        "base_t           = 10.0\n"
        "boss_1_d         = 16.0\n"
        "boss_1_h         = 10.0\n"
        "boss_1_x         = 0.0\n"
        "boss_1_y         = 0.0\n"
        "boss_1_draft_deg = 5.0\n"
        "hole_1_d         = 4.0\n"
        "hole_1_x         = 0.0\n"
        "hole_1_y         = 0.0\n"
        "hole_1_depth     = 5.0  # blind depth from the free end of boss_1\n\n"
        "# --- model ---\n"
        "result = None\n",
        encoding="utf-8",
    )
    with pytest.raises(GeometryError, match=r"hole_1_d=14.3 must be smaller than the free end of boss_1"):
        check_edit(str(drafted), {"hole_1_d": 14.3})
    rows = check_edit(str(drafted), {"hole_1_d": 14.2})
    assert {r["name"]: r["new"] for r in rows} == {"hole_1_d": 14.2}


def test_edit_slot_overlapping_a_hole_or_another_slot_is_refused(tmp_path):
    script = tmp_path / "slot_and_hole.py"
    script.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "base_x       = 60.0\n"
        "base_y       = 40.0\n"
        "base_t       = 10.0\n"
        "base_cx      = 0.0\n"
        "base_cy      = 0.0\n"
        "base_z0      = 0.0\n"
        "slot_1_len   = 20.0\n"
        "slot_1_w     = 6.0\n"
        "slot_1_x     = 0.0\n"
        "slot_1_y     = 0.0\n"
        "slot_1_angle = 0.0\n"
        "hole_1_d     = 6.0\n"
        "hole_1_x     = 17.0\n"
        "hole_1_y     = 0.0\n\n"
        "# --- model ---\n"
        "result = None\n",
        encoding="utf-8",
    )
    with pytest.raises(GeometryError, match=r"slot_1_w overlaps hole_1_d"):
        check_edit(str(script), {"hole_1_x": 15.0})
    with pytest.raises(GeometryError, match=r"slot_1_w overlaps hole_1_d"):
        check_edit(str(script), {"slot_1_len": 29.0})
    rows = check_edit(str(script), {"hole_1_x": 16.0})
    assert {r["name"]: r["new"] for r in rows} == {"hole_1_x": 16.0}

    two = tmp_path / "two_slots.py"
    two.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "base_x       = 60.0\n"
        "base_y       = 40.0\n"
        "base_t       = 10.0\n"
        "base_cx      = 0.0\n"
        "base_cy      = 0.0\n"
        "base_z0      = 0.0\n"
        "slot_1_len   = 20.0\n"
        "slot_1_w     = 6.0\n"
        "slot_1_x     = 0.0\n"
        "slot_1_y     = 0.0\n"
        "slot_1_angle = 0.0\n"
        "slot_2_len   = 20.0\n"
        "slot_2_w     = 6.0\n"
        "slot_2_x     = 0.0\n"
        "slot_2_y     = 7.0\n"
        "slot_2_angle = 0.0\n\n"
        "# --- model ---\n"
        "result = None\n",
        encoding="utf-8",
    )
    with pytest.raises(GeometryError, match=r"slot_1_w overlaps slot_2_w"):
        check_edit(str(two), {"slot_2_y": 5.0})
    with pytest.raises(GeometryError, match=r"slot_1_w overlaps slot_2_w"):
        check_edit(str(two), {"slot_2_angle": 90.0, "slot_2_y": 0.0})
    rows = check_edit(str(two), {"slot_2_y": 6.0})
    assert {r["name"]: r["new"] for r in rows} == {"slot_2_y": 6.0}

    row = tmp_path / "slot_and_row.py"
    row.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "base_x           = 60.0\n"
        "base_y           = 40.0\n"
        "base_t           = 10.0\n"
        "base_cx          = 0.0\n"
        "base_cy          = 0.0\n"
        "base_z0          = 0.0\n"
        "slot_1_len       = 20.0\n"
        "slot_1_w         = 6.0\n"
        "slot_1_x         = 0.0\n"
        "slot_1_y         = 0.0\n"
        "slot_1_angle     = 0.0\n"
        "hole_row_1_d     = 6.0\n"
        "hole_row_1_n     = 3\n"
        "hole_row_1_pitch = 10.0\n"
        "hole_row_1_x     = -10.0\n"
        "hole_row_1_y     = 12.0\n\n"
        "# --- model ---\n"
        "result = None\n",
        encoding="utf-8",
    )
    with pytest.raises(GeometryError, match=r"slot_1_w overlaps hole_row_1_d"):
        check_edit(str(row), {"hole_row_1_y": 5.0})
    rows = check_edit(str(row), {"hole_row_1_y": 6.0})
    assert {r["name"]: r["new"] for r in rows} == {"hole_row_1_y": 6.0}


def test_edit_counterbore_or_countersink_overlapping_a_neighbour_is_refused(tmp_path):
    script = tmp_path / "cbore_and_hole.py"
    script.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "base_x           = 60.0\n"
        "base_y           = 40.0\n"
        "base_t           = 10.0\n"
        "base_cx          = 0.0\n"
        "base_cy          = 0.0\n"
        "base_z0          = 0.0\n"
        "hole_1_d         = 6.0\n"
        "hole_1_x         = -6.0\n"
        "hole_1_y         = 0.0\n"
        "hole_1_cbore_d   = 12.0\n"
        "hole_1_cbore_depth = 3.0\n"
        "hole_2_d         = 6.0\n"
        "hole_2_x         = 6.0\n"
        "hole_2_y         = 0.0\n\n"
        "# --- model ---\n"
        "result = None\n",
        encoding="utf-8",
    )
    with pytest.raises(GeometryError, match=r"hole_1_cbore_d overlaps hole_2_d"):
        check_edit(str(script), {"hole_2_x": 2.0})
    with pytest.raises(GeometryError, match=r"hole_1_cbore_d overlaps hole_2_d"):
        check_edit(str(script), {"hole_1_cbore_d": 18.5})
    rows = check_edit(str(script), {"hole_2_x": 3.0})
    assert {r["name"]: r["new"] for r in rows} == {"hole_2_x": 3.0}

    csk = tmp_path / "csk_and_slot.py"
    csk.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "base_x         = 60.0\n"
        "base_y         = 40.0\n"
        "base_t         = 10.0\n"
        "base_cx        = 0.0\n"
        "base_cy        = 0.0\n"
        "base_z0        = 0.0\n"
        "hole_1_d       = 6.0\n"
        "hole_1_x       = -6.0\n"
        "hole_1_y       = 0.0\n"
        "hole_1_csk_d   = 12.0\n"
        "hole_1_csk_angle = 90.0\n"
        "slot_1_len     = 10.0\n"
        "slot_1_w       = 4.0\n"
        "slot_1_x       = 4.0\n"
        "slot_1_y       = 0.0\n"
        "slot_1_angle   = 90.0\n\n"
        "# --- model ---\n"
        "result = None\n",
        encoding="utf-8",
    )
    with pytest.raises(GeometryError, match=r"slot_1_w overlaps hole_1_csk_d"):
        check_edit(str(csk), {"slot_1_x": 1.0})
    rows = check_edit(str(csk), {"slot_1_x": 2.0})
    assert {r["name"]: r["new"] for r in rows} == {"slot_1_x": 2.0}


def test_edit_hole_chamfer_or_rim_fillet_overlapping_a_neighbour_is_refused(tmp_path):
    chamf = tmp_path / "chamfer_and_hole.py"
    chamf.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "base_x         = 60.0\n"
        "base_y         = 40.0\n"
        "base_t         = 10.0\n"
        "base_cx        = 0.0\n"
        "base_cy        = 0.0\n"
        "base_z0        = 0.0\n"
        "hole_1_d       = 6.0\n"
        "hole_1_x       = -6.0\n"
        "hole_1_y       = 0.0\n"
        "hole_1_chamfer = 1.5  # outer edge\n"
        "hole_2_d       = 6.0\n"
        "hole_2_x       = 6.0\n"
        "hole_2_y       = 0.0\n\n"
        "# --- model ---\n"
        "result = None\n",
        encoding="utf-8",
    )
    # hole_1 mouth radius is 3 + 1.5 = 4.5, hole_2 radius is 3 -> minimum centre gap 7.5
    with pytest.raises(GeometryError, match=r"hole_1_chamfer overlaps hole_2_d"):
        check_edit(str(chamf), {"hole_2_x": 1.0})
    rows = check_edit(str(chamf), {"hole_2_x": 1.5})
    assert {r["name"]: r["new"] for r in rows} == {"hole_2_x": 1.5}

    # An inner blind-hole taper narrows inward and must not expand the outer radius.
    inner = tmp_path / "inner_chamfer_and_hole.py"
    inner.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "base_x         = 60.0\n"
        "base_y         = 40.0\n"
        "base_t         = 12.0\n"
        "base_cx        = 0.0\n"
        "base_cy        = 0.0\n"
        "base_z0        = 0.0\n"
        "hole_1_d       = 6.0\n"
        "hole_1_depth   = 6.0\n"
        "hole_1_x       = -6.0\n"
        "hole_1_y       = 0.0\n"
        "hole_1_chamfer = 2.0  # inner end of the blind hole\n"
        "hole_2_d       = 6.0\n"
        "hole_2_x       = 6.0\n"
        "hole_2_y       = 0.0\n\n"
        "# --- model ---\n"
        "result = None\n",
        encoding="utf-8",
    )
    rows = check_edit(str(inner), {"hole_2_x": 0.0})
    assert {r["name"]: r["new"] for r in rows} == {"hole_2_x": 0.0}

    # Rim fillet vs slot and bottom rim fillet vs neighbour hole.
    rim = tmp_path / "rim_and_slot.py"
    rim.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "base_x           = 60.0\n"
        "base_y           = 40.0\n"
        "base_t           = 10.0\n"
        "base_cx          = 0.0\n"
        "base_cy          = 0.0\n"
        "base_z0          = 0.0\n"
        "hole_1_d         = 6.0\n"
        "hole_1_x         = -6.0\n"
        "hole_1_y         = 0.0\n"
        "hole_1_rim_r     = 2.0\n"
        "hole_1_bot_rim_r = 1.0\n"
        "slot_1_len       = 10.0\n"
        "slot_1_w         = 4.0\n"
        "slot_1_x         = 4.0\n"
        "slot_1_y         = 0.0\n"
        "slot_1_angle     = 90.0\n\n"
        "# --- model ---\n"
        "result = None\n",
        encoding="utf-8",
    )
    # hole_1 rim radius is 3 + 2 = 5, slot half-width is 2 -> min centre gap 7
    with pytest.raises(GeometryError, match=r"slot_1_w overlaps hole_1_rim_r"):
        check_edit(str(rim), {"slot_1_x": 0.5})
    rows = check_edit(str(rim), {"slot_1_x": 1.0})
    assert {r["name"]: r["new"] for r in rows} == {"slot_1_x": 1.0}
    with pytest.raises(GeometryError, match=r"slot_1_w overlaps hole_1_bot_rim_r"):
        check_edit(str(rim), {"hole_1_bot_rim_r": 5.5, "slot_1_x": 2.0})


def test_edit_hole_chamfer_colliding_with_floor_or_bottom_rim_fillet_is_refused(tmp_path):
    blind = tmp_path / "blind_chamfer_floor.py"
    blind.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "base_x         = 40.0\n"
        "base_y         = 40.0\n"
        "base_t         = 12.0\n"
        "base_cx        = 0.0\n"
        "base_cy        = 0.0\n"
        "base_z0        = 0.0\n"
        "hole_1_d       = 8.0\n"
        "hole_1_depth   = 6.0\n"
        "hole_1_x       = 0.0\n"
        "hole_1_y       = 0.0\n"
        "hole_1_chamfer = 1.0\n"
        "hole_1_floor_r = 1.5\n\n"
        "# --- model ---\n"
        "result = None\n",
        encoding="utf-8",
    )
    with pytest.raises(GeometryError, match=r"hole_1_chamfer=4.5 and hole_1_floor_r=1.5 do not both fit"):
        check_edit(str(blind), {"hole_1_chamfer": 4.5})
    rows = check_edit(str(blind), {"hole_1_chamfer": 4.0})
    assert {r["name"]: r["new"] for r in rows} == {"hole_1_chamfer": 4.0}

    through = tmp_path / "through_chamfer_bot_rim.py"
    through.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "outline_xy       = [(0.0, 0.0), (40.0, 0.0), (40.0, 40.0), (0.0, 40.0)]\n"
        "extrude_len      = 8.0\n"
        "hole_1_d         = 8.0\n"
        "hole_1_x         = 20.0\n"
        "hole_1_y         = 20.0\n"
        "hole_1_chamfer   = 1.0\n"
        "hole_1_bot_rim_r = 2.0\n\n"
        "# --- model ---\n"
        "result = None\n",
        encoding="utf-8",
    )
    with pytest.raises(GeometryError, match=r"hole_1_chamfer=6\.0 and hole_1_bot_rim_r=2\.0 do not both fit in extrude_len"):
        check_edit(str(through), {"hole_1_chamfer": 6.0})
    rows = check_edit(str(through), {"hole_1_chamfer": 5.5})
    assert {r["name"]: r["new"] for r in rows} == {"hole_1_chamfer": 5.5}


def test_edit_overlapping_x_or_y_holes_is_refused(tmp_path):
    x_holes = tmp_path / "x_holes.py"
    x_holes.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "base_x   = 40.0\n"
        "base_y   = 40.0\n"
        "base_t   = 20.0\n"
        "base_cx  = 0.0\n"
        "base_cy  = 0.0\n"
        "base_z0  = 0.0\n"
        "hole_1_d = 6.0  # axis X\n"
        "hole_1_y = -6.0\n"
        "hole_1_z = 10.0\n"
        "hole_2_d = 6.0  # axis X\n"
        "hole_2_y = 6.0\n"
        "hole_2_z = 10.0\n\n"
        "# --- model ---\n"
        "result = None\n",
        encoding="utf-8",
    )
    with pytest.raises(GeometryError, match=r"hole_1_d overlaps hole_2_d"):
        check_edit(str(x_holes), {"hole_2_y": -1.0})
    rows = check_edit(str(x_holes), {"hole_2_y": 0.0})
    assert {r["name"]: r["new"] for r in rows} == {"hole_2_y": 0.0}

    y_holes = tmp_path / "y_holes.py"
    y_holes.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "base_x         = 40.0\n"
        "base_y         = 40.0\n"
        "base_t         = 20.0\n"
        "base_cx        = 0.0\n"
        "base_cy        = 0.0\n"
        "base_z0        = 0.0\n"
        "hole_1_d       = 6.0  # axis Y\n"
        "hole_1_x       = -6.0\n"
        "hole_1_z       = 10.0\n"
        "hole_1_cbore_d = 10.0\n"
        "hole_1_cbore_depth = 3.0\n"
        "hole_2_d       = 6.0  # axis Y\n"
        "hole_2_x       = 6.0\n"
        "hole_2_z       = 10.0\n\n"
        "# --- model ---\n"
        "result = None\n",
        encoding="utf-8",
    )
    with pytest.raises(GeometryError, match=r"hole_1_cbore_d overlaps hole_2_d"):
        check_edit(str(y_holes), {"hole_2_x": 1.0})
    rows = check_edit(str(y_holes), {"hole_2_x": 2.0})
    assert {r["name"]: r["new"] for r in rows} == {"hole_2_x": 2.0}


def test_edit_boss_fillet_leaving_host_face_is_refused(tmp_path):
    box = tmp_path / "box_boss_fillet.py"
    box.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "base_x        = 40.0\n"
        "base_y        = 40.0\n"
        "base_t        = 10.0\n"
        "base_cx       = 0.0\n"
        "base_cy       = 0.0\n"
        "base_z0       = 0.0\n"
        "boss_1_d      = 12.0\n"
        "boss_1_h      = 10.0\n"
        "boss_1_x      = 12.0\n"
        "boss_1_y      = 0.0\n"
        "boss_1_fillet = 1.5\n\n"
        "# --- model ---\n"
        "result = None\n",
        encoding="utf-8",
    )
    # boss_1_x=12 + radius 6 + fillet 3 = 21 > base_x/2 (20)
    with pytest.raises(GeometryError, match=r"boss_1_fillet past the boss wall"):
        check_edit(str(box), {"boss_1_fillet": 3.0})
    rows = check_edit(str(box), {"boss_1_fillet": 1.8})
    assert {r["name"]: r["new"] for r in rows} == {"boss_1_fillet": 1.8}

    outline = tmp_path / "outline_boss_fillet.py"
    outline.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "outline       = [(0.0, 0.0), (40.0, 0.0), (40.0, 40.0), (0.0, 40.0)]\n"
        "extrude_len   = 10.0\n"
        "boss_1_d      = 12.0\n"
        "boss_1_h      = 10.0\n"
        "boss_1_x      = 32.0\n"
        "boss_1_y      = 20.0\n"
        "boss_1_fillet = 1.5\n\n"
        "# --- model ---\n"
        "result = None\n",
        encoding="utf-8",
    )
    with pytest.raises(GeometryError, match=r"boss_1_fillet past the boss wall"):
        check_edit(str(outline), {"boss_1_fillet": 3.0})
    rows = check_edit(str(outline), {"boss_1_fillet": 1.8})
    assert {r["name"]: r["new"] for r in rows} == {"boss_1_fillet": 1.8}


def test_edit_keeps_coaxial_y_holes_but_refuses_moving_a_hole_onto_another(tmp_path):
    # Like the Prusa y-rod-holder: hole_1 and hole_2 are Y holes on one shared
    # axis, and hole_2 adds a counterbore. They are cuts of the same bore.
    coaxial = tmp_path / "coaxial_y.py"
    coaxial.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "base_x             = 40.0\n"
        "base_y             = 40.0\n"
        "base_t             = 20.0\n"
        "base_cx            = 0.0\n"
        "base_cy            = 0.0\n"
        "base_z0            = 0.0\n"
        "hole_1_d           = 3.3  # axis Y\n"
        "hole_1_x           = -11.65\n"
        "hole_1_z           = 5.0\n"
        "hole_1_chamfer     = 0.5\n"
        "hole_2_d           = 3.3  # axis Y\n"
        "hole_2_x           = -11.65\n"
        "hole_2_z           = 5.0\n"
        "hole_2_cbore_d     = 6.3\n"
        "hole_2_cbore_depth = 3.5\n"
        "hole_3_d           = 3.3  # axis Y\n"
        "hole_3_x           = 8.0\n"
        "hole_3_z           = 5.0\n\n"
        "# --- model ---\n"
        "result = None\n",
        encoding="utf-8",
    )
    rows = check_edit(str(coaxial), {"hole_3_d": 3.8})
    assert {r["name"]: r["new"] for r in rows} == {"hole_3_d": 3.8}
    rows = check_edit(str(coaxial), {"hole_1_d": 3.8})
    assert {r["name"]: r["new"] for r in rows} == {"hole_1_d": 3.8}
    # A hole that starts on its own axis is still refused when moved onto another.
    with pytest.raises(GeometryError, match=r"overlaps"):
        check_edit(str(coaxial), {"hole_3_x": -11.65})
    with pytest.raises(GeometryError, match=r"overlaps"):
        check_edit(str(coaxial), {"hole_3_x": -8.0})


def test_edit_combined_boss_fillet_and_top_d_leaving_host_face_are_refused(tmp_path):
    part = tmp_path / "combined_boss_fillet.py"
    part.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "outline_z1     = [(0.0, 0.0), (40.0, 0.0), (40.0, 40.0), (0.0, 40.0)]\n"
        "extrude_z1_0   = 0.0\n"
        "extrude_z1_len = 10.0\n"
        "outline_z2     = [(0.0, 0.0), (20.0, 0.0), (20.0, 20.0), (0.0, 20.0)]\n"
        "extrude_z2_0   = 10.0\n"
        "extrude_z2_len = 10.0\n"
        "boss_1_d       = 10.0\n"
        "boss_1_top_d   = 10.0\n"
        "boss_1_h       = 8.0  # height above extrude_z1\n"
        "boss_1_x       = 32.0\n"
        "boss_1_y       = 25.0\n"
        "boss_1_fillet  = 1.5\n\n"
        "# --- model ---\n"
        "result = solid_z1.union(solid_z2)\n",
        encoding="utf-8",
    )
    # boss_1_x=32 + radius 5 + fillet 3.5 = 40.5 > 40
    with pytest.raises(GeometryError, match=r"boss_1_fillet=3.5 does not fit"):
        check_edit(str(part), {"boss_1_fillet": 3.5})
    # boss_1_x=32 + top_d/2 (9) = 41 > 40
    with pytest.raises(GeometryError, match=r"boss_1_top_d=18.0 does not fit"):
        check_edit(str(part), {"boss_1_top_d": 18.0})
    rows = check_edit(str(part), {"boss_1_fillet": 2.0, "boss_1_top_d": 12.0})
    assert {r["name"]: r["new"] for r in rows} == {"boss_1_fillet": 2.0, "boss_1_top_d": 12.0}


def test_edit_outline_fillet_counts_hole_chamfer_rim_and_boss_fillet(tmp_path):
    # Corner at (0, 0) with outline_fillet_r=8 has center at (8, 8).
    # Feature at (19, 8) is distance 11 from (8, 8), so radius > 3 crosses the corner.
    hole_part = tmp_path / "outline_fillet_hole.py"
    hole_part.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "outline          = [(0.0, 0.0), (40.0, 0.0), (40.0, 40.0), (0.0, 40.0)]\n"
        "extrude_len      = 10.0\n"
        "outline_fillet_r = 8.0\n"
        "hole_1_d         = 4.0\n"
        "hole_1_x         = 19.0\n"
        "hole_1_y         = 8.0\n"
        "hole_1_chamfer   = 0.5\n\n"
        "# --- model ---\n"
        "result = None\n",
        encoding="utf-8",
    )
    # radius = 2 + 1.5 = 3.5 -> 8 + 3.5 = 11.5 > 11.05
    with pytest.raises(GeometryError, match=r"hole_1_chamfer=.*crosses a rounded corner"):
        check_edit(str(hole_part), {"hole_1_chamfer": 1.5})
    rows = check_edit(str(hole_part), {"hole_1_chamfer": 0.8})
    assert {r["name"]: r["new"] for r in rows} == {"hole_1_chamfer": 0.8}

    rim_part = tmp_path / "outline_fillet_rim.py"
    rim_part.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "outline          = [(0.0, 0.0), (40.0, 0.0), (40.0, 40.0), (0.0, 40.0)]\n"
        "extrude_len      = 10.0\n"
        "outline_fillet_r = 8.0\n"
        "hole_1_d         = 4.0\n"
        "hole_1_x         = 19.0\n"
        "hole_1_y         = 8.0\n"
        "hole_1_rim_r     = 0.5\n\n"
        "# --- model ---\n"
        "result = None\n",
        encoding="utf-8",
    )
    with pytest.raises(GeometryError, match=r"hole_1_rim_r=.*crosses a rounded corner"):
        check_edit(str(rim_part), {"hole_1_rim_r": 1.5})

    boss_part = tmp_path / "outline_fillet_boss.py"
    boss_part.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "outline          = [(0.0, 0.0), (40.0, 0.0), (40.0, 40.0), (0.0, 40.0)]\n"
        "extrude_len      = 10.0\n"
        "outline_fillet_r = 8.0\n"
        "boss_1_d         = 4.0\n"
        "boss_1_h         = 8.0\n"
        "boss_1_x         = 19.0\n"
        "boss_1_y         = 8.0\n"
        "boss_1_fillet    = 0.5\n\n"
        "# --- model ---\n"
        "result = None\n",
        encoding="utf-8",
    )
    with pytest.raises(GeometryError, match=r"boss_1_fillet=.*crosses a rounded corner"):
        check_edit(str(boss_part), {"boss_1_fillet": 1.5})
    rows = check_edit(str(boss_part), {"boss_1_fillet": 0.8})
    assert {r["name"]: r["new"] for r in rows} == {"boss_1_fillet": 0.8}


def test_edit_extrude_draft_counts_hole_chamfer_and_rim_fillet(tmp_path):
    # 40x40 square extruded 10 mm with 10 deg draft shrinks each edge inward by ~1.763 mm.
    # Hole at x=6.0 has ~4.237 mm clearance to the drafted top edge.
    chamf = tmp_path / "draft_hole_chamfer.py"
    chamf.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "outline        = [(0.0, 0.0), (40.0, 0.0), (40.0, 40.0), (0.0, 40.0)]\n"
        "extrude_len    = 10.0\n"
        "extrude_draft  = 10.0\n"
        "hole_1_d       = 6.0\n"
        "hole_1_x       = 6.0\n"
        "hole_1_y       = 20.0\n"
        "hole_1_chamfer = 0.5\n\n"
        "# --- model ---\n"
        "result = None\n",
        encoding="utf-8",
    )
    # radius = 3.0 + 1.5 = 4.5 > 4.237 -> leaves drafted outline
    with pytest.raises(GeometryError, match=r"hole_1_chamfer=.*leaves the drafted outline"):
        check_edit(str(chamf), {"hole_1_chamfer": 1.5})
    rows = check_edit(str(chamf), {"hole_1_chamfer": 1.0})
    assert {r["name"]: r["new"] for r in rows} == {"hole_1_chamfer": 1.0}

    rim = tmp_path / "draft_hole_rim.py"
    rim.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "outline       = [(0.0, 0.0), (40.0, 0.0), (40.0, 40.0), (0.0, 40.0)]\n"
        "extrude_len   = 10.0\n"
        "extrude_draft = 10.0\n"
        "hole_1_d      = 6.0\n"
        "hole_1_x      = 6.0\n"
        "hole_1_y      = 20.0\n"
        "hole_1_rim_r  = 0.5\n\n"
        "# --- model ---\n"
        "result = None\n",
        encoding="utf-8",
    )
    with pytest.raises(GeometryError, match=r"hole_1_rim_r=.*leaves the drafted outline"):
        check_edit(str(rim), {"hole_1_rim_r": 1.5})

    inner = tmp_path / "draft_inner_chamfer.py"
    inner.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "outline        = [(0.0, 0.0), (40.0, 0.0), (40.0, 40.0), (0.0, 40.0)]\n"
        "extrude_len    = 10.0\n"
        "extrude_draft  = 10.0\n"
        "hole_1_d       = 6.0\n"
        "hole_1_x       = 6.0\n"
        "hole_1_y       = 20.0\n"
        "hole_1_depth   = 6.0\n"
        "hole_1_chamfer = 0.5  # inner end of the blind hole\n\n"
        "# --- model ---\n"
        "result = None\n",
        encoding="utf-8",
    )
    # Inner blind-hole taper narrows the floor instead of widening the mouth.
    rows = check_edit(str(inner), {"hole_1_chamfer": 1.5})
    assert {r["name"]: r["new"] for r in rows} == {"hole_1_chamfer": 1.5}


def test_edit_tapered_boss_top_round_and_chamfer_check_free_end_radius(tmp_path):
    tapered = tmp_path / "tapered_boss_top_r.py"
    tapered.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "base_x       = 40.0\n"
        "base_y       = 40.0\n"
        "base_t       = 10.0\n"
        "base_cx      = 0.0\n"
        "base_cy      = 0.0\n"
        "base_z0      = 0.0\n"
        "boss_1_d     = 16.0\n"
        "boss_1_top_d = 8.0\n"
        "boss_1_h     = 10.0\n"
        "boss_1_x     = 0.0\n"
        "boss_1_y     = 0.0\n"
        "boss_1_top_r = 2.0\n\n"
        "# --- model ---\n"
        "result = None\n",
        encoding="utf-8",
    )
    # Free-end radius is boss_1_top_d / 2 = 4.0 (smaller than boss_1_d / 2 = 8.0).
    with pytest.raises(GeometryError, match=r"boss_1_top_r=4.0 is at least half of boss_1_top_d"):
        check_edit(str(tapered), {"boss_1_top_r": 4.0})
    with pytest.raises(GeometryError, match=r"boss_1_top_r=2.0 is at least half of boss_1_top_d"):
        check_edit(str(tapered), {"boss_1_top_d": 4.0})
    rows = check_edit(str(tapered), {"boss_1_top_r": 3.0})
    assert {r["name"]: r["new"] for r in rows} == {"boss_1_top_r": 3.0}

    drafted = tmp_path / "drafted_boss_chamfer.py"
    drafted.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "base_x           = 40.0\n"
        "base_y           = 40.0\n"
        "base_t           = 10.0\n"
        "base_cx          = 0.0\n"
        "base_cy          = 0.0\n"
        "base_z0          = 0.0\n"
        "boss_1_d         = 16.0\n"
        "boss_1_h         = 10.0\n"
        "boss_1_draft_deg = 20.0\n"
        "boss_1_x         = 0.0\n"
        "boss_1_y         = 0.0\n"
        "boss_1_chamfer   = 1.0\n\n"
        "# --- model ---\n"
        "result = None\n",
        encoding="utf-8",
    )
    # Free-end radius = 8 - 10 * tan(20 deg) ~= 4.36 mm.
    with pytest.raises(GeometryError, match=r"boss_1_chamfer=4.5 is at least the boss radius"):
        check_edit(str(drafted), {"boss_1_chamfer": 4.5})
    rows = check_edit(str(drafted), {"boss_1_chamfer": 3.0})
    assert {r["name"]: r["new"] for r in rows} == {"boss_1_chamfer": 3.0}


def test_edit_boss_free_end_hole_mouth_must_stay_smaller_than_boss(tmp_path):
    free_end = tmp_path / "boss_free_end_cbore.py"
    free_end.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "outline            = [(0.0, 0.0), (40.0, 0.0), (40.0, 40.0), (0.0, 40.0)]\n"
        "extrude_len        = 10.0\n"
        "boss_1_d           = 12.0\n"
        "boss_1_h           = 10.0\n"
        "boss_1_x           = 20.0\n"
        "boss_1_y           = 20.0\n"
        "hole_1_d           = 6.0\n"
        "hole_1_x           = 20.0\n"
        "hole_1_y           = 20.0\n"
        "hole_1_depth       = 8.0  # from free end of boss_1\n"
        "hole_1_cbore_d     = 9.0\n"
        "hole_1_cbore_depth = 3.0\n\n"
        "# --- model ---\n"
        "result = None\n",
        encoding="utf-8",
    )
    with pytest.raises(GeometryError, match=r"hole_1_cbore_d=12.0 must be smaller than boss_1_d"):
        check_edit(str(free_end), {"hole_1_cbore_d": 12.0})
    rows = check_edit(str(free_end), {"hole_1_cbore_d": 10.0})
    assert {r["name"]: r["new"] for r in rows} == {"hole_1_cbore_d": 10.0}

    # A hole that opens on the plate face and stops inside the boss on the other
    # side only puts its plain bore inside the boss, not its plate-face counterbore.
    from_plate = tmp_path / "plate_cbore_into_boss.py"
    from_plate.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "outline            = [(0.0, 0.0), (40.0, 0.0), (40.0, 40.0), (0.0, 40.0)]\n"
        "extrude_len        = 10.0\n"
        "boss_1_d           = 10.0\n"
        "boss_1_h           = 10.0\n"
        "boss_1_x           = 20.0\n"
        "boss_1_y           = 20.0\n"
        "hole_1_d           = 6.0\n"
        "hole_1_x           = 20.0\n"
        "hole_1_y           = 20.0\n"
        "hole_1_depth       = 14.0  # stops inside boss_1\n"
        "hole_1_cbore_d     = 11.0\n"
        "hole_1_cbore_depth = 3.0\n\n"
        "# --- model ---\n"
        "result = None\n",
        encoding="utf-8",
    )
    rows = check_edit(str(from_plate), {"hole_1_cbore_d": 12.0})
    assert {r["name"]: r["new"] for r in rows} == {"hole_1_cbore_d": 12.0}


def test_edit_blind_hole_depth_on_outline_and_combined_extrusions(tmp_path):
    # Single outline scripts say "blind depth from the +Z end", not "cylindrical depth".
    outline = tmp_path / "outline_blind.py"
    outline.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "extrude_len  = 12.0  # length along Z\n"
        "extrude_0    = 0.0  # start along Z\n"
        "hole_1_d     = 6.0  # diameter (axis Z)\n"
        "hole_1_x     = 10.0\n"
        "hole_1_y     = 7.0\n"
        "hole_1_depth = 6.0  # blind depth from the +Z end\n"
        "outline = [\n"
        "    (0.0, 0.0),\n"
        "    (40.0, 0.0),\n"
        "    (40.0, 30.0),\n"
        "    (25.0, 30.0),\n"
        "    (25.0, 15.0),\n"
        "    (0.0, 15.0),\n"
        "]\n\n"
        "# --- model ---\n"
        "result = None\n",
        encoding="utf-8",
    )
    with pytest.raises(GeometryError, match=r"hole_1_depth=12.0 breaks through the plate \(extrude_len is 12.0 mm\)"):
        check_edit(str(outline), {"hole_1_depth": 12.0})
    with pytest.raises(GeometryError, match=r"breaks through the plate \(extrude_len is 6.0 mm\)"):
        check_edit(str(outline), {"extrude_len": 6.0})
    rows = check_edit(str(outline), {"hole_1_depth": 11.9})
    assert {r["name"]: r["new"] for r in rows} == {"hole_1_depth": 11.9}

    # Intersection of an X and a Y extrusion, with a blind Y hole that has an inner taper.
    # The span along Y runs from -14.3 to 19.7, 34 mm.
    combined = tmp_path / "combined_blind.py"
    combined.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "extrude_x_len  = 23.0  # length along X\n"
        "extrude_x_0    = -11.5  # start along X\n"
        "extrude_y_len  = 34.0  # length along Y\n"
        "extrude_y_0    = -14.3  # start along Y\n"
        "hole_2_d       = 3.0  # diameter (axis Y)\n"
        "hole_2_x       = -7.5\n"
        "hole_2_z       = -15.0\n"
        "hole_2_depth   = 0.5  # blind depth from the +Y end\n"
        "hole_2_chamfer = 0.5  # 45 degree taper at the inner end of the blind hole\n"
        "# outline in the YZ plane, (y, z)\n"
        "outline_x = [\n"
        "    (-14.3, -19.0),\n"
        "    (19.7, -19.0),\n"
        "    (19.7, -11.0),\n"
        "    (6.7, 6.0),\n"
        "    (-6.7, 6.0),\n"
        "    (-14.3, -4.0),\n"
        "]\n"
        "# outline in the XZ plane, (x, z)\n"
        "outline_y = [\n"
        "    (-11.6, -19.0),\n"
        "    (11.5, -19.0),\n"
        "    (11.4, 6.0),\n"
        "    (-11.6, 6.0),\n"
        "]\n\n"
        "# --- model ---\n"
        "result = solid_x\n"
        "result = result.intersect(solid_y)\n",
        encoding="utf-8",
    )
    with pytest.raises(GeometryError, match=r"hole_2_depth=34.0 breaks through the plate \(the part span along Y is 34.0 mm\)"):
        check_edit(str(combined), {"hole_2_depth": 34.0})
    with pytest.raises(
        GeometryError,
        match=r"hole_2_chamfer=0.5 with hole_2_depth=33.6 breaks through the part \(the part span along Y is 34.0 mm\)",
    ):
        check_edit(str(combined), {"hole_2_depth": 33.6})
    rows = check_edit(str(combined), {"hole_2_depth": 33.0})
    assert {r["name"]: r["new"] for r in rows} == {"hole_2_depth": 33.0}


def test_edit_counterbore_depth_on_combined_extrusions(tmp_path):
    # Intersection: the X span runs from -13.0 to 0.56, 13.56 mm.
    intersection = tmp_path / "combined_cbore.py"
    intersection.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "extrude_z_len      = 14.0  # length along Z\n"
        "extrude_z_0        = -15.0  # start along Z\n"
        "extrude_x_len      = 13.56  # length along X\n"
        "extrude_x_0        = -13.0  # start along X\n"
        "extrude_y_len      = 9.0  # length along Y\n"
        "extrude_y_0        = -16.0  # start along Y\n"
        "hole_1_d           = 3.3  # diameter (axis X)\n"
        "hole_1_y           = -11.0\n"
        "hole_1_z           = -11.0\n"
        "hole_1_cbore_d     = 6.2  # counterbore diameter\n"
        "hole_1_cbore_depth = 8.0  # counterbore depth from the -X end\n"
        "# outline in the XY plane, (x, y)\n"
        "outline_z = [\n"
        "    (-13.0, -16.0),\n"
        "    (0.56, -16.0),\n"
        "    (0.56, -7.0),\n"
        "    (-13.0, -7.0),\n"
        "]\n"
        "# outline in the YZ plane, (y, z)\n"
        "outline_x = [\n"
        "    (-16.0, -15.0),\n"
        "    (-7.0, -15.0),\n"
        "    (-7.0, -1.0),\n"
        "    (-16.0, -1.0),\n"
        "]\n"
        "# outline in the XZ plane, (x, z)\n"
        "outline_y = [\n"
        "    (-13.0, -15.0),\n"
        "    (0.56, -15.0),\n"
        "    (0.56, -1.0),\n"
        "    (-13.0, -1.0),\n"
        "]\n\n"
        "# --- model ---\n"
        "result = solid_z\n"
        "result = result.intersect(solid_x)\n"
        "result = result.intersect(solid_y)\n",
        encoding="utf-8",
    )
    with pytest.raises(
        GeometryError,
        match=r"hole_1_cbore_depth=13.56 breaks through the part \(the part span along X is 13.56 mm\)",
    ):
        check_edit(str(intersection), {"hole_1_cbore_depth": 13.56})
    rows = check_edit(str(intersection), {"hole_1_cbore_depth": 13.0})
    assert {r["name"]: r["new"] for r in rows} == {"hole_1_cbore_depth": 13.0}

    # Union: the hole only runs from hole_3_z0 to hole_3_z1, 8 mm, and its
    # chamfer opens on the other end.
    union = tmp_path / "union_cbore.py"
    union.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "extrude_z1_len     = 8.0  # length along Z\n"
        "extrude_z1_0       = 0.0  # start along Z\n"
        "extrude_z2_len     = 11.0  # length along Z\n"
        "extrude_z2_0       = 8.0  # start along Z\n"
        "hole_3_d           = 3.2  # diameter (axis Z)\n"
        "hole_3_x           = -15.5\n"
        "hole_3_y           = -15.5\n"
        "hole_3_cbore_d     = 5.6  # counterbore diameter\n"
        "hole_3_cbore_depth = 3.0  # counterbore depth from the +Z end\n"
        "hole_3_chamfer     = 0.4  # 45 degree chamfer from the -Z end\n"
        "hole_3_z0          = 0.0  # hole start along Z\n"
        "hole_3_z1          = 8.0  # hole end along Z\n"
        "# outline in the XY plane, (x, y)\n"
        "outline_z1 = [\n"
        "    (-21.0, -27.0),\n"
        "    (21.0, -27.0),\n"
        "    (21.0, 21.0),\n"
        "    (-21.0, 21.0),\n"
        "]\n"
        "# outline in the XY plane, (x, y)\n"
        "outline_z2 = [\n"
        "    (13.0, -27.0),\n"
        "    (21.0, -27.0),\n"
        "    (21.0, 9.0),\n"
        "    (13.0, 9.0),\n"
        "]\n\n"
        "# --- model ---\n"
        "result = solid_z1\n"
        "result = result.union(solid_z2)\n",
        encoding="utf-8",
    )
    with pytest.raises(
        GeometryError,
        match=r"hole_3_cbore_depth=8.0 breaks through the part \(hole_3_z1 - hole_3_z0 is 8.0 mm\)",
    ):
        check_edit(str(union), {"hole_3_cbore_depth": 8.0})
    with pytest.raises(
        GeometryError,
        match=r"hole_3_cbore_depth=7.6 and hole_3_chamfer=0.4 do not both fit in hole_3_z1 - hole_3_z0",
    ):
        check_edit(str(union), {"hole_3_cbore_depth": 7.6})
    rows = check_edit(str(union), {"hole_3_cbore_depth": 7.5})
    assert {r["name"]: r["new"] for r in rows} == {"hole_3_cbore_depth": 7.5}
    rows = check_edit(str(union), {"hole_3_z1": 12.0, "hole_3_cbore_depth": 11.0})
    assert {r["name"]: r["new"] for r in rows} == {"hole_3_z1": 12.0, "hole_3_cbore_depth": 11.0}


def test_edit_corner_rounds_refuse_features_cutting_into_fillets(tmp_path):
    """Features on a rectangular plate cannot cut into rounded corners or edges."""
    # Rectangular box with vertical corner rounds (fillet_r): Z hole, side hole,
    # boss, pattern hole, and slot all have to stay clear of the corner rounds.
    plate = tmp_path / "filleted_plate.py"
    plate.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "base_x   = 40.0  # width along X\n"
        "base_y   = 40.0  # depth along Y\n"
        "base_t   = 10.0  # thickness along Z\n"
        "base_cx  = 0.0\n"
        "base_cy  = 0.0\n"
        "base_z0  = 0.0\n"
        "fillet_r = 4.0   # vertical corner fillet radius\n"
        "hole_1_d = 4.0   # diameter (axis Z)\n"
        "hole_1_x = 16.0\n"
        "hole_1_y = 16.0\n"
        "hole_2_d = 3.0   # diameter (axis X)\n"
        "hole_2_y = 0.0\n"
        "hole_2_z = 5.0\n"
        "boss_1_d = 6.0   # boss diameter\n"
        "boss_1_h = 5.0   # boss height\n"
        "boss_1_x = -12.0\n"
        "boss_1_y = -12.0\n"
        "boss_1_fillet = 1.0  # base fillet radius\n\n"
        "# --- model ---\n"
        "result = cq.Workplane('XY').box(base_x, base_y, base_t)\n",
        encoding="utf-8",
    )
    # Increasing fillet_r makes the corner round clip hole_1 at (14, 14) r=2.
    with pytest.raises(
        GeometryError,
        match=r"fillet_r=10.0 does not fit: hole_1 cuts into a rounded vertical corner",
    ):
        check_edit(str(plate), {"fillet_r": 10.0})
    # Moving side hole_2 too close to the Y=+20 corner clips the corner round.
    with pytest.raises(
        GeometryError,
        match=r"fillet_r=4.0 does not fit: hole_2 cuts into a rounded vertical corner",
    ):
        check_edit(str(plate), {"hole_2_y": 15.0})
    # Moving boss_1 (radius 3 + fillet 1 = 4) into the corner clips the round.
    with pytest.raises(
        GeometryError,
        match=r"fillet_r=6.0 does not fit: boss_1 cuts into a rounded vertical corner",
    ):
        check_edit(str(plate), {"fillet_r": 6.0, "boss_1_x": -15.5, "boss_1_y": -15.5})
    # Staying clear of the corner rounds is allowed.
    rows = check_edit(str(plate), {"fillet_r": 5.0, "hole_2_y": 10.0})
    assert {r["name"]: r["new"] for r in rows} == {"fillet_r": 5.0, "hole_2_y": 10.0}

    # Rounded box (edge_fillet_r): the flat top face is inset from every side.
    rounded_box = tmp_path / "rounded_box.py"
    rounded_box.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "base_x        = 40.0  # width along X\n"
        "base_y        = 40.0  # depth along Y\n"
        "base_t        = 12.0  # thickness along Z\n"
        "base_cx       = 0.0\n"
        "base_cy       = 0.0\n"
        "base_z0       = 0.0\n"
        "edge_fillet_r = 3.0   # all-edge fillet radius\n"
        "hole_1_d      = 4.0   # diameter (axis Z)\n"
        "hole_1_x      = 14.0\n"
        "hole_1_y      = 0.0\n\n"
        "# --- model ---\n"
        "result = cq.Workplane('XY').box(base_x, base_y, base_t)\n",
        encoding="utf-8",
    )
    with pytest.raises(
        GeometryError,
        match=r"edge_fillet_r=5.0 does not fit: hole_1 cuts into a rounded edge of the top or bottom face",
    ):
        check_edit(str(rounded_box), {"edge_fillet_r": 5.0})
    rows = check_edit(str(rounded_box), {"edge_fillet_r": 3.5})
    assert {r["name"]: r["new"] for r in rows} == {"edge_fillet_r": 3.5}

    # Extruded rectangular outline with outline_fillet_r and a side hole.
    outline_plate = tmp_path / "outline_fillet_plate.py"
    outline_plate.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "extrude_len      = 10.0  # length along Z\n"
        "outline_fillet_r = 3.0   # outline corner fillet radius\n"
        "hole_1_d         = 3.0   # diameter (axis X)\n"
        "hole_1_y         = 0.0\n"
        "hole_1_z         = 5.0\n"
        "# outline in the XY plane, (x, y)\n"
        "outline = [\n"
        "    (-20.0, -20.0),\n"
        "    (20.0, -20.0),\n"
        "    (20.0, 20.0),\n"
        "    (-20.0, 20.0),\n"
        "]\n\n"
        "# --- model ---\n"
        "result = cq.Workplane('XY').polyline(outline).close().extrude(extrude_len)\n",
        encoding="utf-8",
    )
    with pytest.raises(
        GeometryError,
        match=r"outline_fillet_r=3.0 does not fit: hole_1 cuts into a rounded vertical corner",
    ):
        check_edit(str(outline_plate), {"hole_1_y": 16.0})
    rows = check_edit(str(outline_plate), {"hole_1_y": 14.0})
    assert {r["name"]: r["new"] for r in rows} == {"hole_1_y": 14.0}


def test_edit_csk_depth_combined_and_opposite_chamfer(tmp_path):
    """Countersink depth is checked against combined-extrusion spans and opposite chamfers."""
    inter = tmp_path / "combined_csk_inter.py"
    inter.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "extrude_z_0      = 0.0   # start along Z\n"
        "extrude_z_len    = 10.0  # length along Z\n"
        "extrude_x_0      = -20.0 # start along X\n"
        "extrude_x_len    = 40.0  # length along X\n"
        "hole_1_d         = 4.0   # diameter (axis Z)\n"
        "hole_1_x         = 0.0\n"
        "hole_1_y         = 0.0\n"
        "hole_1_csk_d     = 10.0  # countersink diameter at the +Z end\n"
        "hole_1_csk_angle = 90.0  # countersink included angle (deg)\n"
        "hole_1_chamfer   = 1.0   # 45 degree chamfer from the -Z end\n"
        "# outline in the XY plane, (x, y)\n"
        "outline_z = [\n"
        "    (-20.0, -20.0),\n"
        "    (20.0, -20.0),\n"
        "    (20.0, 20.0),\n"
        "    (-20.0, 20.0),\n"
        "]\n"
        "# outline in the YZ plane, (y, z)\n"
        "outline_x = [\n"
        "    (-20.0, 2.0),\n"
        "    (20.0, 2.0),\n"
        "    (20.0, 8.0),\n"
        "    (-20.0, 8.0),\n"
        "]\n\n"
        "# --- model ---\n"
        "result = solid_z.intersect(solid_x)\n",
        encoding="utf-8",
    )
    # Z span of the intersection is 2..8 = 6 mm.
    # At 90 deg, csk_d=16 gives csk_depth = (16 - 4) / 2 = 6.0 mm -> breaks through.
    with pytest.raises(
        GeometryError,
        match=r"hole_1_csk_d=16.0 makes the countersink \(6.0 mm\) break through the part \(the part span along Z is 6.0 mm\)",
    ):
        check_edit(str(inter), {"hole_1_csk_d": 16.0})
    # csk_d=14 gives csk_depth=5.0 mm, plus opposite-end chamfer 1.0 = 6.0 mm -> collides.
    with pytest.raises(
        GeometryError,
        match=r"hole_1_csk_d=14.0 makes the countersink \(5.0 mm\) collide with hole_1_chamfer=1.0 in the part span along Z \(6.0 mm\)",
    ):
        check_edit(str(inter), {"hole_1_csk_d": 14.0})
    # csk_d=13 gives csk_depth=4.5 mm, plus chamfer 1.0 = 5.5 < 6.0 -> allowed.
    rows = check_edit(str(inter), {"hole_1_csk_d": 13.0})
    assert {r["name"]: r["new"] for r in rows} == {"hole_1_csk_d": 13.0}

    # Same-end chamfer sits inside the countersink and is not added to the span.
    same_end = tmp_path / "same_end_csk.py"
    same_end.write_text(
        inter.read_text(encoding="utf-8").replace(
            "45 degree chamfer from the -Z end",
            "45 degree chamfer from the +Z end",
        ),
        encoding="utf-8",
    )
    rows = check_edit(str(same_end), {"hole_1_csk_d": 14.0})
    assert {r["name"]: r["new"] for r in rows} == {"hole_1_csk_d": 14.0}


def test_edit_hole_rim_and_chamfer_combined_span(tmp_path):
    """Rim fillets and outer chamfers are checked against the span on combined extrusions."""
    inter = tmp_path / "combined_rim_chamfer.py"
    inter.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "extrude_z_0     = 0.0   # start along Z\n"
        "extrude_z_len   = 10.0  # length along Z\n"
        "extrude_x_0     = -20.0 # start along X\n"
        "extrude_x_len   = 40.0  # length along X\n"
        "hole_1_d        = 4.0   # diameter (axis Z)\n"
        "hole_1_x        = 0.0\n"
        "hole_1_y        = 0.0\n"
        "hole_1_rim_r    = 1.0   # top rim fillet radius\n"
        "hole_1_bot_rim_r = 1.0  # bottom rim fillet radius\n"
        "# outline in the XY plane, (x, y)\n"
        "outline_z = [\n"
        "    (-20.0, -20.0),\n"
        "    (20.0, -20.0),\n"
        "    (20.0, 20.0),\n"
        "    (-20.0, 20.0),\n"
        "]\n"
        "# outline in the YZ plane, (y, z)\n"
        "outline_x = [\n"
        "    (-20.0, 2.0),\n"
        "    (20.0, 2.0),\n"
        "    (20.0, 8.0),\n"
        "    (-20.0, 8.0),\n"
        "]\n\n"
        "# --- model ---\n"
        "result = solid_z.intersect(solid_x)\n",
        encoding="utf-8",
    )
    # Z span is 6.0 mm: rim_r=6.0 breaks through, and rim_r=4.0 + bot_rim_r=2.0 collide.
    with pytest.raises(
        GeometryError,
        match=r"hole_1_rim_r=6.0 is at least the part span along Z \(6.0 mm\)",
    ):
        check_edit(str(inter), {"hole_1_rim_r": 6.0})
    with pytest.raises(
        GeometryError,
        match=r"hole_1_rim_r=4.0 and hole_1_bot_rim_r=2.0 do not both fit in the part span along Z \(6.0 mm\)",
    ):
        check_edit(str(inter), {"hole_1_rim_r": 4.0, "hole_1_bot_rim_r": 2.0})
    rows = check_edit(str(inter), {"hole_1_rim_r": 2.5, "hole_1_bot_rim_r": 2.5})
    assert {r["name"]: r["new"] for r in rows} == {"hole_1_rim_r": 2.5, "hole_1_bot_rim_r": 2.5}

    # Outer chamfer + bot_rim_r on a union with explicit hole_1_z0..hole_1_z1 span.
    union = tmp_path / "combined_chamfer_union.py"
    union.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "extrude_z1_0     = 0.0   # start along Z\n"
        "extrude_z1_len   = 8.0   # length along Z\n"
        "extrude_z2_0     = 0.0   # start along Z\n"
        "extrude_z2_len   = 16.0  # length along Z\n"
        "hole_1_d         = 4.0   # diameter (axis Z)\n"
        "hole_1_x         = 0.0\n"
        "hole_1_y         = 0.0\n"
        "hole_1_z0        = 0.0   # hole start along Z\n"
        "hole_1_z1        = 8.0   # hole end along Z\n"
        "hole_1_chamfer   = 1.0   # 45 degree chamfer from the +Z end\n"
        "hole_1_bot_rim_r = 1.0   # bottom rim fillet radius\n"
        "# outline in the XY plane, (x, y)\n"
        "outline_z1 = [\n"
        "    (-20.0, -20.0),\n"
        "    (20.0, -20.0),\n"
        "    (20.0, 20.0),\n"
        "    (-20.0, 20.0),\n"
        "]\n"
        "# outline in the XY plane, (x, y)\n"
        "outline_z2 = [\n"
        "    (12.0, -20.0),\n"
        "    (20.0, -20.0),\n"
        "    (20.0, 20.0),\n"
        "    (12.0, 20.0),\n"
        "]\n\n"
        "# --- model ---\n"
        "result = solid_z1.union(solid_z2)\n",
        encoding="utf-8",
    )
    with pytest.raises(
        GeometryError,
        match=r"hole_1_chamfer=8.0 is at least hole_1_z1 - hole_1_z0 \(8.0 mm\)",
    ):
        check_edit(str(union), {"hole_1_chamfer": 8.0})
    with pytest.raises(
        GeometryError,
        match=r"hole_1_chamfer=5.0 and hole_1_bot_rim_r=3.0 do not both fit in hole_1_z1 - hole_1_z0 \(8.0 mm\)",
    ):
        check_edit(str(union), {"hole_1_chamfer": 5.0, "hole_1_bot_rim_r": 3.0})
    rows = check_edit(str(union), {"hole_1_chamfer": 3.0, "hole_1_bot_rim_r": 3.0})
    assert {r["name"]: r["new"] for r in rows} == {"hole_1_chamfer": 3.0, "hole_1_bot_rim_r": 3.0}


def test_edit_blind_slot_depth_combined_extrusion(tmp_path):
    """Blind slot depth cannot break through a combined extrusion."""
    inter = tmp_path / "combined_slot_inter.py"
    inter.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "extrude_z_0   = 0.0   # start along Z\n"
        "extrude_z_len = 12.0  # length along Z\n"
        "extrude_x_0   = -20.0 # start along X\n"
        "extrude_x_len = 40.0  # length along X\n"
        "slot_1_len    = 10.0  # slot center-to-center length\n"
        "slot_1_w      = 4.0   # slot width\n"
        "slot_1_x      = 0.0\n"
        "slot_1_y      = 0.0\n"
        "slot_1_angle  = 0.0   # slot angle (deg)\n"
        "slot_1_depth  = 3.0   # blind slot depth\n"
        "# outline in the XY plane, (x, y)\n"
        "outline_z = [\n"
        "    (-20.0, -20.0),\n"
        "    (20.0, -20.0),\n"
        "    (20.0, 20.0),\n"
        "    (-20.0, 20.0),\n"
        "]\n"
        "# outline in the YZ plane, (y, z)\n"
        "outline_x = [\n"
        "    (-20.0, 2.0),\n"
        "    (20.0, 2.0),\n"
        "    (20.0, 9.0),\n"
        "    (-20.0, 9.0),\n"
        "]\n\n"
        "# --- model ---\n"
        "result = solid_z.intersect(solid_x)\n",
        encoding="utf-8",
    )
    # Z span of the intersection is 2..9 = 7.0 mm.
    with pytest.raises(
        GeometryError,
        match=r"slot_1_depth=7.0 breaks through the plate \(the part span along Z is 7.0 mm\)",
    ):
        check_edit(str(inter), {"slot_1_depth": 7.0})
    rows = check_edit(str(inter), {"slot_1_depth": 6.5})
    assert {r["name"]: r["new"] for r in rows} == {"slot_1_depth": 6.5}


def test_edit_outline_fillet_refuses_patterns_and_slots(tmp_path):
    """Pattern holes and slots on a filleted outline cannot cross rounded corners."""
    # Non-rectangular L-shaped outline with rounded vertical corners.
    script = tmp_path / "l_fillet_pattern_slot.py"
    script.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "extrude_len      = 10.0  # length along Z\n"
        "outline_fillet_r = 4.0   # outline corner fillet radius\n"
        "hole_row_1_n          = 2     # holes in row\n"
        "hole_row_1_d          = 4.0   # hole diameter\n"
        "hole_row_1_pitch      = 12.0  # center-to-center spacing\n"
        "hole_row_1_x          = 10.0\n"
        "hole_row_1_y          = 6.0\n"
        "hole_row_1_angle      = 0.0\n"
        "slot_1_len       = 8.0   # slot center-to-center length\n"
        "slot_1_w         = 4.0   # slot width\n"
        "slot_1_x         = 6.0\n"
        "slot_1_y         = 24.0\n"
        "slot_1_angle     = 90.0\n"
        "# outline in the XY plane, (x, y)\n"
        "outline = [\n"
        "    (0.0, 0.0),\n"
        "    (40.0, 0.0),\n"
        "    (40.0, 20.0),\n"
        "    (20.0, 20.0),\n"
        "    (20.0, 40.0),\n"
        "    (0.0, 40.0),\n"
        "]\n\n"
        "# --- model ---\n"
        "result = cq.Workplane('XY').polyline(outline).close().extrude(extrude_len)\n",
        encoding="utf-8",
    )
    # Extending hole_row_1_pitch puts the second hole near the (40, 0)/(40, 20) corner rounds.
    with pytest.raises(
        GeometryError,
        match=r"hole_row_1_d=4.0 does not fit: it crosses a rounded corner of the outline",
    ):
        check_edit(str(script), {"hole_row_1_pitch": 25.0})
    # Moving slot_1 up toward the (0, 40)/(20, 40) corner rounds crosses a rounded corner.
    with pytest.raises(
        GeometryError,
        match=r"slot_1_w=4.0 does not fit: it crosses a rounded corner of the outline",
    ):
        check_edit(str(script), {"slot_1_y": 32.0})
    # Keeping both clear of the corner rounds is allowed.
    rows = check_edit(str(script), {"hole_row_1_pitch": 16.0, "slot_1_y": 25.0})
    assert {r["name"]: r["new"] for r in rows} == {"hole_row_1_pitch": 16.0, "slot_1_y": 25.0}


def test_edit_extrude_draft_refuses_bosses_patterns_and_slots(tmp_path):
    """Top bosses, hole patterns, and slots must stay inside the drafted outline."""
    script = tmp_path / "drafted_features.py"
    script.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "extrude_len      = 20.0  # length along Z\n"
        "extrude_draft    = 5.0   # draft angle (deg)\n"
        "boss_1_d         = 6.0   # top boss diameter\n"
        "boss_1_h         = 5.0   # top boss height\n"
        "boss_1_x         = 12.0\n"
        "boss_1_y         = 0.0\n"
        "boss_2_d         = 6.0   # bottom boss diameter\n"
        "boss_2_h         = 5.0   # bottom boss height\n"
        "boss_2_x         = -15.0\n"
        "boss_2_y         = 0.0\n"
        "boss_2_side      = -1.0  # bottom face\n"
        "hole_row_1_n     = 2     # holes in row\n"
        "hole_row_1_d     = 4.0   # hole diameter\n"
        "hole_row_1_pitch = 10.0  # spacing\n"
        "hole_row_1_x     = -5.0\n"
        "hole_row_1_y     = 10.0\n"
        "hole_row_1_angle = 0.0\n"
        "slot_1_len       = 8.0   # slot length\n"
        "slot_1_w         = 4.0   # slot width\n"
        "slot_1_x         = 0.0\n"
        "slot_1_y         = -10.0\n"
        "slot_1_angle     = 0.0\n"
        "# outline in the XY plane, (x, y)\n"
        "outline = [\n"
        "    (-20.0, -20.0),\n"
        "    (20.0, -20.0),\n"
        "    (20.0, 20.0),\n"
        "    (-20.0, 20.0),\n"
        "]\n\n"
        "# --- model ---\n"
        "result = cq.Workplane('XY').polyline(outline).close().extrude(extrude_len, taper=extrude_draft)\n",
        encoding="utf-8",
    )
    # At 15 deg draft over 20 mm, top shrinks inward by 20 * tan(15) = 5.36 mm (half-width 14.64 mm).
    # Top boss_1 at x=12, r=3 reaches 15.0 > 14.64 -> refused.
    with pytest.raises(
        GeometryError,
        match=r"boss_1_d=6.0 does not fit: the boss leaves the drafted top outline",
    ):
        check_edit(str(script), {"extrude_draft": 15.0})
    # Moving hole_row_1 up to y=16.5 (r=2 -> 18.5) leaves the 5 deg drafted top (half-width 18.25).
    with pytest.raises(
        GeometryError,
        match=r"hole_row_1_d=4.0 does not fit: the pattern leaves the drafted outline",
    ):
        check_edit(str(script), {"hole_row_1_y": 16.5})
    # Moving slot_1 down to y=-16.5 (r=2 -> -18.5) leaves the 5 deg drafted top.
    with pytest.raises(
        GeometryError,
        match=r"slot_1_w=4.0 does not fit: the slot leaves the drafted outline",
    ):
        check_edit(str(script), {"slot_1_y": -16.5})
    # Bottom boss_2 at x=-15, r=3 stays on the unshrunk bottom face (-20..20), so 10 deg draft
    # (top half-width 16.47) is fine when top boss_1 sits at x=12 (12+3=15 < 16.47).
    rows = check_edit(str(script), {"extrude_draft": 10.0})
    assert {r["name"]: r["new"] for r in rows} == {"extrude_draft": 10.0}


def test_edit_edge_fillet_refuses_side_holes_near_rounded_edges(tmp_path):
    """Side holes on an edge-filleted plate must clear both vertical corners and top/bottom rounds."""
    script = tmp_path / "edge_fillet_side_hole.py"
    script.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "base_x        = 40.0  # width along X\n"
        "base_y        = 30.0  # depth along Y\n"
        "base_t        = 20.0  # thickness along Z\n"
        "base_cx       = 0.0\n"
        "base_cy       = 0.0\n"
        "base_z0       = 0.0\n"
        "edge_fillet_r = 2.0   # fillet on every edge\n"
        "hole_1_d      = 4.0   # through hole, axis X\n"
        "hole_1_y      = 0.0\n"
        "hole_1_z      = 10.0\n\n"
        "# --- model ---\n"
        "result = cq.Workplane('XY').box(base_x, base_y, base_t, centered=(True, True, False)).edges().fillet(edge_fillet_r)\n",
        encoding="utf-8",
    )
    # Moving hole_1_y to 11.5 (r=2 -> 13.5) cuts into the vertical corner round (15 - 2 = 13).
    with pytest.raises(
        GeometryError,
        match=r"edge_fillet_r=2.0 does not fit: hole_1 cuts into a rounded vertical corner",
    ):
        check_edit(str(script), {"hole_1_y": 11.5})
    # Moving hole_1_z to 16.5 (r=2 -> 18.5) cuts into the top rounded edge (20 - 2 = 18).
    with pytest.raises(
        GeometryError,
        match=r"edge_fillet_r=2.0 does not fit: hole_1 cuts into a rounded edge of the side face",
    ):
        check_edit(str(script), {"hole_1_z": 16.5})
    # Growing edge_fillet_r to 8.5 (20 - 8.5 = 11.5 < 10 + 2 = 12) cuts into the top/bottom rounds.
    with pytest.raises(
        GeometryError,
        match=r"edge_fillet_r=8.5 does not fit: hole_1 cuts into a rounded edge of the side face",
    ):
        check_edit(str(script), {"edge_fillet_r": 8.5})
    # Keeping hole_1 clear of all four rounded edges of the X face is allowed.
    rows = check_edit(str(script), {"hole_1_y": 10.0, "hole_1_z": 15.0})
    assert {r["name"]: r["new"] for r in rows} == {"hole_1_y": 10.0, "hole_1_z": 15.0}


def test_edit_slot_span_refuses_crossing_concave_notch(tmp_path):
    """A slot whose two round ends sit in separate arms of an L-shape must not cross the notch."""
    script = tmp_path / "l_plate_slot.py"
    script.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "extrude_len  = 10.0  # length along Z\n"
        "slot_1_len   = 8.0   # slot length\n"
        "slot_1_w     = 4.0   # slot width\n"
        "slot_1_x     = 7.5\n"
        "slot_1_y     = 25.0\n"
        "slot_1_angle = 90.0\n"
        "# outline in the XY plane, (x, y)\n"
        "outline = [\n"
        "    (0.0, 0.0),\n"
        "    (40.0, 0.0),\n"
        "    (40.0, 15.0),\n"
        "    (15.0, 15.0),\n"
        "    (15.0, 40.0),\n"
        "    (0.0, 40.0),\n"
        "]\n\n"
        "# --- model ---\n"
        "result = cq.Workplane('XY').polyline(outline).close().extrude(extrude_len)\n",
        encoding="utf-8",
    )
    # Diagonal slot centred at (18, 18) with len=24, angle=-45 puts both round ends inside
    # the two arms ((9.51, 26.49) and (26.49, 9.51)) while its middle cuts through the notch.
    with pytest.raises(
        GeometryError,
        match=r"slot_1_w=4.0 does not fit: the hole crosses the edge of the wall it sits in",
    ):
        check_edit(str(script), {"slot_1_x": 18.0, "slot_1_y": 18.0, "slot_1_len": 24.0, "slot_1_angle": -45.0})
    # Keeping the slot inside the vertical arm is allowed.
    rows = check_edit(str(script), {"slot_1_len": 12.0})
    assert {r["name"]: r["new"] for r in rows} == {"slot_1_len": 12.0}


def test_edit_side_boss_fillet_refuses_leaving_wall(tmp_path):
    """A side boss base fillet must stay inside the flat side wall and clear outline corner rounds."""
    script = tmp_path / "side_boss_fillet.py"
    script.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "extrude_len      = 20.0  # length along Z\n"
        "outline_fillet_r = 3.0   # corner fillet\n"
        "boss_1_d         = 6.0   # side boss diameter\n"
        "boss_1_h         = 8.0   # side boss height\n"
        "boss_1_fillet    = 1.0   # base fillet\n"
        "boss_1_y         = 15.0\n"
        "boss_1_z         = 10.0\n"
        "boss_1_dir       = 1     # +X wall\n"
        "# outline in the XY plane, (x, y)\n"
        "outline = [\n"
        "    (0.0, 0.0),\n"
        "    (40.0, 0.0),\n"
        "    (40.0, 30.0),\n"
        "    (0.0, 30.0),\n"
        "]\n\n"
        "# --- model ---\n"
        "result = cq.Workplane('XY').polyline(outline).close().extrude(extrude_len)\n",
        encoding="utf-8",
    )
    # Growing boss_1_fillet to 7.5 pushes radius + fillet = 3 + 7.5 = 10.5 past the Z wall (0..20).
    with pytest.raises(
        GeometryError,
        match=r"boss_1_fillet=7.5 does not fit: the boss fillet leaves the side wall",
    ):
        check_edit(str(script), {"boss_1_fillet": 7.5})
    # Moving boss_1_y to 23.5 (r=3 fits inside 30-3=27, but r+fillet=4 reaches 27.5 > 27) hits outline_fillet_r.
    with pytest.raises(
        GeometryError,
        match=r"boss_1_fillet=1.0 does not fit: the boss fillet leaves the side wall",
    ):
        check_edit(str(script), {"boss_1_y": 23.5})
    # Keeping the boss plus its base fillet inside the flat wall is allowed.
    rows = check_edit(str(script), {"boss_1_fillet": 2.0, "boss_1_y": 20.0})
    assert {r["name"]: r["new"] for r in rows} == {"boss_1_fillet": 2.0, "boss_1_y": 20.0}


def test_edit_extrude_draft_refuses_slot_span_crossing_concave_notch(tmp_path):
    """A slot on a drafted non-convex outline must keep its full span inside the shrunk top."""
    script = tmp_path / "drafted_l_slot.py"
    script.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "extrude_len   = 10.0  # length along Z\n"
        "extrude_draft = 10.0  # draft angle (degrees)\n"
        "slot_1_len    = 10.0  # slot length\n"
        "slot_1_w      = 4.0   # slot width\n"
        "slot_1_x      = 7.5\n"
        "slot_1_y      = 25.0\n"
        "slot_1_angle  = 90.0\n"
        "# outline in the XY plane, (x, y)\n"
        "outline = [\n"
        "    (0.0, 0.0),\n"
        "    (40.0, 0.0),\n"
        "    (40.0, 15.0),\n"
        "    (15.0, 15.0),\n"
        "    (15.0, 40.0),\n"
        "    (0.0, 40.0),\n"
        "]\n\n"
        "# --- model ---\n"
        "result = cq.Workplane('XY').polyline(outline).close().extrude(extrude_len)\n",
        encoding="utf-8",
    )
    # 10 deg draft over 10 mm insets every wall by ~1.76 mm, so the inner corner moves from
    # (15, 15) to ~(13.24, 13.24). A diagonal slot centred at (13, 13) with len=16, angle=-45
    # keeps both ends inside the two arms (~(7.34, 18.66) and (18.66, 7.34)) and fits the base
    # outline (15, 15), while its midpoint (13, 13) with r=2 leaves the drafted top notch.
    with pytest.raises(
        GeometryError,
        match=r"slot_1_w=4.0 does not fit: the slot leaves the drafted outline",
    ):
        check_edit(str(script), {"slot_1_x": 13.0, "slot_1_y": 13.0, "slot_1_len": 16.0, "slot_1_angle": -45.0})
    # Keeping the slot inside one drafted arm is allowed.
    rows = check_edit(str(script), {"slot_1_len": 12.0})
    assert {r["name"]: r["new"] for r in rows} == {"slot_1_len": 12.0}


def test_edit_side_boss_hole_d_checked_against_draft_deg(tmp_path):
    """A coaxial hole in a drafted side boss must stay smaller than the tapered free end."""
    script = tmp_path / "drafted_side_boss_hole.py"
    script.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "extrude_len      = 20.0  # length along Z\n"
        "boss_1_d         = 10.0  # side boss diameter\n"
        "boss_1_h         = 8.0   # side boss height\n"
        "boss_1_draft_deg = 10.0  # draft angle (degrees)\n"
        "boss_1_hole_d    = 4.0   # coaxial hole diameter\n"
        "boss_1_y         = 15.0\n"
        "boss_1_z         = 10.0\n"
        "boss_1_dir       = 1     # +X wall\n"
        "# outline in the XY plane, (x, y)\n"
        "outline = [\n"
        "    (0.0, 0.0),\n"
        "    (40.0, 0.0),\n"
        "    (40.0, 30.0),\n"
        "    (0.0, 30.0),\n"
        "]\n\n"
        "# --- model ---\n"
        "result = cq.Workplane('XY').polyline(outline).close().extrude(extrude_len)\n",
        encoding="utf-8",
    )
    # Free-end diameter at 10 deg over 8 mm is 10 - 2*8*tan(10 deg) ~= 7.179 mm.
    with pytest.raises(
        GeometryError,
        match=r"boss_1_hole_d=7.5 must be smaller than the free end of boss_1",
    ):
        check_edit(str(script), {"boss_1_hole_d": 7.5})
    # Steepening draft to 25 deg narrows free-end diameter to 10 - 16*tan(25 deg) ~= 2.539 mm (< 4).
    with pytest.raises(
        GeometryError,
        match=r"boss_1_hole_d=4.0 must be smaller than the free end of boss_1",
    ):
        check_edit(str(script), {"boss_1_draft_deg": 25.0})
    # Keeping boss_1_hole_d below the free-end diameter is allowed.
    rows = check_edit(str(script), {"boss_1_hole_d": 6.0})
    assert {r["name"]: r["new"] for r in rows} == {"boss_1_hole_d": 6.0}


def test_edit_boss_free_end_round_and_chamfer_clear_coaxial_hole(tmp_path):
    """boss_N_top_r and boss_N_chamfer must fit in the annular land around a coaxial free-end hole."""
    z_script = tmp_path / "z_boss_top_r_hole.py"
    z_script.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "extrude_len  = 10.0  # length along Z\n"
        "boss_1_d     = 12.0  # boss diameter\n"
        "boss_1_h     = 8.0   # boss height\n"
        "boss_1_top_r = 1.0   # free-end round\n"
        "boss_1_x     = 20.0\n"
        "boss_1_y     = 15.0\n"
        "hole_1_d     = 6.0   # blind hole\n"
        "hole_1_depth = 6.0   # blind depth from the free end of boss_1\n"
        "hole_1_x     = 20.0\n"
        "hole_1_y     = 15.0\n"
        "# outline in the XY plane, (x, y)\n"
        "outline = [(0.0, 0.0), (40.0, 0.0), (40.0, 30.0), (0.0, 30.0)]\n\n"
        "# --- model ---\n"
        "result = cq.Workplane('XY').polyline(outline).close().extrude(extrude_len)\n",
        encoding="utf-8",
    )
    # Free-end annular wall is (12 - 6) / 2 = 3.0 mm wide.
    with pytest.raises(
        GeometryError,
        match=r"boss_1_top_r=3.0 cuts into hole_1_d",
    ):
        check_edit(str(z_script), {"boss_1_top_r": 3.0})
    with pytest.raises(
        GeometryError,
        match=r"boss_1_top_r=1.0 cuts into hole_1_d",
    ):
        check_edit(str(z_script), {"hole_1_d": 10.0})
    rows = check_edit(str(z_script), {"boss_1_top_r": 2.0})
    assert {r["name"]: r["new"] for r in rows} == {"boss_1_top_r": 2.0}

    side_script = tmp_path / "side_boss_chamfer_hole.py"
    side_script.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "extrude_len    = 20.0  # length along Z\n"
        "boss_1_d       = 12.0  # side boss diameter\n"
        "boss_1_h       = 8.0   # side boss height\n"
        "boss_1_chamfer = 1.0   # free-end chamfer\n"
        "boss_1_hole_d  = 6.0   # coaxial hole diameter\n"
        "boss_1_y       = 15.0\n"
        "boss_1_z       = 10.0\n"
        "boss_1_dir     = 1     # +X wall\n"
        "# outline in the XY plane, (x, y)\n"
        "outline = [(0.0, 0.0), (40.0, 0.0), (40.0, 30.0), (0.0, 30.0)]\n\n"
        "# --- model ---\n"
        "result = cq.Workplane('XY').polyline(outline).close().extrude(extrude_len)\n",
        encoding="utf-8",
    )
    with pytest.raises(
        GeometryError,
        match=r"boss_1_chamfer=3.0 cuts into boss_1_hole_d",
    ):
        check_edit(str(side_script), {"boss_1_chamfer": 3.0})
    rows = check_edit(str(side_script), {"boss_1_chamfer": 2.0})
    assert {r["name"]: r["new"] for r in rows} == {"boss_1_chamfer": 2.0}


def test_edit_minus_end_cbore_csk_and_chamfer_checked_against_rim_r(tmp_path):
    """A -Z counterbore, countersink, or outer chamfer must clear hole_N_rim_r at the +Z end."""
    cbore_script = tmp_path / "minus_z_cbore_rim.py"
    cbore_script.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "base_x             = 40.0  # width along X\n"
        "base_y             = 30.0  # depth along Y\n"
        "base_t             = 10.0  # thickness along Z\n"
        "base_cx            = 0.0\n"
        "base_cy            = 0.0\n"
        "base_z0            = 0.0\n"
        "hole_1_d           = 6.0   # through hole, axis Z\n"
        "hole_1_cbore_d     = 10.0  # counterbore diameter\n"
        "hole_1_cbore_depth = 5.0   # counterbore depth from the -Z end\n"
        "hole_1_rim_r       = 2.0   # rim fillet at the +Z end\n"
        "hole_1_x           = 0.0\n"
        "hole_1_y           = 0.0\n\n"
        "# --- model ---\n"
        "result = cq.Workplane('XY').box(base_x, base_y, base_t, centered=(True, True, False))\n",
        encoding="utf-8",
    )
    with pytest.raises(
        GeometryError,
        match=r"hole_1_cbore_depth=8.0 and hole_1_rim_r=2.0 do not both fit in base_t",
    ):
        check_edit(str(cbore_script), {"hole_1_cbore_depth": 8.0})
    rows = check_edit(str(cbore_script), {"hole_1_cbore_depth": 7.0})
    assert {r["name"]: r["new"] for r in rows} == {"hole_1_cbore_depth": 7.0}

    csk_script = tmp_path / "minus_z_csk_rim.py"
    csk_script.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "base_x           = 40.0  # width along X\n"
        "base_y           = 30.0  # depth along Y\n"
        "base_t           = 6.0   # thickness along Z\n"
        "base_cx          = 0.0\n"
        "base_cy          = 0.0\n"
        "base_z0          = 0.0\n"
        "hole_1_d         = 4.0   # through hole, axis Z\n"
        "hole_1_csk_d     = 8.0   # countersink from the -Z end\n"
        "hole_1_csk_angle = 90.0\n"
        "hole_1_rim_r     = 2.0   # rim fillet at the +Z end\n"
        "hole_1_x         = 0.0\n"
        "hole_1_y         = 0.0\n\n"
        "# --- model ---\n"
        "result = cq.Workplane('XY').box(base_x, base_y, base_t, centered=(True, True, False))\n",
        encoding="utf-8",
    )
    # csk_d=12, d=4, 90 deg -> csk_depth=4.0 mm; 4.0 + rim_r=2.0 >= base_t=6.0.
    with pytest.raises(
        GeometryError,
        match=r"hole_1_csk_d=12.0 makes the countersink \(4.0 mm\) collide with hole_1_rim_r=2.0 in base_t",
    ):
        check_edit(str(csk_script), {"hole_1_csk_d": 12.0})
    rows = check_edit(str(csk_script), {"hole_1_csk_d": 10.0})
    assert {r["name"]: r["new"] for r in rows} == {"hole_1_csk_d": 10.0}

    chamf_script = tmp_path / "minus_z_chamfer_rim.py"
    chamf_script.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "base_x         = 40.0  # width along X\n"
        "base_y         = 30.0  # depth along Y\n"
        "base_t         = 6.0   # thickness along Z\n"
        "base_cx        = 0.0\n"
        "base_cy        = 0.0\n"
        "base_z0        = 0.0\n"
        "hole_1_d       = 4.0   # through hole, axis Z\n"
        "hole_1_chamfer = 2.0   # chamfer at the -Z end\n"
        "hole_1_rim_r   = 2.0   # rim fillet at the +Z end\n"
        "hole_1_x       = 0.0\n"
        "hole_1_y       = 0.0\n\n"
        "# --- model ---\n"
        "result = cq.Workplane('XY').box(base_x, base_y, base_t, centered=(True, True, False))\n",
        encoding="utf-8",
    )
    with pytest.raises(
        GeometryError,
        match=r"hole_1_chamfer=4.0 and hole_1_rim_r=2.0 do not both fit in the base thickness",
    ):
        check_edit(str(chamf_script), {"hole_1_chamfer": 4.0})
    rows = check_edit(str(chamf_script), {"hole_1_chamfer": 3.0})
    assert {r["name"]: r["new"] for r in rows} == {"hole_1_chamfer": 3.0}


def test_edit_refuses_overlapping_bosses_on_same_face(tmp_path):
    """Two bosses on the same face (including base fillets) must not overlap; opposite faces may share XY."""
    z_script = tmp_path / "two_z_bosses.py"
    z_script.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "extrude_len   = 10.0  # length along Z\n"
        "boss_1_d      = 8.0   # top boss\n"
        "boss_1_h      = 6.0\n"
        "boss_1_fillet = 1.0\n"
        "boss_1_x      = 12.0\n"
        "boss_1_y      = 15.0\n"
        "boss_2_d      = 8.0   # second top boss\n"
        "boss_2_h      = 6.0\n"
        "boss_2_x      = 26.0\n"
        "boss_2_y      = 15.0\n"
        "boss_3_d      = 8.0   # bottom boss\n"
        "boss_3_h      = 6.0\n"
        "boss_3_x      = 12.0\n"
        "boss_3_y      = 15.0\n"
        "boss_3_side   = -1\n"
        "# outline in the XY plane, (x, y)\n"
        "outline = [(0.0, 0.0), (40.0, 0.0), (40.0, 30.0), (0.0, 30.0)]\n\n"
        "# --- model ---\n"
        "result = cq.Workplane('XY').polyline(outline).close().extrude(extrude_len)\n",
        encoding="utf-8",
    )
    # boss_1 has footprint radius 4+1=5 at x=12; boss_2 has radius 4 at x=20.5 -> dist 8.5 < 9.0.
    with pytest.raises(GeometryError, match=r"boss_1_fillet overlaps boss_2_d"):
        check_edit(str(z_script), {"boss_2_x": 20.5})
    # boss_3 is on the bottom face at the same (12, 15) as boss_1, so it does not collide.
    rows = check_edit(str(z_script), {"boss_2_x": 22.0})
    assert {r["name"]: r["new"] for r in rows} == {"boss_2_x": 22.0}

    side_script = tmp_path / "two_side_bosses.py"
    side_script.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "extrude_len = 20.0  # length along Z\n"
        "boss_1_d    = 6.0   # +X boss on lower arm (x=40)\n"
        "boss_1_h    = 6.0\n"
        "boss_1_y    = 7.5\n"
        "boss_1_z    = 10.0\n"
        "boss_1_dir  = 1\n"
        "boss_2_d    = 6.0   # second +X boss on same x=40 wall\n"
        "boss_2_h    = 6.0\n"
        "boss_2_y    = 7.5\n"
        "boss_2_z    = 16.5\n"
        "boss_2_dir  = 1\n"
        "boss_3_d    = 6.0   # +X boss on stepped x=15 wall\n"
        "boss_3_h    = 6.0\n"
        "boss_3_y    = 25.0\n"
        "boss_3_z    = 10.0\n"
        "boss_3_dir  = 1\n"
        "# outline in the XY plane, (x, y)\n"
        "outline = [(0.0, 0.0), (40.0, 0.0), (40.0, 15.0), (15.0, 15.0), (15.0, 40.0), (0.0, 40.0)]\n\n"
        "# --- model ---\n"
        "result = cq.Workplane('XY').polyline(outline).close().extrude(extrude_len)\n",
        encoding="utf-8",
    )
    # Moving boss_2_z to 15.0 puts it 5.0 mm from boss_1 on the same x=40 wall (r1+r2=6.0).
    with pytest.raises(GeometryError, match=r"boss_1_d overlaps boss_2_d"):
        check_edit(str(side_script), {"boss_2_z": 15.0})
    # Keeping boss_1 and boss_2 6.5 mm apart is allowed; boss_3 is on a different +X wall.
    rows = check_edit(str(side_script), {"boss_3_z": 10.0, "boss_2_z": 16.5})
    assert {r["name"]: r["new"] for r in rows} == {"boss_3_z": 10.0, "boss_2_z": 16.5}


def test_edit_combined_extrusion_boss_blind_hole_depth_refuses_breakthrough(tmp_path):
    """A blind hole in a boss on a combined extrusion must stop short of boss_N_h + extrude_zK_len."""
    script = tmp_path / "combined_boss_blind_hole.py"
    script.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "extrude_z1_0   = 0.0   # start along Z\n"
        "extrude_z1_len = 10.0  # length along Z\n"
        "extrude_z2_0   = 0.0   # start along Z\n"
        "extrude_z2_len = 6.0   # length along Z\n"
        "boss_1_d       = 10.0  # boss diameter\n"
        "boss_1_h       = 8.0   # height above extrude_z1\n"
        "boss_1_x       = 15.0\n"
        "boss_1_y       = 15.0\n"
        "hole_1_d       = 4.0   # blind hole\n"
        "hole_1_depth   = 12.0  # blind depth from the free end of boss_1\n"
        "hole_1_x       = 15.0\n"
        "hole_1_y       = 15.0\n"
        "outline_z1 = [(0.0, 0.0), (30.0, 0.0), (30.0, 30.0), (0.0, 30.0)]\n"
        "outline_z2 = [(25.0, 0.0), (50.0, 0.0), (50.0, 30.0), (25.0, 30.0)]\n\n"
        "# --- model ---\n"
        "z1 = cq.Workplane('XY').polyline(outline_z1).close().extrude(extrude_z1_len)\n"
        "z2 = cq.Workplane('XY').polyline(outline_z2).close().extrude(extrude_z2_len)\n"
        "result = z1.union(z2)\n",
        encoding="utf-8",
    )
    # boss_1_h (8) + extrude_z1_len (10) = 18.0 mm.
    with pytest.raises(
        GeometryError,
        match=r"hole_1_depth=18.0 breaks through the plate \(boss_1_h \+ extrude_z1_len is 18.0 mm\)",
    ):
        check_edit(str(script), {"hole_1_depth": 18.0})
    rows = check_edit(str(script), {"hole_1_depth": 16.0})
    assert {r["name"]: r["new"] for r in rows} == {"hole_1_depth": 16.0}


def test_edit_corner_rounds_refuse_side_bosses_cutting_into_fillets(tmp_path):
    """Side bosses on a rectangular plate cannot cut into corner rounds or edge rounds."""
    plate = tmp_path / "filleted_plate_side_boss.py"
    plate.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "base_x   = 40.0  # width along X\n"
        "base_y   = 30.0  # depth along Y\n"
        "base_t   = 20.0  # thickness along Z\n"
        "base_cx  = 0.0\n"
        "base_cy  = 0.0\n"
        "base_z0  = 0.0\n"
        "fillet_r = 4.0   # vertical corner fillet radius\n"
        "boss_1_d = 6.0   # side boss diameter\n"
        "boss_1_h = 5.0   # side boss height\n"
        "boss_1_y = 0.0\n"
        "boss_1_z = 10.0\n"
        "boss_1_dir = 1   # +X wall\n\n"
        "# --- model ---\n"
        "result = cq.Workplane('XY').box(base_x, base_y, base_t)\n",
        encoding="utf-8",
    )
    # Moving boss_1_y to 9.0 (r=3 -> 12.0) cuts into the vertical corner round (15 - 4 = 11).
    with pytest.raises(
        GeometryError,
        match=r"fillet_r=4.0 does not fit: boss_1 cuts into a rounded vertical corner",
    ):
        check_edit(str(plate), {"boss_1_y": 9.0})
    # Moving it toward the other end of the Y face is refused the same way.
    with pytest.raises(
        GeometryError,
        match=r"fillet_r=4.0 does not fit: boss_1 cuts into a rounded vertical corner",
    ):
        check_edit(str(plate), {"boss_1_y": -9.0})
    rows = check_edit(str(plate), {"boss_1_y": 7.0})
    assert {r["name"]: r["new"] for r in rows} == {"boss_1_y": 7.0}

    rounded = tmp_path / "rounded_box_side_boss.py"
    rounded.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "base_x        = 40.0  # width along X\n"
        "base_y        = 30.0  # depth along Y\n"
        "base_t        = 20.0  # thickness along Z\n"
        "base_cx       = 0.0\n"
        "base_cy       = 0.0\n"
        "base_z0       = 0.0\n"
        "edge_fillet_r = 3.0   # fillet on every edge\n"
        "boss_1_d      = 6.0   # side boss diameter\n"
        "boss_1_h      = 5.0   # side boss height\n"
        "boss_1_fillet = 1.0   # base fillet\n"
        "boss_1_x      = 0.0\n"
        "boss_1_z      = 10.0\n"
        "boss_1_dir    = 2     # +Y wall\n\n"
        "# --- model ---\n"
        "result = cq.Workplane('XY').box(base_x, base_y, base_t)\n",
        encoding="utf-8",
    )
    # Moving boss_1_z to 15.0 (r=3 -> 18.0) cuts into the top rounded edge (20 - 3 = 17).
    with pytest.raises(
        GeometryError,
        match=r"edge_fillet_r=3.0 does not fit: boss_1 cuts into a rounded edge of the side face",
    ):
        check_edit(str(rounded), {"boss_1_z": 15.0})
    # A base fillet widens the footprint to 3 + 4.5 = 7.5, so z=10 reaches 18.0 > 17.
    with pytest.raises(
        GeometryError,
        match=r"edge_fillet_r=3.0 does not fit: boss_1 cuts into a rounded edge of the side face",
    ):
        check_edit(str(rounded), {"boss_1_fillet": 4.5})
    # Moving boss_1_x to 15.0 (r=3 -> 18.0) cuts into the vertical corner round (20 - 3 = 17).
    with pytest.raises(
        GeometryError,
        match=r"edge_fillet_r=3.0 does not fit: boss_1 cuts into a rounded vertical corner",
    ):
        check_edit(str(rounded), {"boss_1_x": 15.0})
    # A side boss comfortably inside the side face is allowed.
    rows = check_edit(str(rounded), {"boss_1_x": 5.0, "boss_1_z": 12.0})
    assert {r["name"]: r["new"] for r in rows} == {"boss_1_x": 5.0, "boss_1_z": 12.0}


def test_edit_flaring_boss_draft_counts_in_footprint_and_fit(tmp_path):
    """A negative boss_N_draft_deg widens the free end, so it counts in overlap and wall fit checks."""
    z_script = tmp_path / "two_flaring_z_bosses.py"
    z_script.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "extrude_len      = 10.0  # length along Z\n"
        "boss_1_d         = 8.0   # top boss\n"
        "boss_1_h         = 6.0\n"
        "boss_1_draft_deg = 5.0\n"
        "boss_1_x         = 12.0\n"
        "boss_1_y         = 15.0\n"
        "boss_2_d         = 8.0   # second top boss\n"
        "boss_2_h         = 6.0\n"
        "boss_2_draft_deg = 5.0\n"
        "boss_2_x         = 22.0\n"
        "boss_2_y         = 15.0\n"
        "# outline in the XY plane, (x, y)\n"
        "outline = [(0.0, 0.0), (40.0, 0.0), (40.0, 30.0), (0.0, 30.0)]\n\n"
        "# --- model ---\n"
        "result = cq.Workplane('XY').polyline(outline).close().extrude(extrude_len)\n",
        encoding="utf-8",
    )
    # At -20 deg the free ends grow to 4 + 6*tan(20 deg) ~= 6.18, and 6.18 + 6.18 > 10.
    with pytest.raises(GeometryError, match=r"boss_1_draft_deg overlaps boss_2_draft_deg"):
        check_edit(str(z_script), {"boss_1_draft_deg": -20.0, "boss_2_draft_deg": -20.0})
    # Positive draft tapers the free ends, so the bases 10 mm apart stay clear.
    rows = check_edit(str(z_script), {"boss_1_draft_deg": 10.0, "boss_2_draft_deg": 10.0})
    assert {r["name"]: r["new"] for r in rows} == {"boss_1_draft_deg": 10.0, "boss_2_draft_deg": 10.0}
    # A small negative draft grows the free ends to 4 + 6*tan(5 deg) ~= 4.52, and 9.05 < 10.
    rows = check_edit(str(z_script), {"boss_1_draft_deg": -5.0, "boss_2_draft_deg": -5.0})
    assert {r["name"]: r["new"] for r in rows} == {"boss_1_draft_deg": -5.0, "boss_2_draft_deg": -5.0}

    side_script = tmp_path / "flaring_side_boss.py"
    side_script.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "extrude_len      = 20.0  # length along Z\n"
        "boss_1_d         = 6.0   # side boss diameter\n"
        "boss_1_h         = 8.0   # side boss height\n"
        "boss_1_draft_deg = 5.0\n"
        "boss_1_y         = 22.0\n"
        "boss_1_z         = 10.0\n"
        "boss_1_dir       = 1     # +X wall\n"
        "# outline in the XY plane, (x, y)\n"
        "outline = [(0.0, 0.0), (40.0, 0.0), (40.0, 30.0), (0.0, 30.0)]\n\n"
        "# --- model ---\n"
        "result = cq.Workplane('XY').polyline(outline).close().extrude(extrude_len)\n",
        encoding="utf-8",
    )
    # At -45 deg the free end grows to 3 + 8 = 11, so 22 + 11 = 33 leaves the 30 mm wall.
    with pytest.raises(
        GeometryError,
        match=r"boss_1_draft_deg=-45.0 does not fit: the boss free end leaves the side wall",
    ):
        check_edit(str(side_script), {"boss_1_draft_deg": -45.0})
    # Positive draft keeps the free end inside the base circle.
    rows = check_edit(str(side_script), {"boss_1_draft_deg": 10.0})
    assert {r["name"]: r["new"] for r in rows} == {"boss_1_draft_deg": 10.0}
    # A small negative draft grows the free end to 3 + 8*tan(5 deg) ~= 3.70, and 22 + 3.70 < 30.
    rows = check_edit(str(side_script), {"boss_1_draft_deg": -5.0})
    assert {r["name"]: r["new"] for r in rows} == {"boss_1_draft_deg": -5.0}


def test_edit_slot_overlapping_a_z_boss_is_refused(tmp_path):
    """A slot cannot cut into a Z boss; a blind slot only meets bosses on the face it opens on."""
    through = tmp_path / "through_slot_and_boss.py"
    through.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "extrude_len = 10.0  # length along Z\n"
        "slot_1_len  = 10.0  # center-to-center length\n"
        "slot_1_w    = 4.0   # width, the end diameter\n"
        "slot_1_x    = 12.0\n"
        "slot_1_y    = 15.0\n"
        "slot_1_angle = 0.0\n"
        "boss_1_d    = 6.0   # top boss\n"
        "boss_1_h    = 5.0\n"
        "boss_1_x    = 30.0\n"
        "boss_1_y    = 15.0\n"
        "boss_2_d    = 6.0   # bottom boss\n"
        "boss_2_h    = 5.0\n"
        "boss_2_x    = 30.0\n"
        "boss_2_y    = 24.0\n"
        "boss_2_side = -1\n"
        "# outline in the XY plane, (x, y)\n"
        "outline = [(0.0, 0.0), (40.0, 0.0), (40.0, 30.0), (0.0, 30.0)]\n\n"
        "# --- model ---\n"
        "result = cq.Workplane('XY').polyline(outline).close().extrude(extrude_len)\n",
        encoding="utf-8",
    )
    # Slot spans x 7..17 at y=15 (r=2). Moving boss_1 to x=19 puts it 2 mm from the end (2 + 3 = 5).
    with pytest.raises(GeometryError, match=r"slot_1_w overlaps boss_1_d"):
        check_edit(str(through), {"boss_1_x": 19.0})
    # A through slot also cuts the bottom face, so the bottom boss is checked too.
    with pytest.raises(GeometryError, match=r"slot_1_w overlaps boss_2_d"):
        check_edit(str(through), {"boss_2_x": 12.0, "boss_2_y": 15.0})
    # Bosses clear of the slot are allowed.
    rows = check_edit(str(through), {"boss_1_x": 24.0})
    assert {r["name"]: r["new"] for r in rows} == {"boss_1_x": 24.0}

    blind = tmp_path / "blind_slot_and_boss.py"
    blind.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "extrude_len  = 10.0  # length along Z\n"
        "slot_1_len   = 10.0  # center-to-center length\n"
        "slot_1_w     = 4.0   # width, the end diameter\n"
        "slot_1_x     = 12.0\n"
        "slot_1_y     = 15.0\n"
        "slot_1_angle = 0.0\n"
        "slot_1_depth = 4.0   # blind depth from the top face\n"
        "boss_1_d     = 6.0   # top boss\n"
        "boss_1_h     = 5.0\n"
        "boss_1_x     = 30.0\n"
        "boss_1_y     = 15.0\n"
        "boss_2_d     = 6.0   # bottom boss\n"
        "boss_2_h     = 5.0\n"
        "boss_2_x     = 12.0\n"
        "boss_2_y     = 15.0\n"
        "boss_2_side  = -1\n"
        "# outline in the XY plane, (x, y)\n"
        "outline = [(0.0, 0.0), (40.0, 0.0), (40.0, 30.0), (0.0, 30.0)]\n\n"
        "# --- model ---\n"
        "result = cq.Workplane('XY').polyline(outline).close().extrude(extrude_len)\n",
        encoding="utf-8",
    )
    # The blind slot opens on the top face, so it cuts into the top boss moved onto its end.
    with pytest.raises(GeometryError, match=r"slot_1_w overlaps boss_1_d"):
        check_edit(str(blind), {"boss_1_x": 17.0})
    # boss_2 sits under the slot on the bottom face, opposite the blind slot, so it is allowed.
    rows = check_edit(str(blind), {"slot_1_w": 5.0})
    assert {r["name"]: r["new"] for r in rows} == {"slot_1_w": 5.0}


def test_edit_hole_overlapping_a_z_boss_is_refused(tmp_path):
    """A Z hole cannot cut into the side of a Z boss; a hole inside the boss is allowed."""
    through = tmp_path / "through_hole_and_boss.py"
    through.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "extrude_len = 10.0  # length along Z\n"
        "hole_1_d    = 4.0   # diameter (axis Z)\n"
        "hole_1_x    = 10.0\n"
        "hole_1_y    = 15.0\n"
        "boss_1_d    = 8.0   # top boss\n"
        "boss_1_h    = 5.0\n"
        "boss_1_x    = 30.0\n"
        "boss_1_y    = 15.0\n"
        "boss_2_d    = 8.0   # bottom boss\n"
        "boss_2_h    = 5.0\n"
        "boss_2_x    = 30.0\n"
        "boss_2_y    = 24.0\n"
        "boss_2_side = -1\n"
        "# outline in the XY plane, (x, y)\n"
        "outline = [(0.0, 0.0), (40.0, 0.0), (40.0, 30.0), (0.0, 30.0)]\n\n"
        "# --- model ---\n"
        "result = cq.Workplane('XY').polyline(outline).close().extrude(extrude_len)\n",
        encoding="utf-8",
    )
    # Hole r=2 at x=25, boss r=4 at x=30: dist 5 < 6, and the hole is not inside the boss.
    with pytest.raises(GeometryError, match=r"hole_1_d overlaps boss_1_d"):
        check_edit(str(through), {"hole_1_x": 25.0})
    # A through hole also cuts the bottom face, so the bottom boss is checked too.
    with pytest.raises(GeometryError, match=r"hole_1_d overlaps boss_2_d"):
        check_edit(str(through), {"boss_2_x": 14.0, "boss_2_y": 15.0})
    # Moving the boss over the hole so the hole lies inside the boss is allowed.
    rows = check_edit(str(through), {"boss_1_x": 10.0})
    assert {r["name"]: r["new"] for r in rows} == {"boss_1_x": 10.0}
    # A hole that only touches the boss from outside is left alone (dist 6 = 2 + 4).
    rows = check_edit(str(through), {"hole_1_x": 24.0})
    assert {r["name"]: r["new"] for r in rows} == {"hole_1_x": 24.0}

    blind = tmp_path / "blind_hole_and_boss.py"
    blind.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "extrude_len  = 10.0  # length along Z\n"
        "hole_1_d     = 4.0   # diameter (axis Z)\n"
        "hole_1_x     = 10.0\n"
        "hole_1_y     = 15.0\n"
        "hole_1_depth = 4.0   # blind depth from the top face\n"
        "boss_1_d     = 8.0   # top boss\n"
        "boss_1_h     = 5.0\n"
        "boss_1_x     = 30.0\n"
        "boss_1_y     = 15.0\n"
        "boss_2_d     = 8.0   # bottom boss\n"
        "boss_2_h     = 5.0\n"
        "boss_2_x     = 10.0\n"
        "boss_2_y     = 15.0\n"
        "boss_2_side  = -1\n"
        "# outline in the XY plane, (x, y)\n"
        "outline = [(0.0, 0.0), (40.0, 0.0), (40.0, 30.0), (0.0, 30.0)]\n\n"
        "# --- model ---\n"
        "result = cq.Workplane('XY').polyline(outline).close().extrude(extrude_len)\n",
        encoding="utf-8",
    )
    # The blind hole opens on the top face, so it cuts into the top boss moved onto it.
    with pytest.raises(GeometryError, match=r"hole_1_d overlaps boss_1_d"):
        check_edit(str(blind), {"boss_1_x": 14.0})
    # boss_2 sits under the hole on the bottom face, opposite the blind hole, so it is allowed.
    rows = check_edit(str(blind), {"hole_1_d": 5.0})
    assert {r["name"]: r["new"] for r in rows} == {"hole_1_d": 5.0}

    hosted = tmp_path / "hole_in_boss.py"
    hosted.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "extrude_len  = 10.0  # length along Z\n"
        "boss_1_d     = 8.0   # top boss\n"
        "boss_1_h     = 5.0\n"
        "boss_1_x     = 20.0\n"
        "boss_1_y     = 15.0\n"
        "hole_1_d     = 3.0   # diameter (axis Z)\n"
        "hole_1_x     = 20.0\n"
        "hole_1_y     = 15.0\n"
        "hole_1_depth = 4.0   # blind depth from the free end of boss_1\n"
        "# outline in the XY plane, (x, y)\n"
        "outline = [(0.0, 0.0), (40.0, 0.0), (40.0, 30.0), (0.0, 30.0)]\n\n"
        "# --- model ---\n"
        "result = cq.Workplane('XY').polyline(outline).close().extrude(extrude_len)\n",
        encoding="utf-8",
    )
    # Hole r=1.5 moved to x=23: dist 3 + 1.5 = 4.5 > boss r=4, so it leaves the boss.
    with pytest.raises(GeometryError, match=r"hole_1_d leaves boss_1"):
        check_edit(str(hosted), {"hole_1_x": 23.0})
    rows = check_edit(str(hosted), {"hole_1_x": 21.0})
    assert {r["name"]: r["new"] for r in rows} == {"hole_1_x": 21.0}


def test_edit_side_hole_overlapping_a_side_boss_is_refused(tmp_path):
    """An X or Y hole cannot cut into the side of a side boss on the wall it opens on."""
    outline = tmp_path / "x_hole_and_side_boss.py"
    outline.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "extrude_len = 20.0  # length along Z\n"
        "boss_1_d    = 8.0   # side boss diameter\n"
        "boss_1_h    = 6.0   # length outward from the +X wall\n"
        "boss_1_y    = 15.0\n"
        "boss_1_z    = 10.0\n"
        "boss_1_dir  = 1.0   # +X wall\n"
        "hole_1_d    = 4.0   # diameter (axis X)\n"
        "hole_1_y    = 6.0\n"
        "hole_1_z    = 10.0\n"
        "# outline in the XY plane, (x, y)\n"
        "outline = [(0.0, 0.0), (40.0, 0.0), (40.0, 30.0), (0.0, 30.0)]\n\n"
        "# --- model ---\n"
        "result = cq.Workplane('XY').polyline(outline).close().extrude(extrude_len)\n",
        encoding="utf-8",
    )
    # Hole r=2 at y=10, boss r=4 at y=15: dist 5 < 6, and the hole is not inside the boss.
    with pytest.raises(GeometryError, match=r"hole_1_d overlaps boss_1_d"):
        check_edit(str(outline), {"hole_1_y": 10.0})
    with pytest.raises(GeometryError, match=r"hole_1_d overlaps boss_1_d"):
        check_edit(str(outline), {"boss_1_y": 10.0})
    # A hole whose circle lies inside the side boss is allowed.
    rows = check_edit(str(outline), {"hole_1_y": 15.0})
    assert {r["name"]: r["new"] for r in rows} == {"hole_1_y": 15.0}
    # Touching from outside is left alone (dist 6 = 2 + 4).
    rows = check_edit(str(outline), {"hole_1_y": 9.0})
    assert {r["name"]: r["new"] for r in rows} == {"hole_1_y": 9.0}

    y_axis = tmp_path / "y_hole_and_side_boss.py"
    y_axis.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "extrude_len = 20.0  # length along Z\n"
        "boss_1_d    = 8.0   # side boss diameter\n"
        "boss_1_h    = 6.0   # length outward from the +Y wall\n"
        "boss_1_x    = 15.0\n"
        "boss_1_z    = 10.0\n"
        "boss_1_dir  = 2.0   # +Y wall\n"
        "hole_1_d    = 4.0   # diameter (axis Y)\n"
        "hole_1_x    = 6.0\n"
        "hole_1_z    = 10.0\n"
        "# outline in the XY plane, (x, y)\n"
        "outline = [(0.0, 0.0), (40.0, 0.0), (40.0, 30.0), (0.0, 30.0)]\n\n"
        "# --- model ---\n"
        "result = cq.Workplane('XY').polyline(outline).close().extrude(extrude_len)\n",
        encoding="utf-8",
    )
    with pytest.raises(GeometryError, match=r"hole_1_d overlaps boss_1_d"):
        check_edit(str(y_axis), {"hole_1_x": 10.0})
    rows = check_edit(str(y_axis), {"hole_1_x": 15.0})
    assert {r["name"]: r["new"] for r in rows} == {"hole_1_x": 15.0}

    # Box side bosses have no boss_N_dir; the height note names the face.
    box = tmp_path / "box_side_bosses.py"
    box.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "base_x   = 40.0  # base length (X)\n"
        "base_y   = 30.0  # base width (Y)\n"
        "base_t   = 20.0  # base thickness (Z)\n"
        "base_cx  = 20.0\n"
        "base_cy  = 15.0\n"
        "base_z0  = 0.0  # bottom face height\n"
        "boss_1_d = 8.0  # diameter\n"
        "boss_1_h = 6.0  # height from the -X face\n"
        "boss_1_y = 8.0\n"
        "boss_1_z = 10.0\n"
        "boss_2_d = 8.0  # diameter\n"
        "boss_2_h = 6.0  # height from the +X face\n"
        "boss_2_y = 22.0\n"
        "boss_2_z = 10.0\n"
        "hole_1_d = 4.0  # diameter (axis X)\n"
        "hole_1_y = 6.0\n"
        "hole_1_z = 4.0\n"
        "hole_1_depth = 8.0  # blind depth from the +X face\n\n"
        "# --- model ---\n"
        "result = None\n",
        encoding="utf-8",
    )
    # The blind hole opens on the +X face, so it cuts into boss_2 on that face.
    with pytest.raises(GeometryError, match=r"hole_1_d overlaps boss_2_d"):
        check_edit(str(box), {"hole_1_y": 17.0, "hole_1_z": 10.0})
    # boss_1 is on the -X face, opposite the blind hole, so crossing it is allowed.
    rows = check_edit(str(box), {"hole_1_y": 12.0, "hole_1_z": 10.0})
    assert {r["name"]: r["new"] for r in rows} == {"hole_1_y": 12.0, "hole_1_z": 10.0}


def test_edit_hole_or_slot_overlapping_a_pad_is_refused(tmp_path):
    """A Z hole or slot cannot cut into the side of a rectangular pad on the top face."""
    holed = tmp_path / "pad_and_hole.py"
    holed.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "base_x   = 40.0  # base length (X)\n"
        "base_y   = 30.0  # base width (Y)\n"
        "base_t   = 10.0  # base thickness (Z)\n"
        "base_cx  = 20.0\n"
        "base_cy  = 15.0\n"
        "base_z0  = 0.0  # bottom face height\n"
        "pad_1_w  = 10.0  # X size\n"
        "pad_1_l  = 8.0  # Y size\n"
        "pad_1_h  = 4.0  # height above top face\n"
        "pad_1_x  = 28.0\n"
        "pad_1_y  = 15.0\n"
        "hole_1_d = 4.0  # diameter\n"
        "hole_1_x = 10.0\n"
        "hole_1_y = 15.0\n\n"
        "# --- model ---\n"
        "result = None\n",
        encoding="utf-8",
    )
    # Pad spans x 23..33. Hole r=2 at x=22 reaches x=24, into the pad edge.
    with pytest.raises(GeometryError, match=r"hole_1_d overlaps pad_1"):
        check_edit(str(holed), {"hole_1_x": 22.0})
    with pytest.raises(GeometryError, match=r"hole_1_d overlaps pad_1"):
        check_edit(str(holed), {"pad_1_x": 13.0})
    # A hole whose circle lies inside the pad is allowed.
    rows = check_edit(str(holed), {"hole_1_x": 28.0})
    assert {r["name"]: r["new"] for r in rows} == {"hole_1_x": 28.0}
    # Touching the pad edge from outside is left alone (hole reaches x=23).
    rows = check_edit(str(holed), {"hole_1_x": 21.0})
    assert {r["name"]: r["new"] for r in rows} == {"hole_1_x": 21.0}
    # A hole wider than the pad swallows it and is refused.
    with pytest.raises(GeometryError, match=r"hole_1_d overlaps pad_1"):
        check_edit(str(holed), {"hole_1_x": 28.0, "hole_1_d": 12.0})

    slotted = tmp_path / "pad_and_slot.py"
    slotted.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "base_x       = 60.0  # base length (X)\n"
        "base_y       = 40.0  # base width (Y)\n"
        "base_t       = 10.0  # base thickness (Z)\n"
        "base_cx      = 30.0\n"
        "base_cy      = 20.0\n"
        "base_z0      = 0.0  # bottom face height\n"
        "pad_1_w      = 10.0  # X size\n"
        "pad_1_l      = 8.0  # Y size\n"
        "pad_1_h      = 4.0  # height above top face\n"
        "pad_1_x      = 45.0\n"
        "pad_1_y      = 20.0\n"
        "slot_1_len   = 10.0  # center-to-center length\n"
        "slot_1_w     = 4.0  # width, the end diameter\n"
        "slot_1_x     = 15.0  # center\n"
        "slot_1_y     = 20.0  # center\n"
        "slot_1_angle = 0.0  # direction of the slot axis, degrees\n\n"
        "# --- model ---\n"
        "result = None\n",
        encoding="utf-8",
    )
    # Slot ends at x=20, plus r=2 reaches x=22. At x=36 the end reaches x=43, into the pad (x 40..50).
    with pytest.raises(GeometryError, match=r"slot_1_w overlaps pad_1"):
        check_edit(str(slotted), {"slot_1_x": 36.0})
    rows = check_edit(str(slotted), {"slot_1_x": 33.0})
    assert {r["name"]: r["new"] for r in rows} == {"slot_1_x": 33.0}
    # A slot that lies inside a wider pad is a slot through the pad.
    rows = check_edit(str(slotted), {"slot_1_x": 45.0, "pad_1_w": 20.0})
    assert {r["name"]: r["new"] for r in rows} == {"slot_1_x": 45.0, "pad_1_w": 20.0}
    # The same slot in the original 10 mm wide pad sticks out of both ends.
    with pytest.raises(GeometryError, match=r"slot_1_w overlaps pad_1"):
        check_edit(str(slotted), {"slot_1_x": 45.0})


def test_edit_pad_leaving_the_plate_is_refused(tmp_path):
    """A rectangular pad has to stay on the top face of its box."""
    script = tmp_path / "pads.py"
    script.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "base_x   = 60.0  # base length (X)\n"
        "base_y   = 40.0  # base width (Y)\n"
        "base_t   = 10.0  # base thickness (Z)\n"
        "base_cx  = 30.0\n"
        "base_cy  = 20.0\n"
        "base_z0  = 0.0  # bottom face height\n"
        "pad_1_w  = 10.0  # X size\n"
        "pad_1_l  = 8.0  # Y size\n"
        "pad_1_h  = 4.0  # height above top face\n"
        "pad_1_x  = 15.0\n"
        "pad_1_y  = 20.0\n"
        "pad_2_w  = 10.0  # X size\n"
        "pad_2_l  = 8.0  # Y size\n"
        "pad_2_h  = 4.0  # height above top face\n"
        "pad_2_x  = 40.0\n"
        "pad_2_y  = 20.0\n\n"
        "# --- model ---\n"
        "result = None\n",
        encoding="utf-8",
    )
    # pad_1 spans x 10..20; moving it to x=2 puts it across x=0.
    with pytest.raises(GeometryError, match=r"pad_1 leaves the top face of the plate"):
        check_edit(str(script), {"pad_1_x": 2.0})
    with pytest.raises(GeometryError, match=r"pad_2 leaves the top face of the plate"):
        check_edit(str(script), {"pad_2_x": 56.0})
    with pytest.raises(GeometryError, match=r"pad_1 leaves the top face of the plate"):
        check_edit(str(script), {"pad_1_l": 41.0})
    # Flush with the plate edge is allowed.
    rows = check_edit(str(script), {"pad_1_x": 5.0})
    assert {r["name"]: r["new"] for r in rows} == {"pad_1_x": 5.0}
    rows = check_edit(str(script), {"pad_2_x": 55.0})
    assert {r["name"]: r["new"] for r in rows} == {"pad_2_x": 55.0}


def test_edit_pad_overlapping_a_pad_or_top_boss_is_refused(tmp_path):
    """Pads and top bosses on the same top face must not merge into each other."""
    script = tmp_path / "pads_and_boss.py"
    script.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "base_x   = 60.0  # base length (X)\n"
        "base_y   = 40.0  # base width (Y)\n"
        "base_t   = 10.0  # base thickness (Z)\n"
        "base_cx  = 30.0\n"
        "base_cy  = 20.0\n"
        "base_z0  = 0.0  # bottom face height\n"
        "pad_1_w  = 10.0  # X size\n"
        "pad_1_l  = 8.0  # Y size\n"
        "pad_1_h  = 4.0  # height above top face\n"
        "pad_1_x  = 15.0\n"
        "pad_1_y  = 20.0\n"
        "pad_2_w  = 10.0  # X size\n"
        "pad_2_l  = 8.0  # Y size\n"
        "pad_2_h  = 4.0  # height above top face\n"
        "pad_2_x  = 40.0\n"
        "pad_2_y  = 20.0\n"
        "boss_1_d = 6.0  # diameter at the top face\n"
        "boss_1_h = 5.0  # height\n"
        "boss_1_x = 30.0\n"
        "boss_1_y = 8.0\n\n"
        "# --- model ---\n"
        "result = None\n",
        encoding="utf-8",
    )
    # pad_1 spans x 10..20; pad_2 at x=24 spans x 19..29.
    with pytest.raises(GeometryError, match=r"pad_1 overlaps pad_2"):
        check_edit(str(script), {"pad_2_x": 24.0})
    # Pads that only touch (pad_2 spans x 20..30) are left alone.
    rows = check_edit(str(script), {"pad_2_x": 25.0})
    assert {r["name"]: r["new"] for r in rows} == {"pad_2_x": 25.0}
    # pad_1 ends at x=20; boss r=3 at x=22 reaches x=19.
    with pytest.raises(GeometryError, match=r"boss_1_d overlaps pad_1"):
        check_edit(str(script), {"boss_1_x": 22.0, "boss_1_y": 20.0})
    # A boss inside a pad merges with it too.
    with pytest.raises(GeometryError, match=r"boss_1_d overlaps pad_1"):
        check_edit(str(script), {"boss_1_x": 15.0, "boss_1_y": 20.0})
    # A boss that only touches the pad edge (x=23) is left alone.
    rows = check_edit(str(script), {"boss_1_x": 23.0, "boss_1_y": 20.0})
    assert {r["name"]: r["new"] for r in rows} == {"boss_1_x": 23.0, "boss_1_y": 20.0}


def test_edit_pad_cutting_into_corner_rounds_is_refused(tmp_path):
    """A rectangular pad on a plate with rounded vertical corners must stay off those rounds."""
    script = tmp_path / "pad_fillet.py"
    script.write_text(
        '"""Parametric CadQuery model generated by mesh2cad."""\n'
        "import cadquery as cq\n\n"
        "# --- parameters ---\n"
        "base_x   = 60.0  # base length (X)\n"
        "base_y   = 40.0  # base width (Y)\n"
        "base_t   = 10.0  # base thickness (Z)\n"
        "base_cx  = 30.0\n"
        "base_cy  = 20.0\n"
        "base_z0  = 0.0  # bottom face height\n"
        "fillet_r = 5.0  # vertical corner radius\n"
        "pad_1_w  = 10.0  # X size\n"
        "pad_1_l  = 8.0  # Y size\n"
        "pad_1_h  = 4.0  # height above top face\n"
        "pad_1_x  = 30.0\n"
        "pad_1_y  = 20.0\n\n"
        "# --- model ---\n"
        "result = None\n",
        encoding="utf-8",
    )
    # Pad moved into the corner at (0, 0) covers the corner point, outside the round.
    with pytest.raises(GeometryError, match=r"fillet_r=5.0 does not fit: pad_1 cuts into a rounded vertical corner"):
        check_edit(str(script), {"pad_1_x": 5.0, "pad_1_y": 4.0})
    # Pad spans x 2..12, y 1..9: its corner (2, 1) is 5.0 from the round centre (5, 5).
    rows = check_edit(str(script), {"pad_1_x": 7.0, "pad_1_y": 5.0})
    assert {r["name"]: r["new"] for r in rows} == {"pad_1_x": 7.0, "pad_1_y": 5.0}
    # Flush with a straight side, away from the corners, is allowed.
    rows = check_edit(str(script), {"pad_1_x": 5.0})
    assert {r["name"]: r["new"] for r in rows} == {"pad_1_x": 5.0}


def test_clip_plane_renders_for_a_normal_along_x_below_one(tmp_path):
    """A clip normal along X still renders when its X component is below 0.9."""
    script = _script(tmp_path, _prusa_stl("endstop-block"), "cadquery")
    text = script.read_text(encoding="utf-8")
    assert "clip_1_x" in text
    # The helper direction comes from the smallest component, not from abs(x) < 0.9.
    assert "abs(clip_1_x) < 0.9" not in text
    rows = edit_script(str(script), {"clip_1_x": 0.5, "clip_1_y": 0.0, "clip_1_z": 0.0})
    assert rows["rendered"] and rows["valid_solid"]
    rows = edit_script(str(script), {"clip_1_x": -0.1, "clip_1_y": 0.0, "clip_1_z": 0.0})
    assert rows["rendered"] and rows["valid_solid"]
    macro = _script(tmp_path, _prusa_stl("endstop-block"), "freecad")
    assert "abs(nx) < 0.9" not in macro.read_text(encoding="utf-8")


def test_edit_zero_clip_normal_is_refused(tmp_path):
    """A clip plane whose normal is (0, 0, 0) is refused with a plain message."""
    for kind in ("cadquery", "openscad", "freecad"):
        script = _script(tmp_path, _prusa_stl("endstop-block"), kind)
        with pytest.raises(GeometryError, match=r"clip_1 normal is zero"):
            check_edit(str(script), {"clip_1_x": 0.0, "clip_1_y": 0.0, "clip_1_z": 0.0})
        rows = check_edit(str(script), {"clip_1_x": 0.0, "clip_1_y": 0.0})
        assert {r["name"] for r in rows} == {"clip_1_x", "clip_1_y"}
