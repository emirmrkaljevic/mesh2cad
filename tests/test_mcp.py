import asyncio
import json

import pytest

pytest.importorskip("mcp")
from mesh2cad.mcp_server import mcp  # noqa: E402
from parts import cube, to_mesh  # noqa: E402


def test_mcp_tools(tmp_path):
    stl = tmp_path / "c.stl"
    to_mesh(cube()).export(stl)
    names = {t.name for t in asyncio.run(mcp.list_tools())}
    assert {"convert", "analyze", "report"} <= names
    res = asyncio.run(mcp.call_tool("convert", {"input_path": str(stl)}))
    if isinstance(res, tuple):
        res = res[0]
    content = getattr(res, "content", res)
    data = getattr(res, "structured_content", None) or getattr(res, "structuredContent", None)
    if not data or "output" not in data:
        data = json.loads(content[0].text)
    assert data["output"]["faces"] == {"plane": 6}
    assert (tmp_path / "c.step").exists()


def _call(name, args):
    res = asyncio.run(mcp.call_tool(name, args))
    if isinstance(res, tuple):
        res = res[0]
    data = getattr(res, "structured_content", None) or getattr(res, "structuredContent", None)
    if data and "result" in data and len(data) == 1:
        data = data["result"]
    if not data:
        text = getattr(res, "content", res)[0].text
        try:
            data = json.loads(text)
        except ValueError:
            data = text
    return data


@pytest.mark.parametrize("tool", ["convert", "analyze", "to_cadquery", "to_openscad", "to_freecad"])
def test_mcp_bad_input_returns_error(tmp_path, tool):
    missing = _call(tool, {"input_path": str(tmp_path / "nope.stl")})
    assert "input file not found" in missing["error"]
    bad = tmp_path / "bad.stl"
    bad.write_bytes(b"not a mesh")
    assert "error" in _call(tool, {"input_path": str(bad)})
    stl = tmp_path / "c.stl"
    to_mesh(cube()).export(stl)
    assert "tolerance must be a positive number" in _call(tool, {"input_path": str(stl), "tol": -1})["error"]


def test_mcp_report_and_output_errors(tmp_path):
    stl = tmp_path / "c.stl"
    to_mesh(cube()).export(stl)
    assert str(_call("report", {"input_path": str(tmp_path / "x.stl")})).startswith("error: input file not found")
    same = _call("convert", {"input_path": str(stl), "output_path": str(stl)})
    assert "is the input mesh" in same["error"]
    assert stl.stat().st_size > 100
    nodir = _call("to_openscad", {"input_path": str(stl), "output_path": str(tmp_path / "no" / "c.scad")})
    assert "output directory does not exist" in nodir["error"]


def test_mcp_params_binary_and_directory_return_error(tmp_path):
    stl = tmp_path / "c.stl"
    to_mesh(cube()).export(stl)
    assert "not a script mesh2cad generated" in _call("list_params", {"script_path": str(stl)})["error"]
    assert "not a script mesh2cad generated" in _call("edit_params", {"script_path": str(stl), "changes": {"base_x": 1}})["error"]
    assert "script path is a directory" in _call("list_params", {"script_path": str(tmp_path)})["error"]
    assert "script path is a directory" in _call("edit_params", {"script_path": str(tmp_path), "changes": {"base_x": 1}})["error"]


def test_mcp_edit_params_default_render_directory_returns_error(tmp_path):
    stl = tmp_path / "box.stl"
    to_mesh(cube()).export(stl)
    script = tmp_path / "box.py"
    res = _call("to_cadquery", {"input_path": str(stl), "output_path": str(script)})
    assert "error" not in res
    before = script.read_text(encoding="utf-8")
    (tmp_path / "box.step").mkdir()
    err = _call("edit_params", {"script_path": str(script), "changes": {"base_x": "+1"}})
    assert "output is a directory" in err["error"]
    assert script.read_text(encoding="utf-8") == before


@pytest.mark.parametrize("tool", ["to_cadquery", "to_openscad", "to_freecad"])
def test_mcp_script_writers_refuse_mesh_or_step_paths(tmp_path, tool):
    stl = tmp_path / "c.stl"
    to_mesh(cube()).export(stl)
    step = tmp_path / "keep.step"
    step.write_text("ISO-10303-21;")
    err = _call(tool, {"input_path": str(stl), "output_path": str(step)})
    assert "script output cannot be a .step file" in err["error"]
    assert step.read_text() == "ISO-10303-21;"
    err2 = _call(tool, {"input_path": str(stl), "output_path": str(tmp_path / "out.stl")})
    assert "script output cannot be a .stl file" in err2["error"]
    assert not (tmp_path / "out.stl").exists()


def test_mcp_convert_writes_step_without_console_banner(tmp_path, capsys):
    stl = tmp_path / "c.stl"
    to_mesh(cube()).export(stl)
    data = _call("convert", {"input_path": str(stl)})
    assert data["output"]["faces"] == {"plane": 6}
    out = capsys.readouterr()
    assert "Statistics on Transfer" not in out.out
    assert "Statistics on Transfer" not in out.err


def test_mcp_convert_returns_error_when_step_write_is_refused(tmp_path):
    one = tmp_path / "one.stl"
    one.write_text(
        "solid a\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\n"
        "vertex 0 1 0\nendloop\nendfacet\nendsolid a\n"
    )
    data = _call("convert", {"input_path": str(one), "output_path": str(tmp_path / "one.step")})
    assert "STEP write refused" in data["error"]
    assert not (tmp_path / "one.step").exists()


def test_mcp_convert_refuses_non_step_output_path(tmp_path):
    stl = tmp_path / "c.stl"
    to_mesh(cube()).export(stl)
    keep = tmp_path / "keep.py"
    keep.write_text("# keep\n")
    for target in (keep, tmp_path / "other.stl"):
        err = _call("convert", {"input_path": str(stl), "output_path": str(target)})
        assert "STEP output must be a .step or .stp file" in err["error"]
    assert keep.read_text() == "# keep\n"
    assert not (tmp_path / "other.stl").exists()
    stp = tmp_path / "ok.stp"
    ok = _call("convert", {"input_path": str(stl), "output_path": str(stp)})
    assert "error" not in ok and stp.exists()


def test_mcp_loads_input_mesh_once(tmp_path, monkeypatch):
    import mesh2cad.io as io_mod
    stl = tmp_path / "c.stl"
    to_mesh(cube()).export(stl)
    real = io_mod.load_mesh
    calls = 0

    def counted(path):
        nonlocal calls
        calls += 1
        return real(path)

    monkeypatch.setattr(io_mod, "load_mesh", counted)
    out = _call("convert", {"input_path": str(stl), "output_path": str(tmp_path / "c.step")})
    assert "error" not in out and calls == 1
    calls = 0
    an = _call("analyze", {"input_path": str(stl)})
    assert "error" not in an and calls == 1
    calls = 0
    rep = _call("report", {"input_path": str(stl)})
    assert "mesh2cad fidelity report" in rep and calls == 1
    for tool, suffix in (("to_cadquery", ".py"), ("to_openscad", ".scad"), ("to_freecad", ".FCMacro")):
        calls = 0
        res = _call(tool, {"input_path": str(stl), "output_path": str(tmp_path / ("once" + suffix))})
        assert "error" not in res and calls == 1


def test_mcp_script_writers_refuse_mismatched_script_suffixes(tmp_path):
    stl = tmp_path / "c.stl"
    to_mesh(cube()).export(stl)
    keep = tmp_path / "keep.scad"
    keep.write_text("// keep\n")
    err = _call("to_cadquery", {"input_path": str(stl), "output_path": str(keep)})
    assert "cadquery output cannot be a .scad file" in err["error"]
    assert keep.read_text() == "// keep\n"
    err2 = _call("to_openscad", {"input_path": str(stl), "output_path": str(tmp_path / "out.py")})
    assert "openscad output cannot be a .py file" in err2["error"]
    err3 = _call("to_freecad", {"input_path": str(stl), "output_path": str(tmp_path / "out.py")})
    assert "freecad output cannot be a .py file" in err3["error"]
