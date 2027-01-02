"""mesh2cad command line."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__



class _CliError(Exception):
    """A problem with the command line input or output paths."""


_MESH_SUFFIXES = (".stl", ".obj", ".ply")
_STEP_SUFFIXES = (".step", ".stp")
_REPORT_SUFFIXES = (".json", ".md")
_SOLID_SUFFIXES = (".stl", ".obj", ".ply", ".step", ".stp")
_SCRIPT_SUFFIXES = {"cadquery": ".py", "openscad": ".scad", "freecad": ".fcmacro"}


def _check_mesh_input(path: str):
    """Reject an input the loader cannot turn into triangles, with a plain message.

    Without this the loader or the segmentation raises, and the command
    ends in a traceback.
    """
    from .io import load_mesh

    p = Path(path)
    if not p.exists():
        raise _CliError(f"input file not found: {path}")
    if not p.is_file():
        raise _CliError(f"input is not a file: {path}")
    if p.suffix.lower() not in _MESH_SUFFIXES:
        raise _CliError(f"unsupported input format: {path} (expected .stl, .obj or .ply)")
    try:
        m = load_mesh(path)
    except Exception as exc:  # trimesh raises several types for a damaged file
        raise _CliError(f"could not read mesh {path}: {exc}") from exc
    if len(m.faces) == 0:
        raise _CliError(f"mesh has no triangles: {path}")
    return m


def _check_output_path(path: str) -> None:
    """The output must not be a directory, and its folder must exist."""
    p = Path(path)
    if p.is_dir():
        raise _CliError(f"output path is a directory: {path}")
    parent = p.parent
    if not parent.is_dir():
        raise _CliError(f"output directory does not exist: {parent}")


def _same_file(a: str, b: str) -> bool:
    try:
        pa, pb = Path(a), Path(b)
        if pa.exists() and pb.exists():
            return pa.samefile(pb)
        return pa.resolve() == pb.resolve()
    except OSError:
        return False


def _check_not_input(out: str, src: str) -> None:
    """An output must not replace the input mesh."""
    if _same_file(out, src):
        raise _CliError(f"output path is the input mesh: {out}. Nothing was written.")


def _check_step_output_path(path: str) -> None:
    """STEP output must end in .step or .stp so it does not overwrite a mesh or script."""
    if Path(path).suffix.lower() not in _STEP_SUFFIXES:
        raise _CliError(f"STEP output must be a .step or .stp file: {path}. Nothing was written.")


def _check_script_output_path(path: str, kind: str | None = None) -> None:
    """Script writers output source text, so they must not overwrite a mesh, STEP, or another backend's script."""
    suffix = Path(path).suffix.lower()
    if suffix in _SOLID_SUFFIXES:
        raise _CliError(f"script output cannot be a {suffix} file: {path}. Nothing was written.")
    if kind and suffix in _SCRIPT_SUFFIXES.values() and suffix != _SCRIPT_SUFFIXES[kind]:
        expected = _SCRIPT_SUFFIXES[kind]
        raise _CliError(f"{kind} output cannot be a {suffix} file (expected {expected}): {path}. Nothing was written.")


def _check_report_output_path(path: str) -> None:
    """Report output must end in .json or .md so it does not overwrite another file type."""
    if Path(path).suffix.lower() not in _REPORT_SUFFIXES:
        raise _CliError(f"report output must be a .json or .md file: {path}. Nothing was written.")


def _check_distinct_outputs(paths: list[str]) -> None:
    """Two output flags must not write to the same file."""
    seen: list[str] = []
    for path in paths:
        for prev in seen:
            if _same_file(path, prev):
                raise _CliError(f"two outputs point to the same file: {path}. Nothing was written.")
        seen.append(path)


def _script(kind: str, path: str, a, mesh=None) -> tuple[int, dict | None]:
    from .parametric import Unsupported
    kw = dict(tol=a.tol, cylinders=not a.no_cylinders, spheres=not a.no_spheres, cones=not a.no_cones, mesh=mesh)
    if kind == "cadquery":
        from .convert import cadquery_file as write
        label, missing = "CadQuery", " (install cadquery to verify)"
    elif kind == "openscad":
        from .convert import openscad_file as write
        label, missing = "OpenSCAD", " (unverified: openscad not available)"
    else:
        from .convert import freecad_file as write
        label, missing = "FreeCAD", " (unverified: freecadcmd not available)"
    try:
        info = write(a.input, path, **kw)
    except Unsupported as e:
        print(f"cannot write {label} script: {e}", file=sys.stderr)
        return 2, None
    if not a.json:
        q = info["check"]
        chk = f" max_dev={q['max_deviation']:.4f}" if q else missing
        print(f"wrote {path}  params={len(info['parameters'])}{chk}")
    return 0, info


def _check_tol(a) -> None:
    from .convert import check_tol
    try:
        check_tol(a.tol)
    except ValueError as exc:
        raise _CliError(str(exc)) from exc


def _convert(a) -> int:
    try:
        _check_tol(a)
        return _convert_checked(a)
    except _CliError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except RuntimeError as exc:
        if str(exc).startswith("STEP write"):
            print(str(exc), file=sys.stderr)
            return 1
        raise


def _convert_checked(a) -> int:
    from . import brep
    from .convert import convert_mesh
    mesh = _check_mesh_input(a.input)
    writes_step = bool(a.output) or not (a.cadquery or a.openscad or a.freecad)
    step_out = a.output or (str(Path(a.input).with_suffix(".step")) if writes_step else None)
    outputs = [out for out in (a.cadquery, a.openscad, a.freecad, step_out, a.report) if out]
    for out in outputs:
        _check_output_path(out)
        _check_not_input(out, a.input)
    _check_distinct_outputs(outputs)
    if a.report and not writes_step:
        raise _CliError("--report needs STEP output (pass -o OUT.step or drop script-only flags). Nothing was written.")
    if step_out:
        _check_step_output_path(step_out)
    if a.report:
        _check_report_output_path(a.report)
    for kind, out in (("cadquery", a.cadquery), ("openscad", a.openscad), ("freecad", a.freecad)):
        if out:
            _check_script_output_path(out, kind)
    scripts: dict[str, dict] = {}
    for kind, path in (("cadquery", a.cadquery), ("openscad", a.openscad), ("freecad", a.freecad)):
        if not path:
            continue
        rc, info = _script(kind, path, a, mesh)
        if rc:
            return rc
        if info is not None:
            scripts[kind] = info
    if not writes_step:
        if a.json:
            payload = next(iter(scripts.values())) if len(scripts) == 1 else {"scripts": scripts}
            print(json.dumps(payload, indent=2))
        return 0
    from .report import dumps, to_markdown
    out = a.output or str(Path(a.input).with_suffix(".step"))
    res = convert_mesh(mesh, tol=a.tol, cylinders=not a.no_cylinders,
                       spheres=not a.no_spheres, cones=not a.no_cones)
    brep.write_step(res.shape, out)
    r = res.report
    if a.report:
        p = Path(a.report)
        p.write_text(to_markdown(r) if p.suffix.lower() == ".md" else dumps(r), encoding="utf-8")
    if a.json:
        out_r = {**r, "scripts": scripts} if scripts else r
        print(dumps(out_r))
    else:
        d = r["deviation"]
        print(f"wrote {out}  [{r['method']}] faces={r['output']['faces']} "
              f"valid={r['output']['valid_solid']} hausdorff={d['hausdorff']:.4f} rms={d['rms']:.4f}")
    return 0


def _report(a) -> int:
    from .convert import convert_mesh
    from .report import dumps, to_markdown
    try:
        _check_tol(a)
        mesh = _check_mesh_input(a.input)
    except _CliError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    r = convert_mesh(mesh, tol=a.tol, cylinders=not a.no_cylinders,
                     spheres=not a.no_spheres, cones=not a.no_cones).report
    print(dumps(r) if a.json else to_markdown(r), end="")
    return 0


def _params(a) -> int:
    from .params import ParamError, format_parameters, list_parameters
    try:
        info = list_parameters(a.script)
    except ParamError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if a.json:
        print(json.dumps(info, indent=2))
    else:
        print(format_parameters(info), end="")
    return 0


def _parse_set(item: str) -> tuple[str, str]:
    if "=" not in item:
        raise ValueError(f"expected name=value, got {item!r}")
    name, raw = item.split("=", 1)
    name, raw = name.strip(), raw.strip()
    if not name.isidentifier():
        raise ValueError(f"not a parameter name: {name!r}")
    if not raw:
        raise ValueError(f"{name} needs a value")
    return name, raw


def _edit(a) -> int:
    from .params import GeometryError, ParamError, edit_script, format_report
    if a.in_place and a.output_script:
        print("pass only one of --in-place and --output-script", file=sys.stderr)
        return 2
    changes: dict[str, str] = {}
    try:
        for item in a.set or []:
            name, raw = _parse_set(item)
            if name in changes:
                print(f"{name} was passed more than once", file=sys.stderr)
                return 2
            changes[name] = raw
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if not changes:
        print("pass at least one --set name=value", file=sys.stderr)
        return 2
    try:
        info = edit_script(
            a.script, changes, output_path=a.output,
            in_place=a.in_place, output_script=a.output_script,
        )
    except (ParamError, GeometryError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if a.json:
        print(json.dumps(info, indent=2, default=str))
    else:
        print(format_report(info), end="")
    return 0


def _mcp(a) -> int:
    try:
        from .mcp_server import run
    except ImportError:
        print("MCP support needs: pip install 'mesh2cad[mcp]'", file=sys.stderr)
        return 1
    run()
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="mesh2cad", description="Convert STL/OBJ/PLY meshes to STEP B-rep CAD")
    ap.add_argument("--version", action="version", version=f"mesh2cad {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert", help="convert a mesh to STEP")
    c.add_argument("input")
    c.add_argument("-o", "--output")
    c.add_argument("--tol", type=float, default=None,
                   help="fit tolerance in model units (default: 0.1%% of bbox diagonal); set to scan noise level")
    c.add_argument("--report", help="write fidelity report (.json or .md)")
    c.add_argument("--json", action="store_true", help="print full report as JSON")
    c.add_argument("--cadquery", metavar="OUT.py",
                   help="write an editable parametric CadQuery script instead of STEP "
                        "(add -o to also write STEP); boxes, straight extrusions, "
                        "and a small boolean of those")
    c.add_argument("--openscad", metavar="OUT.scad",
                   help="write an editable parametric OpenSCAD script instead of STEP "
                        "(add -o to also write STEP); same parts as --cadquery")
    c.add_argument("--freecad", metavar="OUT.FCMacro",
                   help="write an editable parametric FreeCAD macro instead of STEP "
                        "(add -o to also write STEP); same parts as --cadquery")
    c.add_argument("--no-cylinders", action="store_true")
    c.add_argument("--no-spheres", action="store_true")
    c.add_argument("--no-cones", action="store_true")
    c.set_defaults(fn=_convert)
    r = sub.add_parser("report", help="analyze a mesh and print a fidelity report without writing STEP")
    r.add_argument("input")
    r.add_argument("--tol", type=float, default=None)
    r.add_argument("--json", action="store_true")
    r.add_argument("--no-cylinders", action="store_true")
    r.add_argument("--no-spheres", action="store_true")
    r.add_argument("--no-cones", action="store_true")
    r.set_defaults(fn=_report)
    p = sub.add_parser("params", help="list editable parameters in a script mesh2cad generated")
    p.add_argument("script", help="CadQuery .py, OpenSCAD .scad, or FreeCAD .FCMacro")
    p.add_argument("--json", action="store_true", help="print the parameters as JSON")
    p.set_defaults(fn=_params)
    e = sub.add_parser("edit", help="change parameters in a generated script and re-render it")
    e.add_argument("script", help="CadQuery .py, OpenSCAD .scad, or FreeCAD .FCMacro")
    e.add_argument("--set", action="append", required=True, metavar="NAME=VALUE",
                   help="absolute value, or a delta when it starts with + or - (repeatable)")
    e.add_argument("-o", "--output", help="write the re-rendered solid (.step or .stl)")
    e.add_argument("--in-place", action="store_true", help="rewrite this script")
    e.add_argument("--output-script", metavar="PATH", help="write the edited script to PATH")
    e.add_argument("--json", action="store_true", help="print the edit report as JSON")
    e.set_defaults(fn=_edit)
    mm = sub.add_parser("mcp", help="run the MCP server (stdio) for AI agents")
    mm.set_defaults(fn=_mcp)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
