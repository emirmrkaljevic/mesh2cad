"""MCP server: lets AI agents convert meshes to STEP and inspect fidelity.

Run with `mesh2cad mcp` (stdio transport).
"""
from __future__ import annotations

from pathlib import Path

try:  # mcp >= 2
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server

mcp = _Server("mesh2cad")


def _checked_input(input_path: str, tol: float | None = None, output_path: str | None = None, *,
                   script_output: bool = False, script_kind: str | None = None, step_output: bool = False):
    """Validate inputs and return (error, mesh) so the mesh is loaded once."""
    from .cli import (
        _check_mesh_input, _check_not_input, _check_output_path,
        _check_script_output_path, _check_step_output_path, _CliError,
    )
    from .convert import check_tol
    try:
        check_tol(tol)
        mesh = _check_mesh_input(input_path)
        if output_path is not None:
            _check_output_path(output_path)
            _check_not_input(output_path, input_path)
            if step_output:
                _check_step_output_path(output_path)
            if script_output:
                _check_script_output_path(output_path, script_kind)
    except (_CliError, ValueError) as exc:
        return str(exc), None
    return None, mesh


def _bad_input(input_path: str, tol: float | None = None, output_path: str | None = None, *,
               script_output: bool = False, script_kind: str | None = None, step_output: bool = False) -> str | None:
    """Plain message for a missing or damaged mesh, a bad tolerance, or an
    output path that cannot be written, so a tool returns an error instead of
    raising a traceback at the agent."""
    err, _mesh = _checked_input(
        input_path, tol, output_path, script_output=script_output,
        script_kind=script_kind, step_output=step_output,
    )
    return err


@mcp.tool()
def convert(input_path: str, output_path: str | None = None, tol: float | None = None,
            cylinders: bool = True, spheres: bool = True, cones: bool = True) -> dict:
    """Convert an STL/OBJ/PLY mesh into a STEP B-rep with fitted planes, cylinders, spheres, cones, and constant-radius fillets.

    Args:
        input_path: path to the mesh file.
        output_path: STEP path to write (default: input with .step suffix).
        tol: fit tolerance in model units (~ mesh noise); default 0.1% of bbox diagonal.
        cylinders: also fit cylinders (holes, bosses, plane-plane fillets).
        spheres: also fit spheres (domes, spherical bosses).
        cones: also fit cones (chamfers, countersinks, tapered bosses).
    Returns the fidelity report (method, faces, deviation, volume error) and output path.
    """
    from . import brep
    from .convert import convert_mesh
    out = output_path or str(Path(input_path).with_suffix(".step"))
    err, mesh = _checked_input(input_path, tol, out, step_output=True)
    if err:
        return {"error": err}
    try:
        res = convert_mesh(mesh, tol=tol, cylinders=cylinders, spheres=spheres, cones=cones)
        brep.write_step(res.shape, out)
        r = res.report
    except RuntimeError as exc:
        # a mesh that does not close into a solid is refused by the STEP writer
        if str(exc).startswith("STEP write"):
            return {"error": str(exc)}
        raise
    return {"output_path": out, **r}


@mcp.tool()
def analyze(input_path: str, tol: float | None = None, cylinders: bool = True,
            spheres: bool = True, cones: bool = True) -> dict:
    """Segment a mesh and report detected surfaces without writing STEP."""
    from .convert import convert_mesh
    err, mesh = _checked_input(input_path, tol)
    if err:
        return {"error": err}
    r = convert_mesh(mesh, tol=tol, cylinders=cylinders, spheres=spheres, cones=cones).report
    return {"regions": r["regions"], "area_fraction": r["area_fraction"],
            "method": r["method"], "input": r["input"]}


@mcp.tool()
def report(input_path: str, tol: float | None = None, cylinders: bool = True,
           spheres: bool = True, cones: bool = True) -> str:
    """Full Markdown fidelity report for converting this mesh."""
    from .convert import convert_mesh
    from .report import to_markdown
    err, mesh = _checked_input(input_path, tol)
    if err:
        return f"error: {err}"
    return to_markdown(convert_mesh(mesh, tol=tol, cylinders=cylinders,
                                    spheres=spheres, cones=cones).report)


@mcp.tool()
def to_cadquery(input_path: str, output_path: str | None = None, tol: float | None = None) -> dict:
    """Write an editable parametric CadQuery script (.py) for a simple part.

    Works for a box/plate base with rectangular pads, holes along X, Y, or Z
    (through, blind, counterbored, and countersunk when the axis is vertical),
    bosses along X, Y, or Z (straight, and drafted or chamfered when the axis
    is vertical), fillet_r on the four vertical corners, edge_fillet_r when
    every edge of the box shares one radius (a through-hole that clears those
    rounds is cut after the fillet, and a straight boss that clears them is
    fused after it), fillet_r on every vertical edge of an L-bracket including
    the inner corner (base_x, base_y, base_t, leg_x, leg_y), through-holes in
    the foot and the upright of that bracket (base_hole_N_d, leg_hole_N_d), a row,
    axis-aligned grid, or bolt circle of plain Z through-holes (hole_row_1_n,
    hole_row_1_pitch, hole_grid_1_nx, hole_grid_1_pitch_x, hole_circle_1_n,
    hole_circle_1_r), a straight obround slot along Z
    (slot_1_len, slot_1_w, slot_1_x, slot_1_y, slot_1_angle, and slot_1_depth when the slot is blind), a fillet at the base of a vertical
    boss (boss_N_fillet), a round on the free end of a straight or cone-frustum boss (boss_N_top_r), a
    round on a vertical hole rim (hole_N_rim_r, hole_N_bot_rim_r) and a
    blind-hole floor fillet (hole_N_floor_r), a straight extrusion of a 2D
    outline along X, Y, or Z (round bosses on the top face of a Z
    extrusion are boss_N_d, boss_N_h, boss_N_x, boss_N_y, and boss_N_top_d when
    the boss is a cone frustum; a boss on the bottom face adds
    boss_N_side = -1 along -Z, and a frustum there also has boss_N_top_d; a blind hole from the free end of a top or bottom boss keeps hole_N_d and adds hole_N_depth; a flat blind hole from the plate bottom that stops inside a top boss uses those same names, with hole_N_depth measured from the bottom face; a flat blind hole from the plate top that stops inside a bottom boss uses those same names, with hole_N_depth measured from the top face; a drill point on a blind Z hole adds hole_N_tip_angle (included angle, degrees) and hole_N_depth stays the cylindrical depth; a round boss on a flat side wall is boss_N_d, boss_N_h, boss_N_z, boss_N_dir,
    and boss_N_y or boss_N_x, and boss_N_top_d when that boss is a cone frustum; a coaxial round hole along that boss is boss_N_hole_d, and boss_N_hole_depth when the hole is blind from the end face; a vertical countersink
    on that Z extrusion is hole_N_csk_d and hole_N_csk_angle, and a counterbore
    is hole_N_cbore_d and hole_N_cbore_depth; vertical corners of that Z extrusion
    that share one radius are outline_fillet_r), and a small boolean of those extrusions
    (intersection, or one minus a cut along another axis) with round
    through-holes, counterbores, and a few planar clips.
    Each dimension is a named parameter (e.g. hole_1_d = 6.0, extrude_len): edit
    it and run the script with Python to regenerate the part. Returns the
    parameters and the measured deviation of the script's output from the mesh.
    Returns an "error" key when the part is outside that vocabulary.
    """
    from .parametric import Unsupported
    from .convert import cadquery_file
    out = output_path or str(Path(input_path).with_suffix(".py"))
    err, mesh = _checked_input(input_path, tol, out, script_output=True, script_kind="cadquery")
    if err:
        return {"error": err}
    try:
        return cadquery_file(input_path, out, tol=tol, mesh=mesh)
    except Unsupported as e:
        return {"error": str(e)}


@mcp.tool()
def to_openscad(input_path: str, output_path: str | None = None, tol: float | None = None) -> dict:
    """Write an editable parametric OpenSCAD script (.scad) for a simple part.

    Same parts as to_cadquery: a box/plate base with rectangular pads, holes and
    bosses along X, Y, or Z (countersink, draft, and chamfer only when the axis
    is vertical), one radius on the four vertical corners, edge_fillet_r when
    every edge of the box shares one radius (a through-hole that clears those
    rounds is cut after the fillet, and a straight boss that clears them is
    fused after it), fillet_r on every vertical edge of an L-bracket including
    the inner corner (leg_x, leg_y), through-holes in the foot and the upright
    of that bracket (base_hole_N_d, leg_hole_N_d), a row, axis-aligned grid, or
    bolt circle of plain Z through-holes (hole_row_1_n, hole_row_1_pitch,
    hole_grid_1_nx, hole_circle_1_n, hole_circle_1_r), a straight
    obround slot along Z (slot_1_len, slot_1_w, slot_1_angle, and slot_1_depth when the slot is blind), a quarter-torus
    fillet on a vertical boss or hole (boss_N_fillet, boss_N_top_r, hole_N_rim_r,
    hole_N_floor_r), a straight extrusion of a 2D outline (round bosses on the top face of a Z extrusion are boss_N_d, boss_N_h, boss_N_x, boss_N_y, and boss_N_top_d when the boss is a cone frustum; a boss on the bottom face adds boss_N_side = -1 along -Z, and a frustum there also has boss_N_top_d; a blind hole from the free end of a top or bottom boss keeps hole_N_d and adds hole_N_depth; a flat blind hole from the plate bottom that stops inside a top boss uses those same names, with hole_N_depth measured from the bottom face; a flat blind hole from the plate top that stops inside a bottom boss uses those same names, with hole_N_depth measured from the top face; a drill point on a blind Z hole adds hole_N_tip_angle (included angle, degrees) and hole_N_depth stays the cylindrical depth; a round boss on a flat side wall is boss_N_d, boss_N_h, boss_N_z, boss_N_dir (1 along +X, -1 along -X, 2 along +Y, -2 along -Y), and boss_N_y or boss_N_x, and boss_N_top_d when that boss is a cone frustum; a coaxial round hole along that boss is boss_N_hole_d, and boss_N_hole_depth when the hole is blind from the end face; a vertical countersink on that Z extrusion is hole_N_csk_d and hole_N_csk_angle; vertical corners of that Z extrusion that share one radius are outline_fillet_r), and a small boolean
    of those extrusions. Parameter names match the CadQuery script
    (hole_1_d, hole_row_1_n, hole_circle_1_r, slot_1_len, boss_1_h, fillet_r, edge_fillet_r, leg_x, base_hole_1_d, boss_1_fillet, boss_1_top_r, extrude_len, ...). Edit one and
    render in OpenSCAD. Returns the parameters, whether the openscad CLI
    verified the script against the mesh, and the measured deviation when it
    did. Without the openscad program the script is still written and verified
    is false. Returns an "error" key when the part is outside that vocabulary.
    """
    from .convert import openscad_file
    from .parametric import Unsupported
    out = output_path or str(Path(input_path).with_suffix(".scad"))
    err, mesh = _checked_input(input_path, tol, out, script_output=True, script_kind="openscad")
    if err:
        return {"error": err}
    try:
        return openscad_file(input_path, out, tol=tol, mesh=mesh)
    except Unsupported as e:
        return {"error": str(e)}


@mcp.tool()
def to_freecad(input_path: str, output_path: str | None = None, tol: float | None = None) -> dict:
    """Write an editable parametric FreeCAD macro (.FCMacro) for a simple part.

    Same parts as to_cadquery: a box/plate base with rectangular pads, holes and
    bosses along X, Y, or Z (countersink, draft, and chamfer only when the axis
    is vertical), one radius on the four vertical corners, edge_fillet_r when
    every edge of the box shares one radius (a through-hole that clears those
    rounds is cut after the fillet, and a straight boss that clears them is
    fused after it), fillet_r on every vertical edge of an L-bracket including
    the inner corner (leg_x, leg_y), through-holes in the foot and the upright
    of that bracket (base_hole_N_d, leg_hole_N_d), a row, axis-aligned grid, or
    bolt circle of plain Z through-holes (hole_row_1_n, hole_row_1_pitch,
    hole_grid_1_nx, hole_circle_1_n, hole_circle_1_r), a straight
    obround slot along Z (slot_1_len, slot_1_w, slot_1_angle, and slot_1_depth when the slot is blind), a quarter-torus
    fillet on a vertical boss or hole (boss_N_fillet, boss_N_top_r, hole_N_rim_r,
    hole_N_floor_r), a straight extrusion of a 2D outline (round bosses on the top face of a Z extrusion are boss_N_d, boss_N_h, boss_N_x, boss_N_y, and boss_N_top_d when the boss is a cone frustum; a boss on the bottom face adds boss_N_side = -1 along -Z, and a frustum there also has boss_N_top_d; a blind hole from the free end of a top or bottom boss keeps hole_N_d and adds hole_N_depth; a flat blind hole from the plate bottom that stops inside a top boss uses those same names, with hole_N_depth measured from the bottom face; a flat blind hole from the plate top that stops inside a bottom boss uses those same names, with hole_N_depth measured from the top face; a drill point on a blind Z hole adds hole_N_tip_angle (included angle, degrees) and hole_N_depth stays the cylindrical depth; a round boss on a flat side wall is boss_N_d, boss_N_h, boss_N_z, boss_N_dir (1 along +X, -1 along -X, 2 along +Y, -2 along -Y), and boss_N_y or boss_N_x, and boss_N_top_d when that boss is a cone frustum; a coaxial round hole along that boss is boss_N_hole_d, and boss_N_hole_depth when the hole is blind from the end face; a vertical countersink on that Z extrusion is hole_N_csk_d and hole_N_csk_angle; vertical corners of that Z extrusion that share one radius are outline_fillet_r), and a small boolean
    of those extrusions. Parameter names match the CadQuery script
    (hole_1_d, hole_row_1_n, hole_circle_1_r, slot_1_len, boss_1_h, fillet_r, edge_fillet_r, leg_x, base_hole_1_d, boss_1_fillet, boss_1_top_r, extrude_len, ...). Edit one and run the
    macro in FreeCAD, or with freecadcmd. Returns the parameters, whether
    freecadcmd verified the macro against the mesh, and the measured deviation
    when it did. Without freecadcmd the same deviation and volume check is
    run with CadQuery, or with OpenSCAD when CadQuery is not installed. The
    macro is written only when that check passes, and verified is false
    because FreeCAD did not measure it. Returns an "error" key when the part
    is outside that vocabulary or the check refuses.
    """
    from .convert import freecad_file
    from .parametric import Unsupported
    out = output_path or str(Path(input_path).with_suffix(".FCMacro"))
    err, mesh = _checked_input(input_path, tol, out, script_output=True, script_kind="freecad")
    if err:
        return {"error": err}
    try:
        return freecad_file(input_path, out, tol=tol, mesh=mesh)
    except Unsupported as e:
        return {"error": str(e)}


@mcp.tool()
def list_params(script_path: str) -> dict:
    """List the editable parameters of a CadQuery, OpenSCAD, or FreeCAD script mesh2cad generated.

    Args:
        script_path: path to a .py, .scad, or .FCMacro file written by mesh2cad.
    Returns name, value, kind, and unit for each parameter. Outline and cutout
    point lists are included and are not single numbers. Returns an "error" key
    when the file is not a script mesh2cad generated.
    """
    from .params import ParamError, list_parameters
    try:
        return list_parameters(script_path)
    except ParamError as exc:
        out = {"error": str(exc)}
        if exc.valid:
            out["valid_parameters"] = exc.valid
        return out


@mcp.tool()
def edit_params(script_path: str, changes: dict, output_path: str | None = None) -> dict:
    """Change named parameters in a script mesh2cad generated and re-render the solid.

    Args:
        script_path: path to a .py, .scad, or .FCMacro file written by mesh2cad.
        changes: mapping of parameter name to a new number, or to a string that
            starts with + or - to add that delta (for example {"hole_1_d": 8, "base_x": "+2"}).
        output_path: STEP or STL to write. CadQuery and FreeCAD accept .step or .stl.
            OpenSCAD accepts .stl. When omitted, a .step (or .stl for OpenSCAD) is
            written next to the script if that backend is available.
    The script is updated in place. Every byte outside the replaced numbers stays
    the same. Unknown names are refused with the valid list. An edit that does
    not produce one valid solid, or a hole larger than the wall it sits in, is
    refused and nothing is written. Returns old and new values, the rendered
    path, validity, volume and bounding-box delta, and warnings. Returns an
    "error" key when the edit is refused or the backend needed for output_path
    is not available.
    """
    from .params import GeometryError, ParamError, edit_script
    try:
        return edit_script(script_path, changes, output_path=output_path,
                           in_place=True, default_render=output_path is None)
    except (ParamError, GeometryError) as exc:
        out = {"error": str(exc)}
        if exc.valid:
            out["valid_parameters"] = exc.valid
        return out


def run() -> None:
    mcp.run()
