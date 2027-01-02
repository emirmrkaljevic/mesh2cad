"""Emit an editable, parametric CadQuery script from a fitted model.

The vocabulary and the parameter list live in :mod:`mesh2cad.parametric`.
Every dimension is a named parameter at the top of the script
(``hole_1_d = 6.0``). Holes and bosses whose axis is X or Y are cylinders
along that axis; +Z features stay on the XY workplane. The four vertical
corners of a rectangular base, when they share one radius, become
``edges("|Z").fillet(fillet_r)``. A box with all twelve edges filleted at one
radius becomes ``edges().fillet(edge_fillet_r)``. A through-hole that clears
those rounds is cut after the fillet. A straight boss that clears them is
fused after the fillet. An L-bracket whose vertical edges, including the
inner corner, share one radius is a polyline extruded and then
``edges("|Z").fillet(fillet_r)``, with ``leg_x`` and ``leg_y`` for the two
thicknesses. A through-hole in the foot or the upright of that L is cut
after the fillet (``base_hole_N_d`` / ``leg_hole_N_d`` and its position).
Three or more plain Z through-holes on one pitch are ``hole_row_N_*`` (or
``base_hole_row_N_*`` / ``leg_hole_row_N_*``). An axis-aligned rectangle of
them is ``hole_grid_N_*``. Equally spaced holes on one circle are
``hole_circle_N_*`` (``hole_circle_N_r`` is the pitch-circle radius). Holes
that do not fit stay ``hole_N_*``. A straight
obround slot along Z is ``slot_N_len``, ``slot_N_w``, ``slot_N_x``,
``slot_N_y``, and ``slot_N_angle``. A blind slot adds ``slot_N_depth``.
A quarter-torus fillet on a vertical boss
or hole becomes ``boss_N_fillet``, ``boss_N_top_r`` (the round on the free end
of a straight cylinder boss), ``hole_N_rim_r``, ``hole_N_bot_rim_r``, or
``hole_N_floor_r``, applied with ``Solid.fillet`` on that circular edge. A
free-end round on a cone frustum stays refused. A
straight extrusion of a 2D outline is a
``polyline`` extruded by ``extrude_len``. A drafted Z extrusion passes
``taper=extrude_draft`` when the outline is convex, and a ruled loft of the
outline and its offset otherwise. Vertical corners of a Z extrusion
that share one radius are ``edges("|Z").fillet(outline_fillet_r)`` on that
sharp outline. When the same extrusion is drafted, ``outline_fillet_r`` is
the radius at the bottom and the solid is a ruled loft of the rounded
bottom onto the rounded top. A convex corner at the top has radius
``outline_fillet_r - extrude_len * tan(extrude_draft)`` and a concave corner
has ``outline_fillet_r + extrude_len * tan(extrude_draft)``. A straight round boss on the top
face of a Z extrusion is fused after that (``boss_N_d``, ``boss_N_h``,
``boss_N_x``, ``boss_N_y``). The same boss on the bottom face points along
-Z and adds ``boss_N_side`` (-1; 1 moves it to the top face). A flat blind
hole from the plate top that stops inside that bottom boss keeps
``hole_N_d`` and ``hole_N_depth``, measured from the top face to the floor.
A round boss on a flat side wall adds ``boss_N_z``, the in-wall coordinate,
and ``boss_N_dir``. A cone frustum there adds ``boss_N_top_d``, the free-end
diameter. A round hole coaxial with that boss is ``boss_N_hole_d``,
and ``boss_N_hole_depth`` when the hole is blind from the end face. A cone frustum
on either face adds ``boss_N_top_d``. A part that is a few of those
extrusions (their intersection, a union of partial-depth extrusions, or one
minus cuts along the other axes, plus a counterbored hole or a planar clip)
is a short boolean of the same pieces. Anything outside that vocabulary
raises :class:`Unsupported`; the generated script is checked against the input
mesh before it is returned.
"""
from __future__ import annotations

import numpy as np
import trimesh

from .extrude import (SIDE_FAR_PY, SIDE_WALL_PY, boss_base_z, boss_frustum_ends,
                      outline_is_convex, profile_cbore_cutter, profile_csk_exprs,
                      profile_has_side_boss, profile_has_side_through_hole,
                      profile_hole_cutter, profile_parameters, profile_point_lists,
                      profile_tip_exprs, side_boss_hole_cut, side_boss_solid)
from .parametric import (Unsupported, axis_point_expr, boss_span, bracket_parameters,
                         bracket_profile_exprs, cadquery_axis_dir, cbore_cut_span,
                         chamfer_is_square, deviation_problem, extract, hole_cut_span,
                         iter_bracket_holes, named_parameters, recognize)
from .patterns import iter_box_patterns, iter_bracket_patterns, pattern_attempts, python_pattern_cuts, box_python_pattern_cuts
from .slots import cadquery_slot_cut

__all__ = ["Unsupported", "check", "extract", "render", "run_script", "to_cadquery"]

_CIRCLE_EDGES = '''
def _circle_edges(shape, x, y, z, radius):
    """Circular edges of ``shape`` whose centre and radius match."""
    found = []
    for edge in shape.Edges():
        if edge.geomType() != "CIRCLE":
            continue
        center = edge.arcCenter()
        if (abs(center.x - x) < 1e-4 and abs(center.y - y) < 1e-4
                and abs(center.z - z) < 1e-4 and abs(edge.radius() - radius) < 1e-3):
            found.append(edge)
    if not found:
        raise RuntimeError("fillet edge not found")
    return found
'''.strip("\n")


def _needs_circle_edges(feats: dict) -> bool:
    if any("fillet" in b or "top_r" in b for b in feats.get("bosses", ())):
        return True
    return any("rim_r" in h or "rim_lo" in h or "floor_r" in h for h in feats.get("holes", ()))


def _cq_fillet(point: str, radius: str, fillet: str) -> str:
    return (f"result = result.newObject([result.val().fillet({fillet}, "
            f"_circle_edges(result.val(), {point}, {radius}))])")


def _fmt_points_py(pts) -> str:
    rows = ["["]
    for x, y in pts:
        rows.append(f"    ({x!r}, {y!r}),")
    rows.append("]")
    return "\n".join(rows)


def _profile_workplane(axis: str) -> str:
    """Workplane whose +x/+y are the outline axes and whose normal is the extrusion."""
    if axis == "Z":
        return 'cq.Workplane("XY", origin=(0, 0, extrude_0))'
    if axis == "Y":
        # normal -Y, origin at the far end, so extrude(extrude_len) runs back to extrude_0.
        # local +x is world X and local +y is world Z, which is the (x, z) outline.
        return ("cq.Workplane(cq.Plane(origin=cq.Vector(0, extrude_0 + extrude_len, 0),"
                " xDir=cq.Vector(1, 0, 0), normal=cq.Vector(0, -1, 0)))")
    return ("cq.Workplane(cq.Plane(origin=cq.Vector(extrude_0, 0, 0),"
            " xDir=cq.Vector(0, 1, 0), normal=cq.Vector(1, 0, 0)))")


_OFFSET_FN = '''
def _offset_outline(pts, dist):
    """Inset a closed outline. Positive dist moves every edge inward."""
    pts = [(float(p[0]), float(p[1])) for p in pts]
    area = 0.0
    for i, (x, y) in enumerate(pts):
        x2, y2 = pts[(i + 1) % len(pts)]
        area += x * y2 - x2 * y
    if area < 0.0:
        pts = list(reversed(pts))
    out = []
    n = len(pts)
    for i in range(n):
        ax, ay = pts[(i - 1) % n]
        bx, by = pts[i]
        cx, cy = pts[(i + 1) % n]
        d1x, d1y = bx - ax, by - ay
        d2x, d2y = cx - bx, cy - by
        n1 = math.hypot(d1x, d1y)
        n2 = math.hypot(d2x, d2y)
        p1x = bx + dist * (-d1y / n1)
        p1y = by + dist * (d1x / n1)
        p2x = bx + dist * (-d2y / n2)
        p2y = by + dist * (d2x / n2)
        det = d1x * d2y - d1y * d2x
        t = ((p2x - p1x) * d2y - (p2y - p1y) * d2x) / det
        out.append((p1x + t * d1x, p1y + t * d1y))
    return out
'''.strip("\n")


_DRAFT_FILLET_FN = '''
def _offset_outline(pts, dist):
    """Inset a closed outline. Positive dist moves every edge inward."""
    pts = [(float(p[0]), float(p[1])) for p in pts]
    area = 0.0
    for i, (x, y) in enumerate(pts):
        x2, y2 = pts[(i + 1) % len(pts)]
        area += x * y2 - x2 * y
    if area < 0.0:
        pts = list(reversed(pts))
    out = []
    n = len(pts)
    for i in range(n):
        ax, ay = pts[(i - 1) % n]
        bx, by = pts[i]
        cx, cy = pts[(i + 1) % n]
        d1x, d1y = bx - ax, by - ay
        d2x, d2y = cx - bx, cy - by
        n1 = math.hypot(d1x, d1y)
        n2 = math.hypot(d2x, d2y)
        p1x = bx + dist * (-d1y / n1)
        p1y = by + dist * (d1x / n1)
        p2x = bx + dist * (-d2y / n2)
        p2y = by + dist * (d2x / n2)
        det = d1x * d2y - d1y * d2x
        t = ((p2x - p1x) * d2y - (p2y - p1y) * d2x) / det
        out.append((p1x + t * d1x, p1y + t * d1y))
    return out


def _corner_frame(prev, corner, nxt, radius):
    """Tangent points, centre, and signed turn of one filleted corner."""
    din = (corner[0] - prev[0], corner[1] - prev[1])
    dout = (nxt[0] - corner[0], nxt[1] - corner[1])
    lin = math.hypot(din[0], din[1])
    lout = math.hypot(dout[0], dout[1])
    din = (din[0] / lin, din[1] / lin)
    dout = (dout[0] / lout, dout[1] / lout)
    cross = din[0] * dout[1] - din[1] * dout[0]
    dot = max(-1.0, min(1.0, din[0] * dout[0] + din[1] * dout[1]))
    theta = math.atan2(cross, dot)
    half = abs(theta) / 2.0
    bis = (-din[1] - dout[1], din[0] + dout[0])
    bl = math.hypot(bis[0], bis[1])
    sign = 1.0 if theta > 0.0 else -1.0
    ux, uy = sign * bis[0] / bl, sign * bis[1] / bl
    centre = radius / math.sin(half)
    tang = radius / math.tan(half)
    t0 = (corner[0] - din[0] * tang, corner[1] - din[1] * tang)
    t1 = (corner[0] + dout[0] * tang, corner[1] + dout[1] * tang)
    return t0, t1, (corner[0] + centre * ux, corner[1] + centre * uy), theta


def _end_radii(pts, radius, dist):
    """Convex corners shrink by dist. Concave corners grow by dist."""
    radii = []
    n = len(pts)
    for i in range(n):
        _t0, _t1, _center, theta = _corner_frame(pts[i - 1], pts[i], pts[(i + 1) % n], radius)
        radii.append(radius - dist if theta > 0.0 else radius + dist)
    return radii


def _fillet_wire(pts, radii, z):
    """Closed wire. Each corner is an arc of radii[i]."""
    pts = [(float(p[0]), float(p[1])) for p in pts]
    radii = [float(r) for r in radii]
    area = 0.0
    for i, (x, y) in enumerate(pts):
        x2, y2 = pts[(i + 1) % len(pts)]
        area += x * y2 - x2 * y
    if area < 0.0:
        pts = list(reversed(pts))
        radii = list(reversed(radii))
    n = len(pts)
    frames = [_corner_frame(pts[i - 1], pts[i], pts[(i + 1) % n], radii[i]) for i in range(n)]
    edges = []
    for i in range(n):
        t0, t1, center, theta = frames[i]
        prev_t1 = frames[i - 1][1]
        if math.hypot(prev_t1[0] - t0[0], prev_t1[1] - t0[1]) > 1e-6:
            edges.append(cq.Edge.makeLine(
                cq.Vector(prev_t1[0], prev_t1[1], z), cq.Vector(t0[0], t0[1], z)))
        a0 = math.atan2(t0[1] - center[1], t0[0] - center[0])
        mid_a = a0 + theta / 2.0
        mid = (center[0] + radii[i] * math.cos(mid_a), center[1] + radii[i] * math.sin(mid_a))
        edges.append(cq.Edge.makeThreePointArc(
            cq.Vector(t0[0], t0[1], z), cq.Vector(mid[0], mid[1], z), cq.Vector(t1[0], t1[1], z)))
    return cq.Wire.assembleEdges(edges)


def _drafted_fillet(pts, radius, z0, height, angle):
    """Loft the rounded bottom outline to the rounded top.

    ``radius`` is the corner radius at the bottom. The top outline is the
    bottom outline offset inward by ``height * tan(angle)``. A convex corner
    at the top has radius ``radius - dist`` and a concave corner has
    ``radius + dist``.
    """
    dist = height * math.tan(math.radians(angle))
    top = _offset_outline(pts, dist)
    bottom = _fillet_wire(pts, [radius] * len(pts), z0)
    upper = _fillet_wire(top, _end_radii(top, radius, dist), z0 + height)
    return cq.Solid.makeLoft([bottom, upper], ruled=True)
'''.strip("\n")


def _draft_fillet_body() -> list[str]:
    """Ruled loft of the rounded bottom onto the rounded top."""
    return [
        _DRAFT_FILLET_FN,
        "result = cq.Workplane(obj=_drafted_fillet("
        "outline, outline_fillet_r, extrude_0, extrude_len, extrude_draft))",
    ]


def _draft_body(pr, wp: str) -> list[str]:
    """CadQuery lines for one drafted Z extrusion. The bottom outline is unchanged."""
    if float(pr["draft"]) > 0.0 and outline_is_convex(pr["outline"]):
        return [f"result = ({wp}",
                "          .polyline(outline).close().extrude(extrude_len, taper=extrude_draft))"]
    return [
        _OFFSET_FN,
        "result = cq.Workplane(obj=cq.Solid.makeLoft([",
        "    cq.Workplane(\"XY\", origin=(0, 0, extrude_0)).polyline(outline).close().wires().val(),",
        "    cq.Workplane(\"XY\", origin=(0, 0, extrude_0 + extrude_len)).polyline(",
        "        _offset_outline(outline, extrude_len * math.tan(math.radians(extrude_draft)))",
        "    ).close().wires().val(),",
        "], ruled=True))",
    ]


def _render_profile(feats: dict, tol: float, source: str | None) -> str:
    pr = feats["profile"]
    numbers = profile_parameters(feats, tol)
    lists = profile_point_lists(feats)
    names = [n for n, _, _ in numbers] + [n for n, _, _ in lists]
    width = max(len(n) for n in names)
    wp = _profile_workplane(pr["axis"])
    drafted = pr.get("draft") is not None and pr["axis"] == "Z"
    if drafted and pr.get("fillet_r"):
        # The corner edges of a drafted solid are not parallel to Z, and a
        # constant-radius fillet of those edges is not the cone the draft sweeps.
        body = _draft_fillet_body()
    elif drafted:
        body = _draft_body(pr, wp)
    else:
        body = [f"result = ({wp}",
                "          .polyline(outline).close().extrude(extrude_len))"]
    if pr.get("fillet_r") and not drafted:
        # The sharp outline is filleted before cutouts, so a polygonal opening
        # keeps square corners and only the outline's vertical edges round.
        body.append('result = result.edges("|Z").fillet(outline_fillet_r)')
    if profile_has_side_boss(feats):
        body.append(SIDE_WALL_PY)
    if profile_has_side_through_hole(feats):
        body.append(SIDE_FAR_PY)
    for i, _loop in enumerate(pr["cutouts"], 1):
        body.append(f"result = result.cut({wp}")
        body.append(f"                     .polyline(cutout_{i}).close().extrude(extrude_len))")
    for i, boss in enumerate(feats.get("bosses") or [], 1):
        n = f"boss_{i}"
        if boss.get("axis", "Z") != "Z":
            body.extend(side_boss_solid(n, boss, "cadquery"))
            cut = side_boss_hole_cut(n, boss, "cadquery")
            if cut:
                body.extend(cut)
            continue
        if boss.get("from", 1) < 0:
            z = boss_base_z(n, boss, "cadquery")
            if "top_d" in boss:
                low, high = boss_frustum_ends(n, "cadquery")
                body.append(
                    f"result = result.union(cq.Workplane().add(cq.Solid.makeCone("
                    f"{low} / 2, {high} / 2, {n}_h, "
                    f"cq.Vector({n}_x, {n}_y, {z}), cq.Vector(0, 0, 1))))"
                )
            else:
                body.append(
                    f"result = result.union(cq.Workplane(\"XY\", origin=({n}_x, {n}_y, {z}))"
                    f".circle({n}_d / 2).extrude({n}_h))"
                )
            continue
        if "top_d" in boss:
            body.append(
                f"result = result.union(cq.Workplane().add(cq.Solid.makeCone("
                f"{n}_d / 2, {n}_top_d / 2, {n}_h, "
                f"cq.Vector({n}_x, {n}_y, extrude_0 + extrude_len), cq.Vector(0, 0, 1))))"
            )
        else:
            body.append(
                f"result = result.union(cq.Workplane(\"XY\", origin=({n}_x, {n}_y, extrude_0 + extrude_len))"
                f".circle({n}_d / 2).extrude({n}_h))"
            )
    for i, hole in enumerate(feats["holes"], 1):
        n = f"hole_{i}"
        start, length = profile_hole_cutter(hole, n, "cadquery")
        body.append(f"result = result.cut(cq.Workplane().add(cq.Solid.makeCylinder("
                    f"{n}_d / 2, {length}, cq.Vector({axis_point_expr(hole['axis'], n, start)}), "
                    f"cq.Vector({cadquery_axis_dir(hole['axis'])}))))")
        tip = profile_tip_exprs(hole, n, "cadquery")
        if tip is not None:
            height, tstart, tlen, r1, r2 = tip
            body.append(f"{n}_tip_h = {height}")
            body.append(f"result = result.cut(cq.Workplane().add(cq.Solid.makeCone("
                        f"{r1}, {r2}, {tlen}, cq.Vector({axis_point_expr(hole['axis'], n, tstart)}), "
                        f"cq.Vector({cadquery_axis_dir(hole['axis'])}))))")
        if "cbore_d" in hole:
            c0, clen = profile_cbore_cutter(hole, n, "cadquery")
            body.append(f"result = result.cut(cq.Workplane().add(cq.Solid.makeCylinder("
                        f"{n}_cbore_d / 2, {clen}, cq.Vector({axis_point_expr(hole['axis'], n, c0)}), "
                        f"cq.Vector({cadquery_axis_dir(hole['axis'])}))))")
        csk = profile_csk_exprs(hole, n, "cadquery")
        if csk is not None:
            height, start, length, r1, r2 = csk
            body.append(f"{n}_csk_h = {height}")
            body.append(f"result = result.cut(cq.Workplane().add(cq.Solid.makeCone("
                        f"{r1}, {r2}, {length}, cq.Vector({axis_point_expr(hole['axis'], n, start)}), "
                        f"cq.Vector({cadquery_axis_dir(hole['axis'])}))))")
    head = ['"""Parametric CadQuery model generated by mesh2cad.',
            "",
            f"Source: {source}" if source else "Edit the parameters below and re-run.",
            "Units are the mesh units (usually mm). Run: python this_file.py",
            '"""',
            "import math", "", "import cadquery as cq", "", "# --- parameters ---"]
    params = [f"{n.ljust(width)} = {v!r}" + (f"  # {note}" if note else "") for n, v, note in numbers]
    for name, pts, note in lists:
        if note:
            params.append(f"# {note}")
        params.append(f"{name} = {_fmt_points_py(pts)}")
    tail = ["", "if __name__ == \"__main__\":",
            "    from pathlib import Path",
            "    cq.exporters.export(result, str(Path(__file__).with_suffix(\".step\")))",
            "    print(\"wrote\", Path(__file__).with_suffix(\".step\"))", ""]
    return "\n".join(head + params + ["", "# --- model ---"] + body + tail)


def _render_bracket(feats: dict, tol: float, source: str | None) -> str:
    b = feats["bracket"]
    pts = bracket_profile_exprs(int(b["sx"]), int(b["sy"]))
    # two lines keeps the sharp outline readable next to the parameters
    row_a = ", ".join(f"({x}, {y})" for x, y in pts[:3])
    row_b = ", ".join(f"({x}, {y})" for x, y in pts[3:])
    P = bracket_parameters(feats, tol)
    w = max(len(n) for n, _, _ in P)
    head = ['"""Parametric CadQuery model generated by mesh2cad.',
            "",
            f"Source: {source}" if source else "Edit the parameters below and re-run.",
            "Units are the mesh units (usually mm). Run: python this_file.py",
            '"""',
            "import math", "", "import cadquery as cq", "", "# --- parameters ---"]
    params = [f"{n.ljust(w)} = {v!r}" + (f"  # {note}" if note else "") for n, v, note in P]
    body = [
        "result = (cq.Workplane(\"XY\", origin=(base_x0, base_y0, base_z0))",
        f"          .polyline([{row_a},",
        f"                     {row_b}])",
        "          .close().extrude(base_t)",
        "          .edges(\"|Z\").fillet(fillet_r))",
    ]
    for prefix, kind in iter_bracket_patterns(feats):
        body.extend(python_pattern_cuts(prefix, kind, "cadquery"))
    for name, _hole in iter_bracket_holes(feats):
        body.append(
            f"result = result.cut(cq.Workplane(\"XY\", origin=({name}_x, {name}_y, base_z0 - 1))"
            f".circle({name}_d / 2).extrude(base_t + 2))"
        )
    tail = ["", "if __name__ == \"__main__\":",
            "    from pathlib import Path",
            "    cq.exporters.export(result, str(Path(__file__).with_suffix(\".step\")))",
            "    print(\"wrote\", Path(__file__).with_suffix(\".step\"))", ""]
    return "\n".join(head + params + ["", "# --- model ---"] + body + tail)


def render(feats: dict, tol: float = 0.01, source: str | None = None) -> str:
    """Turn a feature dict into a CadQuery script with named parameters."""
    if "bracket" in feats:
        return _render_bracket(feats, tol, source)
    if "csg" in feats:
        from .csg import render_cadquery
        return render_cadquery(feats, tol, source)
    if "profile" in feats:
        return _render_profile(feats, tol, source)
    P = named_parameters(feats, tol)
    if "edge_fillet_r" in feats:
        # every edge of the box, including the horizontal ones, at one radius
        body = ["result = (cq.Workplane(\"XY\", origin=(base_cx, base_cy, base_z0))",
                "          .rect(base_x, base_y).extrude(base_t)",
                "          .edges().fillet(edge_fillet_r))"]
    else:
        body = ["result = (cq.Workplane(\"XY\", origin=(base_cx, base_cy, base_z0))",
                "          .rect(base_x, base_y).extrude(base_t))"]
        if "fillet_r" in feats:
            body.append("result = result.edges(\"|Z\").fillet(fillet_r)")
    body.append("top = base_z0 + base_t")
    for i, d in enumerate(feats["pads"], 1):
        n = f"pad_{i}"
        body.append(f"result = result.union(cq.Workplane(\"XY\", origin=({n}_x, {n}_y, top))"
                    f".rect({n}_w, {n}_l).extrude({n}_h))")
    for i, d in enumerate(feats["bosses"], 1):
        n = f"boss_{i}"
        if d.get("axis", "Z") != "Z":
            start, length = boss_span(n, d)
            body.append(f"result = result.union(cq.Workplane().add(cq.Solid.makeCylinder("
                        f"{n}_d / 2, {length}, cq.Vector({axis_point_expr(d['axis'], n, start)}), "
                        f"cq.Vector({cadquery_axis_dir(d['axis'])}))))")
            continue
        if "top_d" in d:
            body.append(f"result = result.union(cq.Workplane().add(cq.Solid.makeCone("
                        f"{n}_d / 2, {n}_top_d / 2, {n}_h, "
                        f"cq.Vector({n}_x, {n}_y, top), cq.Vector(0, 0, 1))))")
        elif "draft_deg" in d:
            body.append(f"result = result.union(cq.Workplane(\"XY\", origin=({n}_x, {n}_y, top))"
                        f".circle({n}_d / 2).extrude({n}_h, taper={n}_draft_deg))")
        elif "chamfer" in d:
            if chamfer_is_square(d, tol):
                cw = ch = f"{n}_chamfer"
            else:
                ch, cw = f"{n}_chamfer_h", f"{n}_chamfer_w"
            body += [f"result = result.union(cq.Workplane(\"XY\", origin=({n}_x, {n}_y, top))"
                     f".circle({n}_d / 2).extrude({n}_h - {ch}))",
                     f"result = result.union(cq.Workplane().add(cq.Solid.makeCone({n}_d / 2, "
                     f"{n}_d / 2 - {cw}, {ch}, cq.Vector({n}_x, {n}_y, top + {n}_h - {ch}))))"]
        else:
            body.append(f"result = result.union(cq.Workplane(\"XY\", origin=({n}_x, {n}_y, top))"
                        f".circle({n}_d / 2).extrude({n}_h))")
            if "fillet" in d:
                body.append(_cq_fillet(f"{n}_x, {n}_y, top", f"{n}_d / 2", f"{n}_fillet"))
            if "top_r" in d:
                body.append(_cq_fillet(
                    f"{n}_x, {n}_y, top + {n}_h", f"{n}_d / 2", f"{n}_top_r"))
    for prefix, kind in iter_box_patterns(feats):
        body.extend(box_python_pattern_cuts(feats, prefix, kind, "cadquery"))
    for i, d in enumerate(feats["holes"], 1):
        n = f"hole_{i}"
        if d.get("axis", "Z") != "Z":
            start, length = hole_cut_span(n, d)
            body.append(f"result = result.cut(cq.Workplane().add(cq.Solid.makeCylinder("
                        f"{n}_d / 2, {length}, cq.Vector({axis_point_expr(d['axis'], n, start)}), "
                        f"cq.Vector({cadquery_axis_dir(d['axis'])}))))")
            if "cbore_d" in d:
                c0, clen = cbore_cut_span(n, d)
                body.append(f"result = result.cut(cq.Workplane().add(cq.Solid.makeCylinder("
                            f"{n}_cbore_d / 2, {clen}, cq.Vector({axis_point_expr(d['axis'], n, c0)}), "
                            f"cq.Vector({cadquery_axis_dir(d['axis'])}))))")
            continue
        if "depth" in d:
            start = f"top - {n}_depth"
            if d.get("from_pad"):
                start = f"top + pad_{d['from_pad']}_h - {n}_depth"
            elif d.get("from", 1) < 0:
                start = "base_z0 - 1"
            body.append(f"result = result.cut(cq.Workplane(\"XY\", origin=({n}_x, {n}_y, {start}))"
                        f".circle({n}_d / 2).extrude({n}_depth + 1))")
        else:
            span = "base_t + 2"
            if d.get("through_boss"):
                span = f"base_t + boss_{d['through_boss']}_h + 2"
            elif d.get("through_pad"):
                span = f"base_t + pad_{d['through_pad']}_h + 2"
            body.append(f"result = result.cut(cq.Workplane(\"XY\", origin=({n}_x, {n}_y, base_z0 - 1))"
                        f".circle({n}_d / 2).extrude({span}))")
        if "csk_d" in d and d.get("from", 1) < 0:
            slope = f"math.tan(math.radians({n}_csk_angle / 2))"
            body += [f"_h = ({n}_csk_d - {n}_d) / 2 / {slope}",
                     f"result = result.cut(cq.Workplane().add(cq.Solid.makeCone("
                     f"{n}_csk_d / 2 + {slope}, {n}_d / 2, _h + 1, "
                     f"cq.Vector({n}_x, {n}_y, base_z0 - 1))))"]
        elif "csk_d" in d:
            csk_pad = d.get("from_pad") or d.get("through_pad")
            mouth = f"top + pad_{csk_pad}_h" if csk_pad else "top"
            body += [f"_h = ({n}_csk_d - {n}_d) / 2 / math.tan(math.radians({n}_csk_angle / 2))",
                     f"result = result.cut(cq.Workplane().add(cq.Solid.makeCone({n}_d / 2, "
                     f"{n}_csk_d / 2 + 1 * math.tan(math.radians({n}_csk_angle / 2)), _h + 1, "
                     f"cq.Vector({n}_x, {n}_y, {mouth} - _h))))"]
        if "cbore_d" in d:
            if d.get("from", 1) > 0:
                cbore_pad = d.get("through_pad") or d.get("from_pad")
                mouth = f"top + pad_{cbore_pad}_h" if cbore_pad else "top"
                body.append(f"result = result.cut(cq.Workplane(\"XY\", origin=({n}_x, {n}_y, "
                            f"{mouth} - {n}_cbore_depth)).circle({n}_cbore_d / 2).extrude({n}_cbore_depth + 1))")
            else:
                body.append(f"result = result.cut(cq.Workplane(\"XY\", origin=({n}_x, {n}_y, "
                            f"base_z0 - 1)).circle({n}_cbore_d / 2).extrude({n}_cbore_depth + 1))")
        if "rim_r" in d:
            body.append(_cq_fillet(f"{n}_x, {n}_y, top", f"{n}_d / 2", f"{n}_rim_r"))
        if "rim_lo" in d:
            body.append(_cq_fillet(f"{n}_x, {n}_y, base_z0", f"{n}_d / 2", f"{n}_bot_rim_r"))
        if "floor_r" in d:
            floor_z = f"top - {n}_depth" if d.get("floor_end", "low") == "low" else f"base_z0 + {n}_depth"
            body.append(_cq_fillet(f"{n}_x, {n}_y, {floor_z}", f"{n}_d / 2", f"{n}_floor_r"))
    for i, slot in enumerate(feats.get("slots") or (), 1):
        body.append(cadquery_slot_cut(f"slot_{i}", slot))
    w = max(len(n) for n, _, _ in P)
    head = ['"""Parametric CadQuery model generated by mesh2cad.',
            "",
            f"Source: {source}" if source else "Edit the parameters below and re-run.",
            "Units are the mesh units (usually mm). Run: python this_file.py",
            '"""',
            "import math", "", "import cadquery as cq", "", "# --- parameters ---"]
    params = [f"{n.ljust(w)} = {v!r}" + (f"  # {note}" if note else "") for n, v, note in P]
    model = ["", "# --- model ---"]
    if _needs_circle_edges(feats):
        model += [_CIRCLE_EDGES, ""]
    model += body
    tail = ["", "if __name__ == \"__main__\":",
            "    from pathlib import Path",
            "    cq.exporters.export(result, str(Path(__file__).with_suffix(\".step\")))",
            "    print(\"wrote\", Path(__file__).with_suffix(\".step\"))", ""]
    return "\n".join(head + params + model + tail)


def run_script(code: str):
    """Execute a generated script and return its ``result`` as a trimesh."""
    ns: dict = {"__name__": "mesh2cad_cq"}
    exec(compile(code, "<mesh2cad-cadquery>", "exec"), ns)
    v, f = ns["result"].val().tessellate(0.01, 0.1)
    return trimesh.Trimesh(np.array([q.toTuple() for q in v]), np.array(f), process=True)


def check(code: str, m: trimesh.Trimesh, n: int = 4000) -> dict:
    """Run the script and measure how well it reproduces mesh ``m``."""
    out = run_script(code)
    a, _ = trimesh.sample.sample_surface(out, n, seed=0)
    b, _ = trimesh.sample.sample_surface(m, n, seed=0)
    d1 = np.abs(trimesh.proximity.signed_distance(m, a))
    d2 = np.abs(trimesh.proximity.signed_distance(out, b))
    vm = abs(m.volume)
    return {"max_deviation": float(max(d1.max(), d2.max())),
            "rms": float(np.sqrt(np.mean(np.r_[d1, d2] ** 2))),
            "volume_error_pct": float(100 * abs(abs(out.volume) - vm) / vm)}


def to_cadquery(m: trimesh.Trimesh, regions, tol: float, source: str | None = None,
                verify: bool = True) -> tuple[str, dict | None]:
    """Generate the script; when ``verify`` and cadquery is installed, run it and
    raise :class:`Unsupported` if it does not reproduce the mesh.

    A hole pattern is tried first. If that solid misses the deviation gate,
    the same part is written with one parameter set per hole.
    """
    attempts = list(pattern_attempts(recognize(m, regions, tol), tol))
    try:
        import cadquery  # noqa: F401
    except ImportError:
        cadquery_ok = False
    else:
        cadquery_ok = True
    if not verify or not cadquery_ok:
        return render(attempts[0], tol=tol, source=source), None
    last_problem = None
    for i, feat in enumerate(attempts):
        code = render(feat, tol=tol, source=source)
        try:
            q = check(code, m)
        except Exception as e:  # noqa: BLE001
            if i == len(attempts) - 1:
                raise Unsupported(f"generated script failed to run: {e}") from e
            continue
        problem = deviation_problem(q, tol)
        if not problem:
            return code, q
        last_problem = problem
    raise Unsupported(last_problem)
