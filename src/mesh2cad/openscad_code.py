"""Emit an editable, parametric OpenSCAD script from a fitted model.

Uses the same feature dict and parameter names as the CadQuery export
(:mod:`mesh2cad.parametric`). The script is plain CSG: ``cube`` / ``cylinder``
(with ``r1``/``r2`` for a draft or a chamfer; ``rotate`` when the axis is X or
Y), ``difference`` / ``union``, and ``offset`` for the one vertical corner
radius. A box with all twelve edges filleted at one radius is the sharp
box with cylinders along the edges and spheres at the corners, sized by
``edge_fillet_r``. A through-hole that clears those rounds is subtracted
after that union. A straight boss that clears them is added after that union.
An L-bracket whose vertical edges, including the inner corner, share one
radius is ``offset`` on that L profile, sized by ``fillet_r``, ``leg_x``,
and ``leg_y``. A through-hole in the foot or the upright is a ``cylinder``
subtracted after that extrusion (``base_hole_N_d`` / ``leg_hole_N_d``).
Three or more plain Z through-holes on one pitch are a ``for`` loop over
``hole_row_N_*`` (or ``base_hole_row_N_*`` / ``leg_hole_row_N_*``). An
axis-aligned rectangle of them is ``hole_grid_N_*``. Equally spaced holes on
one circle are ``hole_circle_N_*`` (``hole_circle_N_r`` is the pitch-circle
radius). Holes that do not fit stay ``hole_N_*``. A straight obround slot along Z is the hull of
two cylinders (``slot_N_len``, ``slot_N_w``, ``slot_N_angle``, and
``slot_N_depth`` when the floor is blind).
A quarter-torus fillet on a vertical boss or hole is a revolved
square-minus-quarter-circle: ``boss_N_fillet`` added at the base of a boss,
``boss_N_top_r`` cut from the free end of a straight cylinder boss or a
cone frustum,
``hole_N_rim_r`` and ``hole_N_bot_rim_r`` cut from a hole rim, and
``hole_N_floor_r`` added back where a blind floor meets the wall. On a
frustum the revolved profile is the corner between the cone and the end
plane, not a square. A straight
extrusion is ``linear_extrude`` of ``polygon(outline)``. A drafted Z extrusion
is a polyhedron between that outline and the same outline offset inward by
``extrude_len * tan(extrude_draft)``. Vertical corners of
a Z extrusion that share one radius are ``offset`` around that sharp outline,
sized by ``outline_fillet_r``. When that extrusion is also drafted,
``outline_fillet_r`` is the radius at the bottom and the solid is a polyhedron
between the rounded bottom and the rounded top. A convex corner at the top
has radius ``outline_fillet_r - extrude_len * tan(extrude_draft)`` and a
concave corner has ``outline_fillet_r + extrude_len * tan(extrude_draft)``.
Several of those, cut, intersected, or stacked as partial-depth extrusions,
are the same polygons under ``intersection`` / ``union`` / ``difference``,
and a counterbored hole is a second cylinder. A face tilted to X, Y, and Z
is one planar clip.
Customizer annotations (``/* [Group] */``, ``// [min:max]``) are added
only where the part has a real bound.

When the ``openscad`` program is on ``PATH``, the script is rendered to STL and
compared with the input mesh. Without that program the script is still
returned, with no check. OpenSCAD is not a package dependency.
"""
from __future__ import annotations

import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import trimesh

from .extrude import (SIDE_FAR_SCAD, SIDE_WALL_SCAD, boss_base_z, boss_frustum_ends,
                      cap_triangles, outline_fillet_limit, profile_cbore_cutter,
                      profile_csk_exprs, profile_hole_cutter, profile_tip_exprs,
                      profile_has_side_boss,
                      profile_has_side_through_hole, profile_parameters,
                      profile_point_lists, side_boss_hole_cut, side_boss_solid)
from .parametric import (Unsupported, axis_point_expr, boss_span, bracket_parameters,
                         bracket_profile_exprs, cbore_cut_span, chamfer_is_square,
                         deviation_problem, hole_cut_span, iter_bracket_holes,
                         named_parameters, openscad_axis_rotate, recognize)
from .patterns import (iter_box_patterns, iter_bracket_patterns, openscad_pattern_cut,
                       pattern_attempts)
from .report import deviation
from .slots import openscad_slot_cut

# Chord error of a radius-8 circle at this count is about 0.004 mm, under the
# fidelity limits used for these parts. Hidden from the Customizer.
CIRCLE_SEGMENTS = 96


def openscad_bin() -> str | None:
    return shutil.which("openscad")


def _fmt_bound(v: float) -> str:
    r = round(float(v), 2)
    if abs(r - round(r)) < 1e-9:
        return str(int(round(r)))
    if abs(r - round(r, 1)) < 1e-9:
        return f"{r:.1f}"
    return f"{r:.2f}".rstrip("0").rstrip(".")


def _slider(lo: float, hi: float, step: float, value: float, floor_hi: bool = False) -> str:
    """Customizer ``[min:step:max]``, widened so ``value`` sits inside it.

    ``floor_hi`` keeps the max from stepping past ``hi``. A draft slider that
    rounds up past the tip-closing angle, or a fillet slider that rounds up to
    half the short side, asks OpenSCAD for an empty solid.
    """
    lo = min(float(lo), float(value))
    hi = max(float(hi), float(value))
    lo_s = math.floor((lo / step) + 1e-9) * step
    if floor_hi:
        hi_s = math.floor((hi / step) + 1e-9) * step
        if hi_s + 1e-9 < value:
            hi_s = value
    else:
        hi_s = math.ceil((hi / step) - 1e-9) * step
    if hi_s - lo_s < step / 2:
        return ""
    if abs(step - 1.0) < 1e-9:
        return f"[{_fmt_bound(lo_s)}:{_fmt_bound(hi_s)}]"
    return f"[{_fmt_bound(lo_s)}:{_fmt_bound(step)}:{_fmt_bound(hi_s)}]"


def _feature_axis(by_name: dict[str, float], kind: str, idx: str) -> str:
    """X, Y, or Z from which of ``{kind}_{idx}_{x,y,z}`` the script actually has."""
    has = {c: f"{kind}_{idx}_{c}" in by_name for c in "xyz"}
    if has["y"] and has["z"] and not has["x"]:
        return "X"
    if has["x"] and has["z"] and not has["y"]:
        return "Y"
    return "Z"


def _face_limit(by_name: dict[str, float], axis: str) -> float:
    """Shorter side of the face perpendicular to ``axis``."""
    if axis == "X":
        return min(by_name["base_y"], by_name["base_t"])
    if axis == "Y":
        return min(by_name["base_x"], by_name["base_t"])
    return min(by_name["base_x"], by_name["base_y"])


def _customizer_range(name: str, value: float, by_name: dict[str, float]) -> str:
    """A slider bound only when the geometry actually limits the number."""
    plate = min(by_name["base_x"], by_name["base_y"])
    thick = by_name["base_t"]
    if name == "fillet_r" and "leg_x" in by_name and "leg_y" in by_name:
        # rounds on both ends of the shortest edge of the L meet at half that edge
        span = min(by_name["leg_x"], by_name["leg_y"],
                   by_name["base_x"] - by_name["leg_x"],
                   by_name["base_y"] - by_name["leg_y"])
        return _slider(0.0, span / 2.0 - 0.1, 0.1, value, floor_hi=True)
    if name == "fillet_r":
        # offset() of a zero-size square is an empty solid, so stop short of half the short side
        return _slider(0.0, plate / 2.0 - 0.1, 0.1, value, floor_hi=True)
    if name == "edge_fillet_r":
        # the inner box disappears when the radius reaches half the shortest side
        short = min(plate, by_name["base_t"])
        return _slider(0.0, short / 2.0 - 0.1, 0.1, value, floor_hi=True)
    base_hole = _indexed(name, "base_hole_", "_d")
    if base_hole and "leg_y" in by_name and "base_x" in by_name:
        # the foot is leg_y thick; the slider stops at that shorter side
        return _slider(0.2, min(by_name["leg_y"], by_name["base_x"]), 0.1, value)
    leg_hole = _indexed(name, "leg_hole_", "_d")
    if leg_hole and "leg_x" in by_name and "base_y" in by_name:
        return _slider(0.2, min(by_name["leg_x"], by_name["base_y"]), 0.1, value)
    count = re.fullmatch(
        r"(?:hole|base_hole|leg_hole)_(?:row_\d+_n|grid_\d+_n[xy]|circle_\d+_n)", name)
    if count:
        return _slider(1, max(float(value), 16), 1, value)
    pattern_d = re.fullmatch(
        r"(hole_row|hole_grid|hole_circle|base_hole_row|base_hole_grid|base_hole_circle|"
        r"leg_hole_row|leg_hole_grid|leg_hole_circle)_\d+_d",
        name)
    if pattern_d and "base_x" in by_name and "base_y" in by_name:
        if name.startswith("base_hole_") and "leg_y" in by_name:
            limit = min(by_name["leg_y"], by_name["base_x"])
        elif name.startswith("leg_hole_") and "leg_x" in by_name:
            limit = min(by_name["leg_x"], by_name["base_y"])
        else:
            limit = min(by_name["base_x"], by_name["base_y"])
        return _slider(0.2, limit, 0.1, value)
    slot_w = _indexed(name, "slot_", "_w")
    if slot_w and "base_x" in by_name and "base_y" in by_name:
        return _slider(0.2, min(by_name["base_x"], by_name["base_y"]), 0.1, value)
    slot_len = _indexed(name, "slot_", "_len")
    if slot_len and "base_x" in by_name and "base_y" in by_name:
        return _slider(0.2, max(by_name["base_x"], by_name["base_y"]), 0.1, value)
    slot_depth = _indexed(name, "slot_", "_depth")
    if slot_depth and "base_t" in by_name:
        return _slider(0.2, by_name["base_t"], 0.1, value)
    hole_d = _indexed(name, "hole_", "_d")
    if hole_d:
        return _slider(0.2, _face_limit(by_name, _feature_axis(by_name, "hole", hole_d)), 0.1, value)
    hole_depth = _indexed(name, "hole_", "_depth")
    if hole_depth:
        span = {"X": by_name["base_x"], "Y": by_name["base_y"], "Z": thick}
        return _slider(0.2, span[_feature_axis(by_name, "hole", hole_depth)], 0.1, value)
    csk_d = _indexed(name, "hole_", "_csk_d")
    if csk_d:
        return _slider(by_name[f"hole_{csk_d}_d"], plate, 0.1, value)
    csk_a = _indexed(name, "hole_", "_csk_angle")
    if csk_a and 30.0 <= value <= 150.0:
        lo, hi = (60.0, 120.0) if 60.0 <= value <= 120.0 else (30.0, 150.0)
        return _slider(lo, hi, 1.0, value)
    cbore_d = _indexed(name, "hole_", "_cbore_d")
    if cbore_d:
        return _slider(by_name.get(f"hole_{cbore_d}_d", 0.2),
                       _face_limit(by_name, _feature_axis(by_name, "hole", cbore_d)), 0.1, value)
    rim = _indexed(name, "hole_", "_rim_r")
    if rim:
        return _slider(0.0, by_name.get("base_t", value) - 0.05, 0.1, value, floor_hi=True)
    bot_rim = _indexed(name, "hole_", "_bot_rim_r")
    if bot_rim:
        return _slider(0.0, by_name.get("base_t", value) - 0.05, 0.1, value, floor_hi=True)
    floor = _indexed(name, "hole_", "_floor_r")
    if floor:
        depth = by_name.get(f"hole_{floor}_depth", value)
        rad = by_name.get(f"hole_{floor}_d", value * 2.0) / 2.0
        return _slider(0.0, min(depth, rad) - 0.05, 0.1, value, floor_hi=True)
    cbore_depth = _indexed(name, "hole_", "_cbore_depth")
    if cbore_depth:
        span = {"X": by_name["base_x"], "Y": by_name["base_y"], "Z": thick}
        return _slider(0.2, span[_feature_axis(by_name, "hole", cbore_depth)], 0.1, value)
    boss = _indexed(name, "boss_", "_d")
    if boss:
        return _slider(0.2, _face_limit(by_name, _feature_axis(by_name, "boss", boss)), 0.1, value)
    top_d = _indexed(name, "boss_", "_top_d")
    if top_d:
        return _slider(0.2, _face_limit(by_name, _feature_axis(by_name, "boss", top_d)), 0.1, value)
    draft = _indexed(name, "boss_", "_draft_deg")
    if draft:
        radius = by_name[f"boss_{draft}_d"] / 2.0
        height = by_name[f"boss_{draft}_h"]
        cap = math.degrees(math.atan2(radius, height)) if height > 1e-9 else value
        return _slider(0.0, cap, 0.5, value, floor_hi=True)
    boss_fillet = _indexed(name, "boss_", "_fillet")
    if boss_fillet:
        height = by_name.get(f"boss_{boss_fillet}_h", value)
        return _slider(0.0, height - 0.05, 0.1, value, floor_hi=True)
    boss_top = _indexed(name, "boss_", "_top_r")
    if boss_top:
        height = by_name.get(f"boss_{boss_top}_h", value)
        free = by_name.get(f"boss_{boss_top}_top_d")
        if free is None:
            free = by_name.get(f"boss_{boss_top}_d", value * 2.0)
        radius = free / 2.0
        cap = min(height, radius)
        base = by_name.get(f"boss_{boss_top}_fillet")
        if base is not None:
            cap = min(cap, height - base)
        return _slider(0.0, cap - 0.05, 0.1, value, floor_hi=True)
    chamfer = _indexed(name, "boss_", "_chamfer")
    if chamfer:
        cap = min(by_name[f"boss_{chamfer}_h"], by_name[f"boss_{chamfer}_d"] / 2.0)
        return _slider(0.0, cap, 0.1, value)
    ch_h = _indexed(name, "boss_", "_chamfer_h")
    if ch_h:
        return _slider(0.0, by_name[f"boss_{ch_h}_h"], 0.1, value)
    ch_w = _indexed(name, "boss_", "_chamfer_w")
    if ch_w:
        return _slider(0.0, by_name[f"boss_{ch_w}_d"] / 2.0, 0.1, value)
    pad_w = _indexed(name, "pad_", "_w")
    if pad_w:
        return _slider(0.2, by_name["base_x"], 0.1, value)
    pad_l = _indexed(name, "pad_", "_l")
    if pad_l:
        return _slider(0.2, by_name["base_y"], 0.1, value)
    return ""


def _indexed(name: str, prefix: str, suffix: str) -> str | None:
    if name.startswith(prefix) and name.endswith(suffix):
        mid = name[len(prefix):-len(suffix)]
        if mid.isdigit():
            return mid
    return None


def _param_lines(params: list[tuple[str, float, str]]) -> list[str]:
    by_name = {n: v for n, v, _ in params}
    width = max(len(n) for n, _, _ in params)

    def group(name: str) -> str:
        if name.startswith("pad_"):
            return "Pads"
        if name.startswith("boss_"):
            return "Bosses"
        if name.startswith(("hole_", "base_hole_", "leg_hole_")):
            return "Holes"
        if name.startswith("slot_"):
            return "Slots"
        return "Base"

    lines = ["// --- parameters ---"]
    current = None
    for name, value, note in params:
        g = group(name)
        if g != current:
            if current is not None:
                lines.append("")
            lines.append(f"/* [{g}] */")
            current = g
        if note:
            lines.append(f"// {note}")
        line = f"{name.ljust(width)} = {value!r};"
        slider = _customizer_range(name, value, by_name)
        if slider:
            line += f" // {slider}"
        lines.append(line)
    lines += ["", "/* [Hidden] */",
              f"$fn = {CIRCLE_SEGMENTS}; // circle segments"]
    return lines


def _needs_top(feats: dict) -> bool:
    if feats["pads"] or any(b.get("axis", "Z") == "Z" for b in feats["bosses"]):
        return True
    if any("depth" in s and s.get("from", 1) > 0 for s in feats.get("slots") or ()):
        return True
    return any(h.get("axis", "Z") == "Z" and (
        "depth" in h or "csk_d" in h or "rim_r" in h or "floor_r" in h
        or ("cbore_d" in h and h.get("from", 1) > 0)
    ) for h in feats["holes"])


def _side_cylinder(prefix: str, feat: dict, diam: str, start: str, length: str) -> str:
    point = axis_point_expr(feat["axis"], prefix, start)
    return (f"translate([{point}])\n"
            f"  rotate({openscad_axis_rotate(feat['axis'])})\n"
            f"    cylinder(h={length}, d={diam});")


def _rounded_box() -> str:
    """Axis-aligned box with every edge rounded by ``edge_fillet_r``.

    Three boxes cover the flat faces. Twelve cylinders cover the edges and
    eight spheres cover the corners. They overlap, so the union stays closed.
    """
    return (
        "translate([base_cx, base_cy, base_z0 + base_t / 2])\n"
        "  union() { // every edge rounded by edge_fillet_r\n"
        "    cube([base_x - 2 * edge_fillet_r, base_y - 2 * edge_fillet_r, base_t], center=true);\n"
        "    cube([base_x - 2 * edge_fillet_r, base_y, base_t - 2 * edge_fillet_r], center=true);\n"
        "    cube([base_x, base_y - 2 * edge_fillet_r, base_t - 2 * edge_fillet_r], center=true);\n"
        "    for (sx = [-1, 1], sy = [-1, 1])\n"
        "      translate([sx * (base_x / 2 - edge_fillet_r), sy * (base_y / 2 - edge_fillet_r), 0])\n"
        "        cylinder(h=base_t - 2 * edge_fillet_r, r=edge_fillet_r, center=true);\n"
        "    for (sy = [-1, 1], sz = [-1, 1])\n"
        "      translate([0, sy * (base_y / 2 - edge_fillet_r), sz * (base_t / 2 - edge_fillet_r)])\n"
        "        rotate([0, 90, 0])\n"
        "          cylinder(h=base_x - 2 * edge_fillet_r, r=edge_fillet_r, center=true);\n"
        "    for (sx = [-1, 1], sz = [-1, 1])\n"
        "      translate([sx * (base_x / 2 - edge_fillet_r), 0, sz * (base_t / 2 - edge_fillet_r)])\n"
        "        rotate([-90, 0, 0])\n"
        "          cylinder(h=base_y - 2 * edge_fillet_r, r=edge_fillet_r, center=true);\n"
        "    for (sx = [-1, 1], sy = [-1, 1], sz = [-1, 1])\n"
        "      translate([sx * (base_x / 2 - edge_fillet_r),\n"
        "                 sy * (base_y / 2 - edge_fillet_r),\n"
        "                 sz * (base_t / 2 - edge_fillet_r)])\n"
        "        sphere(r=edge_fillet_r);\n"
        "  }"
    )


def _solids(feats: dict, tol: float) -> list[str]:
    if "edge_fillet_r" in feats:
        base = _rounded_box()
    elif "fillet_r" in feats:
        base = (
            "translate([base_cx, base_cy, base_z0])\n"
            "  linear_extrude(base_t)\n"
            "    offset(r=fillet_r) // four vertical corners, one radius\n"
            "      square([base_x - 2 * fillet_r, base_y - 2 * fillet_r], center=true);"
        )
    else:
        base = (
            "translate([base_cx, base_cy, base_z0 + base_t / 2])\n"
            "  cube([base_x, base_y, base_t], center=true);"
        )
    solids = [base]
    for i, _d in enumerate(feats["pads"], 1):
        n = f"pad_{i}"
        solids.append(
            f"translate([{n}_x, {n}_y, top + {n}_h / 2])\n"
            f"  cube([{n}_w, {n}_l, {n}_h], center=true);"
        )
    for i, d in enumerate(feats["bosses"], 1):
        n = f"boss_{i}"
        if d.get("axis", "Z") != "Z":
            start, length = boss_span(n, d)
            solids.append(_side_cylinder(n, d, f"{n}_d", start, length))
            continue
        if "top_d" in d:
            solids.append(
                f"translate([{n}_x, {n}_y, top])\n"
                f"  cylinder(h={n}_h, d1={n}_d, d2={n}_top_d);"
            )
        elif "draft_deg" in d:
            solids.append(
                f"translate([{n}_x, {n}_y, top])\n"
                f"  cylinder(h={n}_h, r1={n}_d / 2, r2={n}_d / 2 - {n}_h * tan({n}_draft_deg));"
            )
        elif "chamfer" in d:
            if chamfer_is_square(d, tol):
                ch = cw = f"{n}_chamfer"
            else:
                ch, cw = f"{n}_chamfer_h", f"{n}_chamfer_w"
            solids.append(
                f"translate([{n}_x, {n}_y, top]) {{\n"
                f"  cylinder(h={n}_h - {ch}, d={n}_d);\n"
                f"  translate([0, 0, {n}_h - {ch}])\n"
                f"    cylinder(h={ch}, r1={n}_d / 2, r2={n}_d / 2 - {cw});\n"
                f"}}"
            )
        else:
            solids.append(
                f"translate([{n}_x, {n}_y, top])\n"
                f"  cylinder(h={n}_h, d={n}_d);"
            )
            if "fillet" in d:
                solids.append(
                    f"translate([{n}_x, {n}_y, top])\n"
                    f"  rotate_extrude() // fillet where the boss meets the top face\n"
                    f"    translate([{n}_d / 2 - 0.02, -0.02])\n"
                    f"      difference() {{\n"
                    f"        square([{n}_fillet + 0.02, {n}_fillet + 0.02]);\n"
                    f"        translate([{n}_fillet + 0.02, {n}_fillet + 0.02])\n"
                    f"          circle(r={n}_fillet);\n"
                    f"      }}"
                )
    return solids


def frustum_top_round_scad(name: str, z_free: str, material_below: bool,
                           z_center: str | None = None, flip_expr: str | None = None) -> str:
    """OpenSCAD cutter for a round tangent to a frustum and its free end.

    ``z_free`` is the sharp free-end plane. ``material_below`` is true when
    the boss grows toward +Z and the round sits under that plane. The profile
    is the corner outside the tangent arc, revolved about Z. A straight
    cylinder is the same profile with a vertical wall.
    """
    n = name
    # sin and cos of the wall angle from the axis. Positive sin means the
    # free end is the narrower one.
    drop = f"({n}_d / 2 - {n}_top_d / 2)"
    hyp = f"sqrt({drop} * {drop} + {n}_h * {n}_h)"
    sina = f"({drop} / {hyp})"
    cosa = f"({n}_h / {hyp})"
    k = f"((1 - {sina}) / {cosa})"
    pad = f"({n}_top_r + 0.02)"
    profile = (
        f"translate([{n}_top_d / 2 - {n}_top_r * {k}, 0])\n"
        f"  difference() {{\n"
        f"    polygon([\n"
        f"      [0, 0],\n"
        f"      [0, {pad}],\n"
        f"      [{pad} * {k}, {pad}],\n"
        f"      [{pad} * {cosa}, {pad} * {sina}]\n"
        f"    ]);\n"
        f"    circle(r={n}_top_r);\n"
        f"  }}"
    )
    if z_center is None:
        z_center = f"{z_free} - {n}_top_r" if material_below else f"{z_free} + {n}_top_r"
    if flip_expr is not None:
        return (
            f"translate([{n}_x, {n}_y, {z_center}])\n"
            f"  rotate({flip_expr})\n"
            f"    rotate_extrude() // round on the free end of the boss\n"
            + _indent(profile, 3)
        )
    if material_below:
        return (
            f"translate([{n}_x, {n}_y, {z_center}])\n"
            f"  rotate_extrude() // round on the free end of the boss\n"
            + _indent(profile, 2)
        )
    return (
        f"translate([{n}_x, {n}_y, {z_center}])\n"
        f"  rotate([180, 0, 0])\n"
        f"    rotate_extrude() // round on the free end of the boss\n"
        + _indent(profile, 3)
    )


def _boss_top_rounds(feats: dict) -> list[str]:
    """Material a free-end round removes from a Z boss."""
    cuts = []
    for i, d in enumerate(feats["bosses"], 1):
        if "top_r" not in d or d.get("axis", "Z") != "Z":
            continue
        n = f"boss_{i}"
        if "top_d" in d:
            # A box boss stands on the top face, so the round is under the free end.
            cuts.append(frustum_top_round_scad(n, f"top + {n}_h", True))
            continue
        cuts.append(
            f"translate([{n}_x, {n}_y, top + {n}_h - {n}_top_r])\n"
            f"  rotate_extrude() // round on the free end of the boss\n"
            f"    translate([{n}_d / 2 - {n}_top_r, 0])\n"
            f"      difference() {{\n"
            f"        square([{n}_top_r + 0.02, {n}_top_r + 0.02]);\n"
            f"        circle(r={n}_top_r);\n"
            f"      }}"
        )
    return cuts


def _cuts(feats: dict) -> list[str]:
    cuts = _boss_top_rounds(feats)
    for prefix, kind in iter_box_patterns(feats):
        cuts.append(openscad_pattern_cut(prefix, kind))
    for i, d in enumerate(feats["holes"], 1):
        n = f"hole_{i}"
        if d.get("axis", "Z") != "Z":
            start, length = hole_cut_span(n, d)
            cuts.append(_side_cylinder(n, d, f"{n}_d", start, length))
            if "cbore_d" in d:
                c0, clen = cbore_cut_span(n, d)
                cuts.append(_side_cylinder(n, d, f"{n}_cbore_d", c0, clen))
            continue
        if "depth" in d:
            cuts.append(
                f"translate([{n}_x, {n}_y, top - {n}_depth])\n"
                f"  cylinder(h={n}_depth + 1, d={n}_d);"
            )
        else:
            span = "base_t + 2"
            if d.get("through_boss"):
                span = f"base_t + boss_{d['through_boss']}_h + 2"
            cuts.append(
                f"translate([{n}_x, {n}_y, base_z0 - 1])\n"
                f"  cylinder(h={span}, d={n}_d);"
            )
        if "cbore_d" in d:
            if d.get("from", 1) > 0:
                cuts.append(
                    f"translate([{n}_x, {n}_y, top - {n}_cbore_depth])\n"
                    f"  cylinder(h={n}_cbore_depth + 1, d={n}_cbore_d);"
                )
            else:
                cuts.append(
                    f"translate([{n}_x, {n}_y, base_z0 - 1])\n"
                    f"  cylinder(h={n}_cbore_depth + 1, d={n}_cbore_d);"
                )
        if "csk_d" in d:
            cuts.append(
                f"translate([{n}_x, {n}_y, top - {n}_csk_h])\n"
                f"  cylinder(h={n}_csk_h + 1, r1={n}_d / 2,\n"
                f"           r2={n}_csk_d / 2 + tan({n}_csk_angle / 2));"
            )
        if "rim_r" in d:
            cuts.append(
                f"translate([{n}_x, {n}_y, top - {n}_rim_r])\n"
                f"  rotate_extrude() // round on the top rim\n"
                f"    translate([{n}_d / 2, 0])\n"
                f"      difference() {{\n"
                f"        translate([-0.02, 0])\n"
                f"          square([{n}_rim_r + 0.02, {n}_rim_r + 0.02]);\n"
                f"        translate([{n}_rim_r, 0])\n"
                f"          circle(r={n}_rim_r);\n"
                f"      }}"
            )
        if "rim_lo" in d:
            cuts.append(
                f"translate([{n}_x, {n}_y, base_z0])\n"
                f"  rotate_extrude() // round on the bottom rim\n"
                f"    translate([{n}_d / 2, 0])\n"
                f"      difference() {{\n"
                f"        translate([-0.02, -0.02])\n"
                f"          square([{n}_bot_rim_r + 0.02, {n}_bot_rim_r + 0.02]);\n"
                f"        translate([{n}_bot_rim_r, {n}_bot_rim_r])\n"
                f"          circle(r={n}_bot_rim_r);\n"
                f"      }}"
            )
    for i, slot in enumerate(feats.get("slots") or (), 1):
        cuts.append(openscad_slot_cut(f"slot_{i}", slot))
    return cuts


def _floors(feats: dict) -> list[str]:
    """Material a blind-hole floor fillet puts back, unioned after the hole cut."""
    floors = []
    for i, d in enumerate(feats["holes"], 1):
        if "floor_r" not in d or d.get("axis", "Z") != "Z":
            continue
        n = f"hole_{i}"
        z0 = f"top - {n}_depth" if d.get("floor_end", "low") == "low" else f"base_z0 + {n}_depth"
        floors.append(
            f"translate([{n}_x, {n}_y, {z0}])\n"
            f"  rotate_extrude() // fillet where the floor meets the wall\n"
            f"    translate([{n}_d / 2 - {n}_floor_r, 0])\n"
            f"      difference() {{\n"
            f"        translate([0, -0.02])\n"
            f"          square([{n}_floor_r + 0.02, {n}_floor_r + 0.02]);\n"
            f"        translate([0, {n}_floor_r])\n"
            f"          circle(r={n}_floor_r);\n"
            f"      }}"
        )
    return floors


def _indent(text: str, levels: int) -> str:
    pad = "  " * levels
    return "\n".join(pad + ln if ln else ln for ln in text.splitlines())


def _model(feats: dict, tol: float) -> list[str]:
    solids = _solids(feats, tol)
    cuts = _cuts(feats)
    floors = _floors(feats)
    lines = ["// --- model ---", "module mesh2cad_part() {"]
    if _needs_top(feats):
        lines.append("  top = base_z0 + base_t;")
    for i, d in enumerate(feats["holes"], 1):
        if "csk_d" in d:
            n = f"hole_{i}"
            lines.append(
                f"  {n}_csk_h = ({n}_csk_d - {n}_d) / 2 / tan({n}_csk_angle / 2);"
            )
    # A floor fillet is unioned after the hole cut, or the cutter removes it.
    # With no floor the indentation matches the scripts that have none.
    outer = 2 if floors else 1
    if floors:
        lines.append("  union() {")
    body_at = outer + (1 if cuts else 0)
    if cuts:
        lines.append(f"{'  ' * outer}difference() {{")
    if len(solids) == 1:
        lines.append(_indent(solids[0], body_at))
    else:
        lines.append(f"{'  ' * body_at}union() {{")
        for s in solids:
            lines.append(_indent(s, body_at + 1))
        lines.append(f"{'  ' * body_at}}}")
    if cuts:
        for c in cuts:
            lines.append(_indent(c, outer + 1))
        lines.append(f"{'  ' * outer}}}")
    if floors:
        for solid in floors:
            lines.append(_indent(solid, 2))
        lines.append("  }")
    lines += ["}", "", "mesh2cad_part();", ""]
    return lines


def _fmt_points_scad(pts) -> str:
    rows = ["["]
    for x, y in pts:
        rows.append(f"  [{x!r}, {y!r}],")
    rows.append("]")
    return "\n".join(rows)


def _profile_param_lines(feats: dict, tol: float) -> list[str]:
    numbers = profile_parameters(feats, tol)
    lists = profile_point_lists(feats)
    width = max([len(n) for n, _, _ in numbers] + [len(n) for n, _, _ in lists])
    # hole diameter slider: up to the shorter side of the outline's bounding box
    outline = feats["profile"]["outline"]
    span_u = max(p[0] for p in outline) - min(p[0] for p in outline)
    span_v = max(p[1] for p in outline) - min(p[1] for p in outline)
    face = min(span_u, span_v, feats["profile"]["length"])
    lines = ["// --- parameters ---", "/* [Outline] */"]
    for name, value, note in numbers:
        if name.startswith("hole_") or name.startswith("boss_"):
            continue
        if note:
            lines.append(f"// {note}")
        line = f"{name.ljust(width)} = {value!r};"
        if name == "outline_fillet_r":
            limit = outline_fillet_limit(outline)
            if limit is not None and limit > value:
                line += f" // {_slider(0.0, limit - 0.1, 0.1, value, floor_hi=True)}"
        lines.append(line)
    for name, pts, note in lists:
        if note:
            lines.append(f"// {note}")
        lines.append(f"{name} = {_fmt_points_scad(pts)};")
    boss_rows = [(n, v, note) for n, v, note in numbers if n.startswith("boss_")]
    if boss_rows:
        lines += ["", "/* [Bosses] */"]
        for name, value, note in boss_rows:
            if note:
                lines.append(f"// {note}")
            line = f"{name.ljust(width)} = {value!r};"
            if name.endswith("_d"):
                # the boss stands on the outline, so the slider follows that face
                line += f" // {_slider(0.2, min(span_u, span_v), 0.1, value)}"
            lines.append(line)
    hole_rows = [(n, v, note) for n, v, note in numbers if n.startswith("hole_")]
    if hole_rows:
        by_name = {n: v for n, v, _ in numbers}
        lines += ["", "/* [Holes] */"]
        for name, value, note in hole_rows:
            if note:
                lines.append(f"// {note}")
            line = f"{name.ljust(width)} = {value!r};"
            if name.endswith("_cbore_d"):
                stem = name[: -len("_cbore_d")]
                slider = _slider(by_name.get(f"{stem}_d", 0.2), max(face, value), 0.1, value)
            elif name.endswith("_cbore_depth"):
                slider = _slider(0.2, feats["profile"]["length"], 0.1, value)
            elif name.endswith("_csk_d"):
                stem = name[: -len("_csk_d")]
                slider = _slider(by_name.get(f"{stem}_d", 0.2), max(face, value), 0.1, value)
            elif name.endswith("_csk_angle") or name.endswith("_tip_angle"):
                if 60.0 <= value <= 120.0:
                    slider = _slider(60.0, 120.0, 1.0, value)
                elif 30.0 <= value <= 150.0:
                    slider = _slider(30.0, 150.0, 1.0, value)
                else:
                    slider = ""
            elif name.endswith("_depth"):
                found = re.search(r"boss_(\d+)", note)
                limit = float(feats["profile"]["length"])
                if found:
                    limit += float(by_name.get(f"boss_{found.group(1)}_h", 0.0))
                slider = _slider(0.2, max(limit - 0.1, value), 0.1, value, floor_hi=True)
            elif name.endswith("_d"):
                slider = _slider(0.2, face, 0.1, value)
            else:
                slider = ""
            if slider:
                line += f" // {slider}"
            lines.append(line)
    lines += ["", "/* [Hidden] */",
              f"$fn = {CIRCLE_SEGMENTS}; // circle segments"]
    return lines


_DRAFT_FNS = """
function _draft_len(v) = sqrt(v[0] * v[0] + v[1] * v[1]);
function _draft_corner(pts, i, dist) =
  let(
    n = len(pts),
    a = pts[(i + n - 1) % n],
    b = pts[i],
    c = pts[(i + 1) % n],
    d1 = b - a,
    d2 = c - b,
    n1 = _draft_len(d1),
    n2 = _draft_len(d2),
    p1 = b + [-d1[1] / n1, d1[0] / n1] * dist,
    p2 = b + [-d2[1] / n2, d2[0] / n2] * dist,
    det = d1[0] * d2[1] - d1[1] * d2[0],
    t = ((p2[0] - p1[0]) * d2[1] - (p2[1] - p1[1]) * d2[0]) / det
  ) p1 + d1 * t;
function _offset_outline(pts, dist) = [for (i = [0:len(pts) - 1]) _draft_corner(pts, i, dist)];
""".strip("\n")


# Rounded bottom lofted to the rounded top. outline_fillet_r is the bottom
# radius. Convex corners become r - dist and concave corners r + dist.
_DRAFT_FILLET_FNS = r"""
function _df_len(v) = sqrt(v[0] * v[0] + v[1] * v[1]);
function _df_turn(prev, corner, nxt) =
  let(
    din = corner - prev,
    dout = nxt - corner,
    uin = din / _df_len(din),
    uout = dout / _df_len(dout),
    cross = uin[0] * uout[1] - uin[1] * uout[0],
    dot = uin[0] * uout[0] + uin[1] * uout[1],
    theta = atan2(cross, dot),
    bis = [-uin[1] - uout[1], uin[0] + uout[0]],
    bl = _df_len(bis),
    sign = theta > 0 ? 1 : -1,
    dir = bis / bl * sign
  ) [theta, dir[0], dir[1], uin[0], uin[1], uout[0], uout[1]];
function _df_segs(theta, radius) =
  let(step = 2 * acos(max(0, min(1, 1 - 0.015 / max(radius, 0.2)))))
  max(2, ceil(abs(theta) / max(step, 1)));
function _df_corner(pts, i, radius, dist, seg_r) =
  let(
    n = len(pts),
    corner = pts[i],
    tr = _df_turn(pts[(i + n - 1) % n], corner, pts[(i + 1) % n]),
    theta = tr[0],
    half = abs(theta) / 2,
    base = radius / sin(half),
    cx = corner[0] + base * tr[1],
    cy = corner[1] + base * tr[2],
    r = radius + (theta > 0 ? -dist : dist),
    tang = radius / tan(half),
    t0 = [corner[0] - tr[3] * tang, corner[1] - tr[4] * tang],
    a0 = atan2(t0[1] - cy, t0[0] - cx),
    nseg = _df_segs(theta, seg_r),
    arc = [for (k = [0:nseg - 1])
      let(a = a0 + theta * k / nseg)
      [cx + r * cos(a), cy + r * sin(a)]],
    tend = [cx + r * cos(a0 + theta), cy + r * sin(a0 + theta)]
  ) concat(arc, [tend]);
function _df_loop(pts, radius, dist, seg_r) =
  [for (i = [0:len(pts) - 1]) each _df_corner(pts, i, radius, dist, seg_r)];
function _df_cross(a, b, c) = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
function _df_in(p, a, b, c) =
  _df_cross(a, b, p) > 1e-8 && _df_cross(b, c, p) > 1e-8 && _df_cross(c, a, p) > 1e-8;
function _df_ear(pts, idx, i) =
  let(
    n = len(idx),
    i0 = idx[(i + n - 1) % n],
    i1 = idx[i],
    i2 = idx[(i + 1) % n]
  )
  _df_cross(pts[i0], pts[i1], pts[i2]) > 1e-8 &&
  len([for (j = [0:n - 1])
    if (idx[j] != i0 && idx[j] != i1 && idx[j] != i2
        && _df_in(pts[idx[j]], pts[i0], pts[i1], pts[i2])) 1]) == 0;
function _df_ear_at(pts, idx) =
  let(found = [for (i = [0:len(idx) - 1]) if (_df_ear(pts, idx, i)) i])
  len(found) > 0 ? found[0] : -1;
function _df_clip(pts, idx, tris, guard) =
  len(idx) == 3 ? concat(tris, [[idx[0], idx[1], idx[2]]]) :
  guard <= 0 ? tris :
  let(ear = _df_ear_at(pts, idx))
  ear < 0 ? tris :
  let(
    n = len(idx),
    tri = [idx[(ear + n - 1) % n], idx[ear], idx[(ear + 1) % n]],
    next = [for (k = [0:n - 1]) if (k != ear) idx[k]]
  ) _df_clip(pts, next, concat(tris, [tri]), guard - 1);
function _df_triangles(pts) = _df_clip(pts, [for (i = [0:len(pts) - 1]) i], [], len(pts));
""".strip("\n")


def _drafted_fillet_module() -> str:
    """Polyhedron between the rounded bottom and the rounded top."""
    return "\n".join([
        "module _drafted_fillet() {",
        "  dist = extrude_len * tan(extrude_draft);",
        "  seg_r = outline_fillet_r + abs(dist);",
        "  bottom = _df_loop(outline, outline_fillet_r, 0, seg_r);",
        "  top = _df_loop(outline, outline_fillet_r, dist, seg_r);",
        "  n = len(bottom);",
        "  cap_b = _df_triangles(bottom);",
        "  cap_t = _df_triangles(top);",
        "  polyhedron(",
        "    points = concat(",
        "      [for (p = bottom) [p[0], p[1], extrude_0]],",
        "      [for (p = top) [p[0], p[1], extrude_0 + extrude_len]]",
        "    ),",
        "    faces = concat(",
        "      cap_b,",
        "      [for (t = cap_t) [n + t[0], n + t[2], n + t[1]]],",
        "      [for (i = [0:n - 1]) [(i + 1) % n, i, n + i, n + ((i + 1) % n)]]",
        "    ),",
        "    convexity = 8",
        "  );",
        "}",
    ])


def _drafted_module(outline) -> str:
    """Module that lofts the bottom outline to its inward offset."""
    tris = cap_triangles(outline)
    if not tris:
        raise Unsupported("the outline cannot be triangulated")
    cap = ", ".join(f"[{a}, {b}, {c}]" for a, b, c in tris)
    return "\n".join([
        "module _drafted_outline() {",
        "  dist = extrude_len * tan(extrude_draft);",
        "  top = _offset_outline(outline, dist);",
        "  n = len(outline);",
        "  bottom = [for (p = outline) [p[0], p[1], extrude_0]];",
        "  upper = [for (p = top) [p[0], p[1], extrude_0 + extrude_len]];",
        f"  cap = [{cap}];",
        "  polyhedron(",
        "    points = concat(bottom, upper),",
        "    faces = concat(",
        "      [for (t = cap) t],",
        "      [for (t = cap) [n + t[0], n + t[2], n + t[1]]],",
        "      [for (i = [0:n - 1]) [(i + 1) % n, i, n + i, n + ((i + 1) % n)]]",
        "    ),",
        "    convexity = 8",
        "  );",
        "}",
    ])


def _profile_model(feats: dict) -> list[str]:
    pr = feats["profile"]
    axis = pr["axis"]
    drafted = pr.get("draft") is not None and axis == "Z"
    drafted_fillet = drafted and pr.get("fillet_r")
    if drafted_fillet:
        outer = "polygon(outline);"
    elif pr.get("fillet_r") and axis == "Z":
        # Expand, then shrink with a round join, then the same the other way.
        # The first pair rounds concave corners. The second rounds convex ones.
        # The straight edges stay on the sharp outline. Cutouts stay square.
        outer = (
            "offset(r=outline_fillet_r) // outer corners\n"
            "  offset(delta=-outline_fillet_r)\n"
            "    offset(r=-outline_fillet_r) // inner corners\n"
            "      offset(delta=outline_fillet_r)\n"
            "        polygon(outline);"
        )
    else:
        outer = "polygon(outline);"
    if pr["cutouts"]:
        cut_lines = ["difference() {", _indent(outer, 1)]
        for i in range(1, len(pr["cutouts"]) + 1):
            cut_lines.append(f"  polygon(cutout_{i});")
        cut_lines.append("}")
        profile_2d = "\n".join(cut_lines)
    else:
        profile_2d = outer
    if drafted_fillet:
        placed = "_drafted_fillet();"
    elif drafted:
        placed = "_drafted_outline();"
    elif axis == "Z":
        placed = "translate([0, 0, extrude_0])\n  linear_extrude(extrude_len)\n" + _indent(profile_2d, 2)
    elif axis == "Y":
        # outline is (x, z). rotate 90° about X turns +Y of the polygon into +Z
        # and the extrusion (local +Z) into -Y, starting from the far end.
        placed = ("translate([0, extrude_0 + extrude_len, 0])\n"
                  "  rotate([90, 0, 0])\n"
                  "    linear_extrude(extrude_len)\n" + _indent(profile_2d, 3))
    else:
        # outline is (y, z), extruded along +X
        placed = ("translate([extrude_0, 0, 0])\n"
                  "  rotate([90, 0, 90])\n"
                  "    linear_extrude(extrude_len)\n" + _indent(profile_2d, 3))
    holes = []
    heights = []
    for i, hole in enumerate(feats["holes"], 1):
        n = f"hole_{i}"
        start, length = profile_hole_cutter(hole, n, "openscad")
        holes.append(_side_cylinder(n, hole, f"{n}_d", start, length))
        tip = profile_tip_exprs(hole, n, "openscad")
        if tip is not None:
            height, tstart, tlen, r1, r2 = tip
            heights.append(f"{n}_tip_h = {height};")
            point = axis_point_expr(hole["axis"], n, tstart)
            holes.append(
                f"translate([{point}])\n"
                f"  rotate({openscad_axis_rotate(hole['axis'])})\n"
                f"    cylinder(h={tlen}, r1={r1}, r2={r2});"
            )
        if "cbore_d" in hole:
            c0, clen = profile_cbore_cutter(hole, n, "openscad")
            holes.append(_side_cylinder(n, hole, f"{n}_cbore_d", c0, clen))
        csk = profile_csk_exprs(hole, n, "openscad")
        if csk is not None:
            height, cstart, clen, r1, r2 = csk
            heights.append(f"{n}_csk_h = {height};")
            point = axis_point_expr(hole["axis"], n, cstart)
            holes.append(
                f"translate([{point}])\n"
                f"  rotate({openscad_axis_rotate(hole['axis'])})\n"
                f"    cylinder(h={clen}, r1={r1}, r2={r2});"
            )
    bosses = []
    for i, boss in enumerate(feats.get("bosses") or [], 1):
        n = f"boss_{i}"
        if boss.get("axis", "Z") != "Z":
            bosses.append(side_boss_solid(n, boss, "openscad"))
            cut = side_boss_hole_cut(n, boss, "openscad")
            if cut:
                holes.append(cut)
            continue
        if boss.get("from", 1) < 0:
            z = boss_base_z(n, boss, "openscad")
            if "top_d" in boss:
                low, high = boss_frustum_ends(n, "openscad")
                bosses.append(
                    f"translate([{n}_x, {n}_y, {z}])\n"
                    f"  cylinder(h={n}_h, d1={low}, d2={high});"
                )
                if "top_r" in boss:
                    # side < 0 keeps the round on the low free end. side > 0
                    # moves the boss, and the round, onto the top face.
                    z_center = (
                        f"({n}_side < 0 ? extrude_0 + {n}_side * {n}_h + {n}_top_r"
                        f" : extrude_0 + extrude_len + {n}_h - {n}_top_r)"
                    )
                    holes.append(frustum_top_round_scad(
                        n, "0", True, z_center=z_center,
                        flip_expr=f"{n}_side < 0 ? [180, 0, 0] : [0, 0, 0]"))
            else:
                bosses.append(
                    f"translate([{n}_x, {n}_y, {z}])\n"
                    f"  cylinder(h={n}_h, d={n}_d);"
                )
            continue
        if "top_d" in boss:
            bosses.append(
                f"translate([{n}_x, {n}_y, extrude_0 + extrude_len])\n"
                f"  cylinder(h={n}_h, d1={n}_d, d2={n}_top_d);"
            )
            if "top_r" in boss:
                holes.append(frustum_top_round_scad(
                    n, f"extrude_0 + extrude_len + {n}_h", True))
        else:
            bosses.append(
                f"translate([{n}_x, {n}_y, extrude_0 + extrude_len])\n"
                f"  cylinder(h={n}_h, d={n}_d);"
            )
    solids = [placed, *bosses]
    lines = ["// --- model ---"]
    if drafted_fillet:
        lines.append(_DRAFT_FILLET_FNS)
        lines.append(_drafted_fillet_module())
        lines.append("")
    elif drafted:
        lines.append(_DRAFT_FNS)
        lines.append(_drafted_module(pr["outline"]))
        lines.append("")
    if profile_has_side_boss(feats):
        lines.append(SIDE_WALL_SCAD)
        lines.append("")
    if profile_has_side_through_hole(feats):
        lines.append(SIDE_FAR_SCAD)
        lines.append("")
    lines.append("module mesh2cad_part() {")
    for height in heights:
        lines.append(f"  {height}")
    indent = 2 if holes else 1
    if holes:
        lines.append("  difference() {")
    if len(solids) == 1:
        lines.append(_indent(solids[0], indent))
    else:
        lines.append(f"{'  ' * indent}union() {{")
        for solid in solids:
            lines.append(_indent(solid, indent + 1))
        lines.append(f"{'  ' * indent}}}")
    if holes:
        for hole in holes:
            lines.append(_indent(hole, 2))
        lines.append("  }")
    lines += ["}", "", "mesh2cad_part();", ""]
    return lines


def _render_profile(feats: dict, tol: float, source: str | None) -> str:
    head = ["// Parametric OpenSCAD model generated by mesh2cad.",
            "//",
            f"// Source: {source}" if source else "// Edit the parameters below and re-render.",
            "// Units are the mesh units (usually mm). Render (F6), then export STL.",
            "//"]
    return "\n".join(head + _profile_param_lines(feats, tol) + [""] + _profile_model(feats))


def _render_bracket(feats: dict, tol: float, source: str | None) -> str:
    b = feats["bracket"]
    pts = bracket_profile_exprs(int(b["sx"]), int(b["sy"]))
    row_a = ", ".join(f"[{x}, {y}]" for x, y in pts[:3])
    row_b = ", ".join(f"[{x}, {y}]" for x, y in pts[3:])
    # Expand, then shrink with a round join, then the same the other way.
    # The first pair rounds the inner corner. The second rounds the outer
    # corners. The straight edges stay on the sharp outline.
    profile = (
        "offset(r=fillet_r) // outer corners\n"
        "  offset(delta=-fillet_r)\n"
        "    offset(r=-fillet_r) // inner corner\n"
        "      offset(delta=fillet_r)\n"
        f"        polygon([{row_a}, {row_b}]);"
    )
    placed = ("translate([base_x0, base_y0, base_z0])\n"
              "  linear_extrude(base_t)\n" + _indent(profile, 2))
    cuts = [openscad_pattern_cut(prefix, kind) for prefix, kind in iter_bracket_patterns(feats)]
    cuts.extend(
        f"translate([{name}_x, {name}_y, base_z0 - 1])\n"
        f"  cylinder(h=base_t + 2, d={name}_d);"
        for name, _hole in iter_bracket_holes(feats)
    )
    if cuts:
        lines = ["// --- model ---", "module mesh2cad_part() {", "  difference() {",
                 _indent(placed, 2)]
        for cut in cuts:
            lines.append(_indent(cut, 2))
        lines += ["  }", "}", "", "mesh2cad_part();", ""]
    else:
        lines = ["// --- model ---", "module mesh2cad_part() {", _indent(placed, 1),
                 "}", "", "mesh2cad_part();", ""]
    head = ["// Parametric OpenSCAD model generated by mesh2cad.",
            "//",
            f"// Source: {source}" if source else "// Edit the parameters below and re-render.",
            "// Units are the mesh units (usually mm). Render (F6), then export STL.",
            "//"]
    return "\n".join(head + _param_lines(bracket_parameters(feats, tol)) + [""] + lines)


def render(feats: dict, tol: float = 0.01, source: str | None = None) -> str:
    """Turn a feature dict into an OpenSCAD script with named parameters."""
    if "bracket" in feats:
        return _render_bracket(feats, tol, source)
    if "csg" in feats:
        from .csg import render_openscad
        return render_openscad(feats, tol, source)
    if "profile" in feats:
        return _render_profile(feats, tol, source)
    head = ["// Parametric OpenSCAD model generated by mesh2cad.",
            "//",
            f"// Source: {source}" if source else "// Edit the parameters below and re-render.",
            "// Units are the mesh units (usually mm). Render (F6), then export STL.",
            "//"]
    return "\n".join(head + _param_lines(named_parameters(feats, tol)) + [""] + _model(feats, tol))


def render_mesh(code: str, work: Path, timeout: float = 300.0) -> trimesh.Trimesh:
    """Render ``code`` with the OpenSCAD CLI and load the STL."""
    bin = openscad_bin()
    if not bin:
        raise FileNotFoundError("openscad is not on PATH")
    work.mkdir(parents=True, exist_ok=True)
    scad = work / "part.scad"
    stl = work / "part.stl"
    scad.write_text(code)
    proc = subprocess.run([bin, "-o", str(stl), str(scad)],
                          capture_output=True, text=True, timeout=timeout)
    err = (proc.stderr or proc.stdout or "").strip()
    if proc.returncode != 0 or not stl.is_file() or stl.stat().st_size == 0:
        tail = err.splitlines()[-1] if err else f"exit {proc.returncode}"
        raise RuntimeError(tail)
    out = trimesh.load(str(stl), force="mesh", process=True)
    if not isinstance(out, trimesh.Trimesh) or len(out.faces) == 0:
        raise RuntimeError("OpenSCAD wrote an empty mesh")
    if not out.is_watertight:
        raise RuntimeError("OpenSCAD mesh is not a closed solid")
    return out


def check(code: str, m: trimesh.Trimesh, work: Path, n: int = 4000) -> dict:
    """Render the script and measure how well it reproduces mesh ``m``."""
    out = render_mesh(code, work)
    dev = deviation(m, out, n=n)
    vm = abs(float(m.volume))
    vo = abs(float(out.volume))
    return {"max_deviation": float(dev["hausdorff"]),
            "hausdorff": float(dev["hausdorff"]),
            "rms": float(dev["rms"]),
            "volume_error_pct": float(100.0 * abs(vo - vm) / vm) if vm else float("inf")}


def to_openscad(m: trimesh.Trimesh, regions, tol: float, source: str | None = None,
                verify: bool = True) -> tuple[str, dict | None]:
    """Generate the script. When ``verify`` and ``openscad`` is installed, render
    it and raise :class:`Unsupported` if it does not reproduce the mesh.

    Returns ``(code, None)`` when OpenSCAD is not available: the script is
    still produced, and the caller reports it as unverified. A hole pattern
    is tried first. If that solid misses the deviation gate, the same part
    is written with one parameter set per hole.
    """
    attempts = list(pattern_attempts(recognize(m, regions, tol), tol))
    if not verify or openscad_bin() is None:
        return render(attempts[0], tol=tol, source=source), None
    last_problem = None
    try:
        with tempfile.TemporaryDirectory(prefix="mesh2cad-scad-") as d:
            work = Path(d)
            for i, feat in enumerate(attempts):
                code = render(feat, tol=tol, source=source)
                try:
                    q = check(code, m, work)
                except Exception as e:  # noqa: BLE001
                    if i == len(attempts) - 1:
                        raise Unsupported(f"generated script failed to render: {e}") from e
                    continue
                problem = deviation_problem(q, tol)
                if not problem:
                    return code, q
                last_problem = problem
    except Unsupported:
        raise
    raise Unsupported(last_problem)
