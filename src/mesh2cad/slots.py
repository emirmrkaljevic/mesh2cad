"""Straight obround (stadium) slots along Z, for the box vocabulary.

A slot is two round ends of one diameter and two straight walls between them.
``slot_N_len`` is the distance between the end centres, ``slot_N_w`` is the
width (that diameter), ``slot_N_x`` and ``slot_N_y`` are the centre, and
``slot_N_angle`` is the direction of the long axis in degrees. Axis-aligned
slots are 0 (along +X) and 90 (along +Y). Another angle is kept when the same
two ends and two walls still fit; the usual deviation gate decides whether
the script is written.

A through slot runs from the top face of the plate to the bottom face. A
blind slot opens on one of those faces and stops on a flat floor.
``slot_N_depth`` is the distance from the face it opens on to that floor.
A through slot has no ``slot_N_depth``. Ends of different diameters are not
one slot.

The round ends are often a partial cylinder. On a clean tessellation they are
a ring of flat facets instead, the same way a broken-out counterbore is. A
pair is claimed only when both ends and both walls agree, and either they
span the plate or they share one flat floor. Anything else is left alone, so
a rectangular opening stays a cutout and a round hole stays ``hole_N_*``.
"""
from __future__ import annotations

import math

import numpy as np

from .fit import Cylinder, Plane
from .segment import _partial_span, partial_arc_cylinders

_Z = np.array([0.0, 0.0, 1.0])


def _unit_plane(plane: Plane):
    raw = np.asarray(plane.normal, float)
    ln = float(np.linalg.norm(raw))
    if ln < 1e-12:
        return None
    return raw / ln, float(plane.d) / ln


def _plate_z(m, regions, tol: float):
    """``(zmin, ztop)`` from the horizontal faces, or None."""
    levels = []
    up_levels = []
    floor = max(0.012 * float(m.area), 2.0)
    for region in regions:
        surf = region.surface
        if not isinstance(surf, Plane) or region.area < floor:
            continue
        got = _unit_plane(surf)
        if got is None:
            continue
        normal, level = got
        if abs(float(normal[2])) < math.cos(math.radians(12.0)):
            continue
        levels.append(level / float(normal[2]))
        if float(m.face_normals[region.faces][:, 2].mean()) > 0:
            up_levels.append(levels[-1])
    if len(levels) < 2:
        return None
    z0, z1 = float(min(levels)), float(max(levels))
    if z1 - z0 <= max(8.0 * tol, 1.0):
        return None
    # A pad or a boss raises the highest face above the plate top. The plate
    # top is then the lowest top of a vertical side wall that stands on the
    # bottom and ends on an upward facing horizontal level. The floor of a
    # blind slot cut from the bottom faces down, so it is not a plate top.
    eps = max(6.0 * tol, 0.55)
    tops = []
    for region in regions:
        surf = region.surface
        if not isinstance(surf, Plane):
            continue
        got = _unit_plane(surf)
        if got is None:
            continue
        normal, _level = got
        if abs(float(normal[2])) > math.sin(math.radians(12.0)):
            continue
        verts = m.vertices[np.unique(m.faces[region.faces])]
        if float(verts[:, 2].min()) > z0 + eps:
            continue
        top = float(verts[:, 2].max())
        if top >= z1 - eps or top <= z0 + max(8.0 * tol, 1.0):
            continue
        if any(abs(top - lv) <= eps for lv in up_levels):
            tops.append(top)
    if tops:
        z1 = min(tops)
    return z0, z1


def _inward_bulge(m, faces, point, radius: float):
    """Unit direction from the axis toward the arc, when the wall faces the axis.

    None when the patch faces outward (a boss or a corner fillet) or the arc
    has no clear side.
    """
    centres = m.triangles_center[faces]
    radial = centres - np.asarray(point, float)
    radial[:, 2] = 0.0
    norm = np.linalg.norm(radial, axis=1)
    ok = norm > max(0.15 * radius, 1e-4)
    if int(ok.sum()) < 6:
        return None
    dirs = radial[ok] / norm[ok, None]
    facing = float(np.median(np.sum(m.face_normals[faces][ok] * dirs, axis=1)))
    if facing > -0.2:
        return None
    bulge = dirs.mean(axis=0)[:2]
    scale = float(np.linalg.norm(bulge))
    if scale < 0.12:
        return None
    return bulge / scale


def _as_cap(m, region, tol: float, z0: float, z1: float, owners: dict, full_span: bool = True,
            deep_bottom: bool = False):
    """One round end, or None.

    ``full_span`` keeps a through slot, which has to meet both faces of the
    plate. A blind end meets one face and stops on the floor.
    """
    surf = region.surface
    if not isinstance(surf, Cylinder) or surf.radius <= max(2.0 * tol, 0.3):
        return None
    axis = np.asarray(surf.axis, float)
    axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
    if abs(abs(float(axis @ _Z)) - 1.0) > math.sin(math.radians(12.0)):
        return None
    faces = np.asarray(region.faces, int)
    span = _partial_span(m, surf, faces)
    if span is None or not math.radians(70.0) <= float(span) <= math.radians(250.0):
        return None
    point = np.asarray(surf.point, float)
    bulge = _inward_bulge(m, faces, point, float(surf.radius))
    if bulge is None:
        return None
    verts = m.vertices[np.unique(m.faces[faces])]
    zlo = float(verts[:, 2].min())
    zhi = float(verts[:, 2].max())
    zeps = max(6.0 * tol, 0.55)
    touches_lo = zlo <= z0 + zeps
    touches_hi = zhi >= z1 - zeps
    if full_span:
        if not touches_lo or not touches_hi:
            return None
    elif deep_bottom:
        if not (touches_lo and zhi > z1 + zeps and zhi - zlo > max(8.0 * tol, 1.0)):
            return None
    elif touches_lo == touches_hi or zhi - zlo <= max(8.0 * tol, 1.0):
        return None
    src, planes = set(), set()
    for face in faces:
        owner = owners.get(int(face))
        if owner is None:
            continue
        if owner is region and isinstance(surf, Cylinder):
            src.add(id(owner))
        elif isinstance(owner.surface, Plane):
            planes.add(id(owner))
        elif isinstance(owner.surface, Cylinder):
            src.add(id(owner))
    cap = {
        "x": float(point[0]),
        "y": float(point[1]),
        "r": float(surf.radius),
        "bulge": bulge,
        "faces": faces,
        "area": float(region.area) if region.area else float(m.area_faces[faces].sum()),
        "src": src,
        "planes": planes,
    }
    cap["zhi"] = zhi
    if not full_span:
        cap["zlo"] = zlo
        cap["from"] = 1 if touches_hi and not deep_bottom else -1
    return cap


def _owners(regions) -> dict:
    out = {}
    for region in regions:
        for face in np.asarray(region.faces, int).ravel():
            out[int(face)] = region
    return out


def _merge_caps(caps: list[dict], tol: float) -> list[dict]:
    """Coaxial fragments of one end, area-weighted."""
    gtol = max(5.0 * tol, 0.45)
    rtol = max(4.0 * tol, 0.35)
    groups: list[dict] = []
    for cap in caps:
        for group in groups:
            if abs(cap["r"] - group["r"]) > rtol:
                continue
            if math.hypot(cap["x"] - group["x"], cap["y"] - group["y"]) > gtol:
                continue
            if ("from" in cap or "from" in group) and cap.get("from") != group.get("from"):
                continue
            weight = group["area"] + cap["area"]
            group["x"] = (group["x"] * group["area"] + cap["x"] * cap["area"]) / weight
            group["y"] = (group["y"] * group["area"] + cap["y"] * cap["area"]) / weight
            group["r"] = (group["r"] * group["area"] + cap["r"] * cap["area"]) / weight
            group["bulge"] = group["bulge"] * group["area"] + cap["bulge"] * cap["area"]
            scale = float(np.linalg.norm(group["bulge"]))
            if scale > 1e-9:
                group["bulge"] = group["bulge"] / scale
            group["area"] = weight
            group["faces"] = np.concatenate([group["faces"], cap["faces"]])
            group["src"] |= cap["src"]
            group["planes"] |= cap["planes"]
            if "zhi" in cap:
                group["zhi"] = max(group.get("zhi", cap["zhi"]), cap["zhi"])
            if "zlo" in cap:
                group["zlo"] = min(group["zlo"], cap["zlo"])
            break
        else:
            fresh = {
                "x": cap["x"], "y": cap["y"], "r": cap["r"],
                "bulge": np.asarray(cap["bulge"], float),
                "faces": cap["faces"], "area": cap["area"],
                "src": set(cap["src"]), "planes": set(cap["planes"]),
            }
            if "zhi" in cap:
                fresh["zhi"] = cap["zhi"]
            if "from" in cap:
                fresh["from"] = cap["from"]
                fresh["zlo"] = cap["zlo"]
            groups.append(fresh)
    return groups


def _caps(m, regions, tol: float, z0: float, z1: float, full_span: bool = True,
          deep_bottom: bool = False) -> list[dict]:
    owners = _owners(regions)
    found = []
    for region in regions:
        cap = _as_cap(m, region, tol, z0, z1, owners, full_span, deep_bottom)
        if cap is not None and cap["src"]:
            found.append(cap)
    if len(found) < 2:
        for arc in partial_arc_cylinders(m, regions, tol):
            cap = _as_cap(m, arc, tol, z0, z1, owners, full_span, deep_bottom)
            if cap is not None:
                found.append(cap)
    return _merge_caps(found, tol)


def _wall_candidates(m, regions, direction, perp, mid, radius: float, tol: float):
    eps = max(4.0 * tol, 0.4)
    out = []
    for region in regions:
        surf = region.surface
        if not isinstance(surf, Plane) or region.area < max(6.0 * tol, 1.5):
            continue
        got = _unit_plane(surf)
        if got is None:
            continue
        normal, level = got
        if abs(float(normal[2])) > math.sin(math.radians(18.0)):
            continue
        horiz = np.array([normal[0], normal[1]], float)
        scale = float(np.linalg.norm(horiz))
        if scale < 0.8:
            continue
        horiz /= scale
        if abs(float(horiz @ direction)) > math.sin(math.radians(20.0)):
            continue
        if float(horiz @ perp) < 0.0:
            horiz = -horiz
            level = -level
            normal = -normal
        sep = float(horiz @ mid - level)
        if abs(abs(sep) - radius) > eps:
            continue
        verts = m.vertices[np.unique(m.faces[region.faces])]
        out.append({
            "sep": sep,
            "area": float(region.area),
            "region": region,
            "verts": verts,
        })
    return out


def _cluster_walls(cands, tol: float):
    if not cands:
        return []
    eps = max(4.0 * tol, 0.4)
    ordered = sorted(cands, key=lambda c: c["sep"])
    groups = []
    for cand in ordered:
        if groups and abs(cand["sep"] - groups[-1]["sep"]) <= eps:
            group = groups[-1]
            n = group["n"] + 1
            group["sep"] = (group["sep"] * group["n"] + cand["sep"]) / n
            group["n"] = n
            group["area"] += cand["area"]
            group["regions"].append(cand["region"])
            group["verts"].append(cand["verts"])
        else:
            groups.append({
                "sep": float(cand["sep"]),
                "n": 1,
                "area": float(cand["area"]),
                "regions": [cand["region"]],
                "verts": [cand["verts"]],
            })
    return groups


def _wall_ok(group, direction, mid, length: float, radius: float, z0: float, z1: float, tol: float,
             z_lo: float | None = None, z_hi: float | None = None) -> bool:
    verts = np.vstack(group["verts"])
    along = (verts[:, 0] - mid[0]) * direction[0] + (verts[:, 1] - mid[1]) * direction[1]
    lo, hi = np.percentile(along, [2.0, 98.0])
    margin = max(0.9 * radius, 1.0)
    half = 0.5 * length
    if float(lo) < -half - margin or float(hi) > half + margin:
        return False
    if float(hi - lo) < 0.45 * length:
        return False
    lo_z = z0 if z_lo is None else float(z_lo)
    hi_z = z1 if z_hi is None else float(z_hi)
    thick = hi_z - lo_z
    if thick <= 0.0 or group["area"] < 0.22 * length * thick:
        return False
    zeps = max(6.0 * tol, 0.6)
    if float(verts[:, 2].min()) > lo_z + zeps or float(verts[:, 2].max()) < hi_z - zeps:
        return False
    return True


def _pair(m, a: dict, b: dict, regions, z0: float, z1: float, tol: float,
          z_lo: float | None = None, z_hi: float | None = None):
    dx, dy = b["x"] - a["x"], b["y"] - a["y"]
    length = float(math.hypot(dx, dy))
    radius = 0.5 * (a["r"] + b["r"])
    if length < max(1.0, 3.0 * tol):
        return None
    if abs(a["r"] - b["r"]) > max(4.0 * tol, 0.4):
        return None
    direction = np.array([dx / length, dy / length], float)
    # The arc sits on the outer side, so each bulge points away from the other end.
    if float(a["bulge"] @ direction) > -0.15:
        return None
    if float(b["bulge"] @ -direction) > -0.15:
        return None
    # Undirected: keep the axis in [0, 180) so a slot along -X is angle 0.
    if direction[0] < 0.0 or (abs(direction[0]) < 1e-9 and direction[1] < 0.0):
        direction = -direction
        a, b = b, a
        dx, dy = -dx, -dy
    perp = np.array([-direction[1], direction[0]], float)
    mid = np.array([(a["x"] + b["x"]) / 2.0, (a["y"] + b["y"]) / 2.0], float)
    groups = _cluster_walls(_wall_candidates(m, regions, direction, perp, mid, radius, tol), tol)
    pos = [g for g in groups if g["sep"] >= 0.0 and _wall_ok(
        g, direction, mid, length, radius, z0, z1, tol, z_lo, z_hi)]
    neg = [g for g in groups if g["sep"] < 0.0 and _wall_ok(
        g, direction, mid, length, radius, z0, z1, tol, z_lo, z_hi)]
    if not pos or not neg:
        return None
    right = min(pos, key=lambda g: abs(g["sep"] - radius))
    left = min(neg, key=lambda g: abs(-g["sep"] - radius))
    eps = max(4.0 * tol, 0.4)
    if abs(right["sep"] - radius) > eps or abs(-left["sep"] - radius) > eps:
        return None
    width = float(right["sep"] - left["sep"])
    if abs(width - 2.0 * radius) > max(6.0 * tol, 0.5):
        return None
    angle = math.degrees(math.atan2(float(direction[1]), float(direction[0])))
    if angle < 0.0:
        angle += 180.0
    if angle >= 180.0 - 1e-6:
        angle = 0.0
    # Snap to the axis when the ends already share a coordinate. A few tenths
    # of a millimetre of noise must not turn a horizontal slot into 1 degree,
    # and a real diagonal is left at the angle the ends measured.
    lateral = abs(float(a["y"] - b["y"])) if abs(dx) >= abs(dy) else abs(float(a["x"] - b["x"]))
    move = 0.5 * lateral
    if move <= max(2.0 * tol, 0.05) and lateral <= max(4.0 * tol, 0.25):
        if abs(dx) >= abs(dy):
            angle = 0.0
            length = abs(float(a["x"] - b["x"]))
        else:
            angle = 90.0
            length = abs(float(a["y"] - b["y"]))
    if length < max(1.0, 3.0 * tol):
        return None
    walls = right["regions"] + left["regions"]
    residual = abs(right["sep"] - radius) + abs(-left["sep"] - radius) + abs(a["r"] - b["r"])
    return {
        "len": float(length),
        "w": float(width),
        "x": float(mid[0]),
        "y": float(mid[1]),
        "angle": float(angle),
        "_residual": float(residual),
        "_caps": (a, b),
        "_walls": walls,
    }


def _nearby_planes(m, regions, cap: dict, tol: float) -> set[int]:
    """Facet planes of this end that the arc fit did not already consume.

    The tangent slivers where the semicircle meets the straight wall are still
    planes, and they are not axis-aligned. They belong to the end.
    """
    cyl = Cylinder(
        np.array([0.0, 0.0, 1.0]),
        np.array([cap["x"], cap["y"], 0.0]),
        float(cap["r"]),
    )
    thr = max(4.0 * tol, 0.15)
    cap_area = math.pi * float(cap["r"]) * max(float(cap.get("span_h", 1.0)), 1.0)
    found = set()
    for region in regions:
        if not isinstance(region.surface, Plane):
            continue
        if id(region) in cap["planes"]:
            found.add(id(region))
            continue
        if region.area > max(4.0 * cap_area, 80.0):
            continue
        verts = m.vertices[np.unique(m.faces[region.faces])]
        if len(verts) < 3:
            continue
        centre = verts.mean(axis=0)
        if math.hypot(float(centre[0] - cap["x"]), float(centre[1] - cap["y"])) > 1.35 * float(cap["r"]):
            continue
        if float(np.percentile(cyl.distance(verts), 90)) <= thr:
            found.add(id(region))
    return found


def _take_pairs(pairs) -> list[dict]:
    """Greedy claim. A cap or a wall belongs to one slot."""
    pairs = sorted(pairs, key=lambda p: (p["_residual"], p["y"], p["x"]))
    used_caps: set[int] = set()
    used_walls: set[int] = set()
    chosen = []
    for pair in pairs:
        cap_ids = {id(pair["_caps"][0]), id(pair["_caps"][1])}
        wall_ids = {id(r) for r in pair["_walls"]}
        if cap_ids & used_caps or wall_ids & used_walls:
            continue
        used_caps |= cap_ids
        used_walls |= wall_ids
        chosen.append(pair)
    return chosen


def _blind_span(a: dict, b: dict, z0: float, z1: float, tol: float, deep_bottom: bool = False):
    """``(z_lo, z_hi, opening)`` when both ends open on the same face.

    ``opening`` is 1 on the top face and -1 on the bottom face. None when
    the two ends do not share a floor.
    """
    if a.get("from") is None or a.get("from") != b.get("from"):
        return None
    opening = int(a["from"])
    slack = max(6.0 * tol, 0.8)
    face = max(6.0 * tol, 0.55)
    if opening > 0:
        if abs(float(a["zlo"]) - float(b["zlo"])) > slack:
            return None
        inner = min(float(a["zlo"]), float(b["zlo"]))
        if inner <= z0 + face:
            return None
        # The ends stop on the face the slot opens on. That is the plate top,
        # or the top of a pad when the slot is drilled from a pad.
        top = max(float(a["zhi"]), float(b["zhi"]))
        if top <= z1 + max(6.0 * tol, 0.55):
            # Noise lifts a few cap vertices above the plate top.
            top = z1
        return inner, top, opening
    if abs(float(a["zhi"]) - float(b["zhi"])) > slack:
        return None
    inner = max(float(a["zhi"]), float(b["zhi"]))
    if deep_bottom:
        if inner <= z1 + face:
            return None
    elif inner >= z1 - face:
        return None
    return z0, inner, opening


def _in_stadium(x, y, mid, direction, length, radius, margin) -> bool:
    dx = float(x) - float(mid[0])
    dy = float(y) - float(mid[1])
    u = dx * float(direction[0]) + dy * float(direction[1])
    v = -dx * float(direction[1]) + dy * float(direction[0])
    limit = float(radius) + float(margin)
    half = 0.5 * float(length)
    if abs(v) <= limit and abs(u) <= half:
        return True
    return math.hypot(u - half, v) <= limit or math.hypot(u + half, v) <= limit


def _blind_floor(m, regions, mid, direction, length, radius, opening, inner_z, tol):
    """The flat floor of a blind slot, or None.

    A top opening has an upward floor. A bottom opening has a downward one.
    The patch sits on the stadium, at the inner end of the walls.
    """
    want = 1.0 if opening > 0 else -1.0
    zeps = max(6.0 * tol, 0.55)
    stadium = float(length) * (2.0 * float(radius)) + math.pi * float(radius) ** 2
    margin = max(4.0 * tol, 0.45)
    found = []
    for region in regions:
        surf = region.surface
        if not isinstance(surf, Plane) or region.area < max(6.0 * tol, 1.5):
            continue
        got = _unit_plane(surf)
        if got is None:
            continue
        normal, level = got
        if float(normal[2]) * want < math.cos(math.radians(12.0)):
            continue
        z = level / float(normal[2])
        if abs(z - float(inner_z)) > zeps:
            continue
        if region.area > 2.4 * stadium:
            continue
        verts = m.vertices[np.unique(m.faces[region.faces])]
        if len(verts) < 3:
            continue
        inside = sum(
            1 for p in verts
            if _in_stadium(p[0], p[1], mid, direction, length, radius, margin)
        )
        if inside < 0.75 * len(verts):
            continue
        found.append((region, z, float(region.area)))
    if not found:
        return None
    area = sum(item[2] for item in found)
    if area < 0.5 * stadium:
        return None
    z = sum(item[1] * item[2] for item in found) / area
    return {"regions": [item[0] for item in found], "z": float(z)}


def _blind_pairs(m, caps, regions, z0, z1, tol, deep_bottom=False, top=None):
    """Blind pairs. ``depth`` is measured from the face the slot opens on."""
    gap = max(4.0 * tol, 0.2)
    thick = z1 - z0
    pairs = []
    for i in range(len(caps)):
        for j in range(i + 1, len(caps)):
            span = _blind_span(caps[i], caps[j], z0, z1, tol, deep_bottom=deep_bottom)
            if span is None:
                continue
            z_lo, z_hi, opening = span
            got = _pair(m, caps[i], caps[j], regions, z0, z1, tol, z_lo=z_lo, z_hi=z_hi)
            if got is None:
                continue
            ang = math.radians(float(got["angle"]))
            direction = np.array([math.cos(ang), math.sin(ang)], float)
            mid = np.array([got["x"], got["y"]], float)
            inner = z_lo if opening > 0 else z_hi
            floor = _blind_floor(
                m, regions, mid, direction, float(got["len"]), float(got["w"]) / 2.0,
                opening, inner, tol,
            )
            if floor is None:
                continue
            if opening > 0:
                depth = z_hi - float(floor["z"])
                span_h = z_hi - z0
            else:
                depth = float(floor["z"]) - z0
                span_h = thick
                if deep_bottom:
                    span_h = float(top) - z0
            if not gap < depth < span_h - gap:
                continue
            if deep_bottom:
                got["_bottom_in_pad"] = True
            if opening > 0 and z_hi > z1 + max(6.0 * tol, 0.55):
                # Opens on a face above the plate top, a pad. Resolved later.
                got["_open_z"] = float(z_hi)
            got["depth"] = float(depth)
            got["from"] = opening
            got["_floor"] = floor["regions"]
            pairs.append(got)
    return pairs


def find_obround_slots(m, regions, tol: float):
    """``(slots, exempt_plane_ids, cap_cylinder_ids)``.

    ``slots`` is a list of ``len, w, x, y, angle``, plus ``depth`` and
    ``from`` when the slot is blind. ``from`` is 1 on the top face and -1
    on the bottom face. The id sets are empty when nothing was claimed.
    """
    span = _plate_z(m, regions, tol)
    if span is None:
        return [], set(), set()
    z0, z1 = span
    caps = _caps(m, regions, tol, z0, z1)
    pairs = []
    if len(caps) >= 2:
        for i in range(len(caps)):
            for j in range(i + 1, len(caps)):
                got = _pair(m, caps[i], caps[j], regions, z0, z1, tol)
                if got is not None:
                    pairs.append(got)
    chosen = _take_pairs(pairs)
    used_walls = {id(r) for pair in chosen for r in pair["_walls"]}
    blind_regions = [r for r in regions if id(r) not in used_walls]
    blind_caps = _caps(m, regions, tol, z0, z1, full_span=False)
    if len(blind_caps) >= 2:
        chosen.extend(_take_pairs(_blind_pairs(m, blind_caps, blind_regions, z0, z1, tol)))
    # Include walls claimed as through slots: a blind slot into a pad has the same walls.
    deep_caps = _caps(m, regions, tol, z0, z1, full_span=False, deep_bottom=True)
    if len(deep_caps) >= 2:
        blind_walls = {id(r) for pair in chosen if "depth" in pair for r in pair["_walls"]}
        rest = [r for r in regions if id(r) not in blind_walls]
        highest = float(m.bounds[1][2])
        deep = _take_pairs(_blind_pairs(m, deep_caps, rest, z0, z1, tol,
                                        deep_bottom=True, top=highest))
        for pair in deep:
            matches = [
                i for i, old in enumerate(chosen)
                if math.hypot(float(pair["x"]) - float(old["x"]), float(pair["y"]) - float(old["y"]))
                <= max(4.0 * tol, 0.45)
            ]
            if not matches:
                chosen.append(pair)
                continue
            # The first pass also sees the walls of this slot, because they
            # start on the bottom and reach above the plate. A closed floor
            # means it is a blind slot, not a through slot.
            i = matches[0]
            if len(matches) == 1 and "depth" not in chosen[i]:
                chosen[i] = pair
    if not chosen:
        return [], set(), set()
    exempt: set[int] = set()
    cyl_ids: set[int] = set()
    slots = []
    for pair in chosen:
        for cap in pair["_caps"]:
            cyl_ids |= cap["src"]
            exempt |= cap["planes"]
            exempt |= _nearby_planes(m, regions, cap, tol)
        exempt |= {id(r) for r in pair["_walls"]}
        for region in pair.get("_floor") or ():
            exempt.add(id(region))
        item = {
            "len": pair["len"],
            "w": pair["w"],
            "x": pair["x"],
            "y": pair["y"],
            "angle": pair["angle"],
        }
        if "depth" in pair:
            item["depth"] = pair["depth"]
            item["from"] = pair["from"]
        if pair.get("_bottom_in_pad"):
            item["_bottom_in_pad"] = True
        if "_open_z" in pair:
            item["_open_z"] = pair["_open_z"]
        elif "depth" not in pair:
            top = max(float(cap["zhi"]) for cap in pair["_caps"])
            if top > z1 + max(6.0 * tol, 0.55):
                # Through slot that leaves through the top of a pad.
                item["_open_z"] = top
        slots.append(item)
    slots.sort(key=lambda s: (s["y"], s["x"], s["angle"], s["w"]))
    return slots, exempt, cyl_ids


def _slot_cut_span(name: str, slot: dict | None):
    """``(z_origin, height)`` expressions for one slot cutter.

    A through slot starts 1 mm under the plate and runs ``base_t + 2``.
    A blind slot is ``name_depth + 1`` long, so it stops on the floor and
    sticks out 1 mm past the face it opens on.
    """
    if slot and "depth" in slot:
        height = f"{name}_depth + 1"
        if slot.get("from", 1) < 0:
            return "base_z0 - 1", height
        if slot.get("from_pad"):
            return f"top + pad_{slot['from_pad']}_h - {name}_depth", height
        return f"top - {name}_depth", height
    if slot and slot.get("through_pad"):
        return "base_z0 - 1", f"base_t + pad_{slot['through_pad']}_h + 2"
    return "base_z0 - 1", "base_t + 2"


def cadquery_slot_cut(name: str, slot: dict | None = None) -> str:
    """One obround cut. CadQuery's ``slot2D`` length is end to end.

    End to end is the centre distance plus the width, so ``name_len`` stays
    the distance between the end centres.
    """
    z, height = _slot_cut_span(name, slot)
    return (
        f"result = result.cut(cq.Workplane(\"XY\", origin=({name}_x, {name}_y, {z}))"
        f".slot2D({name}_len + {name}_w, {name}_w, {name}_angle).extrude({height}))"
    )


def openscad_slot_cut(name: str, slot: dict | None = None) -> str:
    """Hull of the two end cylinders. ``name_len`` is the centre distance."""
    z, height = _slot_cut_span(name, slot)
    return (
        f"hull() {{\n"
        f"  translate([{name}_x - {name}_len / 2 * cos({name}_angle),\n"
        f"             {name}_y - {name}_len / 2 * sin({name}_angle),\n"
        f"             {z}])\n"
        f"    cylinder(h={height}, d={name}_w);\n"
        f"  translate([{name}_x + {name}_len / 2 * cos({name}_angle),\n"
        f"             {name}_y + {name}_len / 2 * sin({name}_angle),\n"
        f"             {z}])\n"
        f"    cylinder(h={height}, d={name}_w);\n"
        f"}}"
    )


FREECAD_SLOT_FN = '''
def _slot(length, width, angle, x, y, z0, height):
    """Obround cutter. ``length`` is the distance between the end centers."""
    ang = math.radians(angle)
    dx = length / 2.0 * math.cos(ang)
    dy = length / 2.0 * math.sin(ang)
    px = -width / 2.0 * math.sin(ang)
    py = width / 2.0 * math.cos(ang)
    pts = [
        App.Vector(x - dx + px, y - dy + py, z0),
        App.Vector(x + dx + px, y + dy + py, z0),
        App.Vector(x + dx - px, y + dy - py, z0),
        App.Vector(x - dx - px, y - dy - py, z0),
    ]
    area = 0.0
    for i, p in enumerate(pts):
        q = pts[(i + 1) % len(pts)]
        area += p.x * q.y - q.x * p.y
    if area < 0.0:
        pts.reverse()
    pts.append(pts[0])
    bar = Part.Face(Part.makePolygon(pts)).extrude(App.Vector(0, 0, height))
    c1 = Part.makeCylinder(width / 2.0, height, App.Vector(x - dx, y - dy, z0), App.Vector(0, 0, 1))
    c2 = Part.makeCylinder(width / 2.0, height, App.Vector(x + dx, y + dy, z0), App.Vector(0, 0, 1))
    return c1.fuse(c2).fuse(bar)
'''.strip("\n")


def freecad_slot_cut(name: str, slot: dict | None = None) -> str:
    z, height = _slot_cut_span(name, slot)
    return (
        f"result = result.cut(_slot({name}_len, {name}_w, {name}_angle, "
        f"{name}_x, {name}_y, {z}, {height}))"
    )
