"""Straight extrusions of a 2D outline, for parametric CadQuery and OpenSCAD.

A part qualifies when it is a prism along X, Y, or Z: two end caps, side
walls parallel to that axis, optional polygonal through-openings in the
outline, and optional round through-holes. A Z extrusion may instead have
every side wall drafted by one angle (``extrude_draft``). A through-hole along the
extrusion may be counterbored. On a Z extrusion a vertical through-hole may
also be countersunk, opening on the top or the bottom face (``hole_N_csk_d``,
``hole_N_csk_angle``), including a 45 degree mouth, which is a 90 degree
countersink. A Z extrusion may also carry round bosses on its top face
(``boss_N_d``, ``boss_N_h``, ``boss_N_x``, ``boss_N_y``) or on its bottom
face. A bottom boss points along -Z. ``boss_N_side`` is -1 for that boss and
1 moves it onto the top face. A round boss on a flat vertical side
wall, with its axis along X or Y and the circle inside that wall, uses
``boss_N_d``, ``boss_N_h``, ``boss_N_z``, the in-wall coordinate
(``boss_N_y`` on an X wall, ``boss_N_x`` on a Y wall), and ``boss_N_dir``
(1 along +X, -1 along -X, 2 along +Y, -2 along -Y). A cone frustum on that
wall, base on the wall and flat free end, adds ``boss_N_top_d`` (the free
end). ``boss_N_d`` stays the diameter at the wall. A round hole coaxial
with that boss, opening on the end face, is ``boss_N_hole_d``. A blind hole
adds ``boss_N_hole_depth``, measured from that face. A through hole has no
depth: it passes through the boss and the wall. The hole has to stay inside
the smaller end. A cone frustum whose
axis is Z, standing on the top face or hanging from the bottom face, and
ending on a plane perpendicular to Z, adds ``boss_N_top_d`` (the free end).
``boss_N_d`` stays the diameter at the face. A straight boss does not grow
``boss_N_top_d``. A flat-bottom hole whose circle lies inside one of those
bosses, opening on the free end, keeps ``hole_N_d`` and adds
``hole_N_depth``, measured from that end. The floor may sit inside the boss
or inside the plate. The same names cover a flat blind hole that opens on
the plate bottom and stops inside a top boss, straight or a frustum: the
circle lies inside that boss, and ``hole_N_depth`` is measured from the
bottom face to the flat floor. The floor sits above the plate top and short
of the free end. The cutter starts 1 mm past the bottom face, the same
placement as any other bottom-opening blind hole. The same names cover a
flat blind hole that opens on the plate top and stops inside a bottom boss
(``boss_N_side`` -1), straight or a frustum. ``hole_N_depth`` is measured
from the top face down to the flat floor. The floor sits below the plate
bottom and short of the free end. The cutter starts at the mouth minus
``hole_N_depth`` and is ``hole_N_depth + 1`` long, so it sticks out 1 mm
past the top face, the same placement as any other top-opening blind hole.
A drill point on either floor, or on a blind hole that opens on the top or
bottom face of the extrusion, adds ``hole_N_tip_angle`` (the included angle,
degrees). ``hole_N_depth`` stays the cylindrical part. A cone on the inner
end that does not close to a point stays refused.
When every
vertical corner of a Z extrusion, convex and concave, shares one radius, that
radius is ``outline_fillet_r`` and ``outline`` stays the sharp polygon the
walls meet at. A single Z extrusion whose side walls are all planes at one
draft angle is ``extrude_draft`` (degrees, positive makes the top smaller).
``outline`` stays the bottom polygon. The top is that polygon offset inward
by ``extrude_len * tan(extrude_draft)``. The same outline may carry both: the
side walls are drafted planes and the vertical corners are cones, because the
round is drafted too. ``outline_fillet_r`` is then the radius at the bottom.
A 2D offset of that rounded outline moves convex radii to ``r - d`` and
concave radii to ``r + d``, with ``d`` the same offset. The outline vertices and the
extrusion length become named parameters. The box/pad vocabulary stays in
charge for parts it already explains; this module is the fallback.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
import trimesh

from .fit import Cone, Cylinder, Plane, Sphere, Torus, fit_principal_cylinder
from .parametric import (Segment, Unsupported, _boss_wall_radius, _loose_axis,
                         _nice, _plain_or_counterbore, _principal_axis, _snap,
                         frustum_end_major, real_taper)
from .segment import _angular_gap, _partial_span

# Right-handed profile coordinates, in the order stored in ``outline``.
# X extrusion: (y, z). Y extrusion: (x, z). Z extrusion: (x, y).
_PROFILE_AXES = {
    0: (np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])),
    1: (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])),
    2: (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])),
}
_AXIS_NAME = "XYZ"


class _Reject(Exception):
    """This extrusion axis does not fit. ``rank`` is how far recognition got."""

    def __init__(self, message: str, rank: int):
        super().__init__(message)
        self.rank = rank


def _unit(v):
    a = np.asarray(v, float)
    n = float(np.linalg.norm(a))
    if n < 1e-12:
        return a
    return a / n


def _attitude(normal, axis: int, ang_deg: float) -> str:
    c = abs(float(_unit(normal)[axis]))
    if c >= math.cos(math.radians(ang_deg)):
        return "cap"
    if c <= math.sin(math.radians(ang_deg)):
        return "wall"
    return "tilted"


def _plane_coord(pl: Plane, axis: int) -> float:
    n = _unit(pl.normal)
    return float(pl.d / n[axis])


def _plane_value_at(pl: Plane, axis: int, point) -> float:
    """Axis coordinate of ``pl`` at ``point``'s other coordinates.

    ``_plane_coord`` is where the plane meets the axis through the origin.
    A small end disk whose normal is a few degrees off meets that line away
    from the disk, and the boss then comes out short. The value at the boss
    axis is the end that was fitted.
    """
    n = _unit(pl.normal)
    comp = float(n[axis])
    if abs(comp) < 1e-9:
        return float("nan")
    point = np.asarray(point, float)
    return (float(pl.d) - float(n @ point) + comp * float(point[axis])) / comp


def _eps(tol: float, floor: float = 0.15) -> float:
    return max(6.0 * tol, floor)


def _min_area(m) -> float:
    return max(0.05, 1e-4 * float(m.area))


def _loops(mesh, face_ids) -> list[list[int]]:
    """Boundary loops of a set of triangles, as vertex-index rings."""
    counts: dict[tuple[int, int], int] = defaultdict(int)
    faces = mesh.faces
    tris = []
    for fi in face_ids:
        tri = faces[int(fi)]
        abc = (int(tri[0]), int(tri[1]), int(tri[2]))
        tris.append(abc)
        for a, b in ((abc[0], abc[1]), (abc[1], abc[2]), (abc[2], abc[0])):
            counts[(a, b) if a < b else (b, a)] += 1
    nxt: dict[int, list[int]] = defaultdict(list)
    for a, b, c in tris:
        for u, v in ((a, b), (b, c), (c, a)):
            if counts[(u, v) if u < v else (v, u)] == 1:
                nxt[u].append(v)
    pending = {u: set(vs) for u, vs in nxt.items()}
    loops = []
    for start in list(pending):
        while pending.get(start):
            loop = [start]
            cur = start
            guard = 0
            while pending.get(cur) and guard < 100000:
                guard += 1
                nb = pending[cur].pop()
                if not pending[cur]:
                    del pending[cur]
                if nb == start:
                    break
                loop.append(nb)
                cur = nb
            if len(loop) >= 3 and loop[0] != loop[-1]:
                loops.append(loop)
    return loops


def _project(pts, U, V):
    p = np.asarray(pts, float)
    return np.column_stack([p @ U, p @ V])


def _shoelace(pts) -> float:
    s = 0.0
    for i, (x1, y1) in enumerate(pts):
        x2, y2 = pts[(i + 1) % len(pts)]
        s += x1 * y2 - x2 * y1
    return 0.5 * s


def _ccw(pts):
    pts = [(float(p[0]), float(p[1])) for p in pts]
    if _shoelace(pts) < 0:
        pts = list(reversed(pts))
    k = min(range(len(pts)), key=lambda i: (pts[i][0], pts[i][1]))
    return pts[k:] + pts[:k]


def _drop_near(pts, tol):
    if len(pts) < 2:
        return pts
    out = [pts[0]]
    lim = max(2.0 * tol, 0.05)
    for p in pts[1:]:
        if math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) >= lim:
            out.append(p)
    if len(out) > 1 and math.hypot(out[0][0] - out[-1][0], out[0][1] - out[-1][1]) < lim:
        out.pop()
    return out


def _drop_collinear(pts, tol):
    pts = _drop_near(list(pts), tol)
    if len(pts) <= 3:
        return pts
    lim = max(4.0 * tol, 0.12)
    changed = True
    while changed and len(pts) > 3:
        changed = False
        n = len(pts)
        for i in range(n):
            a = np.asarray(pts[(i - 1) % n], float)
            b = np.asarray(pts[i], float)
            c = np.asarray(pts[(i + 1) % n], float)
            ac = c - a
            norm = float(np.linalg.norm(ac))
            if norm < 1e-9:
                dist = float(np.linalg.norm(b - a))
            else:
                dist = abs(float(ac[0] * (a[1] - b[1]) - ac[1] * (a[0] - b[0]))) / norm
            if dist <= lim:
                del pts[i]
                changed = True
                break
    return pts


def _wall_line(pl: Plane, U, V, height=None):
    """Profile line of a wall. ``height`` is the extrusion-axis coordinate.

    A vertical wall has the same line at every height. A drafted wall moves
    inward (or outward) as the height changes, so the line is taken at
    ``height``.
    """
    n = _unit(pl.normal)
    a, b = float(n @ U), float(n @ V)
    norm = math.hypot(a, b)
    if norm < 1e-8:
        return None
    c = float(pl.d)
    if height is not None:
        axis = np.cross(U, V)
        c -= float(height) * float(n @ axis)
    return (a / norm, b / norm, c / norm)


def _segments_cross(a, b, c, d) -> bool:
    """True when the open segments ab and cd cross."""
    abx, aby = b[0] - a[0], b[1] - a[1]
    cdx, cdy = d[0] - c[0], d[1] - c[1]
    den = abx * cdy - aby * cdx
    if abs(den) < 1e-12:
        return False
    t = ((c[0] - a[0]) * cdy - (c[1] - a[1]) * cdx) / den
    u = ((c[0] - a[0]) * aby - (c[1] - a[1]) * abx) / den
    return 1e-8 < t < 1.0 - 1e-8 and 1e-8 < u < 1.0 - 1e-8


def _self_intersects(pts) -> bool:
    n = len(pts)
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        for j in range(i + 1, n):
            if j == i or (j + 1) % n == i or (i + 1) % n == j:
                continue
            if _segments_cross(a, b, pts[j], pts[(j + 1) % n]):
                return True
    return False


def offset_polygon(pts, dist: float):
    """Offset a closed outline. Positive ``dist`` moves every edge inward.

    The corners are the intersections of the neighbouring offset edges. None
    when an edge flips or vanishes, the area collapses, or the result crosses
    itself.
    """
    pts = [(float(p[0]), float(p[1])) for p in pts]
    if len(pts) < 3:
        return None
    if _shoelace(pts) < 0.0:
        pts = list(reversed(pts))
    n = len(pts)
    out = []
    for i in range(n):
        ax, ay = pts[(i - 1) % n]
        bx, by = pts[i]
        cx, cy = pts[(i + 1) % n]
        d1x, d1y = bx - ax, by - ay
        d2x, d2y = cx - bx, cy - by
        n1 = math.hypot(d1x, d1y)
        n2 = math.hypot(d2x, d2y)
        if n1 < 1e-9 or n2 < 1e-9:
            return None
        p1x = bx + dist * (-d1y / n1)
        p1y = by + dist * (d1x / n1)
        p2x = bx + dist * (-d2y / n2)
        p2y = by + dist * (d2x / n2)
        det = d1x * d2y - d1y * d2x
        if abs(det) < 1e-9:
            if d1x * d2x + d1y * d2y <= 0.0:
                return None
            out.append((p1x, p1y))
            continue
        t = ((p2x - p1x) * d2y - (p2y - p1y) * d2x) / det
        out.append((p1x + t * d1x, p1y + t * d1y))
    for i in range(n):
        ox = pts[(i + 1) % n][0] - pts[i][0]
        oy = pts[(i + 1) % n][1] - pts[i][1]
        nx = out[(i + 1) % n][0] - out[i][0]
        ny = out[(i + 1) % n][1] - out[i][1]
        if ox * nx + oy * ny <= 1e-8 or math.hypot(nx, ny) <= 1e-4:
            return None
    if _shoelace(out) <= 1e-4 or _self_intersects(out):
        return None
    return out


def outline_is_convex(pts) -> bool:
    """True when every corner of ``pts`` turns the same way."""
    pts = [(float(p[0]), float(p[1])) for p in pts]
    n = len(pts)
    if n < 3:
        return False
    sign = 0
    for i in range(n):
        a, b, c = pts[(i - 1) % n], pts[i], pts[(i + 1) % n]
        cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if abs(cross) <= 1e-8:
            continue
        turn = 1 if cross > 0.0 else -1
        if sign and turn != sign:
            return False
        sign = turn
    return sign != 0


def _point_in_triangle(p, a, b, c) -> bool:
    def cross(u, v, w):
        return (v[0] - u[0]) * (w[1] - u[1]) - (v[1] - u[1]) * (w[0] - u[0])

    return cross(a, b, p) > 1e-8 and cross(b, c, p) > 1e-8 and cross(c, a, p) > 1e-8


def cap_triangles(pts):
    """Ear-clip ``pts`` into CCW triangles, as index triples.

    ``pts`` is the stored outline, counterclockwise. None when the polygon
    is not simple enough to clip.
    """
    pts = [(float(p[0]), float(p[1])) for p in pts]
    n0 = len(pts)
    if n0 < 3 or _shoelace(pts) <= 1e-8:
        return None
    idx = list(range(n0))
    tris = []
    guard = 0
    while len(idx) > 3 and guard < n0 * n0:
        guard += 1
        n = len(idx)
        ear = None
        for i in range(n):
            i0, i1, i2 = idx[(i - 1) % n], idx[i], idx[(i + 1) % n]
            a, b, c = pts[i0], pts[i1], pts[i2]
            cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if cross <= 1e-8:
                continue
            if any(
                _point_in_triangle(pts[idx[j]], a, b, c)
                for j in range(n)
                if idx[j] not in (i0, i1, i2)
            ):
                continue
            ear = i
            break
        if ear is None:
            return None
        n = len(idx)
        tris.append((idx[(ear - 1) % n], idx[ear], idx[(ear + 1) % n]))
        del idx[ear]
    if len(idx) != 3:
        return None
    tris.append((idx[0], idx[1], idx[2]))
    return tris


def _plane_draft_angle(mesh, region) -> float | None:
    """Draft of one side plane, degrees. Positive leans inward (top smaller)."""
    n = _unit(region.surface.normal)
    if len(region.faces):
        mean = np.mean(mesh.face_normals[region.faces], axis=0)
        if float(mean @ n) < 0.0:
            n = -n
    horiz = math.hypot(float(n[0]), float(n[1]))
    if horiz < 1e-6:
        return None
    return math.degrees(math.atan2(float(n[2]), horiz))


def _uniform_offset(bottom, top, tol: float) -> float | None:
    """Signed inward distance if ``top`` is one offset of ``bottom``."""
    n = len(bottom)
    if n < 3 or n != len(top):
        return None
    best = None
    for k in range(n):
        rot = top[k:] + top[:k]
        offsets = []
        ok = True
        for i in range(n):
            p, q = bottom[i], bottom[(i + 1) % n]
            r, s = rot[i], rot[(i + 1) % n]
            dx, dy = q[0] - p[0], q[1] - p[1]
            ex, ey = s[0] - r[0], s[1] - r[1]
            ln = math.hypot(dx, dy)
            ln2 = math.hypot(ex, ey)
            if ln < 1e-8 or ln2 < 1e-8:
                ok = False
                break
            cross = dx * ey - dy * ex
            dot = dx * ex + dy * ey
            if dot <= 0.0 or abs(cross) > math.sin(math.radians(6.0)) * ln * ln2:
                ok = False
                break
            ix, iy = -dy / ln, dx / ln
            samples = (r, s, (0.5 * (r[0] + s[0]), 0.5 * (r[1] + s[1])))
            offsets.extend((sx - p[0]) * ix + (sy - p[1]) * iy for sx, sy in samples)
        if not ok:
            continue
        spread = max(offsets) - min(offsets)
        if best is None or spread < best[0]:
            best = (spread, sum(offsets) / len(offsets))
    if best is None or best[0] > max(8.0 * tol, 0.25):
        return None
    return best[1]


def _draft_profile(m, low, high, wall_planes, U, V, tol, origin, length, regions,
                   round_corners=False):
    """Bottom outline, hole loops, and the shared draft angle.

    Every side plane has to carry the same angle, and the top polygon has to
    be the bottom polygon offset by ``length * tan(angle)``.
    """
    angles = []
    for region in regions:
        ang = _plane_draft_angle(m, region)
        if ang is None:
            raise _Reject("side walls do not share one draft angle", 6)
        angles.append(ang)
    med = float(np.median(angles))
    spread = max(abs(a - med) for a in angles)
    if spread > max(3.0, 60.0 * tol) or abs(med) < 2.0:
        raise _Reject("side walls do not share one draft angle", 6)
    low_built = _polygons_from_cap(
        m, _cap_faces(m, low, 2), wall_planes, U, V, tol, round_corners,
        height=float(origin))
    high_built = _polygons_from_cap(
        m, _cap_faces(m, high, 2), wall_planes, U, V, tol, round_corners,
        height=float(origin + length))
    if (not low_built or not high_built or low_built[0][1] != "polygon"
            or high_built[0][1] != "polygon"):
        raise _Reject("the top outline is not one draft of the bottom outline", 6)
    curves = []
    for built in (low_built[1:], high_built[1:]):
        for _area, kind, pts in built:
            if kind == "polygon":
                raise _Reject(
                    "a polygonal opening in a drafted outline is not supported yet", 6)
            curves.append(pts)
    bottom = _ccw(_drop_collinear(low_built[0][2], tol))
    top = _ccw(_drop_collinear(high_built[0][2], tol))
    if len(bottom) < 3 or len(bottom) != len(top):
        raise _Reject("the top outline is not one draft of the bottom outline", 6)
    dist = _uniform_offset(bottom, top, tol)
    if dist is None:
        raise _Reject("the top outline is not one draft of the bottom outline", 6)
    angle = math.degrees(math.atan2(dist, float(length)))
    if abs(angle - med) > max(4.0, 80.0 * tol):
        raise _Reject("side walls do not share one draft angle", 6)
    # Plane intersections wander by about a tenth of a millimetre at 0.05 mm
    # of noise. Snap a little wider than the fit tolerance so a corner that
    # belongs on the millimetre grid is not left at 26.1.
    outline = _nice_loop(bottom, max(float(tol), 0.15))
    if cap_triangles(outline) is None or offset_polygon(
            outline, float(length) * math.tan(math.radians(angle))) is None:
        raise _Reject("the top outline is not one draft of the bottom outline", 6)
    return outline, curves, float(angle)


def _intersect(l1, l2):
    a1, b1, c1 = l1
    a2, b2, c2 = l2
    det = a1 * b2 - a2 * b1
    if abs(det) < 0.05:  # lines already unit-normal; ~3°
        return None
    return ((c1 * b2 - c2 * b1) / det, (a1 * c2 - a2 * c1) / det)


def _merge_walls(planes, tol):
    groups: list[tuple[Plane, list]] = []
    ang = math.cos(math.radians(2.0))
    gap = _eps(tol, 0.08)
    for pl in planes:
        n = _unit(pl.normal)
        d = float(pl.d)
        # distance is n·x; flip so the first component pattern is stable
        if (n[0] < -1e-9) or (abs(n[0]) <= 1e-9 and n[1] < -1e-9) or (
                abs(n[0]) <= 1e-9 and abs(n[1]) <= 1e-9 and n[2] < 0):
            n, d = -n, -d
            pl = Plane(n, d)
        for g, members in groups:
            ng = _unit(g.normal)
            dot = float(n @ ng)
            if dot >= ang and abs(d - float(g.d)) <= gap:
                members.append(pl)
                break
            if dot <= -ang and abs(d + float(g.d)) <= gap:
                members.append(pl)
                break
        else:
            groups.append((pl, [pl]))
    return [g for g, _ in groups]


def _loop_polygon(mesh, loop, walls, U, V, tol, round_corners=False, height=None):
    """Corners of one boundary loop from the wall planes it runs along.

    Returns (points, "polygon") or (points2d, "curve") when the loop does not
    lie on walls (a round hole). None when the loop is too broken to use.
    ``round_corners`` keeps the wall intersection when a vertical round puts
    the mesh vertex at the tangent instead of at that sharp corner.
    """
    if len(loop) < 3:
        return None
    pts = mesh.vertices[np.asarray(loop, int)]
    xy = _project(pts, U, V)
    lines = []
    for w in walls:
        ln = _wall_line(w, U, V, height)
        if ln is not None:
            lines.append(ln)
    if not lines:
        return xy, "curve"
    # label each boundary edge by the wall it lies on
    labels = []
    lim = _eps(tol, 0.2)
    for i in range(len(loop)):
        mid = 0.5 * (xy[i] + xy[(i + 1) % len(xy)])
        best, second = 1e9, 1e9
        best_i = None
        for j, (a, b, c) in enumerate(lines):
            dist = abs(a * mid[0] + b * mid[1] - c)
            if dist < best:
                second = best
                best, best_i = dist, j
            elif dist < second:
                second = dist
        if best_i is None or best > lim or (second < 1e8 and second - best < 0.5 * best and best > 0.05):
            labels.append(None)
        else:
            labels.append(best_i)
    n_wall = sum(lab is not None for lab in labels)
    if n_wall < 0.6 * len(labels):
        return xy, "curve"
    # compress consecutive labels; absorb a one-edge flicker between two runs
    runs = []
    for i, lab in enumerate(labels):
        if lab is None:
            continue
        if runs and runs[-1][0] == lab:
            runs[-1][1].append(i)
        else:
            runs.append([lab, [i]])
    if len(runs) >= 2 and runs[0][0] == runs[-1][0]:
        runs[0][1] = runs[-1][1] + runs[0][1]
        runs.pop()
    # drop tiny runs (a single mislabeled edge at a corner)
    min_len = max(2.0 * tol, 0.3)
    cleaned = []
    for lab, idxs in runs:
        length = 0.0
        for i in idxs:
            length += float(np.linalg.norm(xy[(i + 1) % len(xy)] - xy[i]))
        if length < min_len and cleaned:
            continue
        if cleaned and cleaned[-1][0] == lab:
            cleaned[-1][1].extend(idxs)
        else:
            cleaned.append([lab, idxs])
    if len(cleaned) >= 2 and cleaned[0][0] == cleaned[-1][0]:
        cleaned[0][1] = cleaned[-1][1] + cleaned[0][1]
        cleaned.pop()
    # Noise can label a short stretch of one wall as a neighbour. When that
    # stretch sits between two runs of the same wall, it is not a corner.
    flicker = max(8.0 * tol, 2.0)
    changed = True
    while changed and len(cleaned) >= 3:
        changed = False
        nrun = len(cleaned)
        for i in range(nrun):
            prev = cleaned[(i - 1) % nrun]
            nxt = cleaned[(i + 1) % nrun]
            if prev[0] != nxt[0] or cleaned[i][0] == prev[0]:
                continue
            length = 0.0
            for j in cleaned[i][1]:
                length += float(np.linalg.norm(xy[(j + 1) % len(xy)] - xy[j]))
            if length > flicker:
                continue
            prev[1].extend(cleaned[i][1])
            del cleaned[i]
            merged = []
            for lab, idxs in cleaned:
                if merged and merged[-1][0] == lab:
                    merged[-1][1].extend(idxs)
                else:
                    merged.append([lab, idxs])
            if len(merged) >= 2 and merged[0][0] == merged[-1][0]:
                merged[0][1] = merged[-1][1] + merged[0][1]
                merged.pop()
            cleaned[:] = merged
            changed = True
            break
    if len(cleaned) < 3:
        return xy, "curve"
    corners = []
    for i, (lab, idxs) in enumerate(cleaned):
        lab2 = cleaned[(i + 1) % len(cleaned)][0]
        hit = _intersect(lines[lab], lines[lab2])
        if hit is None:
            return None
        # vertex where the next wall's edges begin; the corner sits on it
        nxt = cleaned[(i + 1) % len(cleaned)][1][0]
        vtx = xy[nxt]
        if math.hypot(hit[0] - float(vtx[0]), hit[1] - float(vtx[1])) > max(12.0 * tol, 0.8):
            if not round_corners:
                return None
        corners.append(hit)
    corners = _drop_collinear(corners, tol)
    if len(corners) < 3:
        return None
    return corners, "polygon"


def _pip(pt, poly) -> bool:
    x, y = pt
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            xcross = (x2 - x1) * (y - y1) / (y2 - y1) + x1
            if x < xcross:
                inside = not inside
    return inside


def _inside_profile(pt, outline, cutouts) -> bool:
    if not _pip(pt, outline):
        return False
    return not any(_pip(pt, c) for c in cutouts)


def _scan_intervals(poly, fixed_index: int, value: float):
    """Intervals of the free coordinate where the scanline is inside ``poly``.

    ``fixed_index`` 0 holds u fixed (intervals are v); 1 holds v fixed
    (intervals are u).
    """
    vary = 1 - fixed_index
    hits = []
    n = len(poly)
    for i in range(n):
        p, q = poly[i], poly[(i + 1) % n]
        a, b = p[fixed_index], q[fixed_index]
        if abs(a - b) < 1e-12:
            continue
        if (a <= value < b) or (b <= value < a):
            t = (value - a) / (b - a)
            hits.append(p[vary] + t * (q[vary] - p[vary]))
    hits.sort()
    return [(hits[i], hits[i + 1]) for i in range(0, len(hits) - 1, 2)]


def _material_intervals(outline, cutouts, fixed_index: int, value: float):
    """Free-coordinate intervals of material at a constant profile coordinate."""
    outer = _scan_intervals(outline, fixed_index, value)
    if not cutouts:
        return outer
    blocked = []
    for c in cutouts:
        blocked.extend(_scan_intervals(c, fixed_index, value))
    if not blocked:
        return outer
    # subtract blocked from outer
    events = []
    for a, b in outer:
        events.append((a, 1))
        events.append((b, -1))
    for a, b in blocked:
        events.append((a, -1))
        events.append((b, 1))
    events.sort()
    depth = 0
    start = None
    out = []
    for pos, delta in events:
        prev = depth
        depth += delta
        if prev <= 0 and depth > 0:
            start = pos
        elif prev > 0 and depth <= 0 and start is not None:
            if pos - start > 1e-6:
                out.append((start, pos))
            start = None
    return out


def _align_error(a, b):
    if len(a) != len(b) or not a:
        return None
    best = None
    for k in range(len(b)):
        rot = b[k:] + b[:k]
        err = max(math.hypot(p[0] - q[0], p[1] - q[1]) for p, q in zip(a, rot))
        if best is None or err < best[0]:
            best = (err, [(0.5 * (p[0] + q[0]), 0.5 * (p[1] + q[1])) for p, q in zip(a, rot)])
    return best


def _nice_loop(pts, tol):
    return _ccw([( _nice(p[0], tol), _nice(p[1], tol)) for p in pts])


def _polygons_from_cap(mesh, face_ids, walls, U, V, tol, round_corners=False, height=None):
    loops = _loops(mesh, face_ids)
    if not loops:
        return None
    built = []
    for loop in loops:
        got = _loop_polygon(mesh, loop, walls, U, V, tol, round_corners, height)
        if got is None:
            return None
        pts, kind = got
        area = abs(_shoelace(pts if kind == "polygon" else _ccw(
            [(float(p[0]), float(p[1])) for p in pts[::max(1, len(pts) // 24)]])))
        # area of a curve loop: shoelace of the raw projected ring
        if kind == "curve":
            raw = [(float(p[0]), float(p[1])) for p in pts]
            area = abs(_shoelace(raw))
            built.append((area, kind, raw))
        else:
            built.append((abs(_shoelace(pts)), kind, pts))
    built.sort(key=lambda t: -t[0])
    return built


def _same_loops_ordered(low, high, tol):
    """Average matching polygonal loops. Curve loops are checked loosely."""
    if low is None or high is None or len(low) != len(high):
        return None
    lim = _eps(tol, 0.35)
    averaged = []
    for (a1, k1, p1), (a2, k2, p2) in zip(low, high):
        if k1 != k2:
            return None
        if k1 == "curve":
            # both rings should sit on the same circle; compare centroids and area
            c1 = np.mean(np.asarray(p1, float), axis=0)
            c2 = np.mean(np.asarray(p2, float), axis=0)
            if float(np.linalg.norm(c1 - c2)) > lim or abs(a1 - a2) > max(lim * max(a1, 1.0) ** 0.5, 1.0):
                # area scales with radius squared; allow a loose area gap and a tight center
                if float(np.linalg.norm(c1 - c2)) > lim:
                    return None
            averaged.append((k1, p1))
            continue
        p1, p2 = _ccw(p1), _ccw(p2)
        hit = _align_error(p1, p2)
        if hit is None or hit[0] > lim:
            return None
        averaged.append((k1, hit[1]))
    return averaged


def _same_loops(low, high, tol):
    """Match the two end caps.

    Area order is enough when both ends carry the same circles. A countersink
    or a counterbore makes the mouth wider than the through-hole, so the two
    ends can list those circles in a different order. Pair by centre then,
    and leave a match that already succeeded on the area order alone.
    """
    matched = _same_loops_ordered(low, high, tol)
    if matched is not None or not low or not high or len(low) != len(high):
        return matched
    lim = _eps(tol, 0.35)
    used = [False] * len(high)
    ordered = []
    for _area, kind, pts in low:
        best_i = None
        best_err = None
        for i, (_area2, kind2, pts2) in enumerate(high):
            if used[i] or kind2 != kind:
                continue
            if kind == "curve":
                c1 = np.mean(np.asarray(pts, float), axis=0)
                c2 = np.mean(np.asarray(pts2, float), axis=0)
                err = float(np.linalg.norm(c1 - c2))
            else:
                hit = _align_error(_ccw(pts), _ccw(pts2))
                if hit is None:
                    continue
                err = hit[0]
            if best_err is None or err < best_err:
                best_err = err
                best_i = i
        if best_i is None or best_err > lim:
            return None
        used[best_i] = True
        ordered.append(high[best_i])
    return _same_loops_ordered(low, ordered, tol)


def _on_cylinder(pts, cyl, axis: int, tol) -> bool:
    if _principal_axis(cyl.axis) != axis:
        return False
    rel = np.asarray(pts, float) - np.asarray(cyl.point, float)
    rel[:, axis] = 0.0
    rho = np.linalg.norm(rel, axis=1)
    return float(np.max(np.abs(rho - float(cyl.radius)))) <= _eps(tol, 0.3)


def _outward(mesh, region, cyl) -> bool:
    ax = _unit(cyl.axis)
    c = np.asarray(cyl.point, float)
    fc = mesh.triangles_center[region.faces]
    radial = fc - c
    # drop the axial component
    radial = radial - np.outer(radial @ ax, ax)
    nrm = np.linalg.norm(radial, axis=1, keepdims=True)
    radial = radial / np.maximum(nrm, 1e-12)
    return float(np.mean(np.sum(mesh.face_normals[region.faces] * radial, axis=1))) > 0


def _cone_radius_at(cone, z: float, axis: int) -> float:
    """Cone radius at world coordinate ``z`` along ``axis``.

    ``cone.axis`` is a unit vector from the apex into the cone, so the radius
    is ``h * tan(half_angle)`` with ``h`` measured from the apex.
    """
    apex = np.asarray(cone.apex, float)
    direction = np.asarray(cone.axis, float)
    comp = float(direction[axis])
    if abs(comp) < 1e-9:
        return float("nan")
    h = (float(z) - float(apex[axis])) / comp
    return h * math.tan(float(cone.half_angle))


def _on_cone(pts, cone, axis: int, tol) -> bool:
    """True when ``pts`` sit on ``cone`` and the cone runs along ``axis``."""
    if _principal_axis(cone.axis) != axis:
        return False
    pts = np.asarray(pts, float)
    apex = np.asarray(cone.apex, float)
    direction = np.asarray(cone.axis, float)
    comp = float(direction[axis])
    if abs(comp) < 1e-9:
        return False
    h = (pts[:, axis] - float(apex[axis])) / comp
    if float(np.min(h)) < -_eps(tol, 0.3):
        return False
    expected = h * math.tan(float(cone.half_angle))
    axial = apex + np.outer(h, direction)
    rho = np.linalg.norm(pts - axial, axis=1)
    return float(np.max(np.abs(rho - expected))) <= _eps(tol, 0.3)


def _cone_outward(mesh, region, cone) -> bool:
    ax = _unit(cone.axis)
    c = np.asarray(cone.apex, float)
    fc = mesh.triangles_center[region.faces]
    radial = fc - c
    radial = radial - np.outer(radial @ ax, ax)
    nrm = np.linalg.norm(radial, axis=1, keepdims=True)
    radial = radial / np.maximum(nrm, 1e-12)
    return float(np.mean(np.sum(mesh.face_normals[region.faces] * radial, axis=1))) > 0


def _full_turn(mesh, surface, faces) -> bool:
    """False for a partial cylinder (a fillet). None span is kept, as elsewhere."""
    span = _partial_span(mesh, surface, faces)
    return span is None or span >= np.radians(250.0)


def _turn(prev, corner, nxt):
    """Signed turn at ``corner`` of a CCW outline, and the direction to its fillet centre.

    Positive turn is a convex left turn. The unit vector points from the sharp
    corner toward the centre: into the material for a convex corner, into the
    notch for a concave one.
    """
    din = (corner[0] - prev[0], corner[1] - prev[1])
    dout = (nxt[0] - corner[0], nxt[1] - corner[1])
    lin = math.hypot(din[0], din[1])
    lout = math.hypot(dout[0], dout[1])
    if lin < 1e-9 or lout < 1e-9:
        return None
    din = (din[0] / lin, din[1] / lin)
    dout = (dout[0] / lout, dout[1] / lout)
    cross = din[0] * dout[1] - din[1] * dout[0]
    dot = din[0] * dout[0] + din[1] * dout[1]
    theta = math.atan2(cross, max(-1.0, min(1.0, dot)))
    bis = (-din[1] - dout[1], din[0] + dout[0])
    bl = math.hypot(bis[0], bis[1])
    if bl < 1e-8:
        return None
    sign = 1.0 if theta > 0.0 else -1.0
    return theta, sign * bis[0] / bl, sign * bis[1] / bl


def _fillet_center_at(prev, corner, nxt, radius):
    """``((x, y), turn)`` of the round at one corner, or None."""
    got = _turn(prev, corner, nxt)
    if got is None:
        return None
    theta, ux, uy = got
    half = abs(theta) / 2.0
    # A nearly straight corner, or a hairpin, is not this fillet.
    if half < math.radians(8.0) or abs(abs(theta) - math.pi) < math.radians(4.0):
        return None
    sine = math.sin(half)
    if sine < 1e-6:
        return None
    dist = float(radius) / sine
    return (corner[0] + dist * ux, corner[1] + dist * uy), theta


def _outline_pts(outline):
    pts = [(float(p[0]), float(p[1])) for p in outline]
    if len(pts) < 3:
        return None
    return pts


def outline_fillet_centers(outline, radius: float):
    """Centre of the vertical round at each corner, or None if one corner cannot take it."""
    pts = _outline_pts(outline)
    if pts is None or float(radius) <= 0.0:
        return None
    centers = []
    n = len(pts)
    for i, corner in enumerate(pts):
        got = _fillet_center_at(pts[i - 1], corner, pts[(i + 1) % n], radius)
        if got is None:
            return None
        centers.append(got[0])
    return centers


def outline_fillet_limit(outline) -> float | None:
    """Largest radius that still leaves a straight bit on every edge."""
    pts = _outline_pts(outline)
    if pts is None:
        return None
    tans = []
    n = len(pts)
    for i, corner in enumerate(pts):
        got = _turn(pts[i - 1], corner, pts[(i + 1) % n])
        if got is None:
            return None
        half = abs(got[0]) / 2.0
        if half < math.radians(8.0) or abs(abs(got[0]) - math.pi) < math.radians(4.0):
            return None
        tans.append(math.tan(half))
    limit = None
    for i in range(n):
        nxt = pts[(i + 1) % n]
        length = math.hypot(nxt[0] - pts[i][0], nxt[1] - pts[i][1])
        denom = tans[i] + tans[(i + 1) % n]
        if denom < 1e-9:
            return None
        cap = length / denom
        if limit is None or cap < limit:
            limit = cap
    return limit


def outline_fillet_conflict(outline, radius: float):
    """None when ``radius`` fits.

    ``"corner"`` when a corner cannot take a fillet. A one-tuple is the length
    of an edge whose two rounds meet.
    """
    pts = _outline_pts(outline)
    if pts is None:
        return "corner"
    tans = []
    n = len(pts)
    for i, corner in enumerate(pts):
        got = _turn(pts[i - 1], corner, pts[(i + 1) % n])
        if got is None:
            return "corner"
        half = abs(got[0]) / 2.0
        if half < math.radians(8.0) or abs(abs(got[0]) - math.pi) < math.radians(4.0):
            return "corner"
        tans.append(math.tan(half))
    for i in range(n):
        nxt = pts[(i + 1) % n]
        length = math.hypot(nxt[0] - pts[i][0], nxt[1] - pts[i][1])
        if float(radius) * (tans[i] + tans[(i + 1) % n]) >= length - 1e-9:
            return (length,)
    return None


def draft_corner_radii(outline, radius: float, dist: float):
    """``(convex, top_radius)`` at each corner after an inward offset of ``dist``.

    A positive ``dist`` is the top of a positive draft. Convex corners shrink
    to ``radius - dist``. Concave corners grow to ``radius + dist``. That is
    what a 2D offset of a rounded outline does, and it is the cone a drafted
    vertical corner sweeps. None when a corner cannot take a fillet.
    """
    pts = _outline_pts(outline)
    if pts is None or float(radius) <= 0.0:
        return None
    out = []
    n = len(pts)
    for i, corner in enumerate(pts):
        got = _turn(pts[i - 1], corner, pts[(i + 1) % n])
        if got is None:
            return None
        theta = got[0]
        half = abs(theta) / 2.0
        if half < math.radians(8.0) or abs(abs(theta) - math.pi) < math.radians(4.0):
            return None
        top = float(radius) - float(dist) if theta > 0.0 else float(radius) + float(dist)
        out.append((theta > 0.0, top))
    return out


def _piled_end(verts, sign: int, tol: float) -> float:
    """Median Z of the vertices piled at a free end.

    The single furthest vertex sits past the cap once the mesh is noisy, and
    the cap triangles are often absorbed into the cylinder region.
    """
    along = np.asarray(verts, float)[:, 2]
    extreme = float(along.min() if sign < 0 else along.max())
    band = max(6.0 * tol, 0.4)
    near = along[along <= extreme + band] if sign < 0 else along[along >= extreme - band]
    if near.size < 8:
        return extreme
    return float(np.median(near))


def _absorbed_cap(verts, z_end: float, point, radius: float, tol: float) -> bool:
    """True when vertices pile up on a flat disk at ``z_end`` inside the cylinder."""
    band = max(6.0 * tol, 0.45)
    near = np.asarray(verts, float)
    near = near[np.abs(near[:, 2] - float(z_end)) <= band]
    if len(near) < 12:
        return False
    if float(np.std(near[:, 2])) > max(4.0 * tol, 0.2):
        return False
    rel = near[:, :2] - np.asarray(point, float)[:2]
    rho = np.linalg.norm(rel, axis=1)
    return float(np.percentile(rho, 90)) <= float(radius) + _eps(tol, 0.5)


def _drop_interior_disks(mesh, caps, drop, point, radius, z_lo, z_hi, gap, tol, skip) -> None:
    """A hole floor inside a boss is a disk. It is not an end of the extrusion."""
    for cap in caps:
        if id(cap) in skip:
            continue
        coord = _plane_coord(cap.surface, 2)
        if (float(z_lo) + gap < coord < float(z_hi) - gap
                and _disk_cap(mesh, cap, point, radius, tol)):
            drop.append(cap)
            skip.add(id(cap))


def _disk_cap(mesh, region, point, radius, tol) -> bool:
    """A Z cap whose vertices stay inside one cylinder (a boss end, or an annulus)."""
    if not isinstance(region.surface, Plane):
        return False
    if _attitude(region.surface.normal, 2, 8.0) != "cap":
        return False
    verts = mesh.vertices[np.unique(mesh.faces[region.faces])]
    if len(verts) < 3:
        return False
    rel = verts - np.asarray(point, float)
    rel[:, 2] = 0.0
    rho = np.linalg.norm(rel, axis=1)
    return float(np.percentile(rho, 95)) <= float(radius) + _eps(tol, 0.45)


def _piled_along(verts, axis: int, sign: int, tol: float) -> float:
    """Median coordinate of the vertices piled at one end of a cylinder."""
    along = np.asarray(verts, float)[:, axis]
    extreme = float(along.min() if sign < 0 else along.max())
    band = max(6.0 * tol, 0.4)
    near = along[along <= extreme + band] if sign < 0 else along[along >= extreme - band]
    if near.size < 8:
        return extreme
    return float(np.median(near))


def _disk_face(mesh, region, axis: int, point, radius: float, tol: float) -> bool:
    """True when the plane is a disk of this cylinder, not the wall it stands on.

    A wall has corners outside the boss radius. The free-end disk does not.
    """
    if not isinstance(region.surface, Plane):
        return False
    if _attitude(region.surface.normal, axis, 8.0) != "cap":
        return False
    verts = mesh.vertices[np.unique(mesh.faces[region.faces])]
    if len(verts) < 3:
        return False
    rel = verts - np.asarray(point, float)
    rel[:, axis] = 0.0
    rho = np.linalg.norm(rel, axis=1)
    return float(np.max(rho)) <= float(radius) + _eps(tol, 0.6)


def _planes_at(walls, mesh, axis: int, coord: float, point, radius: float, tol: float):
    """``(disks, broad)`` planes facing along ``axis`` and sitting at ``coord``."""
    gap = _eps(tol, 0.35)
    disks, broad = [], []
    for region in walls:
        surface = region.surface
        if not isinstance(surface, Plane):
            continue
        if _attitude(surface.normal, axis, 8.0) != "cap":
            continue
        here = _plane_value_at(surface, axis, point)
        if not math.isfinite(here) or abs(here - float(coord)) > gap:
            continue
        if _disk_face(mesh, region, axis, point, radius, tol):
            disks.append(region)
        else:
            broad.append(region)
    return disks, broad


def _side_dir_code(axis: int, sign: int) -> int:
    """1 along +X, -1 along -X, 2 along +Y, -2 along -Y."""
    if axis == 0:
        return 1 if sign > 0 else -1
    return 2 if sign > 0 else -2


def _corner_inset(pts, index: int, radius: float) -> float:
    """Distance from a sharp corner to where the flat wall starts.

    A zero radius leaves the sharp corner. A corner that cannot take a fillet
    does not eat the wall.
    """
    if radius <= 1e-9:
        return 0.0
    n = len(pts)
    got = _turn(pts[index - 1], pts[index], pts[(index + 1) % n])
    if got is None:
        return 0.0
    half = abs(got[0]) / 2.0
    if half < math.radians(8.0) or abs(abs(got[0]) - math.pi) < math.radians(4.0):
        return 0.0
    tan = math.tan(half)
    if tan < 1e-6:
        return 0.0
    return float(radius) / tan


def _axis_edges(outline):
    """Axis-aligned edges of a CCW outline, with outward direction codes.

    Code 1 is a wall facing +X, -1 faces -X, 2 faces +Y, -2 faces -Y. A slanted
    edge is omitted: a boss on that wall stays refused.
    """
    pts = _outline_pts(outline)
    if pts is None:
        return []
    edges = []
    n = len(pts)
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        dx, dy = x1 - x0, y1 - y0
        if abs(dx) <= 1e-6 and abs(dy) > 1e-6:
            code = 1 if dy > 0 else -1
            coord = 0.5 * (x0 + x1)
            tangent = (y0, y1)
        elif abs(dy) <= 1e-6 and abs(dx) > 1e-6:
            code = 2 if dx < 0 else -2
            coord = 0.5 * (y0 + y1)
            tangent = (x0, x1)
        else:
            continue
        edges.append({
            "i": i, "code": code, "coord": coord, "tangent": tangent, "pts": pts,
        })
    return edges


def _flat_span(edge, fillet_r: float) -> tuple[float, float]:
    """In-plane interval of the flat part of one wall."""
    pts = edge["pts"]
    i = edge["i"]
    n = len(pts)
    c0, c1 = edge["tangent"]
    inset_i = _corner_inset(pts, i, fillet_r)
    inset_j = _corner_inset(pts, (i + 1) % n, fillet_r)
    if c0 <= c1:
        return c0 + inset_i, c1 - inset_j
    return c1 + inset_j, c0 - inset_i


def side_wall_match(outline, direction: int, along: float, radius: float,
                    z: float, z0: float, length: float, fillet_r: float = 0.0,
                    slack: float = 0.0, wall_t: float | None = None,
                    wall_slack: float | None = None):
    """The one flat wall that holds this boss circle.

    Returns ``(edge, reason)``. ``reason`` is None when exactly one wall
    holds the circle. Otherwise it is ``z`` (outside the extrusion height),
    ``span`` (a wall faces that way, but the circle leaves it), ``none``
    (no axis-aligned wall faces that way), or ``many``.
    """
    if float(z) - float(radius) < float(z0) - float(slack) or (
            float(z) + float(radius) > float(z0) + float(length) + float(slack)):
        return None, "z"
    hits = []
    edges = _axis_edges(outline)
    for edge in edges:
        if edge["code"] != int(direction):
            continue
        if wall_t is not None and abs(edge["coord"] - float(wall_t)) > float(wall_slack):
            continue
        lo, hi = _flat_span(edge, fillet_r)
        if (float(along) - float(radius) >= lo - float(slack)
                and float(along) + float(radius) <= hi + float(slack)):
            hits.append(edge)
    if len(hits) == 1:
        return hits[0], None
    if not hits:
        if any(edge["code"] == int(direction) for edge in edges):
            return None, "span"
        return None, "none"
    return None, "many"


def _side_boss_radius_at(boss, t: float) -> float:
    """Radius of a side boss at axial coordinate ``t``.

    A straight boss is one radius. A frustum interpolates from the wall to
    the free end. Past either end the radius stays at that end.
    """
    wall_r = float(boss.get("radius_wall", boss["radius"]))
    free_r = float(boss.get("radius_free", wall_r))
    span = float(boss["free_t"]) - float(boss["wall_t"])
    if abs(span) < 1e-9:
        return max(wall_r, free_r)
    frac = (float(t) - float(boss["wall_t"])) / span
    if frac < 0.0:
        frac = 0.0
    elif frac > 1.0:
        frac = 1.0
    return wall_r + (free_r - wall_r) * frac


def _vertices_on_side_bosses(verts, previews, gap: float) -> bool:
    """True when every vertex lies on one of the side-boss cylinders."""
    if len(verts) == 0:
        return False
    pts = np.asarray(verts, float)
    for point in pts:
        covered = False
        for boss in previews:
            axis = boss["axis"]
            lo = min(boss["wall_t"], boss["free_t"]) - gap
            hi = max(boss["wall_t"], boss["free_t"]) + gap
            if not lo <= float(point[axis]) <= hi:
                continue
            rel = np.asarray(point, float) - boss["point"]
            rel[axis] = 0.0
            if float(np.linalg.norm(rel)) <= _side_boss_radius_at(boss, float(point[axis])) + gap:
                covered = True
                break
        if not covered:
            return False
    return True


def _side_boss_plan(mesh, walls, cylinders, tol):
    """Outward X or Y bosses, and the free-end disks to drop from the walls.

    A full-turn outward cylinder along X or Y is a side boss when one end
    sits on a broad wall and the other end is a disk (or the vertices piled
    there, when that disk was merged into the cylinder). Anything else raises
    :class:`_Reject`. No such cylinder returns empty lists.
    """
    groups = []
    for axis in (0, 1):
        for group in _outward_groups(mesh, cylinders, tol, axis):
            group["axis"] = axis
            groups.append(group)
    if not groups:
        return [], []
    previews = []
    drop = []
    gap = _eps(tol, 0.35)
    for group in groups:
        verts = np.vstack([
            mesh.vertices[np.unique(mesh.faces[region.faces])] for region in group["regs"]
        ])
        axis = group["axis"]
        t_lo = _piled_along(verts, axis, -1, tol)
        t_hi = _piled_along(verts, axis, 1, tol)
        if t_hi - t_lo <= gap:
            raise _Reject("a boss on a side face of an extruded outline is not supported yet", 6)
        point = np.asarray(group["point"], float)
        radius = float(group["radius"])
        _lo_disks, lo_broad = _planes_at(walls, mesh, axis, t_lo, point, radius, tol)
        hi_disks, hi_broad = _planes_at(walls, mesh, axis, t_hi, point, radius, tol)
        if lo_broad and not hi_broad:
            wall_t, free_t, sign, disks = t_lo, t_hi, 1, hi_disks
        elif hi_broad and not lo_broad:
            wall_t, free_t, sign, disks = t_hi, t_lo, -1, _lo_disks
        else:
            raise _Reject("a boss on a side face of an extruded outline is not supported yet", 6)
        if disks:
            free_t = float(np.median([
                _plane_value_at(region.surface, axis, point) for region in disks
            ]))
        if abs(free_t - wall_t) <= gap:
            raise _Reject("a boss on a side face of an extruded outline is not supported yet", 6)
        along_axis = 1 if axis == 0 else 0
        previews.append({
            "axis": axis,
            "sign": sign,
            "point": point,
            "radius": radius,
            "wall_t": float(wall_t),
            "free_t": float(free_t),
            "height": abs(float(free_t) - float(wall_t)),
            "z": float(point[2]),
            "along": float(point[along_axis]),
            "regs": list(group["regs"]),
        })
        drop.extend(disks)
    return previews, drop


def _side_cone_boss_plan(mesh, walls, regions, tol):
    """Outward X or Y frustums, and the free-end disks to drop from the walls.

    A full-turn outward cone along X or Y is a side boss when one end sits on
    a broad wall and the other end is a flat disk (or the vertices piled
    there). Both radii stay positive, so the free end is a face and not the
    apex. A 45 degree cone that is not that boss is left for the chamfer
    path. Anything else raises :class:`_Reject`. No such cone returns empty.
    """
    groups = []
    for axis in (0, 1):
        for group in _outward_cone_groups(mesh, regions, tol, axis):
            group["axis"] = axis
            groups.append(group)
    if not groups:
        return [], [], set()
    previews = []
    drop = []
    used = set()
    gap = _eps(tol, 0.35)
    forty_five = math.radians(3.0)
    for group in groups:
        cone = group["cone"]
        axis = group["axis"]
        faces = np.concatenate([region.faces for region in group["regs"]])
        near_45 = abs(float(cone.half_angle) - math.pi / 4.0) <= forty_five
        if not _cone_full_turn(mesh, cone, faces):
            if near_45:
                continue
            raise _Reject("a tapered boss on an extruded outline is not supported yet", 6)
        verts = np.vstack([
            mesh.vertices[np.unique(mesh.faces[region.faces])] for region in group["regs"]
        ])
        t_lo = _piled_along(verts, axis, -1, tol)
        t_hi = _piled_along(verts, axis, 1, tol)
        if t_hi - t_lo <= gap:
            if near_45:
                continue
            raise _Reject("a tapered boss on an extruded outline is not supported yet", 6)
        r_lo = _cone_radius_at(cone, t_lo, axis)
        r_hi = _cone_radius_at(cone, t_hi, axis)
        if not (math.isfinite(r_lo) and math.isfinite(r_hi) and r_lo > gap and r_hi > gap):
            if near_45:
                continue
            raise _Reject("a tapered boss on an extruded outline is not supported yet", 6)
        center_lo = _cone_point_at(cone, t_lo, axis)
        center_hi = _cone_point_at(cone, t_hi, axis)
        if center_lo is None or center_hi is None:
            raise _Reject("a tapered boss on an extruded outline is not supported yet", 6)
        if _perp_dist(axis, center_lo, center_hi) > gap:
            raise _Reject("a tapered boss on an extruded outline is not supported yet", 6)
        lo_disks, lo_broad = _planes_at(walls, mesh, axis, t_lo, center_lo, r_lo, tol)
        hi_disks, hi_broad = _planes_at(walls, mesh, axis, t_hi, center_hi, r_hi, tol)
        if lo_broad and not hi_broad:
            wall_t, free_t, sign, disks = t_lo, t_hi, 1, hi_disks
            r_wall, r_free = r_lo, r_hi
        elif hi_broad and not lo_broad:
            wall_t, free_t, sign, disks = t_hi, t_lo, -1, lo_disks
            r_wall, r_free = r_hi, r_lo
        elif near_45:
            continue
        else:
            raise _Reject("a tapered boss on an extruded outline is not supported yet", 6)
        if disks:
            at = center_hi if sign > 0 else center_lo
            free_t = float(np.median([
                _plane_value_at(region.surface, axis, at) for region in disks
            ]))
            r_free = _cone_radius_at(cone, free_t, axis)
        if not (math.isfinite(r_wall) and math.isfinite(r_free) and r_wall > gap and r_free > gap):
            if near_45:
                continue
            raise _Reject("a tapered boss on an extruded outline is not supported yet", 6)
        if abs(free_t - wall_t) <= gap:
            if near_45:
                continue
            raise _Reject("a tapered boss on an extruded outline is not supported yet", 6)
        center = _cone_point_at(cone, wall_t, axis)
        if center is None:
            raise _Reject("a tapered boss on an extruded outline is not supported yet", 6)
        along_axis = 1 if axis == 0 else 0
        previews.append({
            "axis": axis,
            "sign": sign,
            "point": np.asarray(center, float),
            "radius": max(float(r_wall), float(r_free)),
            "radius_wall": float(r_wall),
            "radius_free": float(r_free),
            "wall_t": float(wall_t),
            "free_t": float(free_t),
            "height": abs(float(free_t) - float(wall_t)),
            "z": float(center[2]),
            "along": float(center[along_axis]),
            "regs": list(group["regs"]),
            "cone": cone,
        })
        drop.extend(disks)
        used.update(id(region) for region in group["regs"])
    return previews, drop, used


def _confirm_side_bosses(previews, outline, origin, length, tol, fillet_r):
    """Boss dicts for side previews whose circle lies on one flat wall."""
    if not previews:
        return []
    slack = _eps(tol, 0.35)
    fillet = 0.0 if fillet_r is None else float(fillet_r)
    bosses = []
    for boss in previews:
        direction = _side_dir_code(boss["axis"], boss["sign"])
        radius = float(boss.get("radius_wall", boss["radius"]))
        edge, reason = side_wall_match(
            outline, direction, boss["along"], radius, boss["z"],
            origin, length, fillet, slack, boss["wall_t"], slack,
        )
        if reason == "z" or reason == "span":
            raise Unsupported("a boss circle does not lie inside the side wall")
        if edge is None:
            raise Unsupported("a boss on a side face of an extruded outline is not supported yet")
        free_r = float(boss.get("radius_free", radius))
        if free_r > radius + 1e-9:
            _free_edge, free_reason = side_wall_match(
                outline, direction, boss["along"], free_r, boss["z"],
                origin, length, fillet, slack, boss["wall_t"], slack,
            )
            if free_reason == "z" or free_reason == "span" or _free_edge is None:
                raise Unsupported("a boss circle does not lie inside the side wall")
        height = abs(float(boss["free_t"]) - float(edge["coord"]))
        if height <= slack:
            raise Unsupported("a boss on a side face of an extruded outline is not supported yet")
        if boss["axis"] == 0:
            x, y = float(edge["coord"]), float(boss["along"])
            axis_name = "X"
        else:
            x, y = float(boss["along"]), float(edge["coord"])
            axis_name = "Y"
        cone = boss.get("cone")
        if cone is not None:
            r_face = _cone_radius_at(cone, float(edge["coord"]), boss["axis"])
            r_end = _cone_radius_at(cone, float(boss["free_t"]), boss["axis"])
            if not (math.isfinite(r_face) and math.isfinite(r_end)
                    and r_face > slack and r_end > slack):
                raise Unsupported("a tapered boss on an extruded outline is not supported yet")
            face_d = 2.0 * float(r_face)
            end_d = 2.0 * float(r_end)
        else:
            face_d = 2.0 * float(boss["radius"])
            end_d = face_d
        item = {
            "d": face_d,
            "h": float(height),
            "axis": axis_name,
            "dir": int(direction),
            "z": float(boss["z"]),
            "x": x,
            "y": y,
        }
        if cone is not None and real_taper(face_d, end_d, tol):
            item["top_d"] = end_d
        bosses.append(item)
    bosses.sort(key=lambda item: (item["x"], item["y"], item["z"], item["d"]))
    return bosses


SIDE_WALL_PY = '''
def _side_wall(outline, direction, along, radius):
    """Constant coordinate of the one flat wall a side boss stands on.

    direction is 1 (+X), -1 (-X), 2 (+Y), or -2 (-Y). along is the position
    along that wall. The outline is counter-clockwise.
    """
    hits = []
    count = len(outline)
    code = int(direction)
    for i in range(count):
        x0, y0 = outline[i]
        x1, y1 = outline[(i + 1) % count]
        dx = x1 - x0
        dy = y1 - y0
        if abs(dx) <= 1e-6 and abs(dy) > 1e-6:
            edge = 1 if dy > 0 else -1
            coord = x0
            lo, hi = (y0, y1) if y0 <= y1 else (y1, y0)
        elif abs(dy) <= 1e-6 and abs(dx) > 1e-6:
            edge = 2 if dx < 0 else -2
            coord = y0
            lo, hi = (x0, x1) if x0 <= x1 else (x1, x0)
        else:
            continue
        if edge != code:
            continue
        if lo + radius <= along <= hi - radius:
            hits.append(coord)
    if len(hits) != 1:
        raise RuntimeError("side boss is not on one flat wall of the outline")
    return hits[0]
'''.strip("\n")


SIDE_WALL_SCAD = '''
function _side_code(dx, dy) =
    (abs(dx) <= 0.000001 && dy > 0.000001) ? 1 :
    (abs(dx) <= 0.000001 && dy < -0.000001) ? -1 :
    (abs(dy) <= 0.000001 && dx < -0.000001) ? 2 :
    (abs(dy) <= 0.000001 && dx > 0.000001) ? -2 : 0;

function _side_holds(a, b, direction, along, radius) =
    let(
        code = _side_code(b[0] - a[0], b[1] - a[1]),
        u = abs(direction) == 1 ? a[1] : a[0],
        v = abs(direction) == 1 ? b[1] : b[0]
    )
    code == direction && along - radius >= min(u, v) && along + radius <= max(u, v);

function _side_wall(outline, direction, along, radius, i=0) =
    i >= len(outline) ? 0 :
    _side_holds(outline[i], outline[(i + 1) % len(outline)], direction, along, radius)
        ? (abs(direction) == 1 ? outline[i][0] : outline[i][1])
        : _side_wall(outline, direction, along, radius, i + 1);
'''.strip("\n")


SIDE_FAR_PY = '''
def _side_far(outline, direction, along):
    """Far side of the wall a side-boss hole passes through."""
    code = int(direction)
    wall = _side_wall(outline, code, along, 0.0)
    count = len(outline)
    fixed = 1 if abs(code) == 1 else 0
    vary = 0 if abs(code) == 1 else 1
    hits = []
    for i in range(count):
        p = outline[i]
        q = outline[(i + 1) % count]
        a, b = p[fixed], q[fixed]
        if abs(a - b) < 1e-9:
            continue
        if (a <= along < b) or (b <= along < a):
            t = (along - a) / (b - a)
            hits.append(p[vary] + t * (q[vary] - p[vary]))
    hits.sort()
    for i in range(0, len(hits) - 1, 2):
        lo, hi = hits[i], hits[i + 1]
        if code > 0 and abs(hi - wall) <= 1e-4:
            return lo
        if code < 0 and abs(lo - wall) <= 1e-4:
            return hi
    raise RuntimeError("side boss hole does not pass through one wall")
'''.strip("\n")


SIDE_FAR_SCAD = '''
function _axis_hits(outline, along_is_y, at, i) =
    i >= len(outline) ? [] :
    let(
        a = outline[i],
        b = outline[(i + 1) % len(outline)],
        u = along_is_y ? a[1] : a[0],
        v = along_is_y ? b[1] : b[0],
        c = along_is_y ? a[0] : a[1],
        d = along_is_y ? b[0] : b[1],
        cross = abs(u - v) > 0.0000001 && ((u <= at && at < v) || (v <= at && at < u))
    )
    cross
        ? concat([c + (at - u) / (v - u) * (d - c)], _axis_hits(outline, along_is_y, at, i + 1))
        : _axis_hits(outline, along_is_y, at, i + 1);

function _max_below(xs, wall, i, best) =
    i >= len(xs) ? best :
    _max_below(xs, wall, i + 1, (xs[i] < wall - 0.0001 && xs[i] > best) ? xs[i] : best);

function _min_above(xs, wall, i, best) =
    i >= len(xs) ? best :
    _min_above(xs, wall, i + 1, (xs[i] > wall + 0.0001 && xs[i] < best) ? xs[i] : best);

function _side_far(outline, direction, along) =
    let(
        wall = _side_wall(outline, direction, along, 0),
        xs = _axis_hits(outline, abs(direction) == 1, along, 0)
    )
    direction > 0 ? _max_below(xs, wall, 0, -100000) : _min_above(xs, wall, 0, 100000);
'''.strip("\n")


def profile_has_side_boss(feats: dict) -> bool:
    return any(boss.get("axis", "Z") != "Z" for boss in feats.get("bosses") or ())


def profile_has_side_through_hole(feats: dict) -> bool:
    """True when a side boss carries a hole that passes through the wall."""
    return any(
        boss.get("axis", "Z") != "Z" and "hole_d" in boss and "hole_depth" not in boss
        for boss in feats.get("bosses") or ()
    )


def side_boss_solid(name: str, boss: dict, lang: str) -> str | list[str]:
    """Code that fuses one side boss. OpenSCAD returns one solid string.

    A frustum uses ``boss_N_d`` at the wall and ``boss_N_top_d`` at the free
    end. The solid grows outward along ``boss_N_dir``, the same as a cylinder.
    """
    along = "y" if boss["axis"] == "X" else "x"
    wall = f"_side_wall(outline, {name}_dir, {name}_{along}, {name}_d / 2)"
    tapered = "top_d" in boss
    if lang == "openscad":
        if boss["axis"] == "X":
            point = f"[{wall}, {name}_y, {name}_z]"
            rotate = f"({name}_dir > 0 ? [0, 90, 0] : [0, -90, 0])"
        else:
            point = f"[{name}_x, {wall}, {name}_z]"
            rotate = f"({name}_dir > 0 ? [-90, 0, 0] : [90, 0, 0])"
        if tapered:
            shape = f"cylinder(h={name}_h, d1={name}_d, d2={name}_top_d);"
        else:
            shape = f"cylinder(h={name}_h, d={name}_d);"
        return (f"translate({point})\n"
                f"  rotate({rotate})\n"
                f"    {shape}")
    sign = f"(1.0 if {name}_dir > 0 else -1.0)"
    if boss["axis"] == "X":
        origin = f"{wall}, {name}_y, {name}_z"
        direc = f"{sign}, 0, 0"
    else:
        origin = f"{name}_x, {wall}, {name}_z"
        direc = f"0, {sign}, 0"
    if lang == "freecad":
        if tapered:
            return [
                f"result = result.fuse(Part.makeCone({name}_d / 2, {name}_top_d / 2, {name}_h, "
                f"App.Vector({origin}), App.Vector({direc})))"
            ]
        return [
            f"result = result.fuse(Part.makeCylinder({name}_d / 2, {name}_h, "
            f"App.Vector({origin}), App.Vector({direc})))"
        ]
    if tapered:
        return [
            f"result = result.union(cq.Workplane().add(cq.Solid.makeCone("
            f"{name}_d / 2, {name}_top_d / 2, {name}_h, cq.Vector({origin}), cq.Vector({direc}))))"
        ]
    return [
        f"result = result.union(cq.Workplane().add(cq.Solid.makeCylinder("
        f"{name}_d / 2, {name}_h, cq.Vector({origin}), cq.Vector({direc}))))"
    ]


def side_boss_hole_cut(name: str, boss: dict, lang: str) -> str | list[str] | None:
    """Cutter for a hole coaxial with a side boss.

    The cylinder runs along +axis. A blind hole starts at the end face and
    is ``boss_N_hole_depth`` long, plus 1 mm past that face. A through hole
    runs from that face through the far side of the wall, 1 mm past each end.
    OpenSCAD returns one solid string. None when the boss is solid.
    """
    if "hole_d" not in boss:
        return None
    along = "y" if boss["axis"] == "X" else "x"
    wall = f"_side_wall(outline, {name}_dir, {name}_{along}, {name}_d / 2)"
    if lang == "openscad":
        free = f"({wall} + ({name}_dir > 0 ? 1 : -1) * {name}_h)"
        if "hole_depth" in boss:
            start = f"({free} - ({name}_dir > 0 ? {name}_hole_depth : 1))"
            length = f"({name}_hole_depth + 1)"
        else:
            far = f"_side_far(outline, {name}_dir, {name}_{along})"
            start = f"(({name}_dir > 0 ? {far} : {free}) - 1)"
            length = f"(abs({free} - ({far})) + 2)"
        if boss["axis"] == "X":
            point = f"{start}, {name}_y, {name}_z"
            rotate = "[0, 90, 0]"
        else:
            point = f"{name}_x, {start}, {name}_z"
            rotate = "[-90, 0, 0]"
        return (f"translate([{point}])\n"
                f"  rotate({rotate})\n"
                f"    cylinder(h={length}, d={name}_hole_d);")
    free = f"({wall} + (1.0 if {name}_dir > 0 else -1.0) * {name}_h)"
    if "hole_depth" in boss:
        start = f"({free} - ({name}_hole_depth if {name}_dir > 0 else 1))"
        length = f"({name}_hole_depth + 1)"
    else:
        far = f"_side_far(outline, {name}_dir, {name}_{along})"
        start = f"(({far} if {name}_dir > 0 else {free}) - 1)"
        length = f"(abs({free} - ({far})) + 2)"
    if boss["axis"] == "X":
        point = f"{start}, {name}_y, {name}_z"
        direc = "1, 0, 0"
    else:
        point = f"{name}_x, {start}, {name}_z"
        direc = "0, 1, 0"
    if lang == "freecad":
        return [
            f"result = result.cut(Part.makeCylinder({name}_hole_d / 2, {length}, "
            f"App.Vector({point}), App.Vector({direc})))"
        ]
    return [
        f"result = result.cut(cq.Workplane().add(cq.Solid.makeCylinder("
        f"{name}_hole_d / 2, {length}, cq.Vector({point}), cq.Vector({direc}))))"
    ]


def _circle_inside(center, radius, outline, cutouts, slack) -> bool:
    """True when the circle lies in the outline and clear of every cutout.

    ``slack`` shrinks the tested radius, so a fit that drifted by about that
    much still counts as inside.
    """
    rad = float(radius) - float(slack)
    cx, cy = float(center[0]), float(center[1])
    if not _inside_profile((cx, cy), outline, cutouts):
        return False
    if rad <= 0.05:
        return True
    for k in range(48):
        ang = 2.0 * math.pi * k / 48.0
        if not _inside_profile((cx + rad * math.cos(ang), cy + rad * math.sin(ang)),
                               outline, cutouts):
            return False
    return True


def _outward_groups(mesh, cylinders, tol, axis):
    """Coaxial outward cylinders of one radius, along ``axis``."""
    groups = []
    gtol = _eps(tol, 0.35)
    for region in cylinders:
        surface = region.surface
        if not isinstance(surface, Cylinder) or region.area < _min_area(mesh):
            continue
        if _principal_axis(surface.axis) != axis or not _outward(mesh, region, surface):
            continue
        if not _full_turn(mesh, surface, region.faces):
            continue
        point = np.asarray(surface.point, float)
        for group in groups:
            if (_perp_dist(axis, group["point"], point) <= gtol
                    and abs(group["radius"] - float(surface.radius)) <= gtol):
                group["regs"].append(region)
                group["point"] = group["point"] + point
                group["n"] += 1
                break
        else:
            groups.append({
                "point": point.copy(), "radius": float(surface.radius),
                "regs": [region], "n": 1,
            })
    for group in groups:
        group["point"] = group["point"] / group["n"]
    return groups


def _z_boss_plan(mesh, caps, cylinders, tol):
    """Straight bosses on a Z extrusion, and the end caps that belong to them.

    Returns ``(previews, drop_caps)``. A preview with ``side`` 1 stands on the
    top face. ``side`` -1 hangs from the bottom face and points along -Z. An
    outward cylinder along X or Y is a side boss, handled apart from this
    plan. No outward Z cylinder returns empty lists. A partial cylinder is
    left for the rounded-edge check.
    """
    groups = _outward_groups(mesh, cylinders, tol, 2)
    if not groups:
        return [], []
    gap = _eps(tol, 0.35)
    previews = []
    drop = []
    for group in groups:
        verts = np.vstack([
            mesh.vertices[np.unique(mesh.faces[region.faces])] for region in group["regs"]
        ])
        z0 = float(verts[:, 2].min())
        z1 = float(verts[:, 2].max())
        z_lo = _piled_end(verts, -1, tol)
        z_hi = _piled_end(verts, 1, tol)
        if z_hi - z_lo <= gap:
            raise _Reject("a boss on an extruded outline is not supported yet", 6)
        point = group["point"]
        radius = group["radius"]
        near_lo, near_hi = [], []
        for cap in caps:
            coord = _plane_coord(cap.surface, 2)
            if abs(coord - z_lo) <= gap or abs(coord - z0) <= gap:
                near_lo.append(cap)
            if abs(coord - z_hi) <= gap or abs(coord - z1) <= gap:
                near_hi.append(cap)
        hi_disk = [cap for cap in near_hi if _disk_cap(mesh, cap, point, radius, tol)]
        lo_disk = [cap for cap in near_lo if _disk_cap(mesh, cap, point, radius, tol)]
        lo_ids = {id(cap) for cap in lo_disk}
        hi_ids = {id(cap) for cap in hi_disk}
        lo_broad = [cap for cap in near_lo if id(cap) not in lo_ids]
        hi_broad = [cap for cap in near_hi if id(cap) not in hi_ids]
        flat_top = bool(hi_disk) or _absorbed_cap(verts, z_hi, point, radius, tol)
        # A broad face under the cylinder is the plate top. An extra disk there
        # is the underside of a boss that hangs off that face, not a second part.
        # The end disk is often merged into the cylinder, so the flat top can
        # also be just the vertices piled at z_hi.
        if lo_broad and flat_top:
            previews.append({
                "point": np.asarray(point, float),
                "radius": float(radius),
                "z0": z_lo,
                "z1": z1,
                "side": 1,
            })
            drop.extend(hi_disk)
            # A floor between the plate and the free end would otherwise become
            # the extrusion's top face.
            skip = {id(cap) for cap in (*hi_disk, *lo_disk, *lo_broad)}
            _drop_interior_disks(mesh, caps, drop, point, radius, z_lo, z_hi, gap, tol, skip)
            continue
        # A broad face above the cylinder is the plate bottom. The free end is
        # the disk below it, or the vertices piled there when that disk was
        # merged into the cylinder. The boss points along -Z.
        flat_bottom = bool(lo_disk) or _absorbed_cap(verts, z_lo, point, radius, tol)
        # A disk at the high end is the part of the boss top that the plate does
        # not cover: the boss circle leaves the outline, or it closes a hole.
        # The free end is still the low disk. An interior floor of a hole that
        # stops in the boss is also a disk, and it is not an extrusion end.
        if hi_broad and not lo_broad and flat_bottom:
            previews.append({
                "point": np.asarray(point, float),
                "radius": float(radius),
                "z0": z0,
                "z1": z_hi,
                "side": -1,
            })
            drop.extend(lo_disk)
            # Region equality compares face arrays, so identity is the test.
            skip = {id(cap) for cap in (*lo_disk, *hi_disk, *hi_broad)}
            for cap in caps:
                if id(cap) in skip:
                    continue
                coord = _plane_coord(cap.surface, 2)
                if (z_lo + gap < coord < z_hi - gap
                        and _disk_cap(mesh, cap, point, radius, tol)):
                    drop.append(cap)
            continue
        raise _Reject("a boss on an extruded outline is not supported yet", 6)
    tops = [item for item in previews if item["side"] > 0]
    bottoms = [item for item in previews if item["side"] < 0]
    if tops:
        base = tops[0]["z0"]
        if any(abs(item["z0"] - base) > gap for item in tops):
            raise _Reject("a boss does not start on the top face of the extruded outline", 6)
    if bottoms:
        base = bottoms[0]["z1"]
        if any(abs(item["z1"] - base) > gap for item in bottoms):
            raise _Reject(
                "a boss does not start on the bottom face of the extruded outline", 6)
    return previews, drop


def _cone_point_at(cone, z: float, axis: int = 2):
    """Point on the cone axis at world coordinate ``z``."""
    apex = np.asarray(cone.apex, float)
    direction = _unit(cone.axis)
    comp = float(direction[axis])
    if abs(comp) < 1e-9:
        return None
    return apex + direction * ((float(z) - float(apex[axis])) / comp)


def _cone_full_turn(mesh, cone, faces) -> bool:
    """True when the cone patch closes around its axis, the way a boss wall does."""
    adapter = type("_Axis", (), {})()
    adapter.axis = cone.axis
    adapter.point = np.asarray(cone.apex, float)
    span = _partial_span(mesh, adapter, faces)
    return span is None or span >= np.radians(250.0)


def _outward_cone_groups(mesh, regions, tol, axis: int = 2):
    """Coaxial outward cones along ``axis``, one group per boss wall."""
    groups = []
    gtol = _eps(tol, 0.35)
    angle_tol = math.radians(2.0)
    for region in regions:
        cone = region.surface
        if not isinstance(cone, Cone) or region.area < _min_area(mesh):
            continue
        if _principal_axis(cone.axis) != axis or not _cone_outward(mesh, region, cone):
            continue
        apex = np.asarray(cone.apex, float)
        half = float(cone.half_angle)
        for group in groups:
            if (abs(group["half"] - half) <= angle_tol
                    and _perp_dist(axis, group["apex"], apex) <= gtol):
                group["regs"].append(region)
                if region.area > group["area"]:
                    group["cone"] = cone
                    group["area"] = region.area
                    group["apex"] = apex
                    group["half"] = half
                break
        else:
            groups.append({
                "cone": cone, "apex": apex, "half": half,
                "regs": [region], "area": region.area,
            })
    return groups


def _z_cone_boss_plan(mesh, caps, regions, tol):
    """Tapered bosses on a Z extrusion, and the end caps that belong to them.

    Returns ``(previews, drop_caps, used_region_ids)``. ``side`` 1 stands on
    the top face. ``side`` -1 hangs from the bottom face and points along -Z.
    An outward Z cone that is neither of those raises :class:`_Reject`, except
    a 45 degree cone, which is left for the chamfer path. No outward cone
    returns empty lists.
    """
    groups = _outward_cone_groups(mesh, regions, tol)
    if not groups:
        return [], [], set()
    gap = _eps(tol, 0.35)
    previews = []
    drop = []
    used = set()
    forty_five = math.radians(3.0)
    for group in groups:
        cone = group["cone"]
        faces = np.concatenate([region.faces for region in group["regs"]])
        near_45 = abs(float(cone.half_angle) - math.pi / 4.0) <= forty_five
        if not _cone_full_turn(mesh, cone, faces):
            # A 45 degree fragment is a chamfer. Any other partial turn is not
            # a boss wall: a drafted vertical corner is one of those cones, and
            # the fillet path names it. A full turn is still required of a boss.
            continue
        verts = np.vstack([
            mesh.vertices[np.unique(mesh.faces[region.faces])] for region in group["regs"]
        ])
        z0 = float(verts[:, 2].min())
        z1 = float(verts[:, 2].max())
        z_lo = _piled_end(verts, -1, tol)
        z_hi = _piled_end(verts, 1, tol)
        if z_hi - z_lo <= gap:
            if near_45:
                continue
            raise _Reject("a tapered boss on an extruded outline is not supported yet", 6)
        r_lo = _cone_radius_at(cone, z_lo, 2)
        r_hi = _cone_radius_at(cone, z_hi, 2)
        if not (math.isfinite(r_lo) and math.isfinite(r_hi) and r_lo > gap and r_hi > gap):
            if near_45:
                continue
            raise _Reject("a tapered boss on an extruded outline is not supported yet", 6)
        center_lo = _cone_point_at(cone, z_lo, 2)
        center_hi = _cone_point_at(cone, z_hi, 2)
        if center_lo is None or center_hi is None:
            raise _Reject("a tapered boss on an extruded outline is not supported yet", 6)
        if math.hypot(center_lo[0] - center_hi[0], center_lo[1] - center_hi[1]) > gap:
            raise _Reject("a tapered boss on an extruded outline is not supported yet", 6)
        point = np.asarray(center_lo, float)
        near_lo, near_hi = [], []
        for cap in caps:
            coord = _plane_coord(cap.surface, 2)
            if abs(coord - z_lo) <= gap or abs(coord - z0) <= gap:
                near_lo.append(cap)
            if abs(coord - z_hi) <= gap or abs(coord - z1) <= gap:
                near_hi.append(cap)
        hi_disk = [cap for cap in near_hi if _disk_cap(mesh, cap, point, r_hi, tol)]
        lo_disk = [cap for cap in near_lo if _disk_cap(mesh, cap, point, r_lo, tol)]
        lo_ids = {id(cap) for cap in lo_disk}
        hi_ids = {id(cap) for cap in hi_disk}
        lo_broad = [cap for cap in near_lo if id(cap) not in lo_ids]
        hi_broad = [cap for cap in near_hi if id(cap) not in hi_ids]
        flat_top = bool(hi_disk) or _absorbed_cap(verts, z_hi, point, r_hi, tol)
        if lo_broad and flat_top:
            previews.append({
                "point": np.asarray(center_lo, float),
                "radius": max(float(r_lo), float(r_hi)),
                "z0": z_lo,
                "z1": z1,
                "z_hi": z_hi,
                "cone": cone,
                "side": 1,
            })
            drop.extend(hi_disk)
            used.update(id(region) for region in group["regs"])
            skip = {id(cap) for cap in (*hi_disk, *lo_disk, *lo_broad)}
            _drop_interior_disks(
                mesh, caps, drop, center_lo, max(float(r_lo), float(r_hi)),
                z_lo, z_hi, gap, tol, skip)
            continue
        # A broad face above the cone is the plate bottom. The free end is the
        # disk below it, or the vertices piled there when that disk was merged
        # into the cone. The boss points along -Z. A disk at the high end is
        # the part of the face the plate does not cover, or it closes a hole.
        flat_bottom = bool(lo_disk) or _absorbed_cap(verts, z_lo, center_lo, r_lo, tol)
        if hi_broad and not lo_broad and flat_bottom:
            previews.append({
                "point": np.asarray(center_hi, float),
                "radius": max(float(r_lo), float(r_hi)),
                "z0": z0,
                "z1": z_hi,
                "z_lo": z_lo,
                "z_hi": z_hi,
                "cone": cone,
                "side": -1,
            })
            drop.extend(lo_disk)
            used.update(id(region) for region in group["regs"])
            skip = {id(cap) for cap in (*lo_disk, *hi_disk, *hi_broad)}
            wider = max(float(r_lo), float(r_hi))
            for cap in caps:
                if id(cap) in skip:
                    continue
                coord = _plane_coord(cap.surface, 2)
                if (z_lo + gap < coord < z_hi - gap
                        and _disk_cap(mesh, cap, center_hi, wider, tol)):
                    drop.append(cap)
            continue
        if near_45:
            continue
        raise _Reject("a tapered boss on an extruded outline is not supported yet", 6)
    tops = [item for item in previews if item["side"] > 0]
    bottoms = [item for item in previews if item["side"] < 0]
    if tops:
        base = tops[0]["z0"]
        if any(abs(item["z0"] - base) > gap for item in tops):
            raise _Reject("a boss does not start on the top face of the extruded outline", 6)
    if bottoms:
        base = bottoms[0]["z1"]
        if any(abs(item["z1"] - base) > gap for item in bottoms):
            raise _Reject(
                "a boss does not start on the bottom face of the extruded outline", 6)
    return previews, drop, used


def _attach_frustum_rounds(mesh, previews, tori, caps, tol):
    """Name a free-end round on each frustum preview the torus belongs to.

    Returns ``(used torus ids, end disks to drop)``. The cone wall stops
    where the fillet starts; the preview's free end moves out to the plane
    so ``boss_N_top_d`` stays the sharp diameter and ``boss_N_top_r`` is the
    round. A torus that does not meet one preview is left unused.
    """
    used = set()
    extra = []
    slack = max(8.0 * tol, 0.45)
    for reg in tori:
        torus = reg.surface
        if not isinstance(torus, Torus) or torus.inner or torus.minor <= 0.0:
            continue
        axis = np.asarray(torus.axis, float)
        axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
        if abs(float(axis[2])) < 0.98:
            continue
        minor = float(torus.minor)
        center = np.asarray(torus.center, float)
        plane_z = float(center[2] + axis[2] * minor)
        for preview in previews:
            if "top_r" in preview:
                continue
            point = np.asarray(preview["point"], float)
            if math.hypot(point[0] - center[0], point[1] - center[1]) > max(5.0 * tol, 0.35):
                continue
            side = int(preview.get("side", 1))
            if side > 0:
                end_z = float(preview["z_hi"])
                face_z = float(preview["z0"])
            else:
                end_z = float(preview.get("z_lo", preview["z0"]))
                face_z = float(preview["z1"])
            if side > 0 and plane_z < end_z - slack:
                continue
            if side < 0 and plane_z > end_z + slack:
                continue
            if abs(plane_z - end_z) > minor + slack:
                continue
            cone = preview["cone"]
            r_face = _cone_radius_at(cone, face_z, 2)
            r_sharp = _cone_radius_at(cone, plane_z, 2)
            height = abs(plane_z - face_z)
            pred = frustum_end_major(r_face, r_sharp, height, minor)
            if pred is None or abs(pred[0] - float(torus.major)) > max(slack, 0.35 * minor):
                continue
            preview["top_r"] = minor
            if side > 0:
                preview["z_hi"] = plane_z
                preview["z1"] = max(float(preview["z1"]), plane_z)
            else:
                preview["z_lo"] = plane_z
                preview["z0"] = min(float(preview["z0"]), plane_z)
            used.add(id(reg))
            for cap in caps:
                if abs(_plane_coord(cap.surface, 2) - plane_z) <= max(6.0 * tol, 0.3):
                    extra.append(cap)
            break
    return used, extra


def _cone_boss_features(previews, tol, origin, length, outline, cutouts, plane_coords):
    """Boss dicts for cone previews already accepted as top or bottom bosses.

    ``boss_N_d`` is the diameter at the face. ``boss_N_top_d`` is the free end,
    and only when the two differ by more than the usual radius gap. A bottom
    boss has ``from`` -1.
    """
    if not previews:
        return []
    gap = _eps(tol)
    top = float(origin + length)
    slack = max(4.0 * tol, 0.2)
    snap = max(2.0 * tol, 0.08)
    bosses = []
    for preview in previews:
        cone = preview["cone"]
        side = int(preview.get("side", 1))
        if side < 0:
            z_face = _snap(float(preview["z1"]), plane_coords[2], snap)
            z_free = _snap(float(preview.get("z_lo", preview["z0"])), plane_coords[2], snap)
            if abs(z_face - float(origin)) > gap:
                raise Unsupported(
                    "a boss does not start on the bottom face of the extruded outline")
            height = float(origin) - z_free
            face_z, free_z = z_face, z_free
        else:
            z_face = _snap(float(preview["z0"]), plane_coords[2], snap)
            z_free = _snap(float(preview["z_hi"]), plane_coords[2], snap)
            if abs(z_face - top) > gap:
                raise Unsupported("a boss does not start on the top face of the extruded outline")
            height = z_free - top
            face_z, free_z = z_face, z_free
        if height <= gap:
            raise Unsupported("a tapered boss on an extruded outline is not supported yet")
        center_pt = _cone_point_at(cone, face_z, 2)
        if center_pt is None:
            raise Unsupported("a tapered boss on an extruded outline is not supported yet")
        r_face = _cone_radius_at(cone, face_z, 2)
        r_free = _cone_radius_at(cone, free_z, 2)
        if not (math.isfinite(r_face) and math.isfinite(r_free) and r_face > gap and r_free > gap):
            raise Unsupported("a tapered boss on an extruded outline is not supported yet")
        center = (float(center_pt[0]), float(center_pt[1]))
        for radius in (r_face, r_free):
            if not _circle_inside(center, radius, outline, cutouts, slack):
                raise Unsupported("a boss is partly outside the extruded outline")
        boss = {
            "d": 2.0 * float(r_face),
            "h": float(height),
            "axis": "Z",
            "from": side,
            "x": center[0],
            "y": center[1],
        }
        if real_taper(boss["d"], 2.0 * float(r_free), tol):
            boss["top_d"] = 2.0 * float(r_free)
        if "top_r" in preview and "top_d" in boss:
            boss["top_r"] = float(preview["top_r"])
        bosses.append(boss)
    return bosses


def _within_bosses(points, previews, gap) -> bool:
    """True when every point sits inside some preview boss."""
    if len(points) == 0:
        return True
    for point in np.asarray(points, float):
        covered = False
        for boss in previews:
            if point[2] < boss["z0"] - gap or point[2] > boss["z1"] + gap:
                continue
            if math.hypot(point[0] - boss["point"][0], point[1] - boss["point"][1]) <= boss["radius"] + gap:
                covered = True
                break
        if not covered:
            return False
    return True


def _bosses_outside(previews, outline, cutouts, tol) -> bool:
    slack = max(4.0 * tol, 0.2)
    for boss in previews:
        center = (float(boss["point"][0]), float(boss["point"][1]))
        if not _circle_inside(center, boss["radius"], outline, cutouts, slack):
            return True
    return False


def _loops_of(built):
    """Polygon entries and the raw point lists of curve entries."""
    if built is None:
        return None, None
    polygons = [item for item in built if item[1] == "polygon"]
    curves = [item[2] for item in built if item[1] == "curve"]
    return polygons, curves


def _merge_equal_radii(segs, gap):
    """Join coaxial cylinders of one radius that already meet."""
    merged = []
    for seg in segs:
        if (merged and merged[-1].kind == "cylinder" and seg.kind == "cylinder"
                and abs(merged[-1].zb - seg.za) <= gap
                and abs(merged[-1].ra - seg.ra) <= gap
                and abs(merged[-1].rb - seg.rb) <= gap):
            merged[-1].zb = seg.zb
            continue
        merged.append(seg)
    return merged


def _boss_host(xy, radius, bosses, gap):
    """``(index, kind)`` for a hole circle against the boss disks.

    ``kind`` is ``inside`` (fully in exactly one boss), ``overlap`` (meets a
    boss but is not inside it), ``many``, or ``clear``. The limit is the
    smaller end, so a hole that fits the base and breaks the tapered top is
    not treated as inside.
    """
    x, y = float(xy[0]), float(xy[1])
    inside = []
    overlap = False
    for index, boss in enumerate(bosses):
        if boss.get("axis", "Z") != "Z":
            continue
        dist = math.hypot(x - boss["x"], y - boss["y"])
        limit = _boss_wall_radius(boss)
        if dist + float(radius) <= limit + gap:
            inside.append(index)
        elif dist < limit + float(radius) - gap:
            overlap = True
    if len(inside) > 1:
        return None, "many"
    if len(inside) == 1 and not overlap:
        return inside[0], "inside"
    if overlap or inside:
        return None, "overlap"
    return None, "clear"


def _perp_dist(axis: int, p, q) -> float:
    d = np.asarray(p, float) - np.asarray(q, float)
    d[axis] = 0.0
    return float(np.linalg.norm(d))


def _hole_segments(m, regs, ax, tol):
    """Axial pieces of one coaxial hole. The caller snaps the ends onto planes."""
    segs = []
    for r in regs:
        s = r.surface
        verts = m.vertices[np.unique(m.faces[r.faces])]
        along = verts[:, ax]
        segs.append(Segment("cylinder", float(along.min()), float(along.max()),
                            float(s.radius), float(s.radius)))
    segs.sort(key=lambda s: s.za)
    gap = _eps(tol)
    for a, b in zip(segs, segs[1:]):
        if abs(a.zb - b.za) <= gap:
            mid = 0.5 * (a.zb + b.za)
            a.zb = b.za = mid
    return segs


def _top_bosses(mesh, outward_regs, tol, axis, origin, length, outline, cutouts, plane_coords):
    """Straight cylindrical bosses on the top or bottom face of a Z extrusion.

    ``from`` is 1 on the top face and -1 on the bottom face (along -Z). Other
    outward cylinders are refused here, with a message that says which.
    """
    if not outward_regs:
        return []
    if axis != 2:
        for region in outward_regs:
            if _principal_axis(region.surface.axis) != axis:
                raise Unsupported(
                    "a boss on a side face of an extruded outline is not supported yet")
        raise Unsupported("a boss on an extruded outline is not supported yet")
    for region in outward_regs:
        if _principal_axis(region.surface.axis) != 2:
            raise Unsupported("a boss on a side face of an extruded outline is not supported yet")
    groups = _outward_groups(mesh, outward_regs, tol, 2)
    gap = _eps(tol)
    top = float(origin + length)
    slack = max(4.0 * tol, 0.2)
    bosses = []
    for group in groups:
        verts = np.vstack([
            mesh.vertices[np.unique(mesh.faces[region.faces])] for region in group["regs"]
        ])
        # A noisy cap plane can sit further from the true end than the vertices
        # piled on it. Snap only when the plane is already that close.
        snap = max(2.0 * tol, 0.08)
        z0 = _snap(_piled_end(verts, -1, tol), plane_coords[2], snap)
        z1 = _snap(_piled_end(verts, 1, tol), plane_coords[2], snap)
        if abs(z0 - top) <= gap:
            height = z1 - top
            side = 1
        elif z0 < origin - gap and abs(z1 - origin) <= gap:
            height = origin - z0
            side = -1
        elif z0 < origin - gap and z1 <= origin + gap:
            raise Unsupported(
                "a boss does not start on the bottom face of the extruded outline")
        else:
            raise Unsupported("a boss does not start on the top face of the extruded outline")
        if height <= gap:
            raise Unsupported("a boss on an extruded outline is not supported yet")
        center = (float(group["point"][0]), float(group["point"][1]))
        if not _circle_inside(center, group["radius"], outline, cutouts, slack):
            raise Unsupported("a boss is partly outside the extruded outline")
        bosses.append({
            "d": 2.0 * float(group["radius"]),
            "h": float(height),
            "axis": "Z",
            "from": side,
            "x": center[0],
            "y": center[1],
        })
    bosses.sort(key=lambda boss: (boss["x"], boss["y"], boss["d"]))
    return bosses


def _z_boss_free(boss, origin, length) -> tuple[float, bool]:
    """``(free_z, opens_high)`` of a Z boss.

    ``opens_high`` is true when the free end is the high Z, a top boss.
    """
    height = float(boss["h"])
    if boss.get("from", 1) < 0:
        return float(origin) - height, False
    return float(origin + length) + height, True


def _wall_center(mesh, regs, axis, point):
    """Median of the wall vertices, in the plane perpendicular to ``axis``.

    The fitted axis of a noisy cylinder can sit just past the rounding step,
    so the named centre moves by a tenth and the hole wall misses the gate.
    The median of the vertices stays on the wall.
    """
    if not regs:
        return np.asarray(point, float)
    verts = np.vstack([
        mesh.vertices[np.unique(mesh.faces[region.faces])] for region in regs
    ])
    if len(verts) < 12:
        return np.asarray(point, float)
    center = np.asarray(point, float).copy()
    for i in range(3):
        if i != axis:
            center[i] = float(np.median(verts[:, i]))
    return center


def _remeasure_cylinder(mesh, regs, seg, axis, tol):
    """Piled ends of one cylinder, before they are snapped onto a cap.

    A blind floor is often absorbed into the wall. The furthest vertex then
    sits past the floor, and the median of the pile is the end. The caller
    snaps the open end onto the free-end cap. The floor is left on that
    median unless a plane is already within a tight band: a noisy floor disk
    can sit further off than the wall does.
    """
    if mesh is None or not regs:
        return None
    trial = [Segment("cylinder", float(seg.za), float(seg.zb), float(seg.ra), float(seg.rb))]
    _retarget_hole_ends(mesh, regs, trial, axis, tol)
    za, zb = float(trial[0].za), float(trial[0].zb)
    if zb <= za + 1e-6:
        return None
    return za, zb


def _narrows_inward(cone, opens_high: bool, gap: float) -> bool:
    """True when the cone gets smaller away from the opening."""
    low, high = float(cone.ra), float(cone.rb)
    if opens_high:
        return low + gap < high
    return high + gap < low


def _closes_to_a_point(cone, gap: float) -> bool:
    """True when the narrow end of ``cone`` is the apex, not a flat frustum.

    A noisy apex sits a few tenths off the fitted point. A truncated cone,
    such as a chamfer on the inner end, stays wide there.
    """
    ra, rb = float(cone.ra), float(cone.rb)
    wide = max(ra, rb)
    narrow = min(ra, rb)
    if wide <= gap or narrow > 0.35 * wide:
        return False
    surface = getattr(cone, "cone", None)
    if surface is not None and _principal_axis(surface.axis) == 2:
        apex_z = float(np.asarray(surface.apex, float)[2])
        narrow_z = float(cone.za if ra <= rb else cone.zb)
        if abs(narrow_z - apex_z) <= max(2.0 * gap, 0.5):
            return True
    return narrow <= gap


def _drill_cylinder_and_tip(segs, gap: float) -> dict | None:
    """One cylinder plus a cone that closes to a point on its inner end.

    ``depth`` is the cylindrical length. ``from`` is +1 when the high end is
    the mouth. ``tip_z`` is the apex. None when this is a countersink, a
    through-hole, or a cone that does not come to a point.
    """
    cones = [seg for seg in segs if getattr(seg, "kind", "cylinder") == "cone"]
    cylinders = [seg for seg in segs if getattr(seg, "kind", "cylinder") == "cylinder"]
    if len(cones) != 1 or len(cylinders) != 1:
        return None
    cone, wall = cones[0], cylinders[0]
    if not _closes_to_a_point(cone, gap):
        return None
    if float(cone.ra) <= float(cone.rb):
        wide_z, wide_r, tip_z = float(cone.zb), float(cone.rb), float(cone.za)
    else:
        wide_z, wide_r, tip_z = float(cone.za), float(cone.ra), float(cone.zb)
    if abs(wide_r - float(wall.ra)) > max(gap, 0.35):
        return None
    # Noise pushes the cylinder and the cone across the junction, so the two
    # recorded ends overlap instead of meeting. The junction is their middle.
    za, zb = float(wall.za), float(wall.zb)
    join = max(float(gap), 0.6)
    if abs(wide_z - za) <= abs(wide_z - zb):
        inner_end, mouth = za, zb
        opens_high = True
    else:
        inner_end, mouth = zb, za
        opens_high = False
    if abs(wide_z - inner_end) > join:
        return None
    inner = 0.5 * (wide_z + inner_end)
    if opens_high and not tip_z < inner - 0.5 * gap:
        return None
    if not opens_high and not tip_z > inner + 0.5 * gap:
        return None
    depth = abs(mouth - inner)
    if depth <= gap:
        return None
    angle = _csk_angle(cone)
    if angle is None or angle <= 0.0 or angle >= 180.0:
        return None
    return {
        "d": 2.0 * float(wall.ra),
        "depth": float(depth),
        "from": 1 if opens_high else -1,
        "tip_angle": float(angle),
        "mouth": float(mouth),
        "tip_z": float(tip_z),
    }


def _tip_is_short(pointed: dict, origin: float, top: float, gap: float) -> bool:
    """The apex stays short of the far face of the plate."""
    tip = float(pointed["tip_z"])
    if pointed["from"] > 0:
        return tip > float(origin) + gap
    return tip < float(top) - gap


def _drill_point_on_boss(segs, point, bosses, origin, length, gap) -> bool:
    """A cone closes the inner end of a hole that opens on a boss free end.

    A countersink is the other way around: the cone is the mouth, and the
    cylinder continues inward. That stays on the countersink path.
    """
    cones = [seg for seg in segs if getattr(seg, "kind", "cylinder") == "cone"]
    cylinders = [seg for seg in segs if getattr(seg, "kind", "cylinder") == "cylinder"]
    if not cones or len(cylinders) > 1 or not bosses:
        return False
    radius = max(float(seg.ra) for seg in (cylinders or cones))
    host, kind = _boss_host((float(point[0]), float(point[1])), radius, bosses, gap)
    if kind != "inside":
        return False
    free, opens_high = _z_boss_free(bosses[host], origin, length)
    for cone in cones:
        if not _narrows_inward(cone, opens_high, gap):
            continue
        wide_z = float(cone.zb if opens_high else cone.za)
        wide_r = max(float(cone.ra), float(cone.rb))
        if not cylinders:
            tip_z = float(cone.za if opens_high else cone.zb)
            if abs(wide_z - free) <= gap and abs(tip_z - free) > gap:
                return True
            continue
        wall = cylinders[0]
        mouth = float(wall.zb if opens_high else wall.za)
        inner = float(wall.za if opens_high else wall.zb)
        if abs(mouth - free) > gap or abs(wide_z - inner) > gap:
            continue
        if abs(wide_r - float(wall.ra)) <= gap:
            return True
    return False


def _from_plate_bottom(za, zb, origin, top, free, gap):
    """``"through"``, ``"blind"``, or None for a span that opens on the plate bottom.

    A blind span's floor sits above the plate top and short of the boss free
    end. A span that reaches that free end is the through-hole.
    """
    if abs(float(za) - float(origin)) > gap or float(zb) <= float(top) + gap:
        return None
    if abs(float(zb) - float(free)) <= gap:
        return "through"
    if float(zb) < float(free) - gap:
        return "blind"
    return None


def _from_plate_top(za, zb, origin, top, free, gap):
    """``"through"``, ``"blind"``, or None for a span that opens on the plate top.

    A blind span's floor sits below the plate bottom and short of the bottom
    boss free end. A span that reaches that free end is the through-hole.
    """
    if abs(float(zb) - float(top)) > gap or float(za) >= float(origin) - gap:
        return None
    if abs(float(za) - float(free)) <= gap:
        return "through"
    if float(za) > float(free) + gap:
        return "blind"
    return None


def _bottom_mouth_spans(za, zb, mesh, regs, seg, planes, axis, tol, gap):
    """``(za, zb)`` candidates, the remeasured floor first, then the snapped span.

    The mouth takes the loose snap. The floor takes the tight one, the same
    rule as a blind hole that opens on the free end.
    """
    spans = []
    measured = _remeasure_cylinder(mesh, regs, seg, axis, tol)
    if measured is not None:
        mza, mzb = measured
        floor_gap = max(2.0 * float(tol), 0.08)
        spans.append((_snap(mza, planes, gap), _snap(mzb, planes, floor_gap)))
    spans.append((float(za), float(zb)))
    return spans


def _top_mouth_spans(za, zb, mesh, regs, seg, planes, axis, tol, gap):
    """``(za, zb)`` candidates. The high end is the mouth, the low end the floor.

    The mouth takes the loose snap. The floor takes the tight one, the same
    rule as a blind hole that opens on the free end of a top boss.
    """
    spans = []
    measured = _remeasure_cylinder(mesh, regs, seg, axis, tol)
    if measured is not None:
        mza, mzb = measured
        floor_gap = max(2.0 * float(tol), 0.08)
        spans.append((_snap(mza, planes, floor_gap), _snap(mzb, planes, gap)))
    spans.append((float(za), float(zb)))
    return spans


def _blind_from_free_end(za, zb, free, opens_high, origin, top, gap):
    """Depth from the free end, or None when this span is not that hole.

    The floor stays short of the far face of the plate.
    """
    if zb <= za + gap:
        return None
    if opens_high:
        if abs(zb - free) <= gap and za > float(origin) + gap:
            return free - za
        return None
    if abs(za - free) <= gap and zb < top - gap:
        return zb - free
    return None


def _hole_in_z_boss(segs, point, bosses, origin, length, gap, mesh=None, regs=(),
                    planes=(), axis=2, tol=0.01):
    """A Z hole that belongs to one boss, or None when it misses every boss.

    ``{"kind": "through", "boss": n}`` comes out the far end. ``{"kind":
    "blind", ...}`` opens on the free end and stops inside the boss or inside
    the plate. ``boss`` is 1-based. A cone that closes to a point on that
    inner end is a drill point: ``tip_angle`` is the included angle, and
    ``depth`` stays the cylindrical part. A flat blind hole that opens on the
    plate bottom and stops inside a top boss is the same kind, with
    ``stops_in`` instead of ``boss`` and ``from`` -1: ``depth`` is measured
    from the bottom face, and the floor sits above the plate top. A flat
    blind hole that opens on the plate top and stops inside a bottom boss is
    the same kind, with ``stops_in`` and ``from`` 1: ``depth`` is measured
    from the top face, and the floor sits below the plate bottom. A drill
    point on either floor uses ``tip_angle`` the same way. A cone on the inner
    end that does not close to a point stays refused.
    """
    if not bosses or not segs:
        return None
    pointed = _drill_cylinder_and_tip(segs, gap)
    if pointed is not None:
        host, kind = _boss_host(
            (float(point[0]), float(point[1])), pointed["d"] / 2.0, bosses, gap)
        if kind == "inside":
            boss = bosses[host]
            free, opens_high = _z_boss_free(boss, origin, length)
            on_free = (
                (opens_high and pointed["from"] > 0) or (not opens_high and pointed["from"] < 0)
            ) and abs(pointed["mouth"] - free) <= gap
            top = float(origin + length)
            if not on_free:
                tip = float(pointed["tip_z"])
                # Drilled up from the plate bottom, with the point still inside the boss.
                floor = float(pointed["mouth"]) + float(pointed["depth"])
                from_bottom = (
                    opens_high and pointed["from"] < 0
                    and abs(float(pointed["mouth"]) - float(origin)) <= gap
                )
                if from_bottom and floor > top + gap and floor < free - gap and tip < free - gap:
                    return {
                        "kind": "blind",
                        "stops_in": host + 1,
                        "depth": float(pointed["depth"]),
                        "from": -1,
                        "d": float(pointed["d"]),
                        "tip_angle": float(pointed["tip_angle"]),
                    }
                if from_bottom and (floor >= free - gap or tip >= free - gap):
                    raise Unsupported(
                        "a drill point on a blind hole breaks through the far face")
                # Drilled down from the plate top, with the point still inside the boss.
                floor = float(pointed["mouth"]) - float(pointed["depth"])
                from_top = (
                    not opens_high and pointed["from"] > 0
                    and abs(float(pointed["mouth"]) - top) <= gap
                )
                if from_top and floor < float(origin) - gap and floor > free + gap and tip > free + gap:
                    return {
                        "kind": "blind",
                        "stops_in": host + 1,
                        "depth": float(pointed["depth"]),
                        "from": 1,
                        "d": float(pointed["d"]),
                        "tip_angle": float(pointed["tip_angle"]),
                    }
                if from_top and (floor <= free + gap or tip <= free + gap):
                    raise Unsupported(
                        "a drill point on a blind hole breaks through the far face")
                raise Unsupported("a hole that stops inside a boss is not supported yet")
            if not _tip_is_short(pointed, float(origin), top, gap):
                raise Unsupported("a drill point on a blind hole breaks through the far face")
            return {
                "kind": "blind",
                "boss": host + 1,
                "depth": float(pointed["depth"]),
                "from": int(pointed["from"]),
                "d": float(pointed["d"]),
                "tip_angle": float(pointed["tip_angle"]),
            }
        if kind != "clear":
            raise Unsupported("a hole meets a boss but does not pass through it")
        return None
    if _drill_point_on_boss(segs, point, bosses, origin, length, gap):
        raise Unsupported("a drill point on a blind hole is not supported yet")
    if len(segs) != 1 or getattr(segs[0], "kind", "cylinder") != "cylinder":
        return None
    seg = segs[0]
    top = float(origin + length)
    za, zb = float(seg.za), float(seg.zb)
    xy = (float(point[0]), float(point[1]))
    radius = float(seg.ra)
    # Top boss: the wall starts on the plate bottom and runs up into the boss.
    # Reaching the free end is a through-hole. Stopping short of it, above the
    # plate top, is a blind hole measured from the bottom face.
    if abs(za - float(origin)) <= gap and zb > top + gap:
        host, kind = _boss_host(xy, radius, bosses, gap)
        if kind == "clear":
            return None
        if kind != "inside":
            raise Unsupported("a hole meets a boss but does not pass through it")
        if bosses[host].get("from", 1) < 0:
            raise Unsupported("a hole meets a boss but does not pass through it")
        free_z, _opens_high = _z_boss_free(bosses[host], origin, length)
        spans = _bottom_mouth_spans(za, zb, mesh, regs, seg, planes, axis, tol, gap)
        labelled = [
            (_from_plate_bottom(mza, mzb, origin, top, free_z, gap), mzb)
            for mza, mzb in spans
        ]
        if any(label == "through" for label, _mzb in labelled):
            return {"kind": "through", "boss": host + 1}
        for label, mzb in labelled:
            if label != "blind":
                continue
            return {
                "kind": "blind",
                "stops_in": host + 1,
                "depth": float(mzb - float(origin)),
                "from": -1,
                "d": 2.0 * radius,
            }
        raise Unsupported("a hole that stops inside a boss is not supported yet")
    host, kind = _boss_host(xy, radius, bosses, gap)
    if kind == "clear":
        return None
    if kind != "inside":
        if za < float(origin) - gap or zb > top + gap:
            raise Unsupported("a hole meets a boss but does not pass through it")
        return None
    boss = bosses[host]
    free, opens_high = _z_boss_free(boss, origin, length)
    if not opens_high and abs(za - free) <= gap and abs(zb - top) <= gap:
        return {"kind": "through", "boss": host + 1}
    measured = _remeasure_cylinder(mesh, regs, seg, axis, tol)
    spans = []
    if measured is not None:
        mza, mzb = measured
        # Loose snap on the mouth, tight snap on the floor. See _remeasure_cylinder.
        floor_gap = max(2.0 * float(tol), 0.08)
        if opens_high:
            mzb = _snap(mzb, planes, gap)
            mza = _snap(mza, planes, floor_gap)
        else:
            mza = _snap(mza, planes, gap)
            mzb = _snap(mzb, planes, floor_gap)
        spans.append((mza, mzb))
    spans.append((za, zb))
    for mza, mzb in spans:
        depth = _blind_from_free_end(mza, mzb, free, opens_high, origin, top, gap)
        if depth is None or depth <= gap:
            continue
        return {
            "kind": "blind",
            "boss": host + 1,
            "depth": float(depth),
            "from": 1 if opens_high else -1,
            "d": 2.0 * radius,
        }
    # Bottom boss: the wall runs down from the plate top into the foot.
    # Reaching the free end is a through-hole. Stopping short of it, below
    # the plate bottom, is a blind hole measured from the top face.
    if not opens_high:
        spans = _top_mouth_spans(za, zb, mesh, regs, seg, planes, axis, tol, gap)
        labelled = [
            (_from_plate_top(mza, mzb, origin, top, free, gap), mza)
            for mza, mzb in spans
        ]
        if any(label == "through" for label, _mza in labelled):
            return {"kind": "through", "boss": host + 1}
        for label, mza in labelled:
            if label != "blind":
                continue
            return {
                "kind": "blind",
                "stops_in": host + 1,
                "depth": float(top - mza),
                "from": 1,
                "d": 2.0 * radius,
            }
    if not opens_high and (za < float(origin) - gap or zb > top + gap):
        raise Unsupported("a hole that stops inside a boss is not supported yet")
    return None


def _plate_drill_point(segs, point, bosses, origin, length, gap):
    """A drill-point blind hole that opens on the top or bottom face.

    None when the circle lies in a boss (that path is :func:`_hole_in_z_boss`)
    or the mouth is not on a plate face. The apex has to stay short of the
    far face. ``depth`` is the cylindrical part.
    """
    pointed = _drill_cylinder_and_tip(segs, gap)
    if pointed is None:
        return None
    if bosses:
        _host, kind = _boss_host(
            (float(point[0]), float(point[1])), pointed["d"] / 2.0, bosses, gap)
        if kind != "clear":
            return None
    top = float(origin + length)
    origin = float(origin)
    if pointed["from"] > 0:
        if abs(pointed["mouth"] - top) > gap:
            return None
    elif abs(pointed["mouth"] - origin) > gap:
        return None
    if not _tip_is_short(pointed, origin, top, gap):
        raise Unsupported("a drill point on a blind hole breaks through the far face")
    return {
        "kind": "blind",
        "depth": float(pointed["depth"]),
        "from": int(pointed["from"]),
        "d": float(pointed["d"]),
        "tip_angle": float(pointed["tip_angle"]),
    }


def _apply_cbore(feat, stepped):
    if "cbore_d" in stepped:
        feat["cbore_d"] = stepped["cbore_d"]
        feat["cbore_depth"] = stepped["cbore_depth"]
        feat["from"] = stepped["from"]
    return feat


def _apply_step(feat, stepped):
    """Copy a counterbore or a countersink onto ``feat``."""
    feat = _apply_cbore(feat, stepped)
    if "csk_d" in stepped:
        feat["csk_d"] = stepped["csk_d"]
        feat["csk_angle"] = stepped["csk_angle"]
        feat["from"] = stepped["from"]
    return feat


def _csk_angle(seg) -> float | None:
    cone = getattr(seg, "cone", None)
    if cone is not None:
        return 2.0 * math.degrees(float(cone.half_angle))
    height = float(seg.zb - seg.za)
    if height <= 1e-6:
        return None
    return 2.0 * math.degrees(math.atan2(abs(float(seg.rb) - float(seg.ra)), height))


def _countersunk_through(segs, lo: float, hi: float, gap: float) -> dict | None:
    """A through-hole with a conical mouth on one end, spanning ``lo``..``hi``.

    The cone opens toward the face (radius grows that way) and meets the
    cylinder. The included angle is ``hole_N_csk_angle``, the same name a box
    uses. A 45 degree mouth is the 90 degree case of that angle.
    """
    if len(segs) != 2:
        return None
    if abs(float(segs[0].za) - lo) > gap or abs(float(segs[-1].zb) - hi) > gap:
        return None
    if abs(float(segs[0].zb) - float(segs[1].za)) > gap:
        return None
    first, second = segs
    if first.kind == "cylinder" and second.kind == "cone":
        # mouth on the high face
        if float(second.rb) <= float(second.ra) + gap:
            return None
        if abs(float(second.ra) - float(first.ra)) > gap:
            return None
        angle = _csk_angle(second)
        if angle is None:
            return None
        return {"d": 2.0 * float(first.ra), "csk_d": 2.0 * float(second.rb),
                "csk_angle": angle, "from": 1}
    if first.kind == "cone" and second.kind == "cylinder":
        if float(first.ra) <= float(first.rb) + gap:
            return None
        if abs(float(first.rb) - float(second.ra)) > gap:
            return None
        angle = _csk_angle(first)
        if angle is None:
            return None
        return {"d": 2.0 * float(second.ra), "csk_d": 2.0 * float(first.ra),
                "csk_angle": angle, "from": -1}
    return None


def _cone_segment(m, region, ax: int):
    """One cone as a segment. Radii are refreshed after the ends snap."""
    cone = region.surface
    verts = m.vertices[np.unique(m.faces[region.faces])]
    along = verts[:, ax]
    za, zb = float(along.min()), float(along.max())
    seg = Segment("cone", za, zb, _cone_radius_at(cone, za, ax), _cone_radius_at(cone, zb, ax))
    seg.cone = cone
    return seg


def _refresh_cone_radii(segs, ax: int) -> None:
    for seg in segs:
        cone = getattr(seg, "cone", None)
        if cone is None:
            continue
        seg.ra = _cone_radius_at(cone, seg.za, ax)
        seg.rb = _cone_radius_at(cone, seg.zb, ax)


def _side_hole_floors(mesh, walls, cylinders, previews, tol):
    """Blind-hole floors on a side-boss axis. They are not outline walls.

    The disk is the size of the hole. The boss end annulus is larger, so the
    boss-end drop keeps it. A through hole has no floor.
    """
    if not previews:
        return []
    gap = _eps(tol, 0.35)
    drop = []
    seen = set()
    for boss in previews:
        axis = boss["axis"]
        point = np.asarray(boss["point"], float)
        holes = []
        for region in cylinders:
            surface = region.surface
            if not isinstance(surface, Cylinder) or region.area < _min_area(mesh):
                continue
            if _principal_axis(surface.axis) != axis or _outward(mesh, region, surface):
                continue
            if _perp_dist(axis, point, np.asarray(surface.point, float)) > gap:
                continue
            if float(surface.radius) >= float(boss["radius"]) - gap:
                continue
            holes.append(region)
        if not holes:
            continue
        radius = max(float(region.surface.radius) for region in holes)
        center = np.mean(
            [np.asarray(region.surface.point, float) for region in holes], axis=0)
        for region in walls:
            if id(region) in seen:
                continue
            if _disk_face(mesh, region, axis, center, radius, tol):
                seen.add(id(region))
                drop.append(region)
    return drop


def _side_boss_free(boss) -> tuple[float, float, float]:
    """``(wall, free, sign)`` of a side boss along its axis.

    ``sign`` is +1 when ``boss_N_dir`` is positive. The free end is the end
    face, ``wall + sign * height``.
    """
    sign = 1.0 if int(boss["dir"]) > 0 else -1.0
    wall = float(boss["x"] if boss["axis"] == "X" else boss["y"])
    return wall, wall + sign * float(boss["h"]), sign


def _side_boss_far(outline, cutouts, boss, gap) -> float | None:
    """Far side of the material interval the boss wall closes.

    ``None`` when that wall is not an end of one interval.
    """
    wall, _free, sign = _side_boss_free(boss)
    if boss["axis"] == "X":
        fixed, value = 1, float(boss["y"])
    else:
        fixed, value = 0, float(boss["x"])
    for lo, hi in _material_intervals(outline, cutouts, fixed, value):
        if sign > 0 and abs(float(hi) - wall) <= gap:
            return float(lo)
        if sign < 0 and abs(float(lo) - wall) <= gap:
            return float(hi)
    return None


def _side_boss_for_hole(axis: int, point, segs, bosses, gap):
    """The side boss this hole belongs to, or None when it misses every boss.

    A hole that cuts a side boss without sharing its axis is refused.
    """
    if not segs:
        return None
    name = _AXIS_NAME[axis]
    point = np.asarray(point, float)
    radius = max(float(seg.ra) for seg in segs)
    za = min(float(seg.za) for seg in segs)
    zb = max(float(seg.zb) for seg in segs)
    coaxial = None
    crossing = False
    for boss in bosses:
        if boss.get("axis", "Z") != name:
            continue
        center = np.array([float(boss["x"]), float(boss["y"]), float(boss["z"])], float)
        dist = _perp_dist(axis, center, point)
        boss_r = float(boss["d"]) / 2.0
        small = boss_r
        if "top_d" in boss:
            small = min(boss_r, float(boss["top_d"]) / 2.0)
        wall, free, _sign = _side_boss_free(boss)
        lo, hi = min(wall, free), max(wall, free)
        if zb < lo - gap or za > hi + gap:
            continue
        if dist <= gap:
            if radius < small - gap:
                coaxial = boss
            elif "top_d" in boss and radius + gap < max(boss_r, float(boss["top_d"]) / 2.0):
                raise Unsupported(
                    "a hole on a tapered side boss is wider than the smaller end")
            else:
                raise Unsupported("a hole along a side boss is not supported yet")
            continue
        if dist < boss_r + radius - gap:
            crossing = True
    if coaxial is not None:
        return coaxial
    if crossing:
        raise Unsupported("a hole on a side boss is not coaxial")
    return None


def _retarget_hole_ends(mesh, regs, segs, axis: int, tol: float) -> None:
    """Put the ends on the vertices piled there, not the single extreme.

    Noise pushes one vertex past the cap. A blind floor is often absorbed
    into the cylinder, so there is no plane to snap that extreme back, and
    the two extremes make the depth long.
    """
    if len(segs) != 1 or getattr(segs[0], "kind", "cylinder") != "cylinder" or not regs:
        return
    verts = np.vstack([
        mesh.vertices[np.unique(mesh.faces[region.faces])] for region in regs
    ])
    segs[0].za = _piled_along(verts, axis, -1, tol)
    segs[0].zb = _piled_along(verts, axis, 1, tol)


def _attach_side_boss_hole(boss, segs, outline, cutouts, gap) -> None:
    """Record a plain hole that opens on the boss end face.

    A through hole leaves through the far side of the wall and has no depth.
    A blind hole stores ``hole_depth``, measured from the end face.
    """
    if "hole_d" in boss:
        raise Unsupported("a hole along a side boss is not supported yet")
    if len(segs) != 1 or getattr(segs[0], "kind", "cylinder") != "cylinder":
        raise Unsupported("a hole along a side boss is not supported yet")
    seg = segs[0]
    _wall, free, sign = _side_boss_free(boss)
    za, zb = float(seg.za), float(seg.zb)
    if sign > 0:
        opened, inner = zb, za
    else:
        opened, inner = za, zb
    if abs(opened - free) > gap or abs(opened - inner) <= gap:
        raise Unsupported("a hole along a side boss is not supported yet")
    boss["hole_d"] = 2.0 * float(seg.ra)
    far = _side_boss_far(outline, cutouts, boss, gap)
    if far is not None and abs(inner - far) <= gap:
        return
    if far is None:
        raise Unsupported("a hole along a side boss is not supported yet")
    if sign > 0 and not (far + gap < inner <= opened + gap):
        raise Unsupported("a hole along a side boss is not supported yet")
    if sign < 0 and not (opened - gap <= inner < far - gap):
        raise Unsupported("a hole along a side boss is not supported yet")
    boss["hole_depth"] = abs(opened - inner)


def _cylinder_features(m, regions, tol, axis, origin, length, outline, cutouts, cones=(),
                       skip=(), cone_bosses=(), side_bosses=(), skip_side=()):
    """Through-holes, counterbored through-holes, and straight bosses on Z.

    A Z extrusion may also carry a countersunk through-hole along Z. A hole
    that continues through one boss is the same through-hole. On a top boss
    the cutter is longer by that height. On a bottom boss it also starts
    lower by that height. A flat blind hole that opens on the free end of a
    top or bottom boss keeps ``hole_N_d`` and adds ``hole_N_depth``, measured
    from that end. The floor may sit inside the boss or inside the plate. A
    flat blind hole that opens on the plate bottom and stops inside a top
    boss uses those same names. ``hole_N_depth`` is measured from the bottom
    face, and the floor sits above the plate top, short of the free end. A
    flat blind hole that opens on the plate top and stops inside a bottom
    boss uses those same names. ``hole_N_depth`` is measured from the top
    face, and the floor sits below the plate bottom, short of the free end.
    A drill point, a cone that closes to a point, is ``hole_N_tip_angle``.
    ``hole_N_depth`` stays the cylindrical part. The same point on either of
    those holes, or on a blind hole that opens on the top or bottom face of
    the extrusion and is not inside a boss, uses those names too. A cone on
    the inner end that does not close to a point is refused.
    A round hole coaxial with a side boss, opening on the end face, is
    ``boss_N_hole_d``. ``boss_N_hole_depth`` is the blind depth from that
    face. A through hole has no depth: it leaves through the far side of the
    wall. Anything else along that boss stays refused. ``skip`` is the
    vertical corner rounds already named as ``outline_fillet_r``.
    ``skip_side`` is the side-boss cylinders already named. Any other partial
    cylinder stays refused.
    """
    U, V = _PROFILE_AXES[axis]
    skip_ids = set(skip)
    side_ids = set(skip_side)
    cyl_regs = []
    outward_regs = []
    for r in regions:
        if id(r) in skip_ids:
            continue
        s = r.surface
        if not isinstance(s, Cylinder) or not len(r.faces):
            continue
        if r.area < _min_area(m):
            continue
        ax = _principal_axis(s.axis)
        if ax is None:
            raise Unsupported("curved surface whose axis is not aligned with X, Y or Z")
        span = _partial_span(m, s, r.faces)
        if span is not None and span < np.radians(250.0):
            raise Unsupported("a rounded edge is not part of an editable outline")
        if _outward(m, r, s):
            if id(r) in side_ids:
                continue
            outward_regs.append(r)
            continue
        cyl_regs.append(r)
    # snap targets: planes perpendicular to each axis
    plane_coords = {0: [], 1: [], 2: []}
    for r in regions:
        s = r.surface
        if isinstance(s, Plane) and r.area >= _min_area(m):
            for ax in range(3):
                if _attitude(s.normal, ax, 4.0) == "cap":
                    plane_coords[ax].append(_plane_coord(s, ax))
    bosses = _top_bosses(m, outward_regs, tol, axis, origin, length, outline, cutouts, plane_coords)
    if side_bosses:
        bosses.extend(side_bosses)
        bosses.sort(key=lambda boss: (boss["x"], boss["y"], boss["d"]))
    if cone_bosses and axis == 2:
        bosses.extend(_cone_boss_features(
            cone_bosses, tol, origin, length, outline, cutouts, plane_coords))
        bosses.sort(key=lambda boss: (boss["x"], boss["y"], boss["d"]))
    groups = []
    gtol = _eps(tol, 0.35)
    for r in cyl_regs:
        s = r.surface
        ax = _principal_axis(s.axis)
        pt = np.asarray(s.point, float)
        for g in groups:
            if g["axis"] == ax and _perp_dist(ax, g["point"], pt) <= gtol:
                g["regs"].append(r)
                g["point"] = g["point"] + pt
                g["n"] += 1
                break
        else:
            groups.append({"axis": ax, "point": pt.copy(), "regs": [r], "n": 1, "cones": []})
    for region in cones:
        cone = region.surface
        cax = _principal_axis(cone.axis)
        tip = np.asarray(cone.apex, float)
        host = None
        for g in groups:
            if g["axis"] == cax == 2 and _perp_dist(cax, g["point"] / g["n"], tip) <= gtol:
                host = g
                break
        if host is None:
            raise Unsupported(
                "a countersink, chamfer or draft on an extruded outline is not supported yet")
        host["cones"].append(region)
    holes = []
    gap = _eps(tol)
    for g in groups:
        ax = g["axis"]
        pt = g["point"] / g["n"]
        segs = _hole_segments(m, g["regs"], ax, tol)
        cone_regs = g.get("cones") or ()
        if cone_regs:
            # A countersink is a vertical cone on a Z extrusion. Anything else
            # (a draft, a chamfer on an X or Y hole) keeps the old refusal.
            if ax != 2 or axis != 2:
                raise Unsupported(
                    "a countersink, chamfer or draft on an extruded outline is not supported yet")
            for region in cone_regs:
                segs.append(_cone_segment(m, region, ax))
            segs.sort(key=lambda s: (s.za, 0 if s.kind == "cylinder" else 1))
        for s in segs:
            if s.kind == "cone" and ax == axis:
                # Snap the mouth onto an end face. The junction is not a cap,
                # and another hole's counterbore floor must not pull it there.
                ends = (float(origin), float(origin + length))
                s.za = _snap(s.za, ends, gap)
                s.zb = _snap(s.zb, ends, gap)
            else:
                s.za = _snap(s.za, plane_coords[ax], gap)
                s.zb = _snap(s.zb, plane_coords[ax], gap)
        if cone_regs:
            _refresh_cone_radii(segs, ax)
        for a, b in zip(segs, segs[1:]):
            if abs(a.zb - b.za) <= gap:
                mid = 0.5 * (a.zb + b.za)
                a.zb = b.za = mid
        if cone_regs:
            _refresh_cone_radii(segs, ax)
        segs = _merge_equal_radii(segs, gap)
        name = _AXIS_NAME[ax]
        if ax == axis:
            uv = (float(pt @ U), float(pt @ V))
            if not _inside_profile(uv, outline, cutouts):
                raise Unsupported("hole is outside the extruded outline")
            boss_hole = _hole_in_z_boss(
                segs, pt, bosses, origin, length, gap, m, g["regs"], plane_coords[ax], ax, tol)
            if boss_hole is None and ax == axis == 2:
                boss_hole = _plate_drill_point(segs, pt, bosses, origin, length, gap)
            stepped = _plain_or_counterbore(segs, origin, origin + length, gap)
            if stepped is None and axis == 2:
                stepped = _countersunk_through(segs, origin, origin + length, gap)
            if boss_hole is not None and boss_hole["kind"] == "through":
                stepped = {"d": 2.0 * float(segs[0].ra)}
            elif boss_hole is not None and boss_hole["kind"] == "blind":
                stepped = {"d": boss_hole["d"]}
            elif stepped is not None and bosses and _boss_host(
                    (float(pt[0]), float(pt[1])), float(segs[0].ra), bosses, gap)[1] != "clear":
                raise Unsupported("a hole meets a boss but does not pass through it")
            if stepped is None:
                if len(segs) == 1 and segs[0].kind == "cylinder":
                    raise Unsupported("hole along the extrusion does not pass through both ends")
                if any(s.kind == "cone" for s in segs):
                    raise Unsupported(
                        "a countersink, chamfer or draft on an extruded outline is not supported yet")
                raise Unsupported("stepped hole is not a counterbored through-hole")
            feat = {"d": stepped["d"], "axis": name, "span": "extrude"}
            for i, coord in enumerate("xyz"):
                if i != ax:
                    feat[coord] = float(pt[i])
            feat = _apply_step(feat, stepped)
            if boss_hole is not None and boss_hole["kind"] == "through":
                feat["through_boss"] = boss_hole["boss"]
                feat["through_boss_from"] = int(bosses[boss_hole["boss"] - 1].get("from", 1))
            if boss_hole is not None and boss_hole["kind"] == "blind":
                center = _wall_center(m, g["regs"], ax, pt)
                for index, coord in enumerate("xyz"):
                    if index != ax:
                        feat[coord] = float(center[index])
                feat["depth"] = float(boss_hole["depth"])
                feat["from"] = int(boss_hole["from"])
                if boss_hole.get("boss"):
                    feat["blind_boss"] = int(boss_hole["boss"])
                if boss_hole.get("stops_in"):
                    feat["stops_in"] = int(boss_hole["stops_in"])
                if "tip_angle" in boss_hole:
                    feat["tip_angle"] = float(boss_hole["tip_angle"])
            holes.append(feat)
            continue
        host = _side_boss_for_hole(ax, pt, segs, bosses, _eps(tol, 0.35))
        if host is not None:
            _retarget_hole_ends(m, g["regs"], segs, ax, tol)
            _attach_side_boss_hole(host, segs, outline, cutouts, _eps(tol, 0.35))
            continue
        profile_axes = [i for i in range(3) if i != axis]
        fixed_world = profile_axes[0] if profile_axes[1] == ax else profile_axes[1]
        fixed_index = profile_axes.index(fixed_world)
        value = float(pt[fixed_world])
        intervals = _material_intervals(outline, cutouts, fixed_index, value)
        if not intervals:
            raise Unsupported("hole is outside the extruded outline")
        lim = _eps(tol, 0.35)
        za = min(s.za for s in segs)
        zb = max(s.zb for s in segs)
        if not all(za - lim <= a and b <= zb + lim for a, b in intervals):
            raise Unsupported("hole does not pass through the extruded profile")
        if not (origin - lim <= float(pt[axis]) <= origin + length + lim):
            raise Unsupported("hole is outside the extruded profile")
        # one contiguous run of material: the counterbore opens on one side of it
        lo = min(a for a, _b in intervals)
        hi = max(b for _a, b in intervals)
        stepped = _plain_or_counterbore(segs, lo, hi, gap)
        if stepped is None:
            if len(segs) == 1:
                raise Unsupported("hole does not pass through the extruded profile")
            raise Unsupported("stepped hole is not a counterbored through-hole")
        feat = {"d": stepped["d"], "axis": name, "span": ("outline", 1 - fixed_index)}
        for i, coord in enumerate("xyz"):
            if i != ax:
                feat[coord] = float(pt[i])
        holes.append(_apply_cbore(feat, stepped))
    holes.sort(key=lambda h: (h["axis"], h.get("x", 0.0), h.get("y", 0.0), h.get("z", 0.0)))
    return holes, bosses


def profile_extent(hole: dict, lang: str) -> tuple[str, str]:
    """``(low, high)`` of the material a hole passes through, as script expressions."""
    span = hole["span"]
    if span == "extrude":
        hi = "(extrude_0 + extrude_len)"
        boss = hole.get("through_boss")
        if boss and hole.get("through_boss_from", 1) < 0:
            # side -1 starts below the plate. side 1 is that same boss on top.
            name = f"boss_{boss}"
            lo = f"(extrude_0 + min(0, {name}_side) * {name}_h)"
            hi = f"(extrude_0 + extrude_len + max(0, {name}_side) * {name}_h)"
            return lo, hi
        if boss:
            hi = f"(extrude_0 + extrude_len + boss_{boss}_h)"
        return "extrude_0", hi
    idx = span[1]
    if lang == "cadquery":
        lo = f"min(p[{idx}] for p in outline)"
        hi = f"max(p[{idx}] for p in outline)"
    else:
        lo = f"min([for (p = outline) p[{idx}]])"
        hi = f"max([for (p = outline) p[{idx}]])"
    return lo, hi


def profile_cutter(hole: dict, lang: str) -> tuple[str, str]:
    """``(start, length)`` of a through-hole cutter along its axis, past the ends by 1."""
    lo, hi = profile_extent(hole, lang)
    return f"({lo} - 1)", f"({hi} - ({lo}) + 2)"


def _mouth_z_expr(hole: dict, lang: str) -> str:
    """Z of the mouth of a blind Z hole, as a script expression.

    A plate hole opens on ``extrude_0 + extrude_len`` or on ``extrude_0``.
    A boss hole opens on the free end, and ``boss_N_side`` keeps that end
    when the boss is moved to the other face.
    """
    if hole.get("blind_boss"):
        boss = f"boss_{int(hole['blind_boss'])}"
        if hole.get("from", 1) > 0:
            return f"(extrude_0 + extrude_len + {boss}_h)"
        if lang == "openscad":
            return (f"(extrude_0 + ({boss}_side < 0 ? {boss}_side * {boss}_h "
                    f": extrude_len + {boss}_h))")
        return (f"(extrude_0 + ({boss}_side * {boss}_h if {boss}_side < 0 "
                f"else extrude_len + {boss}_h))")
    if hole.get("from", 1) > 0:
        return "(extrude_0 + extrude_len)"
    return "extrude_0"


def profile_hole_cutter(hole: dict, name: str, lang: str) -> tuple[str, str]:
    """``(start, length)`` of the cylindrical cutter for one profile hole.

    A blind hole that is not cut from a boss free end opens on a plate face.
    ``from`` -1 is the bottom face: the cutter starts 1 mm past ``extrude_0``
    and is ``hole_N_depth + 1`` long, the same placement as a drill point
    that opens there. The floor may sit inside a top boss. ``from`` 1 is the
    top face: the cutter starts at the mouth minus ``hole_N_depth`` and is
    ``hole_N_depth + 1`` long, so it sticks out 1 mm past that face. The
    floor may sit inside a bottom boss.
    """
    if hole.get("blind_boss"):
        return profile_blind_cutter(hole, name, lang)
    if "depth" in hole:
        depth = f"{name}_depth"
        if hole.get("from", 1) > 0:
            return f"((extrude_0 + extrude_len) - {depth})", f"({depth} + 1)"
        return "(extrude_0 - 1)", f"({depth} + 1)"
    return profile_cutter(hole, lang)


def profile_tip_exprs(hole: dict, name: str, lang: str) -> tuple[str, str, str, str, str] | None:
    """Drill-point cone as ``(height, start, length, r1, r2)``.

    ``height`` is assigned to ``{name}_tip_h`` before the cutter. The cone
    runs along +Z. ``r1`` is the radius at ``start``. The wide face meets the
    inner end of the cylinder, so ``hole_N_depth`` stays the cylindrical
    part and the point is extra. The length of the point is
    ``(hole_N_d / 2) / tan(hole_N_tip_angle / 2)``.
    """
    if "tip_angle" not in hole:
        return None
    if lang == "openscad":
        height = f"({name}_d / 2) / tan({name}_tip_angle / 2)"
    else:
        height = f"({name}_d / 2) / math.tan(math.radians({name}_tip_angle / 2))"
    free = _mouth_z_expr(hole, lang)
    depth = f"{name}_depth"
    length = f"{name}_tip_h"
    if hole.get("from", 1) > 0:
        start = f"(({free}) - {depth} - {length})"
        r1, r2 = "0", f"{name}_d / 2"
    else:
        start = f"(({free}) + {depth})"
        r1, r2 = f"{name}_d / 2", "0"
    return height, start, length, r1, r2


def profile_blind_cutter(hole: dict, name: str, lang: str) -> tuple[str, str]:
    """``(start, length)`` of a flat blind hole from a Z boss free end.

    ``name`` is ``hole_N``. The cutter runs along +Z. On a top boss it starts
    at the floor and sticks out 1 mm past the free end. On a bottom boss it
    starts 1 mm past the free end and stops on the floor. ``boss_N_side``
    keeps that mouth on the free end when the boss is moved to the other face.
    """
    boss = f"boss_{int(hole['blind_boss'])}"
    depth = f"{name}_depth"
    if hole.get("from", 1) > 0:
        free = f"(extrude_0 + extrude_len + {boss}_h)"
        return f"({free} - {depth})", f"({depth} + 1)"
    if lang == "openscad":
        free = (f"(extrude_0 + ({boss}_side < 0 ? {boss}_side * {boss}_h "
                f": extrude_len + {boss}_h))")
        start = f"({boss}_side < 0 ? ({free} - 1) : ({free} - {depth}))"
    else:
        free = (f"(extrude_0 + ({boss}_side * {boss}_h if {boss}_side < 0 "
                f"else extrude_len + {boss}_h))")
        start = f"(({free} - 1) if {boss}_side < 0 else ({free} - {depth}))"
    return start, f"({depth} + 1)"


def profile_cbore_cutter(hole: dict, name: str, lang: str) -> tuple[str, str]:
    """``(start, length)`` of the counterbore, overlapping the face it opens on by 1."""
    lo, hi = profile_extent(hole, lang)
    if hole.get("from", 1) < 0:
        return f"({lo} - 1)", f"{name}_cbore_depth + 1"
    return f"({hi} - {name}_cbore_depth)", f"{name}_cbore_depth + 1"


def profile_csk_exprs(hole: dict, name: str, lang: str) -> tuple[str, str, str, str, str] | None:
    """Countersink cone as ``(height, start, length, r1, r2)`` expressions.

    The cone runs 1 mm past the face it opens on, and the radius follows the
    countersink slope over that extra millimetre, the same construction the
    box vocabulary uses. ``lang`` is ``cadquery`` or ``openscad``. FreeCAD
    uses the CadQuery expressions. The height is assigned to ``{name}_csk_h``
    before the cutter, so the start of a top countersink can name it.
    """
    if "csk_d" not in hole:
        return None
    lo, hi = profile_extent(hole, lang)
    if lang == "openscad":
        slope = f"tan({name}_csk_angle / 2)"
    else:
        slope = f"math.tan(math.radians({name}_csk_angle / 2))"
    height = f"({name}_csk_d - {name}_d) / 2 / {slope}"
    if hole.get("from", 1) < 0:
        start = f"({lo} - 1)"
        r1 = f"{name}_csk_d / 2 + {slope}"
        r2 = f"{name}_d / 2"
    else:
        start = f"(({hi}) - {name}_csk_h)"
        r1 = f"{name}_d / 2"
        r2 = f"{name}_csk_d / 2 + {slope}"
    length = f"({name}_csk_h + 1)"
    return height, start, length, r1, r2


def boss_base_z(name: str, boss: dict, lang: str) -> str:
    """Z of the lower end of a Z boss, as a script expression.

    A top boss starts on the top face. A bottom boss (``boss_N_side`` -1)
    starts ``boss_N_h`` below the bottom face and grows along +Z up to that
    face. Setting the side to 1 moves that boss onto the top face. ``lang``
    is ``openscad`` or anything else (CadQuery and FreeCAD share the Python
    conditional). A frustum uses the same placement: the low end is the free
    end when ``side`` is -1, and the face when ``side`` is 1.
    """
    if boss.get("from", 1) > 0:
        return "extrude_0 + extrude_len"
    if lang == "openscad":
        return f"extrude_0 + ({name}_side < 0 ? {name}_side * {name}_h : extrude_len)"
    return f"extrude_0 + ({name}_side * {name}_h if {name}_side < 0 else extrude_len)"


def boss_frustum_ends(name: str, lang: str) -> tuple[str, str]:
    """``(low, high)`` diameter expressions of a bottom frustum along +Z.

    The solid starts at :func:`boss_base_z`. ``side`` -1 starts at the free
    end, so the low diameter is ``top_d`` and the high diameter is ``d``.
    ``side`` 1 starts on the top face, so those two are swapped. ``lang`` is
    ``openscad`` or Python (CadQuery and FreeCAD).
    """
    if lang == "openscad":
        low = f"({name}_side < 0 ? {name}_top_d : {name}_d)"
        high = f"({name}_side < 0 ? {name}_d : {name}_top_d)"
    else:
        low = f"({name}_top_d if {name}_side < 0 else {name}_d)"
        high = f"({name}_d if {name}_side < 0 else {name}_top_d)"
    return low, high


def profile_parameters(feats: dict, tol: float) -> list[tuple[str, float, str]]:
    """Float parameters of an extruded profile, in emitter order."""
    pr = feats["profile"]
    ax = pr["axis"]
    P = [
        ("extrude_len", _nice(pr["length"], tol), f"length along {ax}"),
        ("extrude_0", _nice(pr["origin"], tol), f"start along {ax}"),
    ]
    if pr.get("draft") is not None:
        P.append(("extrude_draft", _nice(pr["draft"], 0.5),
                  "draft angle; positive makes the top smaller"))
    if pr.get("fillet_r"):
        note = "radius of every vertical corner"
        if pr.get("draft") is not None:
            note = "radius of every vertical corner at the bottom outline"
        P.append(("outline_fillet_r", _nice(pr["fillet_r"], tol), note))
    _SIDE_FACE = {1: "+X", -1: "-X", 2: "+Y", -2: "-Y"}
    for i, d in enumerate(feats.get("bosses") or [], 1):
        n = f"boss_{i}"
        if d.get("axis", "Z") != "Z":
            face = _SIDE_FACE[int(d["dir"])]
            P.append((f"{n}_d", _nice(d["d"], tol), "diameter"))
            P.append((f"{n}_h", _nice(d["h"], tol), f"length outward from the {face} wall"))
            P.append((f"{n}_z", _nice(d["z"], tol), "height of the axis on the wall"))
            if d["axis"] == "X":
                P.append((f"{n}_y", _nice(d["y"], tol), "position along the wall"))
            else:
                P.append((f"{n}_x", _nice(d["x"], tol), "position along the wall"))
            P.append((f"{n}_dir", float(d["dir"]),
                      "direction: 1 along +X, -1 along -X, 2 along +Y, -2 along -Y"))
            if "top_d" in d:
                P.append((f"{n}_top_d", _nice(d["top_d"], tol), "free-end diameter"))
            if "hole_d" in d:
                P.append((f"{n}_hole_d", _nice(d["hole_d"], tol),
                          "diameter of the coaxial hole"))
                if "hole_depth" in d:
                    P.append((f"{n}_hole_depth", _nice(d["hole_depth"], tol),
                              "depth from the end face"))
            continue
        bottom = d.get("from", 1) < 0
        face = "bottom face" if bottom else "top face"
        P.append((f"{n}_d", _nice(d["d"], tol), f"diameter at the {face}"))
        P.append((f"{n}_h", _nice(d["h"], tol),
                  "height from the bottom face" if bottom else "height"))
        P.append((f"{n}_x", _nice(d["x"], tol), ""))
        P.append((f"{n}_y", _nice(d["y"], tol), ""))
        if bottom:
            # -1 grows along -Z from the bottom face. 1 moves the boss to the top.
            P.append((f"{n}_side", -1.0,
                      "direction: -1 along -Z from the bottom face, 1 along +Z from the top face"))
        if "top_r" in d:
            P.append((f"{n}_top_r", _nice(d["top_r"], tol), "round on the free end"))
        if "top_d" in d:
            P.append((f"{n}_top_d", _nice(d["top_d"], tol), "top diameter"))
    for i, d in enumerate(feats.get("holes") or [], 1):
        n = f"hole_{i}"
        P.append((f"{n}_d", _nice(d["d"], tol), f"diameter (axis {d['axis']})"))
        for coord in "xyz":
            if coord != d["axis"].lower() and coord in d:
                P.append((f"{n}_{coord}", _nice(d[coord], tol), ""))
        if "csk_d" in d:
            end = f"{'+' if d.get('from', 1) > 0 else '-'}{d['axis']}"
            P.append((f"{n}_csk_d", _nice(d["csk_d"], tol), f"countersink diameter at the {end} end"))
            # Half a degree, the same rounding the box vocabulary uses for this angle.
            P.append((f"{n}_csk_angle", _nice(d["csk_angle"], 0.5), "countersink angle"))
        if "depth" in d and d.get("blind_boss") and "tip_angle" not in d:
            P.append((f"{n}_depth", _nice(d["depth"], tol),
                      f"blind depth from the free end of boss_{int(d['blind_boss'])}"))
        elif "depth" in d and d.get("stops_in") and "tip_angle" not in d:
            face = "top face" if d.get("from", 1) > 0 else "bottom face"
            P.append((f"{n}_depth", _nice(d["depth"], tol),
                      f"blind depth from the {face}, inside boss_{int(d['stops_in'])}"))
        elif "depth" in d and "tip_angle" in d:
            if d.get("blind_boss"):
                where = f"the free end of boss_{int(d['blind_boss'])}"
            elif d.get("stops_in"):
                face = "top face" if d.get("from", 1) > 0 else "bottom face"
                where = f"the {face}, inside boss_{int(d['stops_in'])}"
            elif d.get("from", 1) > 0:
                where = "the top face"
            else:
                where = "the bottom face"
            P.append((f"{n}_depth", _nice(d["depth"], tol),
                      f"cylindrical depth from {where}"))
            P.append((f"{n}_tip_angle", _nice(d["tip_angle"], 0.5),
                      "included angle of the drill point, degrees"))
        if "cbore_d" in d:
            end = f"{'+' if d.get('from', 1) > 0 else '-'}{d['axis']}"
            P.append((f"{n}_cbore_d", _nice(d["cbore_d"], tol), "counterbore diameter"))
            P.append((f"{n}_cbore_depth", _nice(d["cbore_depth"], tol),
                      f"counterbore depth from the {end} end"))
    return P


def profile_point_lists(feats: dict) -> list[tuple[str, list, str]]:
    pr = feats["profile"]
    plane, coords = {"X": ("YZ", "y, z"), "Y": ("XZ", "x, z"), "Z": ("XY", "x, y")}[pr["axis"]]
    rows = [("outline", pr["outline"], f"outline in the {plane} plane, ({coords})")]
    for i, loop in enumerate(pr["cutouts"], 1):
        rows.append((f"cutout_{i}", loop, "through opening in the outline"))
    return rows


def _cap_faces(m, cluster, axis):
    ids = []
    for pl, _coord, region in cluster:
        ids.extend(int(i) for i in region.faces)
    return ids


def _vertical_fillets(m, cylinders, tol, origin, length):
    """Partial Z cylinders that can be the vertical corners of one extrusion.

    A nearly full turn is a hole. A fragment on that same axis is part of the
    hole. Pieces of one round are merged, and the round has to run the height
    of the extrusion.
    """
    full = []
    parts = []
    for region in cylinders:
        surface = region.surface
        if not isinstance(surface, Cylinder) or region.area < _min_area(m):
            continue
        if _principal_axis(surface.axis) != 2:
            continue
        span = _partial_span(m, surface, region.faces)
        point = np.asarray(surface.point, float)
        if span is None or span >= np.radians(250.0):
            full.append((float(point[0]), float(point[1]), float(surface.radius)))
            continue
        if span < np.radians(8.0):
            continue
        verts = m.vertices[np.unique(m.faces[region.faces])]
        parts.append({
            "radius": float(surface.radius),
            "x": float(point[0]),
            "y": float(point[1]),
            "span": float(span),
            "area": float(region.area),
            "z0": float(verts[:, 2].min()),
            "z1": float(verts[:, 2].max()),
            "ids": [id(region)],
        })
    gap = _eps(tol, 0.35)
    kept = []
    for part in parts:
        if any(math.hypot(part["x"] - fx, part["y"] - fy) <= gap and abs(part["radius"] - fr) <= gap
               for fx, fy, fr in full):
            continue
        kept.append(part)
    kept.sort(key=lambda item: -item["area"])
    merged = []
    near = max(4.0 * tol, 0.4)
    for part in kept:
        for group in merged:
            if (math.hypot(group["x"] - part["x"], group["y"] - part["y"]) <= near
                    and abs(group["radius"] - part["radius"]) <= near
                    and group["span"] + part["span"] <= np.radians(210.0)):
                area = group["area"] + part["area"]
                group["x"] = (group["x"] * group["area"] + part["x"] * part["area"]) / area
                group["y"] = (group["y"] * group["area"] + part["y"] * part["area"]) / area
                group["radius"] = (group["radius"] * group["area"] + part["radius"] * part["area"]) / area
                group["span"] += part["span"]
                group["area"] = area
                group["z0"] = min(group["z0"], part["z0"])
                group["z1"] = max(group["z1"], part["z1"])
                group["ids"].extend(part["ids"])
                break
        else:
            merged.append(dict(part))
    zgap = max(6.0 * tol, 0.55)
    out = []
    for group in merged:
        if group["span"] < np.radians(12.0) or group["span"] > np.radians(200.0):
            continue
        if group["z0"] > float(origin) + zgap or group["z1"] < float(origin + length) - zgap:
            continue
        out.append(group)
    return out


def _line_side(line, x, y) -> float:
    a, b, c = line
    return a * x + b * y - c


def _corner_of_fillet(fillet, lines, tol):
    """Sharp corner where the two walls tangent to ``fillet`` meet.

    The walls are shifted so each is exactly the fillet radius from the
    centre. A noisy plane would otherwise miss the corner by a millimetre.
    """
    fx, fy, fr = float(fillet["x"]), float(fillet["y"]), float(fillet["radius"])
    tol_d = max(4.0 * tol, 0.45)
    scored = []
    for line in lines:
        signed = _line_side(line, fx, fy)
        err = abs(abs(signed) - fr)
        if err <= tol_d:
            scored.append((err, line, signed))
    if len(scored) < 2:
        return None
    scored.sort(key=lambda item: item[0])
    pair = None
    for i in range(len(scored)):
        for j in range(i + 1, len(scored)):
            a1, b1, _c1 = scored[i][1]
            a2, b2, _c2 = scored[j][1]
            if abs(a1 * b2 - a2 * b1) >= 0.2:
                pair = (scored[i], scored[j])
                break
        if pair is not None:
            break
    if pair is None:
        return None
    corrected = []
    for _err, line, signed in pair:
        a, b, _c = line
        sign = 1.0 if signed >= 0.0 else -1.0
        corrected.append((a, b, a * fx + b * fy - sign * fr))
    return _intersect(corrected[0], corrected[1])


def _ordered_fillet_corners(mesh, face_ids, fillets, lines, U, V, tol):
    """Sharp corners in boundary order, one per fillet on the outer loop."""
    loops = _loops(mesh, face_ids)
    if not loops or not fillets:
        return None
    best = None
    for loop in loops:
        xy = _project(mesh.vertices[np.asarray(loop, int)], U, V)
        area = abs(_shoelace([(float(p[0]), float(p[1])) for p in xy]))
        if best is None or area > best[0]:
            best = (area, xy)
    if best is None:
        return None
    band = max(4.0 * tol, 0.45)
    seq = []
    for p in best[1]:
        hit, hit_err = None, None
        for i, fil in enumerate(fillets):
            err = abs(math.hypot(float(p[0]) - fil["x"], float(p[1]) - fil["y"]) - fil["radius"])
            if err <= band and (hit_err is None or err < hit_err):
                hit, hit_err = i, err
        if hit is None:
            continue
        if not seq or seq[-1] != hit:
            seq.append(hit)
    if len(seq) >= 2 and seq[0] == seq[-1]:
        seq.pop()
    if len(seq) != len(fillets) or len(set(seq)) != len(fillets):
        return None
    corners = []
    for index in seq:
        hit = _corner_of_fillet(fillets[index], lines, tol)
        if hit is None:
            return None
        corners.append(hit)
    return corners


def _average_outline(low, high, tol):
    """Mean of two outlines, trying the reverse winding of ``high``."""
    if low is None:
        return high
    if high is None:
        return low
    lim = _eps(tol, 0.4)
    best = None
    for candidate in (high, list(reversed(high))):
        hit = _align_error(low, candidate)
        if hit is None:
            continue
        if best is None or hit[0] < best[0]:
            best = hit
    if best is None or best[0] > lim:
        return None
    return best[1]


def _rebuild_fillet_outline(m, low, high, axis, wall_planes, fillets, U, V, tol):
    """Sharp outline from the fillet centres when the wall intersections drift."""
    lines = []
    for wall in wall_planes:
        line = _wall_line(wall, U, V)
        if line is not None:
            lines.append(line)
    if len(lines) < 3:
        return None
    low_pts = _ordered_fillet_corners(m, _cap_faces(m, low, axis), fillets, lines, U, V, tol)
    high_pts = _ordered_fillet_corners(m, _cap_faces(m, high, axis), fillets, lines, U, V, tol)
    averaged = _average_outline(low_pts, high_pts, tol)
    if not averaged or len(averaged) < 3:
        return None
    outline = _nice_loop(_drop_collinear(averaged, tol), tol)
    if len(outline) < 3 or abs(_shoelace(outline)) < 1e-3:
        return None
    return outline


def _assign_outline_fillets(outline, fillets, tol):
    """One shared radius when every corner owns one of ``fillets``.

    Returns ``(radius, region ids)`` or ``(None, empty)``. Radii that do not
    agree stay unnamed: there is no per-corner parameter.
    """
    if not fillets or len(fillets) != len(outline):
        return None, set()
    radii = [float(item["radius"]) for item in fillets]
    med = float(np.median(radii))
    if med <= max(2.0 * tol, 0.05):
        return None, set()
    if max(abs(radius - med) for radius in radii) > max(4.0 * tol, 0.35):
        return None, set()
    pts = [(float(p[0]), float(p[1])) for p in outline]
    unused = list(fillets)
    limit = max(8.0 * tol, 0.6)
    # Noise pulls the tangent triangles into the wall, so the fitted arc is
    # shorter than the corner turn. The centre still has to sit on that corner.
    span_tol = np.radians(55.0)
    for i, corner in enumerate(pts):
        got = _fillet_center_at(pts[i - 1], corner, pts[(i + 1) % len(pts)], med)
        if got is None:
            return None, set()
        center, theta = got
        best_i, best_d = None, None
        for j, cand in enumerate(unused):
            dist = math.hypot(cand["x"] - center[0], cand["y"] - center[1])
            if best_d is None or dist < best_d:
                best_i, best_d = j, dist
        if best_i is None or best_d > limit or abs(unused[best_i]["span"] - abs(theta)) > span_tol:
            return None, set()
        unused.pop(best_i)
    ids = set()
    for item in fillets:
        ids.update(item["ids"])
    return med, ids


def _matched_outline(m, low, high, axis, wall_planes, U, V, tol, round_corners, boss_preview):
    """Sharp outline, cutouts, and curve loops shared by the two end caps."""
    low_poly = _polygons_from_cap(
        m, _cap_faces(m, low, axis), wall_planes, U, V, tol, round_corners)
    high_poly = _polygons_from_cap(
        m, _cap_faces(m, high, axis), wall_planes, U, V, tol, round_corners)
    curve_extra: list = []
    if boss_preview:
        # Boss footprints and a hole that continues through a boss are curves
        # on one end only. The polygonal outline still has to match.
        low_p, low_c = _loops_of(low_poly)
        high_p, high_c = _loops_of(high_poly)
        matched = _same_loops(low_p, high_p, tol) if low_p and high_p else None
        if matched is None and low_p:
            outline_try = _nice_loop(_drop_collinear(low_p[0][2], tol), tol)
            cut_try = []
            for _area, _kind, pts in low_p[1:]:
                loop = _nice_loop(_drop_collinear(pts, tol), tol)
                if len(loop) >= 3 and abs(_shoelace(loop)) > 1e-3:
                    cut_try.append(loop)
            if len(outline_try) >= 3 and _bosses_outside(boss_preview, outline_try, cut_try, tol):
                raise _Reject("a boss is partly outside the extruded outline", 6)
        curve_extra = list(low_c or []) + list(high_c or [])
    else:
        matched = _same_loops(low_poly, high_poly, tol)
        if matched is None:
            # A blind hole opens on one cap, so that cap has one more circle.
            # The straight outline still has to be the same on both ends.
            # Equal curve counts that fail to pair stay refused.
            low_p, low_c = _loops_of(low_poly)
            high_p, high_c = _loops_of(high_poly)
            poly = _same_loops(low_p, high_p, tol) if low_p and high_p else None
            if poly is not None and len(low_c or []) != len(high_c or []):
                matched = poly
                curve_extra = list(low_c or []) + list(high_c or [])
    if matched is None:
        # one end can be a single triangle fan that still yields the outline;
        # accept it when the other end agrees, otherwise say so
        raise _Reject(
            "the two ends do not have the same outline, so this is not one straight extrusion",
            5,
        )
    if matched[0][0] != "polygon":
        raise _Reject("the end face is not bounded by straight walls", 3)
    outline = _nice_loop(_drop_collinear(matched[0][1], tol), tol)
    if len(outline) < 3 or abs(_shoelace(outline)) < 1e-3:
        raise _Reject("the outline area is zero", 3)
    cutouts = []
    curve_loops = []
    for kind, pts in matched[1:]:
        if kind == "polygon":
            loop = _nice_loop(_drop_collinear(pts, tol), tol)
            if len(loop) >= 3 and abs(_shoelace(loop)) > 1e-3:
                cutouts.append(loop)
        else:
            curve_loops.append(pts)
    curve_loops.extend(curve_extra)
    return outline, cutouts, curve_loops


def _shared_draft_angle(m, regions, tol) -> float | None:
    """Median draft of ``regions``, or None when they do not agree."""
    angles = []
    for region in regions:
        ang = _plane_draft_angle(m, region)
        if ang is None:
            return None
        angles.append(ang)
    if not angles:
        return None
    med = float(np.median(angles))
    spread = max(abs(a - med) for a in angles)
    if spread > max(3.0, 60.0 * tol) or abs(med) < 2.0:
        return None
    return med


def _cone_section(cone, z: float):
    """``(x, y, radius)`` where a vertical cone meets height ``z``.

    None when the axis is not close to Z, or the height is behind the apex.
    """
    direction = _unit(cone.axis)
    if abs(float(direction[2])) < math.cos(math.radians(12.0)):
        return None
    apex = np.asarray(cone.apex, float)
    t = (float(z) - float(apex[2])) / float(direction[2])
    if t <= 1e-6:
        return None
    point = apex + t * direction
    radius = t * math.tan(float(cone.half_angle))
    if not math.isfinite(radius) or radius <= 0.0:
        return None
    return float(point[0]), float(point[1]), float(radius)


def _cone_span(m, cone, faces) -> float | None:
    verts = m.vertices[np.unique(m.faces[faces])]
    if len(verts) < 6:
        return None
    gap = _angular_gap(cone.axis, cone.apex, verts)
    if gap is None:
        return None
    return 2.0 * math.pi - float(gap)


def _draft_corner_cones(m, regions, tol, origin, length):
    """Partial vertical cones that can be the drafted corners of one extrusion.

    A countersink is a short cone. A corner round runs the whole height, and
    its radius changes with that height because the round is drafted too.
    """
    parts = []
    z0 = float(origin)
    z1 = float(origin + length)
    for region in regions:
        surface = region.surface
        if not isinstance(surface, Cone) or region.area < _min_area(m) or not len(region.faces):
            continue
        if _principal_axis(surface.axis) not in (2, None):
            continue
        if abs(float(_unit(surface.axis)[2])) < math.cos(math.radians(12.0)):
            continue
        span = _cone_span(m, surface, region.faces)
        if span is None or span < math.radians(8.0) or span > math.radians(200.0):
            continue
        bottom = _cone_section(surface, z0)
        top = _cone_section(surface, z1)
        if bottom is None or top is None:
            continue
        verts = m.vertices[np.unique(m.faces[region.faces])]
        parts.append({
            "radius": bottom[2],
            "top_radius": top[2],
            "x": bottom[0],
            "y": bottom[1],
            "span": float(span),
            "area": float(region.area),
            "z0": float(verts[:, 2].min()),
            "z1": float(verts[:, 2].max()),
            "ids": [id(region)],
            "half": float(surface.half_angle),
            "outward": _cone_outward(m, region, surface),
        })
    gap = _eps(tol, 0.35)
    zgap = max(6.0 * tol, 0.55)
    kept = []
    for part in parts:
        if part["z0"] > z0 + zgap or part["z1"] < z1 - zgap:
            continue
        kept.append(part)
    kept.sort(key=lambda item: -item["area"])
    merged = []
    near = max(4.0 * tol, 0.4)
    for part in kept:
        for group in merged:
            if (math.hypot(group["x"] - part["x"], group["y"] - part["y"]) <= near
                    and abs(group["radius"] - part["radius"]) <= near
                    and group["span"] + part["span"] <= math.radians(210.0)
                    and group["outward"] == part["outward"]):
                area = group["area"] + part["area"]
                group["x"] = (group["x"] * group["area"] + part["x"] * part["area"]) / area
                group["y"] = (group["y"] * group["area"] + part["y"] * part["area"]) / area
                group["radius"] = (group["radius"] * group["area"] + part["radius"] * part["area"]) / area
                group["top_radius"] = (
                    group["top_radius"] * group["area"] + part["top_radius"] * part["area"]) / area
                group["half"] = (group["half"] * group["area"] + part["half"] * part["area"]) / area
                group["span"] += part["span"]
                group["area"] = area
                group["z0"] = min(group["z0"], part["z0"])
                group["z1"] = max(group["z1"], part["z1"])
                group["ids"].extend(part["ids"])
                break
        else:
            merged.append(dict(part))
    out = []
    for group in merged:
        if group["span"] < math.radians(12.0) or group["span"] > math.radians(200.0):
            continue
        if group["z0"] > z0 + zgap or group["z1"] < z1 - zgap:
            continue
        out.append(group)
    return out


def _end_curve_loops(m, low, high, wall_planes, U, V, tol, origin, length):
    """Curve loops on the two caps, skipping the outer boundary."""
    curves = []
    for cluster, height in ((low, float(origin)), (high, float(origin + length))):
        built = _polygons_from_cap(
            m, _cap_faces(m, cluster, 2), wall_planes, U, V, tol, True, height=height)
        if not built:
            continue
        for _area, kind, pts in built[1:]:
            if kind != "polygon":
                curves.append(pts)
    return curves


def _rebuild_draft_fillet_outline(m, low, wall_planes, fillets, U, V, tol, origin):
    """Sharp bottom outline from the cone centres and the wall planes."""
    lines = []
    for wall in wall_planes:
        line = _wall_line(wall, U, V, height=float(origin))
        if line is not None:
            lines.append(line)
    if len(lines) < 3:
        return None
    corners = _ordered_fillet_corners(
        m, _cap_faces(m, low, 2), fillets, lines, U, V, tol)
    if not corners or len(corners) < 3:
        return None
    outline = _nice_loop(_drop_collinear(corners, tol), max(float(tol), 0.15))
    if len(outline) < 3 or abs(_shoelace(outline)) < 1e-3:
        return None
    return outline


def _rounds_follow_draft(outline, cones, radius, length, angle, tol) -> bool:
    """True when each corner cone has the radius a drafted fillet would."""
    pts = [(float(p[0]), float(p[1])) for p in outline]
    if len(pts) != len(cones):
        return False
    dist = float(length) * math.tan(math.radians(float(angle)))
    limit = max(8.0 * tol, 0.6)
    rad_tol = max(8.0 * tol, 0.5)
    ang_tol = max(4.0, 80.0 * tol)
    unused = list(cones)
    n = len(pts)
    for i, corner in enumerate(pts):
        got = _fillet_center_at(pts[i - 1], corner, pts[(i + 1) % n], radius)
        if got is None:
            return False
        center, theta = got
        best_i, best_d = None, None
        for j, cand in enumerate(unused):
            d = math.hypot(cand["x"] - center[0], cand["y"] - center[1])
            if best_d is None or d < best_d:
                best_i, best_d = j, d
        if best_i is None or best_d > limit:
            return False
        cand = unused.pop(best_i)
        expected = float(radius) - dist if theta > 0.0 else float(radius) + dist
        if expected <= max(2.0 * tol, 0.05):
            return False
        if abs(float(cand["top_radius"]) - expected) > rad_tol:
            return False
        if abs(math.degrees(float(cand["half"])) - abs(float(angle))) > ang_tol:
            return False
        if bool(cand["outward"]) != (theta > 0.0):
            return False
    return True


def _draft_with_rounds(m, low, high, wall_planes, regions, cones, U, V, tol, origin, length):
    """Sharp bottom outline, draft angle, and the shared bottom fillet radius."""
    outline = curves = angle = None
    try:
        outline, curves, angle = _draft_profile(
            m, low, high, wall_planes, U, V, tol, origin, length, regions, round_corners=True)
    except _Reject:
        outline = None
    radius, ids = (None, set())
    if outline is not None:
        radius, ids = _assign_outline_fillets(outline, cones, tol)
        if radius is None:
            outline = None
    if outline is None:
        outline = _rebuild_draft_fillet_outline(m, low, wall_planes, cones, U, V, tol, origin)
        if outline is None:
            raise _Reject("a rounded corner on a drafted outline is not one outline_fillet_r", 6)
        radius, ids = _assign_outline_fillets(outline, cones, tol)
        if radius is None:
            raise _Reject("vertical corners of a drafted outline do not share one radius", 6)
        angle = _shared_draft_angle(m, regions, tol)
        if angle is None:
            raise _Reject("side walls do not share one draft angle", 6)
        curves = _end_curve_loops(m, low, high, wall_planes, U, V, tol, origin, length)
    if angle is None or not _rounds_follow_draft(outline, cones, radius, length, angle, tol):
        raise _Reject("a rounded corner on a drafted outline does not follow the draft", 6)
    dist = float(length) * math.tan(math.radians(float(angle)))
    if offset_polygon(outline, dist) is None:
        raise _Reject("extrude_draft collapses the top outline", 6)
    varied = draft_corner_radii(outline, radius, dist)
    if varied is None or any(top <= max(2.0 * tol, 0.05) for _convex, top in varied):
        raise _Reject("a convex top radius would go to 0 or below", 6)
    return outline, curves, float(angle), float(radius), ids


def _along(m, regions, tol, axis: int) -> dict:
    ang = 4.0
    planes = []
    cylinders = []
    tori = []
    for r in regions:
        s = r.surface
        if isinstance(s, Plane):
            if r.area < _min_area(m):
                continue
            planes.append(r)
        elif isinstance(s, Cylinder):
            cylinders.append(r)
        elif isinstance(s, Cone):
            continue
        elif isinstance(s, Torus):
            tori.append(r)
        elif isinstance(s, Sphere):
            raise _Reject("sphere faces are not supported yet", 0)
        elif s is None:
            raise _Reject("part has unfitted (faceted) regions", 0)
        else:
            raise _Reject(f"{s.kind} faces are not supported yet", 0)
    tilted = []
    caps = []
    walls = []
    for r in planes:
        kind = _attitude(r.surface.normal, axis, ang)
        if kind == "tilted":
            tilted.append(r)
        elif kind == "cap":
            caps.append(r)
        else:
            walls.append(r)
    # A drafted Z extrusion has no vertical wall: every side plane leans by
    # the same angle. Anything else with a tilted face keeps the old refusal.
    draft_regions = None
    if tilted:
        if axis == 2 and not walls:
            draft_regions = tilted
        else:
            tilted.sort(key=lambda r: -r.area)
            largest = tilted[0].area
            raise _Reject(
                f"{len(tilted)} face{'s' if len(tilted) != 1 else ''} "
                f"{'are' if len(tilted) != 1 else 'is'} tilted "
                f"(largest {largest:.0f} mm²)",
                1,
            )
    boss_preview = []
    side_previews = []
    cone_preview = []
    used_cones: set = set()
    if axis == 2:
        # A frustum on the top or the bottom face is a boss (boss_N_top_d,
        # and boss_N_side on the bottom). Name it before its end disk is read
        # as another end. A 45 degree cone that is not that boss stays on the
        # chamfer path.
        cone_preview, cone_drop, used_cones = _z_cone_boss_plan(m, caps, regions, tol)
        if tori:
            # A free-end round is a torus tangent to the cone. Extend that
            # frustum to the flat end and name boss_N_top_r. A torus that is
            # not that round stays refused. Side-wall frustums are not here:
            # their axis is not Z, so this claimer never saw them.
            used_tori, round_caps = _attach_frustum_rounds(m, cone_preview, tori, caps, tol)
            if len(used_tori) != len(tori):
                raise _Reject("torus faces are not supported yet", 0)
            cone_drop = list(cone_drop) + list(round_caps)
        boss_preview, drop_caps = _z_boss_plan(m, caps, cylinders, tol)
        drop_caps = list(drop_caps) + list(cone_drop)
        boss_preview = list(boss_preview) + list(cone_preview)
        if drop_caps:
            drop_ids = {id(cap) for cap in drop_caps}
            caps = [cap for cap in caps if id(cap) not in drop_ids]
        # A side boss ends on a disk whose normal is horizontal, so it would
        # otherwise be read as an extra wall of the outline. A frustum on
        # that wall is the same boss with boss_N_top_d.
        side_previews, side_disks = _side_boss_plan(m, walls, cylinders, tol)
        cone_side, cone_disks, used_side_cones = _side_cone_boss_plan(m, walls, regions, tol)
        used_cones.update(used_side_cones)
        side_previews = list(side_previews) + list(cone_side)
        side_disks = list(side_disks) + list(cone_disks)
        if side_disks:
            drop_ids = {id(region) for region in side_disks}
            walls = [region for region in walls if id(region) not in drop_ids]
        # A blind floor on the boss axis is a disk. It is not a wall of the outline.
        hole_floors = _side_hole_floors(m, walls, cylinders, side_previews, tol)
        if hole_floors:
            drop_ids = {id(region) for region in hole_floors}
            walls = [region for region in walls if id(region) not in drop_ids]
    elif tori:
        raise _Reject("torus faces are not supported yet", 0)
    if len(caps) < 2:
        raise _Reject("fewer than two end faces", 2)
    coords = [(_plane_coord(r.surface, axis), r) for r in caps]
    coords.sort(key=lambda t: t[0])
    gap = _eps(tol, 0.2)
    clusters: list[list] = []
    for coord, region in coords:
        if not clusters or coord - clusters[-1][-1][1] > gap:
            clusters.append([(region.surface, coord, region)])
        else:
            clusters[-1].append((region.surface, coord, region))
    if len(clusters) < 2:
        raise _Reject("the end faces are not two parallel planes", 2)
    # intermediate caps must be ends of a round hole, not a step in the outline
    if len(clusters) > 2:
        for cluster in clusters[1:-1]:
            for _pl, _c, region in cluster:
                verts = m.vertices[np.unique(m.faces[region.faces])]
                explained = False
                for cr in cylinders:
                    cyl = cr.surface
                    if _principal_axis(cyl.axis) != axis:
                        continue
                    rel = verts - np.asarray(cyl.point, float)
                    rel[:, axis] = 0.0
                    if float(np.percentile(np.linalg.norm(rel, axis=1), 90)) <= float(cyl.radius) + gap:
                        explained = True
                        break
                if not explained:
                    raise _Reject(
                        "a face parallel to the ends sits in the middle, so this is more than one extrusion",
                        4,
                    )
    low, high = clusters[0], clusters[-1]
    origin = float(np.average([c for _p, c, _r in low], weights=[r.area for _p, _c, r in low]))
    end = float(np.average([c for _p, c, _r in high], weights=[r.area for _p, _c, r in high]))
    length = end - origin
    if length <= gap:
        raise _Reject("the extrusion length is zero", 2)
    extent = m.vertices[:, axis]
    boss_gap = _eps(tol, 0.35)
    tops = [item for item in boss_preview if item.get("side", 1) > 0]
    bottoms = [item for item in boss_preview if item.get("side", 1) < 0]
    if bottoms:
        if abs(origin - float(bottoms[0]["z1"])) > boss_gap:
            raise _Reject(
                "a boss does not start on the bottom face of the extruded outline", 6)
        below = m.vertices[extent < origin - gap]
        if not _within_bosses(below, bottoms, boss_gap):
            if side_previews and _vertices_on_side_bosses(below, side_previews, boss_gap):
                raise _Reject("a boss circle does not lie inside the side wall", 6)
            raise _Reject("the solid sticks out past the two end faces", 3)
    elif abs(float(extent.min()) - origin) > gap:
        below = m.vertices[extent < origin - gap]
        if side_previews and _vertices_on_side_bosses(below, side_previews, boss_gap):
            raise _Reject("a boss circle does not lie inside the side wall", 6)
        raise _Reject("the solid sticks out past the two end faces", 3)
    if tops:
        if abs(end - float(tops[0]["z0"])) > boss_gap:
            raise _Reject("a boss does not start on the top face of the extruded outline", 6)
        above = m.vertices[extent > end + gap]
        if not _within_bosses(above, tops, boss_gap):
            if side_previews and _vertices_on_side_bosses(above, side_previews, boss_gap):
                raise _Reject("a boss circle does not lie inside the side wall", 6)
            raise _Reject("the solid sticks out past the two end faces", 3)
    elif abs(float(extent.max()) - end) > gap:
        above = m.vertices[extent > end + gap]
        if side_previews and _vertices_on_side_bosses(above, side_previews, boss_gap):
            raise _Reject("a boss circle does not lie inside the side wall", 6)
        raise _Reject("the solid sticks out past the two end faces", 3)
    source = draft_regions if draft_regions is not None else walls
    wall_planes = _merge_walls([r.surface for r in source], tol)
    if len(wall_planes) < 3:
        raise _Reject("not enough side walls to form an outline", 2)
    U, V = _PROFILE_AXES[axis]
    draft_angle = None
    if draft_regions is not None:
        if boss_preview or side_previews:
            raise _Reject("a boss on a drafted outline is not supported yet", 6)
        # A constant-radius cylinder is not the drafted round. A cone that
        # runs the whole height, with one bottom radius, is outline_fillet_r.
        if _vertical_fillets(m, cylinders, tol, origin, length):
            raise _Reject(
                "a draft together with outline_fillet_r is not supported yet", 6)
        cone_fillets = _draft_corner_cones(m, regions, tol, origin, length)
        if cone_fillets:
            outline, curve_loops, draft_angle, fillet_radius, fillet_ids = _draft_with_rounds(
                m, low, high, wall_planes, draft_regions, cone_fillets, U, V, tol, origin, length)
            cutouts = []
        else:
            outline, curve_loops, draft_angle = _draft_profile(
                m, low, high, wall_planes, U, V, tol, origin, length, draft_regions)
            cutouts = []
            fillet_radius = None
            fillet_ids = set()
    else:
        # Vertical rounds are cylinder patches, not arcs stored in the outline.
        # The walls still meet at the sharp corner. One shared radius on every
        # corner of a Z extrusion becomes outline_fillet_r. Anything else keeps
        # the old refusal.
        fillets = _vertical_fillets(m, cylinders, tol, origin, length) if axis == 2 else []
        modes = (True, False) if fillets else (False,)
        chosen = None
        fail = None
        for round_corners in modes:
            try:
                outline, cutouts, curve_loops = _matched_outline(
                    m, low, high, axis, wall_planes, U, V, tol, round_corners, boss_preview)
            except _Reject as exc:
                fail = exc
                outline = cutouts = curve_loops = None
            radius, fillet_ids = (None, set())
            if round_corners:
                # Prefer the cap polygon. When its corners do not match the rounds
                # (noise pulls a wall intersection), rebuild each corner from the
                # fillet centre, which stays put.
                if outline is not None:
                    radius, fillet_ids = _assign_outline_fillets(outline, fillets, tol)
                if radius is None:
                    rebuilt = _rebuild_fillet_outline(
                        m, low, high, axis, wall_planes, fillets, U, V, tol)
                    if rebuilt is not None:
                        radius, fillet_ids = _assign_outline_fillets(rebuilt, fillets, tol)
                        if radius is not None:
                            if outline is None:
                                outline, cutouts, curve_loops = rebuilt, [], []
                            else:
                                outline = rebuilt
                if radius is None or outline is None:
                    continue
            elif outline is None:
                continue
            chosen = (outline, cutouts, curve_loops, radius, fillet_ids)
            break
        if chosen is None:
            if fillets and (fail is None or fail.rank < 6):
                raise _Reject("a rounded edge is not part of an editable outline", 6)
            if fail is not None:
                raise fail
            raise _Reject("a rounded edge is not part of an editable outline", 6)
        outline, cutouts, curve_loops, fillet_radius, fillet_ids = chosen
    side_bosses = []
    if side_previews:
        try:
            side_bosses = _confirm_side_bosses(
                side_previews, outline, origin, length, tol, fillet_radius)
        except Unsupported as exc:
            raise _Reject(str(exc), 6) from exc
    if boss_preview and _bosses_outside(boss_preview, outline, cutouts, tol):
        raise _Reject("a boss is partly outside the extruded outline", 6)
    # a round hole is a non-polygonal loop on a cylinder along the extrusion
    axial = [r for r in cylinders if _principal_axis(r.surface.axis) == axis]
    axis_vec = np.zeros(3)
    axis_vec[axis] = 1.0
    cone_regions = [r for r in regions if isinstance(r.surface, Cone)]
    for pts in curve_loops:
        # A countersink mouth lies on an end face, not on the start plane.
        # A hole wall is a cylinder, so the axial position does not matter.
        on_wall = False
        on_mouth = False
        for z_face in (float(origin), float(origin + length)):
            cloud = np.array([p[0] * U + p[1] * V + z_face * axis_vec for p in pts])
            if any(_on_cylinder(cloud, r.surface, axis, tol) for r in axial):
                on_wall = True
            if any(_on_cone(cloud, r.surface, axis, tol) for r in cone_regions):
                on_mouth = True
        if not on_wall and not on_mouth:
            raise _Reject(
                "an opening in the outline is neither a straight cutout nor a round hole",
                5,
            )
    # every significant wall should be an edge of the outline or a cutout
    tol_edge = _eps(tol, 0.25)
    wall_height = float(origin) if draft_angle is not None else None
    for w in wall_planes:
        ln = _wall_line(w, U, V, wall_height)
        if ln is None:
            continue
        a, b, c = ln
        used = False
        for loop in [outline, *cutouts]:
            for i in range(len(loop)):
                p, q = loop[i], loop[(i + 1) % len(loop)]
                if abs(a * p[0] + b * p[1] - c) <= tol_edge and abs(a * q[0] + b * q[1] - c) <= tol_edge:
                    used = True
                    break
            if used:
                break
        if not used and fillet_radius is not None:
            # A rebuilt corner sits a few tenths off the noisy plane, and a
            # chord of a round can be fitted as its own vertical plane.
            loose = max(8.0 * tol, 0.6)
            for loop in [outline, *cutouts]:
                for i in range(len(loop)):
                    p, q = loop[i], loop[(i + 1) % len(loop)]
                    if (abs(a * p[0] + b * p[1] - c) <= loose
                            and abs(a * q[0] + b * q[1] - c) <= loose):
                        used = True
                        break
                if used:
                    break
            if not used:
                for fil in fillets:
                    if abs(a * fil["x"] + b * fil["y"] - c) <= float(fil["radius"]) + loose:
                        used = True
                        break
        if not used:
            raise _Reject("a side face is not part of the extruded outline", 4)
    # walls must run the full length (a step would end early). Coplanar regions share a plane.
    for w in wall_planes:
        n = _unit(w.normal)
        d = float(w.d)
        verts = []
        for r in source:
            rn = _unit(r.surface.normal)
            rd = float(r.surface.d)
            dot = float(n @ rn)
            if dot > 0.99 and abs(d - rd) <= gap:
                verts.append(m.vertices[np.unique(m.faces[r.faces])])
            elif dot < -0.99 and abs(d + rd) <= gap:
                verts.append(m.vertices[np.unique(m.faces[r.faces])])
        if not verts:
            continue
        vv = np.vstack(verts)
        if float(vv[:, axis].max() - vv[:, axis].min()) < length - gap:
            raise _Reject(
                "a side face does not run the whole length, so the outline is not constant",
                4,
            )
    # A vertical countersink on a Z extrusion is a cone. A side frustum is
    # already named as a boss. A draft, a boss chamfer, and any other cone
    # whose axis is not Z stay refused, with the same message as before. An
    # X or Y extrusion never takes the countersink path, so a 45 degree
    # chamfer on a side hole still falls through to the combined-extrusion
    # script.
    hole_cones = []
    if draft_angle is not None and any(
            r.area >= _min_area(m) and id(r) not in used_cones and id(r) not in fillet_ids
            for r in cone_regions):
        raise _Reject(
            "a countersink or chamfer on a drafted outline is not supported yet", 6)
    if cone_regions:
        if axis != 2:
            raise _Reject(
                "a countersink, chamfer or draft on an extruded outline is not supported yet",
                6,
            )
        for region in cone_regions:
            if id(region) in used_cones or id(region) in fillet_ids:
                continue
            cone = region.surface
            if (region.area < _min_area(m) or _principal_axis(cone.axis) != 2
                    or _cone_outward(m, region, cone)):
                raise _Reject(
                    "a countersink, chamfer or draft on an extruded outline is not supported yet",
                    6,
                )
            hole_cones.append(region)
    try:
        holes, bosses = _cylinder_features(
            m, regions, tol, axis, origin, length, outline, cutouts, hole_cones, fillet_ids,
            cone_preview, side_bosses,
            {id(region) for preview in side_previews for region in preview["regs"]})
    except Unsupported as e:
        raise _Reject(str(e), 6) from e
    if draft_angle is not None:
        dist = float(length) * math.tan(math.radians(float(draft_angle)))
        if dist > 1e-6:
            top = offset_polygon(outline, dist)
            if top is None:
                raise _Reject("extrude_draft collapses the top outline", 6)
            slack = _eps(tol, 0.2)
            for hole in holes:
                if hole.get("axis") != "Z" or "x" not in hole or "y" not in hole:
                    continue
                rad = float(hole["d"]) / 2.0
                for key in ("csk_d", "cbore_d"):
                    if key in hole:
                        rad = max(rad, float(hole[key]) / 2.0)
                if not _circle_inside((hole["x"], hole["y"]), rad, top, [], slack):
                    raise _Reject("a hole does not stay inside the drafted outline", 6)
    profile = {
        "axis": _AXIS_NAME[axis],
        "origin": float(origin),
        "length": float(length),
        "outline": outline,
        "cutouts": cutouts,
    }
    if draft_angle is not None:
        profile["draft"] = float(draft_angle)
    if fillet_radius is not None:
        profile["fillet_r"] = float(fillet_radius)
    return {
        "profile": profile,
        "holes": holes,
        "bosses": bosses,
        "pads": [],
    }


def _summarize(failures: list[tuple[int, _Reject]]) -> str:
    if not failures:
        return "not a straight extrusion along X, Y, or Z"
    best = max(failures, key=lambda t: t[1].rank)
    if best[1].rank >= 4:
        axis = _AXIS_NAME[best[0]]
        return f"not a straight extrusion along {axis}: {best[1]}"
    # every axis failed while classifying faces. Say what each one ran into.
    bits = []
    for axis, err in failures:
        if err.rank <= 1:
            bits.append(f"along {_AXIS_NAME[axis]}, {err}")
        else:
            bits.append(f"along {_AXIS_NAME[axis]}, {err}")
    if best[1].rank <= 1 and all(err.rank <= 1 for _a, err in failures):
        return ("not a straight extrusion along X, Y, or Z. "
                + "; ".join(bits)
                + ". The cross-section changes along the part")
    return "not a straight extrusion. " + "; ".join(bits)


def _refine_cone_centre(pts, centre):
    """Move ``centre`` in XY so the radius changes linearly with height."""
    from scipy.optimize import minimize

    pts = np.asarray(pts, float)
    start = np.asarray(centre[:2], float)

    def cost(xy):
        rho = np.linalg.norm(pts[:, :2] - xy, axis=1)
        sol, *_ = np.linalg.lstsq(np.c_[pts[:, 2], np.ones(len(pts))], rho, rcond=None)
        pred = float(sol[0]) * pts[:, 2] + float(sol[1])
        return float(np.percentile(np.abs(rho - pred), 90))

    opt = minimize(cost, start, method="Nelder-Mead",
                   options={"xatol": 0.02, "fatol": 0.005, "maxiter": 50})
    if not np.isfinite(opt.fun) or opt.fun > cost(start) + 1e-6:
        return np.asarray(centre, float)
    return np.array([float(opt.x[0]), float(opt.x[1]), float(centre[2])])


def _cone_about_vertical(pts, centre, tol: float, refine: bool = True):
    """Cone on the vertical line through ``centre``, or None."""
    pts = np.asarray(pts, float)
    if refine:
        centre = _refine_cone_centre(pts, centre)
    rho = np.linalg.norm(pts[:, :2] - centre[:2], axis=1)
    if float(np.ptp(pts[:, 2])) < max(4.0 * tol, 0.5):
        return None
    sol, *_ = np.linalg.lstsq(np.c_[pts[:, 2], np.ones(len(pts))], rho, rcond=None)
    slope = float(sol[0])
    if abs(slope) < math.tan(math.radians(1.5)):
        return None
    alpha = math.atan(abs(slope))
    if not 0.025 < alpha < math.pi / 2.0 - 0.05:
        return None
    axis_sign = 1.0 if slope > 0.0 else -1.0
    z_apex = -float(sol[1]) / slope
    if not math.isfinite(z_apex):
        return None
    cone = Cone(
        np.array([float(centre[0]), float(centre[1]), float(z_apex)]),
        np.array([0.0, 0.0, axis_sign]),
        float(alpha),
    )
    err = float(np.percentile(cone.distance(pts), 90))
    if err > max(8.0 * tol, 0.25):
        return None
    return cone


def _section_span(centre_xy, pts) -> float:
    """How much of a turn ``pts`` cover around a vertical axis."""
    rel = np.asarray(pts, float)[:, :2] - np.asarray(centre_xy, float)
    ang = np.arctan2(rel[:, 1], rel[:, 0])
    ang = np.sort(ang)
    if len(ang) < 3:
        return 0.0
    gaps = np.diff(ang)
    wrap = float(ang[0] + 2.0 * math.pi - ang[-1])
    return float(2.0 * math.pi - max(float(gaps.max()), wrap))


def _adjacent_wall_planes(mesh, region, regions):
    """Non-cap planes that share an edge with ``region``."""
    if regions is None:
        return []
    label = -np.ones(len(mesh.faces), int)
    for i, reg in enumerate(regions):
        if len(reg.faces):
            label[reg.faces] = i
    owned = set(int(f) for f in region.faces)
    found = []
    seen = set()
    for a, b in mesh.face_adjacency:
        a, b = int(a), int(b)
        if (a in owned) == (b in owned):
            continue
        other = b if a in owned else a
        j = int(label[other])
        if j < 0 or j in seen or not isinstance(regions[j].surface, Plane):
            continue
        seen.add(j)
        normal = np.asarray(regions[j].surface.normal, float)
        length = float(np.linalg.norm(normal))
        if length < 1e-12 or abs(float(normal[2]) / length) > 0.5:
            continue
        found.append(regions[j].surface)
    return found


def _line_at_height(plane, z: float):
    """Unit horizontal line of ``plane`` at height ``z``: ``a x + b y = c``."""
    normal = np.asarray(plane.normal, float)
    length = float(np.linalg.norm(normal))
    if length < 1e-12:
        return None
    normal = normal / length
    horizontal = math.hypot(float(normal[0]), float(normal[1]))
    if horizontal < 0.4:
        return None
    return (
        float(normal[0]) / horizontal,
        float(normal[1]) / horizontal,
        (float(plane.d) / length - float(normal[2]) * float(z)) / horizontal,
    )


def _bisector_centre(pts, walls):
    """Axis of the round tangent to two walls, or None.

    A free fit of a short arc accepts a larger radius that is not tangent to
    the walls. The centre of a drafted corner lies on the bisector of those
    walls, and the radius is the distance to either wall.
    """
    if len(walls) < 2:
        return None
    z_mid = float(np.median(np.asarray(pts, float)[:, 2]))
    lines = []
    for plane in walls:
        got = _line_at_height(plane, z_mid)
        if got is not None:
            lines.append((got, plane))
    best_pair = None
    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            a1, b1, _c1 = lines[i][0]
            a2, b2, _c2 = lines[j][0]
            cross = abs(a1 * b2 - a2 * b1)
            if best_pair is None or cross > best_pair[0]:
                best_pair = (cross, i, j)
    if best_pair is None or best_pair[0] < 0.3:
        return None
    (a1, b1, c1), plane1 = lines[best_pair[1]]
    (a2, b2, c2), plane2 = lines[best_pair[2]]
    det = a1 * b2 - a2 * b1
    corner = np.array([(c1 * b2 - c2 * b1) / det, (a1 * c2 - a2 * c1) / det])
    u1 = np.array([a1, b1])
    u2 = np.array([a2, b2])
    pts = np.asarray(pts, float)
    reach = max(float(np.linalg.norm(pts[:, :2] - corner, axis=1).max()) * 3.0, 8.0)
    best = None
    for sign in (1.0, -1.0):
        direc = u1 + sign * u2
        length = float(np.linalg.norm(direc))
        if length < 0.3:
            continue
        direc = direc / length
        for step in np.linspace(-reach, reach, 81):
            centre = corner + float(step) * direc
            rho = np.linalg.norm(pts[:, :2] - centre, axis=1)
            radii = []
            ok = True
            for z in pts[:, 2]:
                signed = []
                for plane in (plane1, plane2):
                    line = _line_at_height(plane, float(z))
                    if line is None:
                        ok = False
                        break
                    signed.append(line[0] * centre[0] + line[1] * centre[1] - line[2])
                if not ok:
                    break
                if signed[0] * signed[1] <= 0.0:
                    ok = False
                    break
                radii.append(0.5 * (signed[0] + signed[1]))
            if not ok or len(radii) != len(pts):
                continue
            radii = np.asarray(radii, float)
            if float(np.median(radii)) < 0.0:
                radii = -radii
            if float(np.min(radii)) <= 0.05:
                continue
            err = float(np.percentile(np.abs(rho - radii), 90))
            if best is None or err < best[0]:
                best = (err, centre.copy())
    if best is None:
        return None
    return np.array([float(best[1][0]), float(best[1][1]), float(np.median(pts[:, 2]))])


def _vertical_cone_centre(pts):
    """Horizontal centre of a vertical cone through ``pts``.

    The mean of a partial arc sits toward the arc, and one local search
    started at the best coarse cell can stop on a cone of the wrong radius.
    The grid covers the patch grown by its own width. The best few cells are
    refined, and the lowest residual wins.
    """
    pts = np.asarray(pts, float)
    xy = pts[:, :2]
    lo = xy.min(axis=0)
    hi = xy.max(axis=0)
    span = np.maximum(hi - lo, 0.5)

    def cost(x, y):
        rho = np.linalg.norm(xy - np.array([x, y]), axis=1)
        sol, *_ = np.linalg.lstsq(np.c_[pts[:, 2], np.ones(len(pts))], rho, rcond=None)
        pred = float(sol[0]) * pts[:, 2] + float(sol[1])
        return float(np.percentile(np.abs(rho - pred), 90))

    scored = []
    for x in np.linspace(float(lo[0] - span[0]), float(hi[0] + span[0]), 9):
        for y in np.linspace(float(lo[1] - span[1]), float(hi[1] + span[1]), 9):
            scored.append((cost(x, y), float(x), float(y)))
    scored.sort(key=lambda item: item[0])
    best = None
    z_mid = float(np.median(pts[:, 2]))
    for _err, x, y in scored[:4]:
        centre = _refine_cone_centre(pts, np.array([x, y, z_mid]))
        err = cost(float(centre[0]), float(centre[1]))
        if best is None or err < best[0]:
            best = (err, centre)
    return best[1]


def _accept_vertical_cone(pts, centre, tol: float, refine: bool):
    cone = _cone_about_vertical(pts, centre, tol, refine=refine)
    if cone is None:
        return None
    err = float(np.percentile(cone.distance(pts), 90))
    if err > max(8.0 * tol, 0.25):
        return None
    # A spurious shallow cone puts its axis far from the patch and the
    # points then cover only a sliver of a turn. A corner round does not.
    if _section_span(cone.apex[:2], pts) < math.radians(12.0):
        return None
    return cone


def _radius_at(cone, z: float) -> float:
    comp = float(cone.axis[2])
    if abs(comp) < 1e-12:
        return float("inf")
    return abs((float(z) - float(cone.apex[2])) / comp * math.tan(float(cone.half_angle)))


def _cone_options(mesh, region, tol: float, regions):
    """Vertical cones that could be this patch, tagged by how the centre was found.

    ``"wall"`` is the bisector of the two neighbouring walls. ``"axis"`` is
    the free fit's axis at mid-height. A short noisy arc accepts both, at
    different radii. The caller keeps the one that shares its radius with
    the other corners.
    """
    if len(region.faces) < 8:
        return []
    pts = mesh.vertices[np.unique(mesh.faces[region.faces])]
    if len(pts) < 8:
        return []
    surface = region.surface
    direction = _unit(getattr(surface, "axis", (0.0, 0.0, 1.0)))
    # A hole along X is not this cone. A drafted corner's free axis stays
    # well inside this, even when the fit leans.
    if abs(float(direction[2])) < math.cos(math.radians(35.0)):
        return []
    options = []
    locked = _bisector_centre(pts, _adjacent_wall_planes(mesh, region, regions))
    if locked is not None:
        cone = _accept_vertical_cone(pts, locked, tol, refine=False)
        if cone is not None:
            options.append(("wall", cone))
    comp = float(direction[2])
    if abs(comp) > 1e-8:
        z_mid = float(np.median(pts[:, 2]))
        origin = np.asarray(surface.point if isinstance(surface, Cylinder) else surface.apex, float)
        cone = _accept_vertical_cone(
            pts, origin + ((z_mid - float(origin[2])) / comp) * direction, tol, refine=True)
        if cone is not None:
            options.append(("axis", cone))
    if options:
        return options
    cone = _accept_vertical_cone(pts, _vertical_cone_centre(pts), tol, refine=False)
    if cone is None:
        return []
    return [("grid", cone)]


def _choose_vertical_cones(options, tol: float):
    """One cone per patch, sharing the wall-tangent radius when one exists."""
    if not options:
        return []
    z0 = min(float(np.min(pts[:, 2])) for _opts, pts in options)
    wall = []
    for opts, _pts in options:
        for kind, cone in opts:
            if kind == "wall":
                wall.append(_radius_at(cone, z0))
                break
    pool = wall or [_radius_at(cone, z0) for opts, _pts in options for _kind, cone in opts]
    target = float(np.median(pool))
    limit = max(4.0 * tol, 0.35)
    chosen = []
    for opts, pts in options:
        # The wall bisector is the tangent axis. A free-axis fit of a short
        # arc can sit inside the same band at a drifted radius and pull the
        # shared value off. Keep the bisector when it already agrees.
        walls = [cone for kind, cone in opts
                 if kind == "wall" and abs(_radius_at(cone, z0) - target) <= limit]
        if walls:
            chosen.append(walls[0])
            continue
        near = [cone for _kind, cone in opts if abs(_radius_at(cone, z0) - target) <= limit]
        group = near or [cone for _kind, cone in opts]

        def miss(cone, pts=pts):
            return (abs(_radius_at(cone, z0) - target),
                    float(np.percentile(cone.distance(pts), 90)))

        chosen.append(min(group, key=miss))
    return chosen


def _cone_sliver(mesh, region, cones, tol: float) -> bool:
    """Triangles of a cone that the fitter called a sphere.

    A short drill point splits under 0.05 mm of noise. The patch is small
    and lies on the cone, so it is not a spherical feature.
    """
    if region.area > max(40.0 * float(tol), 2.0) or not len(region.faces):
        return False
    verts = mesh.vertices[np.unique(mesh.faces[region.faces])]
    if len(verts) < 3:
        return False
    near = max(4.0 * float(tol), 0.25)
    for other in cones:
        cone = other.surface
        if _loose_axis(cone.axis) != 2:
            continue
        if float(np.median(cone.distance(verts))) <= near:
            return True
    return False


def extract_extrusion(m: trimesh.Trimesh, regions, tol: float) -> dict:
    """Recognise one straight extrusion. Raises :class:`Unsupported` otherwise."""
    if any(r.surface is None for r in regions):
        raise Unsupported("part has unfitted (faceted) regions")
    # A noisy fillet can come back as a tilted cone. If the vertices lie on a
    # principal cylinder, use that for this fit and put the original surface
    # back afterwards. A drafted corner is a cone about Z instead: the cylinder
    # does not fit, and the cone does.
    replaced = []
    cones = [r for r in regions if isinstance(r.surface, Cone)]
    slivers = {id(r) for r in regions
               if isinstance(r.surface, Sphere) and _cone_sliver(m, r, cones, tol)}
    kept = [r for r in regions if id(r) not in slivers]
    try:
        leaned = []
        for r in kept:
            s = r.surface
            if isinstance(s, Sphere):
                raise Unsupported("sphere faces are not supported yet")
            if not isinstance(s, (Plane, Cylinder, Cone, Torus)):
                raise Unsupported(f"{s.kind} faces are not supported yet")
            if isinstance(s, (Cylinder, Cone)) and _principal_axis(s.axis) is None:
                pts = m.vertices[np.unique(m.faces[r.faces])] if len(r.faces) else np.zeros((0, 3))
                cyl = fit_principal_cylinder(pts, tol)
                if cyl is not None:
                    replaced.append((r, s))
                    r.surface = cyl
                    continue
                options = _cone_options(m, r, tol, regions)
                if not options:
                    raise Unsupported("curved surface whose axis is not aligned with X, Y or Z")
                leaned.append((r, s, options, pts))
        if leaned:
            chosen = _choose_vertical_cones([(opts, pts) for _r, _s, opts, pts in leaned], tol)
            for (region, old, _opts, _pts), cone in zip(leaned, chosen):
                replaced.append((region, old))
                region.surface = cone
        failures = []
        for axis in (0, 1, 2):
            try:
                return _along(m, kept, tol, axis)
            except _Reject as e:
                failures.append((axis, e))
        raise Unsupported(_summarize(failures))
    finally:
        for region, old in replaced:
            region.surface = old
