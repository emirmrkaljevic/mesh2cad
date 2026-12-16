"""Region segmentation by normal-coherent region growing + primitive fits."""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import networkx as nx
import numpy as np
import trimesh

from .fit import (Cone, Cylinder, Plane, Sphere, Torus, fit_cylinder, fit_plane, fit_sphere,
                  refine_cylinder, refine_sphere, fit_cone, refine_cone, fit_cone_about_axis,
                  snap_tangent_cylinder)


@dataclass
class Region:
    faces: np.ndarray
    surface: Plane | Cylinder | Sphere | Cone | None  # None = faceted fallback
    area: float


def _neighbors(m: trimesh.Trimesh):
    nb = [[] for _ in range(len(m.faces))]
    for a, b in m.face_adjacency:
        nb[a].append(b)
        nb[b].append(a)
    return nb


def _analytic_mesh(m: trimesh.Trimesh) -> bool:
    """True when dihedral angles sit on a few exact values.

    A CAD tessellation with no scan noise piles adjacency angles on 0° (the
    interior of a planar face) and on the facet angles of cylinders, cones and
    fillets. Gaussian noise spreads the same edges across the histogram, so
    the eight busiest half-degree bins no longer cover it. Smoothing and a
    wide grow angle are for that noisy case; on a clean tessellation they
    rotate exact normals and weld distinct faces together.
    """
    ang = m.face_adjacency_angles
    if len(ang) < 8:
        return True
    hist, _ = np.histogram(np.degrees(ang), bins=np.arange(0.0, 180.5, 0.5))
    total = float(hist.sum())
    if total <= 0:
        return True
    return float(np.sort(hist)[-8:].sum()) / total >= 0.75


def segment(m: trimesh.Trimesh, tol: float, angle_deg: float = 20.0,
            min_area_frac: float = 0.002, cylinders: bool = True,
            spheres: bool = True, cones: bool = True) -> list[Region]:
    nb = _neighbors(m)
    # segmentation of a noisy mesh runs on a denoised copy; fits use original
    # geometry. A clean CAD tessellation is already exact — Taubin smoothing
    # swings those normals by tens of degrees and the planes never form.
    analytic = _analytic_mesh(m)
    sm = m.copy()
    if not analytic:
        trimesh.smoothing.filter_taubin(sm, iterations=10)
    fn, area, cen = sm.face_normals, m.area_faces, m.triangles_center
    tri = m.triangles
    label = -np.ones(len(m.faces), int)
    # CAD planes meet their neighbours at a sharp edge. Half a degree keeps
    # every triangle of a planar face and leaves the next cylinder facet out.
    grow_angle = 0.5 if analytic else angle_deg
    cos_t = np.cos(np.radians(grow_angle))
    if analytic:
        dist_tol = max(1e-4 * float(m.scale), 1e-6)
    else:
        dist_tol = max(3.0 * tol, 1e-9)
    # plane fragments of one CAD face are adjacent and numerically coplanar.
    # A 3° / 3·tol merge also glues neighbouring cylinder facets together.
    merge_ang = 0.5 if analytic else 3.0
    merge_dist = max(1e-4 * float(m.scale), 1e-6) if analytic else None
    regions: list[Region] = []

    # --- planes, seeded from largest faces
    for seed in np.argsort(-area):
        if label[seed] >= 0:
            continue
        rid = len(regions)
        members = [seed]
        label[seed] = rid
        plane = Plane(fn[seed], float(fn[seed] @ cen[seed]))
        q = deque([seed])
        grown = 0
        while q:
            f = q.popleft()
            for g in nb[f]:
                if label[g] >= 0:
                    continue
                if fn[g] @ plane.normal < cos_t:
                    continue
                if plane.distance(cen[g][None])[0] > dist_tol:
                    continue
                label[g] = rid
                members.append(g)
                q.append(g)
                grown += 1
                if grown % 50 == 0:
                    plane = _refit(tri, area, members, plane)
        members = np.array(members)
        plane = _refit(tri, area, members, plane)
        regions.append(Region(members, plane, float(area[members].sum())))

    total = area.sum()
    keep, leftover = [], []
    for r in regions:
        vp = m.vertices[np.unique(m.faces[r.faces])]
        # On a noisy mesh a thin strip is a slice of a cylinder and must not
        # stay a plane. On a CAD tessellation that test deletes real walls a
        # couple of millimetres wide, so it is skipped there. Area is checked
        # first: a noisy mesh grows thousands of slivers, and the extent test
        # is not free.
        ok = (r.area >= min_area_frac * total
              and (analytic or _minor_extent(m, r) > 0.05 * m.scale)
              and np.percentile(r.surface.distance(vp), 90) < 2.5 * tol)
        (keep if ok else leftover).append(r)

    keep, leftover, strip_cyls = _claim_strip_cylinders(m, sm, keep, leftover, tol, shallow=analytic)
    keep, more = _strip_chains(m, sm, keep, tol)
    leftover += more
    fillets = []
    if cylinders:
        keep, leftover, fillets = _claim_fillets(m, sm, nb, keep, leftover, tol)

    # --- leftovers: give them to planes, then fit cylinders or spheres
    out = _merge_planes(m, keep, tol, ang_deg=merge_ang, dist=merge_dist,
                        adjacent_only=analytic) + strip_cyls + fillets
    if leftover:
        left = np.concatenate([r.faces for r in leftover])
        out = _absorb(m, nb, out + [Region(left, None, float(area[left].sum()))], tol,
                      match_normals=analytic)
        out = [r for r in out if r.surface is not None or len(r.faces)]
        rest = [r for r in out if r.surface is None]
        out = [r for r in out if r.surface is not None]
        if rest:
            left = np.concatenate([r.faces for r in rest])
            out += _cylinder_regions(m, sm, nb, left, tol, cylinders, spheres, cones,
                                     analytic=analytic)
    for _ in range(3):
        out = _merge_planes(m, out, tol, ang_deg=merge_ang, dist=merge_dist,
                            adjacent_only=analytic)
        out = _merge_cylinders(m, out, tol, adjacent_only=analytic)
        if spheres:
            out = _promote_spheres(m, sm, out, tol, analytic=analytic)
            out = _merge_spheres(m, out, tol)
        if cones:
            out = _promote_cones(m, sm, out, tol)
            out = _merge_cones(m, out, tol)
        out = _absorb(m, nb, out, tol, match_normals=analytic)
        out = _dissolve_small(m, nb, out, tol, match_normals=analytic)
        out = [r for r in out if len(r.faces)]
    out = _absorb(m, nb, out, tol, force_frac=0.005, match_normals=analytic)
    # On a noisy mesh, neighbours take the rim of a mixed patch (a boss-top
    # annulus grown with the cone) and leave the flat ring unfitted. Fit that
    # ring on its own. A clean tessellation is left to the sharp-edge repair
    # below; refitting it here glues faces the repair keeps apart.
    if not analytic:
        out = _refit_unfitted(m, sm, nb, out, tol, cylinders, spheres, cones, analytic)
    if cones:
        out = _reclaim_coaxial_cones(m, sm, nb, out, tol)
    if cylinders:
        out = _resnap_fillets(m, nb, out, tol)
    if analytic and cylinders:
        # A clean tessellation still glues a chamfer to the wall it meets, and
        # a ring of flat faces whose corners lie on a circle comes back as one
        # cylinder or sphere. Split those real edges and refit the pieces.
        # With cylinders disabled the hole wall has to stay unfitted so the
        # caller falls back, which is what that flag asks for.
        repaired, changed = _repair_sharp(m, nb, out, tol)
        if changed:
            out = _merge_planes(m, repaired, tol, ang_deg=merge_ang, dist=merge_dist,
                                adjacent_only=True)
            out = _merge_cylinders(m, out, tol, adjacent_only=True)
            if cones:
                out = _merge_cones(m, out, tol)
            reclaimed = _reclaim_faceted_cylinders(m, out, tol)
            # Subdivided cylinder facets are coplanar patches, not one triangle.
            reclaimed = _reclaim_faceted_cylinders(m, reclaimed, tol, min_faces=5, max_faces=48)
            if len(reclaimed) != len(out):
                out = _merge_cylinders(m, reclaimed, tol, adjacent_only=True)
    if cylinders:
        # a fillet between a plane and a coaxial cylinder is a torus. Claim it
        # last so a miss leaves the planes, cylinders and cones alone.
        out = _claim_tori(m, nb, out, tol)
    if cones:
        # a round on the free end of a cone frustum is the same kind of torus,
        # tangent to the cone instead of a cylinder. The band is otherwise
        # fitted as a sphere.
        out = _claim_cone_tori(m, nb, out, tol)
    if cylinders and spheres:
        # a box with every edge filleted meets in sphere octants. Claim that
        # only when one radius fits all twelve edges; a miss leaves the
        # earlier planes and cylinders alone.
        claimed = _claim_rounded_box(m, sm, out, tol)
        if claimed is not None:
            out = claimed
    return [r for r in out if len(r.faces)]


def _strip_chains(m, sm, regs, tol, frac=0.05):
    """Chains of small adjacent planes that together form a cylinder
    (a faceted / scanned cylinder segmented as strips)."""
    lab = -np.ones(len(m.faces), int)
    for i, r in enumerate(regs):
        lab[r.faces] = i
    small = {i for i, r in enumerate(regs) if r.area < frac * m.area}
    pairs = set()
    for a, b in lab[m.face_adjacency]:
        if a != b and a in small and b in small:
            pairs.add((min(a, b), max(a, b)))
    g = nx.Graph()
    g.add_nodes_from(small)
    g.add_edges_from(pairs)
    moved = set()
    for comp in nx.connected_components(g):
        if len(comp) < 3:
            continue
        comp = set(comp)
        for _ in range(5):
            if len(comp) < 3:
                break
            faces = np.concatenate([regs[i].faces for i in comp])
            cyl = fit_cylinder(m.triangles_center[faces], sm.face_normals[faces])
            if cyl is None or cyl.radius > 0.5 * m.scale:
                break
            fit = {i for i in comp if np.percentile(
                cyl.distance(m.vertices[np.unique(m.faces[regs[i].faces])]), 90) < 3 * tol}
            if fit == comp:
                moved |= comp
                break
            comp = fit
    return ([r for i, r in enumerate(regs) if i not in moved],
            [r for i, r in enumerate(regs) if i in moved])


def _claim_strip_cylinders(m, sm, keep, leftover, tol, frac=0.05, shallow=False):
    """Turn chains of tangent planar strips into a cylinder region.

    A noisy cylinder is often region-grown as strips. Two adjacent strips
    already determine a radius; isolated strips on that same cylinder are
    taken with them so a later absorb cannot grow those planes across the
    wall. Cone-like strips (normals tilted toward the axis) are left alone.
    """
    if len(keep) < 2:
        return keep, leftover, []
    lab = -np.ones(len(m.faces), int)
    for i, r in enumerate(keep):
        if len(r.faces):
            lab[r.faces] = i
    small = {i for i, r in enumerate(keep)
             if 0 < r.area < frac * m.area and isinstance(r.surface, Plane)}
    if len(small) < 2:
        return keep, leftover, []
    g = nx.Graph()
    g.add_nodes_from(small)
    # a facet step on a cylinder or fillet is a shallow angle. A 45°+ corner
    # is a real edge between two planes; chaining across it poisons the fit.
    # Noisy strips wobble past that, so the gate is only for clean tessellations.
    step = float(np.cos(np.radians(35.0)))
    for a, b in lab[m.face_adjacency]:
        a, b = int(a), int(b)
        if a == b or a not in small or b not in small:
            continue
        if shallow:
            na = np.asarray(keep[a].surface.normal, float)
            nb_ = np.asarray(keep[b].surface.normal, float)
            if float(na @ nb_) < step:
                continue
        g.add_edge(a, b)
    cands = []
    for comp in nx.connected_components(g):
        comp = set(comp)
        if len(comp) < 2:
            continue
        cyl = None
        for _ in range(5):
            if len(comp) < 2:
                break
            faces = np.concatenate([keep[i].faces for i in comp])
            cyl = fit_cylinder(m.triangles_center[faces], sm.face_normals[faces])
            if cyl is None or not 0 < cyl.radius <= 0.5 * m.scale:
                comp = set()
                break
            fit = {i for i in comp if np.percentile(
                cyl.distance(m.vertices[np.unique(m.faces[keep[i].faces])]), 90) < 3 * tol}
            if fit == comp:
                break
            comp = fit
            cyl = None
        if cyl is None or len(comp) < 2:
            continue
        dots = [abs(float(keep[i].surface.normal @ cyl.axis)) for i in comp]
        if float(np.median(dots)) > 0.35:
            continue
        cands.append((cyl, comp))
    if not cands:
        return keep, leftover, []
    cands.sort(key=lambda c: -sum(keep[i].area for i in c[1]))
    groups = []
    for cyl, comp in cands:
        for grp in groups:
            c0 = grp[0][0]
            coaxial = (abs(float(cyl.axis @ c0.axis)) > 0.98
                       and abs(cyl.radius - c0.radius) < 0.15 * max(c0.radius, 1e-9)
                       and np.linalg.norm(np.cross(cyl.point - c0.point, c0.axis)) < 0.15 * c0.radius)
            if coaxial:
                grp.append((cyl, comp))
                break
        else:
            groups.append([(cyl, comp)])
    drop = set()
    extra = []
    for grp in groups:
        comp = set()
        for _, c in grp:
            comp |= c
        if comp & drop:
            comp -= drop
        if len(comp) < 2:
            continue
        faces = np.concatenate([keep[i].faces for i in comp])
        cyl = fit_cylinder(m.triangles_center[faces], sm.face_normals[faces])
        if cyl is None or not 0 < cyl.radius <= 0.5 * m.scale:
            continue
        for i in list(small):
            if i in comp or i in drop:
                continue
            if abs(float(keep[i].surface.normal @ cyl.axis)) > 0.35:
                continue
            pts = m.vertices[np.unique(m.faces[keep[i].faces])]
            if np.percentile(cyl.distance(pts), 90) < 3 * tol:
                comp.add(i)
        faces = np.concatenate([keep[i].faces for i in comp])
        pts = m.vertices[np.unique(m.faces[faces])]
        cyl = refine_cylinder(cyl, pts)
        if not np.isfinite(cyl.radius) or not 0 < cyl.radius <= 0.5 * m.scale:
            continue
        if np.percentile(cyl.distance(pts), 90) > max(4 * tol, 0.02 * cyl.radius):
            continue
        # a spherical cap also breaks into strips; don't steal it.
        # On a noisy mesh the centroid residual is the check the synthetic
        # parts were tuned with. On a clean tessellation those centroids sit
        # inside the cylinder by the sagitta, so a sphere that misses the
        # vertices by a millimetre looks better; compare the vertices there.
        cens = m.triangles_center[faces]
        sph = fit_sphere(cens, sm.face_normals[faces])
        if sph is not None:
            if shallow:
                steal = _better_fit(np.percentile(sph.distance(pts), 90),
                                    np.percentile(cyl.distance(pts), 90), tol, 1.0)
            else:
                steal = np.percentile(sph.distance(cens), 90) <= np.percentile(cyl.distance(cens), 90)
            if steal:
                continue
        drop |= comp
        extra.append(Region(faces, cyl, float(m.area_faces[faces].sum())))
    if not drop:
        return keep, leftover, []
    drop_faces = set(np.concatenate([keep[i].faces for i in drop]).tolist())
    new_keep = [r for i, r in enumerate(keep) if i not in drop]
    new_left = []
    for r in leftover:
        faces = r.faces[~np.isin(r.faces, list(drop_faces))] if len(r.faces) else r.faces
        if len(faces):
            new_left.append(Region(faces, r.surface, float(m.area_faces[faces].sum())))
    return new_keep, new_left, extra


def _drop_claimed(m, regs, claimed):
    out = []
    area = m.area_faces
    for r in regs:
        if not len(r.faces):
            continue
        keep = r.faces[~claimed[r.faces]]
        if len(keep) == 0:
            continue
        if len(keep) == len(r.faces):
            out.append(r)
            continue
        surf = r.surface
        if isinstance(surf, Plane) and len(keep) >= 3:
            surf = _refit(m.triangles, area, keep, surf)
        out.append(Region(keep, surf, float(area[keep].sum())))
    return out


def _fit_partial_cylinder(m, sm, faces):
    """Best refined cylinder on ``faces``, or None when the patch is not cylindrical."""
    best = None
    pts = m.vertices[np.unique(m.faces[faces])]
    cen = m.triangles_center[faces]
    for nrm in (sm.face_normals[faces], m.face_normals[faces]):
        cyl = fit_cylinder(cen, nrm)
        if cyl is None or not 0 < cyl.radius <= 0.5 * m.scale:
            continue
        cyl = refine_cylinder(cyl, pts)
        if not np.isfinite(cyl.radius) or not 0 < cyl.radius <= 0.5 * m.scale:
            continue
        err = float(np.percentile(cyl.distance(pts), 90))
        if best is None or err < best[0]:
            best = (err, cyl)
    return None if best is None else best


def _claim_fillets(m, sm, nb, keep, leftover, tol):
    """Turn a narrow round between two planes into one partial cylinder.

    Region growing slices a constant-radius fillet into thin planar strips,
    and those strips are too slim to be kept as planes. The middle of a noisy
    fillet can also survive as its own small plane and split the strip in
    two. A connected patch of those faces that lies on a cylinder tangent to
    two large planes is the fillet; it is snapped onto the planes so the
    B-rep trim is tangent instead of a chord through the mesh.
    """
    total = float(m.area_faces.sum()) or 1.0
    big = []
    for i, r in enumerate(keep):
        if isinstance(r.surface, Plane) and r.area >= 0.02 * total and len(r.faces):
            big.append(i)
    if len(big) < 2:
        return keep, leftover, []
    eligible = np.zeros(len(m.faces), bool)
    for r in leftover:
        if len(r.faces):
            eligible[r.faces] = True
    big_set = set(big)
    big_normals = []
    for i in big:
        n = np.asarray(keep[i].surface.normal, float)
        ln = float(np.linalg.norm(n))
        if ln > 1e-12:
            big_normals.append(n / ln)
    # a fillet's own middle can survive as a small plane (~45° to both walls).
    # a fragment of a real wall is nearly parallel to a big plane and must stay
    # out of the fillet patch, or it bridges two corners into one bogus cylinder.
    # the fragment is still a real wall, so it counts as a tangent neighbour.
    parallel = float(np.cos(np.radians(18.0)))
    walls = set(big)
    for i, r in enumerate(keep):
        if i in big_set or not len(r.faces) or not isinstance(r.surface, Plane):
            continue
        n = np.asarray(r.surface.normal, float)
        ln = float(np.linalg.norm(n))
        if ln < 1e-12:
            continue
        n = n / ln
        if any(abs(float(n @ b)) >= parallel for b in big_normals):
            walls.add(i)
            continue
        eligible[r.faces] = True
    faces = np.where(eligible)[0]
    if len(faces) < 8:
        return keep, leftover, []
    fset = set(int(f) for f in faces)
    seen = set()
    comps = []
    for s in faces:
        s = int(s)
        if s in seen:
            continue
        comp, q = [], deque([s])
        seen.add(s)
        while q:
            f = q.popleft()
            comp.append(f)
            for g in nb[f]:
                if g in fset and g not in seen:
                    seen.add(g)
                    q.append(g)
        comps.append(np.asarray(comp, int))
    lab = -np.ones(len(m.faces), int)
    for i in walls:
        lab[keep[i].faces] = i
    claimed = np.zeros(len(m.faces), bool)
    extra = []
    area = m.area_faces
    for comp in comps:
        if len(comp) < 8 or float(area[comp].sum()) < 0.001 * total:
            continue
        fitted = _fit_partial_cylinder(m, sm, comp)
        if fitted is None:
            continue
        err, cyl = fitted
        # boundary vertices are shared with the walls, so a true fillet's p90
        # sits a little above the noise floor
        if err > max(6.0 * tol, 0.06 * cyl.radius):
            continue
        pts = m.vertices[np.unique(m.faces[comp])]
        span = 2.0 * np.pi - _angular_gap(cyl.axis, cyl.point, pts)
        if not np.radians(25.0) <= span <= np.radians(190.0):
            continue
        neigh_ids = []
        seen_n = set()
        for f in comp:
            for g in nb[f]:
                j = int(lab[g])
                if j >= 0 and j not in seen_n:
                    seen_n.add(j)
                    neigh_ids.append(j)
        # a wall fragment counts only when the free fit is already tangent to
        # it. Otherwise a patch that covers two corners snaps onto the fragment
        # and comes back as one cylinder of the wrong radius.
        axis0 = np.asarray(cyl.axis, float)
        axis0 = axis0 / max(float(np.linalg.norm(axis0)), 1e-12)
        planes = []
        for j in neigh_ids:
            plane = keep[j].surface
            if j not in big_set:
                n = np.asarray(plane.normal, float)
                ln = float(np.linalg.norm(n))
                if ln < 1e-12:
                    continue
                n, d = n / ln, float(plane.d) / ln
                if abs(float(n @ axis0)) > 0.30:
                    continue
                signed = float(n @ np.asarray(cyl.point, float) - d)
                if abs(abs(signed) - cyl.radius) > max(2.0 * tol, 0.05 * cyl.radius):
                    continue
            planes.append(plane)
        snapped = snap_tangent_cylinder(cyl, planes, tol, pts)
        if snapped is None:
            continue
        ends = 0
        for plane in planes:
            n = plane.normal / max(float(np.linalg.norm(plane.normal)), 1e-12)
            if abs(float(n @ snapped.axis)) > 0.90:
                ends += 1
        if ends < 2:
            continue
        # a sharp edge with noise stays within a few tolerances of both walls.
        # a real quarter-cylinder leaves them by about 0.29*r at mid-arc
        if _fillet_crown(pts, planes, snapped) < max(4.0 * tol, 0.20 * snapped.radius):
            continue
        err2 = float(np.percentile(snapped.distance(pts), 90))
        if err2 > max(6.0 * tol, 0.08 * snapped.radius, err * 2.5):
            continue
        if abs(float(snapped.axis @ cyl.axis)) < 0.95:
            continue
        cens = m.triangles_center[comp]
        sph = fit_sphere(cens, sm.face_normals[comp])
        if sph is not None and float(np.percentile(sph.distance(pts), 90)) <= 0.75 * max(err2, 1e-9):
            continue
        # A drafted corner is a cone, and the free cylinder is only a tilted
        # compromise. A constant-radius fillet is already that cylinder:
        # fit_cone declines, or the refined cone does not win by a clear margin.
        cone = fit_cone(cens, m.face_normals[comp])
        if cone is None:
            cone = fit_cone(cens, sm.face_normals[comp])
        if cone is not None:
            cone = refine_cone(cone, pts)
            cerr = float(np.percentile(cone.distance(pts), 90))
            if (math.degrees(float(cone.half_angle)) >= 2.0
                    and cerr <= 0.5 * max(err2, 1e-9)
                    and err2 - cerr > max(4.0 * tol, 0.02)):
                continue
        claimed[comp] = True
        extra.append(Region(comp, snapped, float(area[comp].sum())))
    if not claimed.any():
        return keep, leftover, []
    return _drop_claimed(m, keep, claimed), _drop_claimed(m, leftover, claimed), extra


def _fillet_crown(pts, planes, cyl):
    """How far the patch lifts off the nearer of its two tangent walls."""
    axis = np.asarray(cyl.axis, float)
    axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
    walls = []
    point = np.asarray(cyl.point, float)
    for plane in planes:
        if not isinstance(plane, Plane):
            continue
        n = np.asarray(plane.normal, float)
        ln = float(np.linalg.norm(n))
        if ln < 1e-12:
            continue
        n, d = n / ln, float(plane.d) / ln
        if abs(float(n @ axis)) > 0.35:
            continue
        signed = float(n @ point - d)
        walls.append((abs(abs(signed) - float(cyl.radius)), n, d))
    if len(walls) < 2:
        return 0.0
    walls.sort(key=lambda t: t[0])
    pair = walls[:2]
    best = 0.0
    for pt in pts:
        best = max(best, min(abs(float(n @ pt - d)) for _, n, d in pair))
    return best


def _neighbor_planes(m, nb, regs, i):
    label = -np.ones(len(m.faces), int)
    for k, r in enumerate(regs):
        if len(r.faces):
            label[r.faces] = k
    planes, seen = [], set()
    for f in regs[i].faces:
        for g in nb[f]:
            j = int(label[g])
            if j >= 0 and j not in seen and isinstance(regs[j].surface, Plane):
                seen.add(j)
                planes.append(regs[j].surface)
    return planes


def _partial_span(m, cyl, faces):
    pts = m.vertices[np.unique(m.faces[faces])]
    if len(pts) < 6:
        return None
    return 2.0 * np.pi - _angular_gap(cyl.axis, cyl.point, pts)


def _tangent_fillet_wall(m, nb, regs, i, tol):
    """True when plane ``i`` is the tangent wall of a neighbouring fillet.

    The wall can be only a couple of millimetres wide (an L-bracket leg
    between two rounds). Its triangles lie close to the fillet cylinders, so
    the dissolve pass would delete the plane and leave the cylinders adjacent.
    """
    r = regs[i]
    if not isinstance(r.surface, Plane) or not len(r.faces):
        return False
    # slivers next to a noisy hole are not the wall between two fillets
    if r.area < max(15.0, 0.004 * m.area):
        return False
    n = np.asarray(r.surface.normal, float)
    ln = float(np.linalg.norm(n))
    if ln < 1e-12:
        return False
    n, d = n / ln, float(r.surface.d) / ln
    label = -np.ones(len(m.faces), int)
    for k, reg in enumerate(regs):
        if len(reg.faces):
            label[reg.faces] = k
    seen = set()
    for f in r.faces:
        for g in nb[f]:
            j = int(label[g])
            if j < 0 or j == i or j in seen:
                continue
            seen.add(j)
            cyl = regs[j].surface
            if not isinstance(cyl, Cylinder) or cyl.radius <= 0:
                continue
            axis = np.asarray(cyl.axis, float)
            axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
            if abs(float(n @ axis)) > 0.25:
                continue
            span = _partial_span(m, cyl, regs[j].faces)
            if span is None or not np.radians(25.0) <= span <= np.radians(190.0):
                continue
            signed = float(n @ np.asarray(cyl.point, float) - d)
            if abs(abs(signed) - cyl.radius) > max(3.0 * tol, 0.08 * cyl.radius):
                continue
            # only a real fillet is worth keeping a wall for; a noisy hole
            # fragment is also a partial cylinder and must not freeze the strips
            # beside a countersink
            pts = m.vertices[np.unique(m.faces[regs[j].faces])]
            if _fillet_crown(pts, _neighbor_planes(m, nb, regs, j), cyl) < max(4.0 * tol, 0.20 * cyl.radius):
                continue
            return True
    return False


def _fillet_protected(m, nb, regs, i, tol):
    """True when region ``i`` is a partial cylinder tangent to two planes."""
    r = regs[i]
    if not isinstance(r.surface, Cylinder) or len(r.faces) < 8:
        return False
    span = _partial_span(m, r.surface, r.faces)
    if span is None or not np.radians(25.0) <= span <= np.radians(190.0):
        return False
    pts = m.vertices[np.unique(m.faces[r.faces])]
    return snap_tangent_cylinder(r.surface, _neighbor_planes(m, nb, regs, i), tol, pts) is not None


def _resnap_fillets(m, nb, regs, tol):
    """Put fillet cylinders back on the planes after merges have refit them."""
    out = list(regs)
    for i, r in enumerate(regs):
        if not _fillet_protected(m, nb, regs, i, tol):
            continue
        pts = m.vertices[np.unique(m.faces[r.faces])]
        snapped = snap_tangent_cylinder(r.surface, _neighbor_planes(m, nb, regs, i), tol, pts)
        if snapped is None:
            continue
        old = float(np.percentile(r.surface.distance(pts), 90))
        new = float(np.percentile(snapped.distance(pts), 90))
        if new <= max(old * 2.0, old + max(4.0 * tol, 0.05 * snapped.radius)):
            out[i] = Region(r.faces, snapped, r.area)
    return out


def _angular_gap(axis, origin, pts):
    """Largest gap in the angle of ``pts`` around ``axis`` (radians)."""
    axis = axis / max(np.linalg.norm(axis), 1e-12)
    u = np.cross(axis, [1.0, 0.0, 0.0])
    if np.linalg.norm(u) < 0.1:
        u = np.cross(axis, [0.0, 1.0, 0.0])
    u = u / np.linalg.norm(u)
    v = np.cross(axis, u)
    rel = pts - origin
    ang = np.arctan2(rel @ v, rel @ u)
    ang = np.sort(ang)
    if len(ang) < 3:
        return 2 * np.pi
    gaps = np.diff(ang)
    wrap = ang[0] + 2 * np.pi - ang[-1]
    return float(max(gaps.max(), wrap))


def _reclaim_coaxial_cones(m, sm, nb, regs, tol):
    """Reassemble a narrow cone that noise left as strips beside a cylinder.

    Countersinks and chamfers are coaxial with the neighbouring cylinder and
    perpendicular to the cap. Under noise the band splits into a few planar
    strips and leaks into the cylinder and the cap. Faces that fit a cone
    about that axis, and that the cylinder or cap do not explain better, are
    gathered back into one conical region.
    """
    if not any(isinstance(r.surface, Cylinder) for r in regs):
        return regs
    label = -np.ones(len(m.faces), int)
    for i, r in enumerate(regs):
        if len(r.faces):
            label[r.faces] = i
    raw_n = m.face_normals
    sm_n = sm.face_normals
    area = m.area_faces
    total = float(area.sum()) or 1.0
    claimed = np.zeros(len(m.faces), bool)
    found = []
    cyl_ids = [i for i, r in enumerate(regs) if isinstance(r.surface, Cylinder) and len(r.faces)]
    for ci in cyl_ids:
        cyl = regs[ci].surface
        axis0 = cyl.axis / max(np.linalg.norm(cyl.axis), 1e-12)
        neigh = set()
        for f in regs[ci].faces:
            for g in nb[f]:
                j = int(label[g])
                if j >= 0 and j != ci:
                    neigh.add(j)
        axis = axis0.copy()
        cap = None
        best_align = 0.0
        for j in neigh:
            if not isinstance(regs[j].surface, Plane) or regs[j].area < 0.01 * total:
                continue
            n = regs[j].surface.normal
            align = abs(float(n @ axis0))
            if align > best_align and align > 0.9:
                best_align = align
                cap = n
        # a short hole's axis wanders under noise; the cap plane normal does not
        if cap is not None and best_align < 0.999:
            axis = cap * (1.0 if float(cap @ axis0) >= 0 else -1.0)
            axis = axis / np.linalg.norm(axis)
        if _coaxial_cone_present(m, regs, neigh, axis, cyl, tol):
            continue
        # strips beside the cylinder are required; stray noisy wall faces are not a cone
        strips = []
        for j in neigh:
            r = regs[j]
            if not 0 < r.area <= 0.08 * total:
                continue
            if isinstance(r.surface, Cylinder):
                continue
            if r.surface is not None and not isinstance(r.surface, (Plane, Cone, Sphere)):
                continue
            dots = np.abs(raw_n[r.faces] @ axis)
            med = float(np.median(dots))
            # above ~0.85 the region is the cap (a leaked triangle or two pulls
            # the median down from 1). Real chamfer/countersink strips sit lower.
            if 0.30 <= med <= 0.82:
                strips.extend(int(f) for f in r.faces)
        if len(strips) < 8:
            continue
        seed = np.unique(np.asarray(strips, int))
        seed = seed[~claimed[seed]]
        # a strip often keeps going down the hole. Faces that still sit on the
        # cylinder AND look like a wall are not the cone; a chamfer's inner
        # edge sits on the cylinder too, but its normals stay cone-like.
        if len(seed):
            cd = cyl.distance(m.triangles_center[seed])
            wallish = (cd <= max(2.0 * tol, 0.30)) & (np.abs(raw_n[seed] @ axis) < 0.40)
            seed = seed[~wallish]
        if len(seed) < 8 or float(area[seed].sum()) < 0.0015 * total:
            continue
        dots = np.abs(raw_n[seed] @ axis)
        band = (dots > 0.25) & (dots < 0.95)
        if int(band.sum()) >= 8:
            med = float(np.median(dots[band]))
            inl = seed[np.abs(dots - med) < 0.2]
            if len(inl) >= 8:
                seed_fit = inl
            else:
                seed_fit = seed[band]
        else:
            seed_fit = seed
        if len(seed_fit) < 8:
            continue
        # a tilted cylinder fit puts cyl.point off the hole centre, and the
        # mean of the wall centroids shifts when a sector was labelled as strips.
        # A circle in the plane perpendicular to the axis does not.
        wall = regs[ci].faces
        if len(wall):
            near = cyl.distance(m.triangles_center[wall]) < max(3.0 * tol, 0.40)
            near &= np.abs(raw_n[wall] @ axis) < 0.45
            if int(near.sum()) >= 8:
                wall = wall[near]
        origin = _circle_center(m.triangles_center[wall], axis)
        if origin is None:
            origin = m.triangles_center[wall].mean(0)
        pts = m.vertices[np.unique(m.faces[seed_fit])]
        cens = m.triangles_center[seed_fit]
        cone = fit_cone_about_axis(origin, axis, cens, raw_n[seed_fit])
        if cone is None:
            cone = fit_cone_about_axis(origin, axis, pts, raw_n[seed_fit])
        if cone is None:
            continue
        cone = _lock_cone_axis(cone, axis, cens, raw_n[seed_fit])
        if cone is None:
            continue
        err = float(np.percentile(cone.distance(cens), 90))
        h = (cens - cone.apex) @ cone.axis
        rmax = float(cone.radius_at(np.max(h))) if np.max(h) > 0 else 0.0
        # strips are contaminated, so this gate only rejects a hopeless fit
        if err > max(14.0 * tol, 0.2 * max(rmax, 1.0)) or rmax > 0.5 * m.scale:
            continue
        chosen = _grow_cone_faces(m, nb, regs, label, ci, cyl, cone, seed_fit, claimed, tol, total, raw_n, sm_n)
        chosen = _absorb_cone_slivers(m, nb, regs, label, chosen, cone, tol, total)
        # growth can leak down the cylinder wall. Centroids stay near the seed
        # band; a vertex that reaches the far cap is a wall triangle.
        if len(chosen) and len(seed_fit):
            href = (m.triangles_center[seed_fit] - cone.apex) @ cone.axis
            lo, hi = np.percentile(href, [10, 90])
            pad = max(3.0 * tol, 0.35 * max(float(hi - lo), tol))
            hc = (m.triangles_center[chosen] - cone.apex) @ cone.axis
            chosen = chosen[(hc >= lo - pad) & (hc <= hi + pad)]
        if len(chosen) < 8 or float(area[chosen].sum()) < 0.002 * total:
            continue
        pts = m.vertices[np.unique(m.faces[chosen])]
        cone = fit_cone_about_axis(origin, axis, m.triangles_center[chosen], raw_n[chosen])
        if cone is None:
            cone = fit_cone_about_axis(origin, axis, pts, raw_n[chosen])
        if cone is None:
            continue
        cone = _lock_cone_axis(cone, axis, pts, raw_n[chosen])
        if cone is None:
            continue
        # boundary vertices are shared with the cap and the cylinder, so the
        # vertex residual sits above the noise; centroids track the band
        err_v = float(np.percentile(cone.distance(pts), 90))
        err_c = float(np.percentile(cone.distance(m.triangles_center[chosen]), 90))
        h = (pts - cone.apex) @ cone.axis
        if float(np.percentile(h, 5)) <= 0:
            continue
        rmax = float(cone.radius_at(float(np.max(h))))
        # a torus fillet between a boss and a plate is a short band that
        # happens to sit near a cone. A real chamfer runs along the axis.
        if float(np.max(h) - np.min(h)) < max(8.0 * tol, 0.05 * rmax):
            continue
        if (err_v > max(5.0 * tol, 0.04 * max(rmax, 1e-6))
                or err_c > max(3.5 * tol, 0.025 * max(rmax, 1e-6))
                or rmax > 0.5 * m.scale):
            continue
        if abs(float(cone.axis @ axis)) < 0.995:
            continue
        cens = m.triangles_center[chosen]
        if _angular_gap(cone.axis, cone.apex, cens) > np.radians(75):
            continue
        nagree = max(float(np.mean(np.abs(np.sum(n * cone.normal(cens), axis=1))))
                     for n in (raw_n[chosen], sm_n[chosen]))
        if nagree < 0.72:
            continue
        cyl_try = fit_cylinder(cens, sm_n[chosen])
        if cyl_try is not None and np.percentile(cyl_try.distance(pts), 90) < 0.75 * err_c:
            continue
        claimed[chosen] = True
        found.append((chosen, cone))
    if not found:
        return regs
    out = []
    for r in regs:
        if not len(r.faces):
            continue
        keep = r.faces[~claimed[r.faces]]
        if len(keep) == 0:
            continue
        if len(keep) == len(r.faces):
            out.append(r)
            continue
        surf = r.surface
        pts = m.vertices[np.unique(m.faces[keep])]
        if isinstance(surf, Cylinder) and len(keep) >= 8:
            surf = refine_cylinder(surf, pts)
        elif isinstance(surf, Plane) and len(keep) >= 3:
            surf = _refit(m.triangles, area, keep, surf)
        elif isinstance(surf, Cone) and len(keep) >= 8:
            surf = refine_cone(surf, pts)
        out.append(Region(keep, surf, float(area[keep].sum())))
    for faces, cone in found:
        out.append(Region(faces, cone, float(area[faces].sum())))
    out = _merge_cones(m, [r for r in out if len(r.faces)], tol)
    out = _merge_tiny_into_cones(m, nb, out, total, tol)
    out = _peel_cone_wall(m, nb, out, tol)
    out = _return_wall_to_cylinders(m, nb, out, total, tol)
    out = _absorb_coplanar_slivers(m, out, tol)
    return _realign_cones_to_cylinders(m, nb, out, tol)


def _merge_tiny_into_cones(m, nb, regs, total, tol, frac=0.02):
    """Pull leftover seam faces back onto the one cone they touch.

    Cutting the band out of a strip leaves corners between the cone and the
    cylinder. Those faces are taken one at a time, and only when they lie on
    the cone within an axial pad of the band. The rest of the strip is the
    wall and is left for the cylinder.
    """
    regs = [r for r in regs if len(r.faces)]
    area = m.area_faces
    for _ in range(6):
        label = -np.ones(len(m.faces), int)
        for i, r in enumerate(regs):
            if len(r.faces):
                label[r.faces] = i
        cones = [i for i, r in enumerate(regs) if isinstance(r.surface, Cone) and len(r.faces)]
        if not cones:
            break
        spans = {}
        for i in cones:
            href = (m.triangles_center[regs[i].faces] - regs[i].surface.apex) @ regs[i].surface.axis
            spans[i] = (float(np.percentile(href, 5)), float(np.percentile(href, 95)))
        small = set()
        for i, r in enumerate(regs):
            if i in spans or not len(r.faces) or r.area > frac * total:
                continue
            if r.surface is not None and not isinstance(r.surface, (Plane, Cone)):
                continue
            small.update(int(f) for f in r.faces)
        claim = {i: [] for i in cones}
        for f in small:
            touch = {int(label[g]) for g in nb[f] if int(label[g]) in spans}
            if len(touch) != 1:
                continue
            j = next(iter(touch))
            cone = regs[j].surface
            if abs(float(m.face_normals[f] @ cone.axis)) > 0.82:
                continue
            hc = float((m.triangles_center[f] - cone.apex) @ cone.axis)
            lo, hi = spans[j]
            pad = max(4.0 * tol, 1.20)
            if hc < lo - pad or hc > hi + pad:
                continue
            if float(cone.distance(m.triangles_center[f][None])[0]) > max(6.0 * tol, 0.75):
                continue
            claim[j].append(f)
        if not any(claim.values()):
            break
        taken = {f for fs in claim.values() for f in fs}
        new = []
        for i, r in enumerate(regs):
            if i in claim and claim[i]:
                faces = np.concatenate([r.faces, np.asarray(claim[i], int)])
                new.append(Region(faces, r.surface, float(area[faces].sum())))
                continue
            if not len(r.faces):
                continue
            keep = np.asarray([int(f) for f in r.faces if int(f) not in taken], int)
            if len(keep) == 0:
                continue
            if len(keep) == len(r.faces):
                new.append(r)
            else:
                new.append(Region(keep, r.surface, float(area[keep].sum())))
        regs = new
    return [r for r in regs if len(r.faces)]


def _return_wall_to_cylinders(m, nb, regs, total, tol, frac=0.02):
    """Give a strip's leftover wall faces back to the cylinder they touch.

    A narrow cone band and the hole below it arrive as one planar strip. After
    the cone is cut out, the tail still bridges the cylinder and the far cap,
    which leaves the cylinder boundary non-manifold.
    """
    regs = [r for r in regs if len(r.faces)]
    area = m.area_faces
    label = -np.ones(len(m.faces), int)
    for i, r in enumerate(regs):
        if len(r.faces):
            label[r.faces] = i
    claim = {}
    for i, r in enumerate(regs):
        if not isinstance(r.surface, Cylinder) or not len(r.faces):
            continue
        cyl = r.surface
        axis = cyl.axis / max(float(np.linalg.norm(cyl.axis)), 1e-12)
        got = []
        seen = set()
        for f in r.faces:
            for g in nb[f]:
                j = int(label[g])
                if j < 0 or j == i or j in seen:
                    continue
                o = regs[j]
                if not len(o.faces) or o.area > frac * total:
                    continue
                if o.surface is not None and not isinstance(o.surface, (Plane, Cone)):
                    continue
                seen.add(j)
                cd = cyl.distance(m.triangles_center[o.faces])
                dots = np.abs(m.face_normals[o.faces] @ axis)
                take = (cd <= max(3.0 * tol, 0.50)) & (dots < 0.45)
                got.extend(int(f) for f in o.faces[take])
        if got:
            claim[i] = got
    if not claim:
        return regs
    taken = {f for fs in claim.values() for f in fs}
    new = []
    for i, r in enumerate(regs):
        if i in claim:
            faces = np.unique(np.concatenate([r.faces, np.asarray(claim[i], int)]))
            pts = m.vertices[np.unique(m.faces[faces])]
            surf = refine_cylinder(r.surface, pts) if len(faces) >= 8 else r.surface
            new.append(Region(faces, surf, float(area[faces].sum())))
            continue
        keep = np.asarray([int(f) for f in r.faces if int(f) not in taken], int)
        if len(keep) == 0:
            continue
        if len(keep) == len(r.faces):
            new.append(r)
        else:
            new.append(Region(keep, r.surface, float(area[keep].sum())))
    return [r for r in new if len(r.faces)]


def _peel_cone_wall(m, nb, regs, tol):
    """Move cylinder-wall faces that growth pulled into a cone back out.

    The band is the cone faces whose normals match the half-angle. Faces
    outside that axial span that still sit on the neighbouring cylinder are
    the hole wall; leaving them in the cone pinches the cylinder boundary.
    """
    regs = [r for r in regs if len(r.faces)]
    label = -np.ones(len(m.faces), int)
    for i, r in enumerate(regs):
        if len(r.faces):
            label[r.faces] = i
    area = m.area_faces
    out = list(regs)
    for i, r in enumerate(regs):
        if not isinstance(r.surface, Cone) or len(r.faces) < 8:
            continue
        cyls = set()
        for f in r.faces:
            for g in nb[f]:
                j = int(label[g])
                if j >= 0 and isinstance(regs[j].surface, Cylinder):
                    cyls.add(j)
        if len(cyls) != 1:
            continue
        cj = next(iter(cyls))
        # a manifold cylinder already has its two loops; peeling faces out of
        # the cone would open a hole in a solid that already closes
        from .brep import _loops
        if _loops(m, label, cj) is not None:
            continue
        cyl = regs[cj].surface
        cone = r.surface
        dots = np.abs(m.face_normals[r.faces] @ cone.axis)
        band = r.faces[(dots > 0.40) & (dots < 0.88)]
        if len(band) < 8:
            continue
        href = (m.triangles_center[band] - cone.apex) @ cone.axis
        lo, hi = np.percentile(href, [10, 90])
        pad = max(2.5 * tol, 0.80)
        hc = (m.triangles_center[r.faces] - cone.apex) @ cone.axis
        cd = cyl.distance(m.triangles_center[r.faces])
        outside = (hc < lo - pad) | (hc > hi + pad)
        wall = outside & (cd <= max(3.0 * tol, 0.45)) & (dots < 0.50)
        if int(wall.sum()) < 1 or int((~wall).sum()) < 8:
            continue
        keep = r.faces[~wall]
        moved = r.faces[wall]
        out[i] = Region(keep, cone, float(area[keep].sum()))
        faces = np.concatenate([out[cj].faces, moved])
        out[cj] = Region(faces, cyl, float(area[faces].sum()))
    return [r for r in out if len(r.faces)]


def _absorb_coplanar_slivers(m, regs, tol, frac=0.008):
    """Fold a tiny plane into the larger plane its faces actually lie on.

    A handful of cap triangles left beside a cone get a nonsense fitted
    normal, so the ordinary plane merge misses them, and they split the
    cone's loop. Membership is decided from the face normals and the
    distance to the neighbour, not from that fit.
    """
    regs = [r for r in regs if len(r.faces)]
    area = m.area_faces
    total = float(area.sum()) or 1.0
    changed = True
    while changed:
        changed = False
        for i, r in enumerate(regs):
            if not isinstance(r.surface, Plane) or not len(r.faces) or r.area > frac * total:
                continue
            med = np.median(m.face_normals[r.faces], axis=0)
            nrm = float(np.linalg.norm(med))
            med = med / nrm if nrm > 1e-9 else med
            cens = m.triangles_center[r.faces]
            host = None
            host_dist = None
            for j, o in enumerate(regs):
                if j == i or not isinstance(o.surface, Plane) or o.area < max(r.area * 3, 1e-6):
                    continue
                dist = float(np.percentile(o.surface.distance(cens), 90))
                if dist > max(3.0 * tol, 0.15):
                    continue
                # noisy triangles on the cap have a scrambled fitted normal but
                # still lie on it; a real cone strip does not
                aligned = nrm > 1e-9 and float(med @ o.surface.normal) > 0.85
                if not aligned and dist > max(tol, 0.25):
                    continue
                if host is None or dist < host_dist:
                    host, host_dist = j, dist
            if host is None:
                continue
            faces = np.concatenate([regs[host].faces, r.faces])
            regs[host] = Region(faces, regs[host].surface, float(area[faces].sum()))
            regs[i] = Region(np.array([], int), r.surface, 0.0)
            changed = True
            break
        regs = [r for r in regs if len(r.faces)]
    return regs


def _circle_center(pts, axis):
    """Center of a circle in the plane perpendicular to ``axis``.

    The returned point lies on the axis line (not necessarily near ``pts``).
    """
    pts = np.asarray(pts, float)
    axis = np.asarray(axis, float)
    axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
    if len(pts) < 6:
        return None
    u = np.cross(axis, [1.0, 0.0, 0.0])
    if np.linalg.norm(u) < 0.1:
        u = np.cross(axis, [0.0, 1.0, 0.0])
    u = u / np.linalg.norm(u)
    v = np.cross(axis, u)
    x, y = pts @ u, pts @ v
    A = np.c_[2 * x, 2 * y, np.ones(len(pts))]
    sol, *_ = np.linalg.lstsq(A, x * x + y * y, rcond=None)
    cx, cy, k = sol
    if not np.isfinite(k) or k + cx * cx + cy * cy <= 0:
        return None
    return cx * u + cy * v


def _realign_cones_to_cylinders(m, nb, regs, tol):
    """Put a reclaimed cone and its cylinder on one axis.

    The exact seam is a circle only when the two axes coincide and the cone
    meets the cap plane squarely. A short hole's own axis wanders under noise;
    the cap normal does not, so both surfaces are locked to it when that still
    fits. Otherwise the cone follows the cylinder.
    """
    label = -np.ones(len(m.faces), int)
    for i, r in enumerate(regs):
        if len(r.faces):
            label[r.faces] = i
    total = float(m.area_faces.sum()) or 1.0
    out = list(regs)
    for i, r in enumerate(regs):
        if not isinstance(r.surface, Cone) or not len(r.faces):
            continue
        cyls = set()
        planes = set()
        for f in r.faces:
            for g in nb[f]:
                j = int(label[g])
                if j < 0:
                    continue
                if isinstance(regs[j].surface, Cylinder):
                    cyls.add(j)
                elif isinstance(regs[j].surface, Plane):
                    planes.add(j)
        if len(cyls) != 1:
            continue
        cj = next(iter(cyls))
        cyl = regs[cj].surface
        for f in regs[cj].faces:
            for g in nb[f]:
                j = int(label[g])
                if j >= 0 and isinstance(regs[j].surface, Plane):
                    planes.add(j)
        axis0 = cyl.axis / max(np.linalg.norm(cyl.axis), 1e-12)
        if float(r.surface.axis @ axis0) < 0:
            axis0 = -axis0
        cap = None
        best = 0.0
        for j in planes:
            if regs[j].area < 0.01 * total:
                continue
            n = regs[j].surface.normal
            align = abs(float(n @ axis0))
            if align > best and align > 0.95:
                best = align
                cap = n
        axis = axis0
        if cap is not None:
            axis = cap * (1.0 if float(cap @ axis0) >= 0 else -1.0)
            axis = axis / np.linalg.norm(axis)
        wall = regs[cj].faces
        origin = _circle_center(m.triangles_center[wall], axis)
        if origin is None:
            origin = cyl.point
        pts = m.vertices[np.unique(m.faces[r.faces])]
        cpts = m.vertices[np.unique(m.faces[wall])]
        locked = fit_cone_about_axis(origin, axis, pts, m.face_normals[r.faces])
        if locked is None or abs(float(locked.axis @ axis)) < 0.995:
            locked = None
        rad = None
        if len(cpts):
            radial = cpts - origin
            radial = radial - np.outer(radial @ axis, axis)
            rad = float(np.median(np.linalg.norm(radial, axis=1)))
        old_c = float(np.percentile(r.surface.distance(pts), 90))
        old_y = float(np.percentile(cyl.distance(cpts), 90)) if len(cpts) else 0.0
        use_cap = (locked is not None and cap is not None and rad is not None and rad > 0
                   and float(np.percentile(locked.distance(pts), 90)) <= max(old_c * 1.5, old_c + 0.05))
        if use_cap:
            trial = Cylinder(axis, origin, rad)
            new_y = float(np.percentile(trial.distance(cpts), 90))
            if new_y <= max(4.0 * tol, 0.12 * rad, old_y + 0.05):
                out[i] = Region(r.faces, locked, r.area)
                out[cj] = Region(regs[cj].faces, trial, regs[cj].area)
                continue
        # the cylinder axis was already good enough; only the cone has to follow it
        axis = axis0
        origin = cyl.point
        locked = fit_cone_about_axis(origin, axis, pts, m.face_normals[r.faces])
        if locked is None or abs(float(locked.axis @ axis)) < 0.995:
            continue
        new_c = float(np.percentile(locked.distance(pts), 90))
        if new_c <= max(old_c * 1.5, old_c + 0.05):
            out[i] = Region(r.faces, locked, r.area)
    return out


def _coaxial_cone_present(m, regs, neigh, axis, cyl, tol):
    """True when this cylinder already meets a cone good enough to keep."""
    for j in neigh:
        c = regs[j].surface
        if not isinstance(c, Cone) or abs(float(c.axis @ axis)) < 0.995:
            continue
        pts = m.vertices[np.unique(m.faces[regs[j].faces])]
        if len(pts) < 6:
            continue
        h = (pts - c.apex) @ c.axis
        if float(np.max(h)) <= 0:
            continue
        rmax = float(c.radius_at(float(np.max(h))))
        err = float(np.percentile(c.distance(pts), 90))
        if err <= max(4.0 * tol, 0.02 * max(rmax, cyl.radius)):
            return True
    return False


def _lock_cone_axis(cone, axis, pts, normals):
    """Keep the cone coaxial. A free refine may tilt a narrow band off-axis
    and the exact frustum builder then rejects the face."""
    axis = np.asarray(axis, float)
    axis = axis / max(np.linalg.norm(axis), 1e-12)
    if float(cone.axis @ axis) < 0:
        axis = -axis
    if abs(float(cone.axis @ axis)) >= 0.9995:
        return cone
    locked = fit_cone_about_axis(cone.apex, axis, pts, normals)
    if locked is None:
        return None
    e_free = float(np.percentile(cone.distance(pts), 90))
    e_lock = float(np.percentile(locked.distance(pts), 90))
    if e_lock > max(e_free * 1.35, e_free + 1e-6):
        return None
    return locked


def _absorb_cone_slivers(m, nb, regs, label, chosen, cone, tol, total, frac=0.015):
    """Close gaps in a narrow band without swallowing the cap.

    Growth leaves corners of a strip behind. A corner that still lies near the
    cone is part of the band; a face that lies on a large plane is the cap and
    must stay there. A face walled in on every side is a one-triangle hole.
    """
    if len(chosen) == 0:
        return chosen
    chosen_set = set(int(f) for f in chosen)
    limit = max(6.0 * tol, 0.75)

    def on_cap(f):
        tri = m.vertices[m.faces[f]]
        n = m.face_normals[f]
        for r in regs:
            if not isinstance(r.surface, Plane) or r.area <= 0.02 * total:
                continue
            if (float(r.surface.distance(tri).max()) < max(2.5 * tol, 0.25)
                    and abs(float(n @ r.surface.normal)) > 0.85):
                return True
        return False

    changed = True
    while changed:
        changed = False
        neigh = {}
        for f in chosen_set:
            for g in nb[f]:
                if g in chosen_set:
                    continue
                j = int(label[g])
                if j >= 0:
                    neigh.setdefault(j, set()).add(g)
        extra = []
        for j, faces in neigh.items():
            r = regs[j]
            small = 0 < r.area <= frac * total and (r.surface is None or isinstance(r.surface, (Plane, Cone)))
            for f in faces:
                walled = sum(1 for g in nb[f] if g in chosen_set) >= 3
                if walled:
                    # a one-triangle hole; leaving it splits the cap loop
                    extra.append(f)
                    continue
                if not small or on_cap(f):
                    continue
                tri = m.vertices[m.faces[f]]
                if float(cone.distance(tri).max()) <= limit:
                    extra.append(f)
        if extra:
            chosen_set.update(extra)
            changed = True
    return np.asarray(sorted(chosen_set), int)


def _grow_cone_faces(m, nb, regs, label, ci, cyl, cone, seed, claimed, tol, total, raw_n, sm_n):
    """Faces of the conical band: normal agrees, vertices lie on the cone,
    and neither the cylinder wall nor a large cap explains them better."""
    sin_a = abs(float(np.sin(cone.half_angle)))
    r_ref = max(float(cyl.radius), 1e-6)
    tol_d = max(4.0 * tol, 0.03 * r_ref)
    chosen = []
    chosen_set = set()
    q = deque(int(f) for f in seed)
    seen = set(q)

    def ok(f, dist_limit, norm_limit):
        if claimed[f]:
            return False
        dnorm = min(abs(abs(float(raw_n[f] @ cone.axis)) - sin_a),
                    abs(abs(float(sm_n[f] @ cone.axis)) - sin_a))
        if dnorm > norm_limit:
            return False
        tri = m.vertices[m.faces[f]]
        if float(cone.distance(tri).max()) > dist_limit:
            return False
        j = int(label[f])
        if j >= 0 and isinstance(regs[j].surface, Plane):
            on_plane = float(regs[j].surface.distance(tri).max()) < max(3.0 * tol, 0.40)
            # a cap is perpendicular to the axis whatever its area; the side
            # faces of the solid are the large planes
            cap_like = abs(float(regs[j].surface.normal @ cone.axis)) > 0.90
            large = regs[j].area > 0.05 * total and abs(float(raw_n[f] @ regs[j].surface.normal)) > 0.9
            if on_plane and (cap_like or large):
                return False
        if j == ci or (j >= 0 and isinstance(regs[j].surface, Cylinder)):
            cd = float(cyl.distance(tri).max())
            if cd + max(tol, 0.05) < float(cone.distance(tri).max()):
                return False
            if cd < max(2.5 * tol, 0.3) and abs(float(raw_n[f] @ cone.axis)) < sin_a * 0.55:
                return False
        return True

    while q:
        f = q.popleft()
        if not ok(f, tol_d, 0.30):
            continue
        chosen.append(f)
        chosen_set.add(f)
        for g in nb[f]:
            if g not in seen:
                seen.add(g)
                q.append(g)
    # pinholes: a face pinched between cone faces, slightly noisier than the gate
    for _ in range(3):
        extra = []
        fringe = set()
        for f in chosen:
            for g in nb[f]:
                if g not in chosen_set and not claimed[g]:
                    fringe.add(g)
        for g in fringe:
            n_touch = sum(1 for h in nb[g] if h in chosen_set)
            if n_touch >= 2 and ok(g, tol_d * 1.35, 0.42):
                extra.append(g)
        if not extra:
            break
        for g in extra:
            chosen.append(g)
            chosen_set.add(g)
    return np.asarray(chosen, int)


def _minor_extent(m, r):
    # Two centroids have no width. A CAD quad is kept by the caller, which
    # skips this test on a clean tessellation; running it here on every noisy
    # sliver (a vertex SVD, and a mesh-cache hash) dominated segmentation.
    pts = m.triangles_center[r.faces]
    if len(pts) < 3:
        return 0.0
    n = r.surface.normal
    u = np.cross(n, [1.0, 0, 0])
    if np.linalg.norm(u) < 0.1:
        u = np.cross(n, [0, 1.0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    q = np.c_[pts @ u, pts @ v]
    q -= q.mean(0)
    s = np.linalg.svd(q, compute_uv=False)
    return float(4 * s[-1] / np.sqrt(len(q)))  # ~ full width for uniform strip


def _merge_planes(m, regs, tol, ang_deg=3.0, dist=None, adjacent_only=False):
    """Merge plane regions lying on the same plane (split by noise/edges).

    ``adjacent_only`` keeps two coplanar CAD faces that do not share an edge
    as two regions. Merging them makes one boundary vertex carry two loops,
    and the exact builder rejects that as non-manifold. Faces split by a
    noise edge do share that edge, so they still merge.
    """
    planes = [r for r in regs if isinstance(r.surface, Plane) and len(r.faces)]
    rest = [r for r in regs if not isinstance(r.surface, Plane) or not len(r.faces)]
    planes.sort(key=lambda r: -r.area)
    cos_t = np.cos(np.radians(ang_deg))
    limit = 3 * tol if dist is None else dist
    neigh = None
    if adjacent_only and planes:
        label = -np.ones(len(m.faces), int)
        for i, r in enumerate(planes):
            label[r.faces] = i
        neigh = [set() for _ in planes]
        if len(m.face_adjacency):
            a = label[m.face_adjacency[:, 0]]
            b = label[m.face_adjacency[:, 1]]
            mask = (a >= 0) & (b >= 0) & (a != b)
            for i, j in zip(a[mask].tolist(), b[mask].tolist()):
                neigh[i].add(j)
                neigh[j].add(i)
    groups = []
    for ri, r in enumerate(planes):
        for g, nbrs in groups:
            if neigh is not None and ri not in nbrs:
                continue
            p = g[0].surface
            pts = m.triangles_center[r.faces]
            if len(pts) and r.surface.normal @ p.normal > cos_t and np.percentile(p.distance(pts), 90) < limit:
                g.append(r)
                if nbrs is not None:
                    nbrs.add(ri)
                    nbrs |= neigh[ri]
                break
        else:
            groups.append(([r], None if neigh is None else set(neigh[ri])))
    out = []
    for g, _nbrs in groups:
        faces = np.concatenate([r.faces for r in g])
        surf = g[0].surface if len(g) == 1 else _refit(m.triangles, m.area_faces, faces, g[0].surface)
        out.append(Region(faces, surf, float(m.area_faces[faces].sum())))
    return out + rest


def _merge_spheres(m, regs, tol):
    sph = [r for r in regs if isinstance(r.surface, Sphere)]
    rest = [r for r in regs if not isinstance(r.surface, Sphere)]
    sph.sort(key=lambda r: -r.area)
    groups = []
    for r in sph:
        for g in groups:
            s = g[0].surface
            same = (abs(r.surface.radius - s.radius) < 0.15 * s.radius
                    and np.linalg.norm(r.surface.center - s.center) < 0.15 * s.radius)
            if same or np.percentile(s.distance(m.triangles_center[r.faces]), 90) < 3 * tol:
                g.append(r)
                break
        else:
            groups.append([r])
    out = []
    for g in groups:
        faces = np.concatenate([r.faces for r in g])
        surf = refine_sphere(g[0].surface, m.vertices[np.unique(m.faces[faces])])
        out.append(Region(faces, surf, float(m.area_faces[faces].sum())))
    return rest + out


def _direction_count(normals, decimals=2) -> int:
    """How many distinct normal directions a patch has, at about a degree."""
    n = np.asarray(normals, float)
    ln = np.linalg.norm(n, axis=1)
    ok = ln > 1e-12
    if not np.any(ok):
        return 0
    n = n[ok] / ln[ok, None]
    return int(np.unique(np.round(n, decimals), axis=0).shape[0])


def _accept_sphere(m, sm, faces, tol, analytic=False) -> Sphere | None:
    """Fit a sphere to faces and accept it only when it beats a plane or cylinder."""
    if len(faces) < 8 or m.area_faces[faces].sum() < 0.002 * m.area:
        return None
    cen = m.triangles_center[faces]
    nrm = sm.face_normals[faces]
    # The corners of a rectangular step (or the side walls of a plate) lie on
    # a circumsphere, and every face normal points away from that centre, so
    # the fit and the normal test both pass. A real spherical patch turns
    # from facet to facet; a handful of planar directions does not. Noisy
    # patches are left to the residual tests — rounding their normals into
    # a few bins drops a real cap.
    if analytic and _direction_count(nrm) < 8:
        return None
    sph = fit_sphere(cen, nrm)
    if sph is None:
        return None
    pts = m.vertices[np.unique(m.faces[faces])]
    sph = refine_sphere(sph, pts)
    if not np.isfinite(sph.radius) or sph.radius <= 0:
        return None
    ext = float(np.linalg.norm(pts - pts.mean(0), axis=1).max())
    if ext < 1e-9 or sph.radius > max(8.0 * ext, 2.0 * m.scale):
        return None
    rho = min(ext, sph.radius * 0.999)
    sag = sph.radius - float(np.sqrt(max(sph.radius ** 2 - rho ** 2, 0.0)))
    if sag < max(3.0 * tol, 0.015 * sph.radius):
        return None
    err = float(np.percentile(sph.distance(pts), 95))
    if err > max(5.0 * tol, 0.04 * sph.radius):
        return None
    radial = cen - sph.center
    radial /= np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-12)
    if float(np.mean(np.abs(np.sum(nrm * radial, axis=1)))) < 0.8:
        return None
    cyl = fit_cylinder(cen, nrm)
    if cyl is not None and 0 < cyl.radius < 0.5 * m.scale:
        cerr = float(np.percentile(cyl.distance(pts), 95))
        if cerr < max(4.0 * tol, 0.02 * cyl.radius) and cerr < err * 0.75:
            return None
    return sph


def _promote_spheres(m, sm, regs, tol, frac=0.05, accept=None, analytic=False):
    """Merge a connected cluster of small regions when they lie on one sphere.

    Clean caps arrive as a single unfitted component (handled in
    _cylinder_regions). Noisy / faceted caps are split into small planes
    (and sometimes a spurious cylinder); those clusters are promoted here.
    """
    lab = -np.ones(len(m.faces), int)
    for i, r in enumerate(regs):
        if len(r.faces):
            lab[r.faces] = i
    # fillet cylinders are small but they are not pieces of a sphere
    nb = _neighbors(m)
    small = {i for i, r in enumerate(regs) if 0 < r.area < frac * m.area
             and not _fillet_protected(m, nb, regs, i, tol)}
    if len(small) < 1:
        return regs
    pairs = set()
    for a, b in lab[m.face_adjacency]:
        a, b = int(a), int(b)
        if a != b and a in small and b in small:
            pairs.add((min(a, b), max(a, b)))
    g = nx.Graph()
    g.add_nodes_from(small)
    g.add_edges_from(pairs)
    drop = set()
    extra = []
    for comp in nx.connected_components(g):
        comp = set(comp)
        kinds = [regs[i].surface for i in comp]
        if len(comp) < 2 and not (len(comp) == 1 and kinds[0] is None):
            continue
        if len(comp) == 1 and isinstance(kinds[0], (Sphere, Cone)):
            continue
        faces = np.concatenate([regs[i].faces for i in comp])
        sph = (accept or _accept_sphere)(m, sm, faces, tol, analytic=analytic)
        if sph is None:
            continue
        drop |= comp
        extra.append(Region(faces, sph, float(m.area_faces[faces].sum())))
    if not drop:
        return regs
    return [r for i, r in enumerate(regs) if i not in drop] + extra


def _merge_cylinders(m, regs, tol, adjacent_only=False):
    cyl = [r for r in regs if isinstance(r.surface, Cylinder) and len(r.faces)]
    rest = [r for r in regs if not isinstance(r.surface, Cylinder) or not len(r.faces)]
    cyl.sort(key=lambda r: -r.area)
    neigh = None
    if adjacent_only and cyl:
        label = -np.ones(len(m.faces), int)
        for i, r in enumerate(cyl):
            label[r.faces] = i
        neigh = [set() for _ in cyl]
        if len(m.face_adjacency):
            a = label[m.face_adjacency[:, 0]]
            b = label[m.face_adjacency[:, 1]]
            mask = (a >= 0) & (b >= 0) & (a != b)
            for i, j in zip(a[mask].tolist(), b[mask].tolist()):
                neigh[i].add(j)
                neigh[j].add(i)
    groups = []
    for ri, r in enumerate(cyl):
        for g, nbrs in groups:
            if neigh is not None and ri not in nbrs:
                continue
            c = g[0].surface
            same_axis = (abs(r.surface.axis @ c.axis) > 0.98
                         and abs(r.surface.radius - c.radius) < 0.15 * c.radius
                         and np.linalg.norm(np.cross(r.surface.point - c.point, c.axis)) < 0.15 * c.radius)
            if same_axis or np.percentile(c.distance(m.triangles_center[r.faces]), 90) < 3 * tol:
                g.append(r)
                if nbrs is not None:
                    nbrs.add(ri)
                    nbrs |= neigh[ri]
                break
        else:
            groups.append(([r], None if neigh is None else set(neigh[ri])))
    out = []
    for g, _nbrs in groups:
        faces = np.concatenate([r.faces for r in g])
        surf = refine_cylinder(g[0].surface, m.vertices[np.unique(m.faces[faces])])
        out.append(Region(faces, surf, float(m.area_faces[faces].sum())))
    return rest + out


def _dissolve_small(m, nb, regs, tol, frac=0.05, match_normals=False):
    """Small fitted regions that neighbours explain anyway get absorbed."""
    for i in np.argsort([r.area for r in regs]):
        r = regs[i]
        if r.surface is None or r.area >= frac * m.area or not len(r.faces):
            continue
        # a real fillet is a small partial cylinder; its triangles sit within a
        # few tolerances of the tangent planes, and the force-absorb pass would
        # otherwise delete the whole strip
        if _fillet_protected(m, nb, regs, i, tol):
            continue
        # a narrow wall between two fillets is within a few tolerances of both
        # cylinders, and absorbing it would make those cylinders share an edge
        if _tangent_fillet_wall(m, nb, regs, i, tol):
            continue
        trial = list(regs)
        trial[i] = Region(r.faces, None, r.area)
        trial = _absorb(m, nb, trial, tol, match_normals=match_normals)
        if 0 < len(trial[i].faces) < 0.15 * len(r.faces) or r.area < 0.002 * m.area:
            trial = _absorb(m, nb, trial, tol, max_d=np.inf, match_normals=match_normals)
        if len(trial[i].faces) == 0:
            regs = trial
    return regs


def _matches_surface(surface, normal, point) -> bool:
    """False when a face sits on a surface but does not belong to it.

    Every vertex of a coarse polygonal cap lies on the cylinder circle, so the
    distance test absorbs the cap into the wall and the wall no longer has a
    boundary. The cap normal is the axis; a wall normal is not.
    """
    n = np.asarray(normal, float)
    ln = float(np.linalg.norm(n))
    if ln < 1e-12 or surface is None:
        return False
    n = n / ln
    if isinstance(surface, Plane):
        pn = np.asarray(surface.normal, float)
        pn = pn / max(float(np.linalg.norm(pn)), 1e-12)
        return abs(float(n @ pn)) > 0.5
    if isinstance(surface, Cylinder):
        axis = np.asarray(surface.axis, float)
        axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
        return abs(float(n @ axis)) < 0.45
    if isinstance(surface, Sphere):
        radial = np.asarray(point, float) - np.asarray(surface.center, float)
        ln = float(np.linalg.norm(radial))
        if ln < 1e-12:
            return False
        return abs(float(n @ (radial / ln))) > 0.5
    if isinstance(surface, Cone):
        sn = np.asarray(surface.normal(np.asarray(point, float)[None])[0], float)
        ln = float(np.linalg.norm(sn))
        if ln < 1e-12:
            return False
        return abs(float(n @ (sn / ln))) > 0.5
    return True


def _absorb(m, nb, regs, tol, rounds=50, force_frac=0.0, max_d=None, match_normals=False):
    """Give faceted faces to an adjacent fitted region when they fit it."""
    label = -np.ones(len(m.faces), int)
    for i, r in enumerate(regs):
        label[r.faces] = i
    fitted = np.array([r.surface is not None for r in regs])
    tri = m.triangles
    if force_frac > 0:
        # only force-absorb faceted connected bits that are tiny
        small = np.zeros(len(m.faces), bool)
        for comp in trimesh.graph.connected_components(
                m.face_adjacency[(~fitted[label[m.face_adjacency]]).all(1)], nodes=np.where(~fitted[label])[0]):
            if m.area_faces[comp].sum() < force_frac * m.area:
                small[comp] = True
    else:
        small = None
    for _ in range(rounds):
        changed = False
        cand = np.where(~fitted[label])[0]
        if small is not None:
            cand = cand[small[cand]]
        for f in cand:
            best, bd = None, np.inf
            for g in nb[f]:
                j = label[g]
                if not fitted[j]:
                    continue
                if match_normals and not _matches_surface(
                        regs[j].surface, m.face_normals[f], m.triangles_center[f]):
                    continue
                d = regs[j].surface.distance(tri[f]).max()
                if d < bd:
                    best, bd = j, d
            if best is not None and (bd < (5 * tol if max_d is None else max_d) or force_frac > 0):
                label[f] = best
                changed = True
        if not changed:
            break
    return [Region(np.where(label == i)[0], r.surface, float(m.area_faces[label == i].sum()))
            for i, r in enumerate(regs)]


def _refit(tri, area, members, plane):
    pts = tri[members].reshape(-1, 3)
    p = fit_plane(pts, np.repeat(area[members], 3))
    if p.normal @ plane.normal < 0:
        p = Plane(-p.normal, -p.d)
    return p


def _better_fit(new_err, old_err, tol, factor):
    """True when ``new_err`` beats ``old_err`` by more than roundoff.

    Two equal circles lie on a cylinder and on a sphere, and a coarse
    tessellation of a short hole is within 1e-5 mm of both. A ratio of those
    residuals picks the sphere. Require an absolute gap as well.
    """
    new_err, old_err = float(new_err), float(old_err)
    return new_err < factor * old_err and old_err - new_err > max(0.25 * tol, 1e-4)


def _plane_if_flatter(m, region, tol):
    """Use a plane when a flat cap was accepted as a very large cylinder.

    The cylinder residual gate is ``max(4*tol, 0.02*radius)``. On a flat ring
    that grows with the radius, so a shallow cylinder of tens of millimetres
    passes and the cap is no longer a plane. A real hole is about as wide as
    its own diameter, and it does not sit on a plane.
    """
    if not isinstance(region.surface, Cylinder) or not len(region.faces):
        return region
    pts = m.vertices[np.unique(m.faces[region.faces])]
    if len(pts) < 3:
        return region
    extent = float(np.linalg.norm(pts.max(0) - pts.min(0)))
    if region.surface.radius <= max(extent, 1.0):
        return region
    pl = fit_plane(m.triangles[region.faces].reshape(-1, 3))
    if float(np.percentile(pl.distance(pts), 90)) >= 2.5 * tol:
        return region
    if pl.normal @ m.face_normals[region.faces].mean(0) < 0:
        pl = Plane(-pl.normal, -pl.d)
    return Region(region.faces, pl, region.area)


def _refit_unfitted(m, sm, nb, regs, tol, cylinders, spheres, cones, analytic):
    """Fit a patch that stayed faceted after its neighbours took their faces.

    A narrow boss-top ring is region-grown with the cone (or cylinder) rim.
    That mix fits neither primitive, so the whole component stays faceted.
    Absorb then gives the rim back to the cone and leaves the flat ring with
    no surface. Fitting the ring on its own recovers the plane. A patch that
    still does not fit is returned unchanged, and a part that already had no
    faceted region is not touched. The new surface is not merged into its
    neighbours: that merge pulls apart faces a later repair keeps separate.
    """
    rest = [r for r in regs if r.surface is None and len(r.faces)]
    if not rest:
        return [r for r in regs if len(r.faces)]
    faces = np.concatenate([r.faces for r in rest])
    fitted = _cylinder_regions(m, sm, nb, faces, tol, cylinders, spheres, cones, analytic=analytic)
    # A flat ring also lies on a very large cylinder: the residual gate grows
    # with that radius, so the cylinder wins and the cap is no longer a plane.
    # When the same faces sit on a plane, that is the surface.
    fitted = [_plane_if_flatter(m, r, tol) for r in fitted]
    gained = [r for r in fitted if r.surface is not None and len(r.faces)]
    if not gained:
        return [r for r in regs if len(r.faces)]
    kept = [r for r in regs if r.surface is not None and len(r.faces)]
    still = [r for r in fitted if r.surface is None and len(r.faces)]
    return kept + gained + still


def _cylinder_regions(m, sm, nb, faces, tol, cylinders, spheres=True, cones=True, crease=None,
                      analytic=False):
    fset = set(faces.tolist())
    seen = set()
    regs = []
    for s in faces:
        if s in seen:
            continue
        comp, q = [], deque([s])
        seen.add(s)
        while q:
            f = q.popleft()
            comp.append(f)
            for g in nb[f]:
                if g in fset and g not in seen and (crease is None or (min(f, g), max(f, g)) not in crease):
                    seen.add(g)
                    q.append(g)
        comp = np.array(comp)
        a = float(m.area_faces[comp].sum())
        surf = None
        if cylinders and len(comp) >= 8:
            cyl = fit_cylinder(m.triangles_center[comp], sm.face_normals[comp])
            if cyl is not None:
                pts = m.vertices[np.unique(m.faces[comp])]
                # the linear fit is a few hundredths off on a short, coarse
                # hole, which is enough for a sphere through the same two
                # circles to look better. Refine before that comparison.
                # Noisy parts keep the unrefined residual: refining first
                # lets a countersink pass as a cylinder.
                if analytic:
                    cyl = refine_cylinder(cyl, pts)
                    cyl_ok = (np.isfinite(cyl.radius) and 0 < cyl.radius < 0.5 * m.scale
                              and a >= 0.002 * m.area
                              and np.percentile(cyl.distance(pts), 95) < max(4 * tol, 0.02 * cyl.radius))
                else:
                    cyl_ok = (cyl.radius < 0.5 * m.scale and a >= 0.002 * m.area
                              and np.percentile(cyl.distance(pts), 95) < max(4 * tol, 0.02 * cyl.radius))
                if cyl_ok:
                    surf = cyl
        if spheres:
            sph = _accept_sphere(m, sm, comp, tol, analytic=analytic)
            if sph is not None:
                if surf is None:
                    surf = sph
                else:
                    pts = m.vertices[np.unique(m.faces[comp])]
                    sph_err = np.percentile(sph.distance(pts), 95)
                    old_err = np.percentile(surf.distance(pts), 95)
                    # absolute gap only on a clean tessellation, where both
                    # residuals are roundoff and a ratio picks the sphere
                    if analytic:
                        take = _better_fit(sph_err, old_err, tol, 0.75)
                    else:
                        take = sph_err < 0.75 * old_err
                    if take:
                        surf = sph
        if cones:
            cone = _accept_cone(m, sm, comp, tol)
            if cone is not None:
                if surf is None:
                    surf = cone
                else:
                    # a narrow chamfer sits about as close to a large sphere as to
                    # its cone; only cylinders must win by a clear margin
                    pts = m.vertices[np.unique(m.faces[comp])]
                    factor = 0.95 if isinstance(surf, Sphere) else 0.75
                    cone_err = np.percentile(cone.distance(pts), 95)
                    old_err = np.percentile(surf.distance(pts), 95)
                    if analytic:
                        take = _better_fit(cone_err, old_err, tol, factor)
                    else:
                        take = cone_err < factor * old_err
                    if take:
                        surf = cone
        # one or two triangles are a CAD face. Three were required when a
        # region was a dense patch; a quad never reached that.
        min_plane = 1 if analytic else 3
        if surf is None and len(comp) >= min_plane:
            pl = fit_plane(m.triangles[comp].reshape(-1, 3))
            if np.percentile(pl.distance(m.vertices[np.unique(m.faces[comp])]), 90) < 2.5 * tol:
                if pl.normal @ m.face_normals[comp].mean(0) < 0:
                    pl = Plane(-pl.normal, -pl.d)
                surf = pl
        if surf is None and cones and crease is None and len(comp) >= 16:
            # coaxial cylinder + cone (countersink, chamfered boss) arrive as one
            # unfitted component: split it along sharp creases and fit the pieces
            cr = _creases(m, sm, comp)
            sub = [] if cr is None else _cylinder_regions(m, sm, nb, comp, tol, cylinders,
                                                         spheres, cones, crease=cr, analytic=analytic)
            if len(sub) > 1 and any(r.surface is not None for r in sub):
                regs += sub
                continue
        regs.append(Region(comp, surf, a))
    return regs


def _accept_cone(m, sm, faces, tol) -> Cone | None:
    """Fit a cone (chamfer, countersink, tapered boss); accept it only when it
    fits well and a cylinder would not."""
    if len(faces) < 8 or m.area_faces[faces].sum() < 0.002 * m.area:
        return None
    cen = m.triangles_center[faces]
    pts = m.vertices[np.unique(m.faces[faces])]
    # smoothed normals are robust to noise but blur narrow bands (chamfers);
    # try both and keep the better refined fit
    best = None
    for nrm in (sm.face_normals[faces], m.face_normals[faces]):
        c = fit_cone(cen, nrm)
        if c is None:
            continue
        c = refine_cone(c, pts)
        e = float(np.percentile(c.distance(pts), 90))
        if best is None or e < best[0]:
            best = (e, c, nrm)
    if best is None:
        return None
    _, cone, nrm = best
    h = (pts - cone.apex) @ cone.axis
    if h.min() <= 0:
        return None
    rmax = float(cone.radius_at(h.max()))
    # a short band of a torus fillet (boss meeting a plate) lies close to
    # some cone. A chamfer, countersink or draft runs along its axis.
    if float(h.max() - h.min()) < max(8.0 * tol, 0.05 * rmax):
        return None
    if rmax > 0.5 * m.scale or np.linalg.norm(cone.apex - pts.mean(0)) > 2 * m.scale:
        return None
    # p90: boundary vertices of noisy strips belong half to the neighbours
    err = float(np.percentile(cone.distance(pts), 90))
    if err > max(4.0 * tol, 0.02 * rmax):
        return None
    # normals must agree with the cone's (either orientation: holes flip them)
    if max(float(np.mean(np.abs(np.sum(n * cone.normal(cen), axis=1))))
           for n in (sm.face_normals[faces], m.face_normals[faces])) < 0.8:
        return None
    cyl = fit_cylinder(cen, sm.face_normals[faces])
    if cyl is not None and np.percentile(cyl.distance(pts), 90) < 0.75 * err:
        return None
    return cone


def _merge_cones(m, regs, tol):
    cs = [r for r in regs if isinstance(r.surface, Cone)]
    rest = [r for r in regs if not isinstance(r.surface, Cone)]
    cs.sort(key=lambda r: -r.area)
    groups = []
    for r in cs:
        for g in groups:
            if np.percentile(g[0].surface.distance(m.triangles_center[r.faces]), 90) < 3 * tol:
                g.append(r)
                break
        else:
            groups.append([r])
    out = []
    for g in groups:
        faces = np.concatenate([r.faces for r in g])
        surf = g[0].surface if len(g) == 1 else refine_cone(g[0].surface, m.vertices[np.unique(m.faces[faces])])
        out.append(Region(faces, surf, float(m.area_faces[faces].sum())))
    return rest + out



def _creases(m, sm, comp):
    """Split a coaxial revolved component by normal-to-axis angle.

    For a surface of revolution the axis is the eigenvector of the normal
    covariance whose eigenvalue stands apart; a cylinder has n.a ~ 0, a cone
    n.a ~ const, so a 1-D 2-means on n.a separates them. Returns the set of
    adjacency pairs crossing the split (or None)."""
    n = sm.face_normals[comp]
    w, V = np.linalg.eigh(np.cov(n.T))
    k = int(np.argmax([abs(w[0] - w[1]) + abs(w[0] - w[2]), 0.0, abs(w[2] - w[1]) + abs(w[2] - w[0])]))
    t = n @ V[:, k]
    c = np.percentile(t, [10, 90])
    for _ in range(30):
        lab = np.abs(t - c[0]) > np.abs(t - c[1])
        if lab.all() or not lab.any():
            return None
        c = np.array([t[~lab].mean(), t[lab].mean()])
    if abs(c[1] - c[0]) < 0.2:
        return None
    side = np.full(len(m.faces), -1)
    side[comp] = lab
    fa = m.face_adjacency
    cross = fa[(side[fa[:, 0]] >= 0) & (side[fa[:, 1]] >= 0) & (side[fa[:, 0]] != side[fa[:, 1]])]
    return {(int(min(a, b)), int(max(a, b))) for a, b in cross}


def _promote_cones(m, sm, regs, tol, frac=0.05):
    """Merge clusters of small planar/unfitted strips that tile a cone.

    Noisy chamfers and drafted walls segment into thin plane strips. A cluster
    often also touches the cap plane next to it, so besides the whole cluster
    each leave-one-out subset is tried and the largest accepted cone wins."""
    lab = -np.ones(len(m.faces), int)
    for i, r in enumerate(regs):
        if len(r.faces):
            lab[r.faces] = i
    small = {i for i, r in enumerate(regs)
             if 0 < r.area < frac * m.area and (r.surface is None or isinstance(r.surface, Plane))}
    if len(small) < 2:
        return regs
    g = nx.Graph()
    g.add_nodes_from(small)
    for a, b in lab[m.face_adjacency]:
        a, b = int(a), int(b)
        if a != b and a in small and b in small:
            g.add_edge(a, b)
    drop, extra = set(), []
    for comp in nx.connected_components(g):
        comp = sorted(comp)
        if len(comp) < 2:
            continue
        subsets = [comp]
        if 3 <= len(comp) <= 16:
            subsets += [[j for j in comp if j != i] for i in comp]
        best = None
        for sub in subsets:
            if best is not None and len(sub) < len(best[0]):
                break
            faces = np.concatenate([regs[i].faces for i in sub])
            if not nx.is_connected(g.subgraph(sub)):
                continue
            cone = _accept_cone(m, sm, faces, tol)
            if cone is None:
                continue
            area = float(m.area_faces[faces].sum())
            if best is None or area > best[2]:
                best = (sub, cone, area, faces)
        if best is None:
            continue
        drop |= set(best[0])
        extra.append(Region(best[3], best[1], best[2]))
    if not drop:
        return regs
    return [r for i, r in enumerate(regs) if i not in drop] + extra


_SHARP_DEG = 35.0


def _sharp_pairs(m, deg=_SHARP_DEG):
    """Mesh edges sharper than a tessellation facet step.

    A cylinder or cone exported from CAD meets the next triangle at a few
    degrees. A real corner on these parts is 45 degrees or 90. Coarse test
    meshes facet a hole at about 23 degrees, which stays under this cut.
    """
    ang = np.degrees(m.face_adjacency_angles)
    pairs = set()
    for e, (a, b) in enumerate(m.face_adjacency):
        if ang[e] <= deg:
            continue
        a, b = int(a), int(b)
        pairs.add((a, b) if a < b else (b, a))
    return pairs


def _adj_lists(m):
    adj = [[] for _ in range(len(m.faces))]
    for a, b in m.face_adjacency:
        a, b = int(a), int(b)
        adj[a].append(b)
        adj[b].append(a)
    return adj


def _cut_components(faces, adj, blocked):
    """Connected components of ``faces`` that do not cross ``blocked`` edges."""
    fset = set(int(f) for f in faces)
    seen = set()
    comps = []
    for s in faces:
        s = int(s)
        if s in seen or s not in fset:
            continue
        comp, q = [], deque([s])
        seen.add(s)
        while q:
            f = q.popleft()
            comp.append(f)
            for g in adj[f]:
                if g not in fset or g in seen:
                    continue
                key = (f, g) if f < g else (g, f)
                if key in blocked:
                    continue
                seen.add(g)
                q.append(g)
        comps.append(np.asarray(comp, int))
    return comps


def _sharp_count(m, faces, sharp):
    if not len(faces) or not sharp:
        return 0
    inside = np.zeros(len(m.faces), bool)
    inside[faces] = True
    n = 0
    for a, b in m.face_adjacency:
        a, b = int(a), int(b)
        if not inside[a] or not inside[b]:
            continue
        key = (a, b) if a < b else (b, a)
        if key in sharp:
            n += 1
    return n


def _plane_of(m, faces, tol):
    """Plane of ``faces`` when the vertices actually lie on one plane."""
    faces = np.asarray(faces, int)
    if len(faces) < 1:
        return None
    pts = m.vertices[np.unique(m.faces[faces])]
    pl = fit_plane(m.triangles[faces].reshape(-1, 3))
    if float(np.percentile(pl.distance(pts), 90)) >= 2.5 * tol:
        return None
    if float(pl.normal @ m.face_normals[faces].mean(0)) < 0.0:
        pl = Plane(-pl.normal, -pl.d)
    return pl


def _full_turn(axis, origin, pts, limit_deg):
    return _angular_gap(axis, origin, pts) <= np.radians(limit_deg)


def _as_full_cylinder(m, faces, tol):
    """Cylinder only when the patch is a full turn and the facets sit on it.

    Vertices of a flat polygon lie on the circumscribed circle, so a vertex
    residual alone accepts the polygon as a cylinder. Face centres of those
    flats are millimetres off; a real tessellation keeps them on the surface.
    A partial arc (a belt-profile round) is not a hole wall and is left to
    the planar facets.
    """
    faces = np.asarray(faces, int)
    if len(faces) < 8:
        return None
    cen = m.triangles_center[faces]
    cyl = fit_cylinder(cen, m.face_normals[faces])
    if cyl is None:
        return None
    pts = m.vertices[np.unique(m.faces[faces])]
    cyl = refine_cylinder(cyl, pts)
    if not np.isfinite(cyl.radius) or not 0 < cyl.radius < 0.5 * m.scale:
        return None
    thr = max(4.0 * tol, 0.02 * float(cyl.radius))
    if float(np.percentile(cyl.distance(pts), 95)) > thr:
        return None
    if float(np.percentile(cyl.distance(cen), 90)) > thr:
        return None
    if not _full_turn(cyl.axis, cyl.point, pts, 40.0):
        return None
    return cyl


def _as_full_cone(m, faces, tol):
    """Right circular cone, including a short 45 degree chamfer.

    ``_accept_cone`` drops a band shorter than a few tolerances so a torus
    fillet is not stored as a cone. A chamfer's vertices lie on the cone
    (residual is roundoff); a torus fillet does not, so a tight residual
    keeps the chamfer and still rejects the fillet.
    """
    faces = np.asarray(faces, int)
    if len(faces) < 8:
        return None
    cen = m.triangles_center[faces]
    nrm = m.face_normals[faces]
    cone = fit_cone(cen, nrm)
    if cone is None:
        return None
    pts = m.vertices[np.unique(m.faces[faces])]
    cone = refine_cone(cone, pts)
    if not np.isfinite(cone.half_angle) or not 0.05 < cone.half_angle < np.pi / 2 - 0.05:
        return None
    h = (pts - cone.apex) @ cone.axis
    if float(np.percentile(h, 8)) <= 0.0:
        return None
    rmax = float(cone.radius_at(float(np.max(h))))
    if not np.isfinite(rmax) or rmax <= 1e-6 or rmax > 0.5 * m.scale:
        return None
    err = float(np.percentile(cone.distance(pts), 90))
    short = float(np.max(h) - np.min(h)) < max(8.0 * tol, 0.05 * rmax)
    if short:
        if err > max(0.25 * tol, 1e-4):
            return None
    elif err > max(4.0 * tol, 0.02 * rmax):
        return None
    if not _full_turn(cone.axis, cone.apex, pts, 50.0):
        return None
    if float(np.mean(np.abs(np.sum(nrm * cone.normal(cen), axis=1)))) < 0.8:
        return None
    if np.linalg.norm(cone.apex - pts.mean(0)) > 2.0 * m.scale:
        return None
    return cone


def _facet_planes(m, faces, tol, adj):
    """One plane per flat facet. A single triangle is always one plane."""
    faces = np.unique(np.asarray(faces, int))
    member = np.zeros(len(m.faces), bool)
    member[faces] = True
    seen = np.zeros(len(m.faces), bool)
    cos_t = float(np.cos(np.radians(0.5)))
    dist_tol = max(1e-4 * float(m.scale), 1e-6)
    fn, cen, area = m.face_normals, m.triangles_center, m.area_faces
    out = []
    for seed in faces[np.argsort(-area[faces])]:
        seed = int(seed)
        if seen[seed]:
            continue
        normal = fn[seed]
        dist = float(normal @ cen[seed])
        comp = []
        q = deque([seed])
        seen[seed] = True
        while q:
            f = q.popleft()
            comp.append(f)
            for g in adj[f]:
                if not member[g] or seen[g]:
                    continue
                if float(fn[g] @ normal) < cos_t:
                    continue
                if abs(float(cen[g] @ normal - dist)) > dist_tol:
                    continue
                seen[g] = True
                q.append(g)
        comp = np.asarray(comp, int)
        pl = _plane_of(m, comp, tol)
        if pl is None:
            for f in comp:
                one = _plane_of(m, np.array([int(f)]), tol)
                if one is not None:
                    out.append(Region(np.array([int(f)]), one, float(area[int(f)])))
            continue
        out.append(Region(comp, pl, float(area[comp].sum())))
    return out


def _fit_piece(m, faces, tol, adj):
    """Best analytic surface for one sharp-bounded piece, or its flat facets."""
    faces = np.asarray(faces, int)
    pl = _plane_of(m, faces, tol)
    if pl is not None:
        return [Region(faces, pl, float(m.area_faces[faces].sum()))]
    cyl = _as_full_cylinder(m, faces, tol)
    cone = _as_full_cone(m, faces, tol)
    if cyl is not None and cone is not None:
        pts = m.vertices[np.unique(m.faces[faces])]
        cyl_err = float(np.percentile(cyl.distance(pts), 95))
        cone_err = float(np.percentile(cone.distance(pts), 90))
        if _better_fit(cone_err, cyl_err, tol, 0.75):
            cyl = None
        else:
            cone = None
    if cyl is not None:
        return [Region(faces, cyl, float(m.area_faces[faces].sum()))]
    if cone is not None:
        return [Region(faces, cone, float(m.area_faces[faces].sum()))]
    return _facet_planes(m, faces, tol, adj)


def _cylinder_off(m, region, tol):
    """True when a cylinder label does not describe the face centres."""
    cyl = region.surface
    if not isinstance(cyl, Cylinder) or cyl.radius <= 0 or len(region.faces) < 8:
        return False
    cen = m.triangles_center[region.faces]
    thr = max(4.0 * tol, 0.02 * float(cyl.radius))
    return float(np.percentile(cyl.distance(cen), 90)) > thr


def _sphere_off(m, region, tol):
    """True when a sphere label misses the vertices.

    A corner cluster or a belt-profile patch can land on a circumscribed
    sphere while its triangles sit a millimetre off that sphere.
    """
    sph = region.surface
    if not isinstance(sph, Sphere) or sph.radius <= 0 or len(region.faces) < 4:
        return False
    pts = m.vertices[np.unique(m.faces[region.faces])]
    thr = max(4.0 * tol, 0.02 * float(sph.radius))
    return float(np.percentile(sph.distance(pts), 95)) > thr


def _open_cylinder(m, region):
    """Cylinder patch that does not close around its axis.

    A hole wall leaves a gap of a few facet angles. A short arc (a rounded
    edge that is not a tangent fillet) leaves most of the circle empty.
    """
    cyl = region.surface
    if not isinstance(cyl, Cylinder) or len(region.faces) < 8:
        return False
    pts = m.vertices[np.unique(m.faces[region.faces])]
    return _angular_gap(cyl.axis, cyl.point, pts) > np.radians(40.0)


def _reclaim_faceted_cylinders(m, regs, tol, min_faces: int = 1, max_faces: int = 4):
    """Turn a ring of single-facet planes back into one cylinder.

    A chamfer cuts a hole wall into a band of triangles. Each triangle is a
    plane, so the cone beside it sees dozens of neighbours instead of the
    wall. Face centres of a real tessellation sit on the cylinder; centres
    of a flat polygon do not, and those stay planes. A subdivided facet is
    one coplanar patch of more than four triangles. That pass stays separate
    so those patches do not join the one-triangle shards of a round.
    """
    small = {i for i, r in enumerate(regs)
             if isinstance(r.surface, Plane) and 0 < r.area < 0.01 * m.area
             and min_faces <= len(r.faces) <= max_faces}
    if len(small) < 8:
        return regs
    label = -np.ones(len(m.faces), int)
    for i, r in enumerate(regs):
        if len(r.faces):
            label[r.faces] = i
    step = float(np.cos(np.radians(35.0)))
    g = nx.Graph()
    g.add_nodes_from(small)
    if len(m.face_adjacency):
        for a, b in label[m.face_adjacency]:
            a, b = int(a), int(b)
            if a == b or a not in small or b not in small:
                continue
            na = np.asarray(regs[a].surface.normal, float)
            nb_ = np.asarray(regs[b].surface.normal, float)
            if float(na @ nb_) < step:
                continue
            g.add_edge(a, b)
    drop = set()
    extra = []
    for comp in nx.connected_components(g):
        if len(comp) < 8:
            continue
        faces = np.concatenate([regs[i].faces for i in comp])
        if len(faces) < 8:
            continue
        cen = m.triangles_center[faces]
        cyl = fit_cylinder(cen, m.face_normals[faces])
        if cyl is None:
            continue
        pts = m.vertices[np.unique(m.faces[faces])]
        cyl = refine_cylinder(cyl, pts)
        if not np.isfinite(cyl.radius) or not 0 < cyl.radius < 0.5 * m.scale:
            continue
        thr = max(4.0 * tol, 0.02 * float(cyl.radius))
        if float(np.percentile(cyl.distance(pts), 95)) > thr:
            continue
        if float(np.percentile(cyl.distance(cen), 90)) > thr:
            continue
        if _angular_gap(cyl.axis, cyl.point, pts) > np.radians(40.0):
            continue
        dots = [abs(float(np.asarray(regs[i].surface.normal, float) @ cyl.axis)) for i in comp]
        if float(np.median(dots)) > 0.35:
            continue
        drop |= set(comp)
        extra.append(Region(faces, cyl, float(m.area_faces[faces].sum())))
    if not drop:
        return regs
    return [r for i, r in enumerate(regs) if i not in drop] + extra


def _cylinder_angles(axis, origin, pts):
    """Angles of ``pts`` around ``axis``, and the frame they were measured in."""
    axis = np.asarray(axis, float)
    axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
    u = np.cross(axis, (1.0, 0.0, 0.0))
    if float(np.linalg.norm(u)) < 0.1:
        u = np.cross(axis, (0.0, 1.0, 0.0))
    u = u / np.linalg.norm(u)
    v = np.cross(axis, u)
    rel = np.asarray(pts, float) - np.asarray(origin, float)
    return np.arctan2(rel @ v, rel @ u), u, v


def _arc_span(angles):
    """Span of one arc, the second-largest gap, and the mid-arc angle.

    The largest gap is the empty sector. Returns None when the points do not
    form a single arc.
    """
    ang = np.sort(np.asarray(angles, float))
    if len(ang) < 3:
        return None
    gaps = np.diff(ang)
    wrap = float(ang[0] + 2.0 * np.pi - ang[-1])
    gaps = np.concatenate([gaps, [wrap]])
    order = np.argsort(gaps)
    largest = float(gaps[order[-1]])
    second = float(gaps[order[-2]]) if len(gaps) > 1 else largest
    span = 2.0 * np.pi - largest
    i = int(order[-1])
    if i >= len(ang) - 1:
        mid = 0.5 * (float(ang[0]) + float(ang[-1]))
    else:
        mid = float(ang[i + 1]) + 0.5 * span
    return span, second, mid


def _near_principal(axis, limit_deg=8.0):
    axis = np.asarray(axis, float)
    axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
    dots = np.abs(axis)
    i = int(np.argmax(dots))
    ang = math.degrees(math.acos(min(1.0, float(dots[i]))))
    if ang > limit_deg:
        return None
    return i


def _refit_on_axis(pts, axis_i):
    """Circle in the plane perpendicular to a principal axis."""
    free = [j for j in range(3) if j != axis_i]
    x = pts[:, free[0]]
    y = pts[:, free[1]]
    design = np.c_[2.0 * x, 2.0 * y, np.ones(len(x))]
    sol, *_ = np.linalg.lstsq(design, x * x + y * y, rcond=None)
    cx, cy, k = (float(sol[0]), float(sol[1]), float(sol[2]))
    r2 = k + cx * cx + cy * cy
    if not np.isfinite(r2) or r2 <= 1e-9:
        return None
    point = np.zeros(3)
    point[free[0]] = cx
    point[free[1]] = cy
    point[axis_i] = float(np.median(pts[:, axis_i]))
    axis = np.zeros(3)
    axis[axis_i] = 1.0
    return Cylinder(axis, point, float(math.sqrt(r2)))


def _ring_inward(m, faces, cyl, axis_i):
    cen = m.triangles_center[faces]
    radial = cen - np.asarray(cyl.point, float)
    radial[:, axis_i] = 0.0
    nrm = np.linalg.norm(radial, axis=1)
    ok = nrm > 1e-8
    if int(ok.sum()) < 8:
        return False
    radial = radial[ok] / nrm[ok, None]
    dots = np.sum(m.face_normals[faces][ok] * radial, axis=1)
    return float(np.median(dots)) < -0.5


def _ring_is_empty(m, cyl, axis_i, u, v, mid, span, z0, z1):
    """True when a sample inside the arc, at about half the radius, misses the solid."""
    if z1 <= z0:
        return False
    pad = min(0.2, 0.2 * (z1 - z0))
    zs = [z0 + pad, 0.5 * (z0 + z1), z1 - pad]
    half = 0.25 * span
    pts = []
    radial = 0.55 * float(cyl.radius)
    centre = np.asarray(cyl.point, float)
    for z in zs:
        for a in (mid - half, mid, mid + half):
            p = centre + (math.cos(a) * u + math.sin(a) * v) * radial
            p = np.array(p, float)
            p[axis_i] = z
            pts.append(p)
    try:
        inside = np.asarray(m.contains(np.asarray(pts, float)), dtype=bool)
    except Exception:
        return False
    return not bool(np.any(inside))


def partial_arc_cylinders(m, regs, tol):
    """Partial-turn cylinders stored as a ring of planar facets.

    Not called from :func:`segment`. A full turn is reclaimed there, and a
    partial arc stays planes so the STEP faces do not change. A counterbore
    that breaks out of a side face leaves only the arc still inside the
    material. The arc is returned when its facets sit on one principal
    cylinder. A tangent fillet, and a flat polygon whose corners merely lie
    on a circle, stay planes.
    """
    small = []
    limit = 0.01 * float(m.area)
    tiny = 0.002 * float(m.area)
    for i, r in enumerate(regs):
        if not isinstance(r.surface, Plane) or not 0 < r.area < limit:
            continue
        if len(r.faces) > 4 and r.area >= tiny:
            continue
        small.append(i)
    if len(small) < 8:
        return []
    small = set(small)
    label = -np.ones(len(m.faces), int)
    for i, r in enumerate(regs):
        if len(r.faces):
            label[r.faces] = i
    step = float(np.cos(np.radians(35.0)))
    g = nx.Graph()
    g.add_nodes_from(small)
    if len(m.face_adjacency):
        for a, b in label[m.face_adjacency]:
            a, b = int(a), int(b)
            if a == b or a not in small or b not in small:
                continue
            na = np.asarray(regs[a].surface.normal, float)
            nb_ = np.asarray(regs[b].surface.normal, float)
            if float(na @ nb_) < step:
                continue
            g.add_edge(a, b)
    nb = _neighbors(m)
    found = []
    used = set()
    for comp in nx.connected_components(g):
        comp = set(comp)
        if len(comp) < 8 or comp & used:
            continue
        cyl = None
        faces = None
        for _ in range(6):
            if len(comp) < 8:
                cyl = None
                break
            faces = np.concatenate([regs[i].faces for i in comp])
            cen = m.triangles_center[faces]
            cyl = fit_cylinder(cen, m.face_normals[faces])
            if cyl is None:
                break
            pts = m.vertices[np.unique(m.faces[faces])]
            cyl = refine_cylinder(cyl, pts)
            if not np.isfinite(cyl.radius) or not 0 < cyl.radius < 0.5 * m.scale:
                cyl = None
                break
            thr = max(4.0 * tol, 0.02 * float(cyl.radius))
            good = set()
            for i in comp:
                vp = m.vertices[np.unique(m.faces[regs[i].faces])]
                if float(np.percentile(cyl.distance(vp), 90)) <= thr:
                    good.add(i)
            if good == comp:
                break
            if len(good) < 8:
                cyl = None
                break
            comp = good
            cyl = None
        if cyl is None or faces is None or len(comp) < 8:
            continue
        faces = np.concatenate([regs[i].faces for i in comp])
        pts = m.vertices[np.unique(m.faces[faces])]
        cen = m.triangles_center[faces]
        thr = max(4.0 * tol, 0.02 * float(cyl.radius))
        if float(np.percentile(cyl.distance(pts), 95)) > thr:
            continue
        if float(np.percentile(cyl.distance(cen), 90)) > thr:
            continue
        axis_i = _near_principal(cyl.axis)
        if axis_i is None:
            continue
        snapped = _refit_on_axis(pts, axis_i)
        if snapped is None:
            continue
        cyl = refine_cylinder(snapped, pts)
        if abs(float(cyl.axis[axis_i])) < math.cos(math.radians(8.0)):
            continue
        sign = 1.0 if float(cyl.axis[axis_i]) >= 0.0 else -1.0
        axis = np.zeros(3)
        axis[axis_i] = sign
        point = np.asarray(cyl.point, float)
        point = point - axis * float(point @ axis)
        point[axis_i] = float(np.median(pts[:, axis_i]))
        cyl = Cylinder(axis, point, float(cyl.radius))
        if float(np.percentile(cyl.distance(pts), 95)) > thr:
            continue
        if float(np.percentile(cyl.distance(cen), 90)) > thr:
            continue
        dots = [abs(float(np.asarray(regs[i].surface.normal, float) @ axis)) for i in comp]
        if float(np.median(dots)) > 0.35:
            continue
        ang, u, v = _cylinder_angles(axis, point, pts)
        covered = _arc_span(ang)
        if covered is None:
            continue
        span, second, mid = covered
        if not np.radians(100.0) <= span <= np.radians(340.0):
            continue
        if second > np.radians(40.0):
            continue
        along = pts[:, axis_i]
        z0, z1 = float(along.min()), float(along.max())
        if z1 - z0 < max(4.0 * tol, 0.15):
            continue
        if not _ring_inward(m, faces, cyl, axis_i):
            continue
        planes, seen = [], set()
        for f in faces:
            for g in nb[int(f)]:
                j = int(label[g])
                if j >= 0 and j not in comp and j not in seen and isinstance(regs[j].surface, Plane):
                    seen.add(j)
                    planes.append(regs[j].surface)
        tangent = snap_tangent_cylinder(cyl, planes, tol, pts)
        if tangent is not None:
            # A real fillet stays on the snapped cylinder. A hole wall that
            # merely passes near two planes does not: the tangent radius
            # leaves the facets.
            old = float(np.percentile(cyl.distance(pts), 90))
            new = float(np.percentile(tangent.distance(pts), 90))
            if new <= max(old * 2.0, old + max(4.0 * tol, 0.05 * float(cyl.radius))):
                continue
        if not _ring_is_empty(m, cyl, axis_i, u, v, mid, span, z0, z1):
            continue
        used |= comp
        found.append(Region(faces, cyl, float(m.area_faces[faces].sum())))
    return found


def _plane_off(m, region, tol):
    """True when a plane label crosses a raised edge.

    A short chamfer is two triangles, under the area cut, so the force-absorb
    pass glues it onto the face it meets. A handful of those strips is fewer
    sharp edges than the seam count, but the chamfer vertices sit well off
    the plane and the boundary walk then misses the real corner.
    """
    pl = region.surface
    if not isinstance(pl, Plane) or len(region.faces) < 2:
        return False
    pts = m.vertices[np.unique(m.faces[region.faces])]
    if len(pts) < 3:
        return False
    return float(np.max(pl.distance(pts))) >= max(2.5 * tol, 1e-4)


def _repair_sharp(m, nb, regs, tol):
    """Refit regions that cross a real edge or only pretend to be round.

    Returns ``(regions, changed)``. A fitted fillet is left alone: its
    triangles already lie on the tangent cylinder.
    """
    sharp = _sharp_pairs(m)
    adj = _adj_lists(m)
    changed = False
    out = []
    for i, region in enumerate(regs):
        if not len(region.faces):
            continue
        n_sharp = _sharp_count(m, region.faces, sharp)
        fillet = isinstance(region.surface, Cylinder) and _fillet_protected(m, nb, regs, i, tol)
        bad_round = _cylinder_off(m, region, tol) or _sphere_off(m, region, tol)
        # a partial cylinder that is not a tangent fillet is a flat or a
        # profile arc; refit so a false round does not block sewing
        open_cyl = (not fillet) and _open_cylinder(m, region)
        plane_off = _plane_off(m, region, tol)
        # one or two sharp edges are a stray triangle, not a seam, unless the
        # vertices have already left the fitted plane (a chamfer glued on)
        seam = (n_sharp >= 4 or (region.surface is None and n_sharp > 0)
                or (plane_off and n_sharp > 0))
        if fillet or not (region.surface is None or seam or bad_round or open_cyl):
            out.append(region)
            continue
        pieces = _cut_components(region.faces, adj, sharp) if n_sharp else [np.asarray(region.faces, int)]
        if len(pieces) == 1 and region.surface is not None and not bad_round and not open_cyl:
            out.append(region)
            continue
        replacement = []
        for piece in pieces:
            replacement.extend(_fit_piece(m, piece, tol, adj))
        if not replacement:
            out.append(region)
            continue
        changed = True
        out.extend(replacement)
    return out, changed


def _axis_polar(axis, origin, pts):
    """Signed height and radius of ``pts`` about an axis line."""
    axis = np.asarray(axis, float)
    origin = np.asarray(origin, float)
    v = np.asarray(pts, float) - origin
    h = v @ axis
    radial = v - np.outer(h, axis)
    return h, np.linalg.norm(radial, axis=1)


def _covering_span(angles):
    """Length of the shortest arc that covers every angle, in radians."""
    ang = np.sort(np.asarray(angles, float) % (2.0 * np.pi))
    if len(ang) < 3:
        return 0.0
    gaps = np.diff(ang)
    wrap = float(ang[0] + 2.0 * np.pi - ang[-1])
    return float(2.0 * np.pi - max(float(gaps.max()) if len(gaps) else 0.0, wrap))


def _disk_plane(m, region, axis, origin, tol):
    """Plane of the flat faces in ``region`` when they close around ``axis``.

    A blind-hole floor is absorbed into the fillet and comes back as a sphere.
    The floor triangles are still coplanar and perpendicular to the hole.
    """
    if not len(region.faces):
        return None
    ang = np.abs(m.face_normals[region.faces] @ axis)
    flat = region.faces[ang > 0.96]
    if len(flat) < 8:
        return None
    # the fillet's tangent ring is curved; the floor is the cluster that
    # survives a few passes of "close to the fitted plane"
    for _ in range(3):
        pl = fit_plane(m.triangles[flat].reshape(-1, 3))
        if float(pl.normal @ m.face_normals[flat].mean(0)) < 0.0:
            pl = Plane(-pl.normal, -pl.d)
        dist = pl.distance(m.triangles_center[flat])
        nxt = flat[dist <= max(4.0 * tol, 0.1)]
        if len(nxt) < 8 or len(nxt) == len(flat):
            flat = nxt if len(nxt) >= 8 else flat
            break
        flat = nxt
    if len(flat) < 8:
        return None
    pts = m.vertices[np.unique(m.faces[flat])]
    pl = fit_plane(m.triangles[flat].reshape(-1, 3))
    if float(pl.normal @ m.face_normals[flat].mean(0)) < 0.0:
        pl = Plane(-pl.normal, -pl.d)
    if abs(float(pl.normal @ axis)) < 0.96:
        return None
    if float(np.percentile(pl.distance(pts), 90)) > max(3.0 * tol, 0.05):
        return None
    _h, rho = _axis_polar(axis, origin, m.triangles_center[flat])
    # a tangent ring sits at one radius; the floor disk reaches inward
    if len(rho) and float(np.min(rho)) > 0.75 * float(np.percentile(rho, 90)):
        return None
    return pl


def _junction_cylinder(m, region, tol):
    """Axis, origin and radius of a full-turn cylinder, or None.

    Radius is fit on wall faces only. A fillet band glued onto the wall
    pulls a free fit off by a few hundredths, which is enough to miss the
    tangent torus.
    """
    cyl = region.surface
    if not isinstance(cyl, Cylinder) or not len(region.faces) or cyl.radius <= 0.4:
        return None
    axis = np.asarray(cyl.axis, float)
    axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
    origin = np.asarray(cyl.point, float)
    origin = origin - axis * float(origin @ axis)
    cen = m.triangles_center
    h, rho = _axis_polar(axis, origin, cen)
    ang = np.abs(m.face_normals @ axis)
    Rc0 = float(cyl.radius)
    band = max(1.0, 0.18 * Rc0)
    wall = np.zeros(len(m.faces), bool)
    wall[region.faces] = True
    # neighbouring single-facet planes are the same wall when a fillet
    # shattered the cylinder. They are not another hole: the radius matches.
    wall |= (ang < 0.38) & (np.abs(rho - Rc0) < band)
    wall &= ang < 0.45
    wall &= np.abs(rho - Rc0) < band
    if int(wall.sum()) < 16:
        return None
    pts = m.vertices[np.unique(m.faces[np.where(wall)[0]])]
    hv, rv = _axis_polar(axis, origin, pts)
    keep = np.abs(rv - Rc0) < band
    if int(keep.sum()) < 16:
        return None
    pts = pts[keep]
    gap = _angular_gap(axis, origin, pts)
    if gap > np.radians(50.0):
        return None
    guess = Cylinder(axis, origin, float(np.median(rv[keep])))
    fit = refine_cylinder(guess, pts)
    if abs(float(fit.axis @ axis)) < 0.995:
        return None
    if abs(float(fit.radius) - Rc0) > max(0.6, 0.12 * Rc0):
        return None
    Rc = float(fit.radius)
    if not np.isfinite(Rc) or Rc <= 0.4 or Rc > 0.5 * m.scale:
        return None
    return axis, origin, Rc, wall


def _score_torus_radius(rho, h, phi, ang, Rc, h_plane, rad, sgn, side, tol):
    """p70 residual of one tangent torus, or None when the arc is not a fillet."""
    pad = max(2.0 * tol, 0.1 * rad)
    centre_h = h_plane + side * rad
    centre_rho = Rc + sgn * rad
    if centre_rho <= max(0.3, 0.25 * rad):
        return None
    if sgn > 0.0:
        rho_lo, rho_hi = Rc - pad, Rc + rad + pad
    else:
        rho_lo, rho_hi = Rc - rad - pad, Rc + pad
    h_lo = min(h_plane, centre_h) - pad
    h_hi = max(h_plane, centre_h) + pad
    box = (rho >= rho_lo) & (rho <= rho_hi) & (h >= h_lo) & (h <= h_hi)
    # wall and cap triangles sit at the ends of the same box; the arc is the
    # band whose normals have already left both of them
    arc = box & (ang > 0.18) & (ang < 0.92)
    if int(arc.sum()) < 20:
        return None
    dr = rho[arc] - centre_rho
    dh = h[arc] - centre_h
    err = np.abs(np.hypot(dr, dh) - rad)
    if _covering_span(np.arctan2(dh, dr)) < np.radians(55.0):
        return None
    if _covering_span(np.arctan2(dh, dr)) > np.radians(130.0):
        return None
    along = np.abs(h[arc] - h_plane)
    if float(np.percentile(along, 10)) > 0.55 * rad:
        return None
    if float(np.percentile(along, 90)) < 0.45 * rad:
        return None
    if _angular_gap(np.array([0.0, 0.0, 1.0]), np.zeros(3),
                    np.c_[np.cos(phi[arc]), np.sin(phi[arc]), np.zeros(int(arc.sum()))]) > np.radians(42.0):
        return None
    return float(np.percentile(err, 70))


def _outer_minor(m, measure, origin, Rc, h_plane, rad, sgn, side, tol):
    """Minor radius from the outer vertices of the fillet band.

    A subdivided chord lies inside the tube, so a centroid fit comes out
    short. The vertices that the tessellation left on the surface are the
    outer envelope.
    """
    cen = m.triangles_center
    h, rho = _axis_polar(measure, origin, cen)
    ang = np.abs(m.face_normals @ measure)
    pad = max(2.0 * tol, 0.12 * rad)
    centre_h = h_plane + side * rad
    if sgn > 0.0:
        box = (rho > Rc - pad) & (rho < Rc + rad + pad)
    else:
        box = (rho > Rc - rad - pad) & (rho < Rc + pad)
    box &= (h > min(h_plane, centre_h) - pad) & (h < max(h_plane, centre_h) + pad)
    box &= (ang > 0.2) & (ang < 0.9)
    if int(box.sum()) < 16:
        return rad
    pts = m.vertices[np.unique(m.faces[np.where(box)[0]])]
    hv, rv = _axis_polar(measure, origin, pts)
    best = None
    hi = min(rad * 1.35, 0.9 * Rc)
    for trial in np.linspace(rad * 0.9, max(rad * 0.91, hi), 19):
        c_h = h_plane + side * trial
        c_rho = Rc + sgn * trial
        if c_rho <= 0.3:
            continue
        dist = np.hypot(rv - c_rho, hv - c_h)
        # stay on this band; vertices of the opposite cap are not in ``pts``
        err = abs(float(np.percentile(dist, 90)) - trial)
        width = float(np.percentile(np.abs(dist - trial), 60))
        score = err + 0.25 * width
        if best is None or score < best[0]:
            best = (score, float(trial))
    if best is None or best[0] > max(4.0 * tol, 0.08 * rad):
        return rad
    return best[1]


def _fit_junction_torus(m, axis, origin, Rc, plane, tol):
    """Torus tangent to ``plane`` and the cylinder, or None."""
    n = np.asarray(plane.normal, float)
    n = n / max(float(np.linalg.norm(n)), 1e-12)
    if abs(float(n @ axis)) < 0.98:
        return None
    # measure height along the plane normal so a one-degree tilt does not
    # shear the circle
    measure = n if float(n @ axis) >= 0.0 else -n
    origin = np.asarray(origin, float)
    origin = origin - measure * float(origin @ measure)
    cen = m.triangles_center
    h, rho = _axis_polar(measure, origin, cen)
    ang = np.abs(m.face_normals @ measure)
    d = float(plane.d) / max(float(np.linalg.norm(plane.normal)), 1e-12)
    # origin lies in the plane through the world origin perpendicular to
    # ``measure``, so a point's height is ``p · measure`` and the cap is at
    # ``h_plane``.
    h_plane = float(n @ measure) * d
    phi = _cylinder_angles(measure, origin, cen)[0]
    r_min = max(0.35, 3.0 * tol)
    r_max = min(0.85 * Rc, max(6.0, 12.0 * tol))
    if r_max <= r_min + 0.2:
        return None
    grid = np.linspace(r_min, r_max, 48)
    best = None
    for sgn, inner in ((1.0, True), (-1.0, False)):
        for side in (1.0, -1.0):
            for rad in grid:
                score = _score_torus_radius(rho, h, phi, ang, Rc, h_plane, float(rad), sgn, side, tol)
                if score is None:
                    continue
                if best is None or score < best[0]:
                    best = (score, float(rad), sgn, side, inner)
    if best is None:
        return None
    score, rad, sgn, side, inner = best
    fine = np.linspace(max(r_min, rad * 0.9), min(r_max, rad * 1.1), 17)
    for trial in fine:
        got = _score_torus_radius(rho, h, phi, ang, Rc, h_plane, float(trial), sgn, side, tol)
        if got is not None and got < score:
            score, rad = got, float(trial)
    if score > max(6.0 * tol, 0.08 * rad) or score > 0.12 * rad:
        return None
    # centroids sit inside each chord, so the circle they pick is small.
    # vertices of the same band reach the true tube; the outer ones are the radius.
    rad = _outer_minor(m, measure, origin, Rc, h_plane, rad, sgn, side, tol)
    centre_h = h_plane + side * rad
    major = Rc + sgn * rad
    if major <= max(0.3, 0.3 * rad):
        return None
    # axis points from the tube centre toward the plane
    axis_out = -side * measure
    centre = origin + measure * centre_h
    torus = Torus(axis_out, centre, float(major), float(rad), inner)
    return torus, measure, origin, h_plane, side


def _torus_ring(m, nb, torus, measure, origin, Rc, h_plane, side, tol):
    """Face ids of the fillet ring, or None when it does not close."""
    cen = m.triangles_center
    h, rho = _axis_polar(measure, origin, cen)
    dist = torus.distance(cen)
    d_plane = np.abs(h - h_plane)
    d_cyl = np.abs(rho - Rc)
    rad = float(torus.minor)
    pad = max(2.5 * tol, 0.15 * rad)
    centre_h = h_plane + side * rad
    if torus.inner:
        rho_lo, rho_hi = Rc - pad, Rc + rad + pad
    else:
        rho_lo, rho_hi = Rc - rad - pad, Rc + pad
    h_lo = min(h_plane, centre_h) - pad
    h_hi = max(h_plane, centre_h) + pad
    box = (rho >= rho_lo) & (rho <= rho_hi) & (h >= h_lo) & (h <= h_hi)
    margin = max(2.0 * tol, 0.08 * rad)
    gate = max(5.0 * tol, 0.15 * rad)
    core = box & (dist + margin < d_plane) & (dist + margin < d_cyl) & (dist <= gate)
    if int(core.sum()) < 16:
        return None
    selected = core.copy()
    # thicken the ring out to the plane and the cylinder, but not past them
    loose = max(gate, 0.22 * rad)
    stack = list(np.where(core)[0])
    seen = selected.copy()
    while stack:
        f = int(stack.pop())
        for g in nb[f]:
            if seen[g] or not box[g]:
                continue
            seen[g] = True
            if dist[g] > loose or dist[g] > d_plane[g] + margin or dist[g] > d_cyl[g] + margin:
                continue
            selected[g] = True
            stack.append(g)
    faces = np.where(selected)[0]
    if len(faces) < 16:
        return None
    comps = []
    fset = set(int(f) for f in faces)
    visited = set()
    for s in faces:
        s = int(s)
        if s in visited:
            continue
        comp, q = [], deque([s])
        visited.add(s)
        while q:
            f = q.popleft()
            comp.append(f)
            for g in nb[f]:
                if g in fset and g not in visited:
                    visited.add(g)
                    q.append(g)
        comps.append(np.asarray(comp, int))
    comps.sort(key=len, reverse=True)
    faces = comps[0]
    if len(faces) < 16:
        return None
    gap = _angular_gap(measure, origin, m.triangles_center[faces])
    if gap > np.radians(36.0):
        return None
    pts = m.vertices[np.unique(m.faces[faces])]
    err = float(np.percentile(torus.distance(pts), 90))
    if err > max(6.0 * tol, 0.1 * rad) or err > 0.16 * rad:
        return None
    crown = 0.0
    hc, rhoc = _axis_polar(measure, origin, m.triangles_center[faces])
    both = np.minimum(np.abs(hc - h_plane), np.abs(rhoc - Rc))
    crown = float(np.percentile(both, 90))
    if crown < max(3.0 * tol, 0.12 * rad):
        return None
    expected = (np.pi ** 2) * float(torus.major) * rad
    area = float(m.area_faces[faces].sum())
    if area < 0.12 * expected or area > 1.6 * expected:
        return None
    cens = m.triangles_center[faces]
    cone = fit_cone(cens, m.face_normals[faces])
    if cone is not None:
        ce = float(np.percentile(cone.distance(pts), 80))
        te = float(np.percentile(torus.distance(pts), 80))
        if ce + max(2.0 * tol, 1e-4) < te:
            return None
    return faces


def _cone_outward_band(m, region, cone) -> bool:
    """True when the cone normals point away from the axis, as a boss wall does."""
    axis = np.asarray(cone.axis, float)
    axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
    apex = np.asarray(cone.apex, float)
    cen = m.triangles_center[region.faces]
    radial = cen - apex
    radial = radial - np.outer(radial @ axis, axis)
    rho = np.linalg.norm(radial, axis=1)
    if float(np.median(rho)) < 0.4:
        return False
    er = radial / np.maximum(rho, 1e-12)[:, None]
    return float(np.mean(np.sum(m.face_normals[region.faces] * er, axis=1))) > 0.2


def _cone_tube(cone, z_plane: float, side: float, radius: float):
    """``(major, center_z)`` of a torus tangent to ``cone`` and the plane at ``z_plane``.

    ``side`` is +1 when the plane is above the material, so the tube centre
    is below the plane.
    """
    axis = np.asarray(cone.axis, float)
    axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
    apex = np.asarray(cone.apex, float)
    alpha = float(cone.half_angle)
    if not (0.02 < alpha < math.pi / 2 - 0.02):
        return None
    center_z = float(z_plane) - float(side) * float(radius)
    # h is the distance from the apex along the cone axis. The tube centre
    # shares the apex's x and y on a vertical cone.
    h = (np.array([float(apex[0]), float(apex[1]), center_z]) - apex) @ axis
    if h <= float(radius):
        return None
    major = (h * math.sin(alpha) - float(radius)) / math.cos(alpha)
    if not math.isfinite(major) or major <= max(0.3, 0.25 * float(radius)):
        return None
    return float(major), center_z


def _score_cone_torus(m, cone, origin_xy, z_plane, side, radius, tol):
    """p70 residual of one cone-tangent torus, or None when the band is not a fillet."""
    got = _cone_tube(cone, z_plane, side, radius)
    if got is None:
        return None
    major, center_z = got
    cen = m.triangles_center
    rho = np.hypot(cen[:, 0] - origin_xy[0], cen[:, 1] - origin_xy[1])
    z = cen[:, 2]
    up = np.array([0.0, 0.0, 1.0])
    ang = np.abs(m.face_normals @ up)
    pad = max(2.0 * tol, 0.12 * radius)
    z_lo = min(z_plane, center_z) - pad
    z_hi = max(z_plane, center_z) + pad
    box = ((rho > major - radius - pad) & (rho < major + radius + pad)
           & (z > z_lo) & (z < z_hi))
    arc = box & (ang > 0.18) & (ang < 0.92)
    if int(arc.sum()) < 16:
        return None
    err = np.abs(np.hypot(rho[arc] - major, z[arc] - center_z) - radius)
    if float(np.percentile(err, 70)) > max(6.0 * tol, 0.12 * radius):
        return None
    meridional = np.arctan2(z[arc] - center_z, rho[arc] - major)
    span = _covering_span(meridional)
    if span < np.radians(40.0) or span > np.radians(150.0):
        return None
    around = np.array([origin_xy[0], origin_xy[1], 0.0])
    if _angular_gap(np.array([0.0, 0.0, 1.0]), around, cen[arc]) > np.radians(42.0):
        return None
    return float(np.percentile(err, 70)), major, center_z


def _outer_cone_minor(m, cone, origin_xy, z_plane, side, radius, r_max, tol):
    """Minor radius from the outer vertices of a cone-tangent fillet.

    Centroids of the tessellation sit inside each chord, so the circle they
    pick is small. Vertices left on the surface are the outer envelope.
    """
    cen = m.triangles_center
    rho = np.hypot(cen[:, 0] - origin_xy[0], cen[:, 1] - origin_xy[1])
    z = cen[:, 2]
    ang = np.abs(m.face_normals @ np.array([0.0, 0.0, 1.0]))
    got = _cone_tube(cone, z_plane, side, radius)
    if got is None:
        return radius
    major, center_z = got
    pad = max(2.0 * tol, 0.2 * radius)
    dist0 = np.hypot(rho - major, z - center_z)
    # Stay on the fillet. The cone wall and the end disk sit in the same
    # box and would pull the radius.
    band = ((np.abs(dist0 - radius) < max(4.0 * tol, 0.55 * radius))
            & (ang > 0.22) & (ang < 0.88)
            & (z > min(z_plane, center_z) - pad) & (z < max(z_plane, center_z) + pad))
    if int(band.sum()) < 12:
        return radius
    pts = m.vertices[np.unique(m.faces[np.where(band)[0]])]
    rv = np.hypot(pts[:, 0] - origin_xy[0], pts[:, 1] - origin_xy[1])
    zv = pts[:, 2]
    best = None
    hi = min(r_max, max(radius * 1.55, radius + 0.5))
    # Chords lie inside the tube, so the centroid radius is short. Match a
    # high percentile of these vertices, and do not move the radius downward.
    for trial in np.linspace(radius, max(radius + 1e-6, hi), 21):
        tube = _cone_tube(cone, z_plane, side, float(trial))
        if tube is None:
            continue
        maj, cz = tube
        dist = np.hypot(rv - maj, zv - cz)
        err = abs(float(np.percentile(dist, 92)) - float(trial))
        if best is None or err < best[0]:
            best = (err, float(trial))
    limit = max(4.0 * tol, 0.1 * radius)
    if best is None or best[0] > limit or best[1] < radius:
        return radius
    return best[1]


def _cone_torus_faces(m, nb, torus, cone, origin_xy, z_plane, tol):
    """Faces of the fillet ring, or None when it does not close."""
    cen = m.triangles_center
    dist = torus.distance(cen)
    rho = np.hypot(cen[:, 0] - origin_xy[0], cen[:, 1] - origin_xy[1])
    z = cen[:, 2]
    # plane distance along Z; the end disk is perpendicular to Z
    d_plane = np.abs(z - z_plane)
    d_cone = cone.distance(cen)
    rad = float(torus.minor)
    major = float(torus.major)
    pad = max(2.5 * tol, 0.18 * rad)
    box = ((rho > major - rad - pad) & (rho < major + rad + pad)
           & (z > min(z_plane, torus.center[2]) - pad)
           & (z < max(z_plane, torus.center[2]) + pad))
    margin = max(2.0 * tol, 0.08 * rad)
    gate = max(5.0 * tol, 0.18 * rad)
    core = box & (dist + margin < d_plane) & (dist + margin < d_cone) & (dist <= gate)
    if int(core.sum()) < 12:
        return None
    selected = core.copy()
    loose = max(gate, 0.28 * rad)
    stack = list(np.where(core)[0])
    seen = selected.copy()
    while stack:
        f = int(stack.pop())
        for g in nb[f]:
            if seen[g] or not box[g]:
                continue
            seen[g] = True
            if dist[g] > loose or dist[g] > d_plane[g] + margin or dist[g] > d_cone[g] + margin:
                continue
            selected[g] = True
            stack.append(g)
    faces = np.where(selected)[0]
    if len(faces) < 12:
        return None
    # one ring, not a second fillet on the same axis
    comps = []
    fset = set(int(f) for f in faces)
    visited = set()
    for s in faces:
        s = int(s)
        if s in visited:
            continue
        comp, q = [], deque([s])
        visited.add(s)
        while q:
            f = q.popleft()
            comp.append(f)
            for g in nb[f]:
                if g in fset and g not in visited:
                    visited.add(g)
                    q.append(g)
        comps.append(np.asarray(comp, int))
    comps.sort(key=len, reverse=True)
    faces = comps[0]
    if len(faces) < 12:
        return None
    around = np.array([origin_xy[0], origin_xy[1], 0.0])
    if _angular_gap(np.array([0.0, 0.0, 1.0]), around, m.triangles_center[faces]) > np.radians(40.0):
        return None
    pts = m.vertices[np.unique(m.faces[faces])]
    err = float(np.percentile(torus.distance(pts), 90))
    if err > max(6.0 * tol, 0.12 * rad) or err > 0.2 * rad:
        return None
    # a sphere that is this fillet is absorbed whole when it lies on the torus
    return faces


def _apply_cone_torus_claims(m, regs, claims, tol):
    """Cut claimed fillet faces out of their regions and sew in the tori."""
    nface = len(m.faces)
    which = -np.ones(nface, int)
    for k, claim in enumerate(claims):
        which[claim["faces"]] = k
    claimed = which >= 0
    area = m.area_faces
    out = []
    for reg in regs:
        if not len(reg.faces):
            continue
        keep = reg.faces[~claimed[reg.faces]]
        if len(keep) == 0:
            continue
        surf = reg.surface
        if len(keep) != len(reg.faces):
            pts = m.vertices[np.unique(m.faces[keep])]
            if isinstance(surf, Sphere):
                host = -1
                if np.any(which[reg.faces] >= 0):
                    host = int(np.bincount(which[reg.faces][which[reg.faces] >= 0]).argmax())
                if host >= 0:
                    limit = max(6.0 * tol, 0.25 * claims[host]["torus"].minor)
                    if float(np.percentile(claims[host]["torus"].distance(pts), 90)) <= limit:
                        which[keep] = host
                        continue
                    plane = claims[host].get("plane")
                    if plane is not None and float(np.percentile(plane.distance(pts), 90)) <= max(4.0 * tol, 0.08):
                        if float(np.asarray(plane.normal, float) @ m.face_normals[keep].mean(0)) < 0.0:
                            plane = Plane(-plane.normal, -plane.d)
                        surf = plane
                        out.append(Region(keep, surf, float(area[keep].sum())))
                        continue
                if len(keep) < 12:
                    continue
                surf = refine_sphere(surf, pts)
            elif isinstance(surf, Cone) and len(keep) >= 8:
                surf = refine_cone(surf, pts)
        out.append(Region(keep, surf, float(area[keep].sum())))
    for k, claim in enumerate(claims):
        faces = np.where(which == k)[0]
        if len(faces) < 8:
            continue
        out.append(Region(faces, claim["torus"], float(area[faces].sum())))
    return [r for r in out if len(r.faces)]


def _claim_cone_tori(m, nb, regs, tol):
    """Rebuild a free-end round on a cone frustum as one torus.

    The fillet is tangent to the cone and to the flat end. It is not a
    quarter torus on a cylinder, so the cylinder claimer leaves the band
    fitted as a sphere. A miss returns ``regs`` unchanged. Only a vertical
    outward cone is considered; a side-wall frustum is left alone.
    """
    total = float(m.area_faces.sum()) or 1.0
    claims = []
    used = np.zeros(len(m.faces), bool)
    for region in regs:
        cone = region.surface
        if not isinstance(cone, Cone) or cone.half_angle <= 0.05 or not len(region.faces):
            continue
        axis = np.asarray(cone.axis, float)
        axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
        if abs(float(axis[2])) < 0.98:
            continue
        if not _cone_outward_band(m, region, cone):
            continue
        apex = np.asarray(cone.apex, float)
        cens = m.triangles_center[region.faces]
        if _angular_gap(axis, apex, cens) > np.radians(50.0):
            continue
        z = m.vertices[np.unique(m.faces[region.faces])][:, 2]
        z_lo, z_hi = float(np.percentile(z, 2)), float(np.percentile(z, 98))
        if z_hi - z_lo < max(4.0 * tol, 0.4):
            continue
        origin_xy = (float(apex[0]), float(apex[1]))
        candidates = []
        for cap in regs:
            if isinstance(cap.surface, Plane) and 1.0 <= cap.area <= 0.2 * total:
                candidates.append((cap, cap.surface))
            elif isinstance(cap.surface, Sphere) and 1.0 <= cap.area <= 0.25 * total:
                # The end disk is often absorbed into the same sphere as the fillet.
                recovered = _disk_plane(m, cap, axis, apex, tol)
                if recovered is not None:
                    candidates.append((cap, recovered))
        for cap, plane in candidates:
            n = np.asarray(plane.normal, float)
            nlen = float(np.linalg.norm(n))
            if nlen < 1e-9 or abs(float(n[2]) / nlen) < 0.96:
                continue
            z_plane = float(plane.d) / float(n[2])
            disk = m.triangles_center[cap.faces]
            rho = np.hypot(disk[:, 0] - origin_xy[0], disk[:, 1] - origin_xy[1])
            end_r = max(_cone_radius_here(cone, z_lo), _cone_radius_here(cone, z_hi))
            if end_r < 0.5 or float(np.median(rho)) > 0.95 * end_r:
                continue
            if cap.area > 1.4 * math.pi * end_r * end_r:
                continue
            if z_plane >= z_hi:
                side, gap = 1.0, z_plane - z_hi
            elif z_plane <= z_lo:
                side, gap = -1.0, z_lo - z_plane
            else:
                continue
            if gap < max(3.0 * tol, 0.15) or gap > max(6.0, 0.6 * end_r):
                continue
            # The axial gap is shorter than the radius, because the cone
            # meets the torus above the tube centre. Do not cap the search at
            # that gap: the triangle centres sit inside the surface and the
            # outer vertices have to be free to pull the radius back out.
            r_min = max(0.35, 3.0 * tol)
            r_max = min(0.85 * end_r, 8.0)
            if r_max <= r_min + 0.15:
                continue
            best = None
            for rad in np.linspace(r_min, r_max, 36):
                scored = _score_cone_torus(m, cone, origin_xy, z_plane, side, float(rad), tol)
                if scored is None:
                    continue
                if best is None or scored[0] < best[0]:
                    best = (scored[0], float(rad), scored[1], scored[2])
            if best is None:
                continue
            score, rad, major, center_z = best
            fine_lo = max(r_min, rad * 0.85)
            fine_hi = min(r_max, rad * 1.15)
            for trial in np.linspace(fine_lo, fine_hi, 17):
                scored = _score_cone_torus(m, cone, origin_xy, z_plane, side, float(trial), tol)
                if scored is not None and scored[0] < score:
                    score, rad, major, center_z = scored[0], float(trial), scored[1], scored[2]
            if score > max(6.0 * tol, 0.1 * rad):
                continue
            rad = _outer_cone_minor(m, cone, origin_xy, z_plane, side, rad, r_max, tol)
            tube = _cone_tube(cone, z_plane, side, rad)
            if tube is None:
                continue
            major, center_z = tube
            axis_out = np.array([0.0, 0.0, side])
            centre = np.array([origin_xy[0], origin_xy[1], center_z])
            torus = Torus(axis_out, centre, major, rad, False)
            faces = _cone_torus_faces(m, nb, torus, cone, origin_xy, z_plane, tol)
            if faces is None or used[faces].any():
                continue
            # a sphere labelled on this band is the fillet; take the faces that
            # already sit on the torus even when the ring grow stopped short
            for other in regs:
                if not isinstance(other.surface, Sphere) or not len(other.faces):
                    continue
                if used[other.faces].any():
                    continue
                pts = m.vertices[np.unique(m.faces[other.faces])]
                if float(np.percentile(torus.distance(pts), 80)) <= max(6.0 * tol, 0.16 * rad):
                    faces = np.unique(np.concatenate([faces, other.faces]))
            claims.append({"faces": faces, "torus": torus, "plane": plane})
            used[faces] = True
            break
    if not claims:
        return regs
    return _apply_cone_torus_claims(m, regs, claims, tol)


def _cone_radius_here(cone, z: float) -> float:
    """Radius of ``cone`` at world height ``z``."""
    axis = np.asarray(cone.axis, float)
    apex = np.asarray(cone.apex, float)
    comp = float(axis[2])
    if abs(comp) < 1e-9:
        return float("nan")
    h = (float(z) - float(apex[2])) / comp
    return float(h * math.tan(float(cone.half_angle)))


def _claim_tori(m, nb, regs, tol):
    """Rebuild a plane-cylinder fillet as one torus, tangent to both.

    The fillet is a quarter torus: inner equator for a boss base or a rounded
    hole rim, outer equator for the floor of a blind hole or the free end of a
    boss. A chamfer is the
    straight chord of that quarter and does not pass the residual test. A
    miss returns ``regs`` unchanged.
    """
    total = float(m.area_faces.sum()) or 1.0
    claims = []
    used = np.zeros(len(m.faces), bool)
    for ci, region in enumerate(regs):
        got = _junction_cylinder(m, region, tol)
        if got is None:
            continue
        axis, origin, Rc, wall = got
        caps = []
        for i, reg in enumerate(regs):
            if isinstance(reg.surface, Plane) and abs(float(reg.surface.normal @ axis)) > 0.96:
                # The free end of a boss is a disk. Next to the plate it is
                # under 1.2% of the part, and it is still the tangent plane.
                end = math.pi * float(Rc) * float(Rc)
                on_axis = False
                if reg.area >= max(2.0, 0.015 * end) and reg.area < 0.012 * total:
                    cens = m.triangles_center[reg.faces]
                    _h, rho = _axis_polar(axis, origin, cens)
                    # Triangle centres of the free-end disk sit near R - r, which
                    # is still inside this cylinder. A plate face is not.
                    on_axis = (float(np.median(rho)) <= float(Rc)
                               and float(np.percentile(rho, 95)) <= float(Rc) * 1.05)
                if reg.area >= 0.012 * total or on_axis:
                    caps.append((i, reg.surface, False))
            elif isinstance(reg.surface, Sphere) and 0 < reg.area < 0.2 * total:
                pl = _disk_plane(m, reg, axis, origin, tol)
                if pl is not None:
                    caps.append((i, pl, True))
        if not caps or len(region.faces) < 8:
            continue
        for cap_i, plane, virtual in caps:
            fit = _fit_junction_torus(m, axis, origin, Rc, plane, tol)
            if fit is None:
                continue
            torus, measure, origin_m, h_plane, side = fit
            # keep a cap that actually meets this wall. The far face of a
            # plate is parallel too, and a loose window fits the real fillet
            # to the wrong plane.
            wall_ids = np.where(wall)[0]
            wall_h, _ = _axis_polar(measure, origin_m, m.triangles_center[wall_ids])
            w_lo, w_hi = np.percentile(wall_h, [5, 95])
            reach = max(4.0, 0.35 * float(w_hi - w_lo), 1.4 * float(torus.minor))
            if not (w_lo - reach <= h_plane <= w_hi + reach):
                continue
            # the fillet has to fit between this plane and the opposite one
            others = [c[1] for c in caps if c[0] != cap_i and not c[2]]
            too_thick = False
            for other in others:
                on = np.asarray(other.normal, float)
                on = on / max(float(np.linalg.norm(on)), 1e-12)
                if abs(float(on @ measure)) < 0.96:
                    continue
                od = float(other.d) / max(float(np.linalg.norm(other.normal)), 1e-12)
                oh = float(on @ measure) * od
                if abs(oh - h_plane) < 1.6 * float(torus.minor):
                    too_thick = True
                    break
            if too_thick:
                continue
            faces = _torus_ring(m, nb, torus, measure, origin_m, Rc, h_plane, side, tol)
            if faces is None or used[faces].any():
                continue
            # snap the cylinder onto the same axis the torus uses, keeping the
            # radius the fillet was built against
            cyl_axis = np.asarray(region.surface.axis, float)
            sign = 1.0 if float(cyl_axis @ measure) >= 0.0 else -1.0
            cyl = Cylinder(sign * measure, np.asarray(torus.center, float), float(Rc))
            claims.append({
                "faces": faces,
                "torus": torus,
                "cyl_index": ci,
                "cyl": cyl,
                "cap_index": cap_i,
                "cap_plane": plane,
                "virtual": virtual,
                "Rc": float(Rc),
                "measure": measure,
            })
            used[faces] = True
    if not claims:
        return regs
    return _apply_torus_claims(m, nb, regs, claims, tol)


def _apply_torus_claims(m, nb, regs, claims, tol):
    """Cut claimed fillet faces out of their regions and sew in the tori."""
    nface = len(m.faces)
    which = -np.ones(nface, int)
    for k, claim in enumerate(claims):
        which[claim["faces"]] = k
    claimed = which >= 0
    area = m.area_faces
    total = float(area.sum()) or 1.0
    cyl_of = {}
    for claim in claims:
        cyl_of[claim["cyl_index"]] = claim
    # small planar facets of a shattered wall, joined back onto that cylinder
    drop_region = set()
    extra_cyl = {ci: [] for ci in cyl_of}
    for i, reg in enumerate(regs):
        if not isinstance(reg.surface, Plane) or not len(reg.faces) or reg.area > 0.02 * total:
            continue
        faces = reg.faces[~claimed[reg.faces]]
        if len(faces) < 3:
            continue
        for ci, claim in cyl_of.items():
            measure = claim["measure"]
            origin = np.asarray(claim["cyl"].point, float)
            origin = origin - measure * float(origin @ measure)
            _h, rho = _axis_polar(measure, origin, m.triangles_center[faces])
            ang = np.abs(m.face_normals[faces] @ measure)
            if float(np.median(np.abs(rho - claim["Rc"]))) > max(4.0 * tol, 0.06 * claim["Rc"]):
                continue
            if float(np.median(ang)) > 0.45:
                continue
            extra_cyl[ci].append(faces)
            drop_region.add(i)
            break
    # a noisy cap swallows wall triangles. Those still sit on the cylinder;
    # leaving them in the cap opens the tube's end loop.
    out = []
    for i, reg in enumerate(regs):
        if i in drop_region or not len(reg.faces):
            continue
        keep = reg.faces[~claimed[reg.faces]]
        surf = reg.surface
        if len(keep) == 0:
            if i not in cyl_of:
                continue
            surf = cyl_of[i]["cyl"]
            extra = [e for e in extra_cyl.get(i, []) if len(e)]
            if not extra:
                continue
            keep = np.unique(np.concatenate(extra))
            out.append(Region(keep, surf, float(area[keep].sum())))
            continue
        if len(keep) != len(reg.faces):
            pts = m.vertices[np.unique(m.faces[keep])]
            eaten = (len(reg.faces) - len(keep)) / max(len(reg.faces), 1)
            if isinstance(surf, Plane):
                surf = _refit(m.triangles, area, keep, surf)
            elif isinstance(surf, (Cone, Sphere)) and eaten > 0.3:
                # the fillet was stored as a cone or a sphere. What is left
                # is a sliver, the blind floor, or neither.
                host = -1
                if np.any(which[reg.faces] >= 0):
                    host = int(np.bincount(which[reg.faces][which[reg.faces] >= 0]).argmax())
                folded = False
                if host >= 0:
                    limit = max(6.0 * tol, 0.2 * claims[host]["torus"].minor)
                    if float(np.percentile(claims[host]["torus"].distance(pts), 90)) <= limit:
                        which[keep] = host
                        folded = True
                if folded:
                    continue
                pl = fit_plane(m.triangles[keep].reshape(-1, 3))
                if float(np.percentile(pl.distance(pts), 90)) <= max(4.0 * tol, 0.08):
                    if float(pl.normal @ m.face_normals[keep].mean(0)) < 0.0:
                        pl = Plane(-pl.normal, -pl.d)
                    surf = pl
                elif len(keep) < 12:
                    continue
            elif isinstance(surf, Cylinder) and len(keep) >= 8 and i not in cyl_of:
                surf = refine_cylinder(surf, pts)
            elif isinstance(surf, Cone) and len(keep) >= 8:
                surf = refine_cone(surf, pts)
            elif isinstance(surf, Sphere) and len(keep) >= 8:
                surf = refine_sphere(surf, pts)
        if isinstance(surf, Sphere):
            for claim in claims:
                if claim["cap_index"] != i or not claim["virtual"]:
                    continue
                floor = m.vertices[np.unique(m.faces[keep])]
                if float(np.percentile(claim["cap_plane"].distance(floor), 90)) <= max(4.0 * tol, 0.08):
                    surf = claim["cap_plane"]
                    break
        if i in cyl_of and isinstance(regs[i].surface, Cylinder):
            surf = cyl_of[i]["cyl"]
            extra = [e for e in extra_cyl.get(i, []) if len(e)]
            if extra:
                keep = np.unique(np.concatenate([keep, *extra]))
        out.append(Region(keep, surf, float(area[keep].sum())))
    for k, claim in enumerate(claims):
        faces = np.where(which == k)[0]
        if len(faces) < 8:
            continue
        out.append(Region(faces, claim["torus"], float(area[faces].sum())))
    out = _snap_tori_to_caps(m, nb, [r for r in out if len(r.faces)])
    return _dissolve_boundary_specks(m, out, tol)


def _dissolve_boundary_specks(m, regs, tol):
    """Move a one-triangle nick on a cap into the torus it touches.

    Noise leaves two or three edges where the cap still touches the cylinder
    through the fillet. That nick is its own loop and the plane cannot be
    trimmed to one circle.
    """
    from .brep import _loops
    regs = [r for r in regs if len(r.faces)]
    for _ in range(4):
        label = -np.ones(len(m.faces), int)
        for i, reg in enumerate(regs):
            if len(reg.faces):
                label[reg.faces] = i
        moved = False
        for i, reg in enumerate(regs):
            if not isinstance(reg.surface, Plane) or not len(reg.faces):
                continue
            loops = _loops(m, label, i)
            if not loops:
                continue
            give = {}
            for loop in loops:
                # one triangle, bounded by the torus and the cylinder
                if len(loop) > 4:
                    continue
                hosts = [s for _, _, s in loop if isinstance(regs[s].surface, Torus)]
                if not hosts:
                    continue
                host = hosts[0]
                torus = regs[host].surface
                verts = {int(a) for a, _, _ in loop}
                faces = []
                for f in reg.faces:
                    tri = {int(v) for v in m.faces[int(f)]}
                    if tri <= verts:
                        faces.append(int(f))
                if len(faces) != 1:
                    continue
                cen = m.triangles_center[np.asarray(faces, int)]
                if float(torus.distance(cen)[0]) > max(4.0 * tol, 0.2 * torus.minor):
                    continue
                give.setdefault(host, []).extend(faces)
            if not give:
                continue
            drop = set()
            for host, faces in give.items():
                faces = np.unique(np.asarray(faces, int))
                drop.update(int(f) for f in faces)
                kept = regs[host].faces
                regs[host] = Region(np.unique(np.concatenate([kept, faces])), regs[host].surface,
                                    float(m.area_faces[np.unique(np.concatenate([kept, faces]))].sum()))
            keep = np.asarray([int(f) for f in reg.faces if int(f) not in drop], int)
            if len(keep) == 0:
                regs[i] = Region(keep, reg.surface, 0.0)
            else:
                surf = _refit(m.triangles, m.area_faces, keep, reg.surface)
                regs[i] = Region(keep, surf, float(m.area_faces[keep].sum()))
            moved = True
        regs = [r for r in regs if len(r.faces)]
        if not moved:
            break
    return regs


def _snap_tori_to_caps(m, nb, regs):
    """Put each torus exactly ``minor`` off the cap it was sewn to.

    Refitting the floor after the fillet triangles are removed moves the
    plane by a few hundredths. The torus is rebuilt on that plane so the
    tangent circle is one curve, not two.
    """
    label = -np.ones(len(m.faces), int)
    for i, reg in enumerate(regs):
        if len(reg.faces):
            label[reg.faces] = i
    out = []
    for i, reg in enumerate(regs):
        torus = reg.surface
        if not isinstance(torus, Torus):
            out.append(reg)
            continue
        seen = set()
        snapped = torus
        for f in reg.faces:
            for g in nb[int(f)]:
                j = int(label[g])
                if j < 0 or j in seen or not isinstance(regs[j].surface, Plane):
                    continue
                seen.add(j)
                snapped = _snap_torus_plane(snapped, regs[j].surface)
        out.append(Region(reg.faces, snapped, reg.area))
    return out


def _unit_plane_nd(plane):
    n = np.asarray(plane.normal, float)
    ln = float(np.linalg.norm(n))
    if ln < 1e-12:
        return None
    return n / ln, float(plane.d) / ln


def _outward_plane(plane, origin):
    """Unit plane with the normal pointing away from ``origin``."""
    got = _unit_plane_nd(plane)
    if got is None:
        return None
    n, d = got
    if float(n @ np.asarray(origin, float)) > d:
        n, d = -n, -d
    return n, d


def _box_frame(regs, origin):
    """Six dominant planes as three opposite pairs, or None.

    Each pair is two outward normals facing away from each other. The three
    pair directions are orthogonal, which is the rectangular box.
    """
    cands = [r for r in regs if isinstance(r.surface, Plane) and len(r.faces)]
    if len(cands) < 6:
        return None
    cands.sort(key=lambda r: -r.area)
    top = []
    for r in cands[:6]:
        got = _outward_plane(r.surface, origin)
        if got is None:
            return None
        top.append(got)
    used = set()
    pairs = []
    for i in range(6):
        if i in used:
            continue
        for j in range(i + 1, 6):
            if j in used:
                continue
            if float(top[i][0] @ top[j][0]) < -0.98:
                pairs.append((top[i], top[j]))
                used.add(i)
                used.add(j)
                break
    if len(pairs) != 3 or len(used) != 6:
        return None
    dirs = [p[0][0] for p in pairs]
    for a in range(3):
        for b in range(a + 1, 3):
            if abs(float(dirs[a] @ dirs[b])) > 0.08:
                return None
    separations = []
    for a, b in pairs:
        sep = float(a[1] + b[1])
        if sep < 1e-3:
            return None
        separations.append(sep)
    return pairs, separations


def _claim_rounded_box(m, sm, regs, tol):
    """Replace regions when the mesh is a box with every edge filleted.

    The flat faces are the six planes. Each of the twelve edges is a quarter
    cylinder tangent to two of them, and each of the eight corners is a sphere
    octant tangent to three. One shared radius makes the cylinders meet the
    spheres on great-circle arcs. The claim is kept only when that solid is
    valid and within 5% of the mesh volume, which is the same check the exact
    builder uses. Anything else, including a box with only some edges rounded,
    is left unchanged.
    """
    origin = np.asarray(m.centroid, float)
    framed = _box_frame(regs, origin)
    if framed is None:
        return None
    pairs, separations = framed
    flat = [p for pair in pairs for p in pair]
    radius = _rounded_edge_radius(m, flat, separations, tol)
    if radius is None:
        return None
    built = _rounded_primitives(flat, radius)
    if built is None:
        return None
    spheres, cyls = built
    assigned = _assign_rounded(m, sm, flat, cyls, spheres, tol, radius)
    if assigned is None:
        return None
    out = []
    for surf, faces in assigned:
        if len(faces) == 0:
            return None
        out.append(Region(faces, surf, float(m.area_faces[faces].sum())))
    # importing brep here is safe: brep already finished importing this module
    from . import brep
    from .report import volume as shape_volume
    shape = brep._try_rounded_box(out, tol)
    if shape is None or not brep.is_valid(shape):
        return None
    if m.is_volume:
        vm = abs(float(m.volume))
        if vm > 0 and abs(shape_volume(shape) - vm) > 0.05 * vm:
            return None
    return out


def _rounded_edge_radius(m, flat, separations, tol):
    """One radius shared by all twelve edges, or None."""
    cents = m.triangles_center
    norms = m.face_normals
    inward = np.stack([d - cents @ n for n, d in flat])
    band_hi = 0.45 * float(min(separations))
    found = []
    for ia, ib in ((0, 1), (0, 2), (1, 2)):
        ic = 3 - ia - ib
        end_ids = (2 * ic, 2 * ic + 1)
        for sa in (0, 1):
            for sb in (0, 1):
                i = 2 * ia + sa
                j = 2 * ib + sb
                n1, n2 = flat[i][0], flat[j][0]
                axis = np.cross(n1, n2)
                ln = float(np.linalg.norm(axis))
                if ln < 0.5:
                    return None
                axis = axis / ln
                radius = _fillet_radius_on_edge(
                    cents, norms, inward, flat[i], flat[j], axis, i, j, end_ids, tol, band_hi)
                if radius is None:
                    return None
                found.append(radius)
    if len(found) != 12:
        return None
    radius = float(np.median(found))
    spread = max(abs(r - radius) for r in found)
    if radius < max(0.5, 4.0 * tol) or radius > 0.45 * float(min(separations)):
        return None
    if spread > max(4.0 * tol, 0.12 * radius):
        return None
    return radius


def _fillet_radius_on_edge(cents, norms, inward, plane_a, plane_b, axis, i, j, end_ids, tol, band_hi):
    n1, d1 = plane_a
    u = inward[i]
    v = inward[j]
    nd = np.abs(norms @ axis)
    others = [k for k in range(6) if k != i and k != j]
    inside = np.min(inward[others], axis=0)
    slack = max(4.0 * tol, 0.05)
    mask = ((u > 0.15) & (v > 0.15) & (u < band_hi) & (v < band_hi)
            & (nd < 0.30) & (inside > -slack))
    if int(mask.sum()) < 40:
        return None
    uu, vv = u[mask], v[mask]
    guess = float(np.median(uu + vv + np.sqrt(np.maximum(2.0 * uu * vv, 0.0))))
    if not np.isfinite(guess) or guess <= 0:
        return None
    end = np.minimum(inward[end_ids[0]], inward[end_ids[1]])
    mask = mask & (end > 0.85 * guess)
    if int(mask.sum()) < 25:
        return None
    uu, vv = u[mask], v[mask]
    radius = float(np.median(uu + vv + np.sqrt(np.maximum(2.0 * uu * vv, 0.0))))
    if not np.isfinite(radius) or radius <= 0:
        return None
    try:
        origin = np.linalg.solve(
            np.stack([n1, plane_b[0], axis]),
            np.array([d1 - radius, plane_b[1] - radius, 0.0]))
    except np.linalg.LinAlgError:
        return None
    rel = cents[mask] - origin
    radial = rel - np.outer(rel @ axis, axis)
    dist = np.abs(np.linalg.norm(radial, axis=1) - radius)
    if float(np.percentile(dist, 90)) > max(6.0 * tol, 0.15 * radius):
        return None
    return radius


def _rounded_primitives(flat, radius):
    """Eight spheres and twelve cylinders tangent to ``flat`` at ``radius``."""
    corners = []
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                sel = (a, 2 + b, 4 + c)
                try:
                    center = np.linalg.solve(
                        np.stack([flat[k][0] for k in sel]),
                        np.array([flat[k][1] - radius for k in sel]))
                except np.linalg.LinAlgError:
                    return None
                if not np.isfinite(center).all():
                    return None
                corners.append((center, sel))
    spheres = [Sphere(center, float(radius)) for center, _sel in corners]
    cyls = []
    for ia, ib in ((0, 1), (0, 2), (1, 2)):
        for sa in (0, 1):
            for sb in (0, 1):
                ia_i = 2 * ia + sa
                ib_i = 2 * ib + sb
                ends = [center for center, sel in corners if ia_i in sel and ib_i in sel]
                if len(ends) != 2:
                    return None
                axis = ends[1] - ends[0]
                length = float(np.linalg.norm(axis))
                if length < radius:
                    return None
                axis = axis / length
                cyls.append(Cylinder(axis, 0.5 * (ends[0] + ends[1]), float(radius)))
    return spheres, cyls


def _assign_rounded(m, sm, flat, cyls, spheres, tol, radius):
    """Give every triangle to a plane, cylinder, or sphere. None if the fit is poor."""
    cents = m.triangles_center
    # smoothed normals on a noisy mesh; identical to the raw ones when the
    # tessellation was not smoothed
    norms = sm.face_normals
    nfaces = len(m.faces)
    best = np.full(nfaces, np.inf)
    owner = np.full(nfaces, -1, int)
    surfaces = []
    thresh = max(8.0 * tol, 0.15 * radius)

    def consider(idx, dist, agree):
        score = np.where(agree, dist, np.inf)
        take = score < best
        best[take] = score[take]
        owner[take] = idx

    for i, (n, d) in enumerate(flat):
        dist = np.abs(cents @ n - d)
        agree = np.abs(norms @ n) > 0.35
        consider(len(surfaces), dist, agree)
        surfaces.append(Plane(n, d))
    for cyl in cyls:
        dist = cyl.distance(cents)
        radial = cyl._radial(cents)
        ln = np.linalg.norm(radial, axis=1, keepdims=True)
        radial = radial / np.maximum(ln, 1e-12)
        agree = np.sum(norms * radial, axis=1) > 0.35
        consider(len(surfaces), dist, agree)
        surfaces.append(cyl)
    for sph in spheres:
        dist = sph.distance(cents)
        radial = cents - sph.center
        ln = np.linalg.norm(radial, axis=1, keepdims=True)
        radial = radial / np.maximum(ln, 1e-12)
        agree = np.sum(norms * radial, axis=1) > 0.35
        consider(len(surfaces), dist, agree)
        surfaces.append(sph)
    area = m.area_faces
    total = float(area.sum()) or 1.0
    poor = (best > thresh) | (owner < 0)
    if float(area[poor].sum()) > 0.08 * total:
        return None
    # a triangle that matches no surface still has to sit in the partition
    missing = owner < 0
    if missing.any():
        owner[missing] = 0
    out = []
    fit = best <= thresh
    for idx, surf in enumerate(surfaces):
        faces = np.where(owner == idx)[0]
        fitted = faces[fit[faces]] if len(faces) else faces
        if isinstance(surf, Cylinder):
            length = _cylinder_length(surf, spheres)
            if length < radius:
                return None
            expect = 0.5 * np.pi * radius * length
            if float(area[fitted].sum()) < 0.25 * expect:
                return None
            if len(fitted) >= 8:
                err = float(np.percentile(surf.distance(cents[fitted]), 90))
                if err > max(6.0 * tol, 0.2 * radius):
                    return None
        elif isinstance(surf, Sphere):
            expect = 0.5 * np.pi * radius * radius
            if float(area[fitted].sum()) < 0.25 * expect:
                return None
        elif len(fitted) < 3:
            return None
        out.append((surf, faces))
    return out


def _cylinder_length(cyl, spheres):
    """Distance between the two sphere centres this fillet runs between."""
    axis = np.asarray(cyl.axis, float)
    axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
    point = np.asarray(cyl.point, float)
    proj = []
    for sph in spheres:
        rel = np.asarray(sph.center, float) - point
        off = float(np.linalg.norm(rel - axis * float(rel @ axis)))
        if off < 0.05 * max(cyl.radius, 1e-6):
            proj.append(float(rel @ axis))
    if len(proj) < 2:
        return 0.0
    return float(max(proj) - min(proj))


def _snap_torus_plane(torus, plane):
    n = np.asarray(plane.normal, float)
    ln = float(np.linalg.norm(n))
    if ln < 1e-12:
        return torus
    n = n / ln
    d = float(plane.d) / ln
    axis = np.asarray(torus.axis, float)
    axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
    denom = float(n @ axis)
    if abs(denom) < 0.98:
        return torus
    centre = np.asarray(torus.center, float)
    t = (d - float(n @ centre)) / denom
    if abs(abs(t) - torus.minor) > max(0.08, 0.08 * torus.minor):
        return torus
    signed = math.copysign(float(torus.minor), t if t != 0.0 else 1.0)
    centre = centre + axis * (t - signed)
    return Torus(axis, centre, float(torus.major), float(torus.minor), torus.inner)
