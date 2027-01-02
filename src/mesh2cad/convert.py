"""High-level pipeline."""
from __future__ import annotations

import math
from dataclasses import dataclass

import trimesh

from . import brep, report as rep
from .io import clean, load_mesh
from .segment import segment


@dataclass
class Result:
    shape: object
    regions: list
    report: dict
    mesh: object = None
    tol: float = 0.0


def _exact(m, regions, tol):
    if not all(r.surface is not None for r in regions):
        return None
    shape = brep.build_planar(m, regions, tol)
    if shape is None:
        return None
    from .report import volume
    vm = abs(m.volume) if m.is_volume else None
    if not brep.is_valid(shape) or (vm and abs(volume(shape) - vm) > 0.05 * vm):
        return None
    return shape


def _accept_fallback(shape, mesh: trimesh.Trimesh, tol: float, *, check_deviation: bool):
    """Keep a sewn fallback only when it is an outward solid close to ``mesh``.

    A hybrid can be BRepCheck-valid and still be inside-out, or several
    millimetres off the input after a bad snap. Reverse it when that restores
    a positive volume. Otherwise drop it so the caller can sew the raw mesh.
    The 5% volume gate is the same one the exact path already uses. The
    Hausdorff gate is only for the snapped hybrid: a plain faceted sew of the
    input triangles matches the mesh by construction.
    """
    shape = brep.orient_solid(shape) if shape is not None else None
    if shape is None:
        return None
    vm = abs(float(mesh.volume)) if mesh.is_volume else 0.0
    vol = brep.signed_volume(shape)
    if vm > 0.0 and abs(vol - vm) > 0.05 * vm:
        return None
    if check_deviation:
        from .report import deviation, shape_to_mesh
        out = shape_to_mesh(shape, 0.01 * float(mesh.scale))
        limit = max(2.0, 0.05 * float(mesh.scale))
        if deviation(mesh, out, n=2000)["hausdorff"] > limit:
            return None
    return shape


def check_tol(tol: float | None) -> None:
    """An explicit fit tolerance must be a positive, finite number.

    A negative value used to end in a KeyError while snapping vertices, and
    zero, NaN or infinity silently produced a faceted fallback instead of a fit.
    """
    if tol is None:
        return
    t = float(tol)
    if not math.isfinite(t) or t <= 0.0:
        raise ValueError(f"tolerance must be a positive number, got {tol}")


def convert_mesh(m: trimesh.Trimesh, tol: float | None = None, cylinders: bool = True,
                 spheres: bool = True, cones: bool = True, angle_deg: float = 20.0, ref: trimesh.Trimesh | None = None,
                 with_report: bool = True) -> Result:
    check_tol(tol)
    m = clean(m)
    seg = dict(angle_deg=angle_deg, cylinders=cylinders, spheres=spheres, cones=cones)
    # without an explicit tol, also try tighter fits before falling back: small
    # cones/holes on clean meshes are often lost at 0.1% of the bbox diagonal
    tols = [tol] if tol is not None else [f * 1e-3 * m.scale for f in (1.0, 0.4, 0.2)]
    shape, method, first = None, "faceted-hybrid", None
    for t in tols:
        regions = segment(m, t, **seg)
        first = first or (t, regions)
        shape = _exact(m, regions, t)
        if shape is not None:
            tol, method = t, "exact"
            break
    if shape is None:
        tol, regions = first
        # Sew with a tight tolerance: the mesh is already closed, and a sew
        # tolerance on the order of the noise welds distinct vertices together.
        hybrid = _faceted_solid(m, brep.snap_vertices(m, regions, tol), lin_tol=max(tol * 0.05, 1e-6))
        shape = _accept_fallback(hybrid, m, tol, check_deviation=True)
        method = "faceted-hybrid"
        if shape is None:
            # raw triangles are already coincident, so a broken unify is usually
            # just inside-out faces and ShapeFix can put them back
            plain = _faceted_solid(m, m.vertices, lin_tol=1e-6, repair_unify=True)
            shape = _accept_fallback(plain, m, tol, check_deviation=False)
            method = "faceted"
        if shape is None:
            raw = brep.build_solid(m, m.vertices, sew_tol=1e-6)
            shape = _accept_fallback(raw, m, tol, check_deviation=False)
            method = "faceted"
        if shape is None:
            # every oriented candidate was empty; keep the raw sew so the
            # report can still name an invalid solid instead of crashing
            shape = raw
            method = "faceted"
    else:
        oriented = brep.orient_solid(shape)
        if oriented is not None:
            shape = oriented
    valid = brep.is_valid(shape)
    r = rep.build_report(m, shape, regions, valid, ref=ref) if with_report else {}
    if r:
        r["method"] = method
    return Result(shape, regions, r, m, tol)


def _faceted_solid(m: trimesh.Trimesh, verts, lin_tol: float, repair_unify: bool = False):
    """Sew ``verts`` into a solid. Unify coplanar triangles when that stays valid.

    ShapeUpgrade_UnifySameDomain can segfault, flip a few faces (BRepCheck
    UnorientableShape), or, after vertex snapping, merge triangles that are not
    quite coplanar. Unify runs in a child process so a crash keeps the sewn
    solid. A broken unify is dropped. ``repair_unify`` retries ShapeFix, which
    recovers the raw mesh (inside-out faces) and not a snapped one.
    """
    sewn = brep.build_solid(m, verts, sew_tol=1e-6)
    if not brep.is_valid(sewn):
        sewn = brep.fix_shape(sewn)
    if not brep.is_valid(sewn):
        return None
    # keep an invalid unify so SameParameter / ShapeFix can still recover it;
    # a crash or a null result comes back as ``sewn`` itself
    unified = brep.safe_unify(sewn, lin_tol=lin_tol, keep_invalid=True)
    if unified is not sewn:
        unified = brep.same_parameter(unified, tol=1e-5)
        if brep.is_valid(unified):
            return unified
        if repair_unify:
            fixed = brep.same_parameter(brep.fix_shape(unified), tol=1e-5)
            if brep.is_valid(fixed):
                return fixed
    return sewn


def convert_file(src: str, dst: str, tol: float | None = None, **kw) -> Result:
    res = convert_mesh(load_mesh(src), tol=tol, **kw)
    brep.write_step(res.shape, dst)
    return res


def _script_parameters(code: str) -> dict:
    """Named numbers between the parameter and model markers."""
    if "# --- parameters ---" in code:
        block = code.split("# --- parameters ---", 1)[1].split("# --- model ---", 1)[0]
    elif "// --- parameters ---" in code:
        block = code.split("// --- parameters ---", 1)[1].split("// --- model ---", 1)[0]
    else:
        block = code
    params = {}
    for line in block.splitlines():
        line = line.split("#", 1)[0].split("//", 1)[0].strip().rstrip(";").strip()
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip()
        if not k.isidentifier():
            continue
        try:
            params[k] = float(v)
        except ValueError:
            continue
    return params


def _parametric_script(src: str, emit, tol: float | None, *, mesh: trimesh.Trimesh | None = None, **kw):
    """Fit ``src`` and emit a parametric script, retrying tighter tolerances.

    ``emit(mesh, regions, tol, source=...)`` returns ``(code, check)`` and
    raises ``Unsupported`` when the part is outside the shared vocabulary or
    the script does not reproduce the mesh.
    """
    from pathlib import Path

    from .parametric import Unsupported
    check_tol(tol)
    m = clean(load_mesh(src) if mesh is None else mesh)
    # without an explicit tol, also try tighter fits: small cones and holes on
    # clean meshes are often lost at the default 0.1% of the bbox diagonal
    tols = [tol] if tol is not None else [f * 1e-3 * m.scale for f in (1.0, 0.4, 0.2)]
    seg = dict(cylinders=kw.get("cylinders", True), spheres=kw.get("spheres", True),
               cones=kw.get("cones", True))
    failures = []
    for t in tols:
        regions = segment(m, t, **seg)
        try:
            return emit(m, regions, t, source=Path(src).name)
        except Unsupported as e:
            failures.append((t, regions, e))
    # A tighter tolerance can turn a short cylinder into a circumscribed sphere.
    # Report the failure from the segmentation that did not do that, which is
    # the same fit the STEP path keeps, instead of the last retry.
    def _rank(regions):
        penalty = 0
        for r in regions:
            kind = r.surface.kind if r.surface is not None else "faceted"
            if kind == "sphere":
                penalty += 10
            elif kind == "faceted":
                penalty += 5
        return penalty

    _t, _regions, err = min(failures, key=lambda item: (_rank(item[1]), -item[0]))
    raise err


def cadquery_file(src: str, dst: str, tol: float | None = None, **kw) -> dict:
    """Write an editable parametric CadQuery script for a simple part.

    Raises ``mesh2cad.parametric.Unsupported`` when the part is outside the
    box/plate and straight-extrusion vocabulary, or the script does not match."""
    from pathlib import Path

    from .cadquery_code import to_cadquery
    code, q = _parametric_script(src, to_cadquery, tol, **kw)
    Path(dst).write_text(code, encoding="utf-8")
    return {"output_path": dst, "parameters": _script_parameters(code), "check": q}


def freecad_file(src: str, dst: str, tol: float | None = None, **kw) -> dict:
    """Write an editable parametric FreeCAD macro for a simple part.

    Raises ``mesh2cad.parametric.Unsupported`` when the part is outside the
    box/plate and straight-extrusion vocabulary, or when the solid does not
    match the mesh. ``freecadcmd`` does that comparison when it is on
    ``PATH``. Otherwise CadQuery, or OpenSCAD when CadQuery is not installed,
    applies the same deviation and volume limits. The file is written only
    when that check passes, and ``verified`` stays false because FreeCAD
    itself did not run.
    """
    from pathlib import Path

    from .freecad_code import to_freecad
    code, q = _parametric_script(src, to_freecad, tol, **kw)
    Path(dst).write_text(code, encoding="utf-8")
    return {"output_path": dst, "parameters": _script_parameters(code), "check": q,
            "verified": q is not None}


def openscad_file(src: str, dst: str, tol: float | None = None, **kw) -> dict:
    """Write an editable parametric OpenSCAD script for a simple part.

    Raises ``mesh2cad.parametric.Unsupported`` when the part is outside the
    box/plate and straight-extrusion vocabulary, or when ``openscad`` is installed and the rendered STL
    does not match the mesh. If ``openscad`` is not on ``PATH`` the file is
    still written and ``verified`` is false.
    """
    from pathlib import Path

    from .openscad_code import to_openscad
    code, q = _parametric_script(src, to_openscad, tol, **kw)
    Path(dst).write_text(code, encoding="utf-8")
    return {"output_path": dst, "parameters": _script_parameters(code), "check": q,
            "verified": q is not None}
