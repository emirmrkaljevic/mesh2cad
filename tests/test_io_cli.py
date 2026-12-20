import json
import urllib.request
from pathlib import Path

import pytest

from mesh2cad import brep
from mesh2cad.cli import main
from mesh2cad.convert import convert_mesh
from mesh2cad.fit import fit_cylinder, fit_plane, fit_sphere, refine_sphere
from mesh2cad.io import add_noise
from parts import cube, to_mesh
import numpy as np
import trimesh


def test_fit_plane():
    rng = np.random.default_rng(0)
    p = np.c_[rng.uniform(-5, 5, (200, 2)), np.full(200, 3.0)]
    pl = fit_plane(p)
    assert abs(abs(pl.normal[2]) - 1) < 1e-9 and abs(abs(pl.d) - 3) < 1e-9


def test_fit_cylinder():
    t = np.linspace(0, 2 * np.pi, 100, endpoint=False)
    z = np.tile([0.0, 5.0], 50)
    pts = np.c_[2 + 4 * np.cos(t), -1 + 4 * np.sin(t), z]
    nrm = np.c_[np.cos(t), np.sin(t), np.zeros_like(t)]
    c = fit_cylinder(pts, nrm)
    assert abs(c.radius - 4) < 1e-6 and abs(abs(c.axis[2]) - 1) < 1e-6


def test_fit_sphere():
    rng = np.random.default_rng(0)
    phi = rng.uniform(0.2, 1.2, 300)
    th = rng.uniform(0, 2 * np.pi, 300)
    nrm = np.c_[np.sin(phi) * np.cos(th), np.sin(phi) * np.sin(th), np.cos(phi)]
    center = np.array([1.0, -2.0, 0.5])
    pts = center + 5.0 * nrm
    sph = refine_sphere(fit_sphere(pts, nrm), pts)
    assert np.linalg.norm(sph.center - center) < 1e-6
    assert abs(sph.radius - 5.0) < 1e-6
    assert sph.distance(pts).max() < 1e-6
    assert np.linalg.norm(sph.project(pts) - pts, axis=1).max() < 1e-6


def test_cli_convert(tmp_path):
    stl = tmp_path / "cube.stl"
    to_mesh(cube()).export(stl)
    out = tmp_path / "cube.step"
    rep = tmp_path / "r.json"
    assert main(["convert", str(stl), "-o", str(out), "--report", str(rep)]) == 0
    assert out.read_text().startswith("ISO-10303-21")
    r = json.loads(rep.read_text())
    assert r["output"]["faces"] == {"plane": 6} and r["output"]["valid_solid"]


def test_snap_sphere():
    from mesh2cad import brep
    from mesh2cad.fit import Sphere
    from mesh2cad.io import clean
    from mesh2cad.segment import segment
    from parts import spherical_dome
    m = clean(to_mesh(spherical_dome()))
    regs = segment(m, 0.01)
    assert any(isinstance(r.surface, Sphere) for r in regs)
    x = brep.snap_vertices(m, regs, 0.01)
    for r in regs:
        if isinstance(r.surface, Sphere):
            vs = np.unique(m.faces[r.faces])
            assert r.surface.distance(x[vs]).max() < 1e-5


def test_snap_and_fallback():
    from mesh2cad import brep
    from mesh2cad.convert import convert_mesh
    from mesh2cad.io import add_noise, clean
    from mesh2cad.segment import segment
    from parts import plate_with_hole
    m = clean(add_noise(to_mesh(cube()), 0.05))
    regs = segment(m, 0.05)
    x = brep.snap_vertices(m, regs, 0.05)
    import numpy as np
    for r in regs:
        if r.surface is None:
            continue
        vs = np.unique(m.faces[r.faces])
        assert r.surface.distance(x[vs]).max() < 1e-6
    ref = to_mesh(plate_with_hole())
    r = convert_mesh(ref, tol=0.01, cylinders=False, ref=ref).report
    assert r["method"] in ("faceted-hybrid", "faceted")
    assert r["output"]["valid_solid"]
    assert r["deviation"]["hausdorff"] < 0.5


def test_countersunk_default_tol_no_crash(tmp_path):
    """Regression (0.4.1): default --tol lost the countersink cone and the hybrid
    fallback segfaulted in UnifySameDomain. Now tighter tols are retried and
    unify only runs on valid shells."""
    from parts import countersunk_plate
    stl = tmp_path / "csk.stl"
    to_mesh(countersunk_plate()).export(stl)
    out = tmp_path / "csk.json"
    assert main(["convert", str(stl), "--report", str(out)]) == 0
    r = json.loads(out.read_text())
    assert r["method"] == "exact" and r["output"]["valid_solid"]
    assert r["output"]["faces"].get("cone") == 1
    # the loose tol on its own must still produce a valid solid via the guarded fallback
    assert main(["convert", str(stl), "--tol", "0.0504", "-o", str(tmp_path / "loose.step")]) == 0


def _step_volume(path):
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader
    reader = STEPControl_Reader()
    assert reader.ReadFile(str(path)) == IFSelect_RetDone
    reader.TransferRoots()
    return brep.signed_volume(reader.OneShape())


def _coarse_plate(points):
    """CAD tessellation of an 80x50x6 plate, holes of radius 3.3 mm."""
    import cadquery as cq
    import trimesh
    part = (cq.Workplane().box(80, 50, 6).faces(">Z").workplane()
            .pushPoints(points).hole(6.6))
    verts, faces = part.val().tessellate(0.1, 0.4)
    mesh = trimesh.Trimesh(np.array([p.toTuple() for p in verts]), np.array(faces), process=True)
    if len(mesh.faces) and (mesh.area_faces < 1e-12).any():
        mesh.update_faces(mesh.area_faces >= 1e-12)
        mesh.remove_unreferenced_vertices()
    return mesh


_GRID = [(-20.0, -12.0), (20.0, -12.0), (-20.0, 12.0), (20.0, 12.0)]
_ROW = [(-30.0, 0.0), (-10.0, 0.0), (10.0, 0.0), (30.0, 0.0)]


def test_clean_four_hole_plate_is_exact():
    ref = _coarse_plate(_GRID)
    res = convert_mesh(ref, ref=ref)
    report = res.report
    assert report["method"] == "exact"
    assert report["output"]["valid_solid"]
    assert report["output"]["faces"] == {"plane": 6, "cylinder": 4}
    radii = sorted(float(region.surface.radius) for region in res.regions
                   if getattr(region.surface, "kind", None) == "cylinder")
    assert radii == pytest.approx([3.3, 3.3, 3.3, 3.3], abs=1e-3)
    assert brep.signed_volume(res.shape) > 0


@pytest.mark.parametrize("points,seed", [(_GRID, 0), (_ROW, 1)])
def test_noisy_plate_is_not_written_inside_out(points, seed, tmp_path):
    """sigma 0.02 mm at tol 0.02 used to sew a hybrid about 6 mm off.

    One grid seed measured Hausdorff 6.038. One row seed sewed a negative
    volume. Both have to come back as an outward solid close to the mesh,
    and the STEP file has to agree.
    """
    ref = _coarse_plate(points)
    noisy = add_noise(ref, 0.02, seed=seed)
    res = convert_mesh(noisy, tol=0.02, ref=ref)
    report = res.report
    assert report["output"]["valid_solid"]
    assert report["method"] in ("exact", "faceted-hybrid", "faceted")
    assert report["deviation"]["hausdorff"] < 1.0
    assert report["volume_error_pct"] < 2.0
    signed = brep.signed_volume(res.shape)
    assert signed > 0.95 * abs(float(ref.volume))
    out = tmp_path / "plate.step"
    brep.write_step(res.shape, str(out))
    assert _step_volume(out) > 0.95 * abs(float(ref.volume))


def test_write_step_turns_an_inside_out_solid_outward(tmp_path):
    solid = convert_mesh(to_mesh(cube()), with_report=False).shape
    out = tmp_path / "cube.step"
    brep.write_step(solid.Reversed(), str(out))
    assert _step_volume(out) == pytest.approx(8000.0, rel=1e-6)


_PRUSA_PIN = "529e5ad6892ce3b25015b7cca7f0481b8335a76c"
_PRUSA_FACES = {
    "plug-aligner": {"plane": 14},
    "endstop-block": {"plane": 15, "cylinder": 2},
    "y-belt-idler": {"plane": 197, "cylinder": 6, "cone": 3},
    "y-belt-holder": {"plane": 210, "cylinder": 4},
    "y-motor-holder": {"plane": 396, "cylinder": 6, "cone": 2},
    "y-rod-holder": {"plane": 158, "cylinder": 8, "cone": 11},
}


def _prusa_stl(name):
    cache = Path(__file__).resolve().parents[1] / "benchmarks" / ".cache"
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{name}.stl"
    if path.is_file() and path.stat().st_size > 0:
        return path
    url = (
        "https://raw.githubusercontent.com/prusa3d/Original-Prusa-i3/"
        f"{_PRUSA_PIN}/Printed-Parts/STL/{name}.stl"
    )
    urllib.request.urlretrieve(url, path)
    return path


@pytest.mark.slow
@pytest.mark.parametrize("name", list(_PRUSA_FACES))
def test_prusa_step_stays_exact(name):
    from mesh2cad.io import load_mesh
    mesh = load_mesh(str(_prusa_stl(name)))
    report = convert_mesh(mesh).report
    assert report["method"] == "exact"
    assert report["output"]["valid_solid"]
    assert report["output"]["faces"] == _PRUSA_FACES[name]
    assert report["volume_error_pct"] < 1.0
    assert report["deviation"]["hausdorff"] < 0.5


_ONE_TRIANGLE = """solid a
facet normal 0 0 1
 outer loop
  vertex 0 0 0
  vertex 1 0 0
  vertex 0 1 0
 endloop
endfacet
endsolid a
"""


def _cube_stl(tmp_path):
    stl = tmp_path / "cube.stl"
    to_mesh(cube()).export(str(stl))
    return stl


def test_cli_missing_input_is_a_plain_error(tmp_path, capsys):
    assert main(["convert", str(tmp_path / "missing.stl"), "-o", str(tmp_path / "o.step")]) == 1
    err = capsys.readouterr().err
    assert "input file not found" in err and "Traceback" not in err
    assert main(["report", str(tmp_path / "missing.stl")]) == 1
    assert "input file not found" in capsys.readouterr().err


def test_cli_directory_input_is_a_plain_error(tmp_path, capsys):
    assert main(["convert", str(tmp_path), "-o", str(tmp_path / "o.step")]) == 1
    assert "input is not a file" in capsys.readouterr().err


def test_cli_unsupported_input_format(tmp_path, capsys):
    txt = tmp_path / "cube.txt"
    to_mesh(cube()).export(str(tmp_path / "cube.stl"))
    (tmp_path / "cube.stl").rename(txt)
    assert main(["convert", str(txt), "-o", str(tmp_path / "o.step")]) == 1
    assert "unsupported input format" in capsys.readouterr().err


def test_cli_mesh_without_triangles(tmp_path, capsys):
    empty = tmp_path / "empty.stl"
    empty.write_text("")
    assert main(["convert", str(empty), "-o", str(tmp_path / "o.step")]) == 1
    assert "mesh has no triangles" in capsys.readouterr().err
    assert main(["report", str(empty)]) == 1
    assert "mesh has no triangles" in capsys.readouterr().err
    assert not (tmp_path / "o.step").exists()


def test_cli_open_mesh_step_refusal_is_a_plain_error(tmp_path, capsys):
    one = tmp_path / "one.stl"
    one.write_text(_ONE_TRIANGLE)
    assert main(["convert", str(one), "-o", str(tmp_path / "one.step")]) == 1
    err = capsys.readouterr().err
    assert "STEP write refused" in err and "Traceback" not in err
    assert "holds no solid" in err


def test_cli_bad_output_paths(tmp_path, capsys):
    stl = _cube_stl(tmp_path)
    assert main(["convert", str(stl), "-o", str(tmp_path / "nope" / "o.step")]) == 1
    assert "output directory does not exist" in capsys.readouterr().err
    assert main(["convert", str(stl), "-o", str(tmp_path)]) == 1
    assert "output path is a directory" in capsys.readouterr().err
    assert main(["convert", str(stl), "-o", str(tmp_path / "o.step"),
                 "--report", str(tmp_path / "nope" / "r.json")]) == 1
    assert "output directory does not exist" in capsys.readouterr().err
    assert not (tmp_path / "o.step").exists()
    assert main(["convert", str(stl), "--cadquery", str(tmp_path / "nope" / "o.py")]) == 1
    assert "output directory does not exist" in capsys.readouterr().err


def test_cli_good_paths_still_write(tmp_path):
    stl = _cube_stl(tmp_path)
    assert main(["convert", str(stl), "-o", str(tmp_path / "o.step"),
                 "--report", str(tmp_path / "r.md")]) == 0
    assert (tmp_path / "o.step").stat().st_size > 0
    assert (tmp_path / "r.md").stat().st_size > 0


@pytest.mark.parametrize("tol", ["-1", "0", "nan", "inf"])
def test_cli_bad_tol_is_a_plain_error(tmp_path, capsys, tol):
    stl = _cube_stl(tmp_path)
    out = tmp_path / "o.step"
    assert main(["convert", str(stl), "--tol", tol, "-o", str(out)]) == 1
    err = capsys.readouterr().err
    assert "tolerance must be a positive number" in err and "Traceback" not in err
    assert not out.exists()
    assert main(["report", str(stl), "--tol", tol]) == 1
    assert "tolerance must be a positive number" in capsys.readouterr().err
    script = tmp_path / "o.py"
    assert main(["convert", str(stl), "--tol", tol, "--cadquery", str(script)]) == 1
    assert "tolerance must be a positive number" in capsys.readouterr().err
    assert not script.exists()


def test_positive_tol_still_converts(tmp_path):
    stl = _cube_stl(tmp_path)
    assert main(["convert", str(stl), "--tol", "0.01", "-o", str(tmp_path / "o.step")]) == 0
    assert (tmp_path / "o.step").stat().st_size > 0


def test_library_rejects_bad_tol():
    from mesh2cad.convert import check_tol
    check_tol(None)
    check_tol(0.1)
    for bad in (-0.5, 0.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="tolerance must be a positive number"):
            convert_mesh(to_mesh(cube()), tol=bad)


def test_cli_refuses_to_overwrite_the_input_mesh(tmp_path, capsys):
    stl = _cube_stl(tmp_path)
    before = stl.read_bytes()
    for flag in ("-o", "--report", "--cadquery", "--openscad", "--freecad"):
        assert main(["convert", str(stl), flag, str(stl)]) == 1
        err = capsys.readouterr().err
        assert "output path is the input mesh" in err and "Traceback" not in err
        assert stl.read_bytes() == before
    # a different spelling of the same file
    assert main(["convert", str(stl), "-o", str(tmp_path / "." / "cube.stl")]) == 1
    assert "output path is the input mesh" in capsys.readouterr().err
    link = tmp_path / "link.stl"
    link.symlink_to(stl)
    assert main(["convert", str(stl), "-o", str(link)]) == 1
    assert "output path is the input mesh" in capsys.readouterr().err
    assert stl.read_bytes() == before


def test_cli_checks_default_step_path_and_duplicate_outputs(tmp_path, capsys):
    stl = _cube_stl(tmp_path)
    default_step = tmp_path / "cube.step"
    default_step.mkdir()
    assert main(["convert", str(stl)]) == 1
    err = capsys.readouterr().err
    assert "output path is a directory" in err and "Traceback" not in err
    default_step.rmdir()

    same = tmp_path / "out.step"
    assert main(["convert", str(stl), "-o", str(same), "--report", str(same)]) == 1
    err = capsys.readouterr().err
    assert "two outputs point to the same file" in err and "Traceback" not in err
    assert not same.exists()

    script = tmp_path / "part.py"
    assert main(["convert", str(stl), "--cadquery", str(script), "--openscad", str(script)]) == 1
    err = capsys.readouterr().err
    assert "two outputs point to the same file" in err and "Traceback" not in err
    assert not script.exists()


def test_cli_script_writers_refuse_mesh_or_step_paths(tmp_path, capsys):
    stl = _cube_stl(tmp_path)
    step = tmp_path / "keep.step"
    step.write_text("ISO-10303-21;")
    for flag in ("--cadquery", "--openscad", "--freecad"):
        for target, suffix in ((step, ".step"), (tmp_path / "out.stl", ".stl"), (tmp_path / "out.STP", ".stp")):
            assert main(["convert", str(stl), flag, str(target)]) == 1
            err = capsys.readouterr().err
            assert f"script output cannot be a {suffix} file" in err and "Traceback" not in err
    assert step.read_text() == "ISO-10303-21;"
    assert not (tmp_path / "out.stl").exists()
    assert not (tmp_path / "out.STP").exists()


def test_convert_json_stdout_is_plain_json(tmp_path, capsys):
    stl = _cube_stl(tmp_path)
    assert main(["convert", str(stl), "-o", str(tmp_path / "cube.step"), "--json"]) == 0
    out = capsys.readouterr()
    report = json.loads(out.out)
    assert report["output"]["faces"] == {"plane": 6}
    assert "Statistics on Transfer" not in out.out
    assert "Statistics on Transfer" not in out.err


def test_convert_prints_no_step_transfer_banner(tmp_path, capsys):
    stl = _cube_stl(tmp_path)
    assert main(["convert", str(stl), "-o", str(tmp_path / "cube.step")]) == 0
    out = capsys.readouterr()
    assert out.out.startswith("wrote ")
    assert "Statistics on Transfer" not in out.err


def _box_with_missing_face(tmp_path):
    """A closed box with a few faces removed, so it cannot bound a solid."""
    mesh = trimesh.creation.box((40, 30, 6)).subdivide().subdivide()
    mesh.update_faces(np.arange(len(mesh.faces)) >= 6)
    mesh.remove_unreferenced_vertices()
    assert not mesh.is_watertight
    stl = tmp_path / "open_box.stl"
    mesh.export(str(stl))
    return stl


def test_open_mesh_that_sews_to_a_shell_is_not_written_as_a_solid(tmp_path, capsys):
    stl = _box_with_missing_face(tmp_path)
    out = tmp_path / "open_box.step"
    assert main(["convert", str(stl), "-o", str(out)]) == 1
    err = capsys.readouterr().err
    assert "STEP write refused" in err and "Traceback" not in err
    assert "not a valid solid" in err
    assert not out.exists()


def test_report_does_not_call_an_open_shell_a_valid_solid(tmp_path, capsys):
    stl = _box_with_missing_face(tmp_path)
    assert main(["report", str(stl), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["input"]["watertight"] is False
    assert report["output"]["valid_solid"] is False


def test_two_separate_bodies_still_write_step(tmp_path):
    a = to_mesh(cube())
    b = a.copy()
    b.apply_translation((40.0, 0.0, 0.0))
    stl = tmp_path / "two.stl"
    trimesh.util.concatenate([a, b]).export(str(stl))
    out = tmp_path / "two.step"
    assert main(["convert", str(stl), "-o", str(out)]) == 0
    assert out.read_text().count("MANIFOLD_SOLID_BREP") == 2


def test_cli_convert_refuses_non_step_output_path(tmp_path, capsys):
    stl = _cube_stl(tmp_path)
    script = tmp_path / "keep.py"
    script.write_text("# keep\n")
    for target in (script, tmp_path / "other.stl", tmp_path / "out.txt"):
        assert main(["convert", str(stl), "-o", str(target)]) == 1
        err = capsys.readouterr().err
        assert "STEP output must be a .step or .stp file" in err and "Traceback" not in err
    assert script.read_text() == "# keep\n"
    assert not (tmp_path / "other.stl").exists()
    assert not (tmp_path / "out.txt").exists()
    stp = tmp_path / "ok.STP"
    assert main(["convert", str(stl), "-o", str(stp)]) == 0
    assert stp.exists() and "ISO-10303-21;" in stp.read_text()


def test_cli_report_flag_checks_suffix_and_requires_step_output(tmp_path, capsys):
    stl = _cube_stl(tmp_path)
    step = tmp_path / "out.step"
    bad_rep = tmp_path / "rep.stl"
    assert main(["convert", str(stl), "-o", str(step), "--report", str(bad_rep)]) == 1
    err = capsys.readouterr().err
    assert "report output must be a .json or .md file" in err and "Traceback" not in err
    assert not step.exists() and not bad_rep.exists()

    script = tmp_path / "box.py"
    rep = tmp_path / "rep.json"
    assert main(["convert", str(stl), "--cadquery", str(script), "--report", str(rep)]) == 1
    err = capsys.readouterr().err
    assert "--report needs STEP output" in err and "Traceback" not in err
    assert not script.exists() and not rep.exists()

    assert main(["convert", str(stl), "--cadquery", str(script), "-o", str(step), "--report", str(rep)]) == 0
    assert script.exists() and step.exists() and json.loads(rep.read_text())["output"]["valid_solid"] is True


def test_cli_convert_json_with_script_flags(tmp_path, capsys):
    stl = _cube_stl(tmp_path)
    cq = tmp_path / "cube.py"
    assert main(["convert", str(stl), "--cadquery", str(cq), "--json"]) == 0
    single = json.loads(capsys.readouterr().out)
    assert single["output_path"] == str(cq)
    assert set(single["parameters"]) >= {"base_x", "base_y", "base_t"}
    assert "check" in single

    scad = tmp_path / "cube.scad"
    assert main(["convert", str(stl), "--cadquery", str(cq), "--openscad", str(scad), "--json"]) == 0
    multi = json.loads(capsys.readouterr().out)
    assert set(multi["scripts"]) == {"cadquery", "openscad"}
    assert multi["scripts"]["openscad"]["output_path"] == str(scad)

    step = tmp_path / "cube.step"
    assert main(["convert", str(stl), "--cadquery", str(cq), "-o", str(step), "--json"]) == 0
    both = json.loads(capsys.readouterr().out)
    assert both["output"]["valid_solid"] is True
    assert both["scripts"]["cadquery"]["output_path"] == str(cq)


def test_cli_loads_input_mesh_once(tmp_path, monkeypatch):
    import mesh2cad.io as io_mod
    stl = _cube_stl(tmp_path)
    real = io_mod.load_mesh
    calls = 0

    def counted(path):
        nonlocal calls
        calls += 1
        return real(path)

    monkeypatch.setattr(io_mod, "load_mesh", counted)
    assert main(["convert", str(stl), "-o", str(tmp_path / "once.step")]) == 0
    assert calls == 1
    calls = 0
    assert main(["report", str(stl)]) == 0
    assert calls == 1
    calls = 0
    assert main(["convert", str(stl), "--cadquery", str(tmp_path / "once.py"),
                 "--openscad", str(tmp_path / "once.scad"),
                 "-o", str(tmp_path / "both.step")]) == 0
    assert calls == 1


def test_cli_script_writers_refuse_mismatched_script_suffixes(tmp_path, capsys):
    stl = _cube_stl(tmp_path)
    keep_scad = tmp_path / "keep.scad"
    keep_scad.write_text("// keep\n")
    assert main(["convert", str(stl), "--cadquery", str(keep_scad)]) == 1
    assert "cadquery output cannot be a .scad file" in capsys.readouterr().err
    assert keep_scad.read_text() == "// keep\n"

    assert main(["convert", str(stl), "--openscad", str(tmp_path / "out.py")]) == 1
    assert "openscad output cannot be a .py file" in capsys.readouterr().err
    assert not (tmp_path / "out.py").exists()

    assert main(["convert", str(stl), "--freecad", str(tmp_path / "out.scad")]) == 1
    assert "freecad output cannot be a .scad file" in capsys.readouterr().err
    assert not (tmp_path / "out.scad").exists()
