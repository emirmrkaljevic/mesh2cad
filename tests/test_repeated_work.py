"""Work that must be done once per mesh, not once per face or region."""
import numpy as np
import pytest
import trimesh

from mesh2cad import brep, fit, segment as seg
from mesh2cad.fit import Cone, Cylinder, Sphere


def _labels(m, regions):
    label = -np.ones(len(m.faces), int)
    for i, r in enumerate(regions):
        label[r.faces] = i
    return label


@pytest.mark.parametrize("sections", [32, 256])
def test_mesh_is_hashed_a_few_times_whatever_its_size(sections):
    m = trimesh.creation.annulus(r_min=5, r_max=12, height=8, sections=sections)
    calls, check = [], m._cache._id_function
    m._cache._id_function = lambda: calls.append(1) or check()
    regions = seg.segment(m, 0.02)
    assert brep.build_planar(m, regions, 0.02) is not None
    assert len(calls) < 40


def test_change_made_before_the_call_is_seen():
    m = trimesh.creation.box((10, 10, 10))
    seg.segment(m, 0.01)
    m.vertices[m.vertices[:, 2] > 0, 2] = 20.0
    top = [r.surface.d for r in seg.segment(m, 0.01) if r.surface.normal[2] > 0.9]
    assert top == pytest.approx([20.0])


def test_loops_are_the_same_with_a_shared_edge_table():
    m = trimesh.creation.annulus(r_min=5, r_max=12, height=8, sections=48)
    label = _labels(m, seg.segment(m, 0.02))
    edges = brep._edge_faces(m)
    assert len(edges) == len(m.edges_unique)
    for rid in range(label.max() + 1):
        loops = brep._loops(m, label, rid)
        assert loops and loops == brep._loops(m, label, rid, edges)


def test_absorb_is_the_same_with_shared_distances():
    m = trimesh.creation.annulus(r_min=5, r_max=12, height=8, sections=96)
    nb = seg._neighbors(m)
    regions = seg.segment(m, 0.02)
    big = max(range(len(regions)), key=lambda i: len(regions[i].faces))
    r = regions[big]
    regions[big] = seg.Region(r.faces[::2], r.surface, r.area)
    regions.append(seg.Region(r.faces[1::2], None, r.area))
    shared = {}
    for _ in range(2):  # the second round finds every distance in place
        plain = seg._absorb(m, nb, regions, 0.02, match_normals=True)
        again = seg._absorb(m, nb, regions, 0.02, match_normals=True, dist=shared)
        assert [x.faces.tolist() for x in plain] == [x.faces.tolist() for x in again]
        assert len(plain[-1].faces) == 0
    assert shared


@pytest.mark.parametrize("refine, start, shape", [
    (fit.refine_cylinder, Cylinder(np.array([0, 0.02, 1.0]), np.zeros(3), 4.9), "cylinder"),
    (fit.refine_sphere, Sphere(np.array([0.1, 0, 0]), 4.9), "sphere"),
    (fit.refine_cone, Cone(np.array([0, 0, 0.1]), np.array([0, 0, 1.0]), 0.5), "cone"),
])
def test_same_refinement_is_solved_once(monkeypatch, refine, start, shape):
    import scipy.optimize
    rng = np.random.default_rng(3)
    a, h = rng.uniform(0, 2 * np.pi, 200), rng.uniform(1, 9, 200)
    if shape == "sphere":
        pts = rng.normal(size=(200, 3))
        pts *= 5 / np.linalg.norm(pts, axis=1)[:, None]
    else:
        rad = 5.0 if shape == "cylinder" else h * np.tan(0.55)
        pts = np.c_[rad * np.cos(a), rad * np.sin(a), h]
    calls, solve = [], scipy.optimize.least_squares
    monkeypatch.setattr(
        scipy.optimize, "least_squares", lambda *x, **k: calls.append(1) or solve(*x, **k)
    )
    one, two = refine(start, pts), refine(start, pts.copy())
    assert len(calls) == 1 and two is not one and repr(two) == repr(one)
    refine(start, pts + 1e-9)
    assert len(calls) == 2
