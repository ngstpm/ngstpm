"""Universal meshes (ngstpm.universal): the geometry of the fitted mesh, and order k + 1 on it."""

import sys
import warnings
from math import log2
from pathlib import Path

import numpy as np
import pytest
from ngsolve import CF, Integrate, atan2, cos, ds, dx, sqrt, x, y
from ngsolve.meshes import MakeStructured2DMesh

from ngstpm import (ParametricCurve, PointCloud, boundary_facets, equilateral_mesh, pair, transfer_paths,
                    universal_domains, universal_mesh)
from ngstpm.universal import _LevelSet, _min_angle

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import poisson_interface as one_mesh  # noqa: E402
import poisson_interface_two_meshes as two_meshes  # noqa: E402
import poisson_tpm  # noqa: E402
import poisson_universal as example  # noqa: E402


def radius(t, lib=np):
    return 1 + 0.12 * lib.cos(5 * t)


def flower_xy(t):
    return radius(t) * np.cos(t), radius(t) * np.sin(t)


def not_a_distance(X, Y):
    return X * X + Y * Y - (1 + 0.12 * cos(5 * atan2(Y, X)))**2


GEOMETRIES = {"curve": lambda: ParametricCurve(flower_xy), "level set": lambda: not_a_distance}


def background(maxh, L=1.5):
    return equilateral_mesh((-L, -L), (L, L), maxh)


def arrays(mesh):
    return mesh.ngmesh.Coordinates()[:, :2].copy(), mesh.ngmesh.Elements2D().NumPy()["nodes"][:, :3].astype(int) - 1


def marked(D):
    return np.array(list(D), dtype=bool)


def gamma_vertices(mesh, D):
    gamma = boundary_facets(mesh, D)[0]
    return np.unique([v.nr for f in mesh.facets if gamma[f.nr] for v in f.vertices])


@pytest.mark.parametrize("box", [((-1, -1), (1, 1)), ((0, 2), (3, 2.7))])
def test_equilateral_mesh(box):
    (x0, y0), (x1, y1) = box
    mesh = equilateral_mesh(*box, 0.1)
    P, T = arrays(mesh)
    a, b = P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]
    area = 0.5 * (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    assert (area > 0).all() and abs(area.sum() - (x1 - x0) * (y1 - y0)) < 1e-12
    inner = (np.abs(P[T][:, :, 0] - x0) > 1e-9).all(axis=1) & (np.abs(P[T][:, :, 0] - x1) > 1e-9).all(axis=1)
    assert _min_angle(P[T[inner]]) > 50
    for name, length in (("bottom", x1 - x0), ("top", x1 - x0), ("left", y1 - y0), ("right", y1 - y0)):
        assert abs(Integrate(CF(1) * ds(name), mesh) - length) < 1e-12


@pytest.mark.parametrize("geometry", GEOMETRIES)
@pytest.mark.parametrize("side", [1, 2])
def test_vertices_on_gamma_connectivity_unchanged(geometry, side):
    geo = GEOMETRIES[geometry]()
    old = background(0.1)
    P0, T0 = arrays(old)
    mesh, D = universal_mesh(old, geo, side)
    P, T = arrays(mesh)
    assert np.array_equal(T, T0) and np.array_equal(arrays(old)[0], P0)       # the argument is not changed
    V = gamma_vertices(mesh, D)
    assert np.abs(np.hypot(*P[V].T) - radius(np.arctan2(P[V, 1], P[V, 0]))).max() < 1e-11
    outside = np.hypot(*P0[V].T) >= radius(np.arctan2(P0[V, 1], P0[V, 0]))
    assert (outside if side == 1 else ~outside).all()                         # only vertices outside Omega are projected
    assert _min_angle(P[T[marked(D)]]) > 15


@pytest.mark.parametrize("side", [1, 2])
def test_level_set_and_curve_give_the_same_mesh(side):
    (m1, D1), (m2, D2) = (universal_mesh(background(0.2), g(), side) for g in GEOMETRIES.values())
    assert list(D1) == list(D2) and np.abs(arrays(m1)[0] - arrays(m2)[0]).max() < 1e-8


def test_vertices_already_on_gamma():
    """(0, 1) and (0, -1) are vertices of this mesh and on the flower: they stay, whatever the rounding of phi."""
    for geometry in GEOMETRIES.values():
        for side in (1, 2):
            old = background(0.2)
            mesh, D = universal_mesh(old, geometry(), side)
            P0, P = arrays(old)[0], arrays(mesh)[0]
            i = np.flatnonzero(np.abs(np.hypot(*P0.T) - radius(np.arctan2(P0[:, 1], P0[:, 0]))) < 1e-12)
            assert len(i) == 2 and np.abs(P[i] - P0[i]).max() < 1e-12
            assert np.isin(i, gamma_vertices(mesh, D)).all()


def test_negated_geometry_swaps_the_sides():
    geo = ParametricCurve(flower_xy)
    for a, b in ((geo, -geo), (not_a_distance, lambda X, Y: -not_a_distance(X, Y))):
        (m1, D1), (m2, D2) = universal_mesh(background(0.15), a, side=2), universal_mesh(background(0.15), b)
        assert list(D1) == list(D2) and np.abs(arrays(m1)[0] - arrays(m2)[0]).max() < 1e-10


def test_point_cloud():
    t = 2 * np.pi * np.arange(20000) / 20000
    mesh, D = universal_mesh(background(0.1), PointCloud(np.column_stack(flower_xy(t))))
    P, T = arrays(mesh)
    V = gamma_vertices(mesh, D)
    assert np.abs(np.hypot(*P[V].T) - radius(np.arctan2(P[V, 1], P[V, 0]))).max() < 1e-6
    assert _min_angle(P[T[marked(D)]]) > 15


def test_closest_point_of_a_level_set():
    curve = ParametricCurve(flower_xy)
    t, d = np.random.default_rng(0).uniform([0, -0.12], [2 * np.pi, 0.12], (100, 2)).T
    X = curve.point(t) + d[:, None] * curve.normal(t)
    P, N = _LevelSet(background(0.5), not_a_distance).closest(X)
    assert np.abs(P - curve.point(t)).max() < 1e-8 and np.abs(N - curve.normal(t)).max() < 1e-6


def test_length_of_the_paths_is_second_order():
    gap = []
    for maxh in (0.1, 0.05):
        mesh, D = universal_mesh(background(maxh), not_a_distance)
        P, _ = arrays(mesh)
        gamma = boundary_facets(mesh, D)[0]
        mid = np.array([P[[v.nr for v in f.vertices]].mean(axis=0) for f in mesh.facets if gamma[f.nr]])
        gap.append(np.linalg.norm(mid - ParametricCurve(flower_xy).closest(mid)[0], axis=1).max())
    assert log2(gap[0] / gap[1]) > 1.6


def test_shared_mesh_has_no_slivers():
    """universal_mesh alone leaves triangles outside D_h with three vertices on Gamma for some positions."""
    alone, shared = [], []
    for s in np.linspace(0, 0.1, 9):
        geo = ParametricCurve(lambda t: (s + flower_xy(t)[0], 0.37 * s + flower_xy(t)[1]))
        mesh, D = universal_mesh(background(0.1), geo)
        P, T = arrays(mesh)
        alone.append(_min_angle(P[T[~marked(D)]]))
        mesh, D1, D2 = universal_domains(background(0.1), geo)
        P, T = arrays(mesh)
        assert list(D2) == list(~D1)
        assert list(boundary_facets(mesh, D1)[0]) == list(boundary_facets(mesh, D2)[0])
        assert np.linalg.norm(P[V := gamma_vertices(mesh, D1)] - geo.closest(P[V])[0], axis=1).max() < 1e-11
        shared.append(min(_min_angle(P[T[marked(D)]]) for D in (D1, D2)))
    assert min(alone) < 5 and min(shared) > 15


def test_errors():
    disk = lambda X, Y: sqrt(X * X + Y * Y) - 1
    with pytest.raises(ValueError, match="does not cut"):
        universal_mesh(background(0.2, L=0.5), disk)
    with pytest.raises(ValueError, match="too close to the boundary"):
        universal_mesh(background(0.2, L=1.02), disk)
    with pytest.raises(ValueError, match="straight triangles"):
        universal_mesh(MakeStructured2DMesh(quads=True, nx=4, ny=4), lambda X, Y: disk(3 * X, 3 * Y))
    with pytest.raises(ValueError, match="side must be"):
        universal_mesh(background(0.2), disk, side=3)
    with warnings.catch_warnings(), pytest.raises(RuntimeError):              # radius 0.12, h = 1: not resolved
        warnings.simplefilter("ignore")
        universal_mesh(background(1.0, L=3), lambda X, Y: sqrt((X - 0.52)**2 + (Y + 0.43)**2) - 0.12)


def test_box_with_a_hole():
    """Gamma inside, the boundary of the background mesh bounds Omega too and does not move."""
    hole = poisson_tpm.GEOMETRIES["square with a hole"]
    mesh, D = universal_mesh(background(0.2, L=1.3), hole)
    area = Integrate(CF(1) * dx(definedonelements=D), mesh)
    assert abs(area - (2.6**2 - np.pi * 0.36)) < 0.03
    u = lambda X, Y: 1 + 2 * X - Y + X * Y
    _, uh, _ = poisson_tpm.solve(mesh, 2, CF(0), u, hole, inner=D)[0]
    assert sqrt(Integrate((uh - u(x, y))**2 * dx(definedonelements=D), mesh)) < 1e-10


@pytest.mark.parametrize("side", [1, 2])
@pytest.mark.parametrize("maxh", [0.2, 0.1, 0.05])
def test_annulus_with_a_polynomial_level_set(side, maxh):
    """Newton from a vertex away from both circles may end on the farther one; such a vertex must not move."""
    phi = lambda X, Y: (X * X + Y * Y - 0.25) * (X * X + Y * Y - 1)
    mesh, D = universal_mesh(background(maxh), phi, side)
    rho = np.hypot(*arrays(mesh)[0][gamma_vertices(mesh, D)].T)
    assert np.minimum(abs(rho - 0.5), abs(rho - 1)).max() < 1e-11 and rho.min() < 0.6 and rho.max() > 0.9
    P, T = arrays(mesh)
    assert _min_angle(P[T[marked(D)]]) > 10


@pytest.mark.parametrize("shared", [False, True])
def test_interface_reproduces_polynomials(shared):
    u1, u2 = (lambda X, Y: 1 + X * X - Y), (lambda X, Y: X * Y + 2 * Y * Y)
    k1, k2 = (lambda X, Y: CF(10.0)), (lambda X, Y: CF(1.0))
    q1, q2 = (lambda X, Y: -10 * CF((2 * X, -1))), (lambda X, Y: -CF((Y, X + 4 * Y)))
    data = (k1, k2, CF(-20), CF(-4), lambda X, Y: u1(X, Y) - u2(X, Y), lambda X, Y: q1(X, Y) - q2(X, Y), u2(x, y))
    phi = example.flower
    if shared:
        mesh1, D1, D2 = universal_domains(background(0.25), phi)
        mesh2 = mesh1
        sol = one_mesh.solve(mesh1, 2, phi, D1, D2, *data, outer=".*")
    else:
        (mesh1, D1), (mesh2, D2) = universal_mesh(background(0.25), phi), universal_mesh(background(0.2), phi, side=2)
        sol = two_meshes.solve(mesh1, mesh2, 2, phi, *data, D1=D1, D2=D2, outer=".*")
    for uh, qh, u, q, mesh, D in ((sol[1], sol[0], u1, q1, mesh1, D1), (sol[4], sol[3], u2, q2, mesh2, D2)):
        assert example.norms([(uh - u(x, y), mesh, D)]) < 1e-8 and example.norms([(qh - q(x, y), mesh, D)]) < 1e-7


def test_tau_scaled_with_kappa():
    """With tau = 1 on both sides the error of u at kappa_1 = 100 is about 100 times that at kappa_1 = 1."""
    u, _ = example.interface(0.2, 2, kappa=(1.0, 1.0))
    assert example.interface(0.2, 2, kappa=(100.0, 1.0))[0] < 2 * u


@pytest.mark.parametrize("problem", [example.dirichlet, example.interface])
@pytest.mark.parametrize("k", [1, 2, 3])
def test_order(problem, k):
    (u0, q0), (u1, q1) = (problem(maxh, k) for maxh in (0.15, 0.075))
    assert log2(u0 / u1) > k + 0.7 and log2(q0 / q1) > k + 0.7


@pytest.mark.parametrize("seed", range(4))
def test_two_meshes_pair_at_random_positions(seed):
    a, b, r = np.random.default_rng(seed).uniform([-0.2, -0.2, 0], [0.2, 0.2, 6])
    phi = lambda X, Y: sqrt((X - a)**2 + (Y - b)**2) - 1 - 0.12 * cos(5 * atan2(Y - b, X - a) + r)
    paths = []
    for side, maxh in ((1, 0.2), (2, 0.16)):
        mesh, D = universal_mesh(background(maxh, L=1.7), phi, side)
        paths.append(transfer_paths(mesh, phi, D))
    pair(*paths)
