"""carry (ngstpm.remesh): exactness on polynomials, stability, conservation, and the p-Laplacian on a moving disk."""

import sys
from math import log2
from pathlib import Path

import numpy as np
import pytest
from ngsolve import (CF, H1, L2, FacetFESpace, GridFunction, InnerProduct, Integrate, VectorL2, dx, sin,
                     sqrt, x, y)
from ngsolve.meshes import MakeStructured2DMesh

from ngstpm import ParametricCurve, carry, equilateral_mesh, on_gamma, restrict, snapped_domains, universal_mesh, values

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import p_laplacian_tpm as example  # noqa: E402

BACKGROUND = equilateral_mesh((-0.25, -0.25), (1.25, 1.25), 1 / 16)


def disk(cx, cy, R=0.35):
    return ParametricCurve(lambda t: (cx + R * np.cos(t), cy + R * np.sin(t)))


OLD, NEW = disk(0.41, 0.43), disk(0.44, 0.45)


def norm(e, mesh, D):
    return sqrt(Integrate(InnerProduct(e, e) * dx(definedonelements=D, bonus_intorder=8), mesh))


@pytest.fixture(scope="module")
def meshes():
    other = equilateral_mesh((-0.3, -0.2), (1.2, 1.3), 1 / 13)
    return universal_mesh(BACKGROUND, OLD), {"moved": universal_mesh(BACKGROUND, NEW), "other": universal_mesh(other, NEW)}


def polynomial(k):
    return lambda X, Y: (X - 0.3)**k + 2 * Y * X**(k - 1) + 1


@pytest.mark.parametrize("which", ["moved", "other"])
@pytest.mark.parametrize("k", [1, 2, 3])
@pytest.mark.parametrize("outside", ["polynomial", "transfer"])
def test_exact_on_polynomials(meshes, which, k, outside):
    (m0, D0), (m1, D1) = meshes[0], meshes[1][which]
    p = polynomial(k)
    u, new = GridFunction(restrict(L2(m0, order=k), D0)), GridFunction(restrict(L2(m1, order=k), D1))
    u.Set(p(x, y), definedonelements=D0)
    extra = {}
    if outside == "transfer":
        q = GridFunction(restrict(VectorL2(m0, order=k), D0))
        q.Set(CF((p(x, y).Diff(x), p(x, y).Diff(y))), definedonelements=D0)
        extra = dict(gradient=q, data=lambda Y: p(Y[:, 0], Y[:, 1]))
    uncovered = carry(u, D0, new, D1, outside, gamma=OLD, **extra)
    assert uncovered.max() > 0.1                                  # there is something to continue
    assert norm(new - p(x, y), m1, D1) < 1e-12


@pytest.mark.parametrize("which", ["moved", "other"])
@pytest.mark.parametrize("space", [L2, VectorL2])
def test_zero_extension_is_a_projection(meshes, which, space):
    """Random data: the norm does not grow, and the integral over the common part is kept."""
    (m0, D0), (m1, D1) = meshes[0], meshes[1][which]
    u, new = GridFunction(restrict(space(m0, order=2), D0)), GridFunction(restrict(space(m1, order=2), D1))
    u.vec.FV().NumPy()[:] = np.random.default_rng(0).normal(size=len(u.vec))
    uncovered = carry(u, D0, new, D1)
    assert norm(new, m1, D1) < norm(u, m0, D0)
    back = GridFunction(u.space)
    carry(new, D1, back, D0)                                      # (P u, v) = (u, P v), P the zero extension
    a = Integrate(InnerProduct(back, u) * dx(definedonelements=D0), m0)
    assert a == pytest.approx(norm(new, m1, D1)**2, rel=1e-11)
    area = lambda m, D: Integrate(CF(1) * dx(definedonelements=D), m)
    ne = Integrate(CF(1) * dx(definedonelements=D1), m1, element_wise=True).NumPy()
    assert 0 < uncovered @ ne < area(m1, D1)


def test_unchanged_mesh_is_a_copy(meshes):
    (m0, D0) = meshes[0]
    u = GridFunction(restrict(L2(m0, order=3), D0))
    u.vec.FV().NumPy()[:] = np.random.default_rng(1).normal(size=len(u.vec))
    new = GridFunction(u.space)
    assert carry(u, D0, new, D0).max() == 0
    assert np.abs(new.vec.FV().NumPy() - u.vec.FV().NumPy()).max() < 1e-12


def test_order_of_the_extension(meshes):
    """The transfer from Gamma continues a smooth field to order k + 1."""
    f = lambda X, Y, lib: lib.sin(4 * X) * lib.cos(3 * Y)
    import ngsolve
    errors = []
    for h in (1 / 12, 1 / 24):
        m0, D0 = universal_mesh(equilateral_mesh((-0.25, -0.25), (1.25, 1.25), h), OLD)
        m1, D1 = universal_mesh(equilateral_mesh((-0.25, -0.25), (1.25, 1.25), h), disk(0.41 + h / 2, 0.43))
        u, q = GridFunction(restrict(L2(m0, order=2), D0)), GridFunction(restrict(VectorL2(m0, order=2), D0))
        uex = f(x, y, ngsolve)
        u.Set(uex, definedonelements=D0)
        q.Set(CF((uex.Diff(x), uex.Diff(y))), definedonelements=D0)
        new = GridFunction(restrict(L2(m1, order=2), D1))
        carry(u, D0, new, D1, "transfer", gamma=OLD, gradient=q, data=lambda Y: f(Y[:, 0], Y[:, 1], np))
        errors.append(norm(new - uex, m1, D1))
    assert log2(errors[0] / errors[1]) > 2.7


def test_arguments(meshes):
    (m0, D0), (m1, D1) = meshes[0], meshes[1]["moved"]
    u, new = GridFunction(restrict(L2(m0, order=1), D0)), GridFunction(restrict(L2(m1, order=1), D1))
    with pytest.raises(ValueError, match="needs the old Gamma"):
        carry(u, D0, new, D1, "transfer", gradient=u)
    with pytest.raises(ValueError, match="gradient"):
        carry(u, D0, new, D1, "transfer", gamma=OLD)
    with pytest.raises(ValueError, match="outside"):
        carry(u, D0, new, D1, "nothing")


# the p-Laplacian. expected: the code of the paper runs (plap_moving.py, plap_moving_dr.py), same disk, h and steps, on
# another background mesh. On the same one "euler", "zero" and "dr" agree in all printed digits; "euler", "transfer"
# differs by 0.2 %, because that code extends by zero in the first step.

@pytest.mark.parametrize("p, k", [(3.0, 1), (3.0, 2), (4.0, 1)])
def test_p_laplacian_steady(p, k):
    e = [example.steady_errors(h, k, p) for h in (1 / 8, 1 / 16, 1 / 32)]
    for i in (0, 1):
        assert log2(e[1][i] / e[2][i]) > k + 0.75


@pytest.mark.parametrize("scheme, outside, expected", [("euler", "zero", (1.557e-3, 7.905e-4)),
                                                       ("euler", "transfer", (1.592e-3, 7.958e-4)),
                                                       ("dr", "transfer", (2.381e-3, 8.891e-4))])
def test_p_laplacian_moving_disk(scheme, outside, expected):
    e = [example.moving_error(1 / 12, 2, steps, scheme=scheme, outside=outside) for steps in (4, 8)]
    assert e == pytest.approx(expected, rel=0.02)


def test_p_laplacian_splitting_on_a_fixed_disk():
    """First order in time, and the same limit as without splitting."""
    dr = [example.moving_error(1 / 12, 2, steps, way=0, scheme="dr") for steps in (4, 8)]
    assert log2(dr[0] / dr[1]) > 0.8


@pytest.mark.parametrize("which", ["moved", "other"])
@pytest.mark.parametrize("side", [1, 2])
@pytest.mark.parametrize("vector", [False, True])
def test_from_the_trace_exact_on_polynomials(which, side, vector):
    """outside="transfer" from uhat on the old Gamma_h, for either side of Gamma and vector fields."""
    k = 2
    other = equilateral_mesh((-0.3, -0.2), (1.2, 1.3), 1 / 13) if which == "other" and side == 1 else BACKGROUND
    (m0, D0), (m1, D1) = universal_mesh(BACKGROUND, OLD, side), universal_mesh(other, NEW, side)
    p = [polynomial(k)(x, y), x * y - 2 * y**2]
    p, space = (CF(tuple(p)), VectorL2) if vector else (p[0], L2)
    grad = CF(tuple(p[i].Diff(v) for i in range(2) for v in (x, y))) if vector else CF((p.Diff(x), p.Diff(y)))
    u, uhat = GridFunction(space(m0, order=k)), GridFunction(FacetFESpace(m0, order=k)**2 if vector else FacetFESpace(m0, order=k))
    q, new = GridFunction(L2(m0, order=k)**4 if vector else VectorL2(m0, order=k)), GridFunction(space(m1, order=k))
    u.Set(p)
    if vector:
        for i in range(2):
            uhat.components[i].Set(p[i], dual=True)
        for i in range(4):
            q.components[i].Set(grad[i])
    else:
        uhat.Set(p, dual=True), q.Set(grad)
    uncovered = carry(u, D0, new, D1, "transfer", gradient=q, trace=uhat)
    assert uncovered.max() > 0.1
    assert norm(new - p, m1, D1) < 1e-12


def test_trace_replaces_gamma(meshes):
    (m0, D0), (m1, D1) = meshes[0], meshes[1]["moved"]
    u, new, q = GridFunction(L2(m0, order=1)), GridFunction(L2(m1, order=1)), GridFunction(VectorL2(m0, order=1))
    uhat = GridFunction(FacetFESpace(m0, order=1))
    with pytest.raises(ValueError, match="trace"):
        carry(u, D0, new, D1, "transfer", gradient=q, trace=uhat, gamma=OLD)


def test_shift_exact_on_polynomials():
    """new(x) = old(x - d(x)): exact for d affine on each element, and for d quadratic inside one old polynomial."""
    m0, D0 = universal_mesh(BACKGROUND, OLD)
    m1, D1 = universal_mesh(BACKGROUND, NEW)
    p = polynomial(2)
    u, new = GridFunction(L2(m0, order=2)), GridFunction(L2(m1, order=2))
    u.Set(p(x, y))
    d = GridFunction(H1(m1, order=1)**2)                          # takes the new Gamma back to the old one, continuous
    d.Set(CF((0.03 + 0.1 * (x - 0.44), 0.02 - 0.2 * (y - 0.45))))
    d.components[0].vec.FV().NumPy()[:] += 0.003 * np.random.default_rng(0).uniform(-1, 1, len(d.components[0].vec))
    uncovered = carry(u, D0, new, D1, "polynomial", shift=d)
    assert 0 < uncovered.max()                                    # the shifted D_1 is not inside the old one
    exact = GridFunction(L2(m1, order=2))
    exact.Set(p(x - d[0], y - d[1]))
    assert norm(new - exact, m1, D1) < 1e-12
    q = GridFunction(VectorL2(m1, order=2))
    q.Set(CF((0.03 + 0.2 * (x - 0.4)**2, 0.02 - 0.1 * x * y)))
    carry(u, D0, new, D1, "polynomial", shift=q)
    r = p(x - q[0], y - q[1])
    P = GridFunction(L2(m1, order=2))
    P.Set(r, bonus_intorder=4)
    assert norm(new - P, m1, D1) < 1e-6                           # the rule of carry is of degree 4, r of degree 4


def test_values_and_on_gamma():
    m0, D0 = universal_mesh(BACKGROUND, OLD)
    p = polynomial(3)
    u, g, uhat = GridFunction(L2(m0, order=3)), GridFunction(VectorL2(m0, order=2)), GridFunction(FacetFESpace(m0, order=3))
    u.Set(p(x, y)), g.Set(CF((p(x, y).Diff(x), p(x, y).Diff(y)))), uhat.Set(p(x, y), dual=True)
    t = np.linspace(0, 2 * np.pi, 50)
    X = np.column_stack((0.41 + 0.35 * np.cos(t), 0.43 + 0.35 * np.sin(t)))
    for v in (values(u, D0, X), on_gamma(X, D0, uhat, g)):
        assert abs(v[:, 0] - p(X[:, 0], X[:, 1])).max() < 1e-12


def test_whole_space_is_zero_outside():
    (m0, D0), (m1, D1) = universal_mesh(BACKGROUND, OLD), universal_mesh(BACKGROUND, NEW)
    u, new = GridFunction(VectorL2(m0, order=1)), GridFunction(VectorL2(m1, order=1))
    u.Set(CF((1, x)))
    carry(u, D0, new, D1)
    assert np.isfinite(new.vec.FV().NumPy()).all() and norm(new, m1, ~D1) == 0


def test_level_set_and_curve_agree():
    """gamma= as a level set. Only the triangles beyond the old Gamma need a closest point (one near the centre of the
    disk has none that Newton finds)."""
    mesh = equilateral_mesh((-1.5, -1.5), (1.5, 1.5), 0.25)
    old, new = disk(0, 0, 0.9), disk(0, 0, 1.0)
    (m0, D0), (m1, D1) = universal_mesh(mesh, old), universal_mesh(mesh, new)
    p = polynomial(2)(x, y)
    u, v = GridFunction(L2(m0, order=2)), GridFunction(L2(m1, order=2))
    u.Set(p)
    for gamma in (old, lambda X, Y: sqrt(X * X + Y * Y) - 0.9):
        assert carry(u, D0, v, D1, "polynomial", gamma=gamma).max() > 0.1
        assert norm(v - p, m1, D1) < 1e-12


def test_degenerate_triangles_outside_D():
    """snapped_domains leaves triangles without area between its two sides."""
    mesh = MakeStructured2DMesh(quads=False, nx=16, ny=16, mapping=lambda a, b: (3 * a - 1.5, 3 * b - 1.5))
    m0, D0, _ = snapped_domains(mesh, lambda X, Y: sqrt(X * X + Y * Y) - 0.9)
    V = m0.ngmesh.Coordinates()[m0.ngmesh.Elements2D().NumPy()["nodes"][:, :3].astype(int) - 1, :2]
    area = abs((V[:, 1, 0] - V[:, 0, 0]) * (V[:, 2, 1] - V[:, 0, 1]) - (V[:, 1, 1] - V[:, 0, 1]) * (V[:, 2, 0] - V[:, 0, 0]))
    assert area.min() < 1e-14
    m1, D1 = universal_mesh(equilateral_mesh((-1.5, -1.5), (1.5, 1.5), 0.2),
                            ParametricCurve(lambda t: (0.7 * np.cos(t), 0.7 * np.sin(t))))
    u, new = GridFunction(L2(m0, order=1)), GridFunction(L2(m1, order=1))
    u.Set(1 + x - 2 * y)
    carry(u, D0, new, D1)
    assert norm(new - (1 + x - 2 * y), m1, D1) < 1e-12
    assert values(u, D0, np.array([[0.1, 0.2]]))[0, 0] == pytest.approx(0.7)


def test_flux_and_data_as_elsewhere():
    """gradient=-q_h and data=g(X, Y), as for Transfer and g(*p.target); no D for the whole mesh; points as a list."""
    (m0, D0), (m1, D1) = universal_mesh(BACKGROUND, OLD), universal_mesh(BACKGROUND, NEW)
    p = polynomial(2)
    u, q, new = GridFunction(L2(m0, order=2)), GridFunction(VectorL2(m0, order=1)), GridFunction(L2(m1, order=2))
    uhat = GridFunction(FacetFESpace(m0, order=2))
    u.Set(p(x, y)), q.Set(CF((-p(x, y).Diff(x), -p(x, y).Diff(y)))), uhat.Set(p(x, y), dual=True)
    for extra in (dict(gamma=OLD, data=p), dict(trace=uhat)):
        carry(u, D0, new, D1, "transfer", gradient=-q, **extra)
        assert norm(new - p(x, y), m1, D1) < 1e-12
    carry(u, None, new, None)
    assert norm(new - p(x, y), m1, D1) < 1e-12
    X = [[0.4, 0.4], [0.76, 0.43]]
    for v in (values(u, None, X), on_gamma(X, D0, uhat, -q)):
        assert v[:, 0] == pytest.approx([p(*P) for P in X])


def test_vector_gradient_as_cf():
    (m0, D0), (m1, D1) = universal_mesh(BACKGROUND, OLD), universal_mesh(BACKGROUND, NEW)
    p = CF((1 + x * y, x - y**2))
    u, uhat, new = GridFunction(VectorL2(m0, order=2)), GridFunction(FacetFESpace(m0, order=2)**2), GridFunction(VectorL2(m1, order=2))
    u.Set(p)
    for i in (0, 1):
        uhat.components[i].Set(p[i], dual=True)
    grad = CF((y, x, 1, -2 * y), dims=(2, 2))
    carry(u, D0, new, D1, "transfer", gradient=grad, trace=uhat)
    assert norm(new - p, m1, D1) < 1e-12
