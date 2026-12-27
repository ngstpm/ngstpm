"""Gamma with corners: the mesh of outline_mesh, order k + 1 on it, the pairing of two such meshes."""

from math import log2

import numpy as np
import pytest
from ngsolve import (BND, BilinearForm, CF, FacetFESpace, GridFunction, Integrate, L2, LinearForm, VectorL2, cos, dx,
                     grad, sin, specialcf, sqrt, x, y)

from ngstpm import (CurvePiece, Outline, ParametricCurve, boundary_ds, carry, equilateral_mesh, facet_set, interior_ds,
                    outline_mesh, pair, transfer_paths, universal_mesh, whole_mesh)
from ngstpm.corners import _angles

NAMES = ("south", "east", "north", "west")
GAMMA = "|".join(NAMES)


def bent_square(shift=(0.0, 0.0), turn=0.0):
    """The square (-0.7, 0.7)^2 with bent sides (angles at the corners between 60 and 120 degrees)."""
    corners = 0.7 * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    c, s = np.cos(turn), np.sin(turn)

    def piece(i):
        a, d = corners[i], corners[(i + 1) % 4] - corners[i]
        n = np.array([d[1], -d[0]]) * (0.13, -0.1, 0.08, 0.12)[i]
        q = lambda t: a[:, None] + np.outer(d, t) + np.outer(n, 4 * t * (1 - t))
        dq = lambda t: np.outer(d, np.ones_like(t)) + np.outer(n, 4 - 8 * t)
        ddq = lambda t: np.outer(n, -8 * np.ones_like(t))
        R = np.array([[c, -s], [s, c]])
        return CurvePiece(NAMES[i], lambda t: tuple(R @ q(t) + np.array(shift)[:, None]), lambda t: tuple(R @ dq(t)),
                          lambda t: tuple(R @ ddq(t)))
    return Outline([piece(i) for i in range(4)])


def background(h):
    return equilateral_mesh((-1.5, -1.5), (1.5, 1.5), h)


def test_outline():
    g = bent_square()
    X = np.array([[0, 0], [0.5, 0], [0.7, 0], [0, 1.2], [-0.69, -0.5]])
    assert (g.contains(X) == [True, True, False, False, True]).all()
    assert (np.sign(g.signed_distance(X)) == np.where(g.contains(X), -1, 1)).all()
    P, N = g.closest(np.array([[0.0, -1.5]]))
    assert N[0, 1] < -0.99 and abs(np.linalg.norm(N[0]) - 1) < 1e-14
    with pytest.raises(ValueError, match="counterclockwise"):
        Outline([CurvePiece(str(i), lambda t, a=a, b=b: (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
                 for i, (a, b) in enumerate((((0, 0), (0, 1)), ((0, 1), (1, 0)), ((1, 0), (0, 0))))])
    with pytest.raises(ValueError, match="outline_mesh"):
        universal_mesh(background(0.3), g)


@pytest.mark.parametrize("side", [1, 2])
def test_mesh(side):
    """In any position: every face on its piece, no triangle with faces on two pieces, no small angle."""
    rng, b = np.random.default_rng(1), background(0.17)
    for _ in range(25):
        g = bent_square(rng.uniform(-0.1, 0.1, 2), rng.uniform(0, 1.5))
        m, D = outline_mesh(b, g, side)
        X, T = m.ngmesh.Coordinates()[:, :2], m.ngmesh.Elements2D().NumPy()["nodes"][:, :3].astype(int) - 1
        assert _angles(X[T]).min() > 10 and D.NumSet() == m.ne
        assert set(m.GetBoundaries()) == set(NAMES) | (set() if side == 1 else {"bottom", "right", "top", "left"})
        pieces = {}
        for p in g.pieces:
            for el in m.Boundaries(p.name).Elements():
                ends = np.array([m[v].point for v in el.vertices])
                assert np.abs(ends - p.closest(ends)[0]).max() < 1e-12
                pieces.setdefault(m[el.edges[0]].elements[0].nr, set()).add(p.name)
        assert max(map(len, pieces.values())) == 1


def poisson(mesh, geo, k, u):
    """HDG, u = u on Gamma by transfer and on the rest of the boundary; the L2 errors of u and grad u."""
    D, gamma = whole_mesh(mesh), mesh.Boundaries(GAMMA)
    paths = transfer_paths(mesh, geo, D, order=k + 4, facets=gamma)
    outer = "bottom|right|top|left"
    fes = VectorL2(mesh, order=k) * L2(mesh, order=k) * FacetFESpace(mesh, order=k, dirichlet=outer)
    (q, uh, uhat), (r, v, mu) = fes.TnT()                                             # q = grad u
    n, dV, dS = specialcf.normal(2), dx, dx(element_boundary=True)
    a, f = BilinearForm(fes), LinearForm(fes)
    flux = q * n - (uh - uhat)
    a += (q * r - grad(uh) * r) * dV + (uh - uhat) * (r * n) * dS + q * grad(v) * dV - flux * v * dS
    a += flux * mu * interior_ds(mesh, D) + uhat.Transfer(paths, gradient=q) * mu * boundary_ds(mesh, D, gamma)
    f += -(u.Diff(x).Diff(x) + u.Diff(y).Diff(y)) * v * dx(bonus_intorder=4)
    exact = u.Replace({x: paths.target[0], y: paths.target[1]})
    f += exact * mu * boundary_ds(mesh, D, gamma, bonus_intorder=6)
    gf = GridFunction(fes)
    gf.components[2].Set(u, BND, definedon=mesh.Boundaries(outer))
    a.Assemble(), f.Assemble()
    gf.vec.data += a.mat.Inverse(fes.FreeDofs(), inverse="umfpack") * (f.vec - a.mat * gf.vec).Evaluate()
    e, d = gf.components[1] - u, gf.components[0] - CF((u.Diff(x), u.Diff(y)))
    return [sqrt(Integrate(c * dx(bonus_intorder=6), mesh)) for c in (e * e, d * d)]


@pytest.mark.parametrize("side", [1, 2])
@pytest.mark.parametrize("k", [1, 2, 3])
def test_order(k, side):
    """Order k + 1 for u and grad u: a straight polygon alone would give 2 and 1.5."""
    g, u = bent_square((0.03, 0.02), 0.2), sin(2 * x + 0.3) * cos(1.5 * y) + 0.2 * x
    a, b = (poisson(outline_mesh(background(h), g, side)[0], g, k, u) for h in (0.2, 0.1))
    assert all(log2(p / q) > k + 0.7 for p, q in zip(a, b))


def test_pair():
    """Two meshes that do not match: the segments cover Gamma once, x and x' end at the same point."""
    g = bent_square(turn=0.3)
    sides = [outline_mesh(background(h), g, i)[0] for i, h in ((1, 0.17), (2, 0.13))]
    I = pair(*(transfer_paths(m, g, whole_mesh(m), facets=facet_set(m, m.Boundaries(GAMMA))) for m in sides))
    faces = [sum(1 for _ in m.Boundaries(GAMMA).Elements()) for m in sides]
    assert I.nsegments == sum(faces) - 4                                                # both have the 4 corners


def test_carry_with_facets():
    """A polynomial is carried exactly to the mesh of a moved outline, beyond the old one too."""
    old, new = (outline_mesh(background(0.17), bent_square((s, 0)), 1)[0] for s in (0, 0.05))
    u, v = GridFunction(L2(old, order=2)), GridFunction(L2(new, order=2))
    f = 1 + x - 2 * y + x * y
    u.Set(f)
    carry(u, whole_mesh(old), v, whole_mesh(new), "polynomial", facets=old.Boundaries(GAMMA))
    assert sqrt(Integrate((v - f)**2, new)) < 1e-11


def test_thin_outline():
    """Thinner than one element: a valid mesh or an error, but no endless exchange of the same two edges."""
    P = np.array([[-0.73216, -0.15976], [0.84391, 0.11591], [0.83357, 0.17502], [-0.74250, -0.10066]])
    g = Outline([CurvePiece(n, lambda t, a=a, b=b: (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
                 for n, a, b in zip(NAMES, P, np.roll(P, -1, axis=0))])
    try:
        m, D = outline_mesh(background(0.17), g)
    except RuntimeError as e:
        assert "refine" in str(e)
    else:
        assert abs(Integrate(CF(1), m) - 1.6 * 0.06) < 1e-3


def test_negated_outline_swaps_the_sides():
    b, g = background(0.17), bent_square()
    for side in (1, 2):
        (m, _), (n, _) = outline_mesh(b, -g, side), outline_mesh(b, g, 3 - side)
        assert np.array_equal(m.ngmesh.Coordinates(), n.ngmesh.Coordinates())


def test_errors_point_to_the_right_call():
    b, g = background(0.17), bent_square()
    for geo in (ParametricCurve(lambda t: (np.cos(t), np.sin(t))), lambda X, Y: X * X + Y * Y - 1):
        with pytest.raises(ValueError, match="universal_mesh"):
            outline_mesh(b, geo)
    m, D = outline_mesh(b, g)
    for continuous in (False, True):
        with pytest.raises(ValueError, match="facets="):
            transfer_paths(m, g, D, continuous=continuous)
