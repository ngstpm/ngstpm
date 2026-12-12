"""The measures of the extended elements: X.dgap and X.dx (plan step 3).

Reference: numpy, with the L2 basis of an element K expanded in monomials (as
HDG/reports/assets/tpm-neumann-robust/ext.py::ElemBasis) and evaluated at the
points and signed weights of X.gap_quad."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest
from ngsolve import (
    CF, COUPLING_TYPE, TRIG, VOL, BilinearForm, ElementId, FacetFESpace, GridFunction, Integrate, IntegrationRule,
    L2, LinearForm, VectorL2, div, dx, exp, grad, sin, specialcf, x, y,
)

from ngstpm import extended_elements, restrict, transfer_paths, unfitted_domain
from test_extended_geometry import deep, level_set, paths

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from poisson_tpm import background_mesh  # noqa: E402

R = 0.6                                 # circle in (-1.3, 1.3)^2, as tests/test_extended_geometry.py


@pytest.fixture(scope="module")
def setup():
    mesh = background_mesh(0.05)
    inner = unfitted_domain(mesh, level_set("circle", R))[0]
    return mesh, inner, {k: extended_elements(paths(mesh, inner, "circle", "closest"), order=k) for k in (1, 2, 3)}


def mono(Z, k):
    return np.array([Z[:, 0] ** a * Z[:, 1] ** b for a in range(k + 1) for b in range(k + 1 - a)]).T


def dmono_x(Z, k, s):
    return np.array([a * Z[:, 0] ** max(a - 1, 0) * Z[:, 1] ** b / s for a in range(k + 1) for b in range(k + 1 - a)]).T


def dmono_y(Z, k, s):
    return np.array([b * Z[:, 0] ** a * Z[:, 1] ** max(b - 1, 0) / s for a in range(k + 1) for b in range(k + 1 - a)]).T


class Basis:
    """The L2 basis of K as monomials of (x - c) / s; the rule of K (points, weights)."""

    def __init__(self, mesh, V, K, k):
        eid = ElementId(VOL, K)
        fe, tr = V.GetFE(eid), mesh.GetTrafo(eid)
        P, W, F = [], [], []
        for ip in IntegrationRule(TRIG, 2 * k + 2):
            mip = tr(ip.point[0], ip.point[1])
            P.append(np.array(mip.point))
            W.append(ip.weight * abs(np.linalg.det(np.array(mip.jacobi))))
            F.append(np.array(fe.CalcShape(ip.point[0], ip.point[1])))
        self.P, self.W, F = np.array(P), np.array(W), np.array(F)
        XV = np.array([mesh.vertices[v.nr].point for v in mesh[eid].vertices])
        self.c, self.s, self.k = XV.mean(0), max(np.linalg.norm(XV[i] - XV[j]) for i in range(3) for j in range(i)), k
        M = mono((self.P - self.c) / self.s, k)
        self.C = np.linalg.solve(M.T @ (self.W[:, None] * M), M.T @ (self.W[:, None] * F))
        assert np.abs(M @ self.C - F).max() < 1e-12

    def val(self, P):
        return mono((P - self.c) / self.s, self.k) @ self.C

    def dx(self, P):
        return dmono_x((P - self.c) / self.s, self.k, self.s) @ self.C

    def dy(self, P):
        return dmono_y((P - self.c) / self.s, self.k, self.s) @ self.C


def gap_points(X, K):
    """Points and signed weights of the gap regions of the facets owned by K."""
    q = [X.gap_quad(i)[:2] for i in np.flatnonzero(X.owner == K)]
    return np.vstack([P for P, _ in q]), np.concatenate([w for _, w in q])


def block(mat, dofs):
    """The block mat[dofs, dofs] of an NGSolve sparse matrix (rows: test, columns: trial)."""
    r, c, v = (np.asarray(a) for a in mat.COO())
    pos = {d: i for i, d in enumerate(dofs)}
    B = np.zeros((len(dofs), len(dofs)))
    for i, j, a in zip(r, c, v):
        if i in pos and j in pos:
            B[pos[i], pos[j]] += a
    return B


def widest(X):
    """The boundary element of the facet with the largest gap area."""
    return int(X.owner[np.argmax([abs(X.gap_quad(i)[1].sum()) for i in range(len(X.facet_nr))])])


def test_1_integrate_gives_the_gap_area_and_the_area_of_the_domain(setup):
    mesh, inner, Xs = setup
    X = Xs[2]
    gap = sum(X.gap_quad(i)[1].sum() for i in range(len(X.facet_nr)))
    exact = 2.6 ** 2 - math.pi * R ** 2
    assert abs(Integrate(CF(1) * X.dgap, mesh) - gap) < 1e-13
    assert abs(Integrate(CF(1) * dx(definedonelements=X.D_h), mesh) + Integrate(CF(1) * X.dgap, mesh) - exact) < 1e-10
    assert abs(Integrate(CF(1) * X.dx, mesh) - exact) < 1e-10
    assert (X.D_h & ~inner).NumSet() == 0 and (inner & ~X.D_h).NumSet() == 0


@pytest.mark.parametrize("k", [1, 2, 3])
def test_2_one_extended_element_matches_the_monomial_reference(setup, k):
    """Mass u*v and the non-symmetric grad(u)[0]*v on K + its gaps (rows: test v)."""
    mesh, _, Xs = setup
    X = Xs[k]
    V = L2(mesh, order=k)
    u, v = V.TnT()
    K = widest(X)
    B = Basis(mesh, V, K, k)
    P, W = gap_points(X, K)
    dofs = list(V.GetDofNrs(ElementId(VOL, K)))
    PK, PG = B.val(B.P), B.val(P)
    mass = PK.T @ (B.W[:, None] * PK) + PG.T @ (W[:, None] * PG)
    deriv = PK.T @ (B.W[:, None] * B.dx(B.P)) + PG.T @ (W[:, None] * B.dx(P))
    for cf, ref in ((u * v, mass), (grad(u)[0] * v, deriv)):
        a = BilinearForm(V)
        a += cf * X.dx
        a.Assemble()
        assert np.abs(block(a.mat, dofs) - ref).max() < 1e-11
    assert abs(W.sum()) > 1e-4             # the gaps of K are not negligible


def test_3_linear_form_with_a_non_polynomial_f(setup):
    """f*v*X.dgap on every boundary element: the same points to 1e-12, a finer rule
    (twice the points in xi and in s, geometry_order fixed) to 1e-10."""
    mesh, _, Xs = setup
    k = 2
    X = Xs[k]
    fine = extended_elements(paths(mesh, X.D_h, "circle", "closest"), order=k)
    fine.nxi, fine.ns = 2 * X.nxi, 2 * X.ns
    f_np = lambda P: np.exp(P[:, 0]) * np.sin(2 * P[:, 1])
    V = L2(mesh, order=k)
    v = V.TestFunction()
    lf = LinearForm(V)
    lf += exp(x) * sin(2 * y) * v * X.dgap
    lf.Assemble()
    vec = lf.vec.FV().NumPy()
    err_same = err_fine = 0.0
    seen = []
    for K in sorted(set(X.owner.tolist())):
        B = Basis(mesh, V, K, k)
        dofs = list(V.GetDofNrs(ElementId(VOL, K)))
        seen += dofs
        for Y, attr in ((X, "same"), (fine, "fine")):
            P, W = gap_points(Y, K)
            e = np.abs(vec[dofs] - B.val(P).T @ (W * f_np(P))).max()
            if attr == "same":
                err_same = max(err_same, e)
            else:
                err_fine = max(err_fine, e)
    rest = np.delete(vec, seen)
    print(f"linear form: same points {err_same:.2e}, finer rule {err_fine:.2e}")
    assert not rest.any()
    assert err_same < 1e-12 and err_fine < 1e-10
    both = LinearForm(V)                   # X.dx = dx on D_h + X.dgap, in a LinearForm too
    both += exp(x) * sin(2 * y) * v * X.dx(bonus_intorder=2)
    both.Assemble()
    vol = LinearForm(V)
    vol += exp(x) * sin(2 * y) * v * dx(definedonelements=X.D_h, bonus_intorder=2)
    vol.Assemble()
    assert np.abs(both.vec.FV().NumPy() - vol.vec.FV().NumPy() - vec).max() < 1e-15


@pytest.mark.parametrize("k", [1, 3])
def test_4_a_grid_function_is_the_polynomial_of_its_element(setup, k):
    """gf = a polynomial of degree k on the boundary elements, 0 elsewhere: at the gap
    points (which lie in other elements) it is K's polynomial."""
    mesh, _, Xs = setup
    X = Xs[k]
    p_np = lambda P: 0.3 + 0.7 * P[:, 0] - 0.4 * P[:, 1] + (k >= 3) * (0.5 * P[:, 0] ** 3 - 0.2 * P[:, 0] * P[:, 1] ** 2)
    gf = GridFunction(L2(mesh, order=k))
    gf.Set(0.3 + 0.7 * x - 0.4 * y + (k >= 3) * (0.5 * x ** 3 - 0.2 * x * y ** 2), definedonelements=X.elements)
    q = [X.gap_quad(i)[:2] for i in range(len(X.facet_nr))]
    ref = sum(W @ p_np(P) for P, W in q)
    assert abs(Integrate(gf * X.dgap, mesh) - ref) < 1e-13
    assert abs(Integrate(gf * X.dgap, mesh)) > 1e-3


def test_5_condense_needs_global_dofs_on_the_extended_elements(setup):
    mesh, _, Xs = setup
    k = 2
    X = Xs[k]
    V = L2(mesh, order=k)
    u, v = V.TnT()
    cf = u * v + grad(u)[0] * v
    a = BilinearForm(V, condense=True)
    a += cf * X.dx
    with pytest.raises(Exception, match="element-local"):
        a.Assemble()
    dofs = sorted({d for K in np.flatnonzero(X.elements) for d in V.GetDofNrs(ElementId(VOL, int(K)))})
    for d in dofs:
        V.SetCouplingType(d, COUPLING_TYPE.INTERFACE_DOF)
    mats = []
    for condense in (False, True):
        a = BilinearForm(V, condense=condense)
        a += cf * X.dx
        a.Assemble()
        r, c, val = (np.asarray(t) for t in a.mat.COO())
        sel = np.isin(r, dofs) & np.isin(c, dofs) & (val != 0)
        mats.append({(i, j): w for i, j, w in zip(r[sel], c[sel], val[sel])})
    assert mats[0].keys() == mats[1].keys() and len(mats[0]) > len(dofs)
    assert max(abs(mats[0][key] - mats[1][key]) for key in mats[0]) < 1e-15


def test_5b_condense_refuses_hidden_dofs_on_the_extended_elements(setup):
    mesh, _, Xs = setup
    X = Xs[2]
    V = L2(mesh, order=2)
    u, v = V.TnT()
    for K in np.flatnonzero(X.elements):
        for d in V.GetDofNrs(ElementId(VOL, int(K))):
            V.SetCouplingType(d, COUPLING_TYPE.HIDDEN_DOF)
    a = BilinearForm(V, condense=True)
    a += u * v * X.dx
    with pytest.raises(Exception, match="element-local or hidden"):
        a.Assemble()


def test_6_normal_and_extrapolate_raise(setup):
    mesh, _, Xs = setup
    X = Xs[1]
    V = L2(mesh, order=1)
    u, v = V.TnT()
    with pytest.raises(Exception, match="normal"):
        Integrate(specialcf.normal(2)[0] * X.dgap, mesh)
    a = BilinearForm(V)
    with pytest.raises(Exception, match="Extrapolate"):
        a += u.Extrapolate() * v * X.dgap


def test_7_a_fold_raises_at_measure_creation_unless_allowed():
    mesh = background_mesh(0.2)
    inner = deep(mesh, unfitted_domain(mesh, level_set("flower", 0.6))[0], 2)      # as test_extended_geometry::test_5
    X = extended_elements(paths(mesh, inner, "flower", "closest", 0.6), order=1, pieces=2)
    for measure in ("dgap", "dx"):
        with pytest.raises(RuntimeError, match="fold"):
            getattr(X, measure)
    X = extended_elements(paths(mesh, inner, "flower", "closest", 0.6), order=1, pieces=2, allow_folds=True)
    gap = sum(X.gap_quad(i)[1].sum() for i in range(len(X.facet_nr)))
    assert abs(Integrate(CF(1) * X.dgap, mesh) - gap) < 1e-13


def test_8_poisson_compound_space_on_the_flower():
    """Flower, h = 0.1, the real transfer_paths output (one element with two facets on
    Gamma_h): q*r - u*div(r) - q*grad(v) and f*v (f non-polynomial) on X.dx in
    restrict(VectorL2) * restrict(L2) * restrict(FacetFESpace), against the monomial
    reference on the two-facet element and an ordinary boundary element."""
    k, bonus = 2, 10
    mesh = background_mesh(0.1)
    phi = level_set("flower", R)
    inner = unfitted_domain(mesh, phi)[0]
    X = extended_elements(transfer_paths(mesh, phi, inner), order=k)
    two = X.check().two_facet_elements
    assert len(two) == 1 and np.sum(X.owner == two[0]) == 2
    count = np.bincount(X.owner)
    one = max((K for K in set(X.owner.tolist()) if count[K] == 1), key=lambda K: abs(gap_points(X, K)[1].sum()))
    fes = restrict(VectorL2(mesh, order=k), inner) * restrict(L2(mesh, order=k), inner) \
        * restrict(FacetFESpace(mesh, order=k), inner)
    (q, u, _), (r, v, _) = fes.TnT()
    a = BilinearForm(fes)
    a += q * r * X.dx - u * div(r) * X.dx - q * grad(v) * X.dx
    a.Assemble()
    lf = LinearForm(fes)
    lf += exp(x) * sin(2 * y) * v * X.dx(bonus_intorder=bonus)
    lf.Assemble()
    f_np = lambda P: np.exp(P[:, 0]) * np.sin(2 * P[:, 1])
    V = L2(mesh, order=k)
    err_a = err_f = 0.0
    for K in (two[0], one):
        B = Basis(mesh, V, K, k)
        P, W = gap_points(X, K)
        PP, WW = np.vstack([B.P, P]), np.concatenate([B.W, W])       # K's rule and its gaps
        phi_, gx, gy = B.val(PP), B.dx(PP), B.dy(PP)
        n = phi_.shape[1]
        ip = lambda f, g: f.T @ (WW[:, None] * g)                    # rows f (test), columns g (trial)
        ref = np.zeros((3 * n, 3 * n))                               # q_x, q_y, u
        ref[:n, :n] = ref[n:2 * n, n:2 * n] = ip(phi_, phi_)         # q*r
        ref[:n, 2 * n:], ref[n:2 * n, 2 * n:] = -ip(gx, phi_), -ip(gy, phi_)   # -u*div(r)
        ref[2 * n:, :n], ref[2 * n:, n:2 * n] = -ip(gx, phi_), -ip(gy, phi_)   # -q*grad(v)
        dofs = list(fes.GetDofNrs(ElementId(VOL, int(K))))
        assert len(dofs) > 3 * n                                     # q, u, then the facet dofs
        A = block(a.mat, dofs)
        err_a = max(err_a, np.abs(A[:3 * n, :3 * n] - ref).max(), np.abs(A[3 * n:]).max(), np.abs(A[:, 3 * n:]).max())
        hi = IntegrationRule(TRIG, 2 * k + 2 * bonus)                # K's part, a finer rule
        tr = mesh.GetTrafo(ElementId(VOL, int(K)))
        PK = np.array([tr(*ip_.point[:2]).point for ip_ in hi])
        WK = np.array([ip_.weight * abs(np.linalg.det(np.array(tr(*ip_.point[:2]).jacobi))) for ip_ in hi])
        fref = B.val(PK).T @ (WK * f_np(PK)) + B.val(P).T @ (W * f_np(P))
        vec = lf.vec.FV().NumPy()[dofs]
        err_f = max(err_f, np.abs(vec[2 * n:3 * n] - fref).max(), np.abs(vec[:2 * n]).max(), np.abs(vec[3 * n:]).max())
    print(f"flower compound: bilinear {err_a:.2e}, linear {err_f:.2e}")
    assert err_a < 1e-11 and err_f < 1e-11


def test_9_folded_gap_regions_use_the_signed_weights():
    """The fold mesh of test_7 with allow_folds=True: mass and grad(u)[0]*v on X.dx match
    the reference with the signed weights of gap_quad, not with |w|."""
    k = 1
    mesh = background_mesh(0.2)
    inner = deep(mesh, unfitted_domain(mesh, level_set("flower", 0.6))[0], 2)
    X = extended_elements(paths(mesh, inner, "flower", "closest", 0.6), order=k, pieces=2, allow_folds=True)
    K = max(set(X.owner.tolist()), key=lambda K: np.sum(gap_points(X, K)[1] < 0))
    V = L2(mesh, order=k)
    B = Basis(mesh, V, K, k)
    P, W = gap_points(X, K)
    assert (W < 0).any()
    dofs = list(V.GetDofNrs(ElementId(VOL, K)))
    PK, PG = B.val(B.P), B.val(P)
    err, gap_abs = 0.0, np.inf
    for cf, G in ((lambda u, v: u * v, PG), (lambda u, v: grad(u)[0] * v, B.dx(P))):
        GK = PK if G is PG else B.dx(B.P)
        ref = PK.T @ (B.W[:, None] * GK) + PG.T @ (W[:, None] * G)
        ref_abs = PK.T @ (B.W[:, None] * GK) + PG.T @ (np.abs(W)[:, None] * G)
        u, v = V.TnT()
        a = BilinearForm(V)
        a += cf(u, v) * X.dx
        a.Assemble()
        A = block(a.mat, dofs)
        err, gap_abs = max(err, np.abs(A - ref).max()), min(gap_abs, np.abs(A - ref_abs).max())
    print(f"folded: signed {err:.2e}, |w| would differ by {gap_abs:.2e}")
    assert err < 1e-11 and gap_abs > 1e-6
