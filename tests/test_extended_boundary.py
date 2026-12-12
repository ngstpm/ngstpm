"""The boundary measures of the extended elements: X.dGamma, X.nu (plan step 4).

Reference: numpy, with the L2 basis of an element expanded in monomials (as
HDG/reports/assets/tpm-neumann-robust/ext.py::ElemBasis, tests/test_extended_measures.py::Basis)
and evaluated at the points of X.gamma_quad."""

import math

import numpy as np
import pytest
from ngsolve import (
    CF, VOL, BilinearForm, ElementId, Integrate, L2, LinearForm, TaskManager, VectorL2, dx, exp, sin, sqrt, x, y,
)

from ngstpm import extended_elements, unfitted_domain
from test_extended_geometry import level_set, paths
from test_extended_measures import Basis, block, background_mesh

R, H = 0.6, 0.05                        # circle in (-1.3, 1.3)^2, as tests/test_extended_geometry.py


@pytest.fixture(scope="module")
def circle():
    mesh = background_mesh(H)
    inner = unfitted_domain(mesh, level_set("circle", R))[0]
    return mesh, {k: extended_elements(paths(mesh, inner, "circle", "closest"), order=k) for k in (1, 2, 3)}


def gamma_points(X, K):
    """Points, dl and unit normals of the pieces Gamma_F of the facets owned by K."""
    q = [X.gamma_quad(i) for i in np.flatnonzero(X.owner == K)]
    return (np.vstack([P for P, _, _ in q]), np.concatenate([dl for _, _, dl in q]),
            np.vstack([N / dl[:, None] for _, N, dl in q]))


def longest(X):
    """The boundary element with the longest pieces Gamma_F."""
    return int(max(set(X.owner.tolist()), key=lambda K: gamma_points(X, K)[1].sum()))


@pytest.mark.parametrize("k", [1, 2, 3])
def test_1_length_of_gamma_and_the_closed_curve(circle, k):
    """h = 0.05, m = k + 3: Integrate(1 * X.dGamma) = 2 pi R; int X.nu dGamma = 0 (closed curve)."""
    mesh, Xs = circle
    X = Xs[k]
    length = Integrate(CF(1) * X.dGamma, mesh)
    total = [Integrate(X.nu[i] * X.dGamma, mesh) for i in (0, 1)]
    print(f"k={k}: length - 2 pi R = {length - 2 * math.pi * R:.2e}, int nu = {total[0]:.1e}, {total[1]:.1e}")
    assert abs(length - 2 * math.pi * R) < 1e-10
    assert max(abs(t) for t in total) < 1e-13


@pytest.mark.parametrize("k", [1, 2, 3])
def test_2_nu_is_the_normal_of_the_circle_into_the_hole(circle, k):
    """X.nu = -x/|x| (out of the domain, into the hole) to the geometry accuracy: the
    curve X_F interpolates Gamma at degree m = k + 3, so its normal is O(h^m) off.
    Measured at h = 0.05: 9.2e-07, 4.2e-08, 7.2e-10 for k = 1, 2, 3 (0.15, 0.13, 0.05
    times h^m); asserted < h^m. Through the CF: int X.nu . n_exact dGamma = length - O(h^2m)."""
    mesh, Xs = circle
    X = Xs[k]
    err = 0.0
    for i in range(len(X.facet_nr)):
        P, N, dl = X.gamma_quad(i)
        err = max(err, np.abs(N / dl[:, None] + P / np.linalg.norm(P, axis=1)[:, None]).max())
    length = Integrate(CF(1) * X.dGamma, mesh)
    along = Integrate(X.nu * CF((-x, -y)) / sqrt(x * x + y * y) * X.dGamma, mesh)
    print(f"k={k}: |nu - n_exact| max {err:.2e} (h^m = {H ** X.m:.2e}), int nu.n_exact - length {along - length:.1e}")
    assert err < H ** X.m
    assert abs(along - length) < 1e-12


@pytest.mark.parametrize("k", [1, 2, 3])
def test_3_bilinear_forms_match_the_monomial_reference(circle, k):
    """u*v*X.dGamma on L2 and (q*X.nu)*(r*X.nu)*X.dGamma on VectorL2, on the boundary
    element with the longest Gamma_F (rows: test functions)."""
    mesh, Xs = circle
    X = Xs[k]
    K = longest(X)
    P, dl, nu = gamma_points(X, K)
    V, W = L2(mesh, order=k), VectorL2(mesh, order=k)
    B = Basis(mesh, V, K, k)
    phi = B.val(P)
    n = phi.shape[1]
    mass = phi.T @ (dl[:, None] * phi)
    ref = np.zeros((2 * n, 2 * n))                 # VectorL2 dofs: x components, then y
    for d in (0, 1):
        for e in (0, 1):
            ref[d * n:(d + 1) * n, e * n:(e + 1) * n] = phi.T @ ((dl * nu[:, d] * nu[:, e])[:, None] * phi)
    err = 0.0
    for space, cf, R_ in ((V, lambda u, v: u * v, mass), (W, lambda q, r: (q * X.nu) * (r * X.nu), ref)):
        u, v = space.TnT()
        a = BilinearForm(space)
        a += cf(u, v) * X.dGamma
        a.Assemble()
        dofs = list(space.GetDofNrs(ElementId(VOL, K)))
        err = max(err, np.abs(block(a.mat, dofs) - R_).max())
    print(f"k={k}: bilinear forms on Gamma_F, max error {err:.2e}")
    assert err < 1e-11


def test_4_linear_form_with_a_non_polynomial_g(circle):
    """g*(r*X.nu)*X.dGamma, g = exp(x) sin(2y), k = 2, on every boundary element."""
    mesh, Xs = circle
    k = 2
    X = Xs[k]
    W = VectorL2(mesh, order=k)
    r = W.TestFunction()
    lf = LinearForm(W)
    lf += exp(x) * sin(2 * y) * (r * X.nu) * X.dGamma
    lf.Assemble()
    vec = lf.vec.FV().NumPy()
    V = L2(mesh, order=k)
    err, seen = 0.0, []
    for K in sorted(set(X.owner.tolist())):
        P, dl, nu = gamma_points(X, K)
        phi = Basis(mesh, V, K, k).val(P)
        g = np.exp(P[:, 0]) * np.sin(2 * P[:, 1]) * dl
        dofs = list(W.GetDofNrs(ElementId(VOL, K)))
        seen += dofs
        err = max(err, np.abs(vec[dofs] - np.concatenate([phi.T @ (g * nu[:, 0]), phi.T @ (g * nu[:, 1])])).max())
    print(f"linear form on Gamma_F: max error {err:.2e}")
    assert err < 1e-12 and not np.delete(vec, seen).any()


def test_5_nu_raises_outside_dgamma(circle):
    mesh, Xs = circle
    X = Xs[1]
    V = L2(mesh, order=1)
    u, v = V.TnT()
    for measure in (dx, X.dgap, X.dx):
        with pytest.raises(Exception, match=r"X.nu is defined only under X.dGamma"):
            Integrate(X.nu[0] * measure, mesh)
    a = BilinearForm(V)
    a += X.nu[0] * u * v * dx
    with pytest.raises(Exception, match=r"X.nu is defined only under X.dGamma"):
        a.Assemble()
    a = BilinearForm(V)
    a += X.nu[0] * u * v * X.dgap
    with pytest.raises(Exception, match=r"X.nu is defined only under X.dGamma"):
        a.Assemble()
    lf = LinearForm(V)
    lf += X.nu[1] * v * dx
    with pytest.raises(Exception, match=r"X.nu is defined only under X.dGamma"):
        lf.Assemble()


def test_6_identical_with_task_manager(circle):
    mesh, Xs = circle
    k = 2
    X = Xs[k]
    W = VectorL2(mesh, order=k)
    q, r = W.TnT()
    out = []
    for tm in (False, True):
        a, lf = BilinearForm(W), LinearForm(W)
        a += (q * X.nu) * (r * X.nu) * X.dGamma + q * r * X.dGamma
        lf += exp(x) * (r * X.nu) * X.dGamma
        if tm:
            with TaskManager():
                a.Assemble()
                lf.Assemble()
                s = Integrate(exp(y) * X.nu[0] * X.dGamma, mesh)
        else:
            a.Assemble()
            lf.Assemble()
            s = Integrate(exp(y) * X.nu[0] * X.dGamma, mesh)
        out.append((np.asarray(a.mat.COO()[2]), lf.vec.FV().NumPy().copy(), s))
    assert np.array_equal(out[0][0], out[1][0]) and np.array_equal(out[0][1], out[1][1]) and out[0][2] == out[1][2]
    assert np.abs(out[0][0]).max() > 0 and np.abs(out[0][1]).max() > 0
