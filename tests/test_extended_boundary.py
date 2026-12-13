"""The boundary measures of the extended elements: X.dGamma, X.nu (plan step 4) and
X.dS, X.nS, X.a, X.b, X.avg, X.jump (plan step 5).

Reference: numpy, with the L2 basis of an element expanded in monomials (as
HDG/reports/assets/tpm-neumann-robust/ext.py::ElemBasis, tests/test_extended_measures.py::Basis)
and evaluated at the points of X.gamma_quad and X.side_quad."""

import math

import numpy as np
import pytest
from ngsolve import (
    CF, COUPLING_TYPE, H1, VOL, BilinearForm, ElementId, FacetFESpace, GridFunction, InnerProduct, Integrate, L2,
    LinearForm, MatrixValued, TaskManager, VectorL2, cos, dx, exp, grad, sin, specialcf, sqrt, x, y,
)

from ngstpm import extended_elements, restrict, transfer_paths, unfitted_domain
from test_extended_geometry import level_set, paths
from test_extended_measures import Basis, block, background_mesh

R, H = 0.6, 0.05                        # circle in (-1.3, 1.3)^2, as tests/test_extended_geometry.py


@pytest.fixture(scope="module")
def circle():
    mesh = background_mesh(H)
    inner = unfitted_domain(mesh, level_set("circle", R))[0]
    return mesh, {k: extended_elements(paths(mesh, inner, "circle", "closest"), order=k) for k in (1, 2, 3)}


@pytest.fixture(scope="module")
def flower():
    """Flower, h = 0.1, the real transfer_paths output (quasi-normal; one element with two
    facets on Gamma_h, as tests/test_extended_measures.py::test_8)."""
    mesh = background_mesh(0.1)
    phi = level_set("flower", R)
    inner = unfitted_domain(mesh, phi)[0]
    p = transfer_paths(mesh, phi, inner)
    return mesh, {k: extended_elements(p, order=k) for k in (1, 2, 3)}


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


# ------------------------------------------------------------------ sides ----
def poisson_space(mesh, X, k):
    return restrict(VectorL2(mesh, order=k), X.D_h) * restrict(L2(mesh, order=k), X.D_h) \
        * restrict(FacetFESpace(mesh, order=k), X.D_h)


def fields(fes, K, n):
    """The dofs of q_x, q_y, u on element K of the Poisson compound space (q, u, uhat)."""
    d = list(fes.GetDofNrs(ElementId(VOL, int(K))))
    assert len(d) > 3 * n
    return {"qx": d[:n], "qy": d[n:2 * n], "u": d[2 * n:3 * n]}


# Forms on the sides, as (cf(X, (q, u), (r, v)), terms, detects); a term (wt, ft, wp, fp, c(nS))
# is c(nS) * int phi_{wt, ft} phi_{wp, fp} with test (row) on element wt (0: a, 1: b), field ft,
# trial (column) on element wp, field fp. detects: the wrong orientations (a, b exchanged:
# "swap"; nS reversed: "flip"; both) that change the form, so that the test must see them.
SIDE_FORMS = {
    "a(u) b(v)": (lambda X, Q, T: X.a(Q[1]) * X.b(T[1]), [(1, "u", 0, "u", lambda n: 1.0)], ("swap", "both")),
    "jump(u) jump(v)": (lambda X, Q, T: X.jump(Q[1]) * X.jump(T[1]),
                        [(wt, "u", wp, "u", lambda n, s=(1 - 2 * wt) * (1 - 2 * wp): s) for wt in (0, 1) for wp in (0, 1)],
                        ()),
    "(jump(q).nS)(avg(r).nS)": (lambda X, Q, T: (X.jump(Q[0]) * X.nS) * (X.avg(T[0]) * X.nS),
                                [(wt, "q" + "xy"[d], wp, "q" + "xy"[e], lambda n, d=d, e=e, s=0.5 * (1 - 2 * wp): s * n[d] * n[e])
                                 for wt in (0, 1) for wp in (0, 1) for d in (0, 1) for e in (0, 1)],
                                ("swap", "both")),
    "a(u)(b(r).nS)": (lambda X, Q, T: X.a(Q[1]) * (X.b(T[0]) * X.nS),
                      [(1, "q" + "xy"[d], 0, "u", lambda n, d=d: n[d]) for d in (0, 1)], ("swap", "flip", "both")),
}


def side_reference(X, mesh, fes, k, terms, sel, swap=False, flip=False):
    """The matrix of a side form on the dofs sel (rows: test), summed over all sides;
    swap: the roles of a and b exchanged; flip: nS reversed."""
    V = L2(mesh, order=k)
    bases, pos = {}, {d: i for i, d in enumerate(sel)}
    M = np.zeros((len(sel), len(sel)))
    for j in range(len(X.sides)):
        P, w, nS, _ = X.side_quad(j)
        E = (int(X.sides[j]["a"]), int(X.sides[j]["b"]))
        if swap:
            E = E[::-1]
        if flip:
            nS = -nS
        if not any(d in pos for K in E for d in fes.GetDofNrs(ElementId(VOL, K))):
            continue
        for K in E:
            if K not in bases:
                bases[K] = Basis(mesh, V, K, k)
        vals = [bases[K].val(P) for K in E]
        n = vals[0].shape[1]
        for wt, ft, wp, fp, c in terms:
            blk = c(nS) * vals[wt].T @ (w[:, None] * vals[wp])
            rows, cols = fields(fes, E[wt], n)[ft], fields(fes, E[wp], n)[fp]
            for r_, row in enumerate(rows):
                if row in pos:
                    for c_, col in enumerate(cols):
                        if col in pos:
                            M[pos[row], pos[col]] += blk[r_, c_]
    return M


def chosen_sides(X):
    """Several sides spread over Gamma_h."""
    return sorted({int(j) for j in np.linspace(0, len(X.sides) - 1, 4).round()})


@pytest.mark.parametrize("geometry", ["circle", "flower"])
def test_7_total_side_length(request, geometry):
    """Integrate(1 * X.dS) = the sum of the path lengths at the vertices of Gamma_h with a
    side (two facets of different elements, path of positive length)."""
    mesh, Xs = request.getfixturevalue(geometry)
    X = Xs[2]
    v = X.vertices
    has = (v["nfacet"] == 2) & (v["owners"][:, 0] != v["owners"][:, 1]) & (np.linalg.norm(v["d"], axis=1) > 0)
    ref = np.linalg.norm(v["d"][has], axis=1).sum()
    total = Integrate(CF(1) * X.dS, mesh)
    print(f"{geometry}: {has.sum()} sides, total length {total:.6f}, error {total - ref:.1e}")
    assert has.sum() == len(X.sides) and abs(total - ref) < 1e-13


@pytest.mark.parametrize("k", [1, 2, 3])
@pytest.mark.parametrize("geometry", ["circle", "flower"])
def test_8_side_forms_match_the_monomial_reference(request, geometry, k):
    """Poisson compound space (q, u, uhat): the forms of SIDE_FORMS on the dofs of the two
    elements of several sides. The references with a and b exchanged, with nS reversed, or
    both, must NOT match the forms whose integrand they change (see SIDE_FORMS: detects);
    every one of the three is detected by some form."""
    mesh, Xs = request.getfixturevalue(geometry)
    X = Xs[k]
    fes = poisson_space(mesh, X, k)
    (q, u, _), (r, v, _) = fes.TnT()
    sel = sorted({d for j in chosen_sides(X) for K in (X.sides[j]["a"], X.sides[j]["b"])
                  for d in fes.GetDofNrs(ElementId(VOL, int(K)))})
    err, worst_wrong, detected = 0.0, np.inf, set()
    variants = {"swap": dict(swap=True), "flip": dict(flip=True), "both": dict(swap=True, flip=True)}
    for name, (cf, terms, detects) in SIDE_FORMS.items():
        a = BilinearForm(fes)
        a += cf(X, (q, u), (r, v)) * X.dS
        a.Assemble()
        A = block(a.mat, sel)
        ref = side_reference(X, mesh, fes, k, terms, sel)
        e = np.abs(A - ref).max()
        wrong = min([np.abs(A - side_reference(X, mesh, fes, k, terms, sel, **variants[d])).max() for d in detects]
                    + [np.inf])
        print(f"{geometry} k={k} {name}: error {e:.2e}, wrong orientations {detects} off by {wrong:.2e}")
        err, worst_wrong = max(err, e), min(worst_wrong, wrong)
        detected |= set(detects)
        assert np.abs(ref).max() > 1e-6
    assert err < 1e-11 and worst_wrong > 1e-6 and detected == set(variants)


def test_9_no_side_between_the_facets_of_one_element(flower):
    """Flower, h = 0.1: the element with two facets on Gamma_h has no side at their common vertex."""
    mesh, Xs = flower
    X = Xs[2]
    two = X.check().two_facet_elements
    assert len(two) == 1
    K = two[0]
    fs = np.flatnonzero(X.owner == K)
    shared = set(X.ends[fs[0]].tolist()) & set(X.ends[fs[1]].tolist())
    assert len(shared) == 1
    vtx = shared.pop()
    row = X.vertices[X.vertices["vertex"] == vtx][0]
    assert row["nfacet"] == 2 and row["owners"][0] == row["owners"][1] == K
    assert vtx not in X.sides["vertex"].tolist()
    assert (X.sides["a"] != X.sides["b"]).all()
    assert np.sum((X.sides["a"] == K) | (X.sides["b"] == K)) == 2        # its two outer vertices


def test_10_bare_functions_and_misplaced_side_operators_raise(circle):
    mesh, Xs = circle
    X = Xs[1]
    V = L2(mesh, order=1)
    u, v = V.TnT()
    gf = GridFunction(V)
    a = BilinearForm(V)
    with pytest.raises(Exception, match="bare trial/test function"):
        a += u * X.b(v) * X.dS
    a = BilinearForm(V)
    with pytest.raises(Exception, match="bare trial/test function"):
        a += X.a(u) * v * X.dS
    lf = LinearForm(V)
    with pytest.raises(Exception, match="bare trial/test function"):
        lf += v * X.dS
        lf.Assemble()
    with pytest.raises(Exception, match="GridFunction under this measure must be wrapped"):
        Integrate(gf * X.dS, mesh)
    with pytest.raises(Exception, match="wrap each trial/test function"):
        X.a(2 * u)
    for measure in (dx, X.dGamma, X.dgap):
        with pytest.raises(Exception, match=r"X.nS is defined only under X.dS"):
            Integrate(X.nS[0] * measure, mesh)
    with pytest.raises(Exception, match=r"is defined only under X.dS"):
        Integrate(X.a(gf) * X.dGamma, mesh)
    a = BilinearForm(V)
    with pytest.raises(Exception, match=r"X.a\(Id\) is defined only under X.dS"):
        a += X.a(u) * v * X.dGamma
    a = BilinearForm(V)
    a += X.nS[0] * u * v * dx
    with pytest.raises(Exception, match=r"X.nS is defined only under X.dS"):
        a.Assemble()
    a = BilinearForm(V)
    a += X.a(u) * v * dx
    with pytest.raises(Exception, match=r"is defined only under X.dS"):
        a.Assemble()


def test_11_linear_form_and_integrate_with_grid_functions(circle):
    """Discontinuous GridFunctions (random coefficients) wrapped in X.a / X.b, k = 2:
    g*X.a(v) + X.b(gf)*X.b(v) in a LinearForm, X.a(gf)*X.b(gf2)*x and X.jump(gf)*X.nS[1] in
    Integrate, against the monomial reference on every side."""
    mesh, Xs = circle
    k = 2
    X = Xs[k]
    V = L2(mesh, order=k)
    v = V.TestFunction()
    rng = np.random.default_rng(1)
    gf, gf2 = GridFunction(V), GridFunction(V)
    gf.vec.FV().NumPy()[:] = rng.standard_normal(V.ndof)
    gf2.vec.FV().NumPy()[:] = rng.standard_normal(V.ndof)
    g = exp(x) * cos(3 * y)
    lf = LinearForm(V)
    lf += g * X.a(v) * X.dS + X.b(gf) * X.b(v) * X.dS
    lf.Assemble()
    ref = np.zeros(V.ndof)
    s1 = s2 = 0.0
    for j in range(len(X.sides)):
        P, w, nS, _ = X.side_quad(j)
        a_, b_ = int(X.sides[j]["a"]), int(X.sides[j]["b"])
        da, db = list(V.GetDofNrs(ElementId(VOL, a_))), list(V.GetDofNrs(ElementId(VOL, b_)))
        pa, pb = Basis(mesh, V, a_, k).val(P), Basis(mesh, V, b_, k).val(P)
        ga, gb = pa @ gf.vec.FV().NumPy()[da], pb @ gf.vec.FV().NumPy()[db]
        g2b = pb @ gf2.vec.FV().NumPy()[db]
        ref[da] += pa.T @ (w * np.exp(P[:, 0]) * np.cos(3 * P[:, 1]))
        ref[db] += pb.T @ (w * gb)
        s1 += w @ (ga * g2b * P[:, 0])
        s2 += w @ ((ga - gb) * nS[1])
    e_lf = np.abs(lf.vec.FV().NumPy() - ref).max()
    e1 = abs(Integrate(X.a(gf) * X.b(gf2) * x * X.dS, mesh) - s1)
    e2 = abs(Integrate(X.jump(gf) * X.nS[1] * X.dS, mesh) - s2)
    print(f"sides with GridFunctions: linear form {e_lf:.2e}, Integrate {e1:.2e}, {e2:.2e}")
    assert e_lf < 1e-12 and e1 < 1e-12 and e2 < 1e-12 and abs(s1) > 1e-3 and abs(s2) > 1e-3


def test_12_identical_with_task_manager(circle):
    mesh, Xs = circle
    k = 2
    X = Xs[k]
    fes = poisson_space(mesh, X, k)
    (q, u, _), (r, v, _) = fes.TnT()
    gf = GridFunction(fes)
    gf.vec.FV().NumPy()[:] = np.random.default_rng(2).standard_normal(fes.ndof)
    out = []
    for tm in (False, True):
        a, lf = BilinearForm(fes), LinearForm(fes)
        a += (X.jump(q) * X.nS) * (X.avg(r) * X.nS) * X.dS + X.jump(u) * X.jump(v) * X.dS \
            + X.a(u) * (X.b(r) * X.nS) * X.dS
        lf += exp(x) * X.b(v) * X.dS + X.a(gf.components[1]) * X.jump(v) * X.dS
        cf = X.jump(gf.components[1]) * X.avg(gf.components[0]) * X.nS * X.dS

        def run():
            a.Assemble()
            lf.Assemble()
            return Integrate(cf, mesh)

        if tm:
            with TaskManager():
                s = run()
        else:
            s = run()
        out.append((np.asarray(a.mat.COO()[2]), lf.vec.FV().NumPy().copy(), s))
    assert np.array_equal(out[0][0], out[1][0]) and np.array_equal(out[0][1], out[1][1]) and out[0][2] == out[1][2]
    assert np.abs(out[0][1]).max() > 0 and abs(out[0][2]) > 0


def test_13_condense_needs_global_dofs_on_both_elements(circle):
    mesh, Xs = circle
    k = 2
    X = Xs[k]
    V = L2(mesh, order=k)
    u, v = V.TnT()
    cf = X.a(u) * X.b(v) + X.jump(u) * X.jump(v)
    a = BilinearForm(V, condense=True)
    a += cf * X.dS
    with pytest.raises(Exception, match="element-local or hidden"):
        a.Assemble()
    side_elements = sorted(set(X.sides["a"].tolist()) | set(X.sides["b"].tolist()))
    dofs = sorted({d for K in side_elements for d in V.GetDofNrs(ElementId(VOL, int(K)))})
    only_a = set(X.sides["a"].tolist()) - set(X.sides["b"].tolist())
    for K in only_a:                                   # b still local somewhere: still raises
        for d in V.GetDofNrs(ElementId(VOL, int(K))):
            V.SetCouplingType(d, COUPLING_TYPE.INTERFACE_DOF)
    a = BilinearForm(V, condense=True)
    a += X.b(u) * X.b(v) * X.dS
    with pytest.raises(Exception, match="X.b\\(Id\\)' has element-local"):
        a.Assemble()
    for d in dofs:
        V.SetCouplingType(d, COUPLING_TYPE.INTERFACE_DOF)
    mats = []
    for condense in (False, True):
        a = BilinearForm(V, condense=condense)
        a += cf * X.dS
        a.Assemble()
        r_, c_, val = (np.asarray(t) for t in a.mat.COO())
        sel = val != 0
        mats.append({(i, j): w for i, j, w in zip(r_[sel], c_[sel], val[sel])})
    assert mats[0].keys() == mats[1].keys() and len(mats[0]) > len(dofs)
    assert max(abs(mats[0][key] - mats[1][key]) for key in mats[0]) < 1e-15
    for K in side_elements[:3]:
        for d in V.GetDofNrs(ElementId(VOL, int(K))):
            V.SetCouplingType(d, COUPLING_TYPE.HIDDEN_DOF)
    a = BilinearForm(V, condense=True)
    a += cf * X.dS
    with pytest.raises(Exception, match="element-local or hidden"):
        a.Assemble()


def test_14_one_sum_of_all_measures_assembles_as_its_parts(flower):
    """... * X.dx + ... * X.dGamma + ... * X.dS + ... * dx with one += equals the parts added
    separately (Poisson compound space, flower, k = 2)."""
    mesh, Xs = flower
    k = 2
    X = Xs[k]
    fes = poisson_space(mesh, X, k)
    (q, u, uh), (r, v, mu) = fes.TnT()
    parts = [(q * r - u * grad(v)[0]) * X.dx, (u + q * X.nu) * (r * X.nu) * X.dGamma,
             (X.jump(q) * X.nS) * (X.avg(r) * X.nS) * X.dS + X.a(u) * (X.b(r) * X.nS) * X.dS,
             uh * mu * dx(element_boundary=True, definedonelements=X.D_h)]
    one = BilinearForm(fes)
    one += parts[0] + parts[1] + parts[2] + parts[3]
    one.Assemble()
    sep = BilinearForm(fes)
    for p in parts:
        sep += p
    sep.Assemble()
    A, B = (dict(zip(zip(*[np.asarray(t) for t in m.mat.COO()[:2]]), np.asarray(m.mat.COO()[2]))) for m in (one, sep))
    assert A.keys() == B.keys()
    err = max(abs(A[key] - B[key]) for key in A)
    scale = max(abs(val) for val in A.values())
    print(f"one sum vs parts: {err:.1e} (largest entry {scale:.1e})")
    assert err <= 1e-15 * scale


# ------------------------------------------------------------------ review ----
def test_15_normal_and_tangential_raise_bare_and_wrapped(circle):
    """specialcf.normal and specialcf.tangential have no meaning at the points of the clouds:
    bare under every cloud measure, and inside X.a / X.b (also nested in a CF), they raise
    instead of evaluating to the zero vector."""
    mesh, Xs = circle
    X = Xs[1]
    n, t = specialcf.normal(2), specialcf.tangential(2)
    gf = GridFunction(L2(mesh, order=1))
    for measure in (X.dgap, X.dx, X.dGamma, X.dS):
        with pytest.raises(Exception, match="specialcf.tangential is not defined"):
            Integrate(t * t * measure, mesh)
    with pytest.raises(Exception, match="specialcf.normal is not defined"):
        Integrate(n * n * X.dS, mesh)
    with pytest.raises(Exception, match="specialcf.normal is not defined"):
        Integrate(InnerProduct(X.a(n), X.a(n)) * X.dS, mesh)
    with pytest.raises(Exception, match="specialcf.tangential is not defined"):
        Integrate(InnerProduct(X.b(t), X.b(t)) * X.dS, mesh)
    with pytest.raises(Exception, match="specialcf.normal is not defined"):
        X.avg(gf * n[0])


def test_16_mesh_size_on_the_sides_must_be_wrapped(circle):
    """Bare specialcf.mesh_size under X.dS raises (it silently took element a); X.a(h),
    X.b(h), X.avg(h) are the sizes of a, b and their mean (reference: per-element h)."""
    mesh, Xs = circle
    X = Xs[1]
    h = specialcf.mesh_size
    V = L2(mesh, order=1)
    u, v = V.TnT()
    with pytest.raises(Exception, match="mesh_size under this measure must be wrapped"):
        Integrate(h * X.dS, mesh)
    a = BilinearForm(V)
    with pytest.raises(Exception, match="mesh_size under this measure must be wrapped"):
        a += h * X.a(u) * X.b(v) * X.dS
    area = np.asarray(Integrate(CF(1) * dx, mesh, element_wise=True))
    hK = np.asarray(Integrate(h * dx, mesh, element_wise=True)) / area
    ln = np.array([X.side_quad(j)[3] for j in range(len(X.sides))])
    ref = {w: ln @ hK[X.sides[w]] for w in ("a", "b")}
    got = {"a": Integrate(X.a(h) * X.dS, mesh), "b": Integrate(X.b(h) * X.dS, mesh)}
    avg = Integrate(X.avg(h) * X.dS, mesh)
    print(f"mesh size on the sides: a {got['a'] - ref['a']:.1e}, b {got['b'] - ref['b']:.1e}, "
          f"a - b {ref['a'] - ref['b']:.2e}")
    assert abs(got["a"] - ref["a"]) < 1e-12 and abs(got["b"] - ref["b"]) < 1e-12
    assert abs(avg - (ref["a"] + ref["b"]) / 2) < 1e-12 and abs(ref["a"] - ref["b"]) > 1e-6


def test_17_element_wise_integrate_sums_to_the_scalar(circle):
    """Integrate(..., element_wise=True) fills the cloud part: the vector sums to the scalar on
    X.dgap, X.dx, X.dGamma, X.dS; a cell goes to its element (a side to element a)."""
    mesh, Xs = circle
    X = Xs[2]
    cf = exp(x) * cos(y) + 2
    for name in ("dgap", "dx", "dGamma", "dS"):
        measure = getattr(X, name)
        s = Integrate(cf * measure, mesh)
        ew = np.asarray(Integrate(cf * measure, mesh, element_wise=True))
        print(f"{name}: sum of element-wise {ew.sum():.15g}, scalar {s:.15g}, difference {ew.sum() - s:.1e}")
        assert abs(ew.sum() - s) < 1e-12 * max(1.0, abs(s)) and abs(s) > 1e-3
    ew = np.asarray(Integrate(CF(1) * X.dgap, mesh, element_wise=True))
    ref = np.zeros(mesh.ne)
    np.add.at(ref, X.owner, [X.gap_quad(i)[1].sum() for i in range(len(X.facet_nr))])
    assert np.abs(ew - ref).max() < 1e-15 and np.abs(ref).max() > 1e-4
    ew = np.asarray(Integrate(cf * X.dS, mesh, element_wise=True))
    assert set(np.flatnonzero(ew).tolist()) == set(X.sides["a"].tolist())


def test_18_compound_space_with_matrix_and_h1_fields_on_the_sides(circle):
    """MatrixValued(L2) x VectorL2 x H1 x FacetFESpace (restricted to D_h; H1 dofs shared by
    a and b): v^T A u of InnerProduct(X.a(grad(w)), X.nS) X.b(z) + InnerProduct(X.a(sigma) X.nS,
    X.b(v)) on X.dS equals Integrate of the integrand with random GridFunctions; a and b
    exchanged in the reference gives another value."""
    mesh, Xs = circle
    k = 2
    X = Xs[k]
    fes = restrict(MatrixValued(L2(mesh, order=k)), X.D_h) * restrict(VectorL2(mesh, order=k), X.D_h) \
        * restrict(H1(mesh, order=k), X.D_h) * restrict(FacetFESpace(mesh, order=k), X.D_h)
    (sigma, _, w, _), (_, v, z, _) = fes.TnT()

    def form(a, b, sig, vv, gw, zz):
        return InnerProduct(a(gw), X.nS) * b(zz) + InnerProduct(a(sig) * X.nS, b(vv))

    A = BilinearForm(fes)
    A += form(X.a, X.b, sigma, v, grad(w), z) * X.dS
    A.Assemble()
    rng = np.random.default_rng(3)
    gu, gv = GridFunction(fes), GridFunction(fes)
    gu.vec.FV().NumPy()[:] = rng.standard_normal(fes.ndof)
    gv.vec.FV().NumPy()[:] = rng.standard_normal(fes.ndof)
    Au = gu.vec.CreateVector()
    Au.data = A.mat * gu.vec
    vAu = gv.vec.InnerProduct(Au)
    U, Vt = gu.components, gv.components
    ref = Integrate(form(X.a, X.b, U[0], Vt[1], grad(U[2]), Vt[2]) * X.dS, mesh)
    swapped = Integrate(form(X.b, X.a, U[0], Vt[1], grad(U[2]), Vt[2]) * X.dS, mesh)
    rel, rel_swap = abs(vAu - ref) / abs(ref), abs(swapped - ref) / abs(ref)
    print(f"compound sides: v^T A u = {vAu:.12g}, Integrate {ref:.12g}, relative {rel:.1e}; "
          f"a, b exchanged off by {rel_swap:.2e}")
    assert rel < 1e-11 and rel_swap > 1e-6


def disk_inside():
    """The disk {r < R} (D_h inside Gamma), h = 0.1, the real transfer_paths output."""
    mesh = background_mesh(0.1)
    phi = lambda X, Y: sqrt(X * X + Y * Y) - R
    inner = unfitted_domain(mesh, phi)[0]
    return mesh, transfer_paths(mesh, phi, inner)


def circle_outside():
    """The exterior of the circle (D_h outside Gamma), h = 0.1, closest-point paths."""
    mesh = background_mesh(0.1)
    return mesh, paths(mesh, unfitted_domain(mesh, level_set("circle", R))[0], "circle", "closest")


@pytest.mark.parametrize("pieces", [1, 2])
@pytest.mark.parametrize("domain", [circle_outside, disk_inside])
def test_19_divergence_theorem_on_every_extended_element(domain, pieces):
    """k = 2, F of degree 2, P0 test function v (one entry per element): the LinearForm of
    div(F) v X.dx - (F.n) v X.dF - (F.X.nu) v X.dGamma - (F.X.nS)(X.a(v) - X.b(v)) X.dS
    vanishes on every element of D_h (every quadrature exact); without the side term it
    does not on the elements with a side."""
    k = 2
    mesh, p = domain()
    X = extended_elements(p, order=k, pieces=pieces)
    V = L2(mesh, order=0)
    v = V.TestFunction()
    F = CF((x * x - 0.5 * x * y + 0.3, 0.7 * y * y + x - 0.2 * x * y))
    divF = 2 * x - 0.5 * y + 1.4 * y - 0.2 * x
    n = specialcf.normal(2)
    rest, side = LinearForm(V), LinearForm(V)
    rest += divF * v * X.dx(bonus_intorder=k + 2) - (F * n) * v * X.dF(bonus_intorder=k + 2) \
        - (F * X.nu) * v * X.dGamma
    side += (F * X.nS) * X.jump(v) * X.dS
    rest.Assemble()
    side.Assemble()
    r, s = rest.vec.FV().NumPy(), side.vec.FV().NumPy()
    res = np.abs(r - s)
    with_side = sorted(set(X.sides["a"].tolist()) | set(X.sides["b"].tolist()))
    dofs = [V.GetDofNrs(ElementId(VOL, int(K)))[0] for K in with_side]
    print(f"{domain.__name__} pieces={pieces}: {X.D_h.NumSet()} elements, residual max {res.max():.1e}, "
          f"side term max {np.abs(s[dofs]).max():.2e}, guard {X.check().verdict}")
    assert res.max() < 1e-12 and np.abs(s[dofs]).max() > 1e-4 and np.abs(r).max() > 1e-3


def test_20_linear_form_refuses_a_test_function_of_another_space(circle):
    """A LinearForm under a cloud measure with the test function of another space (other dof
    count on the element) raises instead of evaluating with the form's element."""
    mesh, Xs = circle
    X = Xs[1]
    V, W = L2(mesh, order=1), L2(mesh, order=2)
    w = W.TestFunction()
    for measure, cf in ((X.dgap, w), (X.dGamma, w), (X.dS, X.a(w))):
        lf = LinearForm(V)
        lf += cf * measure
        with pytest.raises(Exception, match="test function of another space than the form's"):
            lf.Assemble()
