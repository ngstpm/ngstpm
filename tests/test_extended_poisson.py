"""Poisson with the extended-element Neumann closure (X-TPM-HDG): coupling types and
static condensation, X.setup and X.dF (plan step 6).

Problem of HDG/reports/assets/tpm-neumann-robust/lab.py: u = sin(pi x) cos(pi y) on
(-1.3, 1.3)^2 minus a hole of radius R = 0.6 (circle or flower), Dirichlet on the
square, Neumann on the hole."""

import sys
from pathlib import Path

import numpy as np
import pytest
from ngsolve import (
    CF, COUPLING_TYPE, FACET, VOL, BilinearForm, ElementId, FacetFESpace, GridFunction, L2, LinearForm, NodeId,
    VectorL2, cos, div, grad, pi, sin, specialcf, x, y,
)

from ngstpm import extended_elements, interior_ds, restrict, transfer_paths, unfitted_domain
from test_extended_geometry import level_set

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from poisson import solve_linear_system  # noqa: E402
from poisson_tpm import background_mesh  # noqa: E402

R = 0.6
uex = sin(pi * x) * cos(pi * y)
qex = CF((-pi * cos(pi * x) * cos(pi * y), pi * sin(pi * x) * sin(pi * y)))
fex = 2 * pi ** 2 * uex


def extended_problem(mesh, geometry, k):
    phi = level_set(geometry, R)
    inner = unfitted_domain(mesh, phi)[0]
    X = extended_elements(transfer_paths(mesh, phi, inner, order=k + 4), order=k)
    fes = restrict(VectorL2(mesh, order=k), inner) * restrict(L2(mesh, order=k), inner) \
        * restrict(FacetFESpace(mesh, order=k, dirichlet=".*"), inner)
    return X, fes, inner


def poisson_forms(X, fes, inner, condense, tau=1.0):
    """The extended Poisson form (as examples/poisson_tpm_neumann.py, neumann="extended")."""
    mesh = fes.mesh
    n = specialcf.normal(2)
    (q, u, uhat), (r, v, mu) = fes.TnT()
    qhat_n = q * n + tau * (u - uhat)
    lhs, rhs = BilinearForm(fes, condense=condense), LinearForm(fes)
    lhs += q * r * X.dx - u * div(r) * X.dx + uhat * (r * n) * X.dF
    lhs += -q * grad(v) * X.dx + qhat_n * v * X.dF
    lhs += qhat_n * mu * interior_ds(mesh, inner)
    lhs += (u + q * X.nu / tau) * (r * X.nu) * X.dGamma
    uS = X.avg(u) + X.jump(q) * X.nS / (2 * tau)
    qS = X.avg(q) * X.nS + tau / 2 * X.jump(u)
    lhs += (uS * X.jump(r) * X.nS + qS * X.jump(v)) * X.dS
    gN = qex * X.nu
    rhs += fex * v * X.dx + gN / tau * (r * X.nu) * X.dGamma - gN * v * X.dGamma
    return lhs, rhs


def solve_extended(X, fes, inner, condense):
    lhs, rhs = poisson_forms(X, fes, inner, condense)
    gfu = GridFunction(fes)
    gfu.components[2].Set(uex, definedon=fes.mesh.Boundaries(".*"))
    solve_linear_system(lhs, rhs, gfu)
    return gfu, lhs


def gamma_facet_dofs(X, fes):
    return sorted(d for f in X.facet_nr for d in fes.GetDofNrs(NodeId(FACET, int(f))))


# ------------------------------------------------------------------ step 6 ----
@pytest.mark.parametrize("geometry, h", [("circle", 0.1), ("flower", 0.1)])
def test_1_condensed_and_uncondensed_solves_agree(geometry, h):
    """k = 2: the solution vectors (all dofs) of condense=True and condense=False agree to
    1e-11 (max norm); X.setup is called once, on the built compound space, before both forms."""
    mesh = background_mesh(h)
    X, fes, inner = extended_problem(mesh, geometry, 2)
    X.setup(fes)
    vecs = [solve_extended(X, fes, inner, c)[0].vec.FV().NumPy().copy() for c in (True, False)]
    diff = np.abs(vecs[0] - vecs[1]).max()
    print(f"{geometry} h={h}: |condensed - uncondensed| = {diff:.2e} (max |x| {np.abs(vecs[1]).max():.2e})")
    assert np.isfinite(vecs[0]).all() and diff < 1e-11


def test_2_global_dofs_are_the_interior_facets_and_the_boundary_elements():
    """Flower, h = 0.1, k = 2. Global dofs: CouplingType neither LOCAL_DOF nor UNUSED_DOF
    (free or Dirichlet). Their number equals (dofs of the facets of D_h that are not on
    Gamma_h, mesh boundary facets included: Dirichlet) + (q, u dofs of the boundary
    elements); the facet dofs of Gamma_h are UNUSED_DOF and in neither FreeDofs();
    FreeDofs(coupling=True) is the global dofs minus the Dirichlet ones. Before setup the
    q, u dofs of the boundary elements are LOCAL_DOF and the Gamma_h facet dofs are global."""
    mesh = background_mesh(0.1)
    X, fes, inner = extended_problem(mesh, "flower", 2)
    nq = fes.components[0].ndof + fes.components[1].ndof           # q, u dofs come first
    ct = lambda: np.array([fes.CouplingType(d) for d in range(fes.ndof)])
    Q, U = COUPLING_TYPE.LOCAL_DOF, COUPLING_TYPE.UNUSED_DOF
    bnd = sorted({d for K in np.flatnonzero(X.elements) for d in fes.GetDofNrs(ElementId(VOL, int(K))) if d < nq})
    gam = gamma_facet_dofs(X, fes)
    facets = sorted({d for f in mesh.facets if not X.facets[f.nr] and any(inner[e.nr] for e in f.elements)
                     for d in fes.GetDofNrs(NodeId(FACET, f.nr))})
    before = ct()
    assert all(before[d] == Q for d in bnd) and all(before[d] not in (Q, U) for d in gam)
    X.setup(fes)
    after = ct()
    glob = [d for d in range(fes.ndof) if after[d] not in (Q, U)]
    free, free_c = fes.FreeDofs(), fes.FreeDofs(coupling=True)
    dirichlet = [d for d in glob if not free[d]]
    print(f"global {len(glob)} = facets {len(facets)} + boundary-element q,u {len(bnd)}; "
          f"Gamma_h facet dofs {len(gam)} unused; Dirichlet {len(dirichlet)}; free coupling {sum(free_c)}")
    assert len(gam) == 3 * len(X.facet_nr) and set(gam).isdisjoint(facets)
    assert sorted(glob) == sorted(facets + bnd) and len(glob) == len(facets) + len(bnd)
    assert all(after[d] == U and not free[d] and not free_c[d] for d in gam)
    assert sum(free_c) == len(glob) - len(dirichlet) and all(free_c[d] for d in bnd)
    assert all(after[d] == Q for d in range(nq) if d not in set(bnd))       # interior elements: still local


def test_3_unused_facet_dofs_are_outside_the_system():
    """Flower, h = 0.1, k = 2, uncondensed: the rows and columns of the Gamma_h facet dofs
    are exactly zero (no form has a term there: X.dF multiplies by 0, interior_ds excludes
    them); they are kept out of the solve by FreeDofs(), so the system on the free dofs is
    nonsingular and the solution there is 0. The same with condense=True and
    FreeDofs(coupling=True)."""
    mesh = background_mesh(0.1)
    X, fes, inner = extended_problem(mesh, "flower", 2)
    X.setup(fes)
    gam = set(gamma_facet_dofs(X, fes))
    for condense in (False, True):
        gfu, lhs = solve_extended(X, fes, inner, condense)
        r_, c_, val = (np.asarray(t) for t in lhs.mat.COO())
        touch = np.isin(r_, list(gam)) | np.isin(c_, list(gam))
        sol = gfu.vec.FV().NumPy()
        print(f"condense={condense}: {touch.sum()} stored entries on Gamma_h facet dofs, max |value| "
              f"{np.abs(val[touch]).max() if touch.any() else 0:.1e}; solution there {np.abs(sol[list(gam)]).max():.1e}")
        assert np.all(val[touch] == 0) and np.isfinite(sol).all() and np.all(sol[list(gam)] == 0)


# ------------------------------------------------------------------ step 7 ----
# examples/poisson_tpm_neumann.py with neumann="extended". The operator is taken from the
# example itself: solve_linear_system (and, for condense=False, BilinearForm) are replaced
# in the example's namespace to capture the forms, and extended_elements to capture X.

import poisson_tpm_neumann as pn  # noqa: E402


def run(monkeypatch, mesh, k, f, g, gN, phi, condense=True, solve=True, **kw):
    """pn.solve(...); returns (components, inner, captured: lhs, rhs, X when extended)."""
    cap = {}
    make_X, make_bf = pn.extended_elements, pn.BilinearForm

    def capture_X(*a, **k_):
        cap["X"] = make_X(*a, **k_)
        return cap["X"]

    def capture_solve(lhs, rhs, gfu, *a):
        cap["lhs"], cap["rhs"] = lhs, rhs
        if solve:
            return solve_linear_system(lhs, rhs, gfu, *a)
        lhs.Assemble()
        rhs.Assemble()

    monkeypatch.setattr(pn, "extended_elements", capture_X)
    monkeypatch.setattr(pn, "solve_linear_system", capture_solve)
    if not condense:
        monkeypatch.setattr(pn, "BilinearForm", lambda fes, condense=True: make_bf(fes, condense=False))
    comps, inner = pn.solve(mesh, k, f, g, gN, phi, **kw)
    monkeypatch.undo()
    return comps, inner, cap


def errors(mesh, comps, inner, u, q):
    from ngsolve import InnerProduct, Integrate, dx, sqrt
    dV = dx(definedonelements=inner, bonus_intorder=6)
    qh, uh = comps[0], comps[1]
    return sqrt(Integrate(InnerProduct(qh - q, qh - q) * dV, mesh)), sqrt(Integrate((uh - u) ** 2 * dV, mesh))


def patch_solution(k):
    """u in P_k (HDG/reports/assets/tpm-neumann-robust/ext.py::patch_problem): u, q = -grad u
    (as a callable of the coordinates, for gN), f = -Delta u."""
    c2, c3 = float(k >= 2), float(k >= 3)
    U = lambda X, Y: 1 + 0.7 * X - 0.4 * Y + c2 * (0.5 * X * X - 0.3 * X * Y + 0.2 * Y * Y) \
        + c3 * (0.3 * X ** 3 - 0.2 * X * Y * Y + 0.1 * Y ** 3)
    Q = lambda X, Y: CF((-(0.7 + c2 * (X - 0.3 * Y) + c3 * (0.9 * X * X - 0.2 * Y * Y)),
                         -(-0.4 + c2 * (-0.3 * X + 0.4 * Y) + c3 * (-0.4 * X * Y + 0.3 * Y * Y))))
    F = -(c2 * 1.4 + c3 * (1.4 * x + 0.6 * y))
    return U(x, y), Q, F


@pytest.mark.parametrize("geometry", ["circle", "flower"])
@pytest.mark.parametrize("k", [1, 2, 3])
def test_4_patch_test(monkeypatch, geometry, k):
    """h = 0.2: u in P_k, q = -grad u, f = -Delta u (polynomial, also in the gaps), gN = q
    at the points of Gamma_F (so gN . X.nu is the flux through the discrete Gamma_F):
    q_h = q and u_h = u to round-off on D_h."""
    mesh = background_mesh(0.2)
    U, Q, F = patch_solution(k)
    comps, inner, _ = run(monkeypatch, mesh, k, F, U, Q, level_set(geometry, R), neumann="extended")
    eq, eu = errors(mesh, comps, inner, U, Q(x, y))
    print(f"patch {geometry} k={k}: |q-qh| {eq:.1e}, |u-uh| {eu:.1e}")
    assert eq < 1e-10 and eu < 1e-10


def operator(monkeypatch, geometry, k, tau, h=0.2):
    """The uncondensed operator of the example, as scipy CSR, with X, fes and the free dofs
    (FreeDofs(): no Dirichlet, no unused Gamma_h facet dofs). The operator does not depend
    on the data (f, gN nonzero only because a zero integrand is refused)."""
    import scipy.sparse as sps
    mesh = background_mesh(h)
    _, _, cap = run(monkeypatch, mesh, k, CF(1), CF(0), lambda X, Y: CF((1, 0)), level_set(geometry, R),
                    tau=tau, condense=False, solve=False, neumann="extended")
    lhs = cap["lhs"]
    fes = lhs.space
    to = lambda m: sps.csr_matrix(tuple(np.asarray(t) for t in m.COO())[2:] + (tuple(np.asarray(t) for t in m.COO()[:2]),),
                                  shape=(m.height, m.width))
    free = np.array(list(fes.FreeDofs()), dtype=bool)
    assert not lhs.condense and fes.ndof == lhs.mat.height
    return to(lhs.mat), cap["X"], fes, free, to


@pytest.mark.parametrize("geometry", ["circle", "flower"])
@pytest.mark.parametrize("k", [1, 2, 3])
@pytest.mark.parametrize("tau", [1.0, 3.0])
def test_5_energy_identity(monkeypatch, geometry, k, tau):
    """h = 0.2, A the uncondensed operator of the example, x random on the free dofs (zero on
    Dirichlet and on the unused Gamma_h facet dofs), D = +1 on the q and u rows and -1 on the
    uhat rows (the facet equation <qhat.n, mu> = 0 enters with mu = uhat and a minus sign):

        x^T D A x = ||q||^2_{X.dx} + tau ||u - uhat||^2_{X.dF} + (1/tau) ||q.nu||^2_{X.dGamma}
                    + (tau/2) ||u_a - u_b||^2_{X.dS} + (1/(2 tau)) ||(q_a - q_b).nS||^2_{X.dS},

    the right-hand side assembled with the same measures (on the mesh boundary uhat = 0).
    Relative defect < 1e-12."""
    A, X, fes, free, to = operator(monkeypatch, geometry, k, tau)
    (q, u, uhat), (r, v, mu) = fes.TnT()
    E = BilinearForm(fes)
    E += q * r * X.dx + tau * (u - uhat) * (v - mu) * X.dF + (q * X.nu) * (r * X.nu) / tau * X.dGamma
    E += (tau / 2 * X.jump(u) * X.jump(v) + (X.jump(q) * X.nS) * (X.jump(r) * X.nS) / (2 * tau)) * X.dS
    E.Assemble()
    Em = to(E.mat)
    D = np.ones(fes.ndof)
    D[fes.Range(2).start:] = -1.0
    rng = np.random.default_rng(7)
    worst = 0.0
    for _ in range(3):
        xv = rng.standard_normal(fes.ndof) * free
        a, e = xv @ (D * (A @ xv)), xv @ (Em @ xv)
        worst = max(worst, abs(a - e) / abs(e))
    print(f"energy {geometry} k={k} tau={tau}: x^T D A x = {a:.12e}, energy = {e:.12e}, rel defect {worst:.1e}")
    assert worst < 1e-12


@pytest.mark.parametrize("geometry", ["circle", "flower"])
@pytest.mark.parametrize("k", [1, 2, 3])
def test_6_symmetry(monkeypatch, geometry, k):
    """h = 0.2, tau = 1: with the second equation (rows of u) multiplied by -1, the
    uncondensed operator of the example restricted to the free dofs is symmetric:
    max |S - S^T| / max |S| < 1e-12, S = (diag(+1 q, -1 u, +1 uhat) A)[free, free]."""
    A, X, fes, free, _ = operator(monkeypatch, geometry, k, 1.0)
    D = np.ones(fes.ndof)
    D[fes.Range(1).start:fes.Range(1).stop] = -1.0
    S = (A.multiply(D[:, None])).tocsr()[free][:, free]
    defect = abs(S - S.T).max() / abs(S).max()
    print(f"symmetry {geometry} k={k}: {defect:.1e}")
    assert defect < 1e-12


# Plan section 7.1: prototype exthdgp2, tau = 1, R = 0.6, errors in L2(D_h): (|q-qh|, |u-uh|).
REFERENCE = {
    ("circle", 1, 0.1): (3.1574e-02, 1.6891e-02), ("circle", 1, 0.05): (7.9380e-03, 4.1995e-03),
    ("circle", 2, 0.1): (9.5302e-04, 5.3063e-04), ("circle", 2, 0.05): (1.2114e-04, 6.6693e-05),
    ("circle", 3, 0.1): (3.1978e-05, 1.6498e-05), ("circle", 3, 0.05): (1.9822e-06, 1.0050e-06),
    ("flower", 1, 0.1): (3.0857e-02, 1.6618e-02), ("flower", 1, 0.05): (7.7682e-03, 4.1832e-03),
    ("flower", 2, 0.1): (9.8767e-04, 5.4446e-04), ("flower", 2, 0.05): (1.2822e-04, 6.8055e-05),
    ("flower", 3, 0.1): (2.8329e-05, 1.5206e-05), ("flower", 3, 0.05): (1.8578e-06, 9.7180e-07),
}


@pytest.mark.parametrize("h", [0.1, 0.05])
@pytest.mark.parametrize("geometry", ["circle", "flower"])
def test_7_reference_numbers(monkeypatch, geometry, h):
    """The lab problem with the example (level-set paths, one piece per facet, gN at the
    points of Gamma_F): errors within 5 % of the prototype's, k = 1, 2, 3."""
    mesh = background_mesh(h)
    gN = lambda X, Y: CF((-pi * cos(pi * X) * cos(pi * Y), pi * sin(pi * X) * sin(pi * Y)))
    bad = []
    for k in (1, 2, 3):
        comps, inner, _ = run(monkeypatch, mesh, k, fex, uex, gN, level_set(geometry, R), neumann="extended")
        got = errors(mesh, comps, inner, uex, qex)
        ref = REFERENCE[geometry, k, h]
        ratio = [g_ / r_ for g_, r_ in zip(got, ref)]
        print(f"{geometry} k={k} h={h}: |q-qh| {got[0]:.4e} (ref {ref[0]:.4e}, ratio {ratio[0]:.3f}), "
              f"|u-uh| {got[1]:.4e} (ref {ref[1]:.4e}, ratio {ratio[1]:.3f})")
        bad += [(k, ratio) for _ in [0] if max(abs(t - 1) for t in ratio) > 0.05]
    assert not bad


def smallest_singular_value(lhs):
    """sigma_min of the condensed matrix on FreeDofs(coupling=True), dense SVD."""
    free = np.flatnonzero(np.array(list(lhs.space.FreeDofs(coupling=True)), dtype=bool))
    r_, c_, val = (np.asarray(t) for t in lhs.mat.COO())
    A = np.zeros((lhs.mat.height, lhs.mat.width))
    np.add.at(A, (r_, c_), val)
    return np.linalg.svd(A[np.ix_(free, free)], compute_uv=False)[-1], len(free)


def test_8_smallest_singular_value_over_a_window_of_radii(monkeypatch):
    """Flower, k = 2, h = 0.2, R in [0.575, 0.585]: sigma_min of the condensed matrix of the
    extended closure stays within a factor 2. The extrapolated closure is printed for
    contrast (nearly singular near R = 0.5792, plan section 7.1); not asserted.
    At h = 0.2 the guard FAILs (a gap Jacobian changes sign on one facet, where Gamma
    crosses Gamma_h) for R = 0.575, 0.5775, 0.58, 0.5825, 0.585 and WARNs (depth*kappa)
    for the others; the scan runs with allow_folds=True, as the prototype's had no guard."""
    mesh = background_mesh(0.2)
    gN = lambda X, Y: CF((-pi * cos(pi * X) * cos(pi * Y), pi * sin(pi * X) * sin(pi * Y)))
    radii = (0.575, 0.5775, 0.579, 0.5792, 0.5795, 0.58, 0.5825, 0.585)
    series = {}
    for closure in ("extended", "extrapolated"):
        for Rw in radii:
            _, _, cap = run(monkeypatch, mesh, 2, fex, uex, gN, level_set("flower", Rw), solve=False, neumann=closure,
                         **({"allow_folds": True} if closure == "extended" else {}))
            series.setdefault(closure, []).append(smallest_singular_value(cap["lhs"]))
    for closure, s in series.items():
        print(f"{closure:12s} " + "  ".join(f"R={Rw}: {v:.3e} (n={n})" for Rw, (v, n) in zip(radii, s)))
    ext = [v for v, _ in series["extended"]]
    assert max(ext) / min(ext) < 2


DEFAULT_CLOSURE = Path(__file__).parent / "data" / "default_closure_40579ca.npz"


def test_9_the_default_closure_is_unchanged():
    """The default closure (no neumann argument, and neumann="extrapolated") reproduces the
    solution vectors of the code before the extended closure (commit 40579ca, stored in
    tests/data/default_closure_40579ca.npz): disk of radius 0.6, h = 0.2, k = 1, 2, u =
    sin(pi x) cos(pi y). Relative max-norm difference <= 1e-12, not bitwise: the stored file
    is compared on other machines too (BLAS/LAPACK and sparse solvers may differ in the last
    bits); on the machine that wrote it the vectors are bitwise equal. Any other value raises."""
    from ngsolve import sqrt
    ref = np.load(DEFAULT_CLOSURE)
    mesh = background_mesh(0.2)
    disk = lambda X, Y: 0.6 - sqrt(X * X + Y * Y)
    Q = lambda X, Y: CF((-pi * cos(pi * X) * cos(pi * Y), pi * sin(pi * X) * sin(pi * Y)))
    for k in (1, 2):
        old = ref[f"poisson_k{k}"]
        for kw in ({}, {"neumann": "extrapolated"}):
            comps, _ = pn.solve(mesh, k, fex, uex, Q, disk, **kw)
            new = np.concatenate([c.vec.FV().NumPy() for c in comps])
            d = np.abs(new - old).max() / np.abs(old).max() if new.shape == old.shape else np.inf
            print(f"k={k} {kw}: relative difference {d:.1e}, bitwise {np.array_equal(new, old)}")
            assert d <= 1e-12
    with pytest.raises(ValueError, match="neumann"):
        pn.solve(mesh, 2, fex, uex, Q, disk, neumann="extend")


def test_10_a_folded_mesh_raises_unless_allowed(monkeypatch, capsys):
    """Flower, h = 0.2, k = 1, D_h with two layers of boundary elements removed (as
    tests/test_extended_geometry.py::test_5, here with the example's level-set paths): the
    guard FAILs (fold); neumann="extended" raises, with allow_folds=True it solves and
    prints the report."""
    from test_extended_measures import deep
    mesh = background_mesh(0.2)
    phi = level_set("flower", R)
    carved = deep(mesh, unfitted_domain(mesh, phi)[0], 2)
    U, Q, F = patch_solution(1)
    monkeypatch.setattr(pn, "unfitted_domain", lambda mesh, phi: (carved,))
    with pytest.raises(RuntimeError, match="fold"):
        pn.solve(mesh, 1, F, U, Q, phi, neumann="extended")
    capsys.readouterr()
    comps, inner = pn.solve(mesh, 1, F, U, Q, phi, neumann="extended", allow_folds=True)
    out = capsys.readouterr().out
    assert "FAIL: fold" in out and np.isfinite(comps[1].vec.FV().NumPy()).all()


@pytest.mark.parametrize("data", ["gN", "f"])
def test_11_zero_data(data):
    """Circle, h = 0.2, k = 2, f = 1, g = 0, gN = 0 (data "gN") or f = 0, g = u, gN = q (data
    "f"): the integrands that are identically 0 (gN on X.dGamma, f on X.dx) have no test
    function and contribute nothing; the solution is that of the zero written as a symbolic
    zero (x - x, which NGSolve does not simplify): relative max-norm difference <= 1e-13."""
    mesh, phi = background_mesh(0.2), level_set("circle", R)
    Q = lambda X, Y: CF((-pi * cos(pi * X) * cos(pi * Y), pi * sin(pi * X) * sin(pi * Y)))
    if data == "gN":
        cases = [(CF(1), CF(0), lambda X, Y: CF((0, 0))), (CF(1), CF(0), lambda X, Y: CF((x - x, y - y)))]
    else:
        cases = [(CF(0), uex, Q), (x - x, uex, Q)]
    vecs = []
    for f, g, gN in cases:
        comps, _ = pn.solve(mesh, 2, f, g, gN, phi, neumann="extended")
        vecs.append(np.concatenate([c.vec.FV().NumPy() for c in comps]))
    d = np.abs(vecs[0] - vecs[1]).max() / np.abs(vecs[1]).max()
    print(f"zero {data}: relative difference {d:.1e}")
    assert d <= 1e-13


def test_12_a_nonzero_integrand_without_test_function_raises():
    """Circle, h = 0.2, k = 1: a LinearForm integrand that is not identically 0 but has no
    test function (x * X.dGamma, x * X.dgap, x * X.dx) still raises."""
    X, fes, _ = extended_problem(background_mesh(0.2), "circle", 1)
    for dX in (X.dGamma, X.dgap, X.dx):
        lf = LinearForm(fes)
        with pytest.raises(Exception, match="no test function"):
            lf += x * dX
            lf.Assemble()
