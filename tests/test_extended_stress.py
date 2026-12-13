"""Elasticity and Stokes in stress form with the extended-element traction closure
(X-TPM-HDG, plan step 8): examples/elasticity_tpm_neumann.py and
examples/stokes_stress_tpm_neumann.py with neumann="extended".

Problems of the prototypes (HDG/reports/assets/tpm-neumann-robust/exte.py, exts.py):
(-1.3, 1.3)^2 minus a hole of radius R = 0.6 (circle or flower), Dirichlet on the
square, traction on the hole; elasticity lam = mu = 1, u = (sin(pi x) cos(pi y),
cos(pi x) sin(pi y)); Stokes mu = 1, u, p of stokes_stress.py (U, P). Errors in L2(D_h).
The prototypes' rates are geometric means over five radii; here R = 0.6 only.
The pair h = 0.05 -> 0.025 of plan section 7.2 is in tests/rates_extended_stress.py
(not collected: about 3 minutes)."""

import sys
from math import log2
from pathlib import Path

import numpy as np
import pytest
from ngsolve import CF, VOL, BilinearForm, ElementId, GridFunction, Id, InnerProduct, Integrate, cos, dx, pi, \
    sin, sqrt, x, y

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import elasticity_tpm_neumann as en  # noqa: E402
import stokes_stress as st  # noqa: E402
import stokes_stress_tpm_neumann as sn  # noqa: E402
from elasticity import bounded_data, compliance, free_dofs, manufactured, stress  # noqa: E402
from elasticity_tpm import at  # noqa: E402
from poisson_tpm import background_mesh  # noqa: E402
from test_extended_geometry import deep, level_set  # noqa: E402

R = 0.6
SMOOTH = CF((sin(pi * x) * cos(pi * y), cos(pi * x) * sin(pi * y)))


def l2(mesh, D, a):
    return sqrt(Integrate(InnerProduct(a, a) * dx(definedonelements=D, bonus_intorder=6), mesh))


def elasticity(mesh, k, u, phi, lam=1.0, mu=1.0, **kw):
    """en.solve; returns {field: (|exact - discrete|, |exact|)} in L2(D_h), the solution, D."""
    sigma, gamma, f = manufactured(u, lam, mu)
    sol, D = en.solve(mesh, k, lam, mu, f, u, at(sigma), phi, **kw)
    e = {nm: (l2(mesh, D, ex - h), l2(mesh, D, ex)) for nm, ex, h in
         (("sigma", sigma, sol[0]), ("u", u, sol[1]), ("gamma", gamma, sol[2]))}
    return e, sol, D


def stokes(mesh, k, u, p, phi, **kw):
    """sn.solve; as elasticity, with the pressure p_h = -tr(sigma_h)/2 (raw: the traction
    fixes its level)."""
    sigma, gamma, f = st.manufactured(u, p, 1.0)
    sol, p_h, D = sn.solve(mesh, k, 1.0, f, u, at(sigma), phi, **kw)
    e = {nm: (l2(mesh, D, ex - h), l2(mesh, D, ex)) for nm, ex, h in
         (("sigma", sigma, sol[0]), ("p", p, p_h), ("u", u, sol[1]), ("gamma", gamma, sol[2]))}
    return e, sol, D


def patch_elasticity(k):
    """Displacement in P_k^2 (exte.py::patch_u, extended to k = 3)."""
    c2, c3 = float(k >= 2), float(k >= 3)
    return CF((0.3 + 0.7 * x - 0.4 * y + c2 * (0.5 * x * x - 0.3 * x * y + 0.2 * y * y)
               + c3 * (0.3 * x ** 3 - 0.2 * x * y * y + 0.1 * y ** 3),
               -0.2 + 0.25 * x + 0.6 * y + c2 * (-0.2 * x * x + 0.4 * x * y - 0.1 * y * y)
               + c3 * (-0.1 * x ** 3 + 0.25 * x * x * y + 0.15 * y ** 3)))


def patch_stokes(k):
    """u = curl psi in P_k^2 (divergence-free), p in P_k (exts.py::patch_problem)."""
    c2, c3 = float(k >= 2), float(k >= 3)
    psi = (0.3 * x * x - 0.5 * x * y + 0.2 * y * y + 0.4 * x - 0.7 * y
           + c2 * (0.2 * x ** 3 - 0.3 * x * x * y + 0.1 * y ** 3)
           + c3 * (0.1 * x ** 4 - 0.2 * x * y ** 3 + 0.15 * x * x * y * y))
    u = CF((psi.Diff(y), -psi.Diff(x)))
    p = 0.5 - 0.3 * x + 0.2 * y + c2 * (0.4 * x * y - 0.1 * x * x) + c3 * (0.2 * x ** 3 - 0.1 * y ** 3)
    return u, p


@pytest.mark.parametrize("geometry", ["circle", "flower"])
@pytest.mark.parametrize("k", [1, 2, 3])
@pytest.mark.parametrize("problem", ["elasticity", "stokes"])
def test_1_patch_test(problem, geometry, k):
    """h = 0.2: a solution of degree k (elasticity: u in P_k^2, lam = mu = 1; Stokes:
    divergence-free u in P_k^2, p in P_k) with f = -div sigma (also in the gaps) and
    gN = sigma at the points of Gamma_F is reproduced: |sigma - sigma_h|, |u - u_h|,
    |gamma - gamma_h| (and |p - p_h|) in L2(D_h), each relative to the norm of the exact
    field, <= 1e-10."""
    mesh, phi = background_mesh(0.2), level_set(geometry, R)
    if problem == "elasticity":
        e, _, _ = elasticity(mesh, k, patch_elasticity(k), phi, neumann="extended")
    else:
        e, _, _ = stokes(mesh, k, *patch_stokes(k), phi, neumann="extended")
    rel = {nm: a / b for nm, (a, b) in e.items()}
    print(f"patch {problem} {geometry} k={k}: " + ", ".join(f"{nm} {r:.1e}" for nm, r in rel.items()))
    assert max(rel.values()) < 1e-10


# ---------------------------------------------------------------- operator ----
# The uncondensed operator of the example: BilinearForm is replaced in the example's
# namespace (condense=False), the solve (finish) by a capture of the assembled forms.

def operator(monkeypatch, problem, geometry, k, tau=1.0, h=0.2):
    """(A as scipy CSR, X, fes, free dofs, to_scipy); free: FreeDofs() without the unused
    Gamma_h facet dofs and the unused bubble dofs (elasticity.free_dofs)."""
    import scipy.sparse as sps
    cap = {}
    make_X, make_bf = en.extended_elements, en.BilinearForm

    def capture_X(*a, **kw):
        cap["X"] = make_X(*a, **kw)
        return cap["X"]

    def capture_finish(lhs, rhs, fes, top, *a, **kw):
        lhs.Assemble()
        cap.update(lhs=lhs, fes=fes, top=top)
        return None, None, None

    module = en if problem == "elasticity" else sn
    monkeypatch.setattr(en, "extended_elements", capture_X)
    monkeypatch.setattr(module, "BilinearForm", lambda fes, condense=True: make_bf(fes, condense=False))
    monkeypatch.setattr(en if problem == "elasticity" else st, "finish", capture_finish)
    mesh, phi = background_mesh(h), level_set(geometry, R)
    gN = lambda X, Y: CF((1, 0, 0, 1), dims=(2, 2))
    if problem == "elasticity":
        en.solve(mesh, k, 1.0, 1.0, CF((1, 0)), SMOOTH, gN, phi, tau=tau, neumann="extended")
    else:
        sn.solve(mesh, k, 1.0, CF((1, 0)), SMOOTH, gN, phi, tau=tau, neumann="extended")
    monkeypatch.undo()
    lhs, fes = cap["lhs"], cap["fes"]
    assert not lhs.condense and fes.ndof == lhs.mat.height

    def to(m):
        r_, c_, v_ = (np.asarray(t) for t in m.COO())
        return sps.csr_matrix((v_, (r_, c_)), shape=(m.height, m.width))
    free = np.array(list(free_dofs(fes, cap["top"], False)), dtype=bool)
    return to(lhs.mat), cap["X"], fes, free, to


def rows(fes, signs):
    """The diagonal sign vector: signs[c] on the rows of component c."""
    D = np.ones(fes.ndof)
    for c, s in signs.items():
        D[fes.Range(c).start:fes.Range(c).stop] = s
    return D


def identity_rows(fes, D_h):
    """T = I + E, E adding to the row of rho on each element K the rows of the stress
    (component 0) tested with tau = I on K: E[rho_K, j] = c_j, I = sum_j c_j phi_j on K."""
    import scipy.sparse as sps
    gf = GridFunction(fes)
    gf.components[0].Set(Id(2))
    c = gf.vec.FV().NumPy()
    r0, r7 = fes.Range(0), fes.Range(7)
    I_, J_, V_ = [], [], []
    for K in np.flatnonzero(D_h):
        dofs = fes.GetDofNrs(ElementId(VOL, int(K)))
        rho = [d for d in dofs if r7.start <= d < r7.stop]
        sP = [d for d in dofs if r0.start <= d < r0.stop]
        assert len(rho) == 1
        I_ += rho * len(sP)
        J_ += sP
        V_ += [c[d] for d in sP]
    return sps.identity(fes.ndof, format="csr") + sps.csr_matrix((V_, (I_, J_)), shape=(fes.ndof, fes.ndof))


@pytest.mark.parametrize("geometry", ["circle", "flower"])
@pytest.mark.parametrize("k", [1, 2])
@pytest.mark.parametrize("tau", [1.0, 3.0])
@pytest.mark.parametrize("problem", ["elasticity", "stokes"])
def test_2_energy_identity(monkeypatch, problem, geometry, k, tau):
    """h = 0.2, A the uncondensed operator of the example, x random on the free dofs (zero on
    Dirichlet, on the unused Gamma_h facet dofs and on the unused bubble dofs), mu = 1, tau* =
    tau mu. Rows (components): sP 0, p 1 (bubbles), u 3, gamma 4, uhat 5[, xi 6, rho 7].

    Elasticity (lam = 1), D = +1 on the rows of sP, p, u, uhat and -1 on those of gamma:

        x^T D A x = (A sigma, sigma)_{X.dx} + tau* ||u - uhat||^2_{X.dF} + (1/tau*) ||sigma nu||^2_{X.dGamma}
                    + (tau*/2) ||u_a - u_b||^2_{X.dS} + (1/(2 tau*)) ||(sigma_a - sigma_b) nS||^2_{X.dS}.

    Stokes (A sigma = dev(sigma)/(2 mu)): the same with T A in place of A, T = I + E adding
    to the row of rho on each element K the stress rows tested with tau = I on K (the first
    row with tau = I is -<uhat . n, 1>_dK~ + 2 (xi, 1)_K~, so the row of rho becomes
    2 (xi, psi)_K~), and D extended by -1 on the rows of xi and -1/2 on those of rho.
    The right-hand side assembled with the same measures (uhat = 0 on the mesh boundary).
    Relative defect < 1e-12."""
    A, X, fes, free, to = operator(monkeypatch, problem, geometry, k, tau)
    lam = 1.0 if problem == "elasticity" else st.INF
    tS = tau
    (sP, p, _, u, gam, uhat), (tP, q, _, v, eta, muh) = fes.TnT()[0][:6], fes.TnT()[1][:6]
    sigma, tau_ = stress(sP, p), stress(tP, q)
    sa, sb = en.side_stress(X.a, sP, p), en.side_stress(X.b, sP, p)
    ta, tb = en.side_stress(X.a, tP, q), en.side_stress(X.b, tP, q)
    E = BilinearForm(fes)
    E += InnerProduct(compliance(sigma, lam, 1.0), tau_) * X.dx + tS * (u - uhat) * (v - muh) * X.dF
    E += (sigma * X.nu) * (tau_ * X.nu) / tS * X.dGamma
    E += (tS / 2 * X.jump(u) * X.jump(v) + ((sa - sb) * X.nS) * ((ta - tb) * X.nS) / (2 * tS)) * X.dS
    E.Assemble()
    Em = to(E.mat)
    signs = {4: -1.0}
    if problem == "stokes":
        A = (identity_rows(fes, X.D_h) @ A).tocsr()
        signs.update({6: -1.0, 7: -0.5})
    D = rows(fes, signs)
    rng = np.random.default_rng(7)
    worst = 0.0
    for _ in range(3):
        xv = rng.standard_normal(fes.ndof) * free
        a, e = xv @ (D * (A @ xv)), xv @ (Em @ xv)
        worst = max(worst, abs(a - e) / abs(e))
    print(f"energy {problem} {geometry} k={k} tau={tau}: x^T D A x = {a:.12e}, energy = {e:.12e}, "
          f"rel defect {worst:.1e}")
    assert worst < 1e-12


@pytest.mark.parametrize("geometry", ["circle", "flower"])
@pytest.mark.parametrize("k", [1, 2])
@pytest.mark.parametrize("problem", ["elasticity", "stokes"])
def test_3_symmetry(monkeypatch, problem, geometry, k):
    """h = 0.2, tau = 1: S = (D A)[free, free] is symmetric, max |S - S^T| / max |S| < 1e-12,
    with D = +1 on the rows of sP, p, gamma and -1 on those of u, uhat (elasticity); Stokes:
    S = (D T A)[free, free] with T of test_2 and D extended by +1 on the rows of xi and -1/2
    on those of rho. For Stokes the rows of rho of T A are 2 (xi, psi)_K~ only: their entries
    in the other columns cancel by the divergence theorem on K~ = K u G_F (checked here too)."""
    A, X, fes, free, _ = operator(monkeypatch, problem, geometry, k, 1.0)
    signs = {3: -1.0, 5: -1.0}
    if problem == "stokes":
        A = (identity_rows(fes, X.D_h) @ A).tocsr()
        signs.update({7: -0.5})
        r6, r7 = fes.Range(6), fes.Range(7)
        rest = A[r7.start:r7.stop].tolil()
        rest[:, r6.start:r6.stop] = 0
        other = abs(rest.tocsr()[:, free]).max() / abs(A).max()
        print(f"rows of rho of T A outside the xi columns: {other:.1e} (relative)")
        assert other < 1e-12
    D = rows(fes, signs)
    S = (A.multiply(D[:, None])).tocsr()[free][:, free]
    defect = abs(S - S.T).max() / abs(S).max()
    print(f"symmetry {problem} {geometry} k={k}: {defect:.1e}")
    assert defect < 1e-12


# ------------------------------------------------------------------- rates ----
def rate_pair(problem, k, hs):
    out = []
    for h in hs:
        mesh = background_mesh(h)
        if problem == "elasticity":
            e, sol, D = elasticity(mesh, k, SMOOTH, en.PHI, neumann="extended")
        else:
            e, sol, D = stokes(mesh, k, st.U, st.P, sn.PHI, neumann="extended")
        out.append((e, sol))
    (e1, _), (e2, sol) = out
    return {nm: (e2[nm][0], log2(e1[nm][0] / e2[nm][0])) for nm in e1}, sol


@pytest.mark.parametrize("k", [1, 2])
@pytest.mark.parametrize("problem", ["elasticity", "stokes"])
def test_4_rates(problem, k):
    """Circle, R = 0.6, pairwise rates h = 0.1 -> 0.05: sigma, p (Stokes), u >= k + 0.8; the
    rotation is printed, not asserted (about k + 1/2 on the extended elements). Observed:
    elasticity k = 1: 2.01, 2.01 (gamma 1.38); k = 2: 2.97, 2.99 (gamma 2.69); Stokes
    k = 1: 1.93, 1.88, 2.00 (gamma 1.46); k = 2: 2.95, 2.92, 2.99 (gamma 2.68). Stokes: the
    multiplier xi_h of the pressure split is 0 on every element (|xi_h| < 1e-10)."""
    r, sol = rate_pair(problem, k, (0.1, 0.05))
    print(f"rates {problem} k={k}: " + ", ".join(f"{nm} {e:.3e} ({q:.2f})" for nm, (e, q) in r.items()))
    assert all(q >= k + 0.8 for nm, (_, q) in r.items() if nm != "gamma")
    if problem == "stokes":
        xi = sol[1].gfu.components[6].vec.FV().NumPy()
        print(f"max |xi_h| = {np.abs(xi).max():.1e}")
        assert np.abs(xi).max() < 1e-10


@pytest.mark.parametrize("k", [1, 2])
def test_5_nearly_incompressible_elasticity(k):
    """Circle, R = 0.6, h = 0.1, mu = 1, the library's data bounded in lam
    (elasticity.bounded_data): the errors of sigma, u, gamma at lam = 1e4 are within a factor
    2 of those at lam = 1 (the prototype exte.py, h = 0.025: ratios 0.68, 0.45, 0.56 for k = 1
    and 0.68, 0.46, 0.71 for k = 2)."""
    mesh = background_mesh(0.1)
    e = [elasticity(mesh, k, bounded_data(lam), en.PHI, lam=lam, neumann="extended")[0] for lam in (1.0, 1e4)]
    ratio = {nm: e[1][nm][0] / e[0][nm][0] for nm in e[0]}
    print(f"k={k}: " + ", ".join(f"{nm} {e[0][nm][0]:.3e} -> {e[1][nm][0]:.3e} (ratio {r:.2f})"
                                 for nm, r in ratio.items()))
    assert max(ratio.values()) < 2


# ------------------------------------------------------------ the switch ----
def test_6_the_default_closure_is_unchanged():
    """The default closure (no neumann argument, and neumann="extrapolated") reproduces the
    solution vectors of the code before the extended closure (commit 40579ca, stored in
    tests/data/default_closure_40579ca.npz): the disk of en.PHI, h = 0.2, k = 1, 2, the data
    of SMOOTH (elasticity, lam = mu = 1) and st.U, st.P (Stokes, mu = 1). Relative max-norm
    difference <= 1e-12, not bitwise: the stored file is compared on other machines too
    (BLAS/LAPACK and sparse solvers may differ in the last bits); on the machine that wrote
    it the vectors are bitwise equal. Any other value raises."""
    ref = np.load(Path(__file__).parent / "data" / "default_closure_40579ca.npz")
    mesh = background_mesh(0.2)
    sigma, _, f = manufactured(SMOOTH, 1.0, 1.0)
    s2, _, f2 = st.manufactured(st.U, st.P, 1.0)
    for k in (1, 2):
        for name, call in (("elasticity", lambda **kw: en.solve(mesh, k, 1.0, 1.0, f, SMOOTH, at(sigma), en.PHI,
                                                                **kw)[0]),
                           ("stokes", lambda **kw: sn.solve(mesh, k, 1.0, f2, st.U, at(s2), sn.PHI, **kw)[0])):
            old = ref[f"{name}_k{k}"]
            for kw in ({}, {"neumann": "extrapolated"}):
                new = call(**kw)[1].gfu.vec.FV().NumPy()
                d = np.abs(new - old).max() / np.abs(old).max() if new.shape == old.shape else np.inf
                print(f"{name} k={k} {kw}: relative difference {d:.1e}, bitwise {np.array_equal(new, old)}")
                assert d <= 1e-12, name
            with pytest.raises(ValueError, match="neumann"):
                call(neumann="extend")


@pytest.mark.parametrize("problem", ["elasticity", "stokes"])
def test_7_a_folded_mesh_raises_unless_allowed(monkeypatch, capsys, problem):
    """Flower, h = 0.2, k = 1, D_h with two layers of boundary elements removed (as
    tests/test_extended_poisson.py::test_10): the guard FAILs (fold); neumann="extended"
    raises, with allow_folds=True it solves and prints the report."""
    mesh, phi = background_mesh(0.2), level_set("flower", R)
    module = en if problem == "elasticity" else sn
    carved = deep(mesh, module.unfitted_domain(mesh, phi)[0], 2)
    monkeypatch.setattr(module, "unfitted_domain", lambda mesh, phi: (carved,))
    run = (lambda **kw: elasticity(mesh, 1, patch_elasticity(1), phi, neumann="extended", **kw)) \
        if problem == "elasticity" else (lambda **kw: stokes(mesh, 1, *patch_stokes(1), phi, neumann="extended", **kw))
    with pytest.raises(RuntimeError, match="fold"):
        run()
    capsys.readouterr()
    _, sol, _ = run(allow_folds=True)
    out = capsys.readouterr().out
    assert "FAIL: fold" in out and np.isfinite(sol[1].gfu.vec.FV().NumPy()).all()


@pytest.mark.parametrize("problem", ["elasticity", "stokes"])
def test_8_trace_errors_off_gamma_h(problem):
    """Flower, h = 0.2, k = 2, the patch solution of test_1: with the facets off Gamma_h
    (uhat_h has no unknown on Gamma_h), the trace errors of elasticity.errors
    (|u - uhat_h|_h, |P_M u - uhat_h|_h; Stokes: |P_M u - uhat_h|_h of stokes_stress.errors)
    are < 1e-11, as the other errors."""
    from elasticity import errors
    from ngstpm import boundary_facets
    mesh, phi = background_mesh(0.2), level_set("flower", R)
    if problem == "elasticity":
        u = patch_elasticity(2)
        sigma, gamma, f = manufactured(u, 1.0, 1.0)
        sol, D = en.solve(mesh, 2, 1.0, 1.0, f, u, at(sigma), phi, neumann="extended")
        e = errors(mesh, sol, u, sigma, gamma, D, ~boundary_facets(mesh, D)[0])
        trace = e[3:5]
    else:
        u, p = patch_stokes(2)
        sigma, gamma, f = st.manufactured(u, p, 1.0)
        sol, p_h, D = sn.solve(mesh, 2, 1.0, f, u, at(sigma), phi, neumann="extended")
        e = st.errors(mesh, sol, p_h, u, p, sigma, gamma, D, ~boundary_facets(mesh, D)[0])
        trace = e[4:5]
    print(f"{problem}: errors " + ", ".join(f"{v:.1e}" for v in e))
    assert max(e) < 1e-11 and max(trace) < 1e-11


@pytest.mark.parametrize("problem", ["elasticity", "stokes"])
def test_9_study_runs_the_extended_closure(problem):
    """study(k = 1, h = 0.2, neumann="extended") of the example runs: one row, finite
    errors below 0.5."""
    module = en if problem == "elasticity" else sn
    rows_ = module.study(1, [0.2], neumann="extended")
    e = rows_[0][0]
    print(f"{problem}: " + ", ".join(f"{v:.2e}" for v in e))
    assert len(rows_) == 1 and np.isfinite(e).all() and max(e) < 0.5


@pytest.mark.parametrize("problem", ["elasticity", "stokes"])
def test_10_zero_traction(problem):
    """Circle, h = 0.2, k = 2, traction-free hole (gN = 0, the integrands on Gamma_F are
    identically 0 and have no test function: they contribute nothing) gives the solution of
    gN written as a symbolic zero (x - x, which NGSolve does not simplify): relative max-norm
    difference <= 1e-13."""
    mesh, phi = background_mesh(0.2), level_set("circle", R)
    zero = lambda X, Y: CF((0, 0, 0, 0), dims=(2, 2))
    symbolic = lambda X, Y: CF((x - x, x - x, y - y, y - y), dims=(2, 2))
    vecs = []
    for gN in (zero, symbolic):
        if problem == "elasticity":
            _, _, f = manufactured(SMOOTH, 1.0, 1.0)
            sol, _ = en.solve(mesh, 2, 1.0, 1.0, f, SMOOTH, gN, phi, neumann="extended")
        else:
            _, _, f = st.manufactured(st.U, st.P, 1.0)
            sol, _, _ = sn.solve(mesh, 2, 1.0, f, st.U, gN, phi, neumann="extended")
        vecs.append(sol[1].gfu.vec.FV().NumPy().copy())
    d = np.abs(vecs[0] - vecs[1]).max() / np.abs(vecs[1]).max()
    print(f"{problem}: relative difference {d:.1e}")
    assert d <= 1e-13
