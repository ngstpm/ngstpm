"""Linear elasticity on Omega = {phi < 0} with a traction condition on the unfitted
part Gamma = {phi = 0} of its boundary, sigma nu = gN nu (nu the outward normal), and
u = g on the fitted part (the boundary of the box).

Two closures of the traction condition on the carved mesh, neumann="extrapolated"
(default) or "extended":

"extrapolated": as elasticity_tpm.py, but the equation of uhat on Gamma_h is the
traction transferred to the end xbar of the path,

    (E sigma_h)(xbar) nubar - tau_S (u_h - uhat)(x) = gN(xbar) nubar,

with sigma_h the P_k part of the stress (the bubbles have no normal trace on Gamma_h;
full=True also extrapolates their curl, which is less accurate: for k = 1 the errors
then stagnate on h = 0.2, 0.1, 0.05). Displacements of degree k are reproduced to
roundoff; as in poisson_tpm_neumann.py, the flux transferred over paths of length
O(h) is less robust than the transferred trace, and the rates are irregular.

"extended" (X-TPM-HDG, as poisson_tpm_neumann.py with sigma in the role of -q): the
rows of elasticity.hdg_rows are posed on the extended elements K u G_F (the whole
stress, matrix bubbles included, extended polynomially; f must be defined in the
gap), the traces on Gamma_F and on the sides are eliminated in closed form (see
extended_rows), the facet unknowns on Gamma_h are unused and the unknowns of the
extended elements stay in the condensed system. full is ignored. A geometric guard
(X.check()) prints its warnings (folded gap regions among them) and refuses its
FAILs (vertex topology) unless allow_folds=True; it prints its
warnings. Order k + 1 for sigma and u; the rotation loses about half an order on the
extended elements.
"""

from ngsolve import *

from elasticity import HEADER, _bubble, compliance, eoc_line, errors, finish, forms, lame, manufactured, skew, \
    spaces, stress
from elasticity_tpm import at, gamma_ds, path_ratio, prune as prune_domain
from ngstpm import boundary_facets, extended_elements, interior_ds, transfer_paths, unfitted_domain
from poisson_tpm import background_mesh


def solve(mesh, order, lam, mu, f, g, gN, phi, tau=1.0, full=False, prune=False, neumann="extrapolated",
          allow_folds=False):
    """g: the displacement on the box (CF); gN(X, Y): the stress at xbar (2x2 CF; with
    neumann="extended", at the points of Gamma_F). With prune, D_h is pruned as in
    elasticity_tpm.prune. neumann: "extrapolated" or "extended" (see the module).
    Returns (sigma_h, u_h, gamma_h, uhat_h, ustar_h) and D."""
    if neumann not in ("extrapolated", "extended"):
        raise ValueError(f"neumann={neumann!r}: use 'extrapolated' or 'extended'")
    D = unfitted_domain(mesh, phi)[0]
    if prune:
        D = prune_domain(mesh, phi, D)
    p = transfer_paths(mesh, phi, D, order=order + 4)                 # x -> p.target on Gamma
    xbar, nubar = p.target, p.target_normal
    dB = gamma_ds(mesh, D, bonus_intorder=max(6, 2 * order))         # Gamma_h

    fes, top = spaces(mesh, order, ".*", D)
    if neumann == "extended":
        X = extended_guarded(p, order, allow_folds, "elasticity_tpm_neumann")
        X.setup(fes)                                                  # before the BilinearForm
        lhs, rhs = BilinearForm(fes, condense=True), LinearForm(fes)
        trial, test = fes.TnT()
        extended_rows(X, lhs, rhs, trial, test, lam, mu, f, gN, tau)
        return finish(lhs, rhs, fes, top, (g, BND, mesh.Boundaries(".*")), mesh, order, lam, mu, D), D

    lhs, rhs, (sP, w1, w2, u, gam, uhat), muh, sigmahat_n = forms(fes, lam, mu, f, tau, D)
    lhs += sigmahat_n * muh * interior_ds(mesh, D)
    sigma_bar = stress(sP, w1, w2, at=xbar) if full else sP.Extrapolate(xbar)
    lhs += (sigma_bar * nubar - tau * mu * (u - uhat)) * muh * dB
    rhs += gN(*xbar) * nubar * muh * dB
    return finish(lhs, rhs, fes, top, (g, BND, mesh.Boundaries(".*")), mesh, order, lam, mu, D), D


def extended_guarded(p, order, allow_folds, name):
    """extended_elements(p) after its guard: a WARN is printed, a FAIL is printed and
    raises unless allow_folds."""
    X = extended_elements(p, order=order, allow_folds=allow_folds)
    report = X.check()
    if report.verdict != "PASS":
        print(f"{name}: {report}")
    X.require_valid()
    return X


def extended_rows(X, lhs, rhs, trial, test, lam, mu, f, gN, tau=1.0):
    """The rows of elasticity.hdg_rows on the extended elements K~ = K u G_F, with the
    equation of uhat on the interior facets and the traction sigma nu = gN on Gamma
    (lam = inf: Stokes). trial, test: (sP, p, -, u, gamma, uhat[, xi, rho]) of
    elasticity.spaces, with X.setup(fes) called; gN(X, Y) the stress (2x2 CF).
    On every element (D_h, gap regions on X.dx; tau* = tau mu):

        (A sigma, tau)_K~ - (grad u, tau)_K~ + (S(gamma), tau)_K~ + <u - uhat, tau n>_dK~ = 0,
        (sigma, S(eta))_K~ = 0,
        (sigma, grad v)_K~ - <sigma_hat n, v>_dK~ = (f, v)_K~,   sigma_hat n = sigma n - tau* (u - uhat),

    dK~ = the facets of K off Gamma_h (X.dF, outward n), Gamma_F (X.dGamma, outward
    X.nu) and the sides (X.dS, outward +X.nS from a, -X.nS from b). On X.dF uhat is
    the facet unknown and <sigma_hat n, mu> = 0 on the interior facets (conservation).
    On Gamma_F: sigma_hat nu = gN, so u - uhat = (sigma nu - gN)/tau* and
        <u - uhat, tau nu> -> <sigma nu, tau nu>/tau* - <gN, tau nu>/tau*,
        -<sigma_hat nu, v> -> -<gN, v>.
    On a side: a sees sigma_hat nS = sigma_a nS - tau* (u_a - uhat), b sees
    -sigma_b nS - tau* (u_b - uhat); one trace and opposite fluxes (the two sum to 0):
        uhat = (u_a + u_b)/2 - (sigma_a - sigma_b) nS/(2 tau*),
        sigma_hat nS = (sigma_a + sigma_b) nS/2 - tau* (u_a - u_b)/2,
    and the rows of a and b get <u_a - uhat, tau_a nS> - <u_b - uhat, tau_b nS> and
    -<sigma_hat nS, v_a - v_b>. Nothing on Gamma_h. The bubbles of sigma (b_K a
    GridFunction, its gradient and the Hessian of p) are K's polynomials in the gap,
    on Gamma_F and on the sides, as every trial and test function there.

    With the pressure split (xi, rho: Stokes, stokes_stress.forms) the rows
        (xi, tr tau)_K~ in the first,  (tr sigma - rho, chi)_K~ = 0,
        <uhat . n, psi>_dK~ [- (rho, psi)_K~ / (2 (lam + mu))] = 0,
    with uhat . nu = (u - (sigma nu - gN)/tau*) . nu on Gamma_F and the side trace above:
    on every element <uhat . n, 1>_dK~ = 2 (xi, 1)_K~ by the first row with tau = I
    (divergence theorem on K~), so the mass balance holds on the extended elements."""
    mesh = X.mesh
    n, nu, nS = specialcf.normal(2), X.nu, X.nS
    tS = tau * mu
    (sP, p, _, u, gam, uhat), (tP, q, _, v, eta, muh) = trial[:6], test[:6]
    sigma, tau_ = stress(sP, p), stress(tP, q)
    sigmahat_n = sigma * n - tS * (u - uhat)
    gN_nu = gN(x, y) * nu

    lhs += (InnerProduct(compliance(sigma, lam, mu), tau_) - InnerProduct(grad(u), tau_)
            + InnerProduct(skew(gam), tau_)) * X.dx + (u - uhat) * (tau_ * n) * X.dF
    lhs += InnerProduct(sigma, skew(eta)) * X.dx
    lhs += InnerProduct(sigma, grad(v)) * X.dx - sigmahat_n * v * X.dF
    rhs += f * v * X.dx
    lhs += sigmahat_n * muh * interior_ds(mesh, X.D_h)

    lhs += (sigma * nu) * (tau_ * nu) / tS * X.dGamma                 # Gamma_F
    rhs += gN_nu * (tau_ * nu) / tS * X.dGamma + gN_nu * v * X.dGamma

    sa, sb, ta, tb = (side_stress(w, s, c) for w, s, c in ((X.a, sP, p), (X.b, sP, p), (X.a, tP, q), (X.b, tP, q)))
    uS = X.avg(u) - (sa - sb) * nS / (2 * tS)                         # sides
    sS = (sa + sb) * nS / 2 - tS / 2 * X.jump(u)
    lhs += ((X.a(u) - uS) * (ta * nS) - (X.b(u) - uS) * (tb * nS) - sS * X.jump(v)) * X.dS

    if len(trial) == 8:                                               # pressure split
        (xi, rho), (chi, psi) = trial[6:], test[6:]
        lhs += (xi * Trace(tau_) + (Trace(sigma) - rho) * chi) * X.dx
        lhs += (uhat * n) * psi * X.dF
        lhs += ((u - sigma * nu / tS) * nu) * psi * X.dGamma
        rhs += -(gN_nu * nu) / tS * psi * X.dGamma
        lhs += (uS * nS) * X.jump(psi) * X.dS
        if lam != float("inf"):
            lhs += -rho * psi / (2 * (lam + mu)) * X.dx


def side_stress(w, sP, p):
    """elasticity.stress(sP, p) on element a (w = X.a) or b (w = X.b) of a side: every
    trial/test function and GridFunction wrapped in w."""
    b = _bubble(p.space.mesh)
    gp, H, bw, gb = w(grad(p)), w(p.Operator("hesse")), w(b), w(grad(b))
    d = lambda i, j: gb[j] * gp[i] + bw * H[i, j]                     # d_j (b p_i)
    return w(sP) + CF((d(0, 1), -d(0, 0), d(1, 1), -d(1, 0)), dims=(2, 2))


PHI =lambda X, Y: 0.6 - sqrt(X * X + Y * Y)                         # (-1.3, 1.3)^2 minus a disk


def study(order, hs, nu=0.3, full=False, prune=False, record=None, neumann="extrapolated", allow_folds=False):
    """EOC table; record: a study_io.Record that collects the levels; neumann, allow_folds:
    as in solve ("extended": the trace errors off Gamma_h, see elasticity.errors)."""
    lam, mu = lame(1.0, nu)
    u = CF((sin(pi * x) * cos(pi * y), cos(pi * x) * sin(pi * y)))
    sigma, gamma, f = manufactured(u, lam, mu)
    print(f"traction on the hole, k = {order}, nu = {nu}" + (", whole sigma" if full else "")
          + (", pruned" if prune else ", not pruned") + (", extended" if neumann == "extended" else ""))
    print(HEADER + "      R   #D_h  removed")
    prev, rows = None, []
    for h in hs:
        mesh = background_mesh(h)
        sol, D = solve(mesh, order, lam, mu, f, u, at(sigma), PHI, full=full, prune=prune, neumann=neumann,
                       allow_folds=allow_folds)
        facets = None if neumann == "extrapolated" else ~boundary_facets(mesh, D)[0]
        e = errors(mesh, sol, u, sigma, gamma, D, facets)
        R = path_ratio(mesh, PHI, D)
        removed = unfitted_domain(mesh, PHI)[0].NumSet() - D.NumSet()
        print(eoc_line(h, e, prev) + f"  {R:5.3f}  {D.NumSet():5d}  {removed:7d}")
        if record is not None:
            record.add(h, mesh, e, sol[1].gfu, R=R, nD=D.NumSet(), removed=removed)
        prev = (h, e)
        rows.append((e, R, D.NumSet(), removed))
    return rows


if __name__ == "__main__":
    from elasticity import COLUMNS
    from study_io import Record, parse, parser, run_defaults, save

    p = parser(__doc__, ["traction"])
    p.add_argument("--nu", type=float, default=0.3, help="Poisson ratio (default 0.3)")
    p.add_argument("--prune", action="store_true", help="prune D_h (MATLAB rules)")
    p.add_argument("--full", action="store_true", help="extrapolate the whole stress (default: P_k part)")
    p.add_argument("--neumann", choices=("extrapolated", "extended"), default="extrapolated",
                   help="closure of the traction condition (default extrapolated)")
    p.add_argument("--allow-folds", action="store_true", help="extended: solve despite a FAIL of the guard (folds are only a WARN)")
    a = parse(p)
    if a.k is None:
        # one process per case, within 2 GB each (k = 2 at h = 0.025 needs about 4 GB: not a default)
        run_defaults(__file__, [["--k", k, "--h", *hs]
                                for k, hs in ((1, (0.2, 0.1, 0.05, 0.025)), (2, (0.2, 0.1, 0.05)))])
    else:
        record = Record(COLUMNS)
        study(a.k, a.h, nu=a.nu, full=a.full, prune=a.prune, record=record, neumann=a.neumann,
              allow_folds=a.allow_folds)
        if a.out:
            save(a.out, record, dict(driver="elasticity_tpm_neumann", case=a.case, k=a.k, E=1.0,
                                     nu=a.nu, tau=1.0, full=a.full, prune=a.prune, neumann=a.neumann))
