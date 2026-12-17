"""-Delta u = f in Omega = {phi < 0} with a Neumann condition on the unfitted
part Gamma = {phi = 0} of its boundary, q . nu = gN (q = -grad u, nu the
outward normal), and u = g on the fitted part (the boundary of the box).

Two closures of the condition on the carved mesh, neumann="extrapolated"
(default) or "extended":

"extrapolated": as poisson_tpm.py, but the equation of uhat on Gamma_h is the
flux transferred to the end xbar of the path,

    (E q_h)(xbar) . nu(xbar) + tau (u_h - uhat)(x) = gN(xbar).

Polynomial solutions of degree k are reproduced to roundoff. With paths of
length O(h) the transferred flux is less robust than the transferred trace
of poisson_tpm.py: the errors decrease, but below order k+1.

"extended" (X-TPM-HDG): every element with a facet on Gamma_h is extended by
the gap region swept by its transfer paths, the HDG equations are posed on
the extended elements, and the traces on Gamma_F (the image of the facet on
Gamma) and on the sides (the paths from the vertices of Gamma_h) are
eliminated in closed form; the facet unknowns on Gamma_h are unused, the
(q, u) unknowns of the extended elements stay in the condensed system. f must
be defined in the gap. A geometric guard (X.check()) prints its warnings
(folded gap regions among them) and refuses the FAILs (vertex topology)
unless allow_folds=True. Order k+1 for q and u.
"""

from math import log2

from ngsolve import *

from poisson import solve_linear_system
from poisson_tpm import background_mesh
from ngstpm import boundary_ds, extended_elements, interior_ds, restrict, transfer_paths, unfitted_domain


def solve(mesh, order, f, g, gN, phi, tau=1.0, neumann="extrapolated", allow_folds=False):
    if neumann not in ("extrapolated", "extended"):
        raise ValueError(f"neumann={neumann!r}: use 'extrapolated' or 'extended'")
    inner = unfitted_domain(mesh, phi)[0]
    p = transfer_paths(mesh, phi, inner, order=order + 4)             # x -> p.target on Gamma
    xbar, nubar = p.target, p.target_normal                           # nubar: normal of Gamma at xbar

    n = specialcf.normal(mesh.dim)
    dV = dx(definedonelements=inner)
    dS = dx(element_boundary=True, definedonelements=inner)
    dI = interior_ds(mesh, inner)                                     # interior facets
    dB = boundary_ds(mesh, inner, bonus_intorder=max(6, 2 * order))   # Gamma_h

    V = restrict(VectorL2(mesh, order=order), inner)
    W = restrict(L2(mesh, order=order), inner)
    M = restrict(FacetFESpace(mesh, order=order, dirichlet=".*"), inner)
    fes = V * W * M

    (q, u, uhat), (r, v, mu) = fes.TnT()
    qhat_n = q*n + tau*(u - uhat)

    if neumann == "extended":
        X = extended_elements(p, order=order, allow_folds=allow_folds)
        report = X.check()
        if report.verdict != "PASS":
            print(f"poisson_tpm_neumann: {report}")
        X.require_valid()                                             # FAIL raises unless allow_folds
        X.setup(fes)                                                  # before the BilinearForm
        return _solve_extended(X, fes, f, g, gN, tau), inner

    lhs = BilinearForm(fes, condense=True)
    rhs = LinearForm(fes)

    lhs += q*r*dV - u*div(r)*dV + uhat*(r*n)*dS

    lhs += -q*grad(v)*dV + qhat_n*v*dS
    rhs += f * v * dV

    lhs += qhat_n * mu * dI
    lhs += (q.Extrapolate(xbar)*nubar + tau*(u - uhat)) * mu * dB
    rhs += gN(*xbar) * nubar * mu * dB

    gfu = GridFunction(fes)
    gfu.components[2].Set(g, definedon=mesh.Boundaries(".*"))
    solve_linear_system(lhs, rhs, gfu)
    return gfu.components, inner


def _solve_extended(X, fes, f, g, gN, tau):
    """The HDG equations on an extended element K~ = K u G_F, integrated by parts:

        (q, r)_K~ - (u, div r)_K~ + <uhat, r.n>_dK~ = 0,
        -(q, grad v)_K~ + <qhat.n, v>_dK~ = (f, v)_K~,

    dK~ = the facets of K off Gamma_h (X.dF, outward normal n), Gamma_F (X.dGamma,
    normal X.nu) and the sides (X.dS, normal +X.nS seen from a, -X.nS from b).
    On X.dF: uhat is the facet unknown, qhat.n = q.n + tau (u - uhat), and the
    facet equation <qhat.n, mu> = 0 on interior facets (conservation).
    On Gamma_F: qhat.nu = gN, so uhat = u + (q.nu - gN)/tau and
        <uhat, r.nu> -> <u + q.nu/tau, r.nu> - <gN/tau, r.nu>,  <qhat.nu, v> -> <gN, v>.
    On a side: a sees qhat.nS = q_a.nS + tau (u_a - uhat), b sees
    -q_b.nS + tau (u_b - uhat); the two must cancel (one trace, opposite fluxes):
        uhat = (u_a + u_b)/2 + (q_a - q_b).nS/(2 tau),
        qhat.nS = (q_a + q_b).nS/2 + tau (u_a - u_b)/2.
    Summed over a and b: <uhat, (r_a - r_b).nS> + <qhat.nS, v_a - v_b>.
    Nothing on Gamma_h; data gN(x, y).nu at the points of Gamma_F."""
    mesh = fes.mesh
    n = specialcf.normal(mesh.dim)
    (q, u, uhat), (r, v, mu) = fes.TnT()
    qhat_n = q*n + tau*(u - uhat)
    gN_nu = gN(x, y) * X.nu

    lhs = BilinearForm(fes, condense=True)
    rhs = LinearForm(fes)

    lhs += q*r*X.dx - u*div(r)*X.dx + uhat*(r*n)*X.dF
    lhs += -q*grad(v)*X.dx + qhat_n*v*X.dF
    rhs += f * v * X.dx
    lhs += qhat_n * mu * interior_ds(mesh, X.D_h)

    lhs += (u + q*X.nu/tau) * (r*X.nu) * X.dGamma                    # Gamma_F
    rhs += gN_nu/tau * (r*X.nu) * X.dGamma - gN_nu * v * X.dGamma

    uS = X.avg(u) + X.jump(q)*X.nS/(2*tau)                            # sides
    qS = X.avg(q)*X.nS + tau/2*X.jump(u)
    lhs += (uS * (X.jump(r)*X.nS) + qS * X.jump(v)) * X.dS

    gfu = GridFunction(fes)
    gfu.components[2].Set(g, definedon=mesh.Boundaries(".*"))
    solve_linear_system(lhs, rhs, gfu)
    return gfu.components


if __name__ == "__main__":
    phi = lambda X, Y: 0.6 - sqrt(X*X + Y*Y)                          # (-1.3, 1.3)^2 minus a disk
    uex = sin(pi * x) * cos(pi * y)
    qex = lambda X, Y: CF((-pi * cos(pi * X) * cos(pi * Y), pi * sin(pi * X) * sin(pi * Y)))
    f = 2 * pi**2 * uex

    closures = ("extrapolated", "extended")
    for k in (1, 2, 3):
        print(f"k = {k}" + "".join(f"   {c + ':':42s}" for c in closures))
        prev = {}
        for maxh in (0.2, 0.1, 0.05, 0.025):
            mesh = background_mesh(maxh)
            line = f"  h={maxh:5.3f}"
            for c in closures:
                (qh, uh, _), inner = solve(mesh, k, f, uex, qex, phi, neumann=c)
                dV = dx(definedonelements=inner, bonus_intorder=6)
                eu = sqrt(Integrate((uh - uex) ** 2 * dV, mesh))
                eq = sqrt(Integrate((qh - qex(x, y)) ** 2 * dV, mesh))
                if c in prev:
                    ru, rq = log2(prev[c][0] / eu), log2(prev[c][1] / eq)
                    line += f"  |u-uh|={eu:.3e} ({ru:.2f})  |q-qh|={eq:.3e} ({rq:.2f})"
                else:
                    line += f"  |u-uh|={eu:.3e}         |q-qh|={eq:.3e}       "
                prev[c] = (eu, eq)
            print(line)
