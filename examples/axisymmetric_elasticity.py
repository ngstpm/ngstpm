"""Axisymmetric (no torsion) linear elasticity in stress-displacement-rotation form, mixed HDG with
weakly symmetric stress, fitted mesh of the meridian half-plane (x, y) = (z, r): the solver of
axisymmetric_stress.py with the compliance of 3D isotropic linear elasticity instead of the
deviatoric one, and a zero-order term (mass / Newmark coefficient beta, for the time steppers).
Displacement eta = (eta_z, eta_r), meridian stress sigma, hoop stress s = sigma_thth,

    A_m(sigma, s) - grad eta + S(gamma) = 0,   A_h(sigma, s) - eta_r/r = 0,   sigma = sigma^t,
    beta eta - (1/r) div(r sigma) + (s/r) e_r = f,

A^3D sigma^3D = sigma^3D/(2 mu) - lam/(2 mu (3 lam + 2 mu)) tr(sigma^3D) I, tr sigma^3D = tr sigma + s,
A_m its meridian part (2x2), A_h its hoop part (lam = inf: the fluid's dev(sigma^3D)/(2 mu)).
Rows ((., .)_r, <., .>_r weighted by r; (., .)_K unweighted), tau_S = tau mu:

    (A_m, tau)_r + (A_h, t)_r - (grad eta, tau)_r + <eta - etahat, tau n>_r - (eta_r, t)_K
        + (S(gamma), tau)_r + (xi, tr tau + t)_r = 0
    (sigma, S(eta'))_r = 0
    (sigma, grad v)_r + (s, v_r)_K + beta (eta, v)_r - <sigma_hat n, v>_r = (f, v)_r
    (tr sigma + s - rho, chi)_r = 0,   <etahat . n, psi>_r,dK - (rho, psi)_r / (3 lam + 2 mu) = 0
    <sigma_hat n, mu>_r = 0 (interior),   <sigma_hat n, mu>_r = <gN, mu>_r (Neumann faces),
    sigma_hat n = sigma n - tau_S (eta - etahat),   etahat = P_M g on the Dirichlet faces.

The pressure split (xi local, rho global P_0: the element mean of tr sigma^3D) is the exact
reformulation of elasticity.forms(split): tested with (tau, t) = (c I, c), the first row gives
(tr sigma^3D, 1)_r,K / (3 lam + 2 mu) = <etahat . n, 1>_r,dK (the r-weighted volume change of K),
so xi_h = 0; it is the fluid's row of axisymmetric_stress.py at lam = inf, and it keeps the spaces of
axisymmetric_stress.spaces. Axis faces (r = 0): every face integral vanishes, etahat there is
marked Dirichlet (value 0, no effect), eta_r = 0 is not imposed (as the fluid's u_r).

Observed (tests/test_axisymmetric_elasticity.py; manufactured eta = (sin(pi z) exp(-r^2),
r cos(pi z) cos(pi r / 2)) on the unit square, axis r = 0, Neumann z = 1, Dirichlet elsewhere,
r-weighted L2, E = 1, beta = 1), EOCs of eta, sigma, s, gamma at n = 16 -> 32:
k = 1: 1.96, 1.92, 1.87, 1.90; k = 2: 2.97, 2.91, 2.86, 2.84; k = 3: 3.98, 4.04, 3.95, 4.06 (nu = 0.3);
the same at nu = 0.49 with errors x 16 (the exact stress grows with lam). No locking: with the
bounded data (bounded(lam)) the k = 2 errors at n = 32 are 1.34e-5, 1.99e-5, 1.27e-5, 2.78e-5 at
nu = 0.49999999 against 1.73e-5, 2.54e-5, 1.67e-5, 3.93e-5 at nu = 0.3. Axial stretch plus uniform
radial expansion: exact (4e-15); Lame's thick cylinder: k + 1 (k = 1, 2).
"""
import numpy as np
from ngsolve import *

from axisymmetric_stress import fields
from elasticity import free_dofs, lame, skew, solve_linear_system, spaces as el_spaces, stress
from ngstpm import restrict

R = y                                   # the weight
INF = float("inf")


def spaces(mesh, order, dirichlet, D=None):
    """axisymmetric_stress.spaces on the elements of D: (sigma_P, p, -, eta, gamma, etahat, xi, rho,
    s), and the BitArray of the p dofs in use."""
    fes, top = el_spaces(mesh, order, dirichlet, D, split=True)
    hoop = L2(mesh, order=order)
    return fes * (hoop if D is None else restrict(hoop, D)), top


def compliance(sigma, s, lam, mu):
    """(A_m, A_h): the meridian and hoop parts of A^3D (lam = inf: dev(sigma^3D)/(2 mu))."""
    c = 1 / (6 * mu) if lam == INF else lam / (2 * mu * (3 * lam + 2 * mu))
    tr = Trace(sigma) + s
    return sigma / (2 * mu) - c * tr * Id(2), s / (2 * mu) - c * tr


def rows(lhs, rhs, trial, test, lam, mu, f, tau=1.0, beta=0.0, D=None):
    """The weighted local rows and the mass rows of the module docstring on the elements of D
    (lam = inf: axisymmetric_stress.rows); returns sigma_hat n."""
    n = specialcf.normal(2)
    dV = dx(definedonelements=D, bonus_intorder=2)
    dS = dx(element_boundary=True, definedonelements=D, bonus_intorder=2)
    (sP, p, _, u, gam, uhat, xi, rho, s), (tP, q, _, v, eta, muh, chi, psi, t) = trial, test
    sigma, tau_ = stress(sP, p), stress(tP, q)
    Am, Ah = compliance(sigma, s, lam, mu)
    sigmahat_n = sigma * n - tau * mu * (u - uhat)
    lhs += (InnerProduct(Am, tau_) + Ah * t - InnerProduct(grad(u), tau_) + InnerProduct(skew(gam), tau_)
            + xi * (Trace(tau_) + t)) * R * dV - u[1] * t * dV + (u - uhat) * (tau_ * n) * R * dS
    lhs += InnerProduct(sigma, skew(eta)) * R * dV
    lhs += InnerProduct(sigma, grad(v)) * R * dV + s * v[1] * dV - sigmahat_n * v * R * dS
    if beta:
        lhs += beta * u * v * R * dV
    rhs += f * v * R * dV
    lhs += (Trace(sigma) + s - rho) * chi * R * dV + (uhat * n) * psi * R * dS
    if lam != INF:
        lhs += -rho * psi / (3 * lam + 2 * mu) * R * dV
    return sigmahat_n


def solve(mesh, order, lam, mu, f, g, gN=None, beta=0.0, dirichlet="inlet|wall", neumann="outlet", tau=1.0, D=None):
    """One solve on the elements of D (default: all): etahat = g on the faces of dirichlet,
    sigma_hat n = gN (vector CF, zero if None) on those of neumann, the axis faces (if any) inert.
    Returns gfu (the components of spaces)."""
    fes, top = spaces(mesh, order, dirichlet + "|axis", D)
    trial, test = fes.TnT()
    lhs = BilinearForm(fes, condense=True)
    rhs = LinearForm(fes)
    sigmahat_n = rows(lhs, rhs, trial, test, lam, mu, f, tau, beta, D)
    lhs += sigmahat_n * test[5] * R * dx(element_boundary=True, definedonelements=D, bonus_intorder=2)
    if gN is not None:
        rhs += gN * test[5] * R * ds(neumann, skeleton=True, bonus_intorder=2)
    gfu = GridFunction(fes)
    gfu.components[5].Set(g, BND, definedon=mesh.Boundaries(dirichlet))
    solve_linear_system(lhs, rhs, gfu, free_dofs(fes, top, True))
    return gfu


def manufactured(W, G, Wr_r, lam, mu, beta=0.0, p=None):
    """Exact fields of the displacement (or velocity) (W, r G), G even in r so that eta_r = r G is
    regular on the axis; Wr_r = W_r / r (given in closed form: on the axis CF.Diff would divide
    0 / 0). The isotropic part of the 3D stress is lam tr(eps^3D), or -p if p is given (Stokes,
    W_z + 2 G + r G_r = 0). Returns eta, the meridian stress, the hoop stress s, gamma and the
    load f = beta eta - (1/r) div(r sigma) + (s/r) e_r, with sigma_zr / r = mu (W_r/r + G_z),
    (sigma_rr - s)/r = 2 mu G_r by hand."""
    Wz, Wr, Gz, Gr = W.Diff(x), W.Diff(y), G.Diff(x), G.Diff(y)
    ezz, err, ezr = Wz, G + y * Gr, (Wr + y * Gz) / 2
    iso = lam * (ezz + err + G) if p is None else -p
    sig = CF((2 * mu * ezz + iso, 2 * mu * ezr, 2 * mu * ezr, 2 * mu * err + iso), dims=(2, 2))
    eta = CF((W, y * G))
    f = beta * eta - CF((sig[0, 0].Diff(x) + sig[0, 1].Diff(y) + mu * (Wr_r + Gz),
                         sig[1, 0].Diff(x) + sig[1, 1].Diff(y) + 2 * mu * Gr))
    return eta, sig, 2 * mu * G + iso, (Wr - y * Gz) / 2, f


# the manufactured displacement of the tests: W = sin(pi z) exp(-r^2), G = cos(pi z) cos(pi r / 2)
DISPLACEMENT = (sin(pi * x) * exp(-y * y), cos(pi * x) * cos(pi * y / 2), -2 * sin(pi * x) * exp(-y * y))
# the velocity of the psi-solution of tests/test_axisymmetric_ns.py (div^3D = 0): W = psi_r / r,
# r G = -psi_z / r, psi = r^2 (1 + r^2) sin(pi z)
DIVFREE = (sin(pi * x) * (2 + 4 * y * y), -pi * cos(pi * x) * (1 + y * y), 8 * sin(pi * x))


def bounded(lam):
    """DIVFREE + DISPLACEMENT / lam: sigma and f stay bounded as lam -> inf (elasticity.bounded_data)."""
    return tuple(a + b / lam for a, b in zip(DIVFREE, DISPLACEMENT))


def errors(mesh, gfu, eta, sig, s, gam, k, D=None):
    """r-weighted L2(D) errors of eta, sigma, s, gamma."""
    sh, s_h, uh, gh, _, _ = fields(gfu)
    dV = dx(definedonelements=D, bonus_intorder=k + 4)
    e = lambda a: sqrt(Integrate(InnerProduct(a, a) * y * dV, mesh))
    return [e(uh - eta), e(sh - sig), e(s_h - s), e(gh - gam)]


def unit_square(n):
    """(0, 1)^2 in (z, r): axis r = 0, outlet z = 1, wall r = 1, inlet z = 0."""
    from netgen.geom2d import SplineGeometry
    geo = SplineGeometry()
    p = [geo.AppendPoint(*q) for q in ((0, 0), (1, 0), (1, 1), (0, 1))]
    for i, bc in enumerate(("axis", "outlet", "wall", "inlet")):
        geo.Append(["line", p[i], p[(i + 1) % 4]], bc=bc)
    return Mesh(geo.GenerateMesh(maxh=1 / n))


def study(k, ns, nu=0.3, E=1.0, beta=1.0, data=None):
    """EOC table of the manufactured DISPLACEMENT (or bounded(lam) if data == "bounded") on
    unit_square(n), n in ns."""
    lam, mu = lame(E, nu)
    eta, sig, s, gam, f = manufactured(*(bounded(lam) if data == "bounded" else DISPLACEMENT), lam, mu, beta)
    gN = sig * CF((1, 0))
    print(f"k = {k}, E = {E}, nu = {nu}, beta = {beta}" + (", bounded data" if data == "bounded" else ""))
    print(f"  {'n':>4}" + "".join(f"  {c:>9}  eoc " for c in ("|e-eh|", "|s-sh|", "|t-th|", "|g-gh|")))
    prev, out = None, []
    for n in ns:
        mesh = unit_square(n)
        e = errors(mesh, solve(mesh, k, lam, mu, f, eta, gN, beta), eta, sig, s, gam, k)
        line = f"  {n:4d}"
        for j, ej in enumerate(e):
            r = f"{np.log2(prev[1][j] / ej) / np.log2(n / prev[0]):4.2f}" if prev else "  - "
            line += f"  {ej:9.3e}  {r}"
        print(line)
        prev = (n, e)
        out.append(e)
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--k", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--n", type=int, nargs="+", default=[4, 8, 16, 32])
    ap.add_argument("--nu", type=float, nargs="+", default=[0.3, 0.49])
    ap.add_argument("--bounded", action="store_true", help="the data bounded(lam) (locking check)")
    a = ap.parse_args()
    for nu in a.nu:
        for k in a.k:
            study(k, a.n, nu, data="bounded" if a.bounded else None)
