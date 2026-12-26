"""Steady Boussinesq equations in the mixed form of Caucao, Oyarzua and Villa-Fuentes, with the Transfer Path Method.

    sigma = nu grad u - u x u - p I,        div sigma + theta g + f_u = 0,    div u = 0,    u = 0 on Gamma,
    zeta = kappa grad theta - theta u,      div zeta + f_t = 0,               theta = theta_D on Gamma.

The rows of sigma and zeta are in RT_k, u and theta in P_k (discontinuous); the pressure is
-tr(sigma + u x u) / 2. Dirichlet data are natural, so the transfer enters in one boundary term on
Gamma_h, with the gradients written in the unknowns (d: deviatoric part):

    u(x)     =               - 1/nu    int_x^xbar (sigma_h + u_h x u_h)^d dl,
    theta(x) = theta_D(xbar) - 1/kappa int_x^xbar (zeta_h + theta_h u_h) . dl.

No penalty. Picard's iteration: heat with the last velocity, then momentum with that temperature and
the last velocity as the transporting one. It converges for small data only.
"""

import math

import numpy as np
from ngsolve import *

from ngstpm import ParametricCurve, boundary_ds, equilateral_mesh, restrict, transfer_paths, universal_mesh


def dev(m):
    return m - 0.5 * Trace(m) * Id(2)


def outer(a, b):
    return CF((a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]), dims=(2, 2))


def solve(mesh, D, gamma, k, nu, kappa, g, f_u, f_t, theta_D, tol=1e-9, maxit=60, transfer=True):
    """g: the buoyancy vector (CF); f_u, f_t: CF; theta_D: callable of the coordinates.
    transfer=False puts the value at the end of the path on Gamma_h (for comparison only).
    Returns (sigma, u, zeta, theta, number of iterations); sigma has mean trace 0. Raises RuntimeError without
    convergence."""
    path = transfer_paths(mesh, gamma, D, order=k + 4)
    n = specialcf.normal(2)
    dV = dx(definedonelements=D, bonus_intorder=2 * k + 4)
    dB = boundary_ds(mesh, D, bonus_intorder=2 * k + 4)
    S, U = restrict(HDiv(mesh, order=k, RT=True), D), restrict(L2(mesh, order=k), D)
    flow, heat = S * S * U * U * NumberSpace(mesh), S * U
    (s1, s2, u1, u2, l), (t1, t2, v1, v2, m) = flow.TnT()
    (zeta, theta), (e, q) = heat.TnT()
    sigma, tau = CF((s1, s2), dims=(2, 2)), CF((t1, t2), dims=(2, 2))
    last = GridFunction(U * U)
    w = CF(last.components)
    gf, gt = GridFunction(flow), GridFunction(heat)
    along = lambda M: CF((CF((M[0, 0], M[0, 1])).PathIntegral(path), CF((M[1, 0], M[1, 1])).PathIntegral(path)))

    momentum = BilinearForm(flow)
    momentum += (InnerProduct(dev(sigma) + outer((u1, u2), w), dev(tau)) / nu + l * Trace(tau) + m * Trace(sigma)
                 + div(t1) * u1 + div(t2) * u2 - div(s1) * v1 - div(s2) * v2) * dV
    energy = BilinearForm(heat)
    energy += (zeta * e / kappa + div(e) * theta - div(zeta) * q + theta * (w * e) / kappa) * dV
    if transfer:
        momentum += 1 / nu * InnerProduct(tau * n, along(dev(sigma))) * dB
        momentum += 1 / nu * InnerProduct(tau * n, along(dev(outer((u1, u2), w)))) * dB
        energy += 1 / kappa * (e * n) * zeta.PathIntegral(path) * dB
        energy += 1 / kappa * (e * n) * CF((theta * w[0], theta * w[1])).PathIntegral(path) * dB
    force = LinearForm(flow)
    force += ((gt.components[1] * g + f_u) * CF((v1, v2))) * dV
    source = LinearForm(heat)
    source += f_t * q * dV
    source += theta_D(*path.target) * (e * n) * dB

    size = lambda v: Integrate(InnerProduct(v, v)**2 * dV, mesh)**0.25                  # L4, the norm of the analysis
    for it in range(1, maxit + 1):
        energy.Assemble(), source.Assemble()
        gt.vec.data = energy.mat.Inverse(heat.FreeDofs(), inverse="umfpack") * source.vec
        momentum.Assemble(), force.Assemble()
        gf.vec.data = momentum.mat.Inverse(flow.FreeDofs(), inverse="umfpack") * force.vec
        u = CF(gf.components[2:4])
        change, total = size(u - w), size(u)
        for i in (0, 1):
            last.components[i].vec.data = gf.components[2 + i].vec
        if not math.isfinite(change):
            break
        if change <= tol * total:
            return CF(gf.components[:2], dims=(2, 2)), u, gt.components[0], gt.components[1], it
    raise RuntimeError(f"Boussinesq: Picard's iteration did not converge in {it} steps (large data?)")


R, C = 0.35, (0.5, 0.5)


def disk():
    return ParametricCurve(lambda t: (C[0] + R * np.cos(t), C[1] + R * np.sin(t)))


def errors(h, k, mesh=None, transfer=True, nu=1.0, kappa=1.0):
    """A dict of the errors on D_h, sigma and zeta in L2, u and theta in L4, for a smooth solution in the disk; "it":
    the iterations. mesh: (mesh, D), default the universal mesh of size h."""
    mesh, D = mesh or universal_mesh(equilateral_mesh((0, 0), (1, 1), h), disk())
    X, Y = x - C[0], y - C[1]
    psi = 100 * (R**2 - X**2 - Y**2)**2 * (1 + X)
    u = CF((psi.Diff(y), -psi.Diff(x)))
    theta_D = lambda a, b: 1 + (a - C[0]) + sin(2 * (b - C[1]))
    theta = theta_D(x, y)
    gu = CF((u[0].Diff(x), u[0].Diff(y), u[1].Diff(x), u[1].Diff(y)), dims=(2, 2))
    sigma = nu * gu - outer(u, u) - (X**2 - Y**2 + X) * Id(2)
    total = lambda f: Integrate(f * dx(definedonelements=D, bonus_intorder=8), mesh)
    sigma = sigma - 0.5 * total(Trace(sigma)) / total(CF(1)) * Id(2)
    zeta = kappa * CF((theta.Diff(x), theta.Diff(y))) - theta * u
    g = CF((0, 10))
    f_u = -CF(tuple(sigma[i, 0].Diff(x) + sigma[i, 1].Diff(y) for i in (0, 1))) - theta * g
    f_t = -(zeta[0].Diff(x) + zeta[1].Diff(y))
    sh, uh, zh, th, it = solve(mesh, D, disk(), k, nu, kappa, g, f_u, f_t, theta_D, transfer=transfer)
    norm = lambda e, r: total((InnerProduct(e, e) + 1e-30)**(r / 2))**(1 / r)
    return {"sigma": norm(sh - sigma, 2), "u": norm(uh - u, 4), "zeta": norm(zh - zeta, 2),
            "theta": norm(th - theta, 4), "it": it}


if __name__ == "__main__":
    for k in (0, 1, 2):
        prev = None
        for h in (1 / 8, 1 / 16, 1 / 32):
            e = errors(h, k)
            rate = lambda c: f"({math.log2(prev[c] / e[c]):.2f})" if prev else "      "
            print(f"k={k} h={h:.4f}  " + "  ".join(f"{c} {e[c]:.3e} {rate(c)}" for c in ("sigma", "u", "zeta", "theta"))
                  + f"  {e['it']} iterations", flush=True)
            prev = e
