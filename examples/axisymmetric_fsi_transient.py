"""Transient axisymmetric FSI, fixed interface, Stokes fluid: the time-marching scheme of the article
(articles/cmame-tpm-hdg, Section "Convergence rates for a time-dependent problem") and of
fsi_transient.py, on the forms of axisymmetric_fsi.assemble (every integral weighted by r),

    rho_F du_F/dt - (1/r) div(r sigma_F) + (s_F/r) e_r = b_F,
    rho_S eta'' + K_S eta - (1/r) div(r sigma_S) + (s_S/r) e_r = b_S,
    u_F - eta' = g_0,   sigma_F n_F + sigma_S n_S = g_nu,0       on Sigma.

One step t^n -> t^{n+1}, all data at t^{n+1}:
  fluid, theta-method in acceleration form (theta = 1 at the first step, 1/2 after):
      beta_F = rho_F/(theta dt),  f_F = b_F + M_F (u^n/(theta dt) + ((1-theta)/theta) a^n),
      a^{n+1} = (u^{n+1} - u^n)/(theta dt) - ((1-theta)/theta) a^n;
  solid, Newmark (beta = 1/4, gamma = 1/2) in displacement form:
      beta_S = 4 rho_S/dt^2 + K_S,  f_S = b_S + M_S (4 eta^n/dt^2 + 4 v^n/dt + a^n),
      a^{n+1} = 4 (x^{n+1} - x^n - dt v^n)/dt^2 - a^n,  v^{n+1} = v^n + dt (a^n + a^{n+1})/2,
      for every solid dof x (sigma_S, s_S, eta, gamma_S, etahat alike);
  kinematic row (alpha_S = 2/dt), the solid history carried to Sigma by the transfer operator:
      T(uhat_F) - alpha_S T(etahat) = g_0 - alpha_S K_2 (U + (dt/2) V),
      i.e. g = g_0 - (2/dt) T(etahat^n, q^n_eta) - T(vhat^n, q^n_v) (the article's g with g_0 = 0),
      K_2 = <T(etahat; A_m,S + S(gamma_S)), mu_S>_r on Gamma_h^S (fitted: <etahat, mu_S>_r on Sigma),
      so that uhat_F = v^{n+1} on Sigma with v^{n+1} = 2 (eta^{n+1} - eta^n)/dt - v^n.
M_F = rho_F (u, v)_r, M_S = rho_S (eta, v)_r and K_2 are assembled once (non-condensed) and applied to
the state vectors U, V, A (value, velocity, acceleration of all dofs; the fluid uses U, A); the
condensed matrix is factorised once per theta (twice per run). Initial state (convergence runs):
the solid U, V, A are the HDG solutions of the steady solid problem with the exact eta, eta', eta''
at t = 0 as Dirichlet data on all of its boundary and the matching static loads (Transient.elliptic;
the article's initial stresses); the fluid u_F is the L2 projection (init="l2": L2 projections
everywhere, as fsi_transient.py; the solid velocity error then stalls, at h = 0.1, k = 2, at 6.9e-4
against 7e-5). The time factors make u_F''(0) = 0, so the Euler step leaves no O(dt) error in
sigma_F, p (with u_F = cos t: p error at h = 0.1, k = 2 halving with dt, 9.5e-3 -> 6.5e-4 over
2 -> 32 steps).

Convergence (gate 3a): the geometry, meshes and spatial fields of axisymmetric_fsi.py (families
fitted / interpolating, h_S = 0.7 h_F) times the time factors of manufactured(), rho_F = rho_S = 1,
dt = h^((k+2)/2) as in the article. Observed EOCs at h_F = 0.05 -> 0.025 (ten columns, COLUMNS;
2026-12-15, peak 4.1 GB, one step 4 min, march 8 min):
    one step       fitted k = 1: 1.94 - 2.04, k = 2: 2.99 - 3.23;  interpolating 1.82 - 2.14, 3.01 - 3.23
    T = 0.1        fitted k = 1: 1.92 - 2.07, k = 2: 2.97 - 3.28 (26 / 160 steps);
                   interpolating k = 1: 1.77 - 2.18 except S|s 1.48, S|t 1.53, S|g 1.49;
                   k = 2: 2.98 - 3.26 except S|s 2.55, S|t 2.70, S|g 2.52.

Interpolating meshes, solid stresses over many steps (diagnosed, not fixed): marching to T = 0.1,
sigma_S, s_S and gamma_S converge with k + 1/2 (k = 1: 1.43 - 1.56, k = 2: 2.52 - 2.69, h_F = 0.2 ->
0.025), the other fields with k + 1; one step gives k + 1. Their error grows linearly in t,
independently of dt (h_F = 0.05, k = 1: 6.6e-4 after one step, 3.9e-3 after 18), and does not grow
with h_S = h_F (matching faces of Sigma) or on the fitted mesh. Mechanism (consistent with the
rates and the checks below, not proved): the kinematic row makes etahat on Gamma_h^S the time integral of the transferred fluid trace, and with non-matching faces
P_S T(uhat_F) - P_S u_F carries the facet-scale O(h^{k+1}) part of uhat_F - u_F (P_F u_F - u_F is
invisible to matching faces, being orthogonal to P_k on each face). Its integral, O(t h^{k+1}) and
oscillating on the faces, is a boundary layer of width h in the solid: O(t h^{k+1/2}) in the stresses.
Checks: the exact value of eta + (dt/2) eta' at the path ends in place of K_2 (U + (dt/2) V) removes
the growth; the exact path increment with the discrete etahat keeps it.
"""
from math import log2

import numpy as np
from ngsolve import *

import axisymmetric_elasticity as ae
import axisymmetric_fsi as af
from axisymmetric_elasticity import INF, R
from elasticity import lame, stress
from fsi_transient import facet_projection

BETA, GAMMA = 0.25, 0.5
t = Parameter(0.0)                                  # the time of the data


def dt_(cf, s=1):
    """The s-th time derivative of cf (a CF in t)."""
    for _ in range(s):
        cf = cf.Diff(t)
    return cf


class Transient:
    """The forms of one run (meshes, k, dt fixed) and the state vectors U, V, A.

    mat: dict mu_F, rho_F, lam_S, mu_S, rho_S, K_S; fF, fS: the loads b_F, b_S (CFs in x, y, t);
    g(X, Y): g_0 at xbar; gS(X, Y): sigma_S - sigma_F at xbar (None: g_nu = 0); bc: keyword
    arguments of axisymmetric_fsi.assemble (dirF, neuF, dirS, neuS, fixF, gNF, gNS); uD, etaD: the
    Dirichlet data on dirF, dirS (None: zero)."""

    def __init__(self, meshes, order, mat, fF, fS, g, gS, dt, uD=None, etaD=None, tau=1.0, transfer=True, **bc):
        self.order, self.mat, self.dt, self.uD, self.etaD = order, mat, dt, uD, etaD
        self.alpha = alpha = GAMMA / (BETA * dt)
        self.c_v = dt * (1 - BETA / GAMMA)
        self.theta = Parameter(1.0)
        rhoF, rhoS = mat["rho_F"], mat["rho_S"]
        betaS = rhoS / (BETA * dt ** 2) + mat["K_S"]
        A = af.assemble(meshes, order, mat["lam_S"], mat["mu_S"], fF, fS, g, gS, bc.pop("gNF", None),
                        bc.pop("gNS", None), alpha=alpha, beta=betaS, tau=tau, muF=mat["mu_F"],
                        transfer=transfer, **bc)
        self.A = A
        trial, test = A.trial, A.test
        dVF = dx(definedonelements=A.DF, bonus_intorder=2)
        dVS = dx(definedonelements=A.DS, bonus_intorder=2)
        A.lhs += rhoF / (self.theta * dt) * trial[3] * test[3] * R * dVF
        bilinear = (lambda: BilinearForm(A.fes)) if A.I is None else (lambda: A.I.BilinearForm(A.fes))
        self.MF, self.MS, self.K2 = bilinear(), bilinear(), bilinear()
        self.MF += rhoF * trial[3] * test[3] * R * dVF
        self.MS += rhoS * trial[12] * test[12] * R * dVS
        self.K2 += A.kin[0] * A.kin[1]
        for a in (self.MF, self.MS, self.K2):
            a.Assemble()
        self.gfu = A.gfu
        self.U, self.V, self.Acc = (self.gfu.vec.CreateVector() for _ in range(3))
        for v in (self.U, self.V, self.Acc):
            v[:] = 0
        n = sum(A.sizes)
        self.F = np.zeros(n, dtype=bool)
        self.F[:A.sizes[0]] = True                                  # the fluid block comes first
        self.S = ~self.F
        self.time, self.steps, self.factorizations, self._theta = 0.0, 0, 0, None

    def factor(self, theta):
        """Assemble the condensed matrix at theta and factorise it."""
        self.Ainv = self.Ainv_full = None
        self.theta.Set(theta)
        lhs = self.A.lhs
        lhs.Assemble()
        self.Ainv = lhs.mat.Inverse(self.A.free, inverse="umfpack")
        Id = IdentityMatrix(lhs.mat.height)
        self.Ainv_full = (Id + lhs.harmonic_extension) @ (self.Ainv + lhs.inner_solve) @ (Id + lhs.harmonic_extension_trans)
        self._theta = theta
        self.factorizations += 1

    def rhs(self):
        """The right-hand side at t^{n+1} (t already set): load + history terms."""
        th, dt = self._theta, self.dt
        self.A.rhs.Assemble()
        load = self.A.rhs.vec
        b, tmp = load.CreateVector(), load.CreateVector()
        b.data = load
        tmp.data = (1 / (th * dt)) * self.U + ((1 - th) / th) * self.Acc
        b.data += self.MF.mat * tmp
        tmp.data = (1 / (BETA * dt ** 2)) * self.U + (1 / (BETA * dt)) * self.V + ((0.5 - BETA) / BETA) * self.Acc
        b.data += self.MS.mat * tmp
        tmp.data = self.U + self.c_v * self.V
        b.data -= self.alpha * (self.K2.mat * tmp)
        return b

    def step(self, theta):
        if theta != self._theta:
            self.factor(theta)
        t.Set(self.time + self.dt)
        b = self.rhs()
        gfu = self.gfu
        gfu.vec[:] = 0
        c = gfu.components
        if self.uD is not None:
            c[5].Set(self.uD, BND, definedon=self.A.mF.Boundaries(self.A.dirichlet[0]))
        if self.etaD is not None:
            c[14].Set(self.etaD, BND, definedon=self.A.mS.Boundaries(self.A.dirichlet[1]))
        x = gfu.vec
        lhs = self.A.lhs
        b.data -= lhs.mat * x
        x.data += lhs.harmonic_extension * x
        x.data += self.Ainv_full * b
        self.update(x, theta)
        self.time += self.dt
        self.steps += 1

    def update(self, x, theta):
        """The state after a step: fluid acceleration (theta-method), solid Newmark."""
        dt = self.dt
        X, U, V, A = (v.FV().NumPy() for v in (x, self.U, self.V, self.Acc))
        F, S = self.F, self.S
        A[F] = (X[F] - U[F]) / (theta * dt) - ((1 - theta) / theta) * A[F]
        a1 = (X[S] - U[S] - dt * V[S]) / (BETA * dt ** 2) - ((0.5 - BETA) / BETA) * A[S]
        V[S] += dt * ((1 - GAMMA) * A[S] + GAMMA * a1)
        A[S] = a1
        U[:] = X

    def march(self, nsteps, start="euler", monitor=None):
        """start: "euler" (theta = 1 at the first step of the run, then 1/2) or "cn"."""
        for _ in range(nsteps):
            self.step(1.0 if start == "euler" and self.steps == 0 else 0.5)
            if monitor is not None:
                monitor(self)

    def components(self, vec):
        """The fluid and solid components (9 each) of the state vector vec."""
        tmp = af_gridfunction(self.A)
        tmp.vec.data = vec
        c = tmp.components
        return c[:9], c[9:]

    def elliptic(self, vec, f, eta, dirichlet="sigma|ends|outer"):
        """The solid block of vec := the HDG solution of the steady solid problem (no zero-order
        term) with load f and etahat = eta on the faces of dirichlet (the article's initial
        stresses: the steady elasticity problem with the initial displacement)."""
        A, m = self.A, self.mat
        sol = ae.solve(A.mS, self.order, m["lam_S"], m["mu_S"], f, eta, dirichlet=dirichlet, D=A.DS)
        tmp = af_gridfunction(A)
        tmp.vec.data = vec
        c = tmp.components
        for i, ci in enumerate(sol.components):
            c[9 + i].vec.data = ci.vec
        vec.data = tmp.vec

    def project(self, vec, side, sigma, s, u, gamma):
        """The block of side (0: fluid, 1: solid) of vec := the L2 projections of (sigma -> sP, s,
        u, gamma, u -> uhat by P_M); sigma None: u only."""
        tmp = af_gridfunction(self.A)
        tmp.vec[:] = 0
        c = tmp.components
        o, D = 9 * side, (self.A.DF, self.A.DS)[side]
        c[o + 3].Set(u, definedonelements=D)
        if sigma is not None:
            c[o].Set(sigma, definedonelements=D)
            c[o + 8].Set(s, definedonelements=D)
            c[o + 4].Set(gamma, definedonelements=D)
            facet_projection(c[o + 5], u, D)
        X, G = vec.FV().NumPy(), tmp.vec.FV().NumPy()
        block = self.S if side else self.F
        X[block] = G[block]


def af_gridfunction(A):
    return GridFunction(A.fes) if A.I is None else A.I.GridFunction(A.fes)


# ---- manufactured problem (gate 3a) ----------------------------------------------------------

def material(muF=1.0, rhoF=1.0, E=1.0, nu=0.3, rhoS=1.0, KS=0.0):
    lamS, muS = lame(E, nu)
    return dict(mu_F=muF, rho_F=rhoF, lam_S=lamS, mu_S=muS, rho_S=rhoS, K_S=KS)


# time factors of u_F, p_F, eta; u_F''(0) = 0, else the O(dt u_F''(0)) error of the backward Euler first
# step in the fluid acceleration stays in sigma_F, p_F (carried undamped by Crank-Nicolson; fsi_transient.py)
TF, TP, TS = 1 + sin(t), 1 + sin(t), sin(t) + cos(2 * t)


def manufactured(mat):
    """The fields of axisymmetric_fsi.problem times TF, TP, TS: exF(s) = the exact (u, sigma, s,
    gamma, f) of the s-th time derivative of u_F (Stokes, f without inertia), exS(s) the same for
    eta; the loads b_F = rho_F u_F' + f, b_S = rho_S eta'' + K_S eta + f; g_0 = u_F - eta', gS."""
    def exF(s):
        W, G, Wr = (c * dt_(TF, s) for c in ae.DIVFREE)
        return ae.manufactured(W, G, Wr, INF, mat["mu_F"], p=y * y * cos(pi * x) * dt_(TP, s))

    def exS(s):
        W, G, Wr = (c * dt_(TS, s) for c in ae.DISPLACEMENT)
        return ae.manufactured(W, G, Wr, mat["lam_S"], mat["mu_S"])
    F0, F1, S0, S1, S2 = exF(0), exF(1), exS(0), exS(1), exS(2)
    bF = F0[4] + mat["rho_F"] * F1[0]
    bS = S0[4] + mat["rho_S"] * S2[0] + mat["K_S"] * S0[0]
    return dict(exF=exF, exS=exS, bF=bF, bS=bS, g=af.at(F0[0] - S1[0]), gS=af.at(S0[1] - F0[1]),
                gNF=F0[1] * CF((1, 0)), gNS=S0[1] * CF((0, 1)), p=y * y * cos(pi * x) * TP)


COLUMNS = af.COLUMNS + ("S|v-vh|",)


def run(family, k, hF, T, nsteps, mat=None, start="euler", transfer=True, ratio=0.7, init="elliptic"):
    """From the exact state at t = 0, nsteps steps to T; the errors (COLUMNS) at T. init: the solid
    U, V, A from "elliptic" (Transient.elliptic with the exact eta, eta', eta'' and their static loads)
    or "l2" (L2 projections)."""
    mat = mat or material()
    d = manufactured(mat)
    meshes = (af.fitted_mesh(hF, ratio * hF, k),) if family == "fitted" else af.interpolating_meshes(hF, ratio * hF)
    F0, S0 = d["exF"](0), d["exS"](0)
    r = Transient(meshes, k, mat, d["bF"], d["bS"], d["g"], d["gS"], T / nsteps, uD=F0[0], etaD=S0[0],
                  transfer=transfer, gNF=d["gNF"], gNS=d["gNS"])
    t.Set(0.0)
    for vec, s in ((r.U, 0), (r.V, 1), (r.Acc, 2)):
        ex = d["exS"](s)
        if init == "elliptic":
            r.elliptic(vec, ex[4], ex[0])
        else:
            r.project(vec, 1, ex[1], ex[2], ex[0], ex[3])
    r.project(r.U, 0, None, None, F0[0], None)
    if start == "cn":
        r.project(r.Acc, 0, None, None, d["exF"](1)[0], None)
    r.march(nsteps, start)
    t.Set(T)
    cF, cS = r.components(r.U)
    _, cV = r.components(r.V)
    A = r.A
    e = af.side_errors(A.mF, cF, F0, k, A.DF, d["p"]) + af.side_errors(A.mS, cS, S0, k, A.DS)
    S1 = d["exS"](1)
    dV = dx(definedonelements=A.DS, bonus_intorder=k + 4)
    e.append(sqrt(Integrate(InnerProduct(cV[3] - S1[0], cV[3] - S1[0]) * y * dV, A.mS)))
    return e, r


def study(family, k, hs, T=None, start="euler", transfer=True, ratio=0.7):
    """EOC table, dt = h^((k+2)/2): T None: one step of that size; else ceil(T/dt) steps to T."""
    mode = "one step" if T is None else f"T = {T}"
    print(f"{family}, k = {k}, {mode}, dt = h^({k + 2}/2), start = {start}, h_S = {ratio} h_F"
          + ("" if transfer else ", no transfer"))
    print(f"  {'h_F':>6}" + "".join(f"  {c:>9}  eoc " for c in COLUMNS) + "  steps")
    prev, out = None, []
    for h in hs:
        dt = h ** ((k + 2) / 2)
        N = 1 if T is None else int(np.ceil(T / dt - 1e-9))
        e, _ = run(family, k, h, dt if T is None else T, N, start=start, transfer=transfer, ratio=ratio)
        line = f"  {h:6.4f}"
        for j, ej in enumerate(e):
            rr = f"{log2(prev[1][j] / ej) / log2(prev[0] / h):4.2f}" if prev else "  - "
            line += f"  {ej:9.3e}  {rr}"
        print(line + f"  {N}", flush=True)
        prev = (h, e)
        out.append(e)
    return out


# ---- pressure pulse in a straight tube (gate 3b) ---------------------------------------------
# Meddahi, J. Sci. Comput. 102:44 (2025), Example 3 (HDG/bibliography/Meddahi2025.pdf, Section 4.3,
# (50)-(52)), the 3D example "Three-dimensional linear hemodynamics" of the article, reduced to the
# meridian plane: tube 0 < z < 5, fluid 0 < r < 0.5, wall 0.5 < r < 0.6 (cm). Parameters (cgs) as in
# code/ngsolve-tpm/fsi3d/meddahi_ex3.py, the script of the article's 3D figure: rho_F = 1, mu_F =
# 0.035 (Meddahi's (50) prints 1; meddahi_ex3.py takes it for a misprint of Fu & Kuang's value),
# rho_S = 1.1, mu_S = 0.575e6, lam_S = 1.7e6, no spring (Meddahi sets beta_s = 0 in Example 3; the
# hoop stress of the axisymmetric solid replaces the spring of the 2D examples), p_max = 1.333e4,
# t_max = 3e-3, zero initial state.
PULSE = dict(L=5.0, R=0.5, thick=0.1, rho_F=1.0, mu_F=0.035, rho_S=1.1, mu_S=0.575e6, lam_S=1.7e6, K_S=0.0,
             p_max=1.333e4, t_max=3e-3)


def pulse_meshes(family, hF, hS, P=PULSE):
    """fitted: one mesh, "fluid" 0 < r < R and "solid" R < r < R + thick meeting on the line "sigma";
    interpolating: the two rectangles meshed on their own (maxh h_F, h_S; the faces of Sigma do not
    match; Sigma is straight, so the transfer paths have length 0). Boundaries: axis, inlet (z = 0),
    outlet (z = L), sigma; ends (z = 0, L), outer (r = R + thick)."""
    from netgen.geom2d import SplineGeometry
    L, R0, R1 = P["L"], P["R"], P["R"] + P["thick"]
    if family == "fitted":
        geo = SplineGeometry()
        p = [geo.AppendPoint(*q) for q in ((0, 0), (L, 0), (L, R0), (L, R1), (0, R1), (0, R0))]
        for i, j, bc, l, r in ((0, 1, "axis", 1, 0), (1, 2, "outlet", 1, 0), (2, 3, "ends", 2, 0),
                               (3, 4, "outer", 2, 0), (4, 5, "ends", 2, 0), (5, 0, "inlet", 1, 0),
                               (5, 2, "sigma", 2, 1)):
            geo.Append(["line", p[i], p[j]], leftdomain=l, rightdomain=r, bc=bc)
        geo.SetMaterial(1, "fluid")
        geo.SetMaterial(2, "solid")
        geo.SetDomainMaxH(1, hF)
        geo.SetDomainMaxH(2, hS)
        return (Mesh(geo.GenerateMesh(maxh=max(hF, hS))),)
    out = []
    for (a, b), bcs, h in (((0, R0), ("axis", "outlet", "sigma", "inlet"), hF),
                           ((R0, R1), ("sigma", "ends", "outer", "ends"), hS)):
        geo = SplineGeometry()
        geo.AddRectangle((0, a), (L, b), bcs=list(bcs))
        out.append(Mesh(geo.GenerateMesh(maxh=h)))
    return tuple(out)


def pulse(family, k, hF, hS, dt=1e-4, T=12e-3, times=(4e-3, 8e-3, 12e-3), nz=201, start="euler", P=PULSE,
          log=print):
    """March the pressure pulse; returns a dict with z, the axis pressure p_h(z, 0), the radial wall
    displacement eta_r on Sigma (r = R) and on the mid-wall line r = R + thick/2 (Meddahi's Fig. 5
    line) at the given times, the state vectors U there, and per step max |p_h(., 0)|, max |eta_r|
    on Sigma (sanity: bounded, no growth), wall-clock and RSS."""
    import time as clock
    from fsi_transient import rss_mb
    lamS, muS = P["lam_S"], P["mu_S"]
    mat = dict(mu_F=P["mu_F"], rho_F=P["rho_F"], lam_S=lamS, mu_S=muS, rho_S=P["rho_S"], K_S=P["K_S"])
    meshes = pulse_meshes(family, hF, hS, P)
    p_in = IfPos(P["t_max"] - t, 0.5 * P["p_max"] * (1 - cos(2 * pi * t / P["t_max"])), 0.0)
    zero = CF((0, 0))
    phi_old = af.phi
    af.phi = lambda Z, Y: Y - P["R"]                                  # Sigma: r = R (the paths of assemble)
    t0 = clock.time()
    try:
        r = Transient(meshes, k, mat, zero, zero, lambda X, Y: zero, None, dt, dirF="", neuF="inlet",
                      gNF=CF((p_in, 0)), fixF={"inlet": 1, "outlet": 1}, dirS="ends", neuS="outer")
    finally:
        af.phi = phi_old
    A = r.A
    t_setup = clock.time() - t0
    z = np.linspace(0, P["L"], nz)
    zc = np.clip(z, 1e-9, P["L"] - 1e-9)
    rs, rm = P["R"], P["R"] + P["thick"] / 2
    pts_F = [A.mF(zz, 1e-9) for zz in zc]
    pts_S = [A.mS(zz, rs + 1e-6) for zz in zc]               # (r = R itself may locate a fluid element)
    pts_M = [A.mS(zz, rm) for zz in zc]
    tmp = af_gridfunction(A)

    def sample():
        tmp.vec.data = r.U
        c = tmp.components
        p = -(Trace(stress(c[0], c[1])) + c[8]) / 3
        er = c[12][1]
        return (np.array([p(q) for q in pts_F]), np.array([er(q) for q in pts_S]),
                np.array([er(q) for q in pts_M]))
    out = dict(z=z, times=np.array(times), p_axis=[], eta_sigma=[], eta_mid=[], U=[], t=[], pmax=[], etamax=[],
               wall=[], rss=[])
    targets = {int(round(tt / dt)): tt for tt in times}
    nsteps = int(round(T / dt))
    log(f"pulse {family}, k = {k}, h_F = {hF}, h_S = {hS}, dt = {dt}, T = {T}: {sum(m.ne for m in meshes) if family != 'fitted' else meshes[0].ne} "
        f"elements, {sum(A.sizes)} dofs, setup {t_setup:.1f} s, RSS {rss_mb():.0f} MB")
    t0 = clock.time()
    for n in range(1, nsteps + 1):
        r.march(1, start)
        p, es, em = sample()
        out["t"].append(r.time)
        out["pmax"].append(np.abs(p).max())
        out["etamax"].append(np.abs(es).max())
        out["wall"].append(clock.time() - t0)
        out["rss"].append(rss_mb())
        if n in targets:
            out["p_axis"].append(p)
            out["eta_sigma"].append(es)
            out["eta_mid"].append(em)
            out["U"].append(np.array(r.U.FV().NumPy()))
            log(f"  t = {r.time * 1e3:5.2f} ms: max p(z, 0) {p.max():.4g} at z = {z[p.argmax()]:.3f}, max eta_r(Sigma) "
                f"{es.max():.4g} at z = {z[es.argmax()]:.3f}, mid-wall {em.max():.4g}; {out['wall'][-1]:.1f} s, "
                f"RSS {out['rss'][-1]:.0f} MB")
    out.update(family=family, k=k, h_F=hF, h_S=hS, dt=dt, T=T, start=start, setup=t_setup, ndof=sum(A.sizes),
               factorizations=r.factorizations, **{f"param_{a}": b for a, b in P.items()})
    return out


def save_mat(path, out):
    """out (pulse) to a .mat file, double precision; lists become arrays (times x points)."""
    from scipy.io import savemat
    import subprocess
    d = {a: (np.array(b) if isinstance(b, list) else b) for a, b in out.items()}
    d["U"] = np.array(out["U"], dtype=np.float64)
    try:
        d["git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                         cwd=__file__.rsplit("/", 2)[0]).stdout.strip()
    except OSError:
        pass
    savemat(path, d, do_compression=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--case", choices=("rates", "pulse"), default="rates")
    ap.add_argument("--family", choices=("fitted", "interpolating"), nargs="+", default=["fitted", "interpolating"])
    ap.add_argument("--k", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--h", type=float, nargs="+", default=[0.2, 0.1, 0.05],
                    help="rates: h_F of the levels; pulse: h_F (h_S = --ratio h_F)")
    ap.add_argument("--T", type=float, default=None, help="final time (rates default: one step; pulse 12e-3)")
    ap.add_argument("--dt", type=float, default=1e-4, help="pulse: time step")
    ap.add_argument("--ratio", type=float, help="h_S / h_F (default: rates 0.7, pulse 0.72 = 0.18/0.25)")
    ap.add_argument("--start", choices=("euler", "cn"), default="euler")
    ap.add_argument("--out", help="pulse: save to OUT.mat")
    a = ap.parse_args()
    if a.case == "rates":
        for fam in a.family:
            for k in a.k:
                study(fam, k, a.h, a.T, a.start, ratio=a.ratio or 0.7)
    else:
        for fam in a.family:
            o = pulse(fam, a.k[0], a.h[0], (a.ratio or 0.72) * a.h[0], a.dt, a.T or 12e-3, start=a.start)
            if a.out:
                save_mat(a.out if len(a.family) == 1 else a.out.replace(".mat", f"_{fam}.mat"), o)
