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

Navier-Stokes (convect=True; step 4): rho_F (u_F . grad) u_F in the fluid, semi-implicit, so that each
step stays one linear solve (Oseen step): the momentum row at t^{n+1} gets the convective rows of
axisymmetric_stress.convection with q = r beta,
    beta = 2 u^n - u^{n-1} (linear extrapolation to t^{n+1}, O(dt^2)),
each u^m represented by its postprocessed q** (Advection: BDM_{k+1}, div(q**) = 0, normal-continuous;
the matrix of the postprocessing is factorised once), and tau_F = S/mu_F with S = mu_F + rho_F
max |beta . n|/2 (oseen_stress.stabilization, beta from u_h). First step (backward Euler): beta = u^0,
then a corrector with beta = u^1 of that predictor (two solves): without it the O(dt) error of beta
in the Euler step enters a^1, which Crank-Nicolson carries undamped (fitted, k = 2, h_F = 0.05, T = 0.2,
2 -> 16 steps: errors 5 - 13 times larger with it off). Formal order 2 in time (CN + O(dt^2)
extrapolation); measured ~2 until the spatial floor. Convective face terms: do-nothing on every fluid
boundary face, Sigma included (keep = 0: the uhat rows there are traction rows; the convective flux
through the fixed Sigma, u . n = eta' . n, is not transmitted to the solid). The matrix changes every
step: the condensed lhs is reassembled and factorised every step (on the interpolating meshes the
interface coupling blocks of ngstpm.twomesh, serial, dominate: ~11 s per assembly at h_F = 0.1).
"""

from math import log2

import numpy as np
from ngsolve import *

import axisymmetric_elasticity as ae
import axisymmetric_fsi as af
import axisymmetric_stress as asx
from axisymmetric_elasticity import INF, R
from elasticity import lame, skew, stress
from fsi_transient import facet_projection
from ngstpm import restrict
from oseen_stress import stabilization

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
    Dirichlet data on dirF, dirS (None: zero). extrapolate (convect): beta = 2 u^n - u^{n-1} after
    the first step; False: beta = u^n (first order; with backward Euler throughout and large dt, the
    Picard iteration of steady Navier-Stokes). newmark: (beta, gamma) of the solid (default the
    average acceleration 1/4, 1/2, non-dissipative; gamma > 1/2 with beta = (gamma + 1/2)^2/4 damps
    the modes with omega dt >> 1 by (3/2 - gamma)/(gamma + 1/2) per step); the kinematic row then
    carries the history v^{n+1} = alpha (eta^{n+1} - eta^n) + (1 - gamma/beta) v^n + dt (1 - gamma/(2 beta)) a^n."""

    def __init__(self, meshes, order, mat, fF, fS, g, gS, dt, uD=None, etaD=None, tau=1.0, transfer=True,
                 convect=False, extrapolate=True, newmark=(BETA, GAMMA), **bc):
        self.order, self.mat, self.dt, self.uD, self.etaD = order, mat, dt, uD, etaD
        self.convect, self.extrapolate = convect, extrapolate
        self.tauF = Parameter(tau)
        self.nb, self.ng = nb, ng = newmark
        self.alpha = alpha = ng / (nb * dt)
        self.c_v = dt * (1 - nb / ng)
        self.c_a = dt ** 2 * (0.5 - nb / ng)                          # 0 for beta = gamma/2
        self.theta = Parameter(1.0)
        rhoF, rhoS = mat["rho_F"], mat["rho_S"]
        betaS = rhoS / (nb * dt ** 2) + mat["K_S"]
        A = af.assemble(meshes, order, mat["lam_S"], mat["mu_S"], fF, fS, g, gS, bc.pop("gNF", None),
                        bc.pop("gNS", None), alpha=alpha, beta=betaS, tau=tau, muF=mat["mu_F"],
                        transfer=transfer, tauF=self.tauF, **bc)
        self.A = A
        trial, test = A.trial, A.test
        if convect:                                 # Oseen rows, rho_F q, q = r beta (set by advect)
            self.adv = Advection(A, order, mat["mu_F"])
            self.q = GridFunction(self.adv.q.space)
            skip = GridFunction(FacetFESpace(A.mF, order=0))
            skip.Set(1, definedon=A.mF.Boundaries(".*"))          # do-nothing on every fluid boundary, Sigma too
            asx.convection(A.lhs, trial[:9], test[:9], rhoF * self.q, skip, A.DF)
            self.beta = af_gridfunction(A)          # its fluid velocity: the extrapolated u_h (for S)
            self.Uold, self.qold = A.gfu.vec.CreateVector(), self.q.vec.CreateVector()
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
        nb = self.nb
        tmp.data = (1 / (nb * dt ** 2)) * self.U + (1 / (nb * dt)) * self.V + ((0.5 - nb) / nb) * self.Acc
        b.data += self.MS.mat * tmp
        tmp.data = self.U + self.c_v * self.V + self.c_a * self.Acc
        b.data -= self.alpha * (self.K2.mat * tmp)
        return b

    def advect(self, X=None):
        """The advecting field of the next step: q = r beta, beta = 2 u^n - u^{n-1} (u^n on the
        first step, or the velocity of the vector X: the corrector of the first step), each
        velocity by its postprocessed q** (Advection); tau_F = S/mu_F with S = mu_F + rho_F
        max |beta . n|/2, beta the same combination of u_h (oseen_stress.stabilization)."""
        rhoF, muF = self.mat["rho_F"], self.mat["mu_F"]
        qn = self.adv(self.U if X is None else X)
        bv = self.beta.vec
        if X is None and self.steps > 0 and self.extrapolate:
            self.q.vec.data = 2 * qn - self.qold
            bv.data = 2 * self.U - self.Uold
        else:
            self.q.vec.data = qn
            bv.data = self.U if X is None else X
        if X is None:
            self.qold.data = qn
        S = muF + rhoF * stabilization(self.A.mF, self.beta.components[3], 0.0, self.order, self.A.DF)
        self.tauF.Set(S / muF)

    def step(self, theta):
        if self.convect:
            self.advect()
            self.factor(theta)
        elif theta != self._theta:
            self.factor(theta)
        t.Set(self.time + self.dt)
        b = self.rhs()
        x = self.solve(b)
        if self.convect and self.steps == 0:        # first step: corrector with beta = u^1 of the predictor
            self.advect(x)
            self.factor(theta)
            x = self.solve(self.rhs())
        if self.convect:
            self.Uold.data = self.U
        self.update(x, theta)
        self.time += self.dt
        self.steps += 1

    def solve(self, b):
        """The solution vector of the step with right-hand side b (the Dirichlet data at t)."""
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
        return x

    def update(self, x, theta):
        """The state after a step: fluid acceleration (theta-method), solid Newmark."""
        dt = self.dt
        X, U, V, A = (v.FV().NumPy() for v in (x, self.U, self.V, self.Acc))
        F, S = self.F, self.S
        A[F] = (X[F] - U[F]) / (theta * dt) - ((1 - theta) / theta) * A[F]
        nb, ng = self.nb, self.ng
        a1 = (X[S] - U[S] - dt * V[S]) / (nb * dt ** 2) - ((0.5 - nb) / nb) * A[S]
        V[S] += dt * ((1 - ng) * A[S] + ng * a1)
        A[S] = a1
        U[:] = X

    def march(self, nsteps, start="euler", monitor=None, theta=0.5):
        """start: "euler" (theta = 1 at the first step of the run, then theta) or "cn"."""
        for _ in range(nsteps):
            self.step(1.0 if start == "euler" and self.steps == 0 else theta)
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


class Advection:
    """q** in HDiv(k + 1) on the fluid elements, div q** = 0, from r u_h, r uhat_h of a state
    vector: axisymmetric_stress.postprocess_q on the elements of D_F (fitted) or on the fluid
    mesh (interpolating). Its matrix does not depend on the state: assembled and factorised once;
    a call assembles the right-hand side and returns q**.vec."""

    def __init__(self, A, order, mu):
        k, mesh, D = order, A.mF, A.DF
        on = (lambda V: V) if D is None else (lambda V: restrict(V, D))
        self.tmp = af_gridfunction(A)
        sP, p, _, u_h, gam, uhat_h, _, _, s = self.tmp.components[:9]
        sigma = stress(sP, p)
        n = specialcf.normal(2)
        dV = dx(bonus_intorder=2, definedonelements=D)
        dS = dx(element_boundary=True, bonus_intorder=2, definedonelements=D)
        self.L = L = GridFunction(on(MatrixValued(L2(mesh, order=k), dim=2)))
        self.Lcf, self.D = ae.compliance(sigma, s, INF, mu)[0] + skew(gam), D
        Z = on(H1(mesh, order=k + 2))
        fes = on(VectorL2(mesh, order=k + 1)) * on(Discontinuous(FacetFESpace(mesh, order=k + 1))) \
            * on(L2(mesh, order=k)) * Z
        (us, la, lw, lz), (vs, ma, mw, mz) = fes.TnT()

        def B(u, a, w, z):
            J = grad(u)
            return (u * n) * a * dS + u * grad(w) * dV + (J[1, 0] - J[0, 1]) * z * dV
        lhs = BilinearForm(B(us, ma, mw, mz) + B(vs, la, lw, lz)).Assemble()
        self.rhs = LinearForm((R * uhat_h * n) * ma * dS + R * u_h * grad(mw) * dV
                              + (R * (L[1, 0] - L[0, 1]) - u_h[0]) * mz * dV)
        free = fes.FreeDofs()
        W, Zr = fes.Range(2), fes.Range(3)
        for el in mesh.Elements(VOL):                # w in P_k / R
            if D is None or D[el.nr]:
                free.Clear(W.start + fes.components[2].GetDofNrs(el)[0])
        ct = np.array([int(Z.CouplingType(i)) for i in range(Z.ndof)])   # b in b_K P_{k-1}
        for i in np.nonzero(ct != int(COUPLING_TYPE.LOCAL_DOF))[0]:
            free.Clear(Zr.start + int(i))
        self.inv = lhs.mat.Inverse(free, inverse="umfpack")
        self.sol = GridFunction(fes)
        self.q = GridFunction(on(HDiv(mesh, order=k + 1)))

    def __call__(self, vec):
        self.tmp.vec.data = vec
        self.tmp.components                         # syncs the component GridFunctions (TwoMeshGridFunction)
        on = {} if self.D is None else dict(definedonelements=self.D)    # (definedonelements=None sets nothing)
        self.L.Set(self.Lcf, **on)
        self.rhs.Assemble()
        self.sol.vec.data = self.inv * self.rhs.vec
        self.q.Set(self.sol.components[0], dual=True, **on)
        out = self.q.vec.CreateVector()
        out.data = self.q.vec
        return out


# ---- manufactured problem (gate 3a) ----------------------------------------------------------

def material(muF=1.0, rhoF=1.0, E=1.0, nu=0.3, rhoS=1.0, KS=0.0):
    lamS, muS = lame(E, nu)
    return dict(mu_F=muF, rho_F=rhoF, lam_S=lamS, mu_S=muS, rho_S=rhoS, K_S=KS)


# time factors of u_F, p_F, eta; u_F''(0) = 0, else the O(dt u_F''(0)) error of the backward Euler first
# step in the fluid acceleration stays in sigma_F, p_F (carried undamped by Crank-Nicolson; fsi_transient.py)
TF, TP, TS = 1 + sin(t), 1 + sin(t), sin(t) + cos(2 * t)


def manufactured(mat, convect=False):
    """The fields of axisymmetric_fsi.problem times TF, TP, TS: exF(s) = the exact (u, sigma, s,
    gamma, f) of the s-th time derivative of u_F (Stokes, f without inertia), exS(s) the same for
    eta; the loads b_F = rho_F u_F' + f (+ rho_F (u_F . grad) u_F if convect), b_S = rho_S eta''
    + K_S eta + f; g_0 = u_F - eta', gS."""
    def exF(s):
        W, G, Wr = (c * dt_(TF, s) for c in ae.DIVFREE)
        return ae.manufactured(W, G, Wr, INF, mat["mu_F"], p=y * y * cos(pi * x) * dt_(TP, s))

    def exS(s):
        W, G, Wr = (c * dt_(TS, s) for c in ae.DISPLACEMENT)
        return ae.manufactured(W, G, Wr, mat["lam_S"], mat["mu_S"])
    F0, F1, S0, S1, S2 = exF(0), exF(1), exS(0), exS(1), exS(2)
    bF = F0[4] + mat["rho_F"] * F1[0]
    if convect:                                     # (u . grad) u (no swirl; = (1/r) div(r u x u), div^3D u = 0)
        u = F0[0]
        bF = bF + mat["rho_F"] * CF((u[0].Diff(x), u[0].Diff(y), u[1].Diff(x), u[1].Diff(y)), dims=(2, 2)) * u
    bS = S0[4] + mat["rho_S"] * S2[0] + mat["K_S"] * S0[0]
    return dict(exF=exF, exS=exS, bF=bF, bS=bS, g=af.at(F0[0] - S1[0]), gS=af.at(S0[1] - F0[1]),
                gNF=F0[1] * CF((1, 0)), gNS=S0[1] * CF((0, 1)), p=y * y * cos(pi * x) * TP)


COLUMNS = af.COLUMNS + ("S|v-vh|",)


def run(family, k, hF, T, nsteps, mat=None, start="euler", transfer=True, ratio=0.7, init="elliptic",
        geometry="step2", convect=False, kinematic="fluid"):
    """From the exact state at t = 0, nsteps steps to T; the errors (COLUMNS) at T. init: the solid
    U, V, A from "elliptic" (Transient.elliptic with the exact eta, eta', eta'' and their static loads)
    or "l2" (L2 projections). geometry: "step2" (axisymmetric_fsi.py) or "stenosis" (the section
    MMS_Z of the stenosed tube, stenosis_meshes; mat default material(muF=MMS_MU_F)); convect: Oseen
    steps (Transient) and the convective load; the fluid starts from the L2 projections of all its
    fields (q** of u^0 needs uhat, sigma, gamma)."""
    if geometry == "stenosis":
        mat = mat or material(muF=MMS_MU_F)
        meshes = stenosis_meshes(family, hF, ratio * hF, k, *MMS_Z)
        bc = dict(levelset=stenosis_levelset())
    else:
        mat = mat or material()
        meshes = (af.fitted_mesh(hF, ratio * hF, k),) if family == "fitted" else af.interpolating_meshes(hF, ratio * hF)
        bc = {}
    d = manufactured(mat, convect)
    F0, S0 = d["exF"](0), d["exS"](0)
    r = Transient(meshes, k, mat, d["bF"], d["bS"], d["g"], d["gS"], T / nsteps, uD=F0[0], etaD=S0[0],
                  transfer=transfer, convect=convect, gNF=d["gNF"], gNS=d["gNS"], kinematic=kinematic, **bc)
    t.Set(0.0)
    for vec, s in ((r.U, 0), (r.V, 1), (r.Acc, 2)):
        ex = d["exS"](s)
        if init == "elliptic":
            r.elliptic(vec, ex[4], ex[0])
        else:
            r.project(vec, 1, ex[1], ex[2], ex[0], ex[3])
    if convect:
        r.project(r.U, 0, F0[1], F0[2], F0[0], F0[3])
    else:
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


def study(family, k, hs, T=None, start="euler", transfer=True, ratio=0.7, geometry="step2", convect=False,
          kinematic="fluid"):
    """EOC table, dt = h^((k+2)/2): T None: one step of that size; else ceil(T/dt) steps to T."""
    mode = "one step" if T is None else f"T = {T}"
    print(f"{family}, k = {k}, {mode}, dt = h^({k + 2}/2), start = {start}, h_S = {ratio} h_F, {geometry}"
          + (", Oseen" if convect else ", Stokes") + ("" if transfer else ", no transfer")
          + ("" if family == "fitted" else f", kinematic row on the {kinematic} faces"))
    print(f"  {'h_F':>6}" + "".join(f"  {c:>9}  eoc " for c in COLUMNS) + "  steps")
    prev, out = None, []
    for h in hs:
        dt = h ** ((k + 2) / 2)
        N = 1 if T is None else int(np.ceil(T / dt - 1e-9))
        e, _ = run(family, k, h, dt if T is None else T, N, start=start, transfer=transfer, ratio=ratio,
                   geometry=geometry, convect=convect, kinematic=kinematic)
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


# ---- compliant stenosis (step 4) -------------------------------------------------------------
# The tube of PULSE with Sigma r = r_S(z) = R - delta (1 + cos(pi (z - z0)/ell))/2 for |z - z0| < ell,
# R elsewhere (C^1 at z0 -+ ell); the outer surface r = R + thick stays straight (the wall thickens
# to 0.225 at the throat). delta = R/4: throat radius 0.375, area reduction 44 %.
STENOSIS = dict(z0=2.5, ell=0.5, delta=0.125)
MMS_Z, MMS_MU_F = (1.5, 3.5), 0.1            # the manufactured case: z in MMS_Z (both junctions inside)


def stenosis_r(z, P=PULSE, St=STENOSIS):
    """r_S(z) for floats / arrays."""
    z = np.asarray(z, dtype=float)
    a = (z - St["z0"]) / St["ell"]
    return np.where(np.abs(a) < 1, P["R"] - St["delta"] * (1 + np.cos(np.pi * a)) / 2, P["R"])


def stenosis_dr(z, St=STENOSIS):
    a = (np.asarray(z, dtype=float) - St["z0"]) / St["ell"]
    return np.where(np.abs(a) < 1, St["delta"] * np.pi / (2 * St["ell"]) * np.sin(np.pi * a), 0.0)


def stenosis_levelset(P=PULSE, St=STENOSIS):
    """phi(Z, Y) = Y - r_S(Z) as a CF (the vertical paths of axisymmetric_fsi.assemble)."""
    z0, ell, d = St["z0"], St["ell"], St["delta"]

    def phi(Z, Y):
        a = (Z - z0) / ell
        return Y - IfPos(1 - a, IfPos(1 + a, P["R"] - d * (1 + cos(pi * a)) / 2, P["R"]), P["R"])
    return phi


def stenosis_polygon(h, za, zb, St=STENOSIS, zone=None, hnear=None):
    """z of the points of a polygon of Sigma on [za, zb], about h apart (hnear on z in zone), with
    vertices at the junctions z0 -+ ell inside (r_S is only C^1 there) and at the ends of zone."""
    inner = (St["z0"] - St["ell"], St["z0"] + St["ell"]) + (tuple(zone) if zone else ())
    cuts = [za] + sorted(c for c in inner if za < c < zb) + [zb]

    def size(a, b):
        return hnear if zone and zone[0] <= (a + b) / 2 <= zone[1] else h
    return np.concatenate([np.linspace(a, b, max(1, round((b - a) / size(a, b))) + 1)[:-1]
                           for a, b in zip(cuts, cuts[1:])] + [[zb]])


def refinement(maxh, zone, hF, hS, P=PULSE):
    """MeshingParameters(maxh) with h <= hF on the fluid strip and hS on the wall strip of z in zone
    (RestrictHLine along lines r = const, hF apart; None: no zone)."""
    from netgen.meshing import MeshingParameters, Pnt
    mp = MeshingParameters(maxh=maxh)
    if zone:
        R0, R1 = P["R"], P["R"] + P["thick"]
        for rr in np.concatenate([np.arange(0, R0, hF), np.arange(R0, R1 + 1e-9, hS)]):
            mp.RestrictHLine(Pnt(zone[0], rr, 0), Pnt(zone[1], rr, 0), hF if rr < R0 else hS)
    return mp


def stenosis_meshes(family, hF, hS, order, za=0.0, zb=None, P=PULSE, St=STENOSIS, zone=None, hnear=None):
    """The stenosed tube on za < z < zb (default the whole tube); boundaries as pulse_meshes.
    zone, hnear: the fluid mesh size hnear (the solid hnear h_S/h_F) on z in zone (refinement).
    fitted: one mesh (OCC: Sigma = straight segments + a spline through 101 points of r_S on the
    stenosis with horizontal end tangents, curved to order); interpolating: two independent meshes,
    each bounded by its polygon of Sigma (stenosis_polygon(h_F), stenosis_polygon(h_S)): the faces
    of Sigma do not match; vertical paths of nonzero length on the stenosis."""
    zb = P["L"] if zb is None else zb
    R0, R1 = P["R"], P["R"] + P["thick"]
    hS_near = None if hnear is None else hnear * hS / hF
    if family == "fitted":
        from netgen.occ import Face, Glue, OCCGeometry, Pnt, Segment, SplineInterpolation, Vec, Wire
        a, b = St["z0"] - St["ell"], St["z0"] + St["ell"]
        edges = []                                                   # Sigma from za to zb
        if za < a:
            edges.append(Segment(Pnt(za, R0, 0), Pnt(a, R0, 0)))
        zs = np.linspace(max(a, za), min(b, zb), 101)
        edges.append(SplineInterpolation([Pnt(z, float(stenosis_r(z, P, St)), 0) for z in zs],
                                         tangents={0: Vec(1, float(stenosis_dr(zs[0], St)), 0),
                                                   100: Vec(1, float(stenosis_dr(zs[-1], St)), 0)}))
        if b < zb:
            edges.append(Segment(Pnt(b, R0, 0), Pnt(zb, R0, 0)))
        ra, rb = float(stenosis_r(za, P, St)), float(stenosis_r(zb, P, St))
        A_, B_, C_, D_, E_, F_ = (Pnt(*q, 0) for q in ((za, 0), (zb, 0), (zb, rb), (zb, R1), (za, R1), (za, ra)))
        fluid = Face(Wire([Segment(A_, B_), Segment(B_, C_)] + [e.Reversed() for e in edges[::-1]]
                          + [Segment(F_, A_)]))
        solid = Face(Wire(edges + [Segment(C_, D_), Segment(D_, E_), Segment(E_, F_)]))
        fluid.faces.name, solid.faces.name = "fluid", "solid"
        fluid.faces.maxh, solid.faces.maxh = hF, hS
        shape = Glue([fluid, solid])
        for e in shape.edges:
            c = e.center
            if abs(c.y) < 1e-9:
                e.name = "axis"
            elif abs(c.y - R1) < 1e-9:
                e.name = "outer"
            elif abs(c.x - za) < 1e-9 or abs(c.x - zb) < 1e-9:
                e.name = "ends" if c.y > float(stenosis_r(c.x, P, St)) else ("inlet" if abs(c.x - za) < 1e-9 else "outlet")
            else:
                e.name = "sigma"
        mesh = Mesh(OCCGeometry(shape, dim=2).GenerateMesh(mp=refinement(max(hF, hS), zone, hnear, hS_near, P)))
        mesh.Curve(order)
        return (mesh,)
    from netgen.geom2d import SplineGeometry
    geo = SplineGeometry()                                           # fluid: axis, outlet, sigma, inlet
    zs = stenosis_polygon(hF, za, zb, St, zone, hnear)[::-1]
    p = [geo.AppendPoint(za, 0), geo.AppendPoint(zb, 0)] + [geo.AppendPoint(z, float(stenosis_r(z, P, St))) for z in zs]
    geo.Append(["line", p[0], p[1]], bc="axis")
    geo.Append(["line", p[1], p[2]], bc="outlet")
    for i in range(2, len(p) - 1):
        geo.Append(["line", p[i], p[i + 1]], bc="sigma")
    geo.Append(["line", p[-1], p[0]], bc="inlet")
    fluid = Mesh(geo.GenerateMesh(mp=refinement(hF, zone, hnear, hS_near, P)))
    geo = SplineGeometry()                                           # solid: sigma, ends, outer, ends
    zs = stenosis_polygon(hS, za, zb, St, zone, hS_near)
    p = [geo.AppendPoint(z, float(stenosis_r(z, P, St))) for z in zs] + [geo.AppendPoint(zb, R1), geo.AppendPoint(za, R1)]
    m = len(zs)
    for i in range(m - 1):
        geo.Append(["line", p[i], p[i + 1]], bc="sigma")
    geo.Append(["line", p[m - 1], p[m]], bc="ends")
    geo.Append(["line", p[m], p[m + 1]], bc="outer")
    geo.Append(["line", p[m + 1], p[0]], bc="ends")
    return fluid, Mesh(geo.GenerateMesh(mp=refinement(hS, zone, hnear, hS_near, P)))


def wall_shear(A, gfu, mu, nq=4, St=STENOSIS, P=PULSE):
    """(z, tau_w) at nq points of each fluid face of Sigma, sorted: tau_w = -t . sigma_h n at
    xbar = (z, r_S(z)), sigma_h the fluid stress of the element of the face extrapolated there
    (fitted: xbar is on the curved face up to the geometry error), n = (-r_S', 1)/|.| the normal
    out of the fluid, t = (1, r_S')/|.|; positive for forward flow (axisymmetric_stress.wall_shear,
    not scaled). gfu: a GridFunction of A.fes holding the state."""
    from ngstpm import SideEval
    mesh, D = A.mF, A.DF
    if D is None:
        D = BitArray(mesh.ne)
        D.Set()
    c = gfu.components
    tz, tr_ = Parameter(0.0), Parameter(0.0)
    sigma = SideEval(stress(c[0], c[1]), CF((tz, tr_)), mesh, D)
    pts = []
    for el in mesh.Elements(BND):
        if el.mat != "sigma":
            continue
        K = next(mesh[e] for e in mesh[el.edges[0]].elements if D[e.nr])
        cK = np.mean([mesh[v].point for v in K.vertices], axis=0)
        trafo = mesh.GetTrafo(el)
        for s_ in (np.arange(nq) + 0.5) / nq:
            mip = trafo(s_)
            q = np.array((x(mip), y(mip)))
            mp = mesh(*(q + 1e-3 * (cK - q)))
            assert mp.nr == K.nr, "the sample point left its element"
            z = q[0]
            rz, dr = float(stenosis_r(z, P, St)), float(stenosis_dr(z, St))
            tz.Set(z)
            tr_.Set(rz)
            S = np.array(sigma(mp)).reshape(2, 2)
            nrm = np.hypot(1, dr)
            n_, t_ = np.array((-dr, 1)) / nrm, np.array((1, dr)) / nrm
            pts.append((z, -t_ @ S @ n_))
    pts.sort()
    return np.array([a for a, _ in pts]), np.array([b for _, b in pts])


def recirculation(zs, tau, St=STENOSIS):
    """[z_sep, z_reatt] of the first run of tau_w < 0 downstream of the throat z0, or None
    (axisymmetric_ns.recirculation; a run reaching the end of the samples is not closed)."""
    from axisymmetric_ns import recirculation as rec
    out = rec(zs - St["z0"], tau)
    return None if out is None else (out[0] + St["z0"], out[1] + St["z0"])


def locate(mesh, z, r, up, D=None):
    """The MeshPoint of (z, r), nudged by up (signed) until it is in an element (of D, if given):
    points of Sigma beyond the polygon, or on the other side of the curved fitted face."""
    for i in range(200):
        mp = mesh(z, r + i * up)
        if mp.nr >= 0 and (D is None or D[mp.nr]):
            return mp
    raise RuntimeError(f"({z}, {r}) not located")


def pulse(family, k, hF, hS, dt=1e-4, T=12e-3, times=(4e-3, 8e-3, 12e-3), nz=201, start="euler", P=PULSE,
          log=print, case="pulse", kinematic="fluid"):
    """March the pressure pulse; returns a dict with z, the axis pressure p_h(z, 0), the radial wall
    displacement eta_r on Sigma and on the mid-wall line (case "pulse": r = R + thick/2, Meddahi's
    Fig. 5 line; "stenosis": r = (r_S(z) + R + thick)/2) at the given times, the state vectors U
    there, and per step max |p_h(., 0)|, max |eta_r| on Sigma (sanity: bounded, no growth),
    wall-clock and RSS. case "stenosis": the geometry of stenosis_meshes and Navier-Stokes
    (Transient(convect=True)); also the wall shear stress along Sigma (wall_shear; wss_z, wss) and
    the recirculation zone downstream of the throat (rec: [z_sep, z_reatt], NaN if none) at the
    given times, and per step the stabilisation S = tau_F mu_F."""
    import time as clock
    from fsi_transient import rss_mb
    lamS, muS = P["lam_S"], P["mu_S"]
    mat = dict(mu_F=P["mu_F"], rho_F=P["rho_F"], lam_S=lamS, mu_S=muS, rho_S=P["rho_S"], K_S=P["K_S"])
    sten = case == "stenosis"
    meshes = stenosis_meshes(family, hF, hS, k, P=P) if sten else pulse_meshes(family, hF, hS, P)
    p_in = IfPos(P["t_max"] - t, 0.5 * P["p_max"] * (1 - cos(2 * pi * t / P["t_max"])), 0.0)
    zero = CF((0, 0))
    phi_old = af.phi
    af.phi = lambda Z, Y: Y - P["R"]                                  # Sigma: r = R (the paths of assemble)
    t0 = clock.time()
    try:
        r = Transient(meshes, k, mat, zero, zero, lambda X, Y: zero, None, dt, dirF="", neuF="inlet",
                      gNF=CF((p_in, 0)), fixF={"inlet": 1, "outlet": 1}, dirS="ends", neuS="outer",
                      convect=sten, kinematic=kinematic, **(dict(levelset=stenosis_levelset(P)) if sten else {}))
    finally:
        af.phi = phi_old
    A = r.A
    t_setup = clock.time() - t0
    z = np.linspace(0, P["L"], nz)
    zc = np.clip(z, 1e-9, P["L"] - 1e-9)
    R1 = P["R"] + P["thick"]
    rs = stenosis_r(zc, P) if sten else np.full(nz, P["R"])
    rm = (rs + R1) / 2 if sten else np.full(nz, P["R"] + P["thick"] / 2)
    pts_F = [A.mF(zz, 1e-9) for zz in zc]
    # eta_r on Sigma: from the solid side (r = r_S may locate a fluid element); interpolating: the solid
    # polygon is the chord, so points of Sigma between it and Sigma are nudged up onto the solid mesh
    pts_S = [locate(A.mS, zz, rr + 1e-6, 1e-4, A.DS) for zz, rr in zip(zc, rs)]
    pts_M = [A.mS(zz, rr) for zz, rr in zip(zc, rm)]
    tmp = af_gridfunction(A)

    def sample():
        tmp.vec.data = r.U
        c = tmp.components
        p = -(Trace(stress(c[0], c[1])) + c[8]) / 3
        er = c[12][1]
        return (np.array([p(q) for q in pts_F]), np.array([er(q) for q in pts_S]),
                np.array([er(q) for q in pts_M]))
    out = dict(z=z, r_sigma=rs, r_mid=rm, times=np.array(times), p_axis=[], eta_sigma=[], eta_mid=[], U=[], t=[],
               pmax=[], etamax=[], wall=[], rss=[])
    if sten:
        out.update(wss=[], wss_z=None, rec=[], S=[])
    targets = {int(round(tt / dt)): tt for tt in times}
    nsteps = int(round(T / dt))
    log(f"{case} {family}, k = {k}, h_F = {hF}, h_S = {hS}, dt = {dt}, T = {T}: "
        f"{sum(m.ne for m in meshes) if family != 'fitted' else meshes[0].ne} "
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
        if sten:
            out["S"].append(r.tauF.Get() * P["mu_F"])
        if n in targets:
            out["p_axis"].append(p)
            out["eta_sigma"].append(es)
            out["eta_mid"].append(em)
            out["U"].append(np.array(r.U.FV().NumPy()))
            extra = ""
            if sten:
                tmp.vec.data = r.U
                zw, tw = wall_shear(A, tmp, P["mu_F"], P=P)
                rec = recirculation(zw, tw)
                out["wss_z"] = zw
                out["wss"].append(tw)
                out["rec"].append((np.nan, np.nan) if rec is None else rec)
                extra = (f"; tau_w in [{tw.min():.4g}, {tw.max():.4g}] (max at z = {zw[tw.argmax()]:.3f}); "
                         f"recirculation {'none' if rec is None else f'z in [{rec[0]:.3f}, {rec[1]:.3f}]'}; "
                         f"S = {out['S'][-1]:.4g}")
            log(f"  t = {r.time * 1e3:5.2f} ms: max p(z, 0) {p.max():.4g} at z = {z[p.argmax()]:.3f}, max eta_r(Sigma) "
                f"{es.max():.4g} at z = {z[es.argmax()]:.3f}, mid-wall {em.max():.4g}; {out['wall'][-1]:.1f} s, "
                f"RSS {out['rss'][-1]:.0f} MB" + extra)
    out.update(case=case, family=family, k=k, h_F=hF, h_S=hS, dt=dt, T=T, start=start, setup=t_setup,
               ndof=sum(A.sizes), factorizations=r.factorizations, **{f"param_{a}": b for a, b in P.items()})
    if sten:
        out.update({f"stenosis_{a}": b for a, b in STENOSIS.items()})
    return out


# ---- steady limit: Deshpande's M0 (step 4 check) ---------------------------------------------
# With the interface fixed and a constant inlet pressure, the steady state of the coupled problem has
# eta' = 0, so the fluid solves steady Navier-Stokes in the rigid stenosed tube with no slip on Sigma:
# the M0 stenosis of Deshpande (deshpande_stenosis.py; a = 1/2, Z_0 = 1 in radii, throat radius R/2),
# here with R = 0.5 cm, the wall of PULSE (outer surface r = R + 0.1 straight, the same solid) and the
# tube -20 R < z < 30 R (taps at -+16 R, reattachment below 6 R for Re <= 100). Inlet: the normal
# traction p_in(t) (ramped by (1 - cos(pi t/t_ramp))/2) with u_r = 0, compatible with Poiseuille
# flow; outlet traction free, u_r = 0. Re = 2 U_mean R rho_F/mu_F with U_mean from the steady flux.
M0 = dict(PULSE, L=25.0, za=-10.0, zone=(-1.0, 4.0))
M0_STENOSIS = dict(z0=0.0, ell=0.5, delta=0.25)                  # ell = Z_0 R, delta = a R


def m0_inlet_pressure(Re, P=M0):
    """p_in for the target Re: Poiseuille over the tube, 8 mu U L/R^2, plus the excess of the stenosis,
    rho U^2 (4.178 + 192.55/Re) (the Taylor-Hood M0 values of Delta p - 512/Re at Re = 50, 100,
    deshpande-benchmark, linear in 1/Re); U = Re mu/(2 R rho)."""
    rho, mu, R0 = P["rho_F"], P["mu_F"], P["R"]
    U = Re * mu / (2 * R0 * rho)
    return 8 * mu * U * P["L"] / R0 ** 2 + rho * U * U * (4.178 + 192.55 / Re)


def steady_m0(family, k, hF, hnear, Re=50.0, pin=None, dt=2.0, t_ramp=6.0, tol=1e-8, maxsteps=200, ratio=0.72,
              extrapolate=False, newmark=(0.5625, 1.0), P=M0, St=M0_STENOSIS, log=print, kinematic="fluid"):
    """March the coupled transient (Oseen steps, Newmark solid) from rest to steady state under the
    inlet pressure pin (default m0_inlet_pressure(Re)), backward Euler in the fluid at every step,
    beta = u^n (extrapolate False) and the dissipative Newmark (9/16, 1) in the solid (the average
    acceleration rings: modes with omega dt >> 1 are not damped, and stall |du|/|u| near 2e-5). Stops when |u^{n+1} - u^n| <= tol |u^{n+1}| (Euclidean norm of the
    fluid velocity dofs) after the ramp. Returns a dict: Re (realised), U_mean, the reattachment point
    and separation (deshpande_stenosis.crossings of tau_w, in radii from the throat), Delta p/(rho U^2)
    between the taps -+16 R at r = R/2, the deviation of w(z = -5 R, r) from Poiseuille, max |eta'| on
    Sigma, the history of the relative change, steps, wall time, RSS, the final state U.

    Observed (k = 2, h_F = 0.25, 0.05 on z in (-1, 4), 2026-12-16; Taylor-Hood at the same Re, h_near
    0.025 R): reattachment and Delta p within 0.07 % at Re 50, 0.45 % at Re 100 (0.03 % fitted with
    h_near 0.035), both families, in 19 / 25 steps. Fitted: max |eta'| on Sigma -> 1e-12. Interpolating:
    the fluid converges but the wall never stops: a steady, mostly axial eta' (max 0.012 / 0.030 at
    Re 50 / 100, 0.7 % / 0.8 % of U_mean; 0.12 at h_near 0.1, i.e. ~h^3.4), eta and sigma_S growing
    linearly in t; absent in the straight tube (delta = 0), so it comes from the curved part of Sigma
    (paths of nonzero length): the drift of step 3 (module docstring), which never saturates."""
    import time as clock
    from deshpande_stenosis import TAPS, crossings
    from fsi_transient import rss_mb
    R0, za, zb, z0 = P["R"], P["za"], P["za"] + P["L"], St["z0"]
    mat = dict(mu_F=P["mu_F"], rho_F=P["rho_F"], lam_S=P["lam_S"], mu_S=P["mu_S"], rho_S=P["rho_S"], K_S=P["K_S"])
    pin = m0_inlet_pressure(Re, P) if pin is None else pin
    t0 = clock.time()
    meshes = stenosis_meshes(family, hF, ratio * hF, k, za, zb, P, St, zone=P["zone"], hnear=hnear)
    p_in = IfPos(t_ramp - t, 0.5 * pin * (1 - cos(pi * t / t_ramp)), pin)
    zero = CF((0, 0))
    r = Transient(meshes, k, mat, zero, zero, lambda X, Y: zero, None, dt, dirF="", neuF="inlet",
                  gNF=CF((p_in, 0)), fixF={"inlet": 1, "outlet": 1}, dirS="ends", neuS="outer",
                  convect=True, extrapolate=extrapolate, newmark=newmark, levelset=stenosis_levelset(P, St),
                  kinematic=kinematic)
    A = r.A
    t_setup = clock.time() - t0
    log(f"steady-m0 {family}, k = {k}, h_F = {hF} (near {hnear}), h_S = {ratio} h_F, dt = {dt}, t_ramp = {t_ramp}, "
        f"Newmark {newmark}, "
        f"p_in = {pin:.6g}, mu_F = {P['mu_F']}: {sum(A.sizes)} dofs, setup {t_setup:.1f} s, RSS {rss_mb():.0f} MB")
    tmp = af_gridfunction(A)

    def velocity(vec):
        tmp.vec.data = vec
        return np.array(tmp.components[3].vec.FV().NumPy())
    zS = np.linspace(za + 0.01, zb - 0.01, 501)
    pts_S = [locate(A.mS, zz, float(stenosis_r(zz, P, St)) + 1e-6, 1e-4, A.DS) for zz in zS]
    hist, t0 = [], clock.time()
    u_old = velocity(r.U)
    for n in range(1, maxsteps + 1):
        r.march(1, "euler", theta=1.0)
        u_new = velocity(r.U)
        rel = np.linalg.norm(u_new - u_old) / np.linalg.norm(u_new)
        u_old = u_new
        tmp.vec.data = r.V
        vS = max(np.hypot(*tmp.components[12](q)) for q in pts_S)
        hist.append((r.time, rel, vS))
        log(f"  step {n:3d}, t = {r.time:7.2f}: |du|/|u| {rel:.3e}, max |eta'| on Sigma {vS:.3e}, "
            f"{clock.time() - t0:.0f} s, RSS {rss_mb():.0f} MB")
        if r.time >= t_ramp and rel < tol:
            break
    wall = clock.time() - t0
    tmp.vec.data = r.U
    c = tmp.components
    w = c[3][0]

    def flux(z, n=400):                                              # int_0^r_S w r dr, midpoint rule
        rs = float(stenosis_r(z, P, St))
        s_ = (np.arange(n) + 0.5) / n * rs
        return sum(w(A.mF(z, si)) * si for si in s_) * rs / n
    Q = {z: flux(z) for z in (za + 0.05, -5 * R0, z0, 10 * R0, zb - 0.05)}
    U = 2 * Q[-5 * R0] / R0 ** 2
    Re_ = P["rho_F"] * U * 2 * R0 / P["mu_F"]
    rr = np.linspace(0, R0, 51)[:-1]
    prof = np.array([w(A.mF(-5 * R0, q)) for q in rr])
    dev = np.abs(prof - 2 * U * (1 - (rr / R0) ** 2)).max() / (2 * U)
    zw, tw = wall_shear(A, tmp, P["mu_F"], St=St, P=P)
    sep, reatt, mint = crossings((zw - z0) / R0, tw)
    pr = -(Trace(stress(c[0], c[1])) + c[8]) / 3
    pt = [pr(A.mF(z0 + T_ * R0, R0 / 2)) for T_ in TAPS]
    dp = (pt[0] - pt[1]) / (P["rho_F"] * U * U)
    out = dict(case="steady-m0", family=family, k=k, h_F=hF, hnear=hnear, h_S=ratio * hF, dt=dt, t_ramp=t_ramp,
               newmark=np.array(newmark),
               p_in=pin, mu_F=P["mu_F"], Re=Re_, U_mean=U, flux_z=np.array(list(Q)), flux=np.array(list(Q.values())),
               reatt=np.nan if reatt is None else reatt, sep=np.nan if sep is None else sep, min_tau=mint, dp=dp,
               p_taps=np.array(pt), poiseuille_dev=dev, wss_z=zw, wss=tw, hist=np.array(hist), steps=len(hist),
               wall=wall, setup=t_setup, rss=rss_mb(), ndof=sum(A.sizes), U=[np.array(r.U.FV().NumPy())],
               **{f"param_{a}": b for a, b in P.items() if a != "zone"}, zone=np.array(P["zone"]),
               **{f"stenosis_{a}": b for a, b in St.items()})
    log(f"  Re = {Re_:.4f} (U_mean {U:.6g}; flux at z = {list(Q)}: {[f'{q:.6g}' for q in Q.values()]}), "
        f"reattachment {out['reatt']:.4f} R, separation {out['sep']:.4f} R, Delta p/(rho U^2) {dp:.4f} "
        f"(Poiseuille {512 / Re_:.4f}), w(-5R) vs Poiseuille {dev:.2e}; {len(hist)} steps, {wall:.0f} s")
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
    savemat(path, d, do_compression=True, appendmat=False)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--case", choices=("rates", "pulse", "stenosis", "steady-m0"), default="rates",
                    help="stenosis: the pulse in the stenosed tube with Navier-Stokes; steady-m0: march to the "
                    "steady state in Deshpande's M0 stenosis (steady_m0)")
    ap.add_argument("--family", choices=("fitted", "interpolating"), nargs="+", default=["fitted", "interpolating"])
    ap.add_argument("--k", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--h", type=float, nargs="+", default=[0.2, 0.1, 0.05],
                    help="rates: h_F of the levels; pulse: h_F (h_S = --ratio h_F)")
    ap.add_argument("--T", type=float, default=None, help="final time (rates default: one step; pulse 12e-3)")
    ap.add_argument("--dt", type=float, help="pulse, stenosis: time step (default 1e-4); steady-m0 (default 2)")
    ap.add_argument("--hnear", type=float, help="steady-m0: h_F on the refinement zone (default h_F)")
    ap.add_argument("--Re", type=float, nargs="+", default=[50.0], help="steady-m0: target Reynolds numbers")
    ap.add_argument("--pin", type=float, help="steady-m0: inlet pressure (default m0_inlet_pressure(Re))")
    ap.add_argument("--t-ramp", type=float, default=6.0, help="steady-m0: ramp time of the inlet pressure")
    ap.add_argument("--ratio", type=float, help="h_S / h_F (default: rates 0.7, pulse 0.72 = 0.18/0.25)")
    ap.add_argument("--start", choices=("euler", "cn"), default="euler")
    ap.add_argument("--out", help="pulse, stenosis: save to OUT.mat (OUT_<family>.mat with two families; a "
                    "trailing .mat in OUT is optional)")
    ap.add_argument("--geometry", choices=("step2", "stenosis"), default="step2", help="rates: the geometry")
    ap.add_argument("--convect", action="store_true", help="rates: Navier-Stokes (Oseen steps)")
    ap.add_argument("--kinematic", choices=("fluid", "solid"), default="fluid",
                    help="interpolating: the faces that test the kinematic row (axisymmetric_fsi.assemble); "
                         "fluid (default; traction on Gamma_h^S) or solid (the rows before 2026-12-17)")
    ap.add_argument("--threads", type=int, default=1, help="NGSolve TaskManager threads (assembly; the "
                    "interface coupling blocks of the interpolating family stay serial)")
    a = ap.parse_args()
    if a.threads > 1:
        SetNumThreads(a.threads)
        TaskManager().__enter__()                   # for the whole run
    if a.case == "steady-m0":
        for fam in a.family:
            for Re in a.Re:
                o = steady_m0(fam, a.k[0], a.h[0], a.hnear or a.h[0], Re, a.pin, a.dt or 2.0, a.t_ramp,
                              ratio=a.ratio or 0.72, kinematic=a.kinematic)
                if a.out:
                    base = a.out[:-4] if a.out.endswith(".mat") else a.out
                    save_mat(f"{base}_{fam}_Re{Re:g}.mat", o)
    elif a.case == "rates":
        for fam in a.family:
            for k in a.k:
                study(fam, k, a.h, a.T, a.start, ratio=a.ratio or 0.7, geometry=a.geometry, convect=a.convect,
                      kinematic=a.kinematic)
    else:
        for fam in a.family:
            o = pulse(fam, a.k[0], a.h[0], (a.ratio or 0.72) * a.h[0], a.dt or 1e-4, a.T or 12e-3, start=a.start,
                      case=a.case, kinematic=a.kinematic)
            if a.out:
                base = a.out[:-4] if a.out.endswith(".mat") else a.out
                save_mat(base + ("" if len(a.family) == 1 else f"_{fam}") + ".mat", o)
