"""Rigid-wall Navier-Stokes flow through the planar stenosed channel of the applied paper
(experiments.tex:181-222, Example 4) on INTERPOLATING meshes: Omega_h is the Netgen mesh of
the polygon whose wall is the polyline through points of

    Sigma = {y = s(x) = 0.5 - R exp(-4 (x - 3)^2), 0 < x < 6}

(straight edges, vertices on Sigma, no mesh.Curve), so the gap between Gamma_h and Sigma is
O(h^2). The fluid lies below Sigma, the symmetry line is y = 0. Boundary table (MATLAB
hemodynamics.m:433-448, drive = "tu"; component_bc.py):

    inflow   x = 0:   uhat = (w0(t) (1 - (y/0.5)^2), 0)       (Tu's eq. 6, parabolic)
    outflow  x = 6:   (sigma n)_x = 0, uhat_y = 0, do-nothing (MATLAB "Outflow", x = "neumann";
                      the paper and Tu's eqs 7-8 say traction free: MATLAB followed)
    symmetry y = 0:   (sigma n)_x = 0, uhat_y = 0
    wall     Gamma_h: u = 0 on Sigma, by the Transfer Path Method ("tpm"):
                      uhat(x) + int_x^xbar (A sigma_h + S(gamma_h)) dl = 0     (stokes_stress_tpm.py)
                      along VERTICAL paths x -> xbar = (x_1, s(x_1)) (Sigma is a graph over
                      x_1; MATLAB's default mapping for SmoothCurveHorizontal), sigma_h the
                      P_k part of the stress by default (as stenosis_ns.py of the fitted/carved
                      reference and navier_stokes_transient.default_full), or the whole stress
                      (P_k part and bubble curls, MATLAB; --transfer full);
                      or ("plain") uhat = 0 on Gamma_h, the polygon taken as the wall.

Each Picard step is the Oseen solve of oseen_stress.py (beta kept out of the stress, the
convective flux dropped on every boundary face: do-nothing on the outflow, the transferred
rows on the wall, MATLAB skip_faces), S = mu + max |beta . n|/2 over the faces (global S,
MATLAB convective_matrix.m:89); the pressure has no constraint (traction outlet,
stokes_stress.py rule). Steady: navier_stokes_stress.picard from Stokes. Pulsatile: bdf2 of
navier_stokes_transient.py (one backward-Euler step, then (3 u^{n+1} - 4 u^n + u^{n-1})/(2 dt)),
Picard in each step from u** of the previous step, from rest.

Data (cgs): rho_F = 1, mu_F = 0.035 (hemodynamics.py); w0 the three-harmonic fit of Tu's
Fig. 7 (paper eq. cardiac-waveform, MATLAB tu_pulse_fourier3, hemodynamics.m:706-721) in m/s,
times 100 (cm/s, hemodynamics.m:438-442), ramped linearly over the first 5% of the 1 s period
(pulse_ramp = 0.05, hemodynamics.m:236-241); its maximum over the period is W_MAX = 25.676 cm/s
at t = 0.317 s, the steady inflow used here (as stenosis_ns.py of the fitted reference).

Outputs (functions below): the wall shear stress tau_w = -t . sigma nu on Sigma (MATLAB
extract_profiles, hemodynamics.m:668-682: nu the normal of Sigma out of the fluid, t the
downstream tangent; "tpm": sigma_h of the element of x extrapolated to xbar, "plain": at x
with the normal of the face), its peak and location, the recirculation zone (where tau_w < 0
downstream of the throat), the pressure p_h = -tr(sigma_h)/2 along y = 0 and the drop
DP = p(1, 0) - p(5, 0), and the flux through the sections x = 1, 3, 5 of Omega_h (the
sections and DP of stenosis_ns.py).

Differences from MATLAB: MATLAB's Tu runs use the digitised waveform (pchip) by default and a
Newmark/CN FSI march; here the closed form of the paper (MATLAB's "fourier3") and a rigid wall
(MATLAB has no rigid-wall Navier-Stokes stenosis driver); bdf2 in time (MATLAB: CN with a
Rannacher step); MATLAB's fluid meshes are mesh2d meshes of blood_vessel, here Netgen.
"""
import time as clock

import numpy as np
from ngsolve import *

import oseen_stress as oseen
import stokes_stress as st
import superlu
from component_bc import DIRICHLET, NEUMANN, NONE, free_components, set_dirichlet, traction_rows
from divfree import divergence_free
from elasticity import compliance, free_dofs, skew, solve_linear_system, stress
from navier_stokes_stress import MAXIT, TOL, picard
from ngstpm import SideEval, boundary_ds, interior_ds, transfer_paths

L, H0 = 6.0, 0.5
MU_F, RHO_F = 0.035, 1.0
PERIOD, RAMP = 1.0, 0.05
INF = float("inf")
TABLE = {"inflow": (DIRICHLET, DIRICHLET), "outflow": (NEUMANN, DIRICHLET), "symmetry": (NEUMANN, DIRICHLET)}
VARIANTS = ("tpm", "plain")


def wall_y(X, R):
    """s(x) for numpy arrays or CFs."""
    e = np.exp if isinstance(X, (float, np.ndarray)) else exp
    return 0.5 - R * e(-4 * (X - 3) ** 2)


def w0(time, period=PERIOD, ramp=RAMP):
    """Tu's w0 in cm/s: 100 x the paper's eq. (cardiac-waveform) in m/s (hemodynamics.m:706-721)."""
    s = 2 * np.pi * np.mod(time / period, 1)
    w = (185 - 55 * np.cos(s) - 52 * np.cos(2 * s) - 28 * np.cos(3 * s)
         + 230 * np.sin(s) - 117 * np.sin(2 * s) - 3 * np.sin(3 * s)) / 2000
    if ramp > 0:
        w = w * np.minimum(1, time / (ramp * period))
    return 100 * w


_TT = np.linspace(0, PERIOD, 100001)
W_MAX = float(w0(_TT, ramp=0).max())                    # 25.676 cm/s at t = 0.317 s


def phi(R):
    """The level set y - s(x): the fluid {phi < 0}, its normal out of the fluid."""
    return lambda X, Y: Y - wall_y(X, R)


def wall_points(maxh, R, ratio=0.7):
    """The polyline (x_i, s(x_i)), x_i uniform in [0, 6], every chord at most ratio * maxh
    (Netgen then does not split it), ordered from x = 6 to x = 0."""
    n = int(np.ceil(L / (ratio * maxh)))
    while True:
        X = np.linspace(L, 0, n + 1)
        P = np.column_stack((X, wall_y(X, R)))
        if np.linalg.norm(np.diff(P, axis=0), axis=1).max() <= ratio * maxh:
            return P
        n += 1


def channel_mesh(maxh, R):
    """The interpolating fluid mesh, boundaries symmetry, outflow, wall (the polyline),
    inflow; returns mesh and the polyline (from x = 6 to 0). Checks that the wall vertices
    are the polyline points and lie on Sigma."""
    from netgen.geom2d import SplineGeometry
    W = wall_points(maxh, R)
    geo = SplineGeometry()
    p = [geo.AppendPoint(*q) for q in ((0.0, 0.0), (L, 0.0), *W)]
    geo.Append(["line", p[0], p[1]], leftdomain=1, rightdomain=0, bc="symmetry")
    geo.Append(["line", p[1], p[2]], leftdomain=1, rightdomain=0, bc="outflow")
    for a, b in zip(p[2:-1], p[3:]):
        geo.Append(["line", a, b], leftdomain=1, rightdomain=0, bc="wall")
    geo.Append(["line", p[-1], p[0]], leftdomain=1, rightdomain=0, bc="inflow")
    mesh = Mesh(geo.GenerateMesh(maxh=maxh))
    on = sorted({v.nr for el in mesh.Boundaries("wall").Elements() for v in el.vertices})
    V = np.array([mesh.vertices[i].point for i in on])
    assert len(on) == len(W), (len(on), len(W))
    assert np.abs(V[:, 1] - wall_y(V[:, 0], R)).max() < 1e-12
    return mesh, W


class Channel:
    """One mesh, its paths and the Oseen step of a variant ("tpm" or "plain")."""

    def __init__(self, maxh, order, R=0.10, variant="tpm", mu=MU_F, rho=RHO_F, full=False):
        assert variant in VARIANTS
        self.maxh, self.order, self.R, self.variant, self.mu, self.rho = maxh, order, R, variant, mu, rho
        self.full = full                              # transfer the whole stress, else its P_k part
        self.mesh, self.polyline = channel_mesh(maxh, R)
        self.table = dict(TABLE, wall=(DIRICHLET, DIRICHLET)) if variant == "plain" else TABLE
        self.paths = transfer_paths(self.mesh, phi(R), kind="vertical", order=order + 4,
                                    facets=self.mesh.Boundaries("wall"))
        DW = BitArray(self.mesh.ne)                   # the elements at the wall (elasticity_tpm.gamma_ds:
        DW.Clear()                                    # the transfer is not evaluated on the others)
        for e in self.mesh.Boundaries("wall").Elements():
            DW.Set(self.mesh[self.mesh[e.edges[0]].elements[0]].nr)
        self.dB = boundary_ds(self.mesh, DW, facets=self.mesh.Boundaries("wall"), bonus_intorder=max(6, 2 * order))
        self.W = Parameter(0.0)                       # the inflow centreline velocity w0(t)
        inlet = IfPos(1e-9 - x, 1.0, 0.0)             # the profile on x = 0 only (zero on the plain wall)
        self.g = CF((self.W * (1 - (y / H0) ** 2) * inlet, 0))
        self.skip = GridFunction(FacetFESpace(self.mesh, order=0))
        self.skip.Set(1, definedon=self.mesh.Boundaries(".*"))   # no convective flux on the boundary
        self.factor = superlu.inverse

    def step(self, beta, inertia=None):
        """One Oseen solve with the convective velocity beta (rho beta in the rows);
        inertia = (c, w): c (u, v) on the left, (w, v) on the right. Returns
        (sigma_h, u_h, gamma_h, uhat_h, None), p_h, None, S."""
        mesh, order, mu = self.mesh, self.order, self.mu
        b = beta if self.rho == 1 else self.rho * beta
        S = oseen.stabilization(mesh, b, mu, order)
        fes, top, lhs, rhs, trial, test, sigmahat_n = st.forms(mesh, order, mu, CF((0, 0)), NONE, S / mu,
                                                               constrained=False)
        oseen.convection(lhs, trial, test, b, self.skip)
        if inertia is not None:
            lhs += inertia[0] * InnerProduct(trial[3], test[3]) * dx
            rhs += InnerProduct(inertia[1], test[3]) * dx(bonus_intorder=2)
        sP, w1, w2, u, gam, uhat = trial[:6]
        muh = test[5]
        lhs += sigmahat_n * muh * interior_ds(mesh)
        traction_rows(mesh, lhs, rhs, sigmahat_n, muh, self.table)
        if self.variant == "tpm":
            G = compliance(stress(sP, w1, w2) if self.full else sP, INF, mu) + skew(gam)
            lhs += uhat.Transfer(self.paths, gradient=G) * muh * self.dB      # = 0 at xbar
        gfu = GridFunction(fes)
        set_dirichlet(gfu, self.table, self.g)
        free = free_components(fes, self.table, free_dofs(fes, top, True))
        solve_linear_system(lhs, rhs, gfu, free, self.factor)
        sP_h, w1_h, w2_h, u_h, gam_h, uhat_h = gfu.components[:6]
        u_h.gfu = gfu
        sigma_h = stress(sP_h, w1_h, w2_h)
        return (sigma_h, u_h, gam_h, uhat_h, None), -Trace(sigma_h) / 2, None, S

    def picard(self, beta=CF((0, 0)), inertia=None, log=None):
        """navier_stokes_stress.picard of step from beta; returns sol, p_h, S, u**, steps, increment."""
        out = picard(lambda b: self.step(b, inertia), self.mesh, self.order, self.mu, beta=beta,
                     log=log, factor=self.factor)
        sol, p_h, _, S, us, _, n, inc = out
        return sol, p_h, S, us, n, inc

    def steady(self, W=W_MAX, log=None):
        """The steady Navier-Stokes solution with w0 = W."""
        self.W.Set(W)
        return self.picard(log=log)

    def march(self, dt, nsteps, monitor=None, log=None):
        """bdf2 from rest (first step backward Euler) to t = nsteps dt; monitor(n, t, sol, p_h)
        after each step. Returns sol, p_h, the Picard counts; raises if a step fails."""
        V = VectorL2(self.mesh, order=self.order)
        un, uold = GridFunction(V), GridFunction(V)
        beta, iters, rho = CF((0, 0)), [], self.rho
        for n in range(nsteps):
            tn = (n + 1) * dt
            self.W.Set(float(w0(tn)))
            if n == 0:
                inertia = (rho / dt, (rho / dt) * un)
            else:
                inertia = (3 * rho / (2 * dt), (rho / dt) * (2 * un - 0.5 * uold))
            sol, p_h, S, us, it, inc = self.picard(beta, inertia)
            iters.append(it)
            if not inc < TOL:
                raise RuntimeError(f"Picard failed at step {n + 1} (t = {tn:g}): increment {inc:.2e}")
            uold.vec.data = un.vec
            un.vec.data = sol[1].vec
            beta = us
            if monitor is not None:
                monitor(n + 1, tn, sol, p_h)
            if log is not None:
                log(n + 1, tn, it, inc, S)
        return sol, p_h, iters

    # ---- outputs ---------------------------------------------------------------------------

    def wall_shear(self, sigma_h, npts=8):
        """(x, tau_w) sorted in x at npts points per wall face (interior Gauss points). "tpm":
        sigma_h of the element of x extrapolated to xbar = (x_1, s(x_1)), nu the normal of
        Sigma there; "plain": sigma_h at x, nu the normal of the face."""
        mesh, R = self.mesh, self.R
        g = (np.polynomial.legendre.leggauss(npts)[0] + 1) / 2
        X, T = [], []
        for e in mesh.Boundaries("wall").Elements():
            a, b = (np.array(mesh[v].point) for v in e.vertices)
            K = mesh[mesh[e.edges[0]].elements[0]]
            c = np.mean([mesh[v].point for v in K.vertices], axis=0)
            tf = (b - a) / np.linalg.norm(b - a)
            nf = np.array([tf[1], -tf[0]])
            nf = nf if nf @ ((a + b) / 2 - c) > 0 else -nf
            for s in g:
                P = a + s * (b - a)
                inside = mesh(*(P + 1e-9 * (c - P)))
                if self.variant == "tpm":
                    xb = np.array([P[0], wall_y(float(P[0]), R)])
                    sig = np.array(SideEval(sigma_h, CF(tuple(xb)), mesh, None)(inside)).reshape(2, 2)
                    ds = 8 * R * (xb[0] - 3) * np.exp(-4 * (xb[0] - 3) ** 2)        # s'(x)
                    nu = np.array([-ds, 1.0]) / np.hypot(ds, 1.0)
                else:
                    sig = np.array(sigma_h(inside)).reshape(2, 2)
                    nu = nf
                t = np.array([nu[1], -nu[0]])
                t = t * np.sign(t[0])
                X.append(P[0])
                T.append(-t @ sig @ nu)
        i = np.argsort(X)
        return np.array(X)[i], np.array(T)[i]


def peak(X, V):
    """(max V, x of the max) refined by the parabola through the sample and its neighbours."""
    i = int(np.argmax(V))
    if 0 < i < len(V) - 1:
        A = np.polyfit(X[i - 1:i + 2] - X[i], V[i - 1:i + 2], 2)
        if A[0] < 0:
            s = -A[1] / (2 * A[0])
            if abs(s) <= max(X[i + 1] - X[i], X[i] - X[i - 1]):
                return float(np.polyval(A, s)), float(X[i] + s)
    return float(V[i]), float(X[i])


def recirculation(X, T, x0=3.0):
    """(x_s, x_r): the first sign change + -> - of tau_w downstream of x0 and the next - -> +
    (linear interpolation); None where there is none."""
    m = X > x0
    X, T = X[m], T[m]
    cross = lambda i: float(X[i] - T[i] * (X[i + 1] - X[i]) / (T[i + 1] - T[i]))
    xs = xr = None
    for i in range(len(T) - 1):
        if xs is None and T[i] > 0 >= T[i + 1]:
            xs = cross(i)
        elif xs is not None and T[i] < 0 <= T[i + 1]:
            xr = cross(i)
            break
    return xs, xr


def axis_pressure(mesh, p_h, n=601, eps=1e-9):
    """(x, p_h(x, 0)) at n points of [eps, 6 - eps]."""
    X = np.linspace(eps, L - eps, n)
    return X, np.array([p_h(mesh(xi, 0.0)) for xi in X]).ravel()


def section_flux(ch, u_h, xs=(1.0, 3.0, 5.0), nsub=200, eps=1e-9):
    """Q(x) = int_0^{y_h(x)} u_x dy on vertical sections of Omega_h (y_h the polyline height),
    nsub sub-intervals of 4 Gauss points each."""
    W = ch.polyline[::-1]
    g, wq = np.polynomial.legendre.leggauss(4)
    Q = []
    for x0 in xs:
        xe = min(max(x0, eps), L - eps)
        top = float(np.interp(xe, W[:, 0], W[:, 1])) - eps
        edges = np.linspace(eps, top, nsub + 1)
        q = 0.0
        for a, b in zip(edges[:-1], edges[1:]):
            for gi, wi in zip(g, wq):
                q += wi * (b - a) / 2 * u_h(ch.mesh(xe, a + (gi + 1) / 2 * (b - a)))[0]
        Q.append(q)
    return np.array(Q)


def outputs(ch, sol, p_h):
    """The scalar outputs of a solution: peak tau_w and its x, recirculation endpoints,
    pressure drop p(1, 0) - p(5, 0), section fluxes; and the profiles."""
    X, T = ch.wall_shear(sol[0])
    tmax, xmax = peak(X, T)
    xs, xr = recirculation(X, T)
    Xp, Pp = axis_pressure(ch.mesh, p_h)
    Q = section_flux(ch, sol[1])
    return dict(tau_max=tmax, x_tau_max=xmax, x_sep=xs, x_reat=xr, dp=float(np.interp(1.0, Xp, Pp) - np.interp(5.0, Xp, Pp)), flux=Q,
                wss=(X, T), pressure=(Xp, Pp))


def report(o, label=""):
    f = lambda v: "-" if v is None else f"{v:.6g}"
    print(f"  {label}tau_max {o['tau_max']:.6g} at x = {o['x_tau_max']:.5f}; recirculation "
          f"[{f(o['x_sep'])}, {f(o['x_reat'])}]; dp {o['dp']:.6g}; flux {np.array2string(o['flux'], precision=5)}",
          flush=True)


if __name__ == "__main__":
    import argparse
    import json

    from fsi_transient import rss_mb

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--k", type=int, default=2)
    p.add_argument("--h", type=float, default=0.05)
    p.add_argument("--R", type=float, default=0.10)
    p.add_argument("--variant", choices=VARIANTS, default="tpm")
    p.add_argument("--transfer", choices=("pk", "full"), default="pk", help="tpm: the stress transferred")
    p.add_argument("--mode", choices=("steady", "pulsatile"), default="steady")
    p.add_argument("--W", type=float, default=W_MAX, help=f"steady inflow centreline velocity (default W_MAX = {W_MAX:.4f})")
    p.add_argument("--dt", type=float, default=1e-3)
    p.add_argument("--T", type=float, default=0.1)
    p.add_argument("--every", type=int, default=10, help="pulsatile: outputs every so many steps")
    p.add_argument("--out", help="NPZ file of the outputs (double precision)")
    a = p.parse_args()
    t0 = clock.time()
    ch = Channel(a.h, a.k, a.R, a.variant, full=a.transfer == "full")
    print(f"stenosis interpolating ({a.variant}), k = {a.k}, h = {a.h}, R = {a.R}, mu = {MU_F}: "
          f"{ch.mesh.ne} elements, {len(ch.polyline)} wall points; RSS {rss_mb():.0f} MB", flush=True)
    log = lambda n, inc, S, beta: print(f"    Picard {n:2d}  increment {inc:9.2e}  S {S:.4f}  "
                                        f"RSS {rss_mb():.0f} MB", flush=True)
    data = dict(params=json.dumps(dict(vars(a), W_MAX=W_MAX, mu=MU_F, rho=RHO_F)))
    if a.mode == "steady":
        sol, p_h, S, us, n, inc = ch.steady(a.W, log)
        assert inc < TOL, "Picard did not converge"
        o = outputs(ch, sol, p_h)
        report(o)
        data.update({k: (np.vstack(v) if isinstance(v, tuple) else np.array(np.nan if v is None else v))
                     for k, v in o.items()}, dofs=sol[1].gfu.vec.FV().NumPy().copy(), picard=n)
    else:
        hist = []

        def monitor(n, tn, sol, p_h):
            if n % a.every == 0:
                o = outputs(ch, sol, p_h)
                report(o, f"t = {tn:.4f} (w0 {w0(tn):.4f}): ")
                hist.append([tn, o["tau_max"], o["x_tau_max"], np.nan if o["x_sep"] is None else o["x_sep"],
                             np.nan if o["x_reat"] is None else o["x_reat"], o["dp"], *o["flux"]])
                data[f"wss_{n}"] = np.vstack(o["wss"])
                data[f"pressure_{n}"] = np.vstack(o["pressure"])
        steplog = lambda n, tn, it, inc, S: print(f"    step {n:5d} t = {tn:.4f} Picard {it} S {S:.4f} "
                                                 f"RSS {rss_mb():.0f} MB", flush=True)
        sol, p_h, iters = ch.march(a.dt, round(a.T / a.dt), monitor, steplog)
        data.update(history=np.array(hist), picard=np.array(iters))
    print(f"  wall time {clock.time() - t0:.1f} s, RSS {rss_mb():.0f} MB", flush=True)
    if a.out:
        np.savez(a.out, **data)
