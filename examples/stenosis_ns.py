"""Rigid-wall Navier-Stokes flow through the planar stenosed channel of the applied paper
(experiments.tex:180-222, Example 4 with the wall held fixed), in the stress-velocity-rotation
HDG of oseen_stress.py: the fluid of stenosis_comparison.py alone, with no slip on Sigma,

    Sigma = {y = s(x) = 0.5 - R exp(-4 (x - 3)^2)},  Omega = {0 < x < 6, 0 < y < s(x)},

    A sigma - grad u + S(gamma) = 0,   rho u_t + rho (u . grad) u - div sigma = 0   in Omega,

rho = 1, mu = 0.035 (hemodynamics.py). Boundary table (MATLAB hemodynamics.m:433-448, drive "tu",
and diagnostics/session-2026-09-17/ns_stenosis/tu_steady/tu_steady.m:17-21, component by
component as component_bc.py):

    inflow   x = 0:  u = (U(t) (1 - (y/0.5)^2), 0)          (Tu et al. 1992, eq. 6)
    outflow  x = 6:  (sigma n)_x = 0, uhat_y = 0            (MATLAB "Outflow", x = "neumann")
    symmetry y = 0:  (sigma n)_x = 0, uhat_y = 0
    Sigma:           u = 0

Drives: steady, U = the maximum (W0_MAX = 25.68 cm/s, at phase 0.317) or the time mean (W0_MEAN =
9.25 cm/s) of Tu's waveform; pulsatile, U(t) = w0(t), the three-harmonic fit of the paper
(experiments.tex:213-215, MATLAB tu_pulse_fourier3, hemodynamics.m:706-721) in m/s times 100
(cgs), ramped linearly over the first RAMP = 0.05 of the period (MATLAB pulse_ramp).

Two mesh families:
- fitted: a Netgen mesh of Omega with Sigma as a curve (SplineGeometry.AddCurve), mesh.Curve(k);
  Sigma is a Dirichlet boundary ("wall", u = 0) and every boundary is fitted;
- carved: stenosis_comparison.carve (structured triangles of (0,6) x (0,0.6), MATLAB's carve_grid,
  default "combo"), D_h = the pruned fluid elements, Gamma_h at distance O(h) from Sigma; the trace
  on Gamma_h is transferred along vertical paths (kind="vertical", MATLAB SmoothCurveHorizontal)
  as in stokes_stress_tpm.py with g = 0:  uhat(x) + int_x^xbar (E (A sigma_h + S(gamma_h))) dl = 0,
  by default with the P_k part of sigma_h (full=False; navier_stokes_transient.default_full: the
  Dirichlet TPM with paths O(h) needs it for a stable march).
The flux row is written on the interior faces and on the faces with a traction component
(component_bc.traction_rows); the convective flux -<(beta . n) uhat, mu> is dropped on every mesh
boundary face (do-nothing; muh vanishes on the Dirichlet components) and on Gamma_h (transferred
rows), as oseen_stress_tpm.py. The outlet traction fixes the pressure level: no zero-mean
constraint (component_bc.py, decision 5).

Picard (navier_stokes_stress.picard): Stokes first, then beta = u** (divfree.divergence_free) of
the previous iterate, S = mu + max |beta . n|/2 over the faces of D_h (stab="global", MATLAB
NavierStokesProblem's convective stabilization) or pointwise; stop at a relative L2 increment
1e-8 (50 solves at most). Pulsatile: BDF2 after one backward-Euler step, each step a Picard loop
started from u** of the previous step, from rest (u^0 = 0, consistent with U(0) = 0 thanks to
the ramp); navier_stokes_transient.py's choice for the Dirichlet TPM with paths O(h) (P_k
transfer, bdf2, pruned D_h), used for both families so that they are compared like for like.

Outputs (MATLAB hemodynamics.m:668-682): the wall shear stress on Sigma,
tau_w = -t . sigma_h n_F, n_F = (-s', 1)/|.| the exact outward normal of the fluid and
t = (1, s')/|.| the downstream tangent (positive for forward flow), at the path ends
xbar = (x_1, s(x_1)) of k + 1 Gauss points x per wall face (carved: the faces of Gamma_h; fitted:
the curved wall faces, a distance O(h^(k+1)) from Sigma), sigma_h (whole stress) extrapolated from
the element of x (wall_points; sampling xbar on a uniform grid instead picked, above a vertex
column, an element touching Gamma_h only at a corner: tau_w 4.37 against 1.86); its peak and
where; the
recirculation zone (tau_w < 0 downstream of the throat, its end points by linear interpolation of
the sign change); p_h = -tr(sigma_h)/2 along y = 0 and the drop DP = p(1, 0) - p(5, 0); the flux
int_0^s(x) u_x dy through x = 1, 3, 5 (carved: u_h extrapolated into the band between Gamma_h and
Sigma from the element below), against U/3 at the inlet.

Differences from MATLAB (followed otherwise):
- Stabilisation: S = mu + max |beta . n|/2 from beta (NavierStokesProblem's default);
  tu_steady.m sets tau = 1 + 3 U/(2 mu) by hand (convective_stabilization = false), the
  hemodynamics engine 1 + 60/(2 mu) inside and a smaller tau on Sigma.
- Transfer: P_k part of sigma_h on Gamma_h (above); MATLAB the whole stress.
- Time: BDF2 (above); MATLAB Crank-Nicolson after one Euler step (hemodynamics.m:536-540, FSI
  only: MATLAB has no rigid-wall pulsatile run).
- Waveform: the Fourier fit of the paper (MATLAB pulse_waveform "fourier3"); MATLAB's default is
  the digitised curve ("pchip", hemodynamics.m:246, 685-704). The paper prints w0 without units:
  it is in m/s (MATLAB multiplies by 100), and MATLAB ramps it over 0.05 s (w0(0) = 0.025 m/s).
- The paper calls the outlet traction free; MATLAB (followed) keeps uhat_y = 0 there.
- divfree.face_coordinate uses straight faces: on the curved faces of the fitted mesh its
  tangential row (top Legendre mode) is approximate; u** stays H(div)-conforming.

Observed (steady, k = 2 unless stated; carved / fitted, relative difference; local runs of
2026-11-27, HDG/reports/stenosis-2d-carved). No recirculation at R = 0.05, 0.10 for either drive.
    R     drive  h      peak tau_w                 DP = p(1,0) - p(5,0)
    0.10  mean   0.05   3.4798 / 3.5127   0.94 %   14.519 / 14.541   0.15 %
    0.10  mean   0.025  3.5338 / 3.5176   0.46 %   14.544 / 14.541   0.02 %
    0.10  max    0.05   12.335 / 12.837   3.9 %    52.955 / 53.712   1.4 %
    0.10  max    0.025  13.091 / 12.927   1.27 %   53.659 / 53.712   0.10 %
    0.10  max    0.05, k = 3   13.642 / 12.947   5.4 %    52.663 / 53.712   2.0 %
    0.10  max    0.05, pointwise S   13.009 / 12.922   0.67 %   54.252 / 53.714   1.0 %
    0.10  max    0.05, whole stress transferred (carved)   12.067   (fitted 12.837)
    0.20  mean   0.05   8.1903 / 8.2120   0.26 %   29.451 / 29.591   0.47 %
          recirculation [3.4038, 4.1284] / [3.4133, 4.1349] (0.3 %, 0.2 %)
    0.20  max    0.05   31.299 / 32.725   4.4 %    179.69 / 184.43   2.6 %
          recirculation [3.2801, 5.3412] / [3.2723, 5.4387] (0.2 %, 1.8 %)
    0.05  max    0.05   7.0050 / 7.2546   3.4 %    36.322 / 36.705   1.0 %
The fitted peak at R = 0.10, max drive, moves 0.7 % from h = 0.05 to 0.025 (12.837 -> 12.927);
k = 3 and the pointwise S give 12.947, 12.922 at h = 0.05: the global S (tau about 400 on the
wall faces) is what the coarse fitted mesh pays for. The carved peak is not monotone in h or k.
Pulsatile, R = 0.10, h = 0.05, dt = 2e-3, 20 steps (t <= 0.04, inside the ramp; Picard <= 4 per
step; 7-8 min each): peak tau_w carved / fitted 0.735 / 1.008 (27 %) at t = 0.01, 2.570 / 3.045
(16 %) at t = 0.04; DP 147.5 / 151.3 (2.5 %), 292.5 / 294.6 (0.7 %); throat flux 0.1581 / 0.1679
at t = 0.01 (inlet U/3 0.1674): the start-up wall layer sqrt(mu t/rho) = 0.019 at t = 0.01 is
thinner than h and than the carve gap.

    python stenosis_ns.py --family fitted|carved [--h 0.05 --k 2 --R 0.1 --drive max|mean] --out F.npz
    python stenosis_ns.py --family carved --drive pulsatile --dt 2e-3 --T 0.1 --out F.npz
    python stenosis_ns.py --compare fitted.npz carved.npz
"""
import json
import time as clock

import numpy as np
from netgen.geom2d import SplineGeometry
from ngsolve import *

import hemodynamics as hd
import oseen_stress as oseen
import stokes_stress as st
import superlu
from component_bc import DIRICHLET, INF, NEUMANN, NONE, free_components, set_dirichlet, traction_rows
from elasticity import compliance, free_dofs, skew, solve_linear_system, stress
from elasticity_tpm import gamma_ds
from navier_stokes_stress import MAXIT, TOL, picard
from ngstpm import SideEval, boundary_facets, interior_ds, restrict, transfer_paths
import stenosis_comparison as sc
from stenosis_comparison import carve, stenosis_phi

L, HALF = 6.0, 0.5
MU, RHO = hd.MU_F, hd.MATERIAL["rho_F"]
PERIOD, RAMP = 1.0, 0.05                                    # MATLAB pulse_period, pulse_ramp
FOURIER = (185, -55, -52, -28, 230, -117, -3)               # w0 = (.)/2000 m/s (experiments.tex:214)
TABLE = {"inflow": (DIRICHLET, DIRICHLET), "outflow": (NEUMANN, DIRICHLET),
         "symmetry": (NEUMANN, DIRICHLET)}
SECTIONS = (1.0, 3.0, 5.0)                                  # flux sections
DP = (1.0, 5.0)                                             # DP = p(1, 0) - p(5, 0)


def waveform(phase):
    """Tu's w0 at the phase in [0, 1), cm/s, without the ramp (MATLAB tu_pulse_fourier3 x 100)."""
    a = 2 * np.pi * np.asarray(phase)
    c = FOURIER
    return 100 * (c[0] + c[1] * np.cos(a) + c[2] * np.cos(2 * a) + c[3] * np.cos(3 * a)
                  + c[4] * np.sin(a) + c[5] * np.sin(2 * a) + c[6] * np.sin(3 * a)) / 2000


def w0(time):
    """The pulsatile inflow speed U(t), cm/s: waveform with the ramp min(1, t/(RAMP PERIOD))."""
    return float(waveform((time / PERIOD) % 1.0) * min(1.0, time / (RAMP * PERIOD)))


_s = np.linspace(0, 1, 200001)[:-1]
W0_MAX, W0_MEAN = float(waveform(_s).max()), float(waveform(_s).mean())   # 25.676, 9.25
DRIVES = {"max": W0_MAX, "mean": W0_MEAN}


def wall(R):
    """s(x) and s'(x) (numpy) of Sigma."""
    a = sc.A                                               # 4 unless a driver sets it
    return (lambda X: 0.5 - R * np.exp(-a * (X - 3) ** 2),
            lambda X: 2 * a * R * (X - 3) * np.exp(-a * (X - 3) ** 2))


def fitted_mesh(h, R, order):
    """Netgen mesh of Omega, Sigma a curve (boundaries inflow, outflow, symmetry, wall), curved to
    the given order."""
    s = wall(R)[0]
    geo = SplineGeometry()
    p = [geo.AppendPoint(*q) for q in ((0, 0), (L, 0), (L, s(L)), (0, s(0)))]
    geo.Append(["line", p[0], p[1]], bc="symmetry")
    geo.Append(["line", p[1], p[2]], bc="outflow")
    geo.AddCurve(lambda u: (L * (1 - u), s(L * (1 - u))), bc="wall")
    geo.Append(["line", p[3], p[0]], bc="inflow")
    mesh = Mesh(geo.GenerateMesh(maxh=h))
    mesh.Curve(order)
    return mesh


class Channel:
    """The forms of one family on one mesh, assembled anew for each beta. solve(beta) is the
    step of navier_stokes_stress.picard: one Oseen solve with the inflow speed self.U, the
    inertia self.c (u, v) - (self.w, v) (zero: steady)."""

    def __init__(self, family, h, order, R, grid="combo", full=False, stab="global"):
        self.family, self.h, self.order, self.R, self.full, self.stab = family, h, order, R, full, stab
        if family == "fitted":
            mesh, D, paths = fitted_mesh(h, R, order), None, None
            table = dict(TABLE, wall=(DIRICHLET, DIRICHLET))
        else:
            mesh, phi, D, _ = carve(h, R, grid)
            paths = transfer_paths(mesh, phi, D, kind="vertical", order=order + 4)
            table = TABLE
        self.mesh, self.D, self.paths, self.table = mesh, D, paths, table
        on = (lambda V: V) if D is None else (lambda V: restrict(V, D))
        self.U, self.c, self.tau = Parameter(0.0), Parameter(0.0), Parameter(1.0)
        self.g = CF((self.U * (1 - (y / HALF) ** 2), 0))
        self.beta = GridFunction(on(HDiv(mesh, order=order + 1)))
        self.V = on(VectorL2(mesh, order=order))           # the velocity space of the solves
        self.w = GridFunction(self.V)
        self.factor = superlu.inverse

        n = specialcf.normal(2)
        tau = self.tau if stab == "global" else 1 + Norm(self.beta * n) / (2 * MU)
        fes, top, lhs, rhs, trial, test, sigmahat_n = st.forms(mesh, order, MU, CF((0, 0)), NONE, tau, D,
                                                               constrained=False)
        skip = GridFunction(FacetFESpace(mesh, order=0))   # do-nothing on the mesh boundary and Gamma_h
        skip.Set(1, definedon=mesh.Boundaries(".*"))
        if D is not None:
            skip.vec.data += boundary_facets(mesh, D)[1].vec
        oseen.convection(lhs, trial, test, self.beta, skip, D)
        lhs += self.c * InnerProduct(trial[3], test[3]) * dx(definedonelements=D)
        rhs += InnerProduct(self.w, test[3]) * dx(definedonelements=D, bonus_intorder=2)
        muh = test[5]
        lhs += sigmahat_n * muh * interior_ds(mesh, D)
        traction_rows(mesh, lhs, rhs, sigmahat_n, muh, table, None, D)
        if paths is not None:                              # no slip at xbar: g = 0, no load
            sP, w1, w2, u, gam, uhat = trial[:6]
            sigma = stress(sP, w1, w2) if full else sP
            dB = gamma_ds(mesh, D, bonus_intorder=max(6, 2 * order))
            lhs += uhat.Transfer(paths, gradient=compliance(sigma, INF, MU) + skew(gam)) * muh * dB
        self.fes, self.lhs, self.rhs = fes, lhs, rhs
        self.free = free_components(fes, table, free_dofs(fes, top, True), 5)
        self.gfu = GridFunction(fes)

    def solve(self, beta):
        """(sigma_h, u_h, gamma_h, uhat_h), p_h, None (no multiplier), S."""
        if isinstance(beta, GridFunction):
            self.beta.vec.data = beta.vec
        else:
            self.beta.vec[:] = 0                           # beta = 0: the Stokes step
        S = None
        if self.stab == "global":
            S = oseen.stabilization(self.mesh, self.beta, MU, self.order, self.D)
            self.tau.Set(S / MU)
        gfu = self.gfu
        gfu.vec[:] = 0                                     # zero data on every Dirichlet component
        set_dirichlet(gfu, {"inflow": self.table["inflow"]}, self.g, 5)    # but the inflow's
        solve_linear_system(self.lhs, self.rhs, gfu, self.free, self.factor)
        c = gfu.components
        c[3].gfu = gfu
        sigma_h = stress(*c[:3])
        return (sigma_h, c[3], c[4], c[5]), -Trace(sigma_h) / 2, None, S

    def picard(self, beta=CF((0, 0)), log=None):
        return picard(self.solve, self.mesh, self.order, MU, self.D, beta=beta, factor=self.factor, log=log)

    def describe(self):
        n = self.mesh.ne if self.D is None else self.D.NumSet()
        return (f"{self.family}: h = {self.h}, k = {self.order}, R = {self.R}, {n} fluid elements, "
                f"ndof {self.fes.ndof}, free {self.free.NumSet()}, stab {self.stab}"
                + ("" if self.D is None else f", {'whole stress' if self.full else 'P_k part'} transferred"))


def steady(ch, U, log=None):
    """The steady Picard solve at the inflow speed U: (sol, p_h, S, u**, iterations, increment)."""
    ch.U.Set(U)
    ch.c.Set(0.0)
    ch.w.vec[:] = 0
    sol, p_h, _, S, us, _, n, inc = ch.picard(log=log)
    return sol, p_h, S, us, n, inc


def march(ch, dt, nsteps, speed=w0, snapshots=(), log=None, monitor=None):
    """BDF2 from rest (one backward-Euler step first), a Picard loop per step. snapshots: step
    numbers at which diagnostics(ch, sol, p_h) is stored. Returns (snaps, iterations per step,
    ||u_h|| per step, status)."""
    un, uold = GridFunction(ch.V), GridFunction(ch.V)
    samples = wall_points(ch) if snapshots else None
    beta, snaps, iters, norms, status = CF((0, 0)), {}, [], [], "completed"
    for n in range(nsteps):
        tn = (n + 1) * dt
        ch.U.Set(speed(tn))
        if n == 0:
            ch.c.Set(RHO / dt)
            ch.w.vec.data = (RHO / dt) * un.vec
        else:
            ch.c.Set(3 * RHO / (2 * dt))
            ch.w.vec.data = (2 * RHO / dt) * un.vec - (0.5 * RHO / dt) * uold.vec
        sol, p_h, _, S, us, _, it, inc = ch.picard(beta)
        iters.append(it)
        uold.vec.data = un.vec
        un.vec.data = sol[1].vec
        norms.append(float(np.linalg.norm(un.vec.FV().NumPy())))
        if log is not None:
            log(n + 1, tn, it, inc, norms[-1])
        if not inc < TOL or not np.isfinite(norms[-1]):
            status = f"step {n + 1}: Picard {'diverged' if not np.isfinite(norms[-1]) else 'not converged'}"
            break
        if n + 1 in snapshots:
            snaps[n + 1] = dict(diagnostics(ch, sol, p_h, samples), t=tn, U=ch.U.Get())
        beta = us
    return snaps, iters, norms, status


# ---- diagnostics --------------------------------------------------------------------------------

class Sampler:
    """Values of a CF at points (X, Y) of Omega-bar: inside D_h (fitted: the mesh) the CF itself,
    otherwise extrapolated (SideEval) from the element of D_h below the point (the element of
    the vertical path; fitted: the element at the wall)."""

    def __init__(self, ch, cf):
        mesh = ch.mesh
        self.mesh = mesh
        self.D = ch.D if ch.D is not None else BitArray(mesh.ne)
        if ch.D is None:
            self.D.Set()
        self.tx, self.ty = Parameter(0.0), Parameter(0.0)
        self.cf = SideEval(cf, CF((self.tx, self.ty)), mesh, self.D)
        self.dy = ch.h / 400

    def element_below(self, X, Y):
        """The mesh point of an element of D_h at (X, Y - j dy), the first j >= 0 that is one."""
        for j in range(4000):
            mp = self.mesh(X, Y - j * self.dy)
            if mp.nr >= 0 and self.D[mp.nr]:
                return mp
        raise RuntimeError(f"no element of D_h below ({X}, {Y})")

    def __call__(self, X, Y, points=None):
        """The values at (X, Y); points: the mesh points of the elements to extrapolate from
        (default element_below)."""
        out = []
        for i, (Xi, Yi) in enumerate(zip(X, Y)):
            self.tx.Set(Xi)
            self.ty.Set(Yi)
            out.append(self.cf(self.element_below(Xi, Yi) if points is None else points[i]))
        return np.array(out)


def wall_points(ch):
    """The starts x of the wall samples, k + 1 Gauss points on each face of the wall (fitted: the
    curved faces of "wall"; carved: the faces of Gamma_h, vertical faces skipped: their vertical
    paths all end at one point), as (x_1 sorted, the mesh points of x moved 1e-3 of the way to the
    centroid of its element of D_h). The paths end at xbar = (x_1, s(x_1)) (MATLAB samples the
    path ends of the interface quadrature, hemodynamics.m:668-682)."""
    mesh, k = ch.mesh, ch.order
    g = (np.polynomial.legendre.leggauss(k + 1)[0] + 1) / 2
    faces = []                                             # (Gauss points of the face, element of D_h)
    if ch.D is None:
        for el in mesh.Boundaries("wall").Elements():
            tr = mesh.GetTrafo(el)
            K = mesh[mesh[el.edges[0]].elements[0]]
            faces.append(([tuple(tr(si).point) for si in g], K))
    else:
        gamma = boundary_facets(mesh, ch.D)[0]
        for f in mesh.facets:
            if gamma[f.nr]:
                a, b = (np.array(mesh[v].point) for v in f.vertices)
                if abs(b[0] - a[0]) < 1e-12:
                    continue
                K = mesh[next(e for e in f.elements if ch.D[e.nr])]
                faces.append(([tuple(a + si * (b - a)) for si in g], K))
    X, P = [], []
    for pts, K in faces:
        c = np.mean([mesh[v].point for v in K.vertices], axis=0)
        for q in pts:
            q = np.array(q)
            mp = mesh(*(q + 1e-3 * (c - q)))
            assert mp.nr == K.nr, "the sample point left its element"
            X.append(q[0])
            P.append(mp)
    i = np.argsort(X)
    return np.array(X)[i], [P[j] for j in i]


def wall_shear(ch, sigma_h, samples=None):
    """(x_1, tau_w = -t . sigma_h n_F at xbar) at the path ends of wall_points (module docstring)."""
    X, P = wall_points(ch) if samples is None else samples
    s, ds = wall(ch.R)
    S = Sampler(ch, sigma_h)(X, s(X), P).reshape(-1, 2, 2)
    nrm = np.sqrt(1 + ds(X) ** 2)
    n = np.stack((-ds(X), np.ones_like(X)), axis=1) / nrm[:, None]
    t = np.stack((np.ones_like(X), ds(X)), axis=1) / nrm[:, None]
    return X, -np.einsum("pi,pij,pj->p", t, S, n)


def recirculation(X, tau, start=3.0):
    """(x_sep, x_reatt) of the first run of tau < 0 downstream of start (linear interpolation of
    the sign changes; x_reatt NaN if it does not close), or None."""
    neg = np.flatnonzero((X > start) & (tau < 0))
    if len(neg) == 0:
        return None
    i = neg[0]
    j = i
    while j + 1 < len(X) and tau[j + 1] < 0:
        j += 1
    root = lambda a, b: X[a] - tau[a] * (X[b] - X[a]) / (tau[b] - tau[a])
    xs = root(i - 1, i) if i > 0 else X[i]
    xr = root(j, j + 1) if j + 1 < len(X) else np.nan
    return float(xs), float(xr)


def flux(ch, u_h, x0, npts=40):
    """int_0^s(x0) u_x dy, Gauss-Legendre with npts points (extrapolated above Gamma_h)."""
    top = wall(ch.R)[0](x0)
    q, w = np.polynomial.legendre.leggauss(npts)
    Y = top * (q + 1) / 2
    ux = Sampler(ch, u_h)(np.full(npts, x0), Y)[:, 0]
    return float(top / 2 * w @ ux)


XS = np.linspace(0, L, 2401)[1:-1]                          # y = 0 sample abscissae


def diagnostics(ch, sol, p_h, samples=None):
    """Wall shear (at wall_points; samples: their result, reused), its peak and location,
    recirculation, pressure on y = 0 (at XS), DP, fluxes."""
    X, tau = wall_shear(ch, sol[0], samples)
    p0 = Sampler(ch, p_h)(XS, np.zeros_like(XS))
    i = int(np.argmax(tau))
    rec = recirculation(X, tau)
    pdp = Sampler(ch, p_h)(np.array(DP), np.zeros(2))
    return dict(x=X, wss=tau, xp=XS, pressure=p0, peak=float(tau[i]), x_peak=float(X[i]),
                rec=(np.nan, np.nan) if rec is None else rec, dp=float(pdp[0] - pdp[1]),
                flux=[flux(ch, sol[1], x0) for x0 in SECTIONS])


def summary(d, U=None):
    rec = d["rec"]
    return (f"peak tau_w {d['peak']:.6g} at x = {d['x_peak']:.4f}; recirculation "
            + ("none" if np.isnan(rec[0]) else f"[{rec[0]:.4f}, {rec[1]:.4f}]")
            + f"; DP = p(1,0) - p(5,0) = {d['dp']:.6g}; flux at x = 1, 3, 5: "
            + ", ".join(f"{f:.6g}" for f in d["flux"]) + ("" if U is None else f" (inlet U/3 = {U / 3:.6g})"))


QUANTITIES = ("peak", "x_peak", "x_sep", "x_reatt", "dp")


def quantities(d):
    return dict(peak=d["peak"], x_peak=d["x_peak"], x_sep=d["rec"][0], x_reatt=d["rec"][1], dp=d["dp"])


def save(path, ch, diags, params):
    """PATH.npz: per snapshot key (steady: 0) the profiles and quantities in double precision,
    the dof vector of the last solution; params as JSON."""
    from study_io import commit
    data = dict(params=json.dumps({**params, "commit": commit()}), keys=np.array(sorted(diags)),
                dofs=ch.gfu.vec.FV().NumPy().copy())
    for key, d in diags.items():
        for name in ("x", "wss", "xp", "pressure"):
            data[f"{name}_{key}"] = d[name]
        for name, v in quantities(d).items():
            data[f"{name}_{key}"] = v
        data[f"flux_{key}"] = np.array(d["flux"])
    np.savez(path, **data)


def compare(a_path, b_path, log=print):
    """Per common key: the quantities of a and b with |a - b| / |b| (x_sep, x_reatt also against
    the length of b's zone), and the profiles: max |a - b| / max |b|, the wall shear of a
    interpolated linearly to the abscissae of b (the two sample sets differ). Returns
    {key: {quantity: relative difference}}."""
    a, b = np.load(a_path), np.load(b_path)
    log(f"{a_path} vs {b_path} (reference)")
    out = {}
    for key in sorted(set(a["keys"]) & set(b["keys"])):
        log(f"  key {key}:")
        r = out[key] = {}
        zone = float(b[f"x_reatt_{key}"] - b[f"x_sep_{key}"])
        for q in QUANTITIES:
            va, vb = float(a[f"{q}_{key}"]), float(b[f"{q}_{key}"])
            r[q] = abs(va - vb) / abs(vb)
            log(f"    {q:8s} {va:12.6g} {vb:12.6g}  rel {r[q]:9.2e}"
                + (f"  / zone length {abs(va - vb) / zone:9.2e}" if q in ("x_sep", "x_reatt") else ""))
        xa, xb = a[f"x_{key}"], b[f"x_{key}"]
        keep = (xb >= xa.min()) & (xb <= xa.max())
        va, vb = np.interp(xb[keep], xa, a[f"wss_{key}"]), b[f"wss_{key}"][keep]
        r["wss"] = np.abs(va - vb).max() / np.abs(vb).max()
        r["pressure"] = np.abs(a[f"pressure_{key}"] - b[f"pressure_{key}"]).max() / np.abs(b[f"pressure_{key}"]).max()
        for name in ("wss", "pressure"):
            log(f"    {name:8s} max |a - b| / max |b| {r[name]:9.2e}")
        log(f"    flux     {a[f'flux_{key}']} vs {b[f'flux_{key}']}")
    return out


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--family", choices=("fitted", "carved"), default="fitted")
    p.add_argument("--h", type=float, default=0.05)
    p.add_argument("--k", type=int, default=2)
    p.add_argument("--R", type=float, default=0.1)
    p.add_argument("--drive", choices=("max", "mean", "pulsatile"), default="max")
    p.add_argument("--grid", choices=("right", "combo"), default="combo", help="carved background grid")
    p.add_argument("--transfer", choices=("pk", "full"), default="pk", help="carved: stress transferred")
    p.add_argument("--stab", choices=("global", "pointwise"), default="global")
    p.add_argument("--dt", type=float, default=2e-3)
    p.add_argument("--T", type=float, default=0.1)
    p.add_argument("--every", type=float, default=0.02, help="pulsatile: snapshot interval (s)")
    p.add_argument("--out", help="PATH.npz")
    p.add_argument("--compare", nargs=2, metavar=("A.npz", "B.npz"))
    a = p.parse_args()
    if a.compare:
        compare(*a.compare)
        raise SystemExit
    t0 = clock.time()
    ch = Channel(a.family, a.h, a.k, a.R, a.grid, a.transfer == "full", a.stab)
    print(ch.describe() + f"; setup {clock.time() - t0:.1f} s", flush=True)
    params = dict(driver="stenosis_ns", family=a.family, h=a.h, k=a.k, R=a.R, drive=a.drive, grid=a.grid,
                  transfer=a.transfer, stab=a.stab, mu=MU, rho=RHO, tol=TOL, maxit=MAXIT)
    t1 = clock.time()
    if a.drive == "pulsatile":
        nsteps = round(a.T / a.dt)
        every = max(1, round(a.every / a.dt))
        log = lambda n, tn, it, inc, nrm: print(f"  step {n:5d} t = {tn:.4f}: U {w0(tn):8.4f}, Picard {it:2d}, "
                                                 f"increment {inc:8.1e}, ||u|| {nrm:.6e}", flush=True)
        snaps, iters, norms, status = march(ch, a.dt, nsteps, snapshots=range(every, nsteps + 1, every), log=log)
        print(f"march {len(iters)} steps {clock.time() - t1:.1f} s ({status}), Picard max {max(iters)}", flush=True)
        for n_, d in sorted(snaps.items()):
            print(f"  t = {d['t']:.4f} (U = {d['U']:.4f}): " + summary(d, d["U"]))
        params.update(dt=a.dt, T=a.T, steps=nsteps, status=status, scheme="bdf2", iters=iters, norms=norms)
        diags = snaps
    else:
        U = DRIVES[a.drive]
        log = lambda n, inc, S, beta: print(f"  Picard {n:2d}: increment {inc:9.2e}, S {S}", flush=True)
        sol, p_h, S, us, n, inc = steady(ch, U, log)
        print(f"steady U = {U:.6g}: Picard {n} solves, increment {inc:.1e}, {clock.time() - t1:.1f} s", flush=True)
        d = diagnostics(ch, sol, p_h)
        print("  " + summary(d, U))
        params.update(U=U, picard=n, increment=inc, S=S)
        diags = {0: d}
    if a.out:
        save(a.out, ch, diags, params)
        print(f"wrote {a.out}")
