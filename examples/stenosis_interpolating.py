"""Rigid-wall Navier-Stokes flow through the planar stenosed channel of the applied paper
(experiments.tex:181-222, Example 4) on INTERPOLATING meshes: the fluid of stenosis_ns.py
(same equations, data, boundary table, Picard loop, BDF2 march and diagnostics) on the Netgen
mesh of the polygon whose wall is the polyline through points of

    Sigma = {y = s(x) = 0.5 - R exp(-4 (x - 3)^2), 0 < x < 6}

(straight edges, vertices on Sigma, no mesh.Curve; the darcy_interpolating.py family), so the
gap between Gamma_h (the polyline, boundary "wall") and Sigma is O(h^2). Two variants:

    "tpm"    u = 0 on Sigma by the Transfer Path Method along VERTICAL paths x -> xbar =
             (x_1, s(x_1)) (Sigma is a graph over x_1; MATLAB's default mapping for
             SmoothCurveHorizontal), as stokes_stress_tpm.py with g = 0:
                 uhat(x) + int_x^xbar (A sigma_h + S(gamma_h)) dl = 0   on Gamma_h,
             sigma_h the P_k part of the stress by default (as stenosis_ns.py's carved family;
             --transfer full: the whole stress, as MATLAB), no convective flux on Gamma_h;
    "plain"  uhat = 0 on Gamma_h: the polygon taken as the wall, no transfer.

Both are read by stenosis_ns.diagnostics: tau_w at the end xbar of the vertical path from k + 1
Gauss points of each polygon face, sigma_h extrapolated from the element of the face; for
"plain" too, so that the two differ only in the wall condition.

The wall faces are the only ones whose element evaluates the transfer (the measure is
restricted to the elements at the wall, as elasticity_tpm.gamma_ds). Cost per assembly, k = 2,
h = 0.05 (2906 elements, 175 wall faces): the P_k transfer row 0.4 s, the whole stress 25 s
(the bubble curls extrapolated along the paths), the rest of the forms 6 s.

Observed (steady, global S, against stenosis_ns.py --family fitted on the same h; local runs of
2026-11-27, stenosis_ns.compare; no recirculation at R = 0.10 in any family):
    R     drive  h      k   peak tau_w: fitted   tpm (rel)          plain (rel)
    0.10  max    0.05   2   12.837    12.864 (0.21 %)   12.934 (0.76 %)
    0.10  max    0.025  2   12.927    12.932 (0.044 %)  12.977 (0.39 %)
    0.10  max    0.05   3   12.947    12.947 (6e-4 %)   13.060 (0.88 %)
    0.10  mean   0.05   2   3.5127    3.5146 (0.05 %)   3.5357 (0.66 %)
    0.20  max    0.05   2   32.725    33.250 (1.6 %)    33.660 (2.9 %)
    DP = p(1,0) - p(5,0): R = 0.10, max: fitted 53.712 / 53.712 / 53.712 (h = 0.05, 0.025; k = 3),
    tpm rel 2.8e-5 / 1.5e-5 / 1.5e-5, plain 4.6e-4 / 1.1e-4 / 4.8e-4; R = 0.20: fitted 184.43,
    tpm 1.1e-3, plain 9.6e-4. Recirculation at R = 0.20, h = 0.05: fitted [3.2723, 5.4387], tpm
    [3.2687, 5.4406] (0.11 %, 0.035 %), plain [3.2696, 5.4362]. At R = 0.20 the fitted peak itself
    moves 2.8 % from h = 0.05 to 0.025 (32.725 -> 33.663; tpm at h = 0.05 is 1.2 % from it): the
    peak is not resolved there. R = 0.20, h = 0.025, k = 2, tpm against fitted at the same h (883 s,
    3.6 GB): peak 33.702 vs 33.663 (1.2e-3), recirculation [3.2659, 5.4406] vs [3.2661, 5.4405]
    (zone length 7.8e-5, 5.1e-5), DP 184.639 vs 184.624 (8.2e-5): the gate passes at R = 0.20 too.
    The plain error is the O(h^2) gap and does not fall with k; the transfer removes it.
    Pulsatile, R = 0.10, h = 0.1, dt = 2e-3, 50 steps (t <= 0.1; Picard 4 per step, 5 min): peak
    tau_w tpm / fitted 2-3 % apart at t = 0.02-0.1 (5.932 / 5.766 at 0.1), DP 0.03-0.1 %.
Cost (k = 2, max drive, R = 0.10): h = 0.05 2 min, 0.9 GB; h = 0.025 9 min, 3.6 GB (15 Picard solves).

Differences from MATLAB: those of stenosis_ns.py (stabilisation, BDF2, outlet uhat_y = 0,
Fourier waveform); the transfer of the P_k part by default (MATLAB: the whole stress); Netgen
meshes of the polygon (MATLAB: mesh2d meshes of blood_vessel, whose wall is likewise a polyline
through points of Sigma).

    python stenosis_interpolating.py [--variant tpm|plain --h 0.05 --k 2 --R 0.1 --drive max|mean] --out F.npz
    python stenosis_interpolating.py --drive pulsatile --dt 2e-3 --T 0.1 --out F.npz
    python stenosis_ns.py --compare F.npz fitted.npz
"""
import time as clock

import numpy as np
from netgen.geom2d import SplineGeometry
from ngsolve import *

import oseen_stress as oseen
import stenosis_ns as sn
import stokes_stress as st
import superlu
from component_bc import DIRICHLET, INF, NONE, free_components, traction_rows
from elasticity import compliance, free_dofs, skew, stress
from ngstpm import boundary_ds, interior_ds, transfer_paths

VARIANTS = ("tpm", "plain")


def phi(R):
    """The level set y - s(x): the fluid {phi < 0}."""
    return lambda X, Y: Y - (0.5 - R * exp(-4 * (X - 3) ** 2))


def wall_points(h, R, ratio=0.7):
    """The polyline (x_i, s(x_i)), x_i uniform in [0, 6], every chord at most ratio * h (Netgen
    then does not split it), from x = 6 to x = 0."""
    s = sn.wall(R)[0]
    n = int(np.ceil(sn.L / (ratio * h)))
    while True:
        X = np.linspace(sn.L, 0, n + 1)
        P = np.column_stack((X, s(X)))
        if np.linalg.norm(np.diff(P, axis=0), axis=1).max() <= ratio * h:
            return P
        n += 1


def interpolating_mesh(h, R):
    """The fluid mesh of the polygon (boundaries symmetry, outflow, wall = the polyline,
    inflow) and the polyline. Checks that the wall vertices are the polyline points, on Sigma."""
    W = wall_points(h, R)
    geo = SplineGeometry()
    p = [geo.AppendPoint(*q) for q in ((0.0, 0.0), (sn.L, 0.0), *W)]
    geo.Append(["line", p[0], p[1]], bc="symmetry")
    geo.Append(["line", p[1], p[2]], bc="outflow")
    for a, b in zip(p[2:-1], p[3:]):
        geo.Append(["line", a, b], bc="wall")
    geo.Append(["line", p[-1], p[0]], bc="inflow")
    mesh = Mesh(geo.GenerateMesh(maxh=h))
    on = sorted({v.nr for el in mesh.Boundaries("wall").Elements() for v in el.vertices})
    V = np.array([mesh.vertices[i].point for i in on])
    assert len(on) == len(W), (len(on), len(W))
    assert np.abs(V[:, 1] - sn.wall(R)[0](V[:, 0])).max() < 1e-12
    return mesh, W


class Channel(sn.Channel):
    """stenosis_ns.Channel (solve, picard, the Parameters U, c, w) on the interpolating mesh,
    D = None (the whole mesh); family "interpolating-tpm" or "interpolating-plain"."""

    def __init__(self, h, order, R, variant="tpm", full=False, stab="global"):
        assert variant in VARIANTS
        self.family, self.h, self.order, self.R, self.full, self.stab = (f"interpolating-{variant}", h, order, R,
                                                                         full, stab)
        mesh, self.polyline = interpolating_mesh(h, R)
        self.mesh, self.D = mesh, None
        self.table = dict(sn.TABLE, wall=(DIRICHLET, DIRICHLET)) if variant == "plain" else sn.TABLE
        self.paths = transfer_paths(mesh, phi(R), kind="vertical", order=order + 4,
                                    facets=mesh.Boundaries("wall")) if variant == "tpm" else None
        self.U, self.c, self.tau = Parameter(0.0), Parameter(0.0), Parameter(1.0)
        self.g = CF((self.U * (1 - (y / sn.HALF) ** 2), 0))
        self.beta = GridFunction(HDiv(mesh, order=order + 1))
        self.V = VectorL2(mesh, order=order)
        self.w = GridFunction(self.V)
        self.factor = superlu.inverse

        n = specialcf.normal(2)
        tau = self.tau if stab == "global" else 1 + Norm(self.beta * n) / (2 * sn.MU)
        fes, top, lhs, rhs, trial, test, sigmahat_n = st.forms(mesh, order, sn.MU, CF((0, 0)), NONE, tau,
                                                               constrained=False)
        skip = GridFunction(FacetFESpace(mesh, order=0))   # do-nothing on the boundary, wall included
        skip.Set(1, definedon=mesh.Boundaries(".*"))
        oseen.convection(lhs, trial, test, self.beta, skip)
        lhs += self.c * InnerProduct(trial[3], test[3]) * dx
        rhs += InnerProduct(self.w, test[3]) * dx(bonus_intorder=2)
        muh = test[5]
        lhs += sigmahat_n * muh * interior_ds(mesh)
        traction_rows(mesh, lhs, rhs, sigmahat_n, muh, self.table)
        if self.paths is not None:                         # no slip at xbar: g = 0, no load
            DW = BitArray(mesh.ne)                         # the elements at the wall
            DW.Clear()
            for e in mesh.Boundaries("wall").Elements():
                DW.Set(mesh[mesh[e.edges[0]].elements[0]].nr)
            dB = boundary_ds(mesh, DW, facets=mesh.Boundaries("wall"), bonus_intorder=max(6, 2 * order))
            sP, w1, w2, u, gam, uhat = trial[:6]
            sigma = stress(sP, w1, w2) if full else sP
            lhs += uhat.Transfer(self.paths, gradient=compliance(sigma, INF, sn.MU) + skew(gam)) * muh * dB
        self.fes, self.lhs, self.rhs = fes, lhs, rhs
        self.free = free_components(fes, self.table, free_dofs(fes, top, True), 5)
        self.gfu = GridFunction(fes)

    def describe(self):
        return (super().describe() + f", {len(self.polyline)} wall points"
                + (f", {'whole stress' if self.full else 'P_k part'} transferred" if self.paths else ""))


if __name__ == "__main__":
    import argparse

    from fsi_transient import rss_mb

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", choices=VARIANTS, default="tpm")
    p.add_argument("--h", type=float, default=0.05)
    p.add_argument("--k", type=int, default=2)
    p.add_argument("--R", type=float, default=0.1)
    p.add_argument("--drive", choices=("max", "mean", "pulsatile"), default="max")
    p.add_argument("--transfer", choices=("pk", "full"), default="pk", help="tpm: stress transferred")
    p.add_argument("--stab", choices=("global", "pointwise"), default="global")
    p.add_argument("--dt", type=float, default=2e-3)
    p.add_argument("--T", type=float, default=0.1)
    p.add_argument("--every", type=float, default=0.02, help="pulsatile: snapshot interval (s)")
    p.add_argument("--out", help="PATH.npz")
    a = p.parse_args()
    t0 = clock.time()
    ch = Channel(a.h, a.k, a.R, a.variant, a.transfer == "full", a.stab)
    print(ch.describe() + f"; setup {clock.time() - t0:.1f} s, RSS {rss_mb():.0f} MB", flush=True)
    params = dict(driver="stenosis_interpolating", family=ch.family, h=a.h, k=a.k, R=a.R, drive=a.drive,
                  transfer=a.transfer, stab=a.stab, mu=sn.MU, rho=sn.RHO, tol=sn.TOL, maxit=sn.MAXIT)
    t1 = clock.time()
    if a.drive == "pulsatile":
        nsteps = round(a.T / a.dt)
        every = max(1, round(a.every / a.dt))
        log = lambda n, tn, it, inc, nrm: print(f"  step {n:5d} t = {tn:.4f}: U {sn.w0(tn):8.4f}, Picard {it:2d}, "
                                                 f"increment {inc:8.1e}, ||u|| {nrm:.6e}, RSS {rss_mb():.0f} MB",
                                                 flush=True)
        snaps, iters, norms, status = sn.march(ch, a.dt, nsteps, snapshots=range(every, nsteps + 1, every), log=log)
        print(f"march {len(iters)} steps {clock.time() - t1:.1f} s ({status}), Picard max {max(iters)}", flush=True)
        for n_, d in sorted(snaps.items()):
            print(f"  t = {d['t']:.4f} (U = {d['U']:.4f}): " + sn.summary(d, d["U"]))
        params.update(dt=a.dt, T=a.T, steps=nsteps, status=status, scheme="bdf2", iters=iters, norms=norms)
        diags = snaps
    else:
        U = sn.DRIVES[a.drive]
        log = lambda n, inc, S, beta: print(f"  Picard {n:2d}: increment {inc:9.2e}, S {S}, RSS {rss_mb():.0f} MB",
                                            flush=True)
        sol, p_h, S, us, n, inc = sn.steady(ch, U, log)
        print(f"steady U = {U:.6g}: Picard {n} solves, increment {inc:.1e}, {clock.time() - t1:.1f} s", flush=True)
        d = sn.diagnostics(ch, sol, p_h)
        print("  " + sn.summary(d, U))
        params.update(U=U, picard=n, increment=inc, S=S)
        diags = {0: d}
    print(f"wall time {clock.time() - t0:.1f} s, RSS {rss_mb():.0f} MB", flush=True)
    if a.out:
        sn.save(a.out, ch, diags, params)
        print(f"wrote {a.out}")
