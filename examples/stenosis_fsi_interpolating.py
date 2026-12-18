"""Navier-Stokes / linear elasticity FSI through the planar stenosis on INTERPOLATING meshes
(applied paper, experiments.tex:209-222: "Pulsatile flow through a stenosis", linearly
interpolating meshes, Tu's waveform): the march of fsi_transient.FSITransient with
convection=True on one Netgen mesh of two subdomains that share the polyline through points of

    Sigma = {y = s(x) = 0.5 - R exp(-4 (x - 3)^2)}

(the polyline of stenosis_interpolating.py, boundary "interface"): the fluid below it, the wall
between it and y = 0.6. Both sides interpolate Sigma, Gamma_h^F = Gamma_h^S = the polyline, at
distance O(h^2) from Sigma; the traction and kinematic rows are transferred to Sigma along
vertical paths (kind="vertical", phi = stenosis_comparison.stenosis_phi), the interface fixed.

Data: fluid as stenosis_ns.py (rho_F = 1, mu_F = 0.035; inflow uhat = (w0(t) (1 - 4 y^2), 0),
w0 Tu's waveform with the 0.05 s ramp, outflow and symmetry (sigma n)_x = 0, uhat_y = 0); wall
as hemodynamics.py (materials (50), Winkler b0 = 4e6, top etahat_x = 0, (sigma n)_y = 0, clamped
ends wall_in, wall_out); zero initial state. Time: FSITransient (theta-scheme fluid with one
Euler step, Newmark solid), dt = 1e-4 in the paper. Convection: beta = u_F^n (MATLAB
hemodynamics.m:530-535); the fluid stabilisation tau_F = 1 + rho_F W0_MAX/(2 mu_F) = 367.8
(MATLAB's recipe for convection = true, hemodynamics.m:178-183, U the peak inflow speed), the
solid tau_S mu_S = 1 (hemodynamics.py). The whole stress in the transferred rows (full=True,
FSITransient's default and MATLAB; Jaime, 2026-12-10); --transfer pk keeps only its P_k part.

Recorded: ||U|| after every step, and at the snapshot steps the axis flow and pressure
(hemodynamics.flow_profile, pressure_profile), the displacement of the outer wall y = 0.6
(stenosis_comparison.wall_profile) and the wall shear on Sigma (stenosis_ns.wall_shear, fluid
side: the path ends of the interface faces).

--family carved runs the same march on the carved combo grid (stenosis_comparison.carve), not in
the paper. Observed (h = 0.05, k = 2, --transfer full --tau-F 858.14 --tau-I 72.43, 4 steps, local):
interpolating ||U|| 2.02e2 at h = 0.1; carved ||U|| 3.89e2, axis flow 0.0132 and |wall d_y| 2.39e-6 at
step 4 (interpolating h = 0.1: 0.0130, 2.48e-6); 18 s/step, 0.9 GB.

    python stenosis_fsi_interpolating.py [--h 0.1 --k 2 --R 0.1 --dt 1e-4 --steps 100 --every 50] --out F.npz
    python stenosis_fsi_interpolating.py --family carved --transfer full --tau-F 858.14 --tau-I 72.43 ...
"""
import json
import time as clock
from math import pi as PI

import numpy as np
from netgen.geom2d import SplineGeometry
from ngsolve import *

import hemodynamics as hd
import stenosis_comparison as sc
import stenosis_ns as sn
from component_bc import DIRICHLET, NEUMANN
from fsi_transient import FSITransient, rss_mb, t
from stenosis_interpolating import wall_points
from ngstpm import boundary_facets

H = 0.6
TAU_F = 1 + sn.RHO * sn.W0_MAX / (2 * sn.MU)
TABLE_F = {"inflow": (DIRICHLET, DIRICHLET), "outflow": (NEUMANN, DIRICHLET), "symmetry": (NEUMANN, DIRICHLET)}


def w0_cf():
    """stenosis_ns.w0 as a CF in the time Parameter t of fsi_transient (period 1 s)."""
    s = 2 * PI * t
    c = sn.FOURIER
    w = 100 * (c[0] + c[1] * cos(s) + c[2] * cos(2 * s) + c[3] * cos(3 * s)
               + c[4] * sin(s) + c[5] * sin(2 * s) + c[6] * sin(3 * s)) / 2000
    ramp = sn.RAMP * sn.PERIOD
    return w * IfPos(ramp - t, t / ramp, 1.0)


def two_domain_mesh(h, R):
    """Fluid (index 0) below the polyline, wall (index 1) between it and y = 0.6, one mesh
    conforming on the polyline ("interface"). Returns mesh, DF, DS, the polyline (x = 6 -> 0).
    Asserts that Netgen kept the polyline points as the only interface vertices (at h = 0.3 it
    splits the chords of 0.21 > the wall thickness 0.1; h <= 0.2 is fine)."""
    W = wall_points(h, R)
    P = W[::-1]                                                   # x = 0 -> 6
    geo = SplineGeometry()
    p = [geo.AppendPoint(*q) for q in ((0, 0), (sn.L, 0), (sn.L, H), (0, H))]
    w = [geo.AppendPoint(*q) for q in P]
    geo.Append(["line", p[0], p[1]], leftdomain=1, rightdomain=0, bc="symmetry")
    geo.Append(["line", p[1], w[-1]], leftdomain=1, rightdomain=0, bc="outflow")
    geo.Append(["line", w[-1], p[2]], leftdomain=2, rightdomain=0, bc="wall_out")
    geo.Append(["line", p[2], p[3]], leftdomain=2, rightdomain=0, bc="top")
    geo.Append(["line", p[3], w[0]], leftdomain=2, rightdomain=0, bc="wall_in")
    geo.Append(["line", w[0], p[0]], leftdomain=1, rightdomain=0, bc="inflow")
    for a, b in zip(w[:-1], w[1:]):                               # going +x: the wall on the left
        geo.Append(["line", a, b], leftdomain=2, rightdomain=1, bc="interface")
    mesh = Mesh(geo.GenerateMesh(maxh=h))
    on = sorted({v.nr for el in mesh.Boundaries("interface").Elements() for v in el.vertices})
    V = np.array([mesh.vertices[i].point for i in on])
    assert len(on) == len(W) and np.abs(V[:, 1] - sn.wall(R)[0](V[:, 0])).max() < 1e-12
    DF = BitArray([e.index == 0 for e in mesh.Elements(VOL)])
    assert all(np.mean([mesh[v].point[1] for v in e.vertices]) < 0.5 for e in mesh.Elements(VOL) if DF[e.nr])
    return mesh, DF, ~DF, W


def setup(h, order, dt, R, mat=hd.MATERIAL, full=True, solver="superlu", tau_F=TAU_F, tau_I=None,
          family="interpolating", kinematic="fluid"):
    """The FSITransient run at rest; run.R, run.h, run.D (= D_F) for stenosis_ns.wall_shear.
    tau_I: the fluid tau on Gamma_h^F only (MATLAB fluid_tau_interface; tupuls_R0p10_f3 has
    tau_F 858.14, tau_I 72.43), through the facet indicator of boundary_facets(mesh, D_F).
    family "carved": stenosis_comparison.carve on MATLAB's combo grid (run.polyline = None).
    kinematic: the faces that test the kinematic row in FSITransient ("fluid", the default, or
    "solid"). With "fluid" the fluid stabilisation of the traction row sits on Gamma_h^S, where the tau_I
    indicator is read: the same faces for "interpolating", not for "carved" (there tau_F is used)."""
    if family == "carved":
        mesh, _, DF, DS = sc.carve(h, R, grid="combo")
        W = None
    else:
        mesh, DF, DS, W = two_domain_mesh(h, R)
    if tau_I is not None:
        tau_F = tau_F + (tau_I - tau_F) * boundary_facets(mesh, DF)[1]
    zero = CF((0, 0))
    gD = CF((w0_cf() * (1 - (y / sn.HALF) ** 2), 0))
    g = lambda X, Y: CF((X - X, Y - Y))                           # u_F - eta' = 0 at xbar
    run = FSITransient(mesh, order, sc.stenosis_phi(R), DF, DS, mat, zero, zero, g, None,
                       (TABLE_F, gD, None), (hd.TABLE_S, zero, None), dt, tau=(tau_F, 1.0 / mat["mu_S"]),
                       full=full, solver=solver, kind="vertical", convection=True, kinematic=kinematic)
    run.R, run.h, run.D, run.polyline = R, h, DF, W
    return run


def profiles(run):
    fluid, p_h, *_ = run.fields()
    X, tau = sn.wall_shear(run, fluid[0])
    return dict(sc.profiles(run), wss=(X, tau))


def march(h, order, dt, nsteps, R, every, log=print, full=True, checkpoint=None, tau_F=TAU_F, tau_I=None,
          family="interpolating", kinematic="fluid"):
    """checkpoint(run, norms, snaps, status): called after each snapshot (writes the partial
    result, so a run stopped by its wall-time limit keeps what it reached)."""
    t0 = clock.time()
    run = setup(h, order, dt, R, full=full, tau_F=tau_F, tau_I=tau_I, family=family, kinematic=kinematic)
    log(f"{family} FSI: h = {h}, k = {order}, R = {R}, dt = {dt}, {nsteps} steps; fluid {run.DF.NumSet()}, "
        f"wall {run.DS.NumSet()} elements, {"-" if run.polyline is None else len(run.polyline)} interface points; ndof {run.fes.ndof}; tau_F "
        f"{tau_F:.4g}, interface {tau_I}; full {full}; setup {clock.time() - t0:.1f} s, RSS {rss_mb():.0f} MB",
        flush=True)
    norms, snaps, states = [], {}, {}
    run.states = states                                  # saved by save(), checkpoints included

    def monitor(r):
        norms.append(float(np.linalg.norm(r.U.FV().NumPy())))
        if not np.isfinite(norms[-1]):
            raise FloatingPointError(f"step {r.steps}: the state is not finite")
        if r.steps % every == 0:
            P = snaps[r.steps] = profiles(r)
            states[r.steps] = r.U.FV().NumPy().copy()
            log(f"  step {r.steps:5d} t = {1e3 * r.time:7.2f} ms: ||U|| {norms[-1]:.4e}, max flow "
                f"{P['flow'][1].max():.5g}, max p {P['pressure'][1].max():.5g}, max |wall d_y| "
                f"{abs(P['wall'][1]).max():.4g}, peak tau_w {P['wss'][1].max():.5g}; {clock.time() - t0:.0f} s, "
                f"RSS {rss_mb():.0f} MB", flush=True)
            if checkpoint is not None:
                checkpoint(r, norms, snaps, f"running (step {r.steps})")
        elif r.steps % 10 == 0:
            log(f"  step {r.steps:5d}: ||U|| {norms[-1]:.4e}", flush=True)

    status = "completed"
    t1 = clock.time()
    try:
        run.march(nsteps, start="euler", monitor=monitor)
    except FloatingPointError as err:
        status = str(err)
    log(f"march {len(norms)} steps {clock.time() - t1:.1f} s ({status})", flush=True)
    return run, norms, snaps, status


def save(path, run, norms, snaps, status, params):
    from study_io import commit
    data = dict(params=json.dumps({**params, "status": status, "commit": commit()}), norms=np.array(norms),
                snapshots=np.array(sorted(snaps)), dofs=run.U.FV().NumPy().copy())
    for n, P in snaps.items():
        for name, v in P.items():
            data[f"{name}_{n}"] = np.vstack(v)
    for n, U in getattr(run, "states", {}).items():           # full double-precision states
        data[f"U_{n}"] = U
    np.savez(path, **data)
    if params.get("family") != "carved":   # Mesh.Save segfaults on background_mesh (one face descriptor,
        run.mesh.ngmesh.Save(path[:-4] + "_mesh.vol.gz")   # seven bc names); rebuild it with sc.carve


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--h", type=float, default=0.1)
    p.add_argument("--k", type=int, default=2)
    p.add_argument("--R", type=float, default=0.1)
    p.add_argument("--dt", type=float, default=1e-4)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--every", type=int, default=50, help="profiles every so many steps")
    p.add_argument("--transfer", choices=("pk", "full"), default="full")
    p.add_argument("--family", choices=("interpolating", "carved"), default="interpolating")
    p.add_argument("--width", type=float, default=0.5, help="Sigma: 0.5 - R exp(-((x - 3)/width)^2); MATLAB pulsatile 0.375")
    p.add_argument("--tau-F", type=float, default=TAU_F, help="fluid tau (MATLAB fluid_tau)")
    p.add_argument("--tau-I", type=float, help="fluid tau on the interface faces (MATLAB fluid_tau_interface)")
    p.add_argument("--kinematic", choices=("fluid", "solid"), default="fluid",
                   help="the faces that test the kinematic row (FSITransient): fluid (default) or solid")
    p.add_argument("--out", help="PATH.npz")
    a = p.parse_args()
    sc.A = 1 / a.width ** 2
    params = dict(driver="stenosis_fsi_interpolating", h=a.h, k=a.k, R=a.R, dt=a.dt, steps=a.steps,
                  transfer=a.transfer, tau_F=a.tau_F, tau_I=a.tau_I, family=a.family, width=a.width,
                  kinematic=a.kinematic)
    ckpt = None if not a.out else lambda r, n, s, st: save(a.out, r, n, s, st, params)
    run, norms, snaps, status = march(a.h, a.k, a.dt, a.steps, a.R, a.every, full=a.transfer == "full",
                                      checkpoint=ckpt, tau_F=a.tau_F, tau_I=a.tau_I, family=a.family,
                                      kinematic=a.kinematic)
    if a.out:
        save(a.out, run, norms, snaps, status, params)
