"""The kidney campaign (HDG/reports/elastodynamics-kidney/cosmos-4409987/kidney_campaign.py) on a
stored mesh with a geometric variant of D_h (elastodynamics_geometry.snapped: "unpruned",
"pruned", "closest:<min angle>", ...). The formulation is elastodynamics.py, unchanged.
One process = one (mode, case, form, variant, k, mesh).

growth: zero data, random eta (v) start, dt = 0.01, T = 1: rate = log of the state norm over
        the second half per unit time (as the INSTABILITY table of elastodynamics.py).
smooth: SMOOTH of elastodynamics.py to T, dt = T/ceil(T/h): the error columns every step.
Saves OUT.mat (scipy.io, double precision): params, times, norms (growth) or errors (smooth),
the final dof vector, and the mesh as OUT_mesh.vol.gz.
"""
import argparse
import math
import subprocess
import sys
import time as clock
from pathlib import Path

import numpy as np
from scipy.io import savemat
from ngsolve import CF, VOL, GridFunction, SetNumThreads, TaskManager

import elastodynamics as ed
import elastodynamics_geometry as eg

CASES = {"disk": "Example 2 (unfitted disk)", "kidney": "Example 3 (kidney)"}
FORMS = {"displacement": (ed.Elastodynamics, ed.run, ed.COLUMNS),
         "velocity": (ed.VelocityStress, ed.run_velocity, ed.VCOLUMNS)}

p = argparse.ArgumentParser()
p.add_argument("--mode", choices=("growth", "smooth"), required=True)
p.add_argument("--case", choices=CASES, default="kidney")
p.add_argument("--form", choices=FORMS, required=True)
p.add_argument("--variant", required=True)
p.add_argument("--mesh", required=True, help="stored background mesh (.vol.gz) or structured:h")
p.add_argument("--k", type=int, required=True)
p.add_argument("--h", type=float, required=True)
p.add_argument("--T", type=float, default=None, help="growth 1, smooth 10")
p.add_argument("--dt", type=float, default=None, help="growth 0.01, smooth T/ceil(T/h)")
p.add_argument("--threads", type=int, default=1)
p.add_argument("--out", required=True)
a = p.parse_args()
SetNumThreads(a.threads)

name = CASES[a.case]
mesh, phi, D = eg.snapped(a.case, eg.load_mesh(a.mesh), a.variant)
off = eg.offsets(mesh, phi, D)
kw = dict(phi=phi, D=D, dirichlet=".*")
cls, runner, columns = FORMS[a.form]
mat = ed.material()
try:
    sha = subprocess.run(["git", "-C", str(Path(__file__).parent), "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True).stdout.strip() or "unknown"
except OSError:
    sha = "unknown"
params = dict(mode=a.mode, case=name, form=a.form, variant=a.variant, mesh=a.mesh, k=a.k, h=a.h,
              nD=D.NumSet(), maxR=off[:, 2].max(), maxoffset=off[:, 4].max(), commit=sha, **mat)
print(f"{a.mode} {a.case} {a.form} {a.variant} k={a.k} h={a.h}: #D_h {D.NumSet()}, "
      f"max R {off[:, 2].max():.3f}", flush=True)
t0 = clock.time()
times, hist = [], []
status = "completed"

with TaskManager():
    if a.mode == "growth":
        T = a.T or 1.0
        dt = a.dt or 0.01
        r = cls(mesh, a.k, mat, CF((0, 0)), CF((0, 0)) * ed.t, dt, **kw)
        gf = GridFunction(r.fes)
        gf.vec[:] = 0
        v = gf.components[3].vec.FV().NumPy()
        v[:] = np.random.default_rng(0).standard_normal(len(v))
        r.U.data = gf.vec
        for n in range(round(T / dt)):
            r.step()
            nrm = float(np.linalg.norm(r.U.FV().NumPy()))
            times.append(r.time)
            hist.append(nrm)
            if not math.isfinite(nrm) or nrm > 1e200:
                status = f"step {n + 1}: norm {nrm:.3e}"
                break
        m = len(hist)
        rate = (math.log(hist[-1] / hist[m // 2]) / ((m - 1 - m // 2) * dt)
                if status == "completed" else float("inf"))
        print(f"  rate {rate:.4g}, |U| {hist[0]:.3e} -> {hist[-1]:.3e} ({status})", flush=True)
        out = dict(norms=np.array(hist), rate=rate)
    else:
        T = a.T or 10.0
        nsteps = math.ceil(T / a.h) if a.dt is None else round(T / a.dt)
        dt = T / nsteps

        def monitor(r):
            e = r.errors(ed.SMOOTH)
            times.append(r.time)
            hist.append(e)
            if r.steps % max(1, nsteps // 20) == 0:
                print(f"  t {r.time:7.3f}: " + "  ".join(f"{c} {x:.3e}" for c, x in zip(columns, e)), flush=True)
            if not all(math.isfinite(x) for x in e) or max(e) > 1e100:
                raise FloatingPointError(f"step {r.steps}: errors {max(e):.3e}")
        try:
            r = runner(mesh, a.k, ed.SMOOTH, mat, dt, nsteps, monitor=monitor, **kw)
        except FloatingPointError as err:
            status, r = str(err), None
        out = dict(errors=np.array(hist), columns=np.array(columns, dtype=object))
        print(f"  final max error {max(hist[-1]):.3e} ({status})", flush=True)

params.update(T=T, dt=dt, status=status, seconds=clock.time() - t0)
dofs = np.array(r.U.FV().NumPy()) if r is not None else np.zeros(0)
points = np.array([mesh[v].point for v in mesh.vertices])
tris = np.array([[v.nr for v in el.vertices] for el in mesh.Elements(VOL)])
savemat(a.out, dict(params=params, times=np.array(times), dofs=dofs, points=points, tris=tris, **out))
if not a.mesh.startswith("structured:"):  # saving a structured mesh crashes netgen
    mesh.ngmesh.Save(str(Path(a.out).with_suffix("")) + "_mesh.vol.gz")
print(f"  saved {a.out} ({params['seconds']:.1f} s)", flush=True)
