"""The stenosed-vessel benchmark of the applied paper (articles/cmame-tpm-hdg/sections/
experiments.tex:185-208, Example 4): the linear hemodynamics FSI of hemodynamics.py with the flat
wall replaced by Sigma = {y = 0.5 - R exp(-4 (x - 3)^2)}, solved by the velocity-displacement
FSI of fsi_transient.py (as the paper), on two mesh families:

    interp   one Netgen mesh of fluid and wall conforming on the polyline through points of Sigma
             with spacing h ("Both meshes are constructed by linearly interpolating the interface";
             the paper: h = 0.0125, k = 3, R = 0, 0.05, 0.10, 0.20); Gamma_h^F = Gamma_h^S = the
             polyline, vertical transfer paths of length O(h^2) to Sigma;
    carved   the structured background grid of stenosis_comparison.py (MATLAB's combo grid, cut
             elements discarded, pruned; the paper: R = 0.10, h = 0.025), vertical paths across
             the O(h) gap.

Data, pulse and boundary table of hemodynamics.py; dt = 1e-4, T = 12 ms; theta-scheme fluid with a
backward-Euler first step, Newmark solid (FSITransient.march, start="euler").

Profiles (the paper's figures; MATLAB hemodynamics.m extract_profiles, :653-681, and
stenosis_profiles_tex.m): flow = Q(x_1) = 2 int u_1 dx_2 through vertical sections of the fluid
(section_flux; MATLAB's flow = "integral", not the (2/3) u_1 proxy); pressure = the mean of p_h over the vertices of the
fluid elements touching y = 0, at their centroids (hd.pressure_profile); displacement = eta_y ON
Sigma, transferred down the vertical path from k + 1 Gauss points of each face of Gamma_h^S:
d(xbar) = eta_h(x) + ell int_0^1 G_22(x + s ell e_y) ds, ell = y_Sigma(x_1) - x_2, G = A sigma_S +
S(gamma_S) extrapolated from the solid element of x (MATLAB transfer_trace_to_interface starts from
the hybrid trace etahat; here eta_h, a difference of O(h^(k+1))).

Comparison with the paper: its figure files hold MATLAB's curves (figures/stenosis_profiles.tex:
interpolating, R = 0, 0.05, 0.10, 0.20; figures/stenosis_background_profiles.tex: R = 0.10,
interpolated and background), panels (flow, pressure, displacement) x (8 ms, 12 ms). The metric
is the relative l2 difference on the reference points with 0.1 <= x <= 5.9 (the background curves
have spikes at the inlet corner, x < 0.05), the run interpolated linearly to them.

    python stenosis_benchmark.py --mesh interp|carved --R 0.1 --h 0.0125 --k 3 [--T 12e-3] --out F.mat
    python stenosis_benchmark.py --compare F.mat --ref profiles:0.1|background:interp|background:carved
"""
import re
import time as clock
from pathlib import Path

import numpy as np
from ngsolve import *

import hemodynamics as hd
from elasticity import compliance, skew
from fsi_transient import FSITransient
from ngstpm import SideEval
from stenosis_comparison import carve, stenosis_phi

FIGURES = Path(__file__).resolve().parents[3] / "articles/cmame-tpm-hdg/figures"
PANELS = ("flow", "pressure", "displacement")
SNAP_MS = (8, 12)


def sigma_y(R):
    return lambda X: 0.5 - R * np.exp(-4 * (X - 3) ** 2)


def interp_mesh(h, R):
    """Fluid (domain index 0) below the polyline through Sigma at spacing h, wall (index 1)
    above it, boundaries of hemodynamics.channel_mesh; returns mesh, DF, DS."""
    from netgen.geom2d import SplineGeometry
    ys = sigma_y(R)
    nx = round(6 / h)
    xs = np.linspace(0, 6, nx + 1)
    geo = SplineGeometry()
    corners = [geo.AppendPoint(*q) for q in ((0, 0), (6, 0), (6, 0.6), (0, 0.6))]
    sig = [geo.AppendPoint(float(X), float(ys(X))) for X in xs]
    geo.Append(["line", corners[0], corners[1]], leftdomain=1, rightdomain=0, bc="symmetry")
    geo.Append(["line", corners[1], sig[-1]], leftdomain=1, rightdomain=0, bc="outflow")
    geo.Append(["line", sig[-1], corners[2]], leftdomain=2, rightdomain=0, bc="wall_out")
    geo.Append(["line", corners[2], corners[3]], leftdomain=2, rightdomain=0, bc="top")
    geo.Append(["line", corners[3], sig[0]], leftdomain=2, rightdomain=0, bc="wall_in")
    geo.Append(["line", sig[0], corners[0]], leftdomain=1, rightdomain=0, bc="inflow")
    for a, b in zip(sig[:-1], sig[1:]):                       # fluid below, wall above
        geo.Append(["line", a, b], leftdomain=2, rightdomain=1, bc="interface")
    mesh = Mesh(geo.GenerateMesh(maxh=h))
    DF = BitArray([e.index == 0 for e in mesh.Elements(VOL)])
    return mesh, DF, ~DF


def setup(mesh_kind, h, order, dt, R, mat=hd.MATERIAL, kinematic="fluid"):
    if mesh_kind == "interp":
        mesh, DF, DS = interp_mesh(h, R)
        phi = stenosis_phi(R)
    else:
        mesh, phi, DF, DS = carve(h, R, grid="combo")
    bcF, bcS = hd.boundary_data(mesh)
    zero = CF((0, 0))
    g = lambda X, Y: CF((X - X, Y - Y))          # g = 0 (a constant 0 CF leaves the form without a test function)
    run = FSITransient(mesh, order, phi, DF, DS, mat, zero, zero, g, None, bcF, bcS, dt,
                       tau=(1.0, 1.0 / mat["mu_S"]), kind="vertical", kinematic=kinematic)
    run.R = R
    return run


def gamma_S_points(run):
    """(x, the solid element) at order + 1 Gauss points of each face of Gamma_h^S: the edges
    between an element of D_S and one that is not (a fluid element or a discarded one)."""
    mesh, DS = run.mesh, run.DS
    g = (np.polynomial.legendre.leggauss(run.order + 1)[0] + 1) / 2
    out = []
    for e in mesh.edges:
        els = [el.nr for el in e.elements]
        if len(els) != 2 or DS[els[0]] == DS[els[1]]:
            continue
        s_el = els[0] if DS[els[0]] else els[1]
        a, b = (np.array(mesh[v].point) for v in e.vertices)
        c = np.mean([mesh[v].point for v in mesh[ElementId(VOL, s_el)].vertices], axis=0)
        for si in g:
            P = a + si * (b - a)
            for eps in (1e-9, 1e-7, 1e-5):              # a point that locates in the solid element
                mp = mesh(*(P + eps * (c - P)))
                if mp.nr == s_el:
                    break
            out.append((P, mp))
    return out


def sigma_displacement(run, solid):
    """(x, d_y) on Sigma (module docstring), sorted in x."""
    mesh, ys = run.mesh, sigma_y(run.R)
    G = compliance(solid[0], run.mat["lam_S"], run.mat["mu_S"]) + skew(solid[2])
    eta = solid[1]
    tq, wq = np.polynomial.legendre.leggauss(run.order + 2)
    X, V = [], []
    for P, mp in gamma_S_points(run):
        ell = float(ys(P[0])) - P[1]
        d = eta(mp)[1]
        for tj, wj in zip(tq, wq):
            yq = P[1] + ell * (tj + 1) / 2
            d += wj / 2 * ell * SideEval(G[1, 1], CF((P[0], yq)), mesh, run.DS)(mp)
        X.append(P[0])
        V.append(d)
    i = np.argsort(X)
    return np.array(X)[i], np.array(V)[i]


def section_flux(mesh, u, xs=np.linspace(0, 6, 601), n=2400):
    """(xs, Q) with Q(x_1) = 2 int u_1(x_1, x_2) dx_2 over the fluid (both halves of the channel;
    MATLAB section_flux.m and stenosis_profiles_tex.m:66): u_h vanishes outside D_F, so the
    midpoint rule on n points of [0, 0.6] integrates over the fluid part of the section (error
    O(1/n) at the cut). The end stations are moved 1e-6 inside the box."""
    ys = (np.arange(n) + 0.5) * 0.6 / n
    Q = []
    for X in np.clip(xs, 1e-6, 6 - 1e-6):
        vals = u(mesh(np.full(n, X), ys))
        Q.append(2 * np.sum(np.asarray(vals)[:, 0]) * 0.6 / n)
    return np.array(xs), np.array(Q)


def profiles(run):
    fluid, p_h, solid, _ = run.fields()
    return dict(flow=section_flux(run.mesh, fluid[1]), pressure=hd.pressure_profile(run.mesh, p_h, run.DF),
                displacement=sigma_displacement(run, solid))


def march(mesh_kind, h, order, dt, nsteps, R, log=print):
    t0 = clock.time()
    run = setup(mesh_kind, h, order, dt, R)
    nF, nS = run.DF.NumSet(), run.DS.NumSet()
    log(f"{mesh_kind}: R = {R}, h = {h}, k = {order}, dt = {dt}, {nsteps} steps; fluid {nF}, wall {nS}, "
        f"discarded {run.mesh.ne - nF - nS}; ndof {run.fes.ndof}; setup {clock.time() - t0:.1f} s", flush=True)
    snapshots = {round(ms * 1e-3 / dt) for ms in SNAP_MS}
    norms, snaps = [], {}

    def monitor(r):
        norms.append(np.linalg.norm(r.U.FV().NumPy()))
        if not np.isfinite(norms[-1]):
            raise FloatingPointError(f"step {r.steps}: the state is not finite")
        if r.steps in snapshots:
            snaps[r.steps] = dict(profiles(r), U=r.U.FV().NumPy().copy())
            P = snaps[r.steps]
            log(f"  step {r.steps:4d}: ||U|| {norms[-1]:.4e}, max flow {P['flow'][1].max():.5g}, max p "
                f"{P['pressure'][1].max():.5g}, max |d_y| on Sigma {abs(P['displacement'][1]).max():.5g}", flush=True)
        elif r.steps % 10 == 0:
            log(f"  step {r.steps:4d}: ||U|| {norms[-1]:.4e}", flush=True)

    t1, status = clock.time(), "completed"
    try:
        run.march(nsteps, start="euler", monitor=monitor)
    except FloatingPointError as err:
        status = str(err)
        log(f"  stopped: {status}", flush=True)
    log(f"march {len(norms)} steps {clock.time() - t1:.1f} s ({status})", flush=True)
    return run, norms, snaps, status


def save(path, run, norms, snaps, status, params):
    from scipy.io import savemat
    from study_io import commit
    data = dict(status=status, norms=np.array(norms), snapshots=np.array(sorted(snaps), dtype=float),
                commit=commit(), **params)
    for n, P in snaps.items():
        for name in PANELS:
            data[f"{name}_{n}"] = np.vstack(P[name])
        data[f"U_{n}"] = P["U"]
    savemat(path, data)
    run.mesh.ngmesh.Save(path[:-4] + "_mesh.vol.gz")


def paper_curves(fname):
    """{(panel name, ms): [curve (x, y) of \\addplot number j]} from a figure file of the paper:
    six \\nextgroupplot panels in the order (flow, pressure, displacement) x (8, 12) ms."""
    text = (FIGURES / fname).read_text()
    blocks = text.split(r"\nextgroupplot")[1:]
    out = {}
    for i, b in enumerate(blocks):
        curves = []
        for c in re.findall(r"coordinates \{([^}]*)\}", b):
            pts = np.array([[float(v) for v in m.split(",")] for m in re.findall(r"\(([^)]*)\)", c)])
            curves.append((pts[:, 0], pts[:, 1]))
        out[(PANELS[i // 2], SNAP_MS[i % 2])] = curves
    return out


def reference(ref):
    """The curves of ref: "profiles:R" (stenosis_profiles.tex, R in 0, 0.05, 0.1, 0.2) or
    "background:interp|carved" (stenosis_background_profiles.tex)."""
    kind, arg = ref.split(":")
    if kind == "profiles":
        j = {0.0: 0, 0.05: 1, 0.1: 2, 0.2: 3}[float(arg)]
        C = paper_curves("stenosis_profiles.tex")
    else:
        j = {"interp": 0, "carved": 1}[arg]
        C = paper_curves("stenosis_background_profiles.tex")
    return {key: curves[j] for key, curves in C.items()}


def rel_difference(run_xy, ref_xy, lo=0.1, hi=5.9):
    """||run - ref|| / ||ref|| on the reference points in [lo, hi], run interpolated to them."""
    xr, yr = ref_xy
    keep = (xr >= lo) & (xr <= hi)
    x, y = run_xy
    i = np.argsort(x)
    yi = np.interp(xr[keep], x[i], y[i])
    return np.linalg.norm(yi - yr[keep]) / np.linalg.norm(yr[keep])


def compare(path, ref):
    from scipy.io import loadmat
    d = loadmat(path)
    dt = float(d["dt"].ravel()[0])
    R = reference(ref)
    print(f"{path} vs paper {ref}: status {str(d['status'][0])}, {len(d['norms'].ravel())} steps")
    print(f"  {'ms':>3}  {'flow':>9}  {'pressure':>9}  {'displ.':>9}")
    rows = {}
    for ms in SNAP_MS:
        n = round(ms * 1e-3 / dt)
        if f"flow_{n}" not in d:
            continue
        rows[ms] = [rel_difference(d[f"{name}_{n}"], R[(name, ms)]) for name in PANELS]
        print(f"  {ms:3d}" + "".join(f"  {v:9.2e}" for v in rows[ms]))
    return rows


def paper_yardstick():
    """MATLAB against itself: interpolated vs background (R = 0.10), and the interpolated R = 0.10
    of the two figure files (the same run if they agree)."""
    B, P = reference("background:interp"), reference("profiles:0.1")
    C = reference("background:carved")
    print("paper yardstick (relative l2 on 0.1 <= x <= 5.9)")
    print(f"  {'ms':>3}  {'':>26}  {'flow':>9}  {'pressure':>9}  {'displ.':>9}")
    for ms in SNAP_MS:
        for label, a, b in (("carved vs interp (MATLAB)", C, B), ("fig. files interp R=0.1", B, P)):
            print(f"  {ms:3d}  {label:>26}" + "".join(f"  {rel_difference(a[(n, ms)], b[(n, ms)]):9.2e}"
                                                    for n in PANELS))


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mesh", choices=("interp", "carved"), default="interp")
    p.add_argument("--R", type=float, default=0.1)
    p.add_argument("--h", type=float, default=0.0125)
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--dt", type=float, default=1e-4)
    p.add_argument("--T", type=float, default=12e-3)
    p.add_argument("--out", help="the .mat file")
    p.add_argument("--compare", metavar="F.mat")
    p.add_argument("--ref", default="profiles:0.1")
    p.add_argument("--yardstick", action="store_true")
    a = p.parse_args()
    if a.yardstick:
        paper_yardstick()
    elif a.compare:
        compare(a.compare, a.ref)
    else:
        nsteps = round(a.T / a.dt)
        run, norms, snaps, status = march(a.mesh, a.h, a.k, a.dt, nsteps, a.R)
        if a.out:
            save(a.out, run, norms, snaps, status, dict(mesh=a.mesh, R=a.R, h=a.h, k=a.k, dt=a.dt, T=a.T))
            print(f"wrote {a.out}")
