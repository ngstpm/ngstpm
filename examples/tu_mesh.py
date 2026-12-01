"""Tu et al. (1992)'s steady stenosis on a mesh like theirs, with their wall shear recovery: does
the peak tau_w/tau_P of axisymmetric_ns.py rise to Tu's values (26.56 / 35.82 / 55.35 at
D_s = 75 %, Re = 100 / 200 / 500) when the resolution and the recovery are Tu's?

Tu (bibliography/Tu1992.pdf): nine-node quadrilaterals, biquadratic velocity and bilinear
continuous pressure (p. 1142), 828 elements, 6882 velocity and 893 pressure unknowns (p. 1144);
these factor as a structured grid of nz = 46 axial by nr = 18 radial elements (47 x 19 = 893,
2 x 93 x 37 = 6882). The grading is read off Fig. 1 (p. 1143), so it is a parameter here:
ns elements of equal axial length on the stenosis |z| <= L/2, the rest geometrically graded
towards the inlet and outlet (upstream : downstream elements in the ratio of the two lengths),
radial sizes geometric with (axis size) / (wall size) = ratio; --fig1: the axial vertices
read off Fig. 1 (FIG1). Geometry: the straight quads of (z, s), s the radial fraction, deformed by
(0, s (r_wall(z) - 1)), vertices nodally and the rest by Set in P2 (curved wall), or --straight:
P1, the wall a polygon through the vertices (MakeStructured2DMesh(secondorder=True) segfaults in
this NGSolve build).

Wall shear (Tu's Appendix, A1-A4): the velocity gradient of the wall elements, L2-projected
along the wall onto continuous quadratics on the wall edges (unweighted arc length, as A3-A4).
Reported: the peak of that projection and the peak of the pointwise sampling of
axisymmetric_ns.wall_shear on the same solution.

Observed (2026-11-29, D_s = 75 %, Re = 100 / 200 / 500; projected peak, the pointwise one within
0.3 %): Tu's mesh (default; 828 quads, 6882 / 893 unknowns as Tu) 22.47 / 30.24 / 45.97;
ns = 8, 12, 26: 24.46 / - / 48.54, 23.10 / - / 44.18, 22.81 / - / 45.58; ratio = 2, 15:
22.44 / - / 45.54, 22.48 / - / 46.05; D_s = 25, 50 % at Re = 500: 3.61, 11.42 (Tu 3.71,
12.30). Refined (continuation Re = 100, 150, 200, 300, 400, 500): k = 2, refine 2, 4, 8:
22.64 / 30.20 / 45.58, 22.69 / 30.19 / 45.44, 22.69 / 30.19 / -; k = 3, 4 at refine 2:
22.72 / 30.21 / 45.38, 22.70 / 30.18 / 45.39. Reference 22.69 / 30.19 / 45.4.
Tu's peaks are reproduced by the polygonal wall (Fable critic, 2026-11-29): --fig1 --straight
gives 26.07 / 35.22 / 54.36 at 75 %, 12.09 and 3.66 at 50, 25 % (Re = 500), all within 2 % of
Tu, the peak at the wall vertex z = -0.125 (a re-entrant kink); --fig1 alone 23.82 / 32.37 /
49.36, --straight alone 24.34 / 32.08 / 47.97. Axis pressure and reattachment unchanged (22.0,
6.0 / 56.2, -1.4 / 249.3, -99.3 Pa; 5.35 / 9.55 / 22.70). So Tu's peaks are those of a wall
with kinks: straight-sided wall elements are inferred (Appendix: "isoparametric recipe"), not
stated. Unit-free n, tau in (A2), (A4) (factor 1 + r'^2) give +8 % at most. Lubrication (Re = 0.01, --ns 60 --nz 100 --nr 24):
L_s = 8, 16: 8.20, 8.05 (-> r_min^-3 = 8).

    python tu_mesh.py [--ns 18 --ratio 6 --nz 46 --nr 18 --refine 1 --k 2 --fig1 --straight --Re 100 200 500]
"""
import argparse
from math import cos, pi, sqrt

import numpy as np
from ngsolve import *
from ngsolve.meshes import MakeStructured2DMesh

import axisymmetric_ns as th


def graded(n, length, first):
    """n sizes growing geometrically from first, summing to length (bisection on the ratio)."""
    lo, hi = 1.0, 3.0
    for _ in range(200):
        q = (lo + hi) / 2
        if first * (q ** n - 1) / (q - 1) > length:
            hi = q
        else:
            lo = q
    if first * n >= length:
        raise ValueError(f"graded: {n} elements of {first:g} already exceed {length:g}")
    s = first * q ** np.arange(n)
    return s * length / s.sum()


# Tu's axial vertices near the stenosis, read off Fig. 1 (p. 1143, 300 dpi, edges at 297 px/R; the
# edges between z = 0 and 0.375 are noisy in the scan): 4 x 0.25 on [-1.25, -0.25], 2 x 0.125,
# 6 x 0.0625 on [0, 0.375], 8 x 0.125 to 1.375, 0.25; 9 graded elements upstream, the rest downstream.
FIG1 = np.concatenate([np.linspace(-1.25, -0.25, 5), [-0.125, 0.0], 0.0625 * np.arange(1, 7),
                       0.375 + 0.125 * np.arange(1, 9), [1.625]])


def fig1_nodes(nz, nup=9):
    f = FIG1
    up = graded(nup, f[0] - th.Z_IN, f[1] - f[0])[::-1]
    down = graded(nz - (len(f) - 1) - nup, th.Z_OUT - f[-1], f[-1] - f[-2])
    return np.concatenate([th.Z_IN + np.concatenate([[0], np.cumsum(up)])[:-1], f, f[-1] + np.cumsum(down)])


def axial_nodes(nz, ns, L):
    hs = L / ns
    up_len, down_len = -L / 2 - th.Z_IN, th.Z_OUT - L / 2
    nu = max(1, round((nz - ns) * up_len / (up_len + down_len)))
    nd = nz - ns - nu
    up = graded(nu, up_len, hs)[::-1]
    down = graded(nd, down_len, hs)
    sizes = np.concatenate([up, np.full(ns, hs), down])
    return th.Z_IN + np.concatenate([[0], np.cumsum(sizes)])


def radial_nodes(nr, ratio):
    q = ratio ** (-1.0 / (nr - 1)) if nr > 1 else 1.0
    s = q ** np.arange(nr)                                 # axis -> wall, shrinking
    return np.concatenate([[0], np.cumsum(s)]) / s.sum()


def tu_mesh(Ds, Ls, nz=46, nr=18, ns=18, ratio=6.0, order=2, fig1=False):
    """Boundaries axis (r = 0), outlet, wall, inlet; vertices on the cosine wall exactly (the vertex
    dofs of the deformation set nodally), the rest of the geometry by Set; order = 1: straight
    edges. fig1: the axial vertices of Tu's Fig. 1 (only nz = 46). The deformation is kept on
    the mesh (mesh.deformation, so it is not garbage-collected)."""
    L = Ls if th.SHAPE["Ls"] == "full" else 2 * Ls
    Z, S = (fig1_nodes(nz) if fig1 else axial_nodes(nz, ns, L)), radial_nodes(nr, ratio)
    fz = lambda t: float(np.interp(t, np.linspace(0, 1, nz + 1), Z))
    fr = lambda t: float(np.interp(t, np.linspace(0, 1, nr + 1), S))
    ng = MakeStructured2DMesh(quads=True, nx=nz, ny=nr, mapping=lambda a, b: (fz(a), fr(b))).ngmesh
    for i, name in enumerate(("axis", "outlet", "wall", "inlet")):
        ng.SetBCName(i, name)
    mesh = Mesh(ng)
    delta = 1 - sqrt(1 - Ds) if th.SHAPE["Ds"] == "area" else Ds
    rw = IfPos(L / 2 - x, IfPos(L / 2 + x, 1 - delta / 2 * (1 + cos(2 * pi * x / L)), 1), 1)
    D = GridFunction(VectorH1(mesh, order=order))
    D.Set(CF((0, y * (rw - 1))))
    r = th.wall(Ds, Ls)
    for v in mesh.vertices:
        X, Y = v.point
        D.components[1].vec[v.nr] = Y * (r(X) - 1)
    mesh.SetDeformation(D)
    mesh.deformation = D
    return mesh


def projected_shear(mesh, gfu, zmin=-5.0, zmax=30.0, nq=21):
    """Tu's recovery: tau_w/tau_P L2-projected on continuous P2 along the wall; sampled."""
    w, ur = gfu.components[0], gfu.components[1]
    G = CF((grad(w), grad(ur)), dims=(2, 2))
    nv = specialcf.normal(2)
    tau = -CF((nv[1], -nv[0])) * (BoundaryFromVolumeCF(G + G.trans) * nv) / 4
    V = H1(mesh, order=2, definedon=mesh.Boundaries("wall"))
    u, v = V.TnT()
    m = BilinearForm(u * v * ds("wall")).Assemble()
    f = LinearForm(tau * v * ds("wall")).Assemble()
    t = GridFunction(V)
    t.vec.data = m.mat.Inverse(V.FreeDofs(), inverse="umfpack") * f.vec
    pts = []
    for el in mesh.Elements(BND):
        if el.mat != "wall":
            continue
        tr = mesh.GetTrafo(el)
        for s in np.linspace(0, 1, nq):
            mip = tr(s)
            if zmin <= x(mip) <= zmax:
                pts.append((x(mip), t(mip)))
    pts.sort()
    return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])


def run(Ds, Ls, Res, nz, nr, ns, ratio, refine=1, k=2, straight=False, fig1=False, log=print):
    mesh = tu_mesh(Ds, Ls, refine * nz, refine * nr, refine * ns, ratio, order=1 if straight else max(2, k),
                   fig1=fig1)
    fes = th.spaces(mesh, k)
    nvel = 2 * fes.components[0].ndof
    log(f"Tu mesh D_s = {Ds:g}: nz {refine * nz}, nr {refine * nr}, ns {refine * ns}, ratio {ratio:g}, k {k}"
        f"{', straight' if straight else ''}{', Fig. 1 axial' if fig1 else ''}: "
        f"{mesh.ne} quads, {nvel} velocity / {fes.components[2].ndof} pressure dofs (Tu 6882 / 893)")
    rows = []
    for i, Re in enumerate(Res):
        if i == 0:
            gfu, nu = th.solve(mesh, k, [Re], log=lambda *_: None)
        else:
            nu.Set(2.0 / Re)
            th.newton(th.form(gfu.space, nu), gfu)
        zp, tp = projected_shear(mesh, gfu)
        zs, ts = th.wall_shear(mesh, gfu)
        rec = th.recirculation(zs, ts)
        pa = th.axis_pressure(mesh, gfu, [-5.0, 5.0], Re)
        ref = th.TU_PEAK.get((round(Ds, 2), Re))
        ip, js = int(np.argmax(tp)), int(np.argmax(ts))
        rows.append(dict(Re=Re, proj=tp[ip], point=ts[js], ref=ref, z=zp, tau=tp))
        log(f"  Re = {Re:g}: peak projected {tp[ip]:.3f} at Z = {zp[ip]:.3f}, pointwise {ts[js]:.3f}"
            + (f" (Tu {ref})" if ref else "")
            + f"; recirculation {'none' if rec is None else f'[{rec[0]:.2f}, {rec[1]:.2f}]'}"
            + f"; p(-5), p(5) = {pa[0]:.1f}, {pa[1]:.1f} Pa", flush=True)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--Ds", type=float, default=0.75)
    ap.add_argument("--Ls", type=float, default=2.5)
    ap.add_argument("--Re", type=float, nargs="+", default=[100, 200, 500])
    ap.add_argument("--nz", type=int, default=46)
    ap.add_argument("--nr", type=int, default=18)
    ap.add_argument("--ns", type=int, default=18)
    ap.add_argument("--ratio", type=float, default=6.0)
    ap.add_argument("--refine", type=int, default=1)
    ap.add_argument("--k", type=int, default=2, help="velocity degree (Tu: 2), pressure k - 1")
    ap.add_argument("--straight", action="store_true", help="straight-sided elements (vertices on the wall)")
    ap.add_argument("--fig1", action="store_true", help="the axial vertices of Tu's Fig. 1 (nz = 46)")
    a = ap.parse_args()
    run(a.Ds, a.Ls, sorted(a.Re), a.nz, a.nr, a.ns, a.ratio, a.refine, a.k, a.straight, a.fig1)
