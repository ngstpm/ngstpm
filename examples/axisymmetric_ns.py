"""Steady axisymmetric Navier-Stokes (no swirl) by Taylor-Hood P_k/P_{k-1}, the reference solver
for Tu, Deville, Dheur & Vanderschuren, J. Biomech. 25 (1992) 1141-1152 (rigid tube with a
cosine stenosis; HDG/bibliography/Tu1992.pdf). Coordinates (x, y) = (z, r), r >= 0.

Unknowns u = (w, u_r) (axial, radial), p. With D(u) = grad u + grad u^T and r the weight,

    (nu/2) (D(u), D(v))_r + 2 nu (u_r/r, v_r/r)_r + (grad u u, v)_r
        - (p, div u + u_r/r)_r - (q, div u + u_r/r)_r = 0,

i.e. the weak form of rho (u . grad) u - div sigma = 0, div u + u_r/r = 0 in cylindrical
coordinates with sigma = -p I + nu D(u) (hoop stress 2 nu u_r/r). (., .)_r = int . r dz dr, so
the axis r = 0 carries only u_r = 0: the symmetry condition dw/dr = 0 is natural (weight 0).
Wall: u = 0; inlet: Tu's (6), w = w_0 (1 - r^2); outlet: traction free, sigma n = 0 (Tu's (7)).

Nondimensional: lengths by the tube radius R, velocities by the mean inlet velocity U, so
w_0 = 2 and nu = 2/Re (Re = 2 R U / nu_phys). Steady solve: Newton from the Stokes solution,
continued along the Reynolds numbers given (in increasing order).

Stenosis (Tu: "of cosine form", D_s the reduction of the lumen area, L_s the stricture length;
the formula is not printed, ASSUMED here as Deshpande et al. 1976 with L_s the full length):

    r_wall(z) = 1 - (delta/2) (1 + cos(2 pi z / L_s))  for |z| <= L_s/2,  1 otherwise,
    delta = 1 - sqrt(1 - D_s).

Domain z in (-16.3, 37.6) (Tu, steady runs). Outputs (Tu's normalisations): the wall shear stress
over that of Poiseuille flow, tau_w / (4 nu U / R) = -t . D(u) n / 4 (t = (1, r'), n = (-r', 1)
normalised: positive for forward flow); the axis pressure in Pa, p rho U^2 with rho = 1060 kg/m^3,
U = Re nu_phys / (2R), nu_phys = 4e-6 m^2/s, R = 5e-3 m; the recirculation zone (where tau_w < 0
downstream of the throat); the flux int w r dr (1/2 exactly) at a few sections.

Reference values (Tu, text p. 1145-1146, L_s = 2.5): peak normalised tau_w 26.56, 35.82, 55.35
for D_s = 75 % at Re = 100, 200, 500; 3.71, 12.30, 55.35 for D_s = 25, 50, 75 % at Re = 500.

Observed (Taylor-Hood, Re = 500): the four readings of D_s (area / diameter reduction) and L_s
(full / half length), k = 2, hnear = 0.05: peak 3.59, 11.20, 43.19 (D_s = 25, 50, 75 %) for
area / full; 2.84, 7.86, 29.38 for area / half; 8.41, 43.19, > 200 for diameter / full; 6.04,
29.38, > 150 for diameter / half. Only area / full (the default) is near Tu. Refined (COSMOS
4414266-72): D_s = 75 %, Re = 100, 200, 500: 22.49, 29.65, 43.19 (k = 2, hnear 0.05), 22.61,
30.06, 44.91 (k = 2, 0.025), 22.88, 30.51, 46.21 (k = 3, 0.025); D_s = 25, 50 %, k = 2, 0.025:
3.59, 11.32; k = 2, hnear 0.0125: 22.99, 30.56, 45.98. These are not converged: the increments
grow at Re = 100, 200, and the wall was the polyline of AddCurve (segments 0.029 R, now L_s/1000; re-entrant
kinks), which inflates the sampled maximum once hnear < 0.029. The exact-cosine structured mesh
of tu_mesh.py gives 22.69, 30.19, 45.4 (k = 2 to 4, to 0.1 %), the reference. Tu is 3, 9 and
17-22 % higher at D_s = 25, 50, 75 %, by a ratio that grows with Re (1.17, 1.19, 1.22) and with
D_s, and does not close with refinement. Investigated (2026-11-27): the wall digitised from Tu Fig. 2(a) is this cosine
to 0.02 R (best fit L 2.50-2.55, r_min 0.475-0.495); the peak is sensitive to the throat, ~7 % per
0.01 of r_min (r_min = 0.47 would match Tu's peaks), but Tu's axis pressure (Fig. 2(b), Re = 100,
200, 500: p(-5) ~ 20, 53, 248 Pa; p(5) ~ 5, 0, -98) is matched by r_min = 0.50 (22.1, 56.6, 250.0;
6.0, -1.5, -99.6) and not by 0.47 (25.9, 69.8, 334.4; 4.8, -7.8, -128.6); the reattachment points
of Fig. 2(a) (~5.8, ~10.2 at Re = 100, 200) match too. So the flow field agrees with Tu and only
the peak tau_w differs. Not explained by Tu's resolution (2026-11-29, tu_mesh.py): Tu's element
(Q2/Q1) on a structured 46 x 18 mesh with exactly Tu's 6882 / 893 unknowns and Tu's wall L2
projection gives 22.47, 30.24, 45.97, and 24.5 / 48.5 at Re = 100 / 500 on the coarsest axial
grading tried (8 elements on the stenosis); none reaches Tu. The normalisation and the D_s
reading are confirmed by the lubrication limit (Re = 0.01, L_s = 8, 16: peak 8.20, 8.05 ->
r_min^-3 = 8). The cause (Fable critic, 2026-11-29): Tu's axial vertices of Fig. 1 with
straight-sided wall elements give 26.07, 35.22, 54.36 (and 12.09, 3.66 at D_s = 50, 25 %), within
2 % of Tu, the peak at a wall vertex: Tu's peaks are those of a polygonal wall with kinks, the
flow otherwise unchanged (tu_mesh.py --fig1 --straight).

    python axisymmetric_ns.py [--Ds 0.75 --Ls 2.5 --Re 100 200 500 --k 2 --h 0.25 --hnear 0.05]
"""
import argparse

import numpy as np
from netgen.geom2d import SplineGeometry
from ngsolve import *
from math import cos, pi, sqrt                          # after ngsolve's *, for the float wall

Z_IN, Z_OUT = -16.3, 37.6
NU_PHYS, R_PHYS, RHO = 4e-6, 5e-3, 1060.0
TU_PEAK = {(0.75, 100): 26.56, (0.75, 200): 35.82, (0.75, 500): 55.35,
           (0.25, 500): 3.71, (0.50, 500): 12.30}


SHAPE = dict(Ds="area", Ls="full")     # the reading of Tu's D_s and L_s (--Ds-kind, --Ls-kind)


def wall(Ds, Ls):
    """r_wall(z) (see the module docstring). SHAPE["Ds"] = "diameter": delta = D_s (the throat
    radius 1 - D_s) instead of the area reduction; SHAPE["Ls"] = "half": L_s the half-length
    (the stenosis spans |z| <= L_s) instead of the full length."""
    delta = 1 - sqrt(1 - Ds) if SHAPE["Ds"] == "area" else Ds
    L = Ls if SHAPE["Ls"] == "full" else 2 * Ls

    def r(z):
        return 1 - delta / 2 * (1 + cos(2 * pi * z / L)) if abs(z) <= L / 2 else 1.0
    return r


def tube_mesh(Ds, Ls, h=0.25, hnear=0.05, zone=(-4.0, 25.0), order=2):
    """The meridian (z, r) of the stenosed tube, boundaries inlet, outlet, wall, axis; maxh hnear
    on z in zone (three subdomains split by the lines z = zone), h elsewhere; curved to order."""
    r = wall(Ds, Ls)
    a, b = zone
    geo = SplineGeometry()
    pts = [geo.AppendPoint(*q) for q in ((Z_IN, 0), (a, 0), (b, 0), (Z_OUT, 0),
                                         (Z_OUT, 1), (b, 1), (a, 1), (Z_IN, 1))]
    for i, j, bc, left in ((0, 1, "axis", 1), (1, 2, "axis", 2), (2, 3, "axis", 3), (3, 4, "outlet", 3),
                           (4, 5, "wall", 3), (6, 7, "wall", 1), (7, 0, "inlet", 1)):
        geo.Append(["line", pts[i], pts[j]], leftdomain=left, rightdomain=0, bc=bc)
    geo.Append(["line", pts[1], pts[6]], leftdomain=1, rightdomain=2, bc="cut")
    geo.Append(["line", pts[2], pts[5]], leftdomain=2, rightdomain=3, bc="cut")
    # wall of the middle subdomain, from z = b back to z = a (counterclockwise around domain 2).
    # AddCurve is a polyline of 1000 segments: spanning only the stenosis keeps them short
    # (L/1000); over the whole zone they were 0.038 long for Deshpande's M0, a geometric error
    # of 0.05 % in the pressure drop that did not decrease with hnear. Straight walls elsewhere.
    L = Ls if SHAPE["Ls"] == "full" else 2 * Ls
    c, d = max(a, -L / 2), min(b, L / 2)
    pc, pd = (geo.AppendPoint(c, 1), geo.AppendPoint(d, 1))
    geo.Append(["line", pts[5], pd], leftdomain=2, rightdomain=0, bc="wall", maxh=hnear)
    geo.AddCurve(lambda t: (d + t * (c - d), r(d + t * (c - d))), leftdomain=2, rightdomain=0,
                 bc="wall", maxh=hnear)
    geo.Append(["line", pc, pts[6]], leftdomain=2, rightdomain=0, bc="wall", maxh=hnear)
    geo.SetDomainMaxH(2, hnear)
    mesh = Mesh(geo.GenerateMesh(maxh=h))
    mesh.Curve(order)
    return mesh


def spaces(mesh, k):
    """(w, u_r, p): P_k, P_k, P_{k-1} continuous; u_r = 0 also on the axis."""
    W = H1(mesh, order=k, dirichlet="inlet|wall")
    Ur = H1(mesh, order=k, dirichlet="inlet|wall|axis")
    Q = H1(mesh, order=k - 1)
    return W * Ur * Q


def form(fes, nu, f=None, convect=True, gN=None):
    """The residual form of the module docstring; f: a vector CF load, gN: the traction sigma n
    on the outlet (default 0, Tu's (7)); both for manufactured tests."""
    (w, ur, p), (v, vr, q) = fes.TnT()
    u, v_ = CF((w, ur)), CF((v, vr))
    Gu, Gv = CF((grad(w), grad(ur)), dims=(2, 2)), CF((grad(v), grad(vr)), dims=(2, 2))
    r = y
    divu, divv = Gu[0, 0] + Gu[1, 1] + ur / r, Gv[0, 0] + Gv[1, 1] + vr / r
    a = BilinearForm(fes)
    integrand = (nu / 2 * InnerProduct(Gu + Gu.trans, Gv + Gv.trans) + 2 * nu * ur * vr / r ** 2
                 - p * divv - q * divu) * r
    if convect:
        integrand += InnerProduct(Gu * u, v_) * r
    if f is not None:
        integrand -= InnerProduct(f, v_) * r
    a += integrand * dx(bonus_intorder=2)
    if gN is not None:
        a += -InnerProduct(gN, v_) * r * ds("outlet", bonus_intorder=2)
    return a


def newton(a, gfu, maxit=30, tol=1e-10):
    """Newton's method on the free dofs until |du| <= tol |u| (Euclidean norms of the dof
    vectors); the number of iterations, RuntimeError if it fails."""
    res, free = gfu.vec.CreateVector(), gfu.space.FreeDofs()
    for it in range(1, maxit + 1):
        a.Apply(gfu.vec, res)
        a.AssembleLinearization(gfu.vec)
        du = a.mat.Inverse(free, inverse="umfpack") * res
        gfu.vec.data -= du
        if Norm(du) <= tol * Norm(gfu.vec):
            return it
    raise RuntimeError(f"Newton did not converge in {maxit} iterations")


def solve(mesh, k, Res, w_in=None, f=None, maxit=30, log=print):
    """Newton for each Reynolds number in Res (continuation from Stokes). Returns gfu, nu."""
    fes = spaces(mesh, k)
    gfu = GridFunction(fes)
    w_in = 2 * (1 - y * y) if w_in is None else w_in
    nu = Parameter(2.0 / Res[0])
    gfu.components[0].Set(w_in, definedon=mesh.Boundaries("inlet"))
    stokes = form(fes, nu, f, convect=False)
    newton(stokes, gfu, maxit=3)
    a = form(fes, nu, f)
    for Re in Res:
        nu.Set(2.0 / Re)
        log(f"  Re = {Re:g}: Newton {newton(a, gfu, maxit)} iterations")
    return gfu, nu


def wall_shear(mesh, gfu, zmin=-5.0, zmax=30.0, nq=5):
    """(z, tau_w / tau_Poiseuille) at nq points of each wall face with z in [zmin, zmax], sorted in
    z; t, n the tangent and outward normal of the discrete (curved) wall, t = (n_r, -n_z)."""
    w, ur = gfu.components[0], gfu.components[1]
    G = CF((grad(w), grad(ur)), dims=(2, 2))
    D = BoundaryFromVolumeCF(G + G.trans)
    nv = specialcf.normal(2)
    tau = -CF((nv[1], -nv[0])) * (D * nv) / 4
    pts = []
    for el in mesh.Elements(BND):
        if el.mat != "wall":
            continue
        tr = mesh.GetTrafo(el)
        for s in (np.arange(nq) + 0.5) / nq:
            mip = tr(s)
            if zmin <= x(mip) <= zmax:
                pts.append((x(mip), tau(mip)))
    pts.sort()
    return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])


def axis_pressure(mesh, gfu, zs, Re):
    """p(z, 0) in Pa (Tu's units, p = 0 near the outlet by the traction-free condition)."""
    U = Re * NU_PHYS / (2 * R_PHYS)
    p = gfu.components[2]
    return np.array([p(mesh(z, 0.0)) for z in zs]) * RHO * U * U


def flux(mesh, gfu, z, rw, n=200):
    """int_0^{rw} w r dr at the section z, rw = r_wall(z) (midpoint rule on n cells)."""
    w = gfu.components[0]
    s = (np.arange(n) + 0.5) / n * rw
    return sum(w(mesh(z, si)) * si for si in s) * rw / n


def recirculation(zs, tau):
    """[z_sep, z_reatt] of the first tau < 0 run downstream of z = 0, or None."""
    neg = np.where((zs > 0) & (tau < 0))[0]
    if len(neg) == 0:
        return None
    i = neg[0]
    j = i
    while j + 1 < len(zs) and tau[j + 1] < 0:
        j += 1
    return zs[i], zs[j]


def run(Ds, Ls, Res, k, h, hnear, log=print):
    mesh = tube_mesh(Ds, Ls, h, hnear, order=k)
    log(f"Tu stenosis D_s = {Ds:g}, L_s = {Ls:g}, k = {k}, h = {h:g} (near {hnear:g}): "
        f"{mesh.ne} elements")
    rows = []
    for i, Re in enumerate(Res):                  # continuation: each Re starts from the previous
        if i == 0:
            gfu, nu = solve(mesh, k, [Re], log=log)
        else:
            nu.Set(2.0 / Re)
            a = form(gfu.space, nu)
            log(f"  Re = {Re:g}: Newton {newton(a, gfu)} iterations")
        zs, tau = wall_shear(mesh, gfu)
        ip = int(np.argmax(tau))
        rec = recirculation(zs, tau)
        pa = axis_pressure(mesh, gfu, [-5.0, 0.0, 5.0], Re)
        fl = [flux(mesh, gfu, z, wall(Ds, Ls)(z)) for z in (-10.0, 0.0, 20.0)]
        ref = TU_PEAK.get((round(Ds, 2), Re))
        rows.append(dict(Ds=Ds, Ls=Ls, Re=Re, k=k, h=h, hnear=hnear, peak=tau[ip], z_peak=zs[ip],
                         rec=rec, p=pa, flux=fl, ref=ref, z=zs, tau=tau.copy(),
                         vec=np.array(gfu.vec.FV())))
        log(f"  Re = {Re:g}: peak tau_w/tau_P {tau[ip]:.3f} at Z = {zs[ip]:.3f}"
            + (f" (Tu {ref})" if ref else "")
            + f"; recirculation {'none' if rec is None else f'Z in [{rec[0]:.2f}, {rec[1]:.2f}]'}"
            + f"; p(-5, 0, 5) = {pa[0]:.1f}, {pa[1]:.1f}, {pa[2]:.1f} Pa"
            + f"; flux at Z = -10, 0, 20: {fl[0]:.5f}, {fl[1]:.5f}, {fl[2]:.5f} (exact 0.5)")
    return mesh, gfu, rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--Ds", type=float, default=0.75)
    ap.add_argument("--Ls", type=float, default=2.5)
    ap.add_argument("--Ds-kind", choices=("area", "diameter"), default="area")
    ap.add_argument("--Ls-kind", choices=("full", "half"), default="full")
    ap.add_argument("--Re", type=float, nargs="+", default=[100, 200, 500])
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--h", type=float, default=0.25)
    ap.add_argument("--hnear", type=float, default=0.05)
    ap.add_argument("--out", help="a .mat file with the profiles and the solution vectors")
    a = ap.parse_args()
    SHAPE.update(Ds=a.Ds_kind, Ls=a.Ls_kind)
    mesh, gfu, rows = run(a.Ds, a.Ls, sorted(a.Re), a.k, a.h, a.hnear)
    if a.out:
        from scipy.io import savemat
        savemat(a.out, {f"Re{int(r['Re'])}": {key: (np.nan if val is None else val)
                                               for key, val in r.items()} for r in rows})
        print(f"wrote {a.out}")
