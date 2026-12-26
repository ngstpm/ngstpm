"""Steady axisymmetric (no swirl) Navier-Stokes in stress-velocity-rotation form, mixed HDG with
weakly symmetric stress, fitted mesh of the meridian half-plane (x, y) = (z, r): the method of
HDG/reports/axisymmetric-hdg-tpm-note.pdf (Section 4), i.e. stokes_stress.py / oseen_stress.py
with every integral weighted by r and one more local unknown, the hoop stress s = sigma_thth.

    A_m(sigma, s) - grad u + S(gamma) = 0,   A_h(sigma, s) - u_r/r = 0,   sigma = sigma^t,
    (u . grad) u - (1/r) div(r sigma) + (s/r) e_r = f,

A_m, A_h the meridian and hoop parts of dev(sigma^3D)/(2 mu), tr sigma^3D = tr sigma + s,
p = -(tr sigma + s)/3. Rows ((., .)_r, <., .>_r weighted by r; (., .)_K unweighted):

    (A_m, tau)_r + (A_h, t)_r - (grad u, tau)_r + <u - uhat, tau n>_r - (u_r, t)_K
        + (S(gamma), tau)_r + (xi, tr tau + t)_r = 0
    (sigma, S(eta))_r = 0
    (sigma, grad v)_r + (s, v_r)_K - (u x q, grad v) - <sigma_hat n, v>_r = (f, v)_r
    (tr sigma + s - rho, chi)_r = 0,   <uhat . n, psi>_r,dK = 0
    <sigma_hat n, mu>_r = 0 (interior),   <sigma n - S (u - uhat), mu>_r = <gN, mu>_r (outlet),
    sigma_hat n = sigma n - S (u - uhat) - (beta . n) uhat,  r beta = q,

with q = r beta given (Oseen) or the post-processed q** of r u_h (Picard, below). Spaces as
in stokes_stress.py (sigma: P_k + PEERS enrichment, elasticity.py) plus s in P_k(K) (local).
Faces on the axis (r = 0): every face integral vanishes, so uhat there enters no row; its dofs
are marked Dirichlet (value 0, no effect). u_r = 0 and d_r w = 0 on the axis are not imposed.

Picard (navier_stokes_stress.py with the axisymmetric divergence-free condition div(r beta) = 0,
note Section 4.1): q** in BDM_{k+1}, on each K

    <(q** - r uhat) . n, m>_F = 0    m in P_{k+1}(F),        (q** - r u_h, grad w)_K = 0   w in P_k / R,
    (curl q** - (r (L_21 - L_12) - u_h,1), b)_K = 0          b in b_K P_{k-1},

L = P_k(A_m + S(gamma)); div q** = 0 exactly because (u_h, grad w)_r = <uhat . n, w>_r for
w in P_k (row of tau tested with (w I, w)). q** is used as it is (r beta, never divided by r).
S = mu + max |beta . n|/2 with beta = u_h of the previous iterate (oseen_stress.stabilization);
the first step is Stokes (q = 0, S = mu).

Tu's stenosis: the geometry, data and outputs of axisymmetric_ns.py (nu = mu = 2/Re); wall
shear tau_w / tau_P = -t . sigma_h n / (4 mu).

Observed (D_s = 0.75, k = 2, h = 0.5, Picard 24 / 29 / 68 at Re = 100 / 200 / 500): peak
tau_w/tau_P 22.14 / 28.23 / - (hnear 0.1, local), 22.66 / 30.05 / 43.88 (hnear 0.05, COSMOS
4414273), 23.02 / 30.62 / 45.91 (hnear 0.025, COSMOS 4414274); converged Taylor-Hood
(axisymmetric_ns.py) 22.99 / 30.56 / 45.98, i.e. within 0.2 %, on the same polyline wall
(tube_mesh). Reattachment Z = 5.49 / 9.99 / 23.03 at hnear 0.025. The exact-cosine reference
(tu_mesh.py) is 22.69 / 30.19 / 45.4: HDG at hnear 0.025 is 1.5 % above it.
"""
import numpy as np
from ngsolve import *

import axisymmetric_ns as th
from elasticity import free_dofs, skew, solve_linear_system, spaces as el_spaces, stress
from ngstpm import SideEval, boundary_ds, transfer_paths
from oseen_stress import stabilization

R = y                                   # the weight


def spaces(mesh, order, dirichlet):
    """(sigma_P, p, -, u, gamma, uhat, xi, rho, s): elasticity.spaces(split=True) and the hoop
    stress s in P_k (local)."""
    fes, top = el_spaces(mesh, order, dirichlet, split=True)
    return fes * L2(mesh, order=order), top


def compliance3(sigma, s, mu):
    """(A_m, A_h): the meridian and hoop parts of dev(sigma^3D)/(2 mu)."""
    m = (Trace(sigma) + s) / 3
    return (sigma - m * Id(2)) / (2 * mu), (s - m) / (2 * mu)


def rows(lhs, rhs, trial, test, mu, f, tau):
    """The weighted local rows and the mass rows; returns sigma_hat n without convection."""
    n = specialcf.normal(2)
    dV = dx(bonus_intorder=2)
    dS = dx(element_boundary=True, bonus_intorder=2)
    (sP, p, _, u, gam, uhat, xi, rho, s), (tP, q, _, v, eta, muh, chi, psi, t) = trial, test
    sigma, tau_ = stress(sP, p), stress(tP, q)
    Am, Ah = compliance3(sigma, s, mu)
    sigmahat_n = sigma * n - tau * mu * (u - uhat)
    lhs += (InnerProduct(Am, tau_) + Ah * t - InnerProduct(grad(u), tau_) + InnerProduct(skew(gam), tau_)
            + xi * (Trace(tau_) + t)) * R * dV - u[1] * t * dV + (u - uhat) * (tau_ * n) * R * dS
    lhs += InnerProduct(sigma, skew(eta)) * R * dV
    lhs += InnerProduct(sigma, grad(v)) * R * dV + s * v[1] * dV - sigmahat_n * v * R * dS
    rhs += f * v * R * dV
    lhs += (Trace(sigma) + s - rho) * chi * R * dV + (uhat * n) * psi * R * dS
    return sigmahat_n


def convection(lhs, trial, test, q, skip, D=None):
    """-(u x q, grad v) + <(q . n) uhat, v - keep mu>_dK, q = r beta (oseen_stress.convection
    with the weight carried by q); keep = 0 on the faces where skip = 1 (do-nothing); on the
    elements of D (default: all)."""
    n = specialcf.normal(2)
    u, uhat, v, muh = trial[3], trial[5], test[3], test[5]
    lhs += -InnerProduct(OuterProduct(u, q), grad(v)) * dx(bonus_intorder=2, definedonelements=D)
    lhs += (q * n) * uhat * (v - (1 - skip) * muh) * dx(element_boundary=True, bonus_intorder=2,
                                                       definedonelements=D)


def oseen(mesh, order, mu, f, g, gN, q=None, S=None, dirichlet="inlet|wall", factor=None, path=None, gw=None, on="wall"):
    """One solve: Stokes if q is None. g on the faces of dirichlet, gN (vector CF) on "outlet"
    (zero if None), the axis faces inert. S: the stabilisation constant (default mu).
    path: a TransferPath from the faces of the boundary `on` (interpolating TPM, note Section
    4.4): they leave dirichlet and their trace row is the transferred condition, weighted by r,
        < uhat + int_x^xbar (A_m(sigma, s) + S(gamma)) e dl, mu >_r = < gw(xbar), mu >_r,
    gw(X, Y): the wall velocity (a callable; None: zero).
    Returns gfu (the components of spaces) and the component GridFunctions."""
    S = mu if S is None else S
    if path is not None:
        dirichlet = "|".join(b for b in dirichlet.split("|") if b != on)
    fes, top = spaces(mesh, order, dirichlet + "|axis")
    trial, test = fes.TnT()
    lhs = BilinearForm(fes, condense=True)
    rhs = LinearForm(fes)
    sigmahat_n = rows(lhs, rhs, trial, test, mu, f, S / mu)
    skip = GridFunction(FacetFESpace(mesh, order=0))
    skip.Set(1, definedon=mesh.Boundaries(".*"))
    if q is not None:
        convection(lhs, trial, test, q, skip)
    flux = 1
    if path is not None:                             # no flux row on `on`: the transfer row instead
        wall = GridFunction(FacetFESpace(mesh, order=0))
        wall.Set(1, definedon=mesh.Boundaries(on))
        flux = 1 - wall
        sigma, s, gam = stress(trial[0], trial[1]), trial[8], trial[4]
        dB = boundary_ds(mesh, facets=mesh.Boundaries(on), bonus_intorder=max(6, 2 * order))
        lhs += trial[5].Transfer(path, gradient=compliance3(sigma, s, mu)[0] + skew(gam)) * test[5] * R * dB
        if gw is not None:
            rhs += gw(*path.target) * test[5] * R * dB
    lhs += flux * sigmahat_n * test[5] * R * dx(element_boundary=True, bonus_intorder=2)
    if gN is not None:
        rhs += gN * test[5] * R * ds("outlet", skeleton=True, bonus_intorder=2)
    gfu = GridFunction(fes)
    gfu.components[5].Set(g, BND, definedon=mesh.Boundaries(dirichlet))
    solve_linear_system(lhs, rhs, gfu, free_dofs(fes, top, True), factor)
    return gfu


def fields(gfu):
    """sigma_h (meridian), s_h, u_h, gamma_h, uhat_h, p_h."""
    sP, p, _, u, gam, uhat, _, _, s = gfu.components
    sigma = stress(sP, p)
    return sigma, s, u, gam, uhat, -(Trace(sigma) + s) / 3


def postprocess_q(mesh, order, mu, gfu):
    """q** in HDiv(k+1) with div q** = 0, from r u_h, r uhat_h (rows of the module docstring)."""
    k = order
    sigma, s, u_h, gam, uhat_h, _ = fields(gfu)
    n = specialcf.normal(2)
    dV, dS = dx(bonus_intorder=2), dx(element_boundary=True, bonus_intorder=2)
    L = GridFunction(MatrixValued(L2(mesh, order=k), dim=2))
    L.Set(compliance3(sigma, s, mu)[0] + skew(gam))
    Z = H1(mesh, order=k + 2)
    fes = (VectorL2(mesh, order=k + 1) * Discontinuous(FacetFESpace(mesh, order=k + 1))
           * L2(mesh, order=k) * Z)
    (us, la, lw, lz), (vs, ma, mw, mz) = fes.TnT()

    def B(u, a, w, z):
        J = grad(u)
        return (u * n) * a * dS + u * grad(w) * dV + (J[1, 0] - J[0, 1]) * z * dV
    lhs = BilinearForm(B(us, ma, mw, mz) + B(vs, la, lw, lz))
    rhs = LinearForm((R * uhat_h * n) * ma * dS + R * u_h * grad(mw) * dV
                     + (R * (L[1, 0] - L[0, 1]) - u_h[0]) * mz * dV)
    free = fes.FreeDofs()
    W, Zr = fes.Range(2), fes.Range(3)
    for el in mesh.Elements(VOL):                    # w in P_k / R
        free.Clear(W.start + fes.components[2].GetDofNrs(el)[0])
    for i in range(Z.ndof):                          # b in b_K P_{k-1}
        if Z.CouplingType(i) != COUPLING_TYPE.LOCAL_DOF:
            free.Clear(Zr.start + i)
    lhs.Assemble()
    rhs.Assemble()
    sol = GridFunction(fes)
    sol.vec.data = lhs.mat.Inverse(free, inverse="umfpack") * rhs.vec
    q = GridFunction(HDiv(mesh, order=k + 1))
    q.Set(sol.components[0], dual=True)
    q.l2 = sol.components[0]
    return q


def picard(mesh, order, mu, f, g, gN=None, tol=1e-8, maxit=50, log=print, gfu=None, path=None, gw=None,
           on="wall"):
    """Picard from Stokes (or from gfu): steps until |u^n - u^(n-1)|_r / |u^(n-1)|_r < tol.
    path, gw: as in oseen (interpolating TPM). Returns gfu, the number of solves and the last q**."""
    q, S = None, None
    if gfu is not None:
        q = postprocess_q(mesh, order, mu, gfu)
        S = stabilization(mesh, fields(gfu)[2], mu, order)
    prev = None if gfu is None else fields(gfu)[2]
    for it in range(1, maxit + 1):
        gfu = oseen(mesh, order, mu, f, g, gN, q, S, path=path, gw=gw, on=on)
        u = fields(gfu)[2]
        inc = None
        if prev is not None:
            inc = sqrt(Integrate((u - prev) ** 2 * R, mesh) / Integrate(prev ** 2 * R, mesh))
        log(it, inc, S)
        if inc is not None and inc < tol:
            return gfu, it, q
        prev = GridFunction(u.space)
        prev.vec.data = u.vec
        q = postprocess_q(mesh, order, mu, gfu)
        S = stabilization(mesh, u, mu, order)
    raise RuntimeError(f"Picard did not converge in {maxit} steps (increment {inc:.2e})")


def wall_shear(mesh, gfu, mu, zmin=-5.0, zmax=30.0, nq=5, wall=None):
    """(z, tau_w / tau_P) at nq points of each wall face, sorted (axisymmetric_ns.wall_shear with
    sigma_h: -t . sigma_h n / (4 mu)). wall = (r_wall, dr_wall) (floats, interpolating TPM): read
    at the end xbar = (z, r_wall(z)) of the vertical path from the point of the face, sigma_h
    extrapolated from the element of the face, t and n those of Sigma at xbar."""
    if wall is None:
        sigma = BoundaryFromVolumeCF(fields(gfu)[0])
        nv = specialcf.normal(2)
        tau = -CF((nv[1], -nv[0])) * (sigma * nv) / (4 * mu)
    else:
        tz, tr_ = Parameter(0.0), Parameter(0.0)
        D = BitArray(mesh.ne)
        D.Set()
        sigma = SideEval(fields(gfu)[0], CF((tz, tr_)), mesh, D)
        r, dr = wall
    pts = []
    for el in mesh.Elements(BND):
        if el.mat not in ("wall", "sigma"):
            continue
        tr = mesh.GetTrafo(el)
        if wall is not None:
            K = mesh[mesh[el.edges[0]].elements[0]]
            c = np.mean([mesh[v].point for v in K.vertices], axis=0)
        for t in (np.arange(nq) + 0.5) / nq:
            mip = tr(t)
            z = x(mip)
            if not zmin <= z <= zmax:
                continue
            if wall is None:
                pts.append((z, tau(mip)))
                continue
            q = np.array((z, y(mip)))
            mp = mesh(*(q + 1e-3 * (c - q)))
            assert mp.nr == K.nr, "the sample point left its element"
            tz.Set(z)
            tr_.Set(r(z))
            S = np.array(sigma(mp)).reshape(2, 2)
            nrm = np.hypot(1, dr(z))
            n_, t_ = np.array((-dr(z), 1)) / nrm, np.array((1, dr(z))) / nrm
            pts.append((z, -t_ @ S @ n_ / (4 * mu)))
    pts.sort()
    return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])


def interpolating_mesh(Ds, Ls, h=0.25, hnear=0.05, zone=(-4.0, 25.0)):
    """th.tube_mesh with the curved wall replaced by the polygon through points of it, about
    hnear apart, with vertices at the ends z = +-L/2 of the stenosis (where r_wall is only C^1);
    straight elements (gap O(h^2)). The faces with |z| <= L/2 are "sigma", the straight rest
    "wall" (there Gamma_h = Sigma, so the transfer is the Dirichlet condition: its rows only made
    UMFPACK's factorization 250 times slower, 26 s against 0.1 s at hnear 0.1).
    Returns the mesh, the level set and (r_wall, dr_wall)."""
    from netgen.geom2d import SplineGeometry
    r = th.wall(Ds, Ls)
    L = Ls if th.SHAPE["Ls"] == "full" else 2 * Ls
    a, b = zone
    geo = SplineGeometry()
    pts = [geo.AppendPoint(*q) for q in ((th.Z_IN, 0), (a, 0), (b, 0), (th.Z_OUT, 0),
                                         (th.Z_OUT, 1), (b, 1), (a, 1), (th.Z_IN, 1))]
    for i, j, bc, left in ((0, 1, "axis", 1), (1, 2, "axis", 2), (2, 3, "axis", 3), (3, 4, "outlet", 3),
                           (4, 5, "wall", 3), (6, 7, "wall", 1), (7, 0, "inlet", 1)):
        geo.Append(["line", pts[i], pts[j]], leftdomain=left, rightdomain=0, bc=bc)
    geo.Append(["line", pts[1], pts[6]], leftdomain=1, rightdomain=2, bc="cut")
    geo.Append(["line", pts[2], pts[5]], leftdomain=2, rightdomain=3, bc="cut")
    zs = np.concatenate([np.linspace(b, L / 2, max(1, round((b - L / 2) / hnear)) + 1),
                         np.linspace(L / 2, -L / 2, max(1, round(L / hnear)) + 1)[1:],
                         np.linspace(-L / 2, a, max(1, round((-L / 2 - a) / hnear)) + 1)[1:]])
    wp = [pts[5]] + [geo.AppendPoint(z, r(z)) for z in zs[1:-1]] + [pts[6]]
    for i in range(len(wp) - 1):                # from z = b back to z = a (counterclockwise around 2)
        z0, z1 = geo.PointData()[0][wp[i]], geo.PointData()[0][wp[i + 1]]
        bc = "sigma" if max(abs(z0), abs(z1)) <= L / 2 + 1e-12 else "wall"
        geo.Append(["line", wp[i], wp[i + 1]], leftdomain=2, rightdomain=0, bc=bc, maxh=hnear)
    geo.SetDomainMaxH(2, hnear)
    mesh = Mesh(geo.GenerateMesh(maxh=h))
    delta = 1 - r(0)

    def phi(Z, Y):                              # Y - r_wall(Z), as a CF (IfPos, the float wall cannot)
        return Y - IfPos(L / 2 - Z, IfPos(L / 2 + Z, 1 - delta / 2 * (1 + cos(2 * pi * Z / L)), 1), 1)

    def dr(z):
        return delta / 2 * 2 * np.pi / L * np.sin(2 * np.pi * z / L) if abs(z) <= L / 2 else 0.0
    return mesh, phi, (r, dr)


def tu(Ds, Ls, Res, k, h, hnear, log=print, interpolating=False):
    """Tu's stenosis (axisymmetric_ns.run with this solver); Picard continued along Res.
    interpolating: the mesh of interpolating_mesh and the wall condition transferred along
    vertical paths (wall shear at their ends)."""
    path = wall = None
    if interpolating:
        mesh, phi, wall = interpolating_mesh(Ds, Ls, h, hnear)
        path = transfer_paths(mesh, phi, kind="vertical", order=k + 4, facets=mesh.Boundaries("sigma"))
    else:
        mesh = th.tube_mesh(Ds, Ls, h, hnear, order=k)
    log(f"Tu stenosis HDG{' interpolating TPM' if interpolating else ''} D_s = {Ds:g}, L_s = {Ls:g}, k = {k}, "
        f"h = {h:g} (near {hnear:g}): {mesh.ne} elements")
    g = CF((IfPos(x - th.Z_IN - 1e-9, 0, 2 * (1 - y * y)), 0))      # Tu's (6) on the inlet, 0 on the wall
    gfu, rows_ = None, []
    for Re in Res:
        mu = 2.0 / Re
        gfu, its, _ = picard(mesh, k, mu, CF((0, 0)), g, None, gfu=gfu, maxit=150, log=lambda *a: None,
                             path=path, on="sigma")
        zs, tau = wall_shear(mesh, gfu, mu, wall=wall)
        ip = int(np.argmax(tau))
        rec = th.recirculation(zs, tau)
        ref = th.TU_PEAK.get((round(Ds, 2), Re))
        rows_.append(dict(Re=Re, peak=tau[ip], z_peak=zs[ip], rec=rec, its=its))
        log(f"  Re = {Re:g}: Picard {its}; peak tau_w/tau_P {tau[ip]:.3f} at Z = {zs[ip]:.3f}"
            + (f" (Tu {ref})" if ref else "")
            + f"; recirculation {'none' if rec is None else f'Z in [{rec[0]:.2f}, {rec[1]:.2f}]'}")
    return mesh, gfu, rows_


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--Ds", type=float, default=0.75)
    ap.add_argument("--Ls", type=float, default=2.5)
    ap.add_argument("--Re", type=float, nargs="+", default=[100, 200, 500])
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--h", type=float, default=0.25)
    ap.add_argument("--hnear", type=float, default=0.05)
    ap.add_argument("--interpolating", action="store_true", help="interpolating mesh, wall condition transferred")
    a = ap.parse_args()
    tu(a.Ds, a.Ls, sorted(a.Re), a.k, a.h, a.hnear, interpolating=a.interpolating)
