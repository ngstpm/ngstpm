"""Axisymmetric fluid-structure interface problem, one frozen step (fixed interface, steady, no
inertia), HDG with transfer paths: fsi_interface.py in the meridian half-plane (x, y) = (z, r),
Stokes in stress form (axisymmetric_stress.py) in the fluid, linear elasticity
(axisymmetric_elasticity.py) in the solid, every integral weighted by r,

    A_m,F - grad u_F + S(gamma_F) = 0,  A_h,F - u_r/r = 0,  -(1/r) div(r sigma_F) + (s_F/r) e_r = f_F
    A_m,S - grad eta + S(gamma_S) = 0,  A_h,S - eta_r/r = 0,
        beta eta - (1/r) div(r sigma_S) + (s_S/r) e_r = f_S,
    u_F - alpha_S eta = g,   sigma_F n_F + sigma_S n_S = g_nu        on Sigma = {phi = 0},

Omega_F = {phi < 0} (0 < r < r_w(z), side 1), Omega_S = {phi > 0} (r_w(z) < r < R_OUT, side 2),
phi = r - r_w(z); n_F = -n_S (the meridian normals: the hoop stresses carry no traction on
Sigma). A_F the deviatoric compliance (lam = inf), A_S that of (lam_S, mu_S); tau_F = tau mu_F,
tau_S = tau mu_S. alpha_S = 1/dt (dt = 1e-3: alpha_S = 1000, as fsi_interface.py) and beta = 0
here; the history data of a time step (fsi_transient.py) enter through g, g_nu and f_S.
Boundaries: fluid inlet z = -1/2 Dirichlet, outlet z = 1/2 traction, axis inert; solid ends
z = +-1/2 Dirichlet, outer wall r = R_OUT traction (the pressure level is fixed by the outlet).

Families:
  fitted         one mesh, fluid and solid subdomains meeting on the curve Sigma (an OCC spline
                 through 201 points of it, the elements curved to order k; the faces of Sigma
                 match), maxh h_F in the fluid and h_S in the solid; the transmission rows on
                 the faces of Sigma, without paths:
      Sigma seen from the fluid (equation of uhat_F), traction:
          <[sigma_F n_F - tau_F (u_F - uhat_F)] + [sigma_S n_S - tau_S (eta - etahat)], mu_F>_r
              = <g_nu, mu_F>_r   (the solid term from the solid element of the face);
      Sigma seen from the solid (equation of etahat), kinematic:
          <uhat_F - alpha_S etahat, mu_S>_r = <g, mu_S>_r;
  interpolating  two independent meshes (fluid h_F, solid h_S), each bounded on Sigma's side by
                 the polygon "sigma" through points of Sigma (about h apart; straight elements, gap
                 O(h^2), the two polygons do not share interior vertices), and vertical transfer
                 paths: Sigma is the graph r = r_w(z), so a point and its partner x' on the other
                 polygon have the same z (pair is trivial, the paths never cross, the ends z = +-1/2
                 are common vertices), whereas quasi-normal paths of the two sides would need
                 pair's absorption near the ends. Rows of fsi_interface.py at the ends xbar,
                 side 1 = fluid (pair(p_F, p_S)), nubar = p_F.target_normal = n_F = -n_S:
      Gamma_h^F (equation of uhat_F), traction, P_k parts of the stresses:
          <[sP_F(xbar) nubar - tau_F (u_F - uhat_F)] - [sP_S(xbar) nubar + tau_S (eta - etahat)(x')],
              mu_F>_r = <g_nu(xbar), mu_F>_r;
      Gamma_h^S (equation of etahat), kinematic, transferred along both paths:
          <uhat_F.Transfer(p_F, A_m,F + S(gamma_F)) - alpha_S etahat.Transfer(p_S, A_m,S + S(gamma_S)),
              mu_S>_r = <g(xbar), mu_S>_r
      (A_m with the whole stresses and the hoop stress, extrapolated along the path);
      transfer=False ignores the paths in the rows (values at x, x'; data still at xbar).
The weight r is that of the integration point of the face.

Manufactured solution: u_F the psi-velocity of tests/test_axisymmetric_ns.py, p_F = r^2 cos(pi z),
eta = axisymmetric_elasticity.DISPLACEMENT, mu_F = 1, E_S = 1, nu_S = 0.3; r_w(z) = 1 - DELTA/2
(1 + cos(2 pi z)) on z in (-1/2, 1/2) (one period of the cosine stenosis of axisymmetric_ns.wall,
throat 1 - DELTA at z = 0), R_OUT = 1.2.

Observed (h_F = 0.2, 0.1, 0.05, 0.025, h_S = 0.7 h_F; EOCs 0.05 -> 0.025, all nine columns): fitted
k = 1: 1.94 - 1.99, k = 2: 2.97 - 3.23 (OCC wall; with the former AddCurve wall 2.00 - 2.11 and
3.07 - 3.24); interpolating k = 1: 1.81 - 2.03, k = 2: 2.99 - 3.12; without the transfer k = 2 drops to 1.96 - 1.99 (fluid, eta) and 1.52 - 1.55 (solid stresses), k = 1 keeps
1.90 - 2.00 (gap O(h^2)) with errors 1.2 - 1.5 times larger. Peak 1.3 GB. Tables:
tests/test_axisymmetric_fsi.py, HDG/reports/axisym-fsi/step12_report.md.
"""
import math
from math import log2

import numpy as np
from netgen.geom2d import SplineGeometry
from ngsolve import *

import axisymmetric_elasticity as ae
from axisymmetric_elasticity import INF, R, compliance, rows, spaces
from elasticity import lame, skew, solve_linear_system, stress
from ngstpm import boundary_ds, pair, transfer_paths

ALPHA = 1e3                                                           # alpha_S = 1/dt, dt = 1e-3
DELTA, R_OUT = 0.2, 1.2
MU_F, E_S, NU_S = 1.0, 1.0, 0.3


def rw(z):
    """r_w(z), for floats and CFs."""
    return 1 - DELTA / 2 * (1 + cos(2 * pi * z))


def phi(Z, Y):
    return Y - rw(Z)


def fitted_mesh(hF, hS, order, npts=201):
    """One mesh: "fluid" below Sigma, "solid" above; boundaries axis, inlet, outlet, sigma (interior),
    ends, outer; curved to order. Sigma is the OCC spline interpolating npts points of r_w (the fluid
    area 1 - DELTA/2 to 5e-11). Not SplineGeometry.AddCurve: GenerateMesh with it crashed (segfault in
    netgen::LocalH::SetH) in about half of the processes that built several of these meshes."""
    from netgen.occ import Face, Glue, OCCGeometry, Pnt, Segment, SplineInterpolation, Wire
    zs = np.linspace(-0.5, 0.5, npts)
    sig = SplineInterpolation([Pnt(z, 1 - DELTA / 2 * (1 + math.cos(2 * math.pi * z)), 0) for z in zs])
    A, B, C, D, E, F = (Pnt(*q, 0) for q in ((-0.5, 0), (0.5, 0), (0.5, 1), (0.5, R_OUT), (-0.5, R_OUT), (-0.5, 1)))
    fluid = Face(Wire([Segment(A, B), Segment(B, C), sig.Reversed(), Segment(F, A)]))
    solid = Face(Wire([sig, Segment(C, D), Segment(D, E), Segment(E, F)]))
    fluid.faces.name, solid.faces.name = "fluid", "solid"
    fluid.faces.maxh, solid.faces.maxh = hF, hS
    shape = Glue([fluid, solid])
    for e in shape.edges:                                             # names by position
        c = e.center
        if abs(c.y) < 1e-9:
            e.name = "axis"
        elif abs(c.y - R_OUT) < 1e-9:
            e.name = "outer"
        elif abs(abs(c.x) - 0.5) < 1e-9:
            e.name = "ends" if c.y > 1 else ("outlet" if c.x > 0 else "inlet")
        else:
            e.name = "sigma"
    mesh = Mesh(OCCGeometry(shape, dim=2).GenerateMesh(maxh=max(hF, hS)))
    mesh.Curve(order)
    return mesh


def polygon(h):
    """z of the points of the polygon of Sigma: about h apart, ends +-1/2."""
    return np.linspace(-0.5, 0.5, max(2, round(1 / h)) + 1)


def interpolating_meshes(hF, hS):
    """The fluid mesh (axis, outlet, sigma, inlet) and the solid mesh (sigma, ends, outer), each
    with its own polygon of Sigma (polygon(h_F), polygon(h_S))."""
    geo = SplineGeometry()
    zs = polygon(hF)[::-1]                                            # z = 1/2 back to -1/2
    p = [geo.AppendPoint(-0.5, 0), geo.AppendPoint(0.5, 0)] + [geo.AppendPoint(z, rw(z)) for z in zs]
    geo.Append(["line", p[0], p[1]], bc="axis")
    geo.Append(["line", p[1], p[2]], bc="outlet")
    for i in range(2, len(p) - 1):
        geo.Append(["line", p[i], p[i + 1]], bc="sigma")
    geo.Append(["line", p[-1], p[0]], bc="inlet")
    fluid = Mesh(geo.GenerateMesh(maxh=hF))
    geo = SplineGeometry()
    zs = polygon(hS)
    p = [geo.AppendPoint(z, rw(z)) for z in zs] + [geo.AppendPoint(0.5, R_OUT), geo.AppendPoint(-0.5, R_OUT)]
    m = len(zs)
    for i in range(m - 1):
        geo.Append(["line", p[i], p[i + 1]], bc="sigma")
    geo.Append(["line", p[m - 1], p[m]], bc="ends")
    geo.Append(["line", p[m], p[m + 1]], bc="outer")
    geo.Append(["line", p[m + 1], p[0]], bc="ends")
    return fluid, Mesh(geo.GenerateMesh(maxh=hS))


def at(cf):
    """cf (a CF of x, y) as a callable of the coordinates, for the data at xbar."""
    return lambda X, Y: cf.Replace({x: X, y: Y})


def _free(fes, tops, offsets, ranges, free):
    """Clear the unused enrichment dofs of each side (elasticity.free_dofs, flat numbering)."""
    for top, off, rng in zip(tops, offsets, ranges):
        for i, d in enumerate(rng):
            if not top[i]:
                free.Clear(off + d)
    return free


def assemble(meshes, order, lamS, muS, fF, fS, g, gS, gNF, gNS, alpha=ALPHA, beta=0.0, tau=1.0, muF=MU_F,
             transfer=True, dirF="inlet", neuF="outlet", dirS="ends", neuS="outer", fixF=None, tauF=None,
             levelset=None, kinematic="fluid"):
    """The forms of the module docstring. meshes: (mesh,) (fitted, materials "fluid", "solid") or
    (mesh_F, mesh_S) (interpolating). g(X, Y): kinematic data at xbar; gS(X, Y): the stress jump
    sigma_S - sigma_F at xbar (2x2, meridian; None: g_nu = 0), g_nu = gS(xbar) n_S; dirF, dirS:
    the Dirichlet boundaries of uhat_F, etahat (the fluid axis is added, inert); gNF, gNS: the
    tractions (None: 0) on neuF, neuS; fixF {boundary: c}: component c of uhat_F prescribed there
    (its flux row is not free; component_bc.py), e.g. u_r on an inlet loaded by a normal traction.
    tauF: the fluid's tau (tau_F = tauF mu_F; None: tau; a Parameter for the Oseen steps of
    axisymmetric_fsi_transient.py, S = tauF mu_F); levelset(Z, Y): Sigma of the paths (None: phi).
    kinematic (interpolating only): the faces that test the kinematic row. "fluid" (default since
    2026-12-17, the placement of the CMAME paper, (TC)): the kinematic row is the equation of uhat_F
    on Gamma_h^F and the traction row,
    sigma_S n_S - tau_S (eta - etahat) - sP_F(xbar) nubar_S - tau_F (u_F - uhat_F)(x') = g_nu at
    xbar = p_S.target, nubar_S = n_S, the equation of etahat on Gamma_h^S; "solid": the rows of the
    module docstring (traction on Gamma_h^F, kinematic on Gamma_h^S; MATLAB swap_transmission =
    false), the rows before 2026-12-17. With the kinematic row on the solid faces the steady march
    drifts on curved Sigma (the solid stabilisation at x' cancels the extrapolated solid stress for
    modes the solid sees as large tractions); see HDG/reports/axisym-fsi/step4_report.md,
    "Diagnosis of the drift".
    Returns a SimpleNamespace: fes, lhs (condensed), rhs, trial, test, DF, DS, mF, mS, I (the
    Interface; None: fitted), sizes (the fluid and solid dof blocks, fluid first), free, gfu, and
    kin = (the solid term T(etahat) mu_S r of the kinematic row, its measure): with alpha_S it is
    the history operator K_2 of fsi_transient.py."""
    from types import SimpleNamespace
    from component_bc import component_dofs
    n = specialcf.normal(2)
    bonus = max(6, 2 * order)
    tauF = tau if tauF is None else tauF
    levelset = phi if levelset is None else levelset
    dirF = "|".join(b for b in (dirF, "axis") if b)
    if len(meshes) == 1:
        mesh = mF = mS = meshes[0]
        DF = BitArray([el.mat == "fluid" for el in mesh.Elements(VOL)])
        DS = ~DF
        (fesF, topF), (fesS, topS) = spaces(mesh, order, dirF, DF), spaces(mesh, order, dirS, DS)
        fes = fesF * fesS
        lhs, rhs = BilinearForm(fes, condense=True), LinearForm(fes)
    else:
        mF, mS = meshes
        DF = DS = None
        pF, pS = (transfer_paths(m, levelset, kind="vertical", order=order + 4, facets=m.Boundaries("sigma"))
                  for m in meshes)
        I = pair(pF, pS)                                              # side 1: fluid, side 2: solid
        dF, dS = (I.ds(side=i, bonus_intorder=bonus) for i in (1, 2))
        (fesF, topF), (fesS, topS) = spaces(mF, order, dirF), spaces(mS, order, dirS)
        fes = I.Space(fesF, fesS)
        lhs, rhs = I.BilinearForm(fes, condense=True), I.LinearForm(fes)
    trial, test = fes.TnT()
    F, S = (trial[:9], test[:9]), (trial[9:], test[9:])
    for (tr, te), lam, mu, f, D, b, m, neu, gN, ta in ((F, INF, muF, fF, DF, 0.0, mF, neuF, gNF, tauF),
                                                     (S, lamS, muS, fS, DS, beta, mS, neuS, gNS, tau)):
        sigmahat_n = rows(lhs, rhs, tr, te, lam, mu, f, ta, b, D)
        onsigma = GridFunction(FacetFESpace(m, order=0))
        onsigma.Set(1, definedon=m.Boundaries("sigma"))
        lhs += (1 - onsigma) * sigmahat_n * te[5] * R * dx(element_boundary=True, definedonelements=D,
                                                            bonus_intorder=2)
        if gN is not None:
            rhs += gN * te[5] * R * ds(neu, skeleton=True, bonus_intorder=2)
    (sPF, wF, _, u, gamF, uhat, _, _, sF), (sPS, wS, _, eta_, gamS, etahat, _, _, sS) = F[0], S[0]
    muhF, muhS = F[1][5], S[1][5]

    if len(meshes) == 1:                                              # fitted: the faces of Sigma
        bF, bS = (boundary_ds(mesh, D, bonus_intorder=bonus) for D in (DF, DS))
        lhs += (stress(sPF, wF) * n - tauF * muF * (u - uhat)) * muhF * R * bF
        lhs += (stress(sPS, wS) * n - tau * muS * (eta_ - etahat)) * muhF * R * bS
        if gS is not None:                                            # g_nu = (sigma_S - sigma_F) n_S, n_S = -n_F
            rhs += -gS(x, y) * n * muhF * R * bF
        ubF, ubS, dK, xbar = uhat, etahat, bS, (x, y)
    elif kinematic == "fluid":
        # Gamma_h^S, traction: sigma_S n_S + sigma_F n_F = g_nu at xbar_S, nuS = n_S = -n_F
        # (target_normal is the normal of Sigma from {phi < 0} (fluid) to {phi > 0}, i.e. n_F)
        xbS, nuS = pS.target, -pS.target_normal
        evS = (lambda q: q.Extrapolate(xbS)) if transfer else (lambda q: q.Extrapolate())
        tS = evS(sPS) * nuS - tau * muS * (eta_ - etahat)
        tF = -evS(sPF) * nuS - tauF * muF * (u.Extrapolate() - uhat.Extrapolate())
        lhs += (tS + tF) * muhS * R * dS
        if gS is not None:
            rhs += gS(*xbS) * nuS * muhS * R * dS
        # Gamma_h^F, kinematic: u_F - alpha_S eta = g at xbar_F
        if transfer:
            ubF = uhat.Transfer(pF, gradient=compliance(stress(sPF, wF), sF, INF, muF)[0] + skew(gamF))
            ubS = etahat.Transfer(pS, gradient=compliance(stress(sPS, wS), sS, lamS, muS)[0] + skew(gamS))
        else:
            ubF, ubS = uhat.Extrapolate(), etahat.Extrapolate()
        lhs += (ubF - alpha * ubS) * muhF * R * dF
        rhs += g(*pF.target) * muhF * R * dF
        kin = (ubS * muhF * R, dF)
    elif kinematic == "solid":
        # Gamma_h^F, traction: sigma_F n_F + sigma_S n_S = g_nu at xbar, nubar = n_F = -n_S
        xbar, nubar = pF.target, pF.target_normal
        ev = (lambda q: q.Extrapolate(xbar)) if transfer else (lambda q: q.Extrapolate())
        tF = ev(sPF) * nubar - tauF * muF * (u - uhat)
        tS = -ev(sPS) * nubar - tau * muS * (eta_.Extrapolate() - etahat.Extrapolate())
        lhs += (tF + tS) * muhF * R * dF
        if gS is not None:
            rhs += -gS(*xbar) * nubar * muhF * R * dF
        # Gamma_h^S, kinematic: u_F - alpha_S eta = g at xbar
        if transfer:
            ubF = uhat.Transfer(pF, gradient=compliance(stress(sPF, wF), sF, INF, muF)[0] + skew(gamF))
            ubS = etahat.Transfer(pS, gradient=compliance(stress(sPS, wS), sS, lamS, muS)[0] + skew(gamS))
        else:
            ubF, ubS = uhat.Extrapolate(), etahat.Extrapolate()
        dK, xbar = dS, pS.target
    else:
        raise ValueError(f"kinematic must be 'fluid' or 'solid', not {kinematic!r}")
    if kinematic != "fluid" or len(meshes) == 1:
        lhs += (ubF - alpha * ubS) * muhS * R * dK
        rhs += g(*xbar) * muhS * R * dK
        kin = (ubS * muhS * R, dK)

    gfu = GridFunction(fes) if len(meshes) == 1 else I.GridFunction(fes)
    if len(meshes) == 1:
        free = _free(fes, (topF, topS), (0, 0), (fes.Range(1), fes.Range(10)), fes.FreeDofs(True))
    else:
        free = _free(fes, (topF, topS), (0, fesF.ndof), (fesF.Range(1), fesS.Range(1)), fes.FreeDofs(True))
    for b, c in (fixF or {}).items():                                 # the fluid block comes first
        for d in component_dofs(fesF.components[5], b, c):
            free.Clear(fesF.Range(5).start + d)
    return SimpleNamespace(fes=fes, lhs=lhs, rhs=rhs, trial=trial, test=test, DF=DF, DS=DS, mF=mF, mS=mS,
                           I=None if len(meshes) == 1 else I,
                           sizes=(fesF.ndof, fesS.ndof), free=free, gfu=gfu, kin=kin,
                           dirichlet=(dirF, dirS))


def solve(meshes, order, lamS, muS, fF, fS, g, gS, uF, gNF, eta, gNS, alpha=ALPHA, beta=0.0, tau=1.0,
          muF=MU_F, transfer=True):
    """One solve (assemble with the boundaries of the module docstring); uF, eta: Dirichlet data
    on inlet, ends. Returns the fluid and solid components (9 each, axisymmetric_elasticity.spaces)
    and their element sets (None: the whole mesh)."""
    A = assemble(meshes, order, lamS, muS, fF, fS, g, gS, gNF, gNS, alpha, beta, tau, muF, transfer)
    gfu = A.gfu
    gfu.components[5].Set(uF, BND, definedon=A.mF.Boundaries("inlet"))
    gfu.components[14].Set(eta, BND, definedon=A.mS.Boundaries("ends"))
    solve_linear_system(A.lhs, A.rhs, gfu, A.free)
    c = gfu.components
    return c[:9], c[9:], A.DF, A.DS


def problem(alpha=ALPHA, beta=0.0, muF=MU_F, E=E_S, nu=NU_S):
    """lam_S, mu_S, the exact fluid and solid fields (axisymmetric_elasticity.manufactured: u,
    sigma, s, gamma, f), g, gS (callables at xbar) and the boundary tractions."""
    lamS, muS = lame(E, nu)
    exF = ae.manufactured(*ae.DIVFREE, INF, muF, p=y * y * cos(pi * x))
    exS = ae.manufactured(*ae.DISPLACEMENT, lamS, muS, beta)
    return (lamS, muS, exF, exS, at(exF[0] - alpha * exS[0]), at(exS[1] - exF[1]),
            exF[1] * CF((1, 0)), exS[1] * CF((0, 1)))


def side_errors(mesh, c, ex, k, D=None, p=None):
    """r-weighted L2(D) errors of u, sigma, s, gamma (and p = -(tr sigma + s)/3 if given)."""
    sh, s_h, uh, gh = stress(c[0], c[1]), c[8], c[3], c[4]
    dV = dx(definedonelements=D, bonus_intorder=k + 4)
    e = lambda a: sqrt(Integrate(InnerProduct(a, a) * y * dV, mesh))
    out = [e(uh - ex[0]), e(sh - ex[1]), e(s_h - ex[2]), e(gh - ex[3])]
    return out + ([e(-(Trace(sh) + s_h) / 3 - p)] if p is not None else [])


COLUMNS = ("F|u-uh|", "F|s-sh|", "F|t-th|", "F|g-gh|", "F|p-ph|", "S|e-eh|", "S|s-sh|", "S|t-th|", "S|g-gh|")


def run(family, k, hF, hS, alpha=ALPHA, transfer=True):
    """The errors (COLUMNS) and the numbers of elements of one solve."""
    lamS, muS, exF, exS, g, gS, gNF, gNS = problem(alpha)
    meshes = (fitted_mesh(hF, hS, k),) if family == "fitted" else interpolating_meshes(hF, hS)
    cF, cS, DF, DS = solve(meshes, k, lamS, muS, exF[4], exS[4], g, gS, exF[0], gNF, exS[0], gNS,
                           alpha=alpha, transfer=transfer)
    mF, mS = meshes[0], meshes[-1]
    e = side_errors(mF, cF, exF, k, DF, y * y * cos(pi * x)) + side_errors(mS, cS, exS, k, DS)
    ne = (DF.NumSet(), DS.NumSet()) if DF is not None else (mF.ne, mS.ne)
    return e, ne


def study(family, k, hs, ratio=0.7, alpha=ALPHA, transfer=True):
    """EOC table over h_F in hs, h_S = ratio h_F."""
    print(f"{family}, k = {k}, h_S = {ratio} h_F, alpha_S = {alpha:g}" + ("" if transfer else ", no transfer"))
    print(f"  {'h_F':>6}" + "".join(f"  {c:>9}  eoc " for c in COLUMNS) + "  #F/#S")
    prev, out = None, []
    for h in hs:
        e, ne = run(family, k, h, ratio * h, alpha, transfer)
        line = f"  {h:6.4f}"
        for j, ej in enumerate(e):
            r = f"{log2(prev[1][j] / ej) / log2(prev[0] / h):4.2f}" if prev else "  - "
            line += f"  {ej:9.3e}  {r}"
        print(line + f"  {ne[0]}/{ne[1]}", flush=True)
        prev = (h, e)
        out.append(e)
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--family", choices=("fitted", "interpolating"), nargs="+", default=["fitted", "interpolating"])
    ap.add_argument("--k", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--h", type=float, nargs="+", default=[0.2, 0.1, 0.05])
    ap.add_argument("--ratio", type=float, default=0.7, help="h_S / h_F")
    ap.add_argument("--alpha", type=float, default=ALPHA)
    ap.add_argument("--no-transfer", dest="transfer", action="store_false")
    a = ap.parse_args()
    for fam in a.family:
        for k in a.k:
            study(fam, k, a.h, a.ratio, a.alpha, a.transfer)
