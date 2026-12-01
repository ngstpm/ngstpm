"""Linear hemodynamics FSI in 3D (Meddahi 2025, Example 3): a pressure pulse travelling through a
fluid-filled elastic tube, on two independent meshes coupled by transfer paths. Port of the run of
the applied paper's 3D figure, ngsolve-tpm fsi3d/meddahi_ex3.py

    --order 2 --h 0.25 --h-solid 0.18 --solid-outside 2.0 --symmetric --dt 1e-4 --vtk

(ngsolve-tpm results_cosmos/ex3_fitted_sym_k2_vtk, COSMOS job 3742434), with the solvers and the
coupling it uses (ngsolve-tpm ngshdg/hdg/elasticity.py, stokes_stress.py, ngshdg/fsi/coupling.py,
meshes3d.py), restricted to that configuration:

  fluid  Omega_F = {0 < x < L, y^2 + z^2 < R^2}, rho_F = 1, mu_F = 0.035 (the benchmark's value,
         Fu & Kuang 2022; Meddahi's (50) prints 1), exactly incompressible stress-velocity Stokes;
  solid  Omega_S = {0 < x < L, R^2 < y^2 + z^2 < (R + 0.1)^2}, rho_S = 1.1, mu_S = 0.575e6,
         lambda_S = 1.7e6, no spring;
  BCs    fluid inlet x = 0: (sigma n)_x = p_in(t) (n = -e_x), uhat_y = uhat_z = 0; outlet x = L:
         (sigma n)_x = 0, uhat_y = uhat_z = 0; solid ends clamped, outer wall traction-free;
  p_in(t) = (p_max/2)(1 - cos(2 pi t/t_max)) for t <= t_max = 3e-3, 0 after, p_max = 1.333e4;
  output at t = 4, 8, 12 ms (Meddahi's Fig. 5): pressure on (x, 0, 0), u_y on (x, 0.55, 0).

Meshes: each side symmetric under y -> -y, z -> -z, y <-> z (Netgen meshes the wedge
0 <= z <= y, reflected into the other seven), so the axisymmetric load gives no lateral response.
The fluid's interface vertices lie on Sigma = {|(y, z)| = R}; the solid tube's inner radius is
R + 2 h_S^2/(8 R), so that its straight interface faces lie outside Sigma.

HDG on each side (k >= 1): sigma in P_k^{3x3} + curl(curl(p Q_ij) b_K) (Cardenas-Solano 2022,
the matrix bubble b_K = sum_f (prod_{g != f} lambda_g) grad lambda_f (x) grad lambda_f, p of
exact degree k, Q_ij = E_ij - E_ji), u in P_k^3, the rotation in P_k^3 (weak symmetry), uhat in
P_k(F)^3, sigmahat n = sigma n - tau (u - uhat), tau = mu (fluid: mu_F; solid: mu_S). The fluid
adds xi in P_0 (local) and rho in P_0 (global, the element means of tr sigma) with the row
<uhat . n, r>_dK; its pressure is -tr(sigma)/3. All but uhat, rho and the dofs of the elements
owning interface faces (made global: the coupling rows read them) are condensed.

Coupling (ngsolve-tpm coupling.py): both interface triangulations are mapped to the parameter
plane of Sigma, t = (x, theta/2 pi) (vertices only; t affine on each face, the angle unwrapped
per face), the fluid and solid parameter triangles (the solid ones shifted by -1, 0, 1 across the
seam) are intersected by convex clipping and the polygons fan-triangulated, with a rule of order
2k + 2 on each triangle. A point t gives xbar = (t_1, R cos 2 pi t_2, R sin 2 pi t_2), and the
face points x_F, x_S with the same barycentric coordinates; the paths are the segments
xbar -> x_i. The uhat rows of the interface faces are replaced by, with nu = -e_r:

  traction (fluid faces):   -sigma_F(xbar) nu - tau_F (u_F - uhat_F)(x_F)
                            + sigma_S(xbar) nu - tau_S (u_S - uhat_S)(x_S) = 0,
  kinematic (solid faces):  cdt (uhat_F(x_F) + TP_F) - (uhat_S(x_S) + TP_S) = -h0,

sigma_i(xbar) the polynomial of the element of x_i extrapolated to xbar, TP_i = int_{x_i}^{xbar}
(A_i sigma_i + R_i) dl (k + 2 Gauss points), cdt = (beta/gamma) dt and h0 the Newmark history
of the extended solid displacement uhat_S + TP_S at the points xbar.

Time stepping: Crank-Nicolson fluid from the first step (a_F(0) = 0 is exact here: zero data and
p_in(0) = p_in'(0) = 0), Newmark(1/4, 1/2) solid, one factorisation (UMFPACK).

Why not ngstpm's pair / I.ds: on these meshes pair raises at the open rims x = 0, L ("unpaired
piece of Gamma_h^1", paths missing by more than the gap tolerance, at h = 0.25 / 0.18 and at
0.5 / 0.25), and its pieces are not those of the parameter-plane clipping, so the coupling of the
shipped run is reproduced here as it was assembled (numpy, per fluid face / solid face patch).

Differences from MATLAB (unfitted-hdg; this run follows ngsolve-tpm, the run of the figure):
- tau_S = mu_S (MATLAB: tau = 1, LinearElasticityMatrices.m:45, 105) and tau_F = mu_F.
- Crank-Nicolson from the first step (MATLAB and hemodynamics.py: one backward-Euler step).
- The kinematic row is the MATLAB one (cdt-scaled, InterfaceProblem.m:340-354) with the solid
  history taken at xbar (extended displacement), not on Gamma_h^S.
- The stress enrichment is the 3D one above, 3 (k + 1)(k + 2)/2 P_0 coefficients per element
  (not compared with a MATLAB 3D basis).

Usage (the figure's run: about 500k global unknowns, ~47 min on a COSMOS lu48 node):
    python hemodynamics_3d.py --order 2 --h 0.25 --h-solid 0.18 --dt 1e-4 --vtk --out DIR
"""
import argparse
import itertools
import os
import time

import numpy as np
import scipy.sparse as sp
from ngsolve import (BND, CF, COUPLING_TYPE, VOL, BilinearForm, ElementId, FacetFESpace, FESpace, GridFunction, Id,
                     IfPos, InnerProduct, IntegrationRule, L2, LinearForm, MatrixValued, Mesh, Norm, NodeId,
                     FACET, Parameter, TaskManager, Trace, TRIG, VectorFacetFESpace, VectorL2, VTKOutput, cos, dx,
                     Grad, pi, specialcf, sqrt, x, y, z)
from ngsolve.la import SparseMatrixd

L, R, THICK = 5.0, 0.5, 0.1
RHO_F, MU_F = 1.0, 0.035
RHO_S, MU_S, LAM_S = 1.1, 0.575e6, 1.7e6
P_MAX, T_MAX = 1.333e4, 3e-3
BETA, GAMMA = 0.25, 0.5
SOLID_OUTSIDE = 2.0                       # solid inner radius R + SOLID_OUTSIDE h_S^2 / (8 R)
SNAPSHOT_TIMES = (4e-3, 8e-3, 12e-3)
SKEW_PAIRS = ((0, 1), (0, 2), (1, 2))


# ---- meshes (ngsolve-tpm meshes3d.py: cylinder_pair_symmetric) -------------------------------

def solid_inner_radius(h_solid, factor=SOLID_OUTSIDE):
    """R + factor h^2/(8 R): the solid's straight interface faces (chord sag ~ h^2/(8 R)) then
    lie outside Sigma."""
    return R + factor * h_solid * h_solid / (8 * R)


def _symmetric_tube(r_in, r_out, length, h):
    """Points and tets of r_in < |(y, z)| < r_out, 0 < x < length (a full cylinder for r_in = 0),
    symmetric under y -> -y, z -> -z and y <-> z: Netgen meshes the wedge 0 <= z <= y, which is
    reflected into the other seven."""
    from netgen.occ import Box, Cylinder, HalfSpace, OCCGeometry, Pnt, Vec, X
    body = Cylinder(Pnt(0, 0, 0), X, r=r_out, h=length)
    if r_in > 0:
        body = body - Cylinder(Pnt(0, 0, 0), X, r=r_in, h=length)
    cut = Box(Pnt(-1, 0, 0), Pnt(length + 1, 2 * r_out, 2 * r_out)) * HalfSpace(Pnt(0, 0, 0), Vec(0, -1, 1))
    m = OCCGeometry(body * cut).GenerateMesh(maxh=h)
    Pw = np.array([p.p for p in m.Points()])
    Tw = np.array([[v.nr - 1 for v in e.vertices] for e in m.Elements3D()])
    Pw[np.abs(Pw[:, 2]) < 1e-12, 2] = 0.0                     # onto the symmetry planes
    on_diag = np.abs(Pw[:, 1] - Pw[:, 2]) < 1e-12
    Pw[on_diag, 2] = Pw[on_diag, 1]
    key, P, tets = {}, [], []
    for swap in (False, True):
        for sy in (1, -1):
            for sz in (1, -1):
                Q = Pw[:, [0, 2, 1]] if swap else Pw.copy()
                Q[:, 1] *= sy
                Q[:, 2] *= sz
                ids = []
                for q in Q:
                    kq = tuple(np.round(q, 10) + 0.0)
                    if kq not in key:
                        key[kq] = len(P)
                        P.append(q)
                    ids.append(key[kq])
                tets.extend(np.array(ids)[Tw])
    P, tets = np.array(P), np.array(tets)
    _, keep = np.unique(np.sort(tets, axis=1), axis=0, return_index=True)
    tets = tets[np.sort(keep)]
    Q = P[tets]                                               # Netgen's orientation for every tet
    pos = np.einsum("ij,ij->i", Q[:, 1] - Q[:, 0], np.cross(Q[:, 2] - Q[:, 0], Q[:, 3] - Q[:, 0])) > 0
    tets[pos] = tets[pos][:, [0, 2, 1, 3]]
    return P, tets


def _mesh(P, tets, length, lateral, material):
    """The NGSolve mesh of the tets; boundary faces named "inlet" (x = 0), "outlet" (x = length)
    or lateral(centre)."""
    from netgen.meshing import Element2D, Element3D, FaceDescriptor, MeshPoint
    from netgen.meshing import Mesh as NGMesh
    from netgen.meshing import Pnt as MPnt
    faces = {}
    for tet in tets:
        for i in range(4):
            faces.setdefault(tuple(sorted(np.delete(tet, i))), []).append(tet[i])
    used = np.unique(tets)
    new = {v: i for i, v in enumerate(used)}
    m = NGMesh(dim=3)
    pid = [m.Add(MeshPoint(MPnt(*P[v]))) for v in used]
    fds = {}
    for tri, opp in faces.items():
        if len(opp) != 1:
            continue
        c = P[list(tri)].mean(axis=0)
        name = "inlet" if abs(c[0]) < 1e-9 else "outlet" if abs(c[0] - length) < 1e-9 else lateral(c)
        if name not in fds:
            fds[name] = len(fds) + 1
            m.Add(FaceDescriptor(surfnr=fds[name], domin=1, domout=0, bc=fds[name]))
            m.SetBCName(fds[name] - 1, name)
        a, b, c_ = tri                                        # normal away from the tet
        if np.cross(P[b] - P[a], P[c_] - P[a]) @ (P[opp[0]] - P[a]) > 0:
            b, c_ = c_, b
        m.Add(Element2D(fds[name], [pid[new[v]] for v in (a, b, c_)]))
    for tet in tets:
        m.Add(Element3D(1, [pid[new[v]] for v in tet]))
    m.SetMaterial(1, material)
    return Mesh(m)


def tube_meshes(h, h_solid, length=L):
    """(fluid mesh, solid mesh), symmetric; boundaries inlet, outlet, interface (both) and wall
    (solid outer surface). The solid's inner radius is solid_inner_radius(h_solid)."""
    r_s = solid_inner_radius(h_solid)
    P, T = _symmetric_tube(0.0, R, length, h)
    mF = _mesh(P, T, length, lambda c: "interface", "fluid")
    P, T = _symmetric_tube(r_s, R + THICK, length, h_solid)
    mid = 0.5 * (r_s + R + THICK)
    mS = _mesh(P, T, length, lambda c: "interface" if np.hypot(c[1], c[2]) < mid else "wall", "solid")
    return mF, mS


# ---- the stress enrichment (ngsolve-tpm elasticity.py: _enrichment3d_entries, _Enrichment3D) --

def _enrichment_entries(lam, glam, X, cen, h, k):
    """Entries (3x3, row-major) of curl(curl(p Q_ij) b_K), p = xi^a eta^b zeta^c (a + b + c = k,
    scaled monomials about the centroid), curls row by row; for NGSolve CFs and for floats alike:
    lam the 4 barycentric coordinates, glam their gradients, X the coordinates. Returns
    3 (k + 1)(k + 2)/2 lists of 9 entries."""
    xs = [(X[d] - cen[d]) / h for d in range(3)]

    def mono(e):
        if min(e) < 0:
            return 0.0
        out = 1.0
        for d in range(3):
            if e[d]:
                out = out * xs[d] ** e[d]
        return out

    def sub(e, *ds):
        e, c = list(e), 1.0
        for d in ds:
            c *= e[d]
            e[d] -= 1
        return c, tuple(e)

    def prod(idx):
        out = 1.0
        for g in idx:
            out = out * lam[g]
        return out

    w = [prod([g for g in range(4) if g != f]) for f in range(4)]
    dw = [[sum(glam[g][l] * prod([m for m in range(4) if m not in (f, g)]) for g in range(4) if g != f)
           for l in range(3)] for f in range(4)]
    b = [[sum(w[f] * glam[f][s] * glam[f][t] for f in range(4)) for t in range(3)] for s in range(3)]
    db = [[[sum(dw[f][l] * glam[f][s] * glam[f][t] for f in range(4)) for t in range(3)] for s in range(3)]
          for l in range(3)]

    def cross(u, v):
        return [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]

    exps = [(a, bb, k - a - bb) for a in range(k + 1) for bb in range(k + 1 - a)]
    basis = []
    for (i, j) in SKEW_PAIRS:
        Q = [[(1.0 if (r, s) == (i, j) else -1.0 if (r, s) == (j, i) else 0.0) for s in range(3)] for r in range(3)]
        for e in exps:
            gp = []
            for d in range(3):
                c, ed = sub(e, d)
                gp.append(c * mono(ed) / h)
            hp = []
            for l in range(3):
                row = []
                for d in range(3):
                    c, ed = sub(e, l, d)
                    row.append(c * mono(ed) / h ** 2)
                hp.append(row)
            C = [cross(gp, Q[r]) for r in range(3)]                       # curl(p Q), row-wise
            dC = [[cross(hp[l], Q[r]) for r in range(3)] for l in range(3)]
            dM = [[[sum(dC[l][r][s] * b[s][t] + C[r][s] * db[l][s][t] for s in range(3)) for t in range(3)]
                   for r in range(3)] for l in range(3)]                  # d_l (C b)
            entries = []
            for r in range(3):
                entries += [dM[1][r][2] - dM[2][r][1], dM[2][r][0] - dM[0][r][2], dM[0][r][1] - dM[1][r][0]]
            basis.append(entries)
    return basis


class Enrichment:
    """The enrichment basis of every element: as MatrixValued L2(k + 1) GridFunctions (basis, for
    the forms) and in numpy (evaluate_many, for the coupling)."""

    def __init__(self, mesh, k):
        V0 = L2(mesh, order=0)
        coef = np.zeros((mesh.ne, 4, 4))                      # lambda_i = [1, x, y, z] . coef[:, i]
        cen, size = np.zeros((mesh.ne, 3)), np.zeros(mesh.ne)
        for el in mesh.Elements(VOL):
            P = np.array([mesh[v].point for v in el.vertices])
            coef[el.nr] = np.linalg.inv(np.column_stack([np.ones(4), P]))
            cen[el.nr] = P.mean(axis=0)
            size[el.nr] = max(np.linalg.norm(P[i] - P[j]) for i in range(4) for j in range(i))

        def p0(values):
            gf = GridFunction(V0)
            gf.vec.FV().NumPy()[:] = values
            return gf

        Xc = (x, y, z)
        glam = [[p0(coef[:, r + 1, i]) for r in range(3)] for i in range(4)]
        lam = [p0(coef[:, 0, i]) + sum(glam[i][r] * Xc[r] for r in range(3)) for i in range(4)]
        ents = _enrichment_entries(lam, glam, Xc, [p0(cen[:, d]) for d in range(3)], p0(size), k)
        space = MatrixValued(L2(mesh, order=k + 1), dim=3)
        self.basis = []
        for e in ents:
            gf = GridFunction(space)
            with TaskManager():
                gf.Set(CF(tuple(e), dims=(3, 3)), bonus_intorder=2)
            self.basis.append(gf)
        self.k, self.coef, self.cen, self.size = k, coef, cen, size

    def combine(self, coeffs):
        terms = [c * M for c, M in zip(coeffs, self.basis)]
        return sum(terms[1:], terms[0])

    def evaluate_many(self, el, P):
        """(Q, n, 3, 3): the basis of element el at the points P (Q x 3), anywhere."""
        c = self.coef[el]
        X = [P[:, r] for r in range(3)]
        glam = [[c[r + 1, i] for r in range(3)] for i in range(4)]
        lam = [c[0, i] + sum(glam[i][r] * X[r] for r in range(3)) for i in range(4)]
        ents = _enrichment_entries(lam, glam, X, self.cen[el], self.size[el], self.k)
        Q = P.shape[0]
        arr = np.array([[np.broadcast_to(np.asarray(v, float), (Q,)) for v in e] for e in ents])
        return np.transpose(arr, (2, 0, 1)).reshape(Q, len(ents), 3, 3)


# ---- one side: stress-velocity HDG (ngsolve-tpm ElasticityHDG, StokesStressHDG) ---------------

def _facet_indicator(mesh, facets):
    """FacetFESpace(order=0) GridFunction: 1 on the facets in the set, 0 elsewhere."""
    F0 = FacetFESpace(mesh, order=0)
    gf = GridFunction(F0)
    gf.vec[:] = 0.0
    for f in facets:
        for d in F0.GetDofNrs(NodeId(FACET, f)):
            gf.vec[d] = 1.0
    return gf


def _boundary_faces(mesh, regions):
    """(facet numbers, boundary element numbers) of the boundary regions."""
    mask = mesh.Boundaries(regions).Mask()
    els = [el for el in mesh.Elements(BND) if mask[el.index]]
    return [el.faces[0].nr for el in els], [el.nr for el in els]


class StressHDG:
    """The HDG forms of one side (3D, condensed): fluid=True gives Stokes (deviatoric compliance,
    the P_0 multipliers xi, rho, traction p_in on the inlet, uhat_y = uhat_z = 0 on inlet and
    outlet); otherwise elasticity with uhat = 0 on inlet and outlet. Components: sigma_P, u,
    rotation, uhat (, xi, rho), enrichment coefficients. mass (Parameter) and hist (the source
    hist.components[1]) are the time-stepping hooks."""

    def __init__(self, mesh, k, mu, lam=None, p_in=None):
        self.fluid = fluid = lam is None
        d = 3
        self.mesh, self.order, self.tau = mesh, k, mu
        c1 = 1 / (2 * mu)
        c2 = 1 / (2 * mu * d) if fluid else lam / (2 * mu * (2 * mu + d * lam))
        self.compliance = (c1, c2)
        spaces = [MatrixValued(L2(mesh, order=k), dim=d), VectorL2(mesh, order=k), VectorL2(mesh, order=k),
                  VectorFacetFESpace(mesh, order=k, dirichlet="" if fluid else "inlet|outlet")]
        if fluid:
            spaces += [L2(mesh, order=0), L2(mesh, order=0, lowest_order_wb=True)]     # xi local, rho global
        self.n_fixed, self.uhat_comp = len(spaces), 3
        nenr = 3 * (k + 1) * (k + 2) // 2
        self.enrichment = enr = Enrichment(mesh, k)
        self.fes = FESpace(spaces + [L2(mesh, order=0)] * nenr)
        trial, test = self.fes.TnT()
        sP, u, r, uh = trial[:4]
        tP, v, s, vh = test[:4]
        ne = self.n_fixed + nenr
        sig, tau_ = sP + enr.combine(trial[self.n_fixed:ne]), tP + enr.combine(test[self.n_fixed:ne])

        def trace(m):
            return sum(m[i, i] for i in range(d))

        def skew_pairing(m, rot):
            return sum(rot[q] * (m[i, j] - m[j, i]) for q, (i, j) in enumerate(SKEW_PAIRS))

        n = specialcf.normal(d)
        dS = dx(element_boundary=True)
        dV = dx(bonus_intorder=2 * (k + 1))                  # the enrichment has degree k + 1
        a = BilinearForm(self.fes, condense=True)
        a += (c1 * InnerProduct(sig, tau_) - c2 * trace(sig) * trace(tau_)).Compile() * dV
        a += (-InnerProduct(Grad(u), tP)) * dx + InnerProduct(u - uh, tP * n) * dS
        a += skew_pairing(tau_, r).Compile() * dV
        a += InnerProduct(sP, Grad(v)) * dx - InnerProduct(sP * n, v) * dS
        a += mu * InnerProduct(u - uh, v) * dS
        a += skew_pairing(sig, s).Compile() * dV
        a += InnerProduct(sP * n - mu * (u - uh), vh) * dS
        if fluid:
            xi, rho, z_, r_ = trial[4], trial[5], test[4], test[5]
            a += (xi * trace(tau_)).Compile() * dV
            a += ((trace(sig) - rho) * z_).Compile() * dV
            a += InnerProduct(uh, n) * r_ * dS
        self.mass, self.hist = Parameter(0.0), GridFunction(self.fes)
        a += self.mass * InnerProduct(u, v) * dx
        f = LinearForm(self.fes)
        f += InnerProduct(self.hist.components[1], v) * dx
        if fluid:
            inlet = _facet_indicator(mesh, _boundary_faces(mesh, "inlet")[0])
            f += inlet * InnerProduct(CF((p_in, 0, 0)), vh) * dS
        self.a, self.f = a, f
        self.gf = GridFunction(self.fes)
        g_ = self.gf.components
        self.sigma = g_[0] + enr.combine(list(g_[self.n_fixed:ne]))
        self.u, self.uhat = g_[1], g_[3]
        self.pressure = -Trace(self.sigma) / d

    def free(self):
        """Free dofs (all, not only the coupling ones): without the Dirichlet uhat and, for the
        fluid, the y, z components of uhat on inlet and outlet."""
        fd = self.fes.FreeDofs(False)
        if self.fluid:
            fd = type(fd)(fd)
            comp, start = self.fes.components[3], self.fes.Range(3).start
            for be in _boundary_faces(self.mesh, "inlet|outlet")[1]:
                dofs = comp.GetDofNrs(ElementId(BND, be))
                nf = len(dofs) // 3
                for c in (1, 2):
                    for i in range(nf):
                        if dofs[c * nf + i] >= 0:
                            fd[start + dofs[c * nf + i]] = False
        return np.array([i for i in range(self.fes.ndof) if fd[i]])


# ---- point evaluation of one side's fields (ngsolve-tpm coupling.py: _Side) --------------------

def _monomials(Rr, k):
    exps = [e for e in itertools.product(range(k + 1), repeat=Rr.shape[1]) if sum(e) <= k]
    return np.stack([np.prod(Rr ** np.array(e), axis=1) for e in exps], 1)


def _lattice(dim, k):
    pts = [np.array(e) / k for e in itertools.product(range(k + 1), repeat=dim) if sum(e) <= k]
    c = np.full(dim, 1.0 / (dim + 1))
    return np.array([c + 0.9 * (p - c) for p in pts])


def _affine(trafo, dim):
    refs = [tuple(0.0 for _ in range(dim))] + [tuple(1.0 if i == j else 0.0 for i in range(dim)) for j in range(dim)]
    pts = [np.array(trafo(*r).point) for r in refs]
    return pts[0], np.column_stack([p - pts[0] for p in pts[1:]])


class Side:
    """Values of the fields of a StressHDG at points, as operators on the element's volume dofs
    [sigma_P | enrichment | u | rotation] and on the face's uhat dofs. P_k values are
    monomials(reference coordinates) @ C, C the change of basis to NGSolve's shape functions."""

    def __init__(self, s):
        self.s, self.mesh, self.fes, self.k = s, s.mesh, s.fes, s.order
        self.scal = L2(self.mesh, order=self.k)
        self.facet_space = FacetFESpace(self.mesh, order=self.k)
        self.c1, self.c2 = s.compliance
        self.tau, self.enr = s.tau, s.enrichment
        self.nenr = len(self.enr.basis)
        self._geo, self._fgeo, self._C, self._Cf, self._lay = {}, {}, {}, {}, {}
        owner = {}
        for el in self.mesh.Elements(VOL):
            vs = [v.nr for v in el.vertices]
            for i in range(4):
                owner[tuple(sorted(vs[:i] + vs[i + 1:]))] = el.nr
        self.owner = {be.nr: owner[tuple(sorted(v.nr for v in be.vertices))] for be in self.mesh.Elements(BND)}
        mask = self.mesh.Boundaries("interface").Mask()
        self.faces = [(be.nr, np.array([self.mesh[v].point for v in be.vertices]))
                      for be in self.mesh.Elements(BND) if mask[be.index]]

    def _dofs(self, comp, eid):
        start = self.fes.Range(comp).start
        return [start + dof for dof in self.fes.components[comp].GetDofNrs(eid)]

    def layout(self, e):
        if e not in self._lay:
            eid = ElementId(VOL, e)
            sig = self._dofs(0, eid)
            enr = [self._dofs(self.s.n_fixed + m, eid)[0] for m in range(self.nenr)]
            u, rot = self._dofs(1, eid), self._dofs(2, eid)
            self._lay[e] = (np.array(sig + enr + u + rot),
                            (0, len(sig), len(sig) + len(enr), len(sig) + len(enr) + len(u)))
        return self._lay[e]

    def shapes(self, e, P):
        if e not in self._C:
            p0, J = _affine(self.mesh.GetTrafo(ElementId(VOL, e)), 3)
            Rr = _lattice(3, self.k)
            fe = self.scal.GetFE(ElementId(VOL, e))
            Phi = np.array([np.array(fe.CalcShape(*r)) for r in Rr])
            self._geo[e] = (p0, np.linalg.inv(J))
            self._C[e] = np.linalg.solve(_monomials(Rr, self.k), Phi)
        p0, Ji = self._geo[e]
        return _monomials((np.asarray(P) - p0) @ Ji.T, self.k) @ self._C[e]

    def fields(self, e, P):
        """sigma (Q, 3, 3, nL), u (Q, 3, nL), rotation (Q, 3, nL) at the points P."""
        Q = len(P)
        Ld, (o_s, o_e, o_u, o_r) = self.layout(e)
        sh = self.shapes(e, P)
        nv, nL = sh.shape[1], len(Ld)
        sig, u, rot = np.zeros((Q, 3, 3, nL)), np.zeros((Q, 3, nL)), np.zeros((Q, 3, nL))
        for i in range(3):
            for j in range(3):
                b = o_s + (3 * i + j) * nv
                sig[:, i, j, b:b + nv] = sh
            u[:, i, o_u + i * nv:o_u + (i + 1) * nv] = sh
            rot[:, i, o_r + i * nv:o_r + (i + 1) * nv] = sh
        sig[:, :, :, o_e:o_e + self.nenr] = np.transpose(self.enr.evaluate_many(e, np.asarray(P)), (0, 2, 3, 1))
        return sig, u, rot

    def grad_u_m(self, e, P, m):
        """(Q, 3, nL): (A sigma + R) m at P."""
        sig, _, rot = self.fields(e, P)
        out = self.c1 * np.einsum("qcjl,qj->qcl", sig, m)
        out -= self.c2 * np.einsum("qjjl->ql", sig)[:, None, :] * m[:, :, None]
        for p, (i, j) in enumerate(SKEW_PAIRS):
            out[:, i, :] += rot[:, p, :] * m[:, j, None]
            out[:, j, :] -= rot[:, p, :] * m[:, i, None]
        return out

    def facet(self, be, P):
        """The facet basis (Q, nf) of boundary face be at P, its uhat dofs (3 nf) and the uhat
        operator (Q, 3, 3 nf)."""
        if be not in self._Cf:
            p0, J = _affine(self.mesh.GetTrafo(ElementId(BND, be)), 2)
            Rr = _lattice(2, self.k)
            fe = self.facet_space.GetFE(ElementId(BND, be))
            Phi = np.array([np.array(fe.CalcShape(*(list(r) + [0.0]))) for r in Rr])
            self._fgeo[be] = (p0, np.linalg.pinv(J))
            self._Cf[be] = (np.linalg.solve(_monomials(Rr, self.k), Phi),
                            np.array(self._dofs(self.s.uhat_comp, ElementId(BND, be))))
        p0, Jp = self._fgeo[be]
        C, dofs = self._Cf[be]
        phi = _monomials((np.asarray(P) - p0) @ Jp.T, self.k) @ C
        Q, nf = phi.shape
        op = np.zeros((Q, 3, 3 * nf))
        for c in range(3):
            op[:, c, c * nf:(c + 1) * nf] = phi
        return phi, dofs, op

    def promote(self):
        """Make the local dofs of the elements owning interface faces global (the coupling rows
        read them); every other element stays condensed."""
        for be, _ in self.faces:
            for dof in self.fes.GetDofNrs(ElementId(VOL, self.owner[be])):
                if dof >= 0 and self.fes.CouplingType(dof) == COUPLING_TYPE.LOCAL_DOF:
                    self.fes.SetCouplingType(dof, COUPLING_TYPE.WIREBASKET_DOF)


# ---- the parameter-plane pairing (ngsolve-tpm coupling.py: _param_tris, _groups_3d) ------------

def parameter(X):
    """t = (x, theta/2 pi) of points X (..., 3), theta in [0, 2 pi)."""
    X = np.asarray(X)
    return np.stack([X[..., 0], (np.arctan2(X[..., 2], X[..., 1]) / (2 * np.pi)) % 1.0], -1)


def point(t):
    th = 2 * np.pi * np.asarray(t, float)[..., 1]
    return np.stack([np.asarray(t, float)[..., 0], R * np.cos(th), R * np.sin(th)], -1)


def _area2(p):
    return 0.5 * ((p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) - (p[1][1] - p[0][1]) * (p[2][0] - p[0][0]))


def _clip(poly, tri):
    """Sutherland-Hodgman: the convex polygon poly clipped by the triangle tri (both ccw)."""
    out = [np.asarray(p, float) for p in poly]
    for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
        if not out:
            break
        e = b - a
        inside = [e[0] * (p[1] - a[1]) - e[1] * (p[0] - a[0]) >= -1e-14 for p in out]
        new = []
        for i in range(len(out)):
            p, q = out[i], out[(i + 1) % len(out)]
            ip, iq = inside[i], inside[(i + 1) % len(out)]
            if ip:
                new.append(p)
            if ip != iq:
                cp = e[0] * (p[1] - a[1]) - e[1] * (p[0] - a[0])
                cq = e[0] * (q[1] - a[1]) - e[1] * (q[0] - a[0])
                new.append(p + (q - p) * cp / (cp - cq))
        out = new
    return out


def _bary(tri, P):
    T = np.column_stack([tri[1] - tri[0], tri[2] - tri[0]])
    l12 = np.linalg.solve(T, (np.asarray(P) - tri[0]).T).T
    return np.column_stack([1 - l12.sum(1), l12])


def _param_tris(side):
    """[(be, parameter triangle (ccw, angle unwrapped about vertex 0), vertices, area)]."""
    out = []
    for be, V in side.faces:
        P = np.array([parameter(v) for v in V])
        for i in (1, 2):
            while P[i, 1] - P[0, 1] > 0.5:
                P[i, 1] -= 1.0
            while P[0, 1] - P[i, 1] > 0.5:
                P[i, 1] += 1.0
        if _area2(P) < 0:
            P, V = P[[0, 2, 1]], V[[0, 2, 1]]
        out.append((be, P, V, 0.5 * np.linalg.norm(np.cross(V[1] - V[0], V[2] - V[0]))))
    return out


def patches(F, S, k):
    """The common subdivision of Sigma: one dict per (fluid face, solid face) patch with the
    quadrature points xbar, the normal nu = -e_r (into the fluid), the face points x_F, x_S and
    the weights w_F, w_S on the two faces; and the fraction of each fluid face covered."""
    tF, tS = _param_tris(F), _param_tris(S)
    solid = [(be, P + np.array([0.0, s]), V, a) for be, P, V, a in tS for s in (-1.0, 0.0, 1.0)]
    bb = np.array([[P[:, 0].min(), P[:, 0].max(), P[:, 1].min(), P[:, 1].max()] for _, P, _, _ in solid])
    ir = IntegrationRule(TRIG, 2 * k + 2)
    rxi = np.array([[ip.point[0], ip.point[1]] for ip in ir])
    rw = np.array([ip.weight for ip in ir])                   # reference area 1/2
    groups, coverage = [], []
    for beF, PF, VF, aF in tF:
        cand = np.nonzero((bb[:, 1] > PF[:, 0].min() - 1e-12) & (bb[:, 0] < PF[:, 0].max() + 1e-12)
                          & (bb[:, 3] > PF[:, 1].min() - 1e-12) & (bb[:, 2] < PF[:, 1].max() + 1e-12))[0]
        AF, covered = _area2(PF), 0.0
        for c in cand:
            beS, PS, VS, aS = solid[c]
            poly = _clip(list(PF), PS)
            if len(poly) < 3:
                continue
            AS = _area2(PS)
            ts, ws = [], []
            for i in range(1, len(poly) - 1):
                tri = np.array([poly[0], poly[i], poly[i + 1]])
                at = _area2(tri)
                if at <= 1e-14 * AF:
                    continue
                covered += at
                ts.append(tri[0] + rxi[:, :1] * (tri[1] - tri[0]) + rxi[:, 1:] * (tri[2] - tri[0]))
                ws.append(2 * rw * at)
            if not ts:
                continue
            t, w = np.vstack(ts), np.concatenate(ws)
            th = 2 * np.pi * t[:, 1]
            groups.append(dict(beF=beF, beS=beS, xbar=point(t),
                               nu=-np.stack([np.zeros_like(th), np.cos(th), np.sin(th)], -1),
                               xF=_bary(PF, t) @ VF, wF=w / AF * aF, xS=_bary(PS, t) @ VS, wS=w / AS * aS))
        coverage.append(covered / AF)
    return groups, np.array(coverage)


# ---- the coupled run (ngsolve-tpm coupling.py: TPMFluidStructure, TransientTPMFluidStructure) --

class TubeFSI:
    """The two sides, the coupling rows, one factorisation and the time loop (condensed)."""

    def __init__(self, mF, mS, k, dt):
        self.time = Parameter(0.0)
        p_in = IfPos(T_MAX - self.time, 0.5 * P_MAX * (1 - cos(2 * pi * self.time / T_MAX)), 0.0)
        self.fluid, self.solid = StressHDG(mF, k, MU_F, p_in=p_in), StressHDG(mS, k, MU_S, LAM_S)
        self.F, self.S = Side(self.fluid), Side(self.solid)
        for side in (self.F, self.S):
            side.promote()
        self.k, self.dt, self.t, self.steps = k, dt, 0.0, 0
        self.groups, self.coverage = patches(self.F, self.S, k)
        self._coupling()
        self._factor()
        nF, nS = self.fluid.fes.ndof, self.solid.fes.ndof
        self.uF0, self.aF0 = np.zeros(nF), np.zeros(nF)       # zero data: a_F(0) = 0 exactly
        self.uS0, self.vS0, self.aS0 = np.zeros(nS), np.zeros(nS), np.zeros(nS)
        npt = len(self.xbar)
        self.dbar, self.vbar, self.abar = np.zeros((npt, 3)), np.zeros((npt, 3)), np.zeros((npt, 3))

    def _coupling(self):
        """Matrices of the traction rows (T1) and of the fluid / solid parts of the kinematic rows
        (T2F, T2S); D2 (the kinematic data on the points xbar, point-major) and E (the extended
        solid displacement uhat_S + TP_S at xbar). Columns: fluid dofs, then solid dofs."""
        F, S = self.F, self.S
        nF = self.fluid.fes.ndof
        n = nF + self.solid.fes.ndof
        xp, wp = np.polynomial.legendre.leggauss(self.k + 2)
        xp, wp = 0.5 * (xp + 1), 0.5 * wp
        blocks = {"T1": [], "T2F": [], "T2S": []}
        D2, E, xbars, npt = [], [], [], 0

        def trip(rows, cols, vals):
            Rr = np.broadcast_to(rows[:, None], vals.shape)
            C = np.broadcast_to(cols[None, :], vals.shape)
            return Rr.ravel(), C.ravel(), vals.ravel()

        def path(side, K, x_i, xbar):
            m = xbar - x_i
            return sum(w * side.grad_u_m(K, xbar + eta * (x_i - xbar), m) for eta, w in zip(xp, wp))

        for g in self.groups:
            xbar, nu, xF, xS = g["xbar"], g["nu"], g["xF"], g["xS"]
            Q = len(xbar)
            KF, KS = F.owner[g["beF"]], S.owner[g["beS"]]
            LF, LS = F.layout(KF)[0], S.layout(KS)[0]
            phiF, fdF, uhF = F.facet(g["beF"], xF)
            phiS, fdS, uhS = S.facet(g["beS"], xS)
            colsF, colsS = np.concatenate([LF, fdF]), nF + np.concatenate([LS, fdS])
            sigF, sigS = F.fields(KF, xbar)[0], S.fields(KS, xbar)[0]
            uF, uS = F.fields(KF, xF)[1], S.fields(KS, xS)[1]
            # traction, n_F = -nu, n_S = nu
            opF = np.concatenate([-np.einsum("qcjl,qj->qcl", sigF, nu) - F.tau * uF, F.tau * uhF], axis=2)
            opS = np.concatenate([np.einsum("qcjl,qj->qcl", sigS, nu) - S.tau * uS, S.tau * uhS], axis=2)
            tw = g["wF"][:, None] * phiF
            rowsT1 = fdF.reshape(3, -1)
            for op, cols in ((opF, colsF), (opS, colsS)):
                vals = np.einsum("qi,qcm->cim", tw, op)
                blocks["T1"].append(trip(rowsT1.ravel(), cols, vals.reshape(-1, len(cols))))
            # kinematic
            opF2 = np.concatenate([path(F, KF, xF, xbar), uhF], axis=2)
            opS2 = np.concatenate([path(S, KS, xS, xbar), uhS], axis=2)
            sw = g["wS"][:, None] * phiS
            rowsT2 = nF + fdS.reshape(3, -1)
            for key, op, cols in (("T2F", opF2, colsF), ("T2S", opS2, colsS)):
                vals = np.einsum("qi,qcm->cim", sw, op)
                blocks[key].append(trip(rowsT2.ravel(), cols, vals.reshape(-1, len(cols))))
            pc = npt + np.arange(Q)[:, None] * 3 + np.arange(3)[None, :]
            shape = (3, rowsT2.shape[1], Q)
            D2.append((np.broadcast_to(rowsT2[:, :, None], shape).ravel(),
                       np.broadcast_to(pc.T[:, None, :], shape).ravel(),
                       np.broadcast_to(sw.T[None, :, :], shape).ravel()))
            E.append((np.broadcast_to(pc[:, :, None], opS2.shape).ravel(),
                      np.broadcast_to(colsS[None, None, :], opS2.shape).ravel(), opS2.ravel()))
            xbars.append(xbar)
            npt += Q * 3

        def assemble(parts, shape):
            return sp.csr_matrix((np.concatenate([p[2] for p in parts]),
                                  (np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]))),
                                 shape=shape)

        self.M = {key: assemble(v, (n, n)) for key, v in blocks.items()}
        self.D2, self.E, self.xbar = assemble(D2, (n, npt)), assemble(E, (npt, n)), np.vstack(xbars)

    @staticmethod
    def _global_dofs(fes):
        return np.array([i for i in range(fes.ndof)
                         if fes.CouplingType(i) not in (COUPLING_TYPE.LOCAL_DOF, COUPLING_TYPE.UNUSED_DOF)])

    def _factor(self):
        """Both condensed matrices (Crank-Nicolson fluid, Newmark solid masses), the uhat rows of
        the interface faces replaced by the coupling rows, factorised once (UMFPACK)."""
        dt = self.dt
        self.cdt = BETA / GAMMA * dt
        self.fluid.mass.Set(RHO_F / (0.5 * dt))
        self.solid.mass.Set(RHO_S / (BETA * dt * dt))
        nF, nS = self.fluid.fes.ndof, self.solid.fes.ndof
        blocks = []
        for s in (self.fluid, self.solid):
            with TaskManager():
                s.a.Assemble()
            G_ = self._global_dofs(s.fes)
            r, c, v = s.a.mat.COO()
            A_ = sp.csr_matrix((np.array(v), (np.array(r), np.array(c))), shape=(s.fes.ndof, s.fes.ndof))
            blocks.append((A_[G_][:, G_], G_))
        (SF, GF), (SS, GS) = blocks
        C = (self.M["T1"] + self.cdt * self.M["T2F"] - self.M["T2S"]).tocsr()
        G = np.concatenate([GF, nF + GS])
        Cg = C[G][:, G]
        if Cg.nnz != C.nnz:
            raise RuntimeError("transmission rows touch condensed dofs")
        keep = np.ones(nF + nS)
        for side, off in ((self.F, 0), (self.S, nF)):
            rows = {dof for be, _ in side.faces for dof in side._dofs(side.s.uhat_comp, ElementId(BND, be))}
            keep[off + np.array(sorted(rows))] = 0.0
        keepG = keep[G]
        A = (sp.diags(keepG) @ sp.block_diag([SF, SS], format="csr") + Cg).tocsc()
        free = np.concatenate([self.fluid.free(), nF + self.solid.free()])
        gmap = -np.ones(nF + nS, dtype=int)
        gmap[G] = np.arange(len(G))
        freeG = gmap[free]
        freeG = freeG[freeG >= 0]
        Af = sp.coo_matrix(A[freeG][:, freeG])
        mat = SparseMatrixd.CreateFromCOO(Af.row.astype(int).tolist(), Af.col.astype(int).tolist(),
                                          Af.data.tolist(), Af.shape[0], Af.shape[1])
        with TaskManager():
            self._inv = mat.Inverse(inverse="umfpack")
        self._v, self._w = mat.CreateColVector(), mat.CreateColVector()
        self.A, self.G, self.GF, self.GS, self.keepG, self.freeG = A, G, GF, GS, keepG, freeG
        self.ndof = len(freeG)

    def step(self):
        """One step t -> t + dt."""
        dt, b, g = self.dt, BETA, GAMMA
        t1 = self.t + dt
        self.time.Set(t1)
        self.fluid.hist.vec.FV().NumPy()[:] = RHO_F * (self.uF0 / (0.5 * dt) + self.aF0)
        self.solid.hist.vec.FV().NumPy()[:] = RHO_S * ((self.uS0 + dt * self.vS0) / (b * dt * dt)
                                                       + (0.5 - b) / b * self.aS0)
        h0 = self.dbar + dt * (1 - b / g) * self.vbar + dt * dt * ((0.5 - b) - b * (1 - g) / g) * self.abar
        rhs, xls = [], []
        for s, G_ in ((self.fluid, self.GF), (self.solid, self.GS)):
            with TaskManager():
                s.f.Assemble()
            fc, xl = s.f.vec.CreateVector(), s.f.vec.CreateVector()
            fc.data = s.f.vec + s.a.harmonic_extension_trans * s.f.vec
            xl.data = s.a.inner_solve * s.f.vec
            rhs.append(fc.FV().NumPy()[G_])
            xls.append(xl.FV().NumPy().copy())
        bG = np.concatenate(rhs) * self.keepG - (self.D2 @ h0.ravel())[self.G]
        xg = np.zeros(len(self.G))                            # zero Dirichlet data
        self._v.FV().NumPy()[:] = bG[self.freeG]
        self._w.data = self._inv * self._v
        xg[self.freeG] = self._w.FV().NumPy()
        out = []
        for s, G_, xl, off in ((self.fluid, self.GF, xls[0], 0), (self.solid, self.GS, xls[1], len(self.GF))):
            gf = s.gf
            gf.vec[:] = 0.0
            gf.vec.FV().NumPy()[G_] = xg[off:off + len(G_)]
            gf.vec.data += s.a.harmonic_extension * gf.vec
            gf.vec.FV().NumPy()[:] += xl
            out.append(gf.vec.FV().NumPy().copy())
        uF1, uS1 = out
        self.aF0 = (uF1 - self.uF0) / (0.5 * dt) - self.aF0
        self.uF0 = uF1
        aS1 = (uS1 - self.uS0 - dt * self.vS0) / (b * dt * dt) - (0.5 - b) / b * self.aS0
        self.vS0 = self.vS0 + dt * ((1 - g) * self.aS0 + g * aS1)
        self.aS0, self.uS0 = aS1, uS1
        d1 = (self.E @ np.concatenate(out)).reshape(self.dbar.shape)
        a1 = (d1 - self.dbar - dt * self.vbar) / (b * dt * dt) - (0.5 - b) / b * self.abar
        self.vbar = self.vbar + dt * ((1 - g) * self.abar + g * a1)
        self.abar, self.dbar = a1, d1
        self.t, self.steps = t1, self.steps + 1


# ---- output (ngsolve-tpm meddahi_ex3.py: sample, sample_ring, sample_sigma, write_vtk) ---------

def von_mises(sigma):
    s = sigma - Trace(sigma) / 3 * Id(3)
    return sqrt(1.5 * InnerProduct(s, s))


def sample(run, length=L, n=201):
    """On the axis (x, 0, 0): pressure, |u_F|, u_F,x; on (x, 0.55, 0) in the wall: u_y and the von
    Mises stress; the solid displacement on the lines r = 0.55 at 0, 90, 180, 270 degrees
    (n, 4, 3); the transferred solid displacement u_y at the points xbar with |theta| < 0.08."""
    mF, mS = run.fluid.mesh, run.solid.mesh
    xs = np.linspace(1e-6, length - 1e-6, n)
    ptsF = mF(xs, np.zeros(n), np.zeros(n))
    ptsS = mS(xs, 0.55 * np.ones(n), np.zeros(n))
    out = dict(x=xs, pressure=np.array(run.fluid.pressure(ptsF)).ravel(),
               speed=np.array(Norm(run.fluid.u)(ptsF)).ravel(),
               ux=np.array(run.fluid.u(ptsF)).reshape(n, 3)[:, 0],
               uy=np.array(run.solid.u(ptsS)).reshape(n, 3)[:, 1],
               von_mises=np.array(von_mises(run.solid.sigma)(ptsS)).ravel())
    ring = []
    for th in (0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi):
        pts = mS(xs, 0.55 * np.cos(th) * np.ones(n), 0.55 * np.sin(th) * np.ones(n))
        ring.append(np.array(run.solid.u(pts)).reshape(n, 3))
    out["u_ring"] = np.stack(ring, axis=1)
    P = run.xbar
    sel = np.abs(np.arctan2(P[:, 2], P[:, 1])) < 0.08
    order = np.argsort(P[sel, 0])
    out["x_sigma"], out["uy_sigma"] = P[sel, 0][order], run.dbar[sel, 1][order]
    return out


def write_vtk(run, out, tag):
    k = run.k
    uF, uS, s = run.fluid.u, run.solid.u, run.solid.sigma
    VTKOutput(run.fluid.mesh, coefs=[uF, Norm(uF), run.fluid.pressure], names=["velocity", "speed", "pressure"],
              filename=os.path.join(out, f"fluid_{tag}"), subdivision=max(k - 1, 0)).Do()
    VTKOutput(run.solid.mesh, coefs=[uS, Norm(uS), von_mises(s), von_mises(0.5 * (s + s.trans)),
                                     Norm(0.5 * (s - s.trans))],
              names=["displacement", "displacement_magnitude", "von_mises", "von_mises_sym", "skew_norm"],
              filename=os.path.join(out, f"solid_{tag}"), subdivision=max(k - 1, 0)).Do()


def main():
    p = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    p.add_argument("--order", type=int, default=2)
    p.add_argument("--h", type=float, default=0.25, help="fluid mesh size (default 0.25)")
    p.add_argument("--h-solid", type=float, default=0.18, help="solid mesh size (default 0.18)")
    p.add_argument("--dt", type=float, default=1e-4)
    p.add_argument("--T", type=float, default=0.012)
    p.add_argument("--steps", type=int, default=None, help="stop after this many steps (smoke test)")
    p.add_argument("--vtk", action="store_true", help="write VTK fields at the output times")
    p.add_argument("--out", default="results_hemodynamics_3d")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    mF, mS = tube_meshes(a.h, a.h_solid)
    mF.ngmesh.Save(os.path.join(a.out, "fluid_mesh.vol.gz"))
    mS.ngmesh.Save(os.path.join(a.out, "solid_mesh.vol.gz"))
    run = TubeFSI(mF, mS, a.order, a.dt)
    print(f"k = {a.order}, h = {a.h}, h_S = {a.h_solid}, dt = {a.dt}: fluid {mF.ne} tets, solid {mS.ne} tets, "
          f"{run.ndof} global unknowns, min coverage {run.coverage.min():.12f}; setup {time.time() - t0:.0f} s",
          flush=True)
    snaps = {round(s / a.dt) for s in SNAPSHOT_TIMES}
    nsteps = round(a.T / a.dt) if a.steps is None else a.steps
    for n in range(1, nsteps + 1):
        ts = time.time()
        run.step()
        if n <= 3 or n % 10 == 0:
            print(f"step {n}: t = {run.t:.4e}, {time.time() - ts:.1f} s", flush=True)
        if n in snaps:
            s = sample(run)
            np.savez(os.path.join(a.out, f"ex3_k{a.order}_h{a.h}_t{run.t:.3f}.npz"), **s,
                     dofs_fluid=run.fluid.gf.vec.FV().NumPy().copy(), dofs_solid=run.solid.gf.vec.FV().NumPy().copy())
            print(f"  t = {run.t:.3f}: max pressure on axis {s['pressure'].max():.3e}, max |u_y| at r = 0.55 "
                  f"{np.abs(s['uy']).max():.3e}, max |u_F| on axis {s['speed'].max():.3e}, max von Mises at "
                  f"r = 0.55 {s['von_mises'].max():.3e}", flush=True)
            if a.vtk:
                write_vtk(run, a.out, f"step{n:04d}")
    print(f"total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
