"""Geometric remedies for the growth of the preprint elastodynamics (elastodynamics.py) on
immersed meshes (gap O(h)). The formulation is untouched: only the computational domain D_h
(hence Gamma_h and the transfer paths) changes.

Diagnosis (HDG/reports/elastodynamics-kidney/spectrum): the growth is one real eigenvalue of
the semi-discrete generator, localised on one element of D_h at a face of Gamma_h whose
quasi-normal paths leave far off the face normal and end about one element height sideways
(offset R sin(theta) >= 1, R = ell/height).

probe(): the largest growth rate log|mu|/dt of one step (dt = 0.01) via ARPACK on the Cayley
map of elastodynamics_spectrum.py, for a given D_h.
"""
import numpy as np
from ngsolve import BitArray

import elastodynamics_spectrum as es
from elasticity_tpm import prune, _project, _teeth, _keep_largest_component, _remove
from netgen.meshing import MeshPoint, Pnt, PointId
from ngsolve import Mesh, VOL
from ngstpm import boundary_facets, transfer_paths
from ngstpm.snapping import (_arrays, _edges, _face_max, _gamma_h_faces, _grad_np, _quality,  # noqa: F401
                             _star, check, h_kappa, inset, mesh_snapping, smooth, snap_closest)


def offsets(mesh, phi, D, npts=5):
    """Per face of Gamma_h: (facet, element of D, R_e = max ell/height, max angle (deg) between
    path and face normal, max offset ell sin(theta)/height)."""
    p = transfer_paths(mesh, phi, D)
    gamma = boundary_facets(mesh, D)[0]
    t = 0.5 * (np.polynomial.legendre.leggauss(npts)[0] + 1)
    rows = []
    for e in mesh.facets:
        if not gamma[e.nr]:
            continue
        K = next(el for el in e.elements if D[el.nr])
        A, B = (np.array(mesh[v].point) for v in e.vertices)
        trafo = mesh.GetTrafo(K)
        p0, p1, p2 = (np.array(trafo(*xi).point) for xi in ((0, 0), (1, 0), (0, 1)))
        Mt = np.column_stack((p1 - p0, p2 - p0))
        le = np.linalg.norm(B - A)
        height = abs(np.linalg.det(Mt)) / le
        nrm = np.array([B[1] - A[1], A[0] - B[0]]) / le
        R = th = off = 0.0
        for s in t:
            mp = trafo(*np.linalg.solve(Mt, A + s * (B - A) - p0))
            ell, sg = abs(p.ell(mp)), np.array(p.sigma(mp))
            c = min(1.0, abs(sg @ nrm) / np.linalg.norm(sg))
            R, th = max(R, ell / height), max(th, np.degrees(np.arccos(c)))
            off = max(off, ell * np.sqrt(1 - c * c) / height)
        rows.append((e.nr, K.nr, R, th, off))
    return np.array(rows)


def prune_offset(mesh, phi, D, cmax, angle=45):
    """D without the elements whose faces of Gamma_h have offset > cmax, after the prune of
    elasticity_tpm (angle filter, teeth, largest component); all to a fixed point."""
    D = prune(mesh, phi, D, angle) if angle is not None else BitArray(D)
    while True:
        n = D.NumSet()
        bad = {int(r[1]) for r in offsets(mesh, phi, D) if r[4] > cmax}
        _remove(D, bad)
        while _remove(D, _teeth(mesh, D)):
            pass
        _keep_largest_component(mesh, D)
        if D.NumSet() == n:
            return D


def snap(mesh, phi, D, alpha=1.0, min_angle=10.0, inside=1e-6, halvings=8):
    """Move every vertex of Gamma_h the fraction alpha of the way to its projection onto Gamma
    (Newton along grad phi), stopping short by the relative amount inside so that it stays in
    Omega (D_h is unchanged). A vertex whose move would invert an element of the background
    mesh or bring its minimum angle below min(min_angle, the angle before) has its alpha halved,
    up to halvings times (then it stays). The mesh is modified in place; returns (the new
    Mesh, the realised fraction per moved vertex)."""
    gamma = boundary_facets(mesh, D)[0]
    verts = sorted({v.nr for e in mesh.facets if gamma[e.nr] for v in e.vertices})
    P0 = np.array([mesh[v].point for v in mesh.vertices])
    tris = np.array([[v.nr for v in el.vertices] for el in mesh.Elements(VOL)])
    area0, ang0 = _quality(P0, tris)
    sgn = np.sign(area0)
    target = {v: _project(phi, P0[v]) for v in verts}
    frac = {v: alpha * (1 - inside) for v in verts}
    star = {v: np.flatnonzero((tris == v).any(1)) for v in verts}
    for _ in range(halvings + 1):
        P = P0.copy()
        for v in verts:
            P[v] = P0[v] + frac[v] * (target[v] - P0[v])
        area, ang = _quality(P, tris)
        bad = (sgn * area <= 0) | (ang < np.minimum(min_angle, ang0) - 1e-12)
        culprits = [v for v in verts if frac[v] > 0 and bad[star[v]].any()]
        if not culprits:
            break
        for v in culprits:
            frac[v] = frac[v] / 2 if _ < halvings else 0.0
    pts = mesh.ngmesh.Points()
    for v in verts:
        pts[PointId(v + 1)] = MeshPoint(Pnt(P[v][0], P[v][1], 0))
    return Mesh(mesh.ngmesh), np.array([frac[v] for v in verts])


def probe(form, mesh, k, phi, D, dt=0.01, nev=6, maxiter=300):
    """Largest log|mu|/dt over the accepted eigenpairs of one step (and the lambda there)."""
    r = es.build(form, mesh, k, dt, phi, D, ".*")
    C = es.Cayley(r)
    mu, lam, Z = es.top_modes(C, nev=nev, maxiter=maxiter)
    K, M = es.matrices(r)
    ok = []
    for j in range(len(lam)):
        x = C.full(Z[:, j], lam[j])
        if abs(lam[j]) < 1e8 / dt and es.residual(K, M, x, lam[j], C.disp, C.ifree) < es.RESID:
            ok.append(j)
    if not ok:
        return float("nan"), complex("nan")
    rates = np.log(np.abs(mu[ok])) / dt
    j = ok[int(np.argmax(rates))]
    return float(rates.max()), complex(lam[j])


def load_mesh(spec, L=1.3):
    """A background mesh: "structured:h" is the structured grid of (-L, L)^2 with 2L/h cells per
    side, every diagonal "/" (built here: saving it crashes netgen); otherwise a .vol(.gz) file."""
    if spec.startswith("structured:"):
        from ngsolve.meshes import MakeStructured2DMesh
        N = round(2 * L / float(spec.split(":")[1]))
        return MakeStructured2DMesh(quads=False, nx=N, ny=N, mapping=lambda x, y: (2 * L * x - L, 2 * L * y - L))
    return Mesh(spec)


def domain(case, mesh, variant):
    """phi and D_h of a variant: "unpruned", "pruned" (elasticity_tpm.prune) or "offset:c"
    (prune_offset with cmax = c)."""
    phi, D, _ = es.setting(case, mesh, False)
    if variant == "unpruned":
        return phi, D
    if variant == "pruned":
        return phi, prune(mesh, phi, D)
    name, c = variant.split(":")
    if name == "offset":
        return phi, prune_offset(mesh, phi, D, float(c))
    raise ValueError(variant)


def snapped(case, mesh, variant):
    """(mesh, phi, D) of a snapping variant "snap:alpha" (from the unpruned D_h) or "psnap:alpha"
    (from the pruned one), "closest:angle" (snap_closest), "pclosest:angle" (then pruned),
    "sclosest:angle" (snap_closest, then smooth), "tclosest:angle" (snap_closest, then inset:
    Gamma_h inside Omega), "tsclosest:angle" (snap_closest, inset, then smooth, which keeps the
    inset vertices at their depth and Gamma_h inside Omega, and repairs the angles the inset
    cost; this order since 54f2645, before it was snap_closest, smooth, then inset); other
    variants as domain() on the unchanged mesh. The mesh carries off_gamma, the vertices of
    Gamma_h allowed off Gamma (empty but for the closest variants), for check(), and h_kappa
    (h_kappa() after the snap; None but for the closest variants). The closest variants warn
    when h kappa_max > 0.75: the min angle >= 30 degrees of D_h is claimed only below (measured:
    every kidney mesh with h kappa_max <= 0.75 passes; 22.7 degrees at 1.07)."""
    name, _, c = variant.partition(":")
    if name in ("closest", "pclosest", "sclosest", "tclosest", "tsclosest"):
        mesh, _ = mesh_snapping(mesh, es.EXAMPLES[es.CASES[case]], min_angle=float(c) if c else 10.0,
                                do_inset=name in ("tclosest", "tsclosest"),
                                do_smooth=name in ("sclosest", "tsclosest"))
        return (mesh, *domain(case, mesh, "pruned" if name == "pclosest" else "unpruned"))
    if name not in ("snap", "psnap"):
        mesh.off_gamma, mesh.h_kappa = [], None
        return (mesh, *domain(case, mesh, variant))
    phi, D = domain(case, mesh, "pruned" if name == "psnap" else "unpruned")
    mesh, frac = snap(mesh, phi, D, float(c))
    print(f"snap: {len(frac)} vertices, fraction min/median {frac.min():.3f}/{np.median(frac):.3f}, "
          f"{(frac < float(c) * 0.99).sum()} reduced", flush=True)
    mesh.off_gamma, mesh.h_kappa = [], None
    return mesh, phi, D


if __name__ == "__main__":
    import argparse
    import time
    from scipy.io import savemat
    ap = argparse.ArgumentParser()
    ap.add_argument("--case"), ap.add_argument("--mesh"), ap.add_argument("--form")
    ap.add_argument("--k", type=int), ap.add_argument("--variant"), ap.add_argument("--out")
    ap.add_argument("--dt", type=float, default=0.01)
    a = ap.parse_args()
    mesh, phi, D = snapped(a.case, load_mesh(a.mesh), a.variant)
    off = offsets(mesh, phi, D)
    t0 = time.time()
    rate, lam = probe(a.form, mesh, a.k, phi, D, a.dt)
    res = dict(case=a.case, mesh=a.mesh, form=a.form, k=a.k, variant=a.variant, dt=a.dt, nD=D.NumSet(),
               D=np.array([D[i] for i in range(mesh.ne)], dtype=int), offsets=off,
               offsets_columns="facet, element, R_e, max path-normal angle (deg), max offset",
               rate=rate, lam=lam, seconds=time.time() - t0)
    print(f"{a.case} {a.form} k={a.k} {a.variant}: nD={D.NumSet()} maxR={off[:, 2].max():.3f} "
          f"maxangle={off[:, 3].max():.1f} maxoffset={off[:, 4].max():.3f} rate={rate:.4g} lam={lam:.5g} "
          f"({res['seconds']:.0f}s)", flush=True)
    if a.out:
        savemat(a.out, res, do_compression=True)
