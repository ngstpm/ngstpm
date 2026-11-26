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
from elasticity_tpm import EXAMPLES, prune, _teeth, _keep_largest_component, _remove
from ngstpm import boundary_facets, transfer_paths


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


def domain(case, mesh, variant):
    """phi and D_h of a variant: "unpruned", "pruned" (elasticity_tpm.prune) or "offset:c"
    (prune_offset with cmax = c)."""
    phi, D, _ = es.setting(case, mesh, False)
    if variant == "unpruned":
        return phi, D
    if variant == "pruned":
        return phi, prune(mesh, phi, D)
    return phi, prune_offset(mesh, phi, D, float(variant.split(":")[1]))


if __name__ == "__main__":
    import argparse
    import time
    from ngsolve import Mesh
    from scipy.io import savemat
    ap = argparse.ArgumentParser()
    ap.add_argument("--case"), ap.add_argument("--mesh"), ap.add_argument("--form")
    ap.add_argument("--k", type=int), ap.add_argument("--variant"), ap.add_argument("--out")
    ap.add_argument("--dt", type=float, default=0.01)
    a = ap.parse_args()
    mesh = Mesh(a.mesh)
    phi, D = domain(a.case, mesh, a.variant)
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
