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
import warnings

import numpy as np
from ngsolve import BitArray

import elastodynamics_spectrum as es
from elasticity_tpm import prune, _project, _teeth, _keep_largest_component, _remove
from netgen.meshing import MeshPoint, Pnt, PointId
from ngsolve import Mesh, VOL
from ngstpm import boundary_facets, transfer_paths, unfitted_domain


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


def _quality(P, tris):
    """Signed areas and minimum angles (deg) of the triangles tris (vertex index triples) of P."""
    a, b, c = P[tris[:, 0]], P[tris[:, 1]], P[tris[:, 2]]
    u, v = b - a, c - a
    area = 0.5 * (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
    ang = []
    for p, q, r in ((a, b, c), (b, c, a), (c, a, b)):
        x, y = q - p, r - p
        ang.append(np.degrees(np.arccos(np.clip((x * y).sum(1) / np.linalg.norm(x, axis=1) / np.linalg.norm(y, axis=1), -1, 1))))
    return area, np.min(ang, axis=0)


def _arrays(mesh):
    """(vertex coordinates (N, 2), a copy; vertex index triples of the elements (E, 3))."""
    return (mesh.ngmesh.Coordinates().copy(),
            mesh.ngmesh.Elements2D().NumPy()["nodes"][:, :3].astype(int) - 1)


def _edges(tris):
    """The edges of the mesh as sorted vertex pairs (unique, lexicographic)."""
    return np.unique(np.sort(tris[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)


def _star(tris, n):
    """star(v): the elements containing the vertex v (ascending), v < n (CSR by one argsort)."""
    order = np.argsort(tris.ravel(), kind="stable")
    ptr = np.searchsorted(tris.ravel()[order], np.arange(n + 1))
    elems = order // 3
    return lambda v: elems[ptr[v]:ptr[v + 1]]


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


def snap_closest(mesh, phi, min_angle=10.0, inside=1e-8, rounds=20):
    """Snap-to-closest on the background mesh: on every edge cut by Gamma (phi changes sign)
    the endpoint nearer to Gamma moves onto Gamma (its Newton projection along grad phi), then
    inside = an absolute distance into Omega, so that it counts as a vertex of D_h. A move
    that would invert an element or bring its minimum angle below min(min_angle, the angle
    before) is undone (the largest move of the element first), and the other endpoint of the
    edge is tried. Vertices with |phi| <= inside (exactly on Gamma, e.g. lattice points of a
    circle on a structured grid) are shifted inside as well. D_h of the new mesh (all vertices with phi < 0) then has every vertex of
    Gamma_h on Gamma up to inside, unless a move was refused. The mesh is modified in place;
    returns (the new Mesh, number of snapped vertices, number refused); the new Mesh carries
    the refused cut edges (vertex pairs) as refused_edges."""
    P0, tris = _arrays(mesh)
    area0, ang0 = _quality(P0, tris)
    sgn = np.sign(area0)
    val = np.asarray(phi(P0[:, 0], P0[:, 1]), dtype=float)
    on = set(np.flatnonzero(np.abs(val) <= inside).tolist())  # already on Gamma: shifted inside below
    E = _edges(tris)
    E = E[(val[E[:, 0]] * val[E[:, 1]] < 0) & ~np.isin(E, list(on)).any(1)]
    cut = [tuple(e) for e in E.tolist()]
    ends = sorted({v for e in cut for v in e} | on)
    target, dist = {}, {}
    for v in ends:
        T = _project(phi, P0[v])
        g = T - P0[v]
        n = np.array(_grad_np(phi, T))
        target[v] = T - inside * n / np.linalg.norm(n)
        dist[v] = np.linalg.norm(g)
    choice = {e: min(e, key=dist.get) for e in cut}
    tried = {e: {choice[e]} for e in cut}
    refused = []
    for _ in range(rounds):
        moved = set(choice.values()) | on
        P = P0.copy()
        for v in moved:
            P[v] = target[v]
        area, ang = _quality(P, tris)
        bad = np.flatnonzero((sgn * area <= 0) | (ang < np.minimum(min_angle, ang0) - 1e-12))
        if not len(bad):
            break
        undo = set()
        for t in bad:
            cand = [v for v in tris[t] if v in moved]
            if cand:
                undo.add(max(cand, key=lambda v: np.linalg.norm(target[v] - P0[v])))
        for e in cut:
            if choice[e] in undo:
                other = e[0] if choice[e] == e[1] else e[1]
                if other not in tried[e]:
                    tried[e].add(other)
                    choice[e] = other
                else:
                    choice[e] = None
                    refused.append(e)
        choice = {e: v for e, v in choice.items() if v is not None}
        tried = {e: tried[e] for e in choice}
    C = mesh.ngmesh.Coordinates()
    for v in set(choice.values()) | on:
        C[v] = target[v]
    new = Mesh(mesh.ngmesh)
    new.refused_edges = refused
    return new, len(set(choice.values()) | on), len(refused)


def smooth(mesh, phi, P0, rings=2, sweeps=30, steps=(1.0, 0.5, 0.25), pattern=(0.3, 0.1, 0.03),
           inside=1e-8):
    """Smart Laplacian smoothing around a snapped mesh: the vertices within `rings` edges of a
    vertex moved by the snap (positions P0 before it), and not moved themselves, go towards the
    centroid of their neighbours (the fractions `steps` of the way are tried) when that raises
    the minimum angle of the elements of D_h in their star (no element may invert); the sign of phi at the vertex is kept, so D_h, Gamma_h and
    the snapped vertices are unchanged. The snapped vertices themselves slide along Gamma: their
    candidate is the projection onto Gamma (then back into Omega by the larger of inside and the
    vertex's Euclidean distance to its projection onto Gamma, not its phi, so that a tucked
    vertex stays tucked) of the step towards the
    centroid, so that two snapped vertices bunched together spread out; a slide may not push a
    face of Gamma_h further outside Omega than before smoothing (nor may any other vertex of Gamma_h) (on concave parts of Gamma a longer
    chord bulges out, and a bulging face drove a growing mode on the structured kidney). Besides the centroid
    steps, a pattern search is tried: the fractions `pattern` of the mean neighbour distance
    along the tangent of Gamma (snapped vertices) or in 8 directions (the others). Gauss-Seidel sweeps
    until no vertex moves, at most `sweeps` of them (a cap: the smoother usually does not
    converge before it). The mesh is modified in place; returns (the new Mesh, number of
    smoothed vertices)."""
    P, tris = _arrays(mesh)
    sgn = np.sign(_quality(P0, tris)[0])
    snapped = set(np.flatnonzero(np.linalg.norm(P - P0, axis=1) > 0).tolist())
    E = _edges(tris)
    E2 = np.vstack((E, E[:, ::-1]))
    E2 = E2[np.lexsort((E2[:, 1], E2[:, 0]))]
    ptr = np.searchsorted(E2[:, 0], np.arange(len(P) + 1))
    nbr = [E2[ptr[v]:ptr[v + 1], 1] for v in range(len(P))]  # sorted neighbours
    bnd = set(np.unique(mesh.ngmesh.Elements1D().NumPy()["nodes"][:, :2] - 1).tolist())
    free, front = set(), set(snapped)
    for _ in range(rings):
        front = {w for v in front for w in nbr[v].tolist()} - snapped - free - bnd
        free |= front
    free -= snapped
    movable = free | (snapped - bnd)
    star = _star(tris, len(P))
    val = np.asarray(phi(P[:, 0], P[:, 1]), dtype=float)
    side = np.sign(val)

    # depth: the Euclidean distance of v to its projection onto Gamma (not its phi: the kidney phi is no distance)
    depth = {v: max(inside, np.linalg.norm(P[v] - _project(phi, P[v]))) for v in snapped}

    def onto_gamma(Y, v):  # onto Gamma, then back inside Omega by the depth of v (tucked: kept)
        T = _project(phi, Y)
        n = np.array(_grad_np(phi, T))
        return T - depth[v] * n / np.linalg.norm(n)

    inD = (val < 0)[tris].all(1)  # unchanged: the signs are kept
    movable = {v for v in movable if inD[star(v)].any()}  # no element of D_h: never moves
    G = _gamma_h_faces(tris, inD)
    capG = np.maximum(0.0, _face_max(phi, P[G[:, 0]], P[G[:, 1]]))  # bulge after the tuck (tsclosest)
    faces = {v: np.flatnonzero((G == v).any(1)) for v in movable}  # rows of G at v

    def worst_all(v, X):
        """worst(v, X[k]) for every row of X (K, 2): the min angle over the elements of D_h in
        the star of v moved to X[k], -1 if an element inverts or a face of Gamma_h at v bulges."""
        st = star(v)
        T = tris[st]
        C = np.broadcast_to(P[T], (len(X), *T.shape, 2)).copy()  # (K, T, 3, 2)
        C[:, T == v] = X[:, None]
        a, b, c = C[:, :, 0], C[:, :, 1], C[:, :, 2]
        u, w = b - a, c - a
        area = 0.5 * (u[..., 0] * w[..., 1] - u[..., 1] * w[..., 0])
        ang = []
        for p, q, r in ((a, b, c), (b, c, a), (c, a, b)):
            x, y = q - p, r - p
            ang.append(np.degrees(np.arccos(np.clip((x * y).sum(-1) / np.sqrt((x * x).sum(-1))
                                                     / np.sqrt((y * y).sum(-1)), -1, 1))))
        ang = np.min(ang, axis=0)[:, inD[st]]
        out = ang.min(1) if ang.shape[1] else np.full(len(X), 90.0)
        out[~(sgn[st] * area > 0).all(1)] = -1.0
        if len(faces[v]):
            E = G[faces[v]]  # (F, 2)
            A = np.broadcast_to(P[E[:, 0]], (len(X), len(E), 2)).copy()
            B = np.broadcast_to(P[E[:, 1]], (len(X), len(E), 2)).copy()
            A[:, E[:, 0] == v], B[:, E[:, 1] == v] = X[:, None], X[:, None]
            m = np.maximum(0.0, _face_max(phi, A, B))  # (K, F)
            out[(m > capG[faces[v]] + 1e-12).any(1)] = -1.0
        return out

    done = set()
    moved = np.zeros(len(P), dtype=int)  # the tick of the last move of each vertex
    seen = np.full(len(P), -1)           # the tick of the last visit
    tick = 0
    for _ in range(sweeps):
        changed = False
        for v in sorted(movable):
            if max(moved[v], moved[nbr[v]].max()) <= seen[v]:
                continue  # its star is as at the last visit, where v did not move
            seen[v] = tick
            nb = P[nbr[v]]
            r = np.linalg.norm(nb - P[v], axis=1).mean()
            if v in snapped:  # slide along the tangent of Gamma
                n = np.array(_grad_np(phi, P[v]))
                dirs = [np.array([-n[1], n[0]]) / np.linalg.norm(n)]
                dirs.append(-dirs[0])
            else:
                dirs = [np.array([np.cos(a), np.sin(a)]) for a in np.arange(8) * np.pi / 4]
            cands = [P[v] + s * (nb.mean(0) - P[v]) for s in steps]
            cands += [P[v] + s * r * d for s in pattern for d in dirs]
            if v in snapped:
                cands = [onto_gamma(Y, v) for Y in cands]
            Y = np.array([P[v]] + cands)
            q = worst_all(v, Y)
            ok = np.sign(phi(Y[:, 0], Y[:, 1])) == side[v]
            best, X = q[0], None
            for k in range(1, len(Y)):
                if q[k] > best + 1e-9 and ok[k]:
                    best, X = q[k], Y[k]
            if X is not None:
                P[v] = X
                done.add(v)
                changed = True
                tick += 1
                moved[v] = tick
        if not changed:
            break
    mesh.ngmesh.Coordinates()[:] = P
    return Mesh(mesh.ngmesh.Copy()), len(done)  # a fresh copy: no stale point-search tree


def tuck(mesh, phi, factor=1.5, rounds=5, npts=17, inside=1e-8):
    """Pull Gamma_h inside Omega: on a concave part of Gamma the chord between two vertices on
    Gamma lies outside Omega, and a face of Gamma_h outside Omega carried a real generator
    eigenvalue (structured kidney h = 0.1, k = 3: lambda 426, all energy on that element, with
    R = 0.18). Both endpoints of a face with max phi = b > 0 on it move the distance
    (factor * b + inside) / |grad phi| inward along grad phi (phi is not a distance: on the
    kidney |grad phi| runs from 0.45 to 3.4 on Gamma; inside: so that a face at b ~ roundoff
    does not outlast the rounds), for up to `rounds` rounds, until no face of Gamma_h has
    phi > 0. A move that would invert an element or change the sign of phi at the vertex is
    undone, so no element inverts and D_h is unchanged. Warns if Gamma_h is still outside Omega
    after the rounds. D_h = {phi < 0 at all vertices}. The mesh is modified in place; returns
    (the new Mesh, the max phi on Gamma_h after, the number of moved vertices, the number of
    inverted elements)."""
    P, tris = _arrays(mesh)
    F = _gamma_h_faces(tris, (np.asarray(phi(P[:, 0], P[:, 1])) < 0)[tris].all(1))
    sgn = np.sign(_quality(P, tris)[0])

    def bulge():  # max phi on each face of Gamma_h
        return _face_max(phi, P[F[:, 0]], P[F[:, 1]], npts)

    moved = np.zeros(len(P), dtype=bool)
    for _ in range(rounds):
        m = bulge()
        need = np.zeros(len(P))
        for j in (0, 1):
            np.maximum.at(need, F[m > 0, j], factor * m[m > 0] + inside)
        V = np.flatnonzero(need > 0)
        if not len(V):
            break
        x, y, d = P[V, 0], P[V, 1], 1e-7  # grad phi as _grad_np
        n = np.column_stack(((phi(x + d, y) - phi(x - d, y)) / (2 * d), (phi(x, y + d) - phi(x, y - d)) / (2 * d)))
        Q = P.copy()
        Q[V] = P[V] - need[V, None] * n / (n * n).sum(1)[:, None]  # (need / |n|) n / |n|
        while len(V):  # undo the moves that invert an element or change a sign of phi
            bad = np.intersect1d(tris[sgn * _quality(Q, tris)[0] <= 0].ravel(), V)
            flip = V[np.sign(phi(Q[V, 0], Q[V, 1])) != np.sign(phi(P[V, 0], P[V, 1]))]
            bad = np.union1d(bad, flip)
            if not len(bad):
                break
            Q[bad] = P[bad]
            V = np.setdiff1d(V, bad)
        if not len(V):
            break
        P = Q
        moved[V] = True
    b = float(bulge().max())
    if b > 0:
        warnings.warn(f"tuck: Gamma_h is outside Omega after {rounds} rounds (max phi {b:.1e})")
    inverted = int((sgn * _quality(P, tris)[0] <= 0).sum())
    mesh.ngmesh.Coordinates()[:] = P
    return Mesh(mesh.ngmesh.Copy()), b, int(moved.sum()), inverted


def check(mesh, phi, exempt=(), npts=17):
    """Acceptance numbers of a mesh for D_h = {phi < 0 at all vertices}: (number of inverted
    elements, min angle (deg) over D_h, max phi on the faces of Gamma_h (_face_max), max |phi| at
    the vertices of Gamma_h not in exempt, max |phi| at all of them). exempt: vertices allowed
    off Gamma (snapped() sets mesh.off_gamma: tucked vertices and those of refused cut edges)."""
    P = mesh.ngmesh.Coordinates()[:, :2].copy()
    tris = mesh.ngmesh.Elements2D().NumPy()["nodes"][:, :3].astype(int) - 1
    area, ang = _quality(P, tris)
    inverted = int((np.sign(area) != np.sign(np.median(area))).sum() + (area == 0).sum())
    val = np.asarray(phi(P[:, 0], P[:, 1]), dtype=float)
    inD = (val[tris] < 0).all(1)
    F = _gamma_h_faces(tris, inD)
    bulge = float(_face_max(phi, P[F[:, 0]], P[F[:, 1]], npts).max())
    V = np.unique(F)
    on = np.setdiff1d(V, np.asarray(list(exempt), dtype=int))
    return (inverted, float(ang[inD].min()), bulge, float(np.abs(val[on]).max()) if len(on) else 0.0,
            float(np.abs(val[V]).max()))


def _face_max(phi, A, B, npts=17, iters=30):
    """The max of phi on each segment [A, B] (A, B: arrays (..., 2); returns shape A.shape[:-1]):
    the max over npts equispaced samples, refined by a golden-section search on the two sample
    intervals around the best sample (17 samples alone miss a bulge of 3e-6 on the structured
    kidney h = 0.1). The value is attained on the segment, so it never exceeds the true max."""
    shape = A.shape[:-1]
    A, B = A.reshape(-1, 2), B.reshape(-1, 2)
    D = B - A

    def f(t):
        return np.asarray(phi(A[:, 0] + t * D[:, 0], A[:, 1] + t * D[:, 1]), dtype=float)

    s = np.linspace(0, 1, npts)
    X = A[:, None] + s[None, :, None] * D[:, None]
    v = np.asarray(phi(X[..., 0], X[..., 1]), dtype=float).reshape(len(A), npts)
    i = v.argmax(1)
    best = v[np.arange(len(A)), i]
    lo, hi = s[np.maximum(i - 1, 0)], s[np.minimum(i + 1, npts - 1)]
    r = (np.sqrt(5) - 1) / 2
    c, d = hi - r * (hi - lo), lo + r * (hi - lo)
    fc, fd = f(c), f(d)
    for _ in range(iters):
        best = np.maximum(best, np.maximum(fc, fd))
        left = fc > fd  # the max is in [lo, d]: d <- c, new c; else c <- d, new d
        hi, lo = np.where(left, d, hi), np.where(left, lo, c)
        x = np.where(left, hi - r * (hi - lo), lo + r * (hi - lo))
        fx = f(x)
        c, d = np.where(left, x, d), np.where(left, c, x)
        fc, fd = np.where(left, fx, fd), np.where(left, fc, fx)
    best = np.maximum(best, np.maximum(fc, fd))
    return best.reshape(shape)


def _gamma_h_faces(tris, inD):
    """The faces of Gamma_h (sorted vertex pairs): edges of exactly one element of D_h."""
    e = np.sort(tris[inD][:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    e, c = np.unique(e, axis=0, return_counts=True)
    return e[c == 1]


def h_kappa(mesh, phi, d=1e-4):
    """(h kappa_max, h, kappa_max) for D_h = {phi < 0 at all vertices}: kappa_max the largest
    curvature |div(grad phi / |grad phi|)| of the level sets of phi at the vertices of Gamma_h
    (central differences of step d), h the median edge length of the elements of D_h at
    Gamma_h (the nominal mesh size there; the 0.75 bound of snapped() was measured with it)."""
    P, tris = _arrays(mesh)
    inD = (np.asarray(phi(P[:, 0], P[:, 1]))[tris] < 0).all(1)
    V = np.unique(_gamma_h_faces(tris, inD))
    x, y = P[V, 0], P[V, 1]

    def f(a, b):
        return np.asarray(phi(x + a, y + b), dtype=float)

    f0 = f(0, 0)
    px, py = (f(d, 0) - f(-d, 0)) / (2 * d), (f(0, d) - f(0, -d)) / (2 * d)
    pxx, pyy = (f(d, 0) - 2 * f0 + f(-d, 0)) / d**2, (f(0, d) - 2 * f0 + f(0, -d)) / d**2
    pxy = (f(d, d) - f(d, -d) - f(-d, d) + f(-d, -d)) / (4 * d * d)
    kappa = float(np.max(np.abs(pxx * py**2 - 2 * px * py * pxy + pyy * px**2) / (px**2 + py**2)**1.5))
    T = tris[inD & np.isin(tris, V).any(1)]
    h = float(np.median(np.linalg.norm(P[T] - P[T[:, [1, 2, 0]]], axis=2)))
    return h * kappa, h, kappa


def _grad_np(phi, X, d=1e-7):
    return [(phi(X[0] + d, X[1]) - phi(X[0] - d, X[1])) / (2 * d),
            (phi(X[0], X[1] + d) - phi(X[0], X[1] - d)) / (2 * d)]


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


def mesh_snapping(mesh, phi, min_angle=10.0, do_tuck=True, do_smooth=True):
    """Mesh snapping of a background mesh to Omega = {phi < 0}: snap_closest (guard min_angle,
    degrees), then tuck (Gamma_h inside Omega), then smooth. phi: a callable phi(X, Y) that
    accepts both numpy arrays and the ngsolve coordinates x, y (as the EXAMPLES of
    elasticity_tpm), negative inside, smooth with grad phi != 0 near Gamma; it need not be a
    distance. Warns when h kappa_max > 0.75 (the 30-degree bound on the angles of D_h is
    claimed only below); raises RuntimeError if tuck leaves Gamma_h outside Omega or inverts
    an element. The mesh is modified in place; returns (the new Mesh, D_h = the elements with
    phi < 0 at all vertices). The Mesh carries off_gamma (the vertices of Gamma_h allowed off
    Gamma, for check()), refused_edges and h_kappa."""
    P0 = mesh.ngmesh.Coordinates().copy()
    mesh, n, refused = snap_closest(mesh, phi, min_angle)
    print(f"snap_closest: {n} vertices moved, {refused} cut edges refused", flush=True)
    hk, h, kappa = h_kappa(mesh, phi)
    if hk > 0.75:
        warnings.warn(f"h kappa_max = {hk:.2f} > 0.75 (h = {h:.3g}, kappa_max = {kappa:.3g}): the mesh "
                      "does not resolve the curvature of Gamma, the 30-degree bound on the angles of "
                      "D_h is not guaranteed")
    refused_edges = mesh.refused_edges
    off = {v for e in refused_edges for v in e}  # the vertices of refused cut edges
    if do_tuck:
        P1 = mesh.ngmesh.Coordinates().copy()
        mesh, b, m, inv = tuck(mesh, phi)
        print(f"tuck: {m} vertices moved, max phi on Gamma_h {b:.1e}, {inv} inverted", flush=True)
        if b > 0 or inv:
            raise RuntimeError(f"tuck left Gamma_h outside Omega (max phi {b:.1e}) or {inv} inverted")
        off |= set(np.flatnonzero((mesh.ngmesh.Coordinates() != P1).any(1)))
    if do_smooth:
        mesh, m = smooth(mesh, phi, P0)
        print(f"smooth: {m} vertices moved", flush=True)
    mesh.off_gamma = sorted(off)  # the vertices of Gamma_h allowed off Gamma (see check)
    mesh.refused_edges = refused_edges
    mesh.h_kappa = hk
    return mesh, unfitted_domain(mesh, phi)[0]


def snapped(case, mesh, variant):
    """(mesh, phi, D) of a snapping variant "snap:alpha" (from the unpruned D_h) or "psnap:alpha"
    (from the pruned one), "closest:angle" (snap_closest), "pclosest:angle" (then pruned),
    "sclosest:angle" (snap_closest, then smooth), "tclosest:angle" (snap_closest, then tuck:
    Gamma_h inside Omega), "tsclosest:angle" (snap_closest, tuck, then smooth, which keeps the
    tucked vertices at their depth and Gamma_h inside Omega, and repairs the angles the tuck
    cost; this order since 54f2645, before it was snap_closest, smooth, then tuck); other
    variants as domain() on the unchanged mesh. The mesh carries off_gamma, the vertices of
    Gamma_h allowed off Gamma (empty but for the closest variants), for check(), and h_kappa
    (h_kappa() after the snap; None but for the closest variants). The closest variants warn
    when h kappa_max > 0.75: the min angle >= 30 degrees of D_h is claimed only below (measured:
    every kidney mesh with h kappa_max <= 0.75 passes; 22.7 degrees at 1.07)."""
    name, _, c = variant.partition(":")
    if name in ("closest", "pclosest", "sclosest", "tclosest", "tsclosest"):
        mesh, _ = mesh_snapping(mesh, es.EXAMPLES[es.CASES[case]], float(c) if c else 10.0,
                                do_tuck=name in ("tclosest", "tsclosest"),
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
