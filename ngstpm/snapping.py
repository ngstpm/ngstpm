"""Mesh snapping: a background mesh moved so that D_h = {phi < 0 at all vertices} fits Gamma =
{phi = 0} (an interpolating mesh built from the background mesh).

mesh_snapping(mesh, geo, side) runs, in this order,
    snap_closest  on every edge cut by Gamma the endpoint nearer to Gamma moves onto Gamma
                  (refused if an element would invert or fall below the angle guard);
    inset         the faces of Gamma_h that bulge out of Omega (concave parts of Gamma) are
                  pulled inside along grad phi;
    smooth        smart Laplacian smoothing near Gamma_h (snapped vertices slide along Gamma),
                  raising the minimum angle without changing D_h or pushing Gamma_h out.
check(mesh, phi, exempt) returns the acceptance numbers; h_kappa(mesh, phi) the resolution
h kappa_max (the 30-degree bound on the angles of D_h is claimed for h kappa_max <= 0.75);
gap_stats(mesh, phi) the longest face of Gamma_h and the largest distance of its vertices to Gamma.
phi: a callable phi(X, Y) on numpy arrays and on the ngsolve coordinates x, y, negative in
Omega, smooth with grad phi != 0 near Gamma (it need not be a distance). mesh_snapping, check, h_kappa
and gap_stats also take a ParametricCurve or a BSplineCurve; for the outside of Gamma pass -phi or
-curve to the last three. 2D triangle meshes.
"""
import warnings

import numpy as np
from ngsolve import Mesh

from .curves import CurvePiece, Outline, ParametricCurve
from .geometry import unfitted_domain


class _Distance:
    """The signed distance of a smooth curve as a phi(X, Y) of numpy arrays, with its projection and its gradient."""

    def __init__(self, geo):
        self.geo = geo

    def __call__(self, X, Y):
        X, Y = np.broadcast_arrays(X, Y)
        return self.geo.signed_distance(np.column_stack((X.ravel(), Y.ravel()))).reshape(X.shape)

    def project(self, X):
        return self.geo.closest(X[None])[0][0]

    def grad(self, X):
        return self.geo.closest(X[None])[1][0]


def _level_set(geo, side=1):
    """The phi, negative in Omega_side, that the steps work with: from a level set or a smooth closed curve."""
    if isinstance(geo, _Distance):
        return geo
    if not hasattr(geo, "closest"):
        return geo if side == 1 else lambda X, Y: -geo(X, Y)
    if not isinstance(geo, ParametricCurve) or isinstance(geo, CurvePiece):
        raise ValueError(f"mesh_snapping: Gamma has to be a level set, a ParametricCurve or a BSplineCurve, not "
                         f"{type(geo).__name__}" + ("; for corners use outline_mesh" if isinstance(geo, Outline) else ""))
    return _Distance(geo if side == 1 else -geo)


def _grad(phi, X, d=1e-6):
    if isinstance(phi, _Distance):
        return phi.grad(X)
    d *= max(1.0, np.linalg.norm(X))
    return np.array([(phi(X[0] + d, X[1]) - phi(X[0] - d, X[1])) / (2 * d),
                     (phi(X[0], X[1] + d) - phi(X[0], X[1] - d)) / (2 * d)])


def _project(phi, X, tol=1e-12, steps=50):
    """Newton projection onto {phi = 0} along grad phi (LevelSetCurve.project)."""
    if isinstance(phi, _Distance):
        return phi.project(X)
    for _ in range(steps):
        v = phi(*X)
        if abs(v) <= tol:
            return X
        g = _grad(phi, X)
        X = X - v * g / (g @ g)
    raise RuntimeError(f"the projection of {X} onto phi = 0 did not converge")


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
    flat = np.flatnonzero(sgn == 0)  # degenerate elements: bad in every round, moved or not
    for _ in range(rounds):
        moved = set(choice.values()) | on
        P = P0.copy()
        for v in moved:
            P[v] = target[v]
        S = np.flatnonzero(np.isin(tris, list(moved)).any(1))  # the others are as in P0
        area, ang = _quality(P, tris[S])
        bad = np.union1d(S[(sgn[S] * area <= 0) | (ang < np.minimum(min_angle, ang0[S]) - 1e-12)], flat)
        if not len(bad):
            break
        undo = set()
        for t in bad:
            cand = [v for v in tris[t] if v in moved]
            if cand:
                undo.add(max(cand, key=lambda v: np.linalg.norm(target[v] - P0[v])))
        for e in list(choice):  # the edges refused in earlier rounds are no longer in choice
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
           inside=1e-8, snapped=None):
    """Smart Laplacian smoothing around a snapped mesh: the vertices within `rings` edges of a
    vertex moved by the snap (positions P0 before it), and not moved themselves, go towards the
    centroid of their neighbours (the fractions `steps` of the way are tried) when that raises
    the minimum angle of the elements of D_h in their star (no element may invert); the sign of phi at the vertex is kept, so D_h, Gamma_h and
    the snapped vertices are unchanged. The snapped vertices themselves slide along Gamma: their
    candidate is the projection onto Gamma (then back into Omega by the larger of inside and the
    vertex's Euclidean distance to its projection onto Gamma, not its phi, so that an inset
    vertex stays inset) of the step towards the
    centroid, so that two snapped vertices bunched together spread out; a slide may not push a
    face of Gamma_h further outside Omega than before smoothing (nor may any other vertex of Gamma_h) (on concave parts of Gamma a longer
    chord bulges out, and a bulging face drove a growing mode on the structured kidney). Besides the centroid
    steps, a pattern search is tried: the fractions `pattern` of the mean neighbour distance
    along the tangent of Gamma (snapped vertices) or in 8 directions (the others). Gauss-Seidel sweeps
    until no vertex moves, at most `sweeps` of them (a cap: the smoother usually does not
    converge before it). snapped: the vertices treated as snapped (default: those moved from
    P0). The mesh is modified in place; returns (the new Mesh, number of smoothed vertices)."""
    P, tris = _arrays(mesh)
    sgn = np.sign(_quality(P0, tris)[0])
    if snapped is None:
        snapped = np.flatnonzero(np.linalg.norm(P - P0, axis=1) > 0)
    snapped = set(np.asarray(sorted(snapped), dtype=int).tolist())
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

    def onto_gamma(Y, v):  # onto Gamma, then back inside Omega by the depth of v (inset: kept)
        T = _project(phi, Y)
        n = np.array(_grad_np(phi, T))
        return T - depth[v] * n / np.linalg.norm(n)

    inD = (val < 0)[tris].all(1)  # unchanged: the signs are kept
    movable = {v for v in movable if inD[star(v)].any()}  # no element of D_h: never moves
    G = _gamma_h_faces(tris, inD)
    capG = np.maximum(0.0, _face_max(phi, P[G[:, 0]], P[G[:, 1]]))  # bulge after the inset (tsclosest)
    faces = {v: np.flatnonzero((G == v).any(1)) for v in movable}  # rows of G at v

    K = 1 + len(steps) + len(pattern) * np.array([8, 2])  # candidates (with P[v]): free, snapped

    def local(v):  # the star of v (repeated for the K rows of v) and the faces of Gamma_h at v
        st = star(v)
        T = tris[st]
        E = G[faces[v]]
        k = K[int(v in snapped)]
        return (np.tile(T, (k, 1)), np.tile(T == v, (k, 1)), np.tile(inD[st], k), np.tile(sgn[st], k),
                E, E[:, 0] == v, E[:, 1] == v, capG[faces[v]] + 1e-12, len(T))

    def angles(vs, Ys):
        """For every row of the arrays Ys[i] (K_i, 2): the min angle over the elements of D_h in
        the star of vs[i] moved there, -1 if an element inverts (Gamma_h is not checked here).
        All rows of all vertices at once (elementwise: as one vertex at a time)."""
        L = [loc[v] for v in vs]
        n = np.repeat([l[8] for l in L], [len(Y) for Y in Ys])  # star size of each row
        C = P[np.concatenate([l[0] for l in L])]  # (M, 3, 2)
        C[np.concatenate([l[1] for l in L])] = np.repeat(np.concatenate(Ys), n, axis=0)
        a, b, c = C[:, 0], C[:, 1], C[:, 2]
        u, w = b - a, c - a
        area = 0.5 * (u[..., 0] * w[..., 1] - u[..., 1] * w[..., 0])
        ang = []
        for p, q, r in ((a, b, c), (b, c, a), (c, a, b)):
            x, y = q - p, r - p
            ang.append(np.degrees(np.arccos(np.clip((x * y).sum(-1) / np.sqrt((x * x).sum(-1))
                                                     / np.sqrt((y * y).sum(-1)), -1, 1))))
        ang = np.min(ang, axis=0)
        start = np.concatenate(([0], np.cumsum(n)[:-1]))
        inDs = np.concatenate([l[2] for l in L])
        out = np.minimum.reduceat(np.where(inDs, ang, np.inf), start)
        out[out == np.inf] = 90.0  # no element of D_h in the star (never for a movable vertex)
        sgns = np.concatenate([l[3] for l in L])
        out[~np.logical_and.reduceat(sgns * area > 0, start)] = -1.0
        return out

    def bulges(vs, X):
        """For every row X[k] of vertex vs[k]: does a face of Gamma_h at vs[k], with vs[k] moved
        to X[k], bulge further outside Omega than before smoothing? (Row-independent.)"""
        L = [loc[v] for v in vs]
        F = np.array([len(l[4]) for l in L])
        if not F.sum():
            return np.zeros(len(X), dtype=bool)
        E = np.concatenate([l[4] for l in L])
        A, B = P[E[:, 0]], P[E[:, 1]]
        Xr = np.repeat(X, F, axis=0)
        E0, E1 = np.concatenate([l[5] for l in L]), np.concatenate([l[6] for l in L])
        A[E0], B[E1] = Xr[E0], Xr[E1]
        m = np.maximum(0.0, _face_max(phi, A, B))
        bad = m > np.concatenate([l[7] for l in L])
        return np.bincount(np.repeat(np.arange(len(X)), F), weights=bad, minlength=len(X)) > 0

    # Gauss-Seidel in the order of the vertex numbers, run level by level: level(v) = 1 + the
    # largest level of a movable neighbour numbered before v, so the vertices of one level are
    # no neighbours (their updates are independent) and each sees its earlier neighbours
    # updated, its later ones not, as in the sequential sweep; the same moves, batched.
    loc = {v: local(v) for v in movable}
    level = {}
    for v in sorted(movable):
        level[v] = 1 + max((level[u] for u in nbr[v].tolist() if u < v and u in level), default=-1)
    levels = [[] for _ in range(1 + max(level.values(), default=-1))]
    for v in sorted(movable):
        levels[level[v]].append(v)
    steps_, pattern_ = np.array(steps, dtype=float), np.array(pattern, dtype=float)
    dirs8 = np.array([np.array([np.cos(a), np.sin(a)]) for a in np.arange(8) * np.pi / 4])
    done = set()
    dirty = np.ones(len(P), dtype=bool)  # v or a neighbour moved since the last visit of v
    for _ in range(sweeps):
        changed = False
        for lev in levels:
            vs = [v for v in lev if dirty[v]]
            if not vs:
                continue
            dirty[vs] = False
            Ys = []
            for v in vs:
                nb = P[nbr[v]]
                r = np.linalg.norm(nb - P[v], axis=1).mean()
                if v in snapped:  # slide along the tangent of Gamma
                    n = np.array(_grad_np(phi, P[v]))
                    t = np.array([-n[1], n[0]]) / np.linalg.norm(n)
                    dirs = np.array([t, -t])
                else:
                    dirs = dirs8
                cands = np.vstack((P[v] + steps_[:, None] * (nb.mean(0) - P[v]),
                                   (P[v] + (pattern_ * r)[:, None, None] * dirs).reshape(-1, 2)))
                if v in snapped:
                    cands = [onto_gamma(Y, v) for Y in cands]
                Ys.append(np.vstack((P[v], cands)))
            k = np.array([len(Y) for Y in Ys])
            row = np.repeat(np.arange(len(vs)), k)  # the vertex (index in vs) of each row
            first = np.concatenate(([0], np.cumsum(k)[:-1]))
            Y = np.concatenate(Ys)
            q = angles(vs, Ys)
            ok = np.sign(phi(Y[:, 0], Y[:, 1])) == side[np.array(vs)[row]]
            # the bulge only for the rows that could be chosen (q[k] > q[0] + 1e-9, ok[k]): the
            # others never are. Row 0 (P[v]) never bulges: every accepted position was checked.
            k = np.flatnonzero(ok & (q > q[first][row] + 1e-9))
            k = k[k != first[row[k]]]
            if len(k):
                q[k[bulges([vs[i] for i in row[k]], Y[k])]] = -1.0
            for i, v in enumerate(vs):
                best, X = q[first[i]], None
                for j in range(first[i] + 1, first[i] + len(Ys[i])):
                    if q[j] > best + 1e-9 and ok[j]:
                        best, X = q[j], Y[j]
                if X is not None:
                    P[v] = X
                    done.add(v)
                    changed = True
                    dirty[v] = True
                    dirty[nbr[v]] = True
        if not changed:
            break
    mesh.ngmesh.Coordinates()[:] = P
    return Mesh(mesh.ngmesh.Copy()), len(done)  # a fresh copy: no stale point-search tree


def inset(mesh, phi, factor=1.5, rounds=5, npts=17, inside=1e-8, min_angle=None):
    """Pull Gamma_h inside Omega: on a concave part of Gamma the chord between two vertices on
    Gamma lies outside Omega, and a face of Gamma_h outside Omega carried a real generator
    eigenvalue (structured kidney h = 0.1, k = 3: lambda 426, all energy on that element, with
    R = 0.18). Both endpoints of a face with max phi = b > 0 on it move the distance
    (factor * b + inside) / |grad phi| inward along grad phi (phi is not a distance: on the
    kidney |grad phi| runs from 0.45 to 3.4 on Gamma; inside: so that a face at b ~ roundoff
    does not outlast the rounds), for up to `rounds` rounds, until no face of Gamma_h has
    phi > 0. A move that would invert an element or change the sign of phi at the vertex is
    undone, so no element inverts and D_h is unchanged; with min_angle (degrees), so is a move
    that would bring an element of D_h below min(min_angle, its angle before the round). Warns
    if Gamma_h is still outside Omega
    after the rounds. D_h = {phi < 0 at all vertices}. The mesh is modified in place; returns
    (the new Mesh, the max phi on Gamma_h after, the number of moved vertices, the number of
    inverted elements)."""
    P, tris = _arrays(mesh)
    inD = (np.asarray(phi(P[:, 0], P[:, 1])) < 0)[tris].all(1)  # unchanged: the signs are kept
    F = _gamma_h_faces(tris, inD)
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
        S = np.flatnonzero(np.isin(tris, V).any(1))  # the elements touching V: no other changes
        floor = np.minimum(min_angle, _quality(P, tris[S])[1]) - 1e-12 if min_angle is not None else None
        while len(V):  # undo the moves that invert an element, spoil an angle of D_h, or change a sign
            area, ang = _quality(Q, tris[S])
            spoilt = sgn[S] * area <= 0
            if floor is not None:
                spoilt |= inD[S] & (ang < floor)
            bad = np.intersect1d(tris[S][spoilt].ravel(), V)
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
        warnings.warn(f"inset: Gamma_h is outside Omega after {rounds} rounds (max phi {b:.1e})")
    inverted = int((sgn * _quality(P, tris)[0] <= 0).sum())
    mesh.ngmesh.Coordinates()[:] = P
    return Mesh(mesh.ngmesh.Copy()), b, int(moved.sum()), inverted


def retry_refused(mesh, phi, edges, snapped, min_angle=10.0, inside=1e-8):
    """Retry the cut edges refused by snap_closest on a smoothed mesh, where the neighbours have
    made room: as in snap_closest, the endpoint nearer to Gamma moves onto Gamma (then inside
    into Omega), else the other one; an endpoint already in snapped is not moved (it holds
    another cut edge), and a move is refused if an element of its star inverts or an element of
    D_h in its star gets an angle below min(min_angle, the minimum angle of D_h there before);
    the elements outside D_h are not guarded (smooth has already squeezed them). Edges no longer cut are dropped. The
    mesh is modified in place; returns (the new Mesh, the moved vertices, the edges still
    refused)."""
    P, tris = _arrays(mesh)
    sgn = np.sign(_quality(P, tris)[0])
    star = _star(tris, len(P))
    moved, left = [], []
    for e in edges:
        val = np.asarray(phi(P[list(e), 0], P[list(e), 1]), dtype=float)
        if val[0] * val[1] >= 0:
            continue
        T = {v: _project(phi, P[v]) for v in e}
        for v in sorted(e, key=lambda v: np.linalg.norm(T[v] - P[v])):
            if v in snapped or v in moved:
                continue
            n = np.array(_grad_np(phi, T[v]))
            st = star(v)
            S = tris[st]  # only the star of v changes: phi and the quality there
            ang0 = _quality(P, S)[1]
            in0 = (np.asarray(phi(P[S, 0], P[S, 1])) < 0).all(1)
            old = P[v].copy()
            P[v] = T[v] - inside * n / np.linalg.norm(n)
            area, ang = _quality(P, S)
            in1 = (np.asarray(phi(P[S, 0], P[S, 1])) < 0).all(1)
            floor = min(min_angle, ang0[in0].min() if in0.any() else 90.0)
            if (sgn[st] * area > 0).all() and (ang[in1] >= floor - 1e-12).all():
                moved.append(v)
                break
            P[v] = old
        else:
            left.append(e)
    mesh.ngmesh.Coordinates()[:] = P
    return Mesh(mesh.ngmesh.Copy()), moved, left


def check(mesh, phi, exempt=(), npts=17):
    """Acceptance numbers of a mesh for D_h = {phi < 0 at all vertices}: (number of inverted
    elements, min angle (deg) over D_h, max phi on the faces of Gamma_h (_face_max), max |phi| at
    the vertices of Gamma_h not in exempt, max |phi| at all of them). exempt: vertices allowed
    off Gamma (mesh_snapping() sets mesh.off_gamma: inset vertices and those of refused cut edges)."""
    phi = _level_set(phi)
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
    """The faces of Gamma_h (sorted vertex pairs): edges between an element of D_h and one outside it."""
    e = np.sort(tris[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    e, i, c = np.unique(e, axis=0, return_inverse=True, return_counts=True)
    inside = np.bincount(i.ravel(), np.repeat(inD, 3), len(e))
    return e[(c == 2) & (inside == 1)]


def h_kappa(mesh, phi, d=1e-4):
    """(h kappa_max, h, kappa_max) for D_h = {phi < 0 at all vertices}: kappa_max the largest
    curvature |div(grad phi / |grad phi|)| of the level sets of phi at the vertices of Gamma_h
    (central differences of step d), h the median edge length of the elements of D_h at
    Gamma_h (the nominal mesh size there; the 0.75 bound of mesh_snapping() was measured with it)."""
    phi = _level_set(phi)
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


def gap_stats(mesh, phi):
    """(h_Gamma, D, h_Gamma / h) for D_h = {phi < 0 at all vertices}: h_Gamma the longest face of
    Gamma_h, D the largest Euclidean distance from a vertex of Gamma_h to its projection onto
    Gamma (Newton along grad phi, an upper bound of its distance to Gamma), h as in h_kappa()."""
    phi = _level_set(phi)
    P, tris = _arrays(mesh)
    P = P[:, :2]
    inD = (np.asarray(phi(P[:, 0], P[:, 1]))[tris] < 0).all(1)
    F = _gamma_h_faces(tris, inD)
    if not len(F):
        raise ValueError("Gamma_h is empty")
    h_gamma = float(np.linalg.norm(P[F[:, 0]] - P[F[:, 1]], axis=1).max())
    D = max(float(np.linalg.norm(P[v] - _project(phi, P[v]))) for v in np.unique(F))
    h = h_kappa(mesh, phi)[1]
    return h_gamma, D, h_gamma / h


def _grad_np(phi, X, d=1e-7):
    if isinstance(phi, _Distance):
        return phi.grad(X)
    return [(phi(X[0] + d, X[1]) - phi(X[0] - d, X[1])) / (2 * d),
            (phi(X[0], X[1] + d) - phi(X[0], X[1] - d)) / (2 * d)]


def mesh_snapping(mesh, geo, side=1, *, min_angle=10.0, do_inset=True, do_smooth=True):
    """Mesh snapping of a background mesh to Omega = {phi < 0} (side=2: {phi > 0}): snap_closest (guard min_angle,
    degrees), then inset (Gamma_h inside Omega), then smooth; if cut edges were refused and
    do_smooth, they are retried on the smoothed mesh (retry_refused), then inset and smooth again.
    geo: a level set phi(X, Y) that accepts both numpy arrays and the ngsolve coordinates x, y, negative
    inside, smooth with grad phi != 0 near Gamma (it need not be a distance), or a ParametricCurve or
    BSplineCurve (some seconds instead of tenths). mesh: straight triangles; it is not changed.
    Returns (the new Mesh, D_h = the elements with all vertices in Omega). Warns when h kappa_max > 0.75 (the
    30-degree bound on the angles of D_h is claimed only below); raises RuntimeError if inset leaves Gamma_h
    outside Omega or inverts an element. The Mesh carries off_gamma (the vertices of Gamma_h allowed off
    Gamma, for check()), refused_edges (cut edges with no end on Gamma) and h_kappa."""
    if side not in (1, 2):
        raise ValueError(f"side must be 1 ({{phi < 0}}) or 2 ({{phi > 0}}), not {side!r}")
    if mesh.dim != 2:
        raise NotImplementedError("mesh_snapping: 2D only")
    if len(mesh.ngmesh.Coordinates()) != mesh.nv or not (mesh.ngmesh.Elements2D().NumPy()["np"] == 3).all():
        raise ValueError("mesh_snapping: the background mesh must consist of straight triangles")
    phi = _level_set(geo, side)
    mesh = Mesh(mesh.ngmesh.Copy())
    P0 = mesh.ngmesh.Coordinates().copy()
    mesh = snap_closest(mesh, phi, min_angle)[0]
    hk, h, kappa = h_kappa(mesh, phi)
    if hk > 0.75:
        warnings.warn(f"h kappa_max = {hk:.2f} > 0.75 (h = {h:.3g}, kappa_max = {kappa:.3g}): the mesh "
                      "does not resolve the curvature of Gamma, the 30-degree bound on the angles of "
                      "D_h is not guaranteed")
    refused_edges = mesh.refused_edges
    off = {v for e in refused_edges for v in e}  # the vertices of refused cut edges
    snapped = set(np.flatnonzero((mesh.ngmesh.Coordinates() != P0).any(1)).tolist())

    def inset_step(mesh):
        P1 = mesh.ngmesh.Coordinates().copy()
        mesh, b, _, inv = inset(mesh, phi, min_angle=min_angle)
        if b > 0 or inv:
            raise RuntimeError(f"inset left Gamma_h outside Omega (max phi {b:.1e}) or {inv} inverted")
        t = set(np.flatnonzero((mesh.ngmesh.Coordinates() != P1).any(1)).tolist())
        off.update(t)
        snapped.update(t)
        return mesh

    if do_inset:
        mesh = inset_step(mesh)
    if do_smooth:
        mesh = smooth(mesh, phi, P0, snapped=snapped)[0]
        if refused_edges:
            mesh, again, refused_edges = retry_refused(mesh, phi, refused_edges, snapped, min_angle)
            if again:
                snapped.update(again)
                off -= set(again)
                off -= {v for v in list(off) if v not in snapped and not any(v in e for e in refused_edges)}
                if do_inset:
                    mesh = inset_step(mesh)
                mesh = smooth(mesh, phi, P0, snapped=snapped)[0]
    mesh.off_gamma = sorted(off)  # the vertices of Gamma_h allowed off Gamma (see check)
    mesh.refused_edges = refused_edges
    mesh.h_kappa = hk
    return mesh, unfitted_domain(mesh, geo, side)[0]
