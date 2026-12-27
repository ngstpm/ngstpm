"""A universal mesh for one side of a Gamma with corners (an Outline).

    outline_mesh(mesh, outline, side)      the mesh of one side, fitted to the outline, and its element set.

Rangarajan and Lew (IJNME 98 (2014)) assume a smooth Gamma. Near a corner their rule, vertices of the cut
triangles go to their closest points on Gamma, sends many vertices to the same point or to none. Here:

  1. the background vertex nearest to a corner goes to the corner, and vertices whose closest point is a corner
     are merged with it;
  2. the other vertices outside, and inner ones nearer than CLOSE h to Gamma, go to their closest points; of
     vertices that come closer to each other than SPACING h on Gamma one is left out;
  3. the vertices inside near Gamma move inwards as in ngstpm.universal;
  4. the triangles are the Delaunay triangulation of the moved vertices (away from Gamma that of the background);
  5. two triangles at least meet in every corner: where one has both its boundary edges there, the inner edge is
     swapped, or halved;
  6. a few sweeps of smoothing near Gamma, where the vertices on Gamma slide along their piece.

So the connectivity does change, unlike in universal_mesh. Every vertex of Gamma_h is on Gamma and every face of
it belongs to one piece. This is what computations over a thousand time steps needed; there is no theory for it.
2D only, needs scipy.
"""

import numpy as np
from netgen.meshing import Element1D, Element2D, FaceDescriptor, MeshPoint, Pnt
from netgen.meshing import Mesh as NetgenMesh
from ngsolve import Mesh

from .curves import Outline, _nearest
from .geometry import whole_mesh
from .universal import ETA, RELAX, _area

CLOSE = 0.2         # inner vertices nearer than CLOSE * h to Gamma go onto it
SPACING = 0.5       # the smallest distance of two vertices on Gamma, times h
SWAP_ANGLE = 12.0   # degrees: no swap at a corner that leaves a smaller angle
RING = 6.0          # the smoothing moves vertices within RING * h of Gamma ...
GOOD = 0.8          # ... unless all their triangles have at least this quality (1: equilateral)
STEP = 0.12         # step of the smoothing, times h
SWEEPS = 30


def outline_mesh(mesh, outline, side=1, *, eta=0.9 * ETA, relax=RELAX, sweeps=SWEEPS):
    """The universal mesh of the inside of the Outline (side=2: of the part of the background mesh outside it;
    -outline swaps the sides).

    mesh: straight triangles; it is not changed. Gamma may not come near its boundary, whose vertices stay.
    Returns (the new Mesh, D_h). The mesh covers this side only, so D_h is all of it. Its boundary faces on Gamma have
    the names of their pieces, the others those of the background mesh. Gamma_h is therefore
    mesh.Boundaries("name1|name2|..."), to be passed as facets to transfer_paths, boundary_ds and carry.
    Raises RuntimeError if the background does not resolve the outline, and for side=2 often where the region inside
    has a corner of less than about 75 degrees, on fine meshes too (the Delaunay triangulation cuts through it)."""
    if side not in (1, 2):
        raise ValueError(f"side must be 1 (inside) or 2 (outside), not {side!r}")
    if not isinstance(outline, Outline):
        raise ValueError(f"outline_mesh: Gamma has to be an Outline, not {type(outline).__name__}; without corners use "
                         "universal_mesh")
    if mesh.dim != 2:
        raise NotImplementedError("outline_mesh: 2D only")
    if outline._sign < 0:
        side = 3 - side
    fit = _Fit(mesh, outline, side)
    forced = []
    for _ in range(6):
        loose = fit.move(forced, eta, relax)
        if loose is None:
            break
        forced.append(loose)                                # a face that ends off Gamma: that vertex goes onto it too
    else:
        raise RuntimeError(f"outline_mesh: a face of Gamma_h ends off Gamma at {fit.P[forced[-1]]}; refine the "
                           "background mesh")
    fit.two_at_corners()
    fit.smooth(sweeps)
    mesh = fit.mesh()
    return mesh, whole_mesh(mesh)


class _Fit:
    """P (n, 2) the background vertices, Q the moved ones, T (m, 3) the new triangles.
    piece, u: the number of the piece and the parameter on it of a vertex on Gamma; corner: the number of the
    corner or -1; on: on Gamma; fixed: on the boundary of the background; h: mean length of the edges."""

    def __init__(self, mesh, outline, side):
        E, X = mesh.ngmesh.Elements2D().NumPy(), mesh.ngmesh.Coordinates()
        if len(X) != mesh.nv or not (E["np"] == 3).all():
            raise ValueError("outline_mesh: the background mesh must consist of straight triangles")
        self.background, self.outline, self.side = mesh, outline, side
        self.P, self.T0 = X[:, :2].copy(), E["nodes"][:, :3].astype(int) - 1
        inside = outline.contains(self.P)
        self.inside = inside if side == 1 else ~inside
        T = self.T0[self.inside[self.T0].any(axis=1)]
        n = len(self.P)
        self.used = np.zeros(n, dtype=bool)
        self.used[T] = True
        edges = np.unique(np.sort(T[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
        length = np.linalg.norm(self.P[edges[:, 0]] - self.P[edges[:, 1]], axis=1)
        self.h = np.bincount(edges.ravel(), np.repeat(length, 2), n) / np.maximum(np.bincount(edges.ravel(), minlength=n), 1)
        self.fixed = np.zeros(n, dtype=bool)
        self.fixed[mesh.ngmesh.Elements1D().NumPy()["nodes"][:, :2].astype(int) - 1] = True
        feet = [p.closest_parameter(self.P) for p in outline.pieces]
        points = np.array([p.point(t) for p, t in zip(outline.pieces, feet)])
        distance = np.linalg.norm(points - self.P, axis=2)
        i = distance.argmin(axis=0), np.arange(n)
        self.nearest, self.foot, self.distance, self.parameter = i[0], points[i], distance[i], np.array(feet)[i]
        self.at_corner = _nearest(self.P)(outline.corners)
        if len(set(self.at_corner)) < len(self.at_corner) or self.fixed[self.at_corner].any():
            raise RuntimeError("outline_mesh: the background mesh does not separate the corners; refine it there")

    def move(self, forced, eta, relax):
        """Steps 1 to 4; None, or the number of a vertex off Gamma that ends a face of Gamma_h."""
        from scipy.spatial import Delaunay
        P, h, d, corners = self.P, self.h, self.distance, self.at_corner
        on = self.used & (~self.inside | (d < CLOSE * h))
        on[corners] = on[forced] = True
        if (on & self.fixed).any():
            raise RuntimeError(f"outline_mesh: Gamma is too close to the boundary of the background mesh, at "
                               f"{P[np.flatnonzero(on & self.fixed)[0]]}")
        Q = P.copy()
        inwards = self.used & ~on & ~self.fixed & (d < relax * h)
        step = eta * h * (1 - d / (relax * np.maximum(h, 1e-300)))
        Q[inwards] += (step[:, None] * (P - self.foot) / np.maximum(d, 1e-300)[:, None])[inwards]
        Q[on] = self.foot[on]
        Q[corners] = self.outline.corners
        u, piece = self.parameter.copy(), np.where(on, self.nearest, -1)
        corner = np.full(len(P), -1)
        corner[corners] = np.arange(len(corners))
        keep = self.used.copy()
        keep[corners] = True
        for j, p in enumerate(self.outline.pieces):
            along = np.flatnonzero((piece == j) & (corner < 0))
            last = 0.0
            for i in along[np.argsort(u[along])]:
                if min(u[i] - last, 1 - u[i]) * p.length < SPACING * h[i]:
                    keep[i] = False                         # merged with a corner (u = 0 or 1), or too close
                else:
                    last = u[i]
        ids = np.flatnonzero(keep)
        T = ids[Delaunay(Q[ids]).simplices]
        area = _area(Q[T])
        T[area < 0] = T[area < 0][:, [0, 2, 1]]
        longest = ((Q[T] - Q[np.roll(T, 1, axis=1)])**2).sum(axis=2).max(axis=1)
        T = T[2 * np.abs(area) > 1e-3 * longest]
        inside = self.outline.contains(Q[T].mean(axis=1))
        T = T[inside if self.side == 1 else ~inside]
        self.Q, self.T, self.u, self.piece, self.corner, self.on = Q, T, u, piece, corner, on
        for a, b in self.gamma_faces():
            if not (on[a] and on[b]):
                return int(b if on[a] else a)
        return None

    def boundary_edges(self):
        """The number of triangles at each edge (m, 3), edge i from vertex i to i + 1; its number (m, 3)."""
        E = np.sort(np.stack((self.T, np.roll(self.T, -1, axis=1)), axis=2).reshape(-1, 2), axis=1)
        _, number, count = np.unique(E, axis=0, return_inverse=True, return_counts=True)
        number = number.reshape(-1, 3)
        return count[number], number

    def gamma_faces(self):
        """The faces of Gamma_h, (n, 2) vertices, this side on their left."""
        count, _ = self.boundary_edges()
        t, i = np.nonzero(count == 1)
        faces = np.column_stack((self.T[t, i], self.T[t, (i + 1) % 3]))
        return faces[~self.fixed[faces].all(axis=1)]

    def two_at_corners(self):
        """Step 5. An edge is swapped once per vertex, then halved: two swaps can undo each other on a thin side."""
        done = set()
        while True:
            count, number = self.boundary_edges()
            alone = np.flatnonzero(((count == 1).sum(axis=1) == 2) & (self.corner[self.T] >= 0).any(axis=1))
            for k in alone:
                i = int(np.flatnonzero(count[k] == 2)[0])
                a, b, c = self.T[k, i], self.T[k, (i + 1) % 3], self.T[k, (i + 2) % 3]
                if self.corner[c] < 0:                      # both faces on one piece, or at the corners a and b
                    if self.common_piece(a, c) == self.common_piece(c, b):
                        continue
                other = next(t for t in np.flatnonzero((number == number[k, i]).any(axis=1)) if t != k)
                d = next(v for v in self.T[other] if v not in (a, b))
                swapped = np.array([[c, a, d], [c, d, b]])
                if c not in done and (_area(self.Q[swapped]) > 0).all() and _angles(self.Q[swapped]).min() > SWAP_ANGLE:
                    self.T[k], self.T[other] = swapped
                    done.add(c)
                else:
                    m = self.add(0.5 * (self.Q[a] + self.Q[b]), 0.5 * (self.h[a] + self.h[b]))
                    self.T[k], self.T[other] = (c, a, m), (d, b, m)
                    self.T = np.vstack((self.T, [[c, m, b], [d, m, a]]))
                break
            else:
                return

    def add(self, q, h):
        self.Q, self.h = np.vstack((self.Q, q)), np.r_[self.h, h]
        self.distance = np.r_[self.distance, h]
        self.u, self.piece, self.corner = np.r_[self.u, 0.0], np.r_[self.piece, -1], np.r_[self.corner, -1]
        self.on, self.fixed = np.r_[self.on, False], np.r_[self.fixed, False]
        return len(self.Q) - 1

    def common_piece(self, a, b):
        """The number of the piece on which the vertices a and b of Gamma lie, None if there is not just one."""
        m = len(self.outline.pieces)
        pieces = [{self.corner[v], (self.corner[v] - 1) % m} if self.corner[v] >= 0 else {self.piece[v]} for v in (a, b)]
        both = pieces[0] & pieces[1]
        return both.pop() if len(both) == 1 else None

    def smooth(self, sweeps):
        """Step 6: a vertex takes the best of 8 (on Gamma 2) trial positions if this improves its worst triangle.
        Vertices without a common triangle are treated at once."""
        T, Q, u, h = self.T, self.Q, self.u, self.h
        used = np.zeros(len(Q), dtype=bool)
        used[T] = True
        move = used & ~self.fixed & (self.corner < 0) & (self.distance < RING * h)
        around = [[] for _ in Q]
        for t, vs in enumerate(T):
            for v in vs:
                around[v].append(t)
        colour = np.full(len(Q), -1)
        for v in np.flatnonzero(move):
            taken = set(colour[T[around[v]]].ravel())
            colour[v] = next(c for c in range(len(taken) + 1) if c not in taken)
        groups = []
        for c in range(colour.max() + 1):
            for on in (False, True):
                vs = np.flatnonzero((colour == c) & (self.on == on))
                if len(vs):
                    counts = [len(around[v]) for v in vs]
                    tris = np.concatenate([around[v] for v in vs])
                    own = np.repeat(np.arange(len(vs)), counts)
                    place = (T[tris] == vs[own][:, None]).argmax(axis=1)
                    groups.append((on, vs, np.r_[0, np.cumsum(counts)[:-1]], tris, own, place))
        turn = np.arange(8) * np.pi / 4
        eight = np.column_stack((np.cos(turn), np.sin(turn)))
        for sweep in range(sweeps):
            r = STEP * h * (1 if sweep < sweeps / 2 else 0.3)
            for on, vs, first, tris, own, place in groups:
                if on:
                    length = np.array([self.outline.pieces[j].length for j in self.piece[vs]])
                    trial = np.clip(u[vs, None] + r[vs, None] / length[:, None] * [1, -1], 1e-3, 1 - 1e-3)
                    X = np.empty(trial.shape + (2,))
                    for j in np.unique(self.piece[vs]):
                        k = self.piece[vs] == j
                        X[k] = self.outline.pieces[j].point(trial[k].ravel()).reshape(-1, 2, 2)
                else:
                    X = Q[vs, None] + r[vs, None, None] * eight
                X = np.concatenate((Q[vs, None], X), axis=1)
                V = np.repeat(Q[T[tris]][:, None], X.shape[1], axis=1)
                V[np.arange(len(tris)), :, place] = X[own]
                worst = np.minimum.reduceat(_quality(V.reshape(-1, 3, 2)).reshape(V.shape[:2]), first, axis=0)
                best = worst.argmax(axis=1)
                i = np.flatnonzero((worst[:, 0] <= GOOD) & (worst.max(axis=1) > worst[:, 0] + 1e-6))
                Q[vs[i]] = X[i, best[i]]
                if on:
                    u[vs[i]] = trial[i, best[i] - 1]

    def mesh(self):
        Q, T = self.Q, self.T
        area = _area(Q[T])
        if (area <= 0).any():
            raise RuntimeError(f"outline_mesh: inverted triangle at {Q[T[area.argmin()]].mean(axis=0)}; refine the "
                               "background mesh")
        old = self.background
        names = [str(b) for b in old.GetBoundaries()]
        sides = {}
        E = old.ngmesh.Elements1D().NumPy()
        for (a, b), index in zip(E["nodes"][:, :2].astype(int) - 1, E["index"]):
            sides[min(a, b), max(a, b)] = names[index - 1]
        count, _ = self.boundary_edges()
        faces = [(T[t, i], T[t, (i + 1) % 3]) for t, i in zip(*np.nonzero(count == 1))]
        labels, on_piece = [], [[] for _ in self.outline.pieces]
        for a, b in faces:
            if self.on[a] and self.on[b]:
                j = self.common_piece(a, b)
                if j is None:
                    raise RuntimeError(f"outline_mesh: the face at {Q[[a, b]].mean(axis=0)} belongs to no piece; "
                                       "refine the background mesh (side=2: it fails at sharp corners at any size)")
                on_piece[j].append(sorted((0.0 if self.corner[v] == j else 1.0) if self.corner[v] >= 0 else self.u[v]
                                          for v in (a, b)))
                labels.append(self.outline.pieces[j].name)
            else:
                labels.append(sides[min(a, b), max(a, b)])
        for p, parts in zip(self.outline.pieces, on_piece):
            ends = np.array([[0.0, 0.0]] + sorted(parts) + [[1.0, 1.0]])
            if (ends[1:, 0] != ends[:-1, 1]).any():
                raise RuntimeError(f"outline_mesh: the piece {p.name!r} is not covered once by faces; refine the "
                                   "background mesh")
        used = np.zeros(len(Q), dtype=bool)
        used[T] = True
        new = np.cumsum(used) - 1
        ngmesh = NetgenMesh(dim=2)
        points = [ngmesh.Add(MeshPoint(Pnt(*q, 0))) for q in Q[used]]
        ngmesh.SetMaterial(1, old.GetMaterials()[0])
        ngmesh.Add(FaceDescriptor(surfnr=1, domin=1, bc=1))
        for t in new[T]:
            ngmesh.Add(Element2D(1, [points[i] for i in t]))
        order = list(dict.fromkeys(names + [p.name for p in self.outline.pieces]))
        order = [n for n in order if n in labels]
        for (a, b), label in zip(faces, labels):
            ngmesh.Add(Element1D([points[new[a]], points[new[b]]], index=order.index(label) + 1))
        for i, n in enumerate(order):
            ngmesh.SetBCName(i, n)
        return Mesh(ngmesh)


def _quality(V):
    """4 sqrt(3) area / (sum of the squared edges) of the triangles V (n, 3, 2): 1 if equilateral."""
    return 4 * np.sqrt(3) * _area(V) / ((V - np.roll(V, 1, axis=1))**2).sum(axis=(1, 2))


def _angles(V):
    """The smallest angle (degrees) of each triangle V (n, 3, 2)."""
    a, b = np.roll(V, -1, axis=1) - V, np.roll(V, 1, axis=1) - V
    return np.degrees(np.arctan2(np.abs(a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]), (a * b).sum(axis=2))).min(axis=1)
