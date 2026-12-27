"""Universal meshes (Rangarajan, Lew, IJNME 98 (2014) 236-264): a background mesh of acute
triangles made to fit Gamma by moving vertices only, the connectivity unchanged.

    universal_mesh(mesh, geo, side)   one side of Gamma; for an interface problem call it once
                                      per side, each with its own background mesh;
    universal_domains(mesh, geo)      both sides on one background mesh, sharing Gamma_h;
    equilateral_mesh(p0, p1, maxh)    a background mesh of (nearly) equilateral triangles.

D_h is the set of triangles with at least one vertex in Omega. Its vertices outside Omega move
to their closest point on Gamma, and those of its vertices inside Omega that are nearer than
relax * h to Gamma move away from it, by eta * h * (1 - distance / (relax * h)), h the mean
length of the edges at the vertex. Gamma_h then has all its vertices on Gamma, so its distance to
Gamma is O(h^2). Rangarajan and Lew curve the triangles at Gamma for high order; here they stay
straight and the transfer paths do that work.

Where Omega is not convex D_h reaches a little beyond Gamma: f has to be continued smoothly
there (extended by zero it limits the order for k >= 2). Gamma must be smooth (with corners:
ngstpm.corners) and resolved by the mesh (h below the reach of Gamma). 2D triangle meshes only.
"""

import warnings

import numpy as np
from netgen.meshing import Element1D, Element2D, FaceDescriptor, MeshPoint, Pnt
from netgen.meshing import Mesh as NetgenMesh
from ngsolve import BitArray, Mesh

from .curves import Outline
from .geometry import _vertex_values
from .paths import _Ray

RELAX = 1.5         # the vertices of D_h within RELAX * h of Gamma are moved away from it ...
ETA = 0.5           # ... by up to ETA * h
RINGS = 4           # edges between a cut triangle and a vertex within RELAX * h of Gamma, at most
ON_GAMMA = 1e-8     # a vertex within ON_GAMMA * h of Gamma is on it, and counts as outside Omega
MIN_ANGLE = 5.0     # degrees: a smaller angle in D_h gives a warning
OVERLAP = 1.2       # split_degree=k: a face may reach OVERLAP / (k + 1)^2 * (height of its triangle) beyond Gamma
SPLIT_ANGLE = 10.0  # degrees: no split that leaves a smaller angle
SPLIT_PASSES = 3


def universal_mesh(mesh, geo, side=1, *, relax=RELAX, eta=ETA, split_degree=None):
    """The universal mesh of Omega = {phi < 0} (side=2: {phi > 0}) on the background mesh.

    geo: a level set phi (callable of the coordinate CFs) or an explicit geometry (ParametricCurve,
    BSplineCurve, PointCloud), as for unfitted_domain. mesh: straight triangles, acute near
    Gamma (equilateral_mesh); mesh itself is not changed. Its boundary may bound Omega too (a box
    with a hole), but Gamma should stay RELAX * h away from it: the boundary vertices do not move, and
    nearer to it the angles get small (a ValueError if one would have to move).
    Returns (the new Mesh, D_h). Use this D_h: it is not unfitted_domain of the new mesh, whose
    vertices on Gamma have phi = 0 up to rounding. Triangles outside D_h may be squeezed.
    Raises RuntimeError for an inverted triangle, a vertex to be projected without a closest point,
    or a Gamma_h that is not a closed polygon; warns if D_h has an angle below MIN_ANGLE. This does
    not catch every unresolved Gamma: only the signs of phi at the vertices are seen, so a hole
    smaller than a triangle can vanish without a message.

    split_degree: the degree k of the HDG spaces. Where Omega is not convex a face of Gamma_h reaches
    beyond Gamma, and the transfer path runs back into its triangle. If it reaches further than about
    1.2 / (k + 1)^2 of the height of the triangle, the transferred trace can take the wrong sign, and
    computations with small viscosity and small time steps can blow up (seen for k >= 2). With
    split_degree=k such a face gets one more vertex on Gamma, and the two triangles at it are cut in
    two; their new halves come last in the mesh. A face that cannot be split without an angle below
    SPLIT_ANGLE stays, with a warning. The default None changes no connectivity. The bound is
    computed for a model of one face and tested, not proved.
    """
    if side not in (1, 2):
        raise ValueError(f"side must be 1 ({{phi < 0}}) or 2 ({{phi > 0}}), not {side!r}")
    background = _Background(mesh, geo, side)
    D = background.inside[background.tris].any(axis=1)
    new, P = background.fit(D, relax, eta)
    _check(P, background, D, "D_h")
    if split_degree is not None:
        new, D = _split(new, P, background, D, split_degree, both=False)
    return new, BitArray(D.tolist())


def universal_domains(mesh, geo, *, relax=RELAX, eta=ETA, split_degree=None):
    """One universal mesh for both sides of Gamma: (the new Mesh, D_1, D_2), where D_2 is the
    complement of D_1 and both have the same Gamma_h, with its vertices on Gamma.

    The rule for side 1 alone can leave a triangle of D_2 with its three vertices on Gamma, which
    is a sliver. The vertex of such a triangle nearest to Gamma is therefore counted as inside
    Omega_1 (and moved inside), until there is none. Arguments and errors as for universal_mesh; split_degree looks at
    the faces that reach too far beyond Gamma from either side.
    """
    background = _Background(mesh, geo, 1)
    tris, inside = background.tris, background.inside
    while True:
        D = inside[tris].any(axis=1)
        on_gamma = np.zeros(len(inside), dtype=bool)
        on_gamma[tris[D]] = True
        on_gamma &= ~inside
        slivers = tris[~D & on_gamma[tris].all(axis=1)]
        if not len(slivers):
            break
        if np.isnan(background.distance[slivers]).any():
            raise RuntimeError("universal meshes: no closest point of Gamma found for a vertex of the triangle at "
                               f"{background.P[slivers[0]].mean(axis=0)}; refine the background mesh")
        nearest = slivers[np.arange(len(slivers)), background.distance[slivers].argmin(axis=1)]
        inside[nearest] = background.counted[nearest] = True
    new, P = background.fit(D, relax, eta)
    _check(P, background, D, "D_1")
    _check(P, background, ~D, "D_2")
    if split_degree is not None:
        new, D = _split(new, P, background, D, split_degree, both=True)
    return new, BitArray(D.tolist()), BitArray((~D).tolist())


class _Background:
    """The background mesh as arrays, and for its vertices near Gamma the closest point.

    P         (n, 2)  the vertices;                 tris  (ne, 3)  the triangles;
    inside    (n,)    in Omega (the given side);    h     (n,)     mean length of the edges at a vertex;
    foot      (n, 2)  the closest point on Gamma;   distance (n,)  the distance to it;
    normal    (n, 2)  the unit normal of Gamma there, out of Omega.
    counted   (n,)    outside Omega, but counted as inside by universal_domains.
    foot, distance, normal are NaN away from Gamma and where the closest point is not found."""

    def __init__(self, mesh, phi, side):
        if mesh.dim != 2:
            raise NotImplementedError("universal meshes: 2D only")
        if isinstance(phi, Outline):
            raise ValueError("universal meshes: Gamma has corners, use outline_mesh")
        E, X = mesh.ngmesh.Elements2D().NumPy(), mesh.ngmesh.Coordinates()
        if len(X) != mesh.nv or not (E["np"] == 3).all():
            raise ValueError("universal meshes: the background mesh must consist of straight triangles")
        self.mesh, self.P, self.tris = mesh, X[:, :2].copy(), E["nodes"][:, :3].astype(int) - 1
        sign = 1 if side == 1 else -1
        self.inside = sign * np.asarray(_vertex_values(mesh, phi), dtype=float) < 0
        n = len(self.P)
        self.counted = np.zeros(n, dtype=bool)
        edges = np.unique(np.sort(self.tris[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
        length = np.linalg.norm(self.P[edges[:, 0]] - self.P[edges[:, 1]], axis=1)
        self.h = (np.bincount(edges.ravel(), np.repeat(length, 2), n)
                  / np.maximum(np.bincount(edges.ravel(), minlength=n), 1))
        self.boundary = np.zeros(n, dtype=bool)
        self.boundary[mesh.ngmesh.Elements1D().NumPy()["nodes"][:, :2].astype(int) - 1] = True

        cut = self.inside[self.tris].any(axis=1) & ~self.inside[self.tris].all(axis=1)
        if not cut.any():
            raise ValueError("universal meshes: Gamma does not cut the background mesh")
        near = np.zeros(n, dtype=bool)
        near[self.tris[cut]] = True
        for _ in range(RINGS):
            near[edges[near[edges].any(axis=1)]] = True
        near = np.flatnonzero(near)
        self.foot, self.normal, self.distance = np.full((n, 2), np.nan), np.full((n, 2), np.nan), np.full(n, np.nan)
        self.sign, self.geo = sign, phi if hasattr(phi, "closest") else _LevelSet(mesh, phi)
        self.foot[near], self.normal[near] = self.closest(self.P[near])
        self.distance[near] = np.linalg.norm(self.P[near] - self.foot[near], axis=1)
        self.inside &= ~(self.distance <= ON_GAMMA * self.h)        # not left to the rounding of phi

    def closest(self, X):
        """The closest points on Gamma and the unit normals out of Omega there."""
        foot, normal = self.geo.closest(X)
        return foot, self.sign * np.asarray(normal)

    def fit(self, D, relax, eta):
        """The Mesh with the vertices of the triangles D (bool) moved, and its vertices."""
        used = np.zeros(len(self.P), dtype=bool)
        used[self.tris[D]] = True
        project = used & ~self.inside
        if (project & self.boundary).any():
            raise ValueError("universal meshes: Gamma is too close to the boundary of the background mesh "
                             f"(at {self.P[np.flatnonzero(project & self.boundary)[0]]}); enlarge or refine it")
        lost = project & np.isnan(self.distance)
        if lost.any():
            raise RuntimeError(f"universal meshes: no closest point of Gamma found for the vertex "
                               f"{self.P[np.flatnonzero(lost)[0]]}; refine the background mesh")
        # a vertex that universal_domains only counts as inside starts from Gamma, at depth 0
        depth = np.where(self.counted, 0.0, self.distance)
        start = np.where(self.counted[:, None], self.foot, self.P)
        move = used & self.inside & ~self.boundary & (depth < relax * self.h)      # False where depth is NaN
        P = self.P.copy()
        P[project] = self.foot[project]
        step = eta * self.h * (1 - depth / (relax * self.h))
        P[move] = start[move] - step[move, None] * self.normal[move]
        ngmesh = self.mesh.ngmesh.Copy()
        ngmesh.Coordinates()[:, :2] = P
        return Mesh(ngmesh), P


def _check(P, background, D, name):
    """Raise unless the triangles D (bool) of the moved mesh have the orientation they had and the
    faces between D and the rest form closed polygons; warn about small angles."""
    T = background.tris[D]
    area = _area(P[T]) * np.sign(_area(background.P[T]))
    if (area <= 0).any():
        raise RuntimeError(f"universal meshes: {(area <= 0).sum()} inverted triangles in {name}, e.g. at "
                           f"{P[T[area.argmin()]].mean(axis=0)}; refine the background mesh, or use one with "
                           "acute triangles near Gamma (equilateral_mesh)")
    faces = [np.sort(t[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1) for t in (T, background.tris[~D])]
    both, count = np.unique(np.vstack([np.unique(f, axis=0) for f in faces]), axis=0, return_counts=True)
    ends = np.bincount(both[count == 2].ravel())
    if (ends[ends > 0] != 2).any():
        raise RuntimeError(f"universal meshes: Gamma_h is not a closed polygon at "
                           f"{P[np.flatnonzero((ends > 0) & (ends != 2))[0]]}; refine the background mesh")
    a = _min_angle(P[T])
    if a < MIN_ANGLE:
        warnings.warn(f"universal meshes: smallest angle of {name} {a:.1f} degrees; the background mesh does not "
                      "resolve Gamma or has non-acute triangles near it", stacklevel=3)


def _split(mesh, P, background, D, k, both):
    """(The Mesh, D) with one more vertex on Gamma on the faces of Gamma_h that reach further than
    OVERLAP / (k + 1)^2 * height beyond Gamma from the triangle in D (both: or from the other one)."""
    T, sign = background.tris.copy(), np.sign(_area(background.P[background.tris]))
    parent = np.arange(len(T))
    for turn in range(SPLIT_PASSES + 1):
        faces, t1, t2 = _interface(T, D)
        a, b = P[faces[:, 0]], P[faces[:, 1]]
        length, mid = np.linalg.norm(b - a, axis=1), 0.5 * (a + b)
        foot, normal = background.closest(mid)
        beyond = ((mid - foot) * normal).sum(axis=1)                                # > 0: out of Omega
        reach = beyond * length / (2 * np.abs(_area(P[T[t1]])))
        if both:
            reach = np.maximum(reach, -beyond * length / (2 * np.abs(_area(P[T[t2]]))))
        far = np.flatnonzero(reach > OVERLAP / (k + 1)**2)                          # False where reach is NaN
        if not len(far) or turn == SPLIT_PASSES:
            break
        touched, count = set(), len(P)
        for f in far[np.argsort(-reach[far])]:                                      # the worst first
            if touched & {t1[f], t2[f]}:
                continue                                                            # in the next pass
            Q = background.closest(a[f] + np.linspace(0.3, 0.7, 9)[:, None] * (b[f] - a[f]))[0]
            best, angle = None, SPLIT_ANGLE
            for q in Q[np.isfinite(Q).all(axis=1)]:
                V = np.vstack((P, q))
                halves = [_halves(T[t], faces[f], len(P)) for t in (t1[f], t2[f])]
                area = np.array([_area(V[h]) * sign[t] for h, t in zip(halves, (t1[f], t2[f]))])
                smallest = min(_min_angle(V[h]) for h in halves[:2 if both else 1])
                if (area > 0).all() and smallest >= angle:
                    best, angle = (V, halves), smallest
            if best is None:
                continue
            P, halves = best
            for t, h in zip((t1[f], t2[f]), halves):
                T[t] = h[0]
                T, D, sign, parent = np.vstack((T, h[1])), np.r_[D, D[t]], np.r_[sign, sign[t]], np.r_[parent, parent[t]]
            touched |= {t1[f], t2[f]}
        if len(P) == count:
            break
    if len(far):
        warnings.warn(f"universal meshes: {len(far)} faces of Gamma_h reach further beyond Gamma than advisable for "
                      f"degree {k} and cannot be split well, e.g. at {mid[far[reach[far].argmax()]]}; refine the "
                      "background mesh", stacklevel=3)
    old, n = len(background.tris), len(background.P)
    if len(P) == n:
        return mesh, D
    ngmesh = mesh.ngmesh.Copy()
    for p in P[n:]:
        ngmesh.Add(MeshPoint(Pnt(*p, 0)))
    E = ngmesh.Elements2D().NumPy()
    index = E["index"].copy()
    E["nodes"][:, :3] = T[:old] + 1
    for t in range(old, len(T)):
        ngmesh.Add(Element2D(int(index[parent[t]]), [int(i) + 1 for i in T[t]]))
    return Mesh(ngmesh), D


def _interface(T, D):
    """The faces (n, 2) between the triangles D (bool) and the rest, and their triangles in D and outside."""
    E = np.sort(T[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    owner = np.repeat(np.arange(len(T)), 3)
    order = np.lexsort((~D[owner], E[:, 1], E[:, 0]))                               # of two equal faces D first
    E, owner = E[order], owner[order]
    i = np.flatnonzero((E[1:] == E[:-1]).all(axis=1) & (D[owner[1:]] != D[owner[:-1]]))
    return E[i], owner[i], owner[i + 1]


def _halves(t, face, new):
    """The two triangles (2, 3) into which the vertex new on the given face cuts the triangle t."""
    return np.array([np.where(t == face[1], new, t), np.where(t == face[0], new, t)])


def _area(V):
    a, b = V[:, 1] - V[:, 0], V[:, 2] - V[:, 0]
    return 0.5 * (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])


def _min_angle(V):
    """The smallest angle (degrees) of the triangles V (n, 3, 2)."""
    small = 180.0
    for i in range(3):
        a, b = V[:, (i + 1) % 3] - V[:, i], V[:, (i + 2) % 3] - V[:, i]
        small = min(small, np.degrees(np.arctan2(np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]), (a * b).sum(axis=1))).min())
    return small


class _LevelSet(_Ray):
    """closest(X) for a level set: the closest points of {phi = 0} (phi need not be a distance)
    and the unit normals grad phi / |grad phi| there; NaN where none is found.

    Newton for (P - X) + lam grad phi(P) = 0, phi(P) = 0, with difference quotients, from Newton's
    iterates along grad phi. An error in the derivatives moves P along Gamma, not off it: the
    last steps solve phi(P) = 0 alone."""

    STEP = 1e-4         # of the difference quotients of grad phi, relative to the coordinates

    def __init__(self, mesh, phi):
        super().__init__(mesh, phi, tol=1e-12, maxit=50)

    def _onto(self, P, steps):
        for _ in range(steps):
            g = self.grad(P)
            P = P - (self.phi(P) / (g * g).sum(axis=1))[:, None] * g
        return P

    def _hessian(self, P):
        d = self.STEP * max(1.0, np.abs(P).max())
        H = np.stack([(self.grad(P + e) - self.grad(P - e)) / (2 * d) for e in d * np.eye(2)], axis=2)
        return 0.5 * (H + H.transpose(0, 2, 1))

    def closest(self, X):
        foot, normal = np.full(X.shape, np.nan), np.full(X.shape, np.nan)
        with np.errstate(all="ignore"):
            P = self._onto(X, 3)
            g = self.grad(P)
            lam = -((P - X) * g).sum(axis=1) / (g * g).sum(axis=1)
            todo = np.flatnonzero(np.isfinite(P).all(axis=1) & np.isfinite(lam))
            P, lam = P[todo], lam[todo]
            for _ in range(self.maxit):
                if not len(todo):
                    break
                Y, g = X[todo], self.grad(P)
                K = np.zeros((len(P), 3, 3))
                K[:, :2, :2] = np.eye(2) + lam[:, None, None] * self._hessian(P)
                K[:, :2, 2] = K[:, 2, :2] = g
                r = np.column_stack((P - Y + lam[:, None] * g, self.phi(P)))
                t = np.column_stack((-g[:, 1], g[:, 0])) / np.linalg.norm(g, axis=1)[:, None]
                minimum = np.einsum("ni,nij,nj->n", t, K[:, :2, :2], t) > 0.1    # 1 - distance * curvature
                K[~minimum, :2, :2] = np.eye(2)                                   # Gauss-Newton: descends
                ok = np.isfinite(K).all(axis=(1, 2)) & np.isfinite(r).all(axis=1)
                step = np.zeros((len(P), 3))
                step[ok] = np.linalg.solve(K[ok], -r[ok][:, :, None])[:, :, 0]
                P, lam = P + step[:, :2], lam + step[:, 2]
                small = np.linalg.norm(step[:, :2], axis=1) <= 1e-8 * np.maximum(1.0, np.abs(P).max(axis=1))
                done = ok & small & minimum
                if done.any():
                    Q = self._onto(P[done], 2)
                    g = self.grad(Q)
                    foot[todo[done]], normal[todo[done]] = Q, g / np.linalg.norm(g, axis=1)[:, None]
                go = ok & ~small
                todo, P, lam = todo[go], P[go], lam[go]
        return foot, normal


def equilateral_mesh(p0, p1, maxh):
    """The rectangle with corners p0 = (x0, y0), p1 = (x1, y1) covered by rows of triangles with
    horizontal edges, equilateral up to the stretch that fits the rows into the rectangle (edges
    of length about maxh); half triangles close every other row at the left and right sides. The
    boundaries are "bottom", "right", "top" and "left", as in MakeStructured2DMesh."""
    (x0, y0), (x1, y1) = p0, p1
    if not (x1 > x0 and y1 > y0 and maxh > 0):
        raise ValueError("equilateral_mesh: need x0 < x1, y0 < y1 and maxh > 0")
    nx = max(1, int(np.ceil((x1 - x0) / maxh - 1e-9)))
    ny = max(1, int(np.ceil((y1 - y0) / (maxh * np.sqrt(0.75)) - 1e-9)))
    ngmesh = NetgenMesh(dim=2)
    whole = np.arange(nx + 1)
    half = np.r_[0, np.arange(nx) + 0.5, nx]
    rows = [[ngmesh.Add(MeshPoint(Pnt(x0 + (x1 - x0) * i / nx, y0 + (y1 - y0) * j / ny, 0)))
             for i in (half if j % 2 else whole)] for j in range(ny + 1)]
    ngmesh.SetMaterial(1, "default")
    ngmesh.Add(FaceDescriptor(surfnr=1, domin=1, bc=1))
    for j in range(ny):
        low, high = rows[j], rows[j + 1]
        if j % 2 == 0:
            tris = ([(low[i], low[i + 1], high[i + 1]) for i in range(nx)]
                    + [(low[i], high[i + 1], high[i]) for i in range(nx + 1)])
        else:
            tris = ([(low[i], low[i + 1], high[i]) for i in range(nx + 1)]
                    + [(low[i + 1], high[i + 1], high[i]) for i in range(nx)])
        for t in tris:
            ngmesh.Add(Element2D(1, list(t)))
    sides = (("bottom", rows[0]), ("right", [r[-1] for r in rows]), ("top", rows[-1][::-1]),
             ("left", [r[0] for r in rows][::-1]))
    for number, (name, points) in enumerate(sides, start=1):
        for a, b in zip(points[:-1], points[1:]):
            ngmesh.Add(Element1D([a, b], index=number))
        ngmesh.SetBCName(number - 1, name)
    return Mesh(ngmesh)
