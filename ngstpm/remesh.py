"""Moving domains: a field of the old mesh brought to the new one.

    carry(old, D_old, new, D_new)      new := L2 projection of old, on every element of D_new.

The integrals are exact: every new triangle is cut along the triangles of the old mesh. The new
D_h also covers a strip that the old one did not (next to an advancing Gamma), where old has to
be continued:

    outside="zero"         by zero. The projection then never increases the L2 norm;
    outside="polynomial"   by the polynomial of the old element next to the strip;
    outside="transfer"     by the transfer path method from the old Gamma, where the value g is known:
                           g(y) + int_y^x (E q) . dl, y the closest point of x on the old Gamma and E q
                           the extrapolated old discrete gradient. Where no value is known on Gamma
                           (an interface), the path starts on the old Gamma_h, from the trace uhat.

With shift=d the values are taken along moving points: new(x) := P old(x - d(x)), d the
displacement since the old time (feet of particle paths, or a motion that follows Gamma).

    on_gamma(X, D, uhat, gradient)     the values on Gamma (at the points X) of a solution on D,
    values(old, D, X)                  a field at any points X.

2D, straight triangles. The two meshes need not have anything in common.
"""

from inspect import signature

import numpy as np
from ngsolve import (CF, FACET, TRIG, VOL, BilinearForm, BitArray, L2, FacetFESpace, GridFunction, InnerProduct,
                     IntegrationRule, LinearForm, NodeId, dx, x, y)
from ngsolve.comp import IntegrationRuleSpace

from ._ngstpm import Leaves
from .geometry import boundary_ds, boundary_facets, facet_set, whole_mesh

CHUNK = 256             # new triangles handled at once
SAME = 1e-13            # vertices equal up to SAME * (size of the mesh) are the same


def carry(old, D_old, new, D_new, outside="zero", *, gradient=None, gamma=None, data=None, trace=None,
          shift=None, facets=None):
    """Set the GridFunction new, on the elements D_new of its mesh, to the L2 projection of old
    (a GridFunction on the elements D_old of another mesh), continued outside D_old as said above.

    old, new: L2 or VectorL2 spaces, restricted to D_old and D_new or not; new needs all its dofs on an
    element to itself. D_old, D_new: element BitArrays (None: the whole mesh).
    gamma: the old Gamma, for outside="polynomial" and "transfer", an explicit geometry
    (ParametricCurve, ...) or a level set. It chooses the element that is continued: the old one next
    to the point of Gamma closest to the centroid of the new triangle, one for the whole triangle.
    Optional for "polynomial": without it, the old element of the face of Gamma_h nearest to the centroid.
    gradient: outside="transfer" only, the discrete gradient of old, grad u and not the flux q = -grad u:
    a GridFunction (VectorL2 on D_old; with trace also for vector fields, grad u by rows), or a CF such
    as -q, which is projected on polynomials of the degree of its GridFunctions, at least that of old.
    data: the value of old on the old Gamma, a function g(X, Y) of the coordinates or of points
    (n, 2) -> (n,), on numpy arrays; default 0. Scalar fields only.
    trace: outside="transfer", instead of gamma and data: the old uhat (a GridFunction, FacetFESpace). Each new
    triangle takes the face F of the old Gamma_h nearest to its centroid: the value at x is uhat(y) +
    int_y^x (E q) . dl, y the orthogonal projection of x on the line of F, E q from the old element of F.
    shift: a vector GridFunction d on the new mesh, polynomial on each element. The triangles with the
    vertices x - d(x) are cut along the old mesh; exact if d is linear on each element (else a point
    near an old edge may take the polynomial of the neighbour, and the quadrature is not exact).
    facets: the Gamma_h of D_old, if it is not the faces between D_old and the rest of its mesh but part of the
    boundary of the mesh (a facet BitArray or a boundary Region, as for transfer_paths).
    Returns the fraction of the area of D_new that D_old did not cover, element by element (ne,).
    """
    if outside not in ("zero", "polynomial", "transfer"):
        raise ValueError(f"carry: outside must be 'zero', 'polynomial' or 'transfer', not {outside!r}")
    if trace is not None and (outside != "transfer" or gamma is not None or data is not None):
        raise ValueError("carry: trace belongs to outside='transfer' and replaces gamma and data")
    if outside == "transfer" and gamma is None and trace is None:
        raise ValueError("carry: outside='transfer' needs the old Gamma (gamma=...) or the old trace (trace=...)")
    if (outside == "transfer") != (gradient is not None):
        raise ValueError("carry: gradient belongs to outside='transfer'")
    if outside == "transfer" and old.dim != 1 and trace is None:
        raise ValueError("carry: outside='transfer' without trace is for scalar fields")
    if old.dim != new.dim:
        raise ValueError(f"carry: old has {old.dim} components, new has {new.dim}")
    D_old, D_new = (whole_mesh(f.space.mesh) if D is None else D for f, D in ((old, D_old), (new, D_new)))
    gradient = _gradient(gradient, old, D_old)
    O, N = _Triangles(old.space.mesh, D_old), _Triangles(new.space.mesh, D_new)
    k = max(old.space.globalorder, 0 if gradient is None else gradient.space.globalorder + 1)
    kn = new.space.globalorder
    rule = IntegrationRule(TRIG, k + kn)
    xi, w = np.array([p[:2] for p in rule.points]), 2 * np.array(rule.weights)      # weights: sum 1
    basis = _Basis(kn)
    V = N.V if shift is None else N.V.copy()                                       # the triangles to be cut
    if shift is not None:
        V[N.active] -= _at(shift, N, np.repeat(N.active, 3), N.V[N.active].reshape(-1, 2)).reshape(-1, 3, 2)
        if (_signed(V[N.active]) * _signed(N.V[N.active]) <= 0).any():
            raise RuntimeError("carry: shift turns a new triangle over")
    centroids = V[N.active].mean(axis=1)
    if outside == "zero":
        nearest = None
    elif trace is not None:
        k = max(k, trace.space.globalorder)
        rule = IntegrationRule(TRIG, k + kn)
        xi, w = np.array([p[:2] for p in rule.points]), 2 * np.array(rule.weights)
        extension = _FaceTransfer(gradient, trace, O, D_old, k, facets)
        nearest = extension.nearest
    elif gamma is None:
        faces = _Faces(O, D_old, facets)
        nearest = lambda X: faces.owner[faces.nearest(X)]
    else:
        closest = _closest(old.space.mesh, gamma)
        nearest = lambda X: O.next_to(closest, X)

    if outside == "polynomial":
        extension = lambda e, X: _at(old, O, e, X)
    elif outside == "transfer" and trace is None:
        extension = _Transfer(gradient, O, closest, data, k)

    dofs, uncovered = np.zeros((len(N.V), basis.n, old.dim)), np.zeros(len(N.V))
    for start in range(0, len(N.active), CHUNK):
        el = N.active[start:start + CHUNK]                                         # new triangles
        i, o, T = _pieces(V, O, el)
        area = _area(T) / _area(V[el])[i]                                          # relative to the new triangle
        X = np.einsum("qv,pvi->pqi", _bary(xi), T).reshape(-1, 2)
        own, into = np.repeat(o, len(w)), np.repeat(i, len(w))
        if shift is not None:                                                  # back to the new triangle, then x - d(x)
            T = np.einsum("pqv,pvi->pqi", _bary_in(V[el[into]], X)[:, None], N.V[el[into]])[:, 0]
            X, ref = T - _at(shift, N, el[into], T), N.reference(el[into], T)
        else:
            ref = N.reference(el[into], X)
        weight, phi = (area[:, None] * w).reshape(-1, 1), basis(ref)
        value = _at(old, O, own, X)
        rest = 1 - np.bincount(i, area, len(el))
        rest[rest < 1e-11] = 0
        if nearest is not None:                                                    # E on K, minus E on the covered part
            open_ = rest > 0
            src = np.zeros(len(el), dtype=int)
            if open_.any():
                src[open_] = nearest(centroids[start:start + CHUNK][open_])
            use = open_[into]
            if use.any():
                value[use] -= extension(src[into[use]], X[use])
            j = np.repeat(np.flatnonzero(open_), len(w))
            Y = np.einsum("qv,pvi->pqi", _bary(xi), N.V[el[open_]]).reshape(-1, 2)
            if len(j):
                ref = N.reference(el[j], Y)
                if shift is not None:
                    Y = Y - _at(shift, N, el[j], Y)
                value, phi = np.vstack((value, extension(src[j], Y))), np.vstack((phi, basis(ref)))
                weight, into = np.vstack((weight, np.tile(w, open_.sum())[:, None])), np.r_[into, j]
        c = np.zeros((len(el), basis.n, old.dim))
        np.add.at(c, into, weight[:, :, None] * phi[:, :, None] * value[:, None, :])
        dofs[el], uncovered[el] = c, rest
    _set(new, D_new, basis, dofs, 2 * kn)
    return uncovered


def values(gf, D, X, facets=None):
    """The GridFunction gf (an L2 field on the elements D of its mesh) at the points X (n, 2): (n, dim).
    Points outside D_h take the polynomial of the element of the nearest face of Gamma_h (facets: as for carry).
    D=None: the whole mesh."""
    D, X = whole_mesh(gf.space.mesh) if D is None else D, np.asarray(X, dtype=float)
    O = _Triangles(gf.space.mesh, D)
    return _at(gf, O, _locate(O, D, X, facets), X)


def on_gamma(X, D, trace, gradient, facets=None):
    """The solution at the points X (n, 2) of Gamma: trace (uhat, FacetFESpace) at the projection of X on the
    nearest face of Gamma_h plus the path integral of gradient. (n, dim). gradient, facets: as for carry.
    D=None: the whole mesh."""
    D, X = whole_mesh(trace.space.mesh) if D is None else D, np.asarray(X, dtype=float)
    gradient = _gradient(gradient, trace, D)
    O = _Triangles(trace.space.mesh, D)
    k = max(trace.space.globalorder, gradient.space.globalorder + 1)
    transfer = _FaceTransfer(gradient, trace, O, D, k, facets)
    return transfer(transfer.nearest(X), X)


def _gradient(gradient, u, D):
    """gradient as a GridFunction: a CF (e.g. -q_h) is projected, elementwise on D."""
    if gradient is None or isinstance(gradient, GridFunction):
        return gradient
    order = max([u.space.globalorder] + [g.space.globalorder for g in Leaves(gradient)[2]])
    g = GridFunction(L2(u.space.mesh, order=order, dim=gradient.dim))
    g.Set(CF(tuple(gradient[i] for i in range(gradient.dim))), definedonelements=D)
    return g


def _on_points(data):
    """data, g(X, Y) or a function of points (n, 2), as the latter."""
    try:
        needed = [p for p in signature(data).parameters.values()
                  if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and p.default is p.empty]
    except (TypeError, ValueError):
        return data
    return (lambda P: data(P[:, 0], P[:, 1])) if len(needed) == 2 else data


def _locate(O, D, X, facets=None):
    """The element of D that contains X, else the one of the nearest face of Gamma_h: (n,)."""
    nr = np.array(O.mesh(X[:, 0].copy(), X[:, 1].copy())["nr"]).astype(int).reshape(-1)
    active = np.zeros(len(O.V), dtype=bool)
    active[O.active] = True
    out = (nr < 0) | ~active[np.maximum(nr, 0)]
    if out.any():
        faces = _Faces(O, D, facets)
        nr[out] = faces.owner[faces.nearest(X[out])]
    return nr


class _Triangles:
    """A mesh as arrays: V (ne, 3, 2) the vertices in the order of the reference triangle, active the
    numbers of the elements D."""

    def __init__(self, mesh, D):
        if mesh.dim != 2:
            raise NotImplementedError("ngstpm.remesh: 2D only")
        E, X = mesh.ngmesh.Elements2D().NumPy(), mesh.ngmesh.Coordinates()
        if len(X) != mesh.nv or not (E["np"] == 3).all():
            raise ValueError("ngstpm.remesh: the meshes must consist of straight triangles")
        self.mesh, self.V = mesh, X[E["nodes"][:, :3].astype(int) - 1][:, :, :2]
        self.active = np.flatnonzero(np.array(list(D), dtype=bool))
        V, self.inverse = self.V[self.active], np.full((len(self.V), 2, 2), np.nan)     # others may have no area
        self.inverse[self.active] = np.linalg.inv(np.stack((V[:, 0] - V[:, 2], V[:, 1] - V[:, 2]), axis=2))

    def reference(self, e, X):
        """Reference coordinates (n, 2) in the elements e (n,) of the points X (n, 2)."""
        return np.einsum("nij,nj->ni", self.inverse[e], X - self.V[e, 2])

    def next_to(self, closest, X):
        """The active element that contains, or is nearest to, the point of Gamma closest to X (n, 2)."""
        Y, a = closest(X), self.active
        if np.isnan(Y).any():
            raise RuntimeError(f"carry: no closest point of the old Gamma found for {X[np.isnan(Y).any(axis=1)][0]}")
        out = np.zeros(len(Y), dtype=int)
        for s in range(0, len(Y), CHUNK):
            l = np.einsum("eij,nej->nei", self.inverse[a], Y[s:s + CHUNK, None] - self.V[a, 2])
            out[s:s + CHUNK] = a[np.minimum(l.min(axis=2), 1 - l.sum(axis=2)).argmax(axis=1)]
        return out


class _Basis:
    """Orthonormal polynomials of degree <= k on the reference triangle (measure of total mass 1)."""

    def __init__(self, k):
        self.k, self.n = k, (k + 1) * (k + 2) // 2
        rule = IntegrationRule(TRIG, 2 * k)
        self.C = np.eye(self.n)
        for _ in range(2):                                                         # twice: round-off
            P = self(np.array([p[:2] for p in rule.points]))
            G = P.T @ (2 * np.array(rule.weights)[:, None] * P)
            self.C = np.linalg.solve(np.linalg.cholesky(G), self.C.T).T

    def __call__(self, xi):
        a, b = (np.polynomial.legendre.legvander(2 * xi[:, i] - 1, self.k) for i in (0, 1))
        P = np.stack([a[:, i] * b[:, j] for i in range(self.k + 1) for j in range(self.k + 1 - i)], axis=1)
        return P @ self.C


class _Transfer:
    """outside="transfer": g(y) + int_y^x (E q) . dl with the polynomial E q of the given element."""

    def __init__(self, gradient, triangles, closest, data, k):
        self.q, self.O, self.closest = gradient, triangles, closest
        self.data = None if data is None else _on_points(data)
        t, w = np.polynomial.legendre.leggauss(k // 2 + 1)
        self.t, self.w = 0.5 * (t + 1), 0.5 * w

    def __call__(self, e, X):
        Y = self.closest(X)
        if np.isnan(Y).any():
            raise RuntimeError(f"carry: no closest point of the old Gamma found for {X[np.isnan(Y).any(axis=1)][0]}")
        u = np.zeros(len(X)) if self.data is None else self.data(Y) * np.ones(len(X))
        for t, w in zip(self.t, self.w):
            u += w * (_at(self.q, self.O, e, Y + t * (X - Y)) * (X - Y)).sum(axis=1)
        return u[:, None]


class _Faces:
    """The faces of the Gamma_h of D: owner (element of D), a, d (from the one end to the other), numbers."""

    def __init__(self, triangles, D, facets=None):
        mesh = triangles.mesh
        facets = boundary_facets(mesh, D)[0] if facets is None else facet_set(mesh, facets)
        faces = np.flatnonzero(np.array(list(facets), dtype=bool))
        if not len(faces):
            raise ValueError("ngstpm.remesh: this element set has no face Gamma_h; if Gamma_h is part of the "
                             "boundary of the mesh (outline_mesh), pass facets=mesh.Boundaries(...)")
        active = np.zeros(len(triangles.V), dtype=bool)
        active[triangles.active] = True
        X = mesh.ngmesh.Coordinates()
        facets = [mesh.facets[int(f)] for f in faces]
        ends = np.array([[v.nr for v in f.vertices] for f in facets])
        self.owner = np.array([next(e.nr for e in f.elements if active[e.nr]) for f in facets])
        self.a, self.d = X[ends[:, 0], :2], X[ends[:, 1], :2] - X[ends[:, 0], :2]
        self.length2, self.numbers = (self.d**2).sum(axis=1), faces

    def nearest(self, X):
        """The face nearest to X (n, 2)."""
        out = np.zeros(len(X), dtype=int)
        for s in range(0, len(X), CHUNK):
            r = X[s:s + CHUNK, None] - self.a
            t = np.clip((r * self.d).sum(axis=2) / self.length2, 0, 1)
            out[s:s + CHUNK] = ((r - t[:, :, None] * self.d)**2).sum(axis=2).argmin(axis=1)
        return out


class _FaceTransfer(_Faces):
    """trace=uhat: uhat(y) + int_y^x (E q) . dl, y the projection of x on the line of a face of Gamma_h."""

    def __init__(self, gradient, trace, triangles, D, k, facets=None):
        super().__init__(triangles, D, facets)
        self.q, self.O, mesh, faces = gradient, triangles, triangles.mesh, self.numbers
        # Legendre coefficients of uhat on the faces, s = (x - a) . d / |d|^2 in (0, 1)
        P0 = FacetFESpace(mesh, order=0)
        dofs = np.array([P0.GetDofNrs(NodeId(FACET, int(f)))[0] for f in faces])
        scale = np.c_[self.d / self.length2[:, None], -(self.a * self.d).sum(axis=1) / self.length2,
                      1 / np.sqrt(self.length2)]
        g = [GridFunction(P0) for _ in range(4)]
        for i in range(4):
            g[i].vec.FV().NumPy()[dofs] = scale[:, i]
        t = 2 * (g[0] * x + g[1] * y + g[2]) - 1
        v, m = P0.TestFunction(), trace.space.globalorder
        dS = boundary_ds(mesh, D, facets, bonus_intorder=2 * m)
        legendre = [CF(1), t]
        for j in range(1, m):
            legendre.append(((2 * j + 1) * t * legendre[j] - j * legendre[j - 1]) / (j + 1))
        self.c = np.empty((len(faces), m + 1, trace.dim))
        for j in range(m + 1):
            for i in range(trace.dim):
                f = LinearForm(P0)
                f += (2 * j + 1) * g[3] * (trace if trace.dim == 1 else trace[i]) * legendre[j] * v * dS
                f.Assemble()
                self.c[:, j, i] = f.vec.FV().NumPy()[dofs]
        t, w = np.polynomial.legendre.leggauss(k // 2 + 1)
        self.t, self.w = 0.5 * (t + 1), 0.5 * w

    def __call__(self, face, X):
        s = ((X - self.a[face]) * self.d[face]).sum(axis=1) / self.length2[face]
        Y = self.a[face] + s[:, None] * self.d[face]
        P = np.polynomial.legendre.legvander(2 * s - 1, self.c.shape[1] - 1)
        u = np.einsum("nj,nji->ni", P, self.c[face])
        for t, w in zip(self.t, self.w):
            L = _at(self.q, self.O, self.owner[face], Y + t * (X - Y)).reshape(len(X), -1, 2)
            u += w * np.einsum("nij,nj->ni", L, X - Y)
        return u


def _closest(mesh, gamma):
    if hasattr(gamma, "closest"):
        return lambda X: np.asarray(gamma.closest(X)[0])
    from .universal import _LevelSet
    level_set = _LevelSet(mesh, gamma)
    return lambda X: level_set.closest(X)[0]


def _bary(xi):
    return np.column_stack((xi, 1 - xi.sum(axis=1)))


def _at(gf, triangles, e, X):
    """The polynomials of gf on the elements e (n,) at the points X (n, 2), inside or not: (n, dim)."""
    if not len(X):
        return np.zeros((0, gf.dim))
    mesh, xi = triangles.mesh, triangles.reference(e, X)
    c = triangles.V[triangles.active[0]].mean(axis=0)
    points = np.repeat(np.atleast_1d(mesh(np.array([c[0]]), np.array([c[1]]))), len(X))
    points["x"], points["y"], points["nr"] = xi[:, 0], xi[:, 1], e
    return np.asarray(gf(points)).reshape(len(X), gf.dim)


def _area(T):
    a, b = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    return 0.5 * np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])


def _signed(T):
    a, b = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]


def _bary_in(T, X):
    """Barycentric coordinates (n, 3) of the points X (n, 2) in the triangles T (n, 3, 2)."""
    cross = lambda a, b: a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    l = np.stack([cross(T[:, (i + 1) % 3] - X, T[:, (i + 2) % 3] - X) for i in range(3)], axis=1)
    return l / _signed(T)[:, None]


def _pieces(V, O, el):
    """The intersections of the new triangles el with the active old ones, cut into triangles:
    index into el (p,), old element (p,), vertices (p, 3, 2)."""
    A, B = V[el], O.V[O.active]
    size = SAME * np.abs(O.V).max()
    same = np.zeros(len(el), dtype=bool)
    if len(V) == len(O.V):                                                       # moved copy of the old mesh
        is_old = np.zeros(len(O.V), dtype=bool)
        is_old[O.active] = True
        same = is_old[el] & (np.abs(A - O.V[el]) <= size).all(axis=(1, 2))
    lo, hi = B.min(axis=1), B.max(axis=1)
    a0, a1 = A.min(axis=1), A.max(axis=1)
    hit = ((lo[None] < a1[:, None]) & (hi[None] > a0[:, None])).all(axis=2) & ~same[:, None]
    i, j = np.nonzero(hit)
    P, m = _clip(A[i], B[j])
    ks, ts = [np.flatnonzero(same)], [A[same]]
    os = [el[same]]
    for v in range(1, P.shape[1] - 1):                                             # fan from the vertex 0
        go = m > v + 1
        T = np.stack((P[go, 0], P[go, v], P[go, v + 1]), axis=1)
        big = _area(T) > 1e-14 * _area(A[i[go]])
        ks.append(i[go][big]), ts.append(T[big]), os.append(O.active[j[go][big]])
    return np.concatenate(ks), np.concatenate(os), np.concatenate(ts)


def _clip(A, B):
    """The convex polygons A[n] cap B[n] (triangles): vertices (n, m, 2), and their number (n,)."""
    n = len(A)
    P, count = A, np.full(n, 3)
    cross = lambda a, b: a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    turn = np.sign(cross(B[:, 1] - B[:, 0], B[:, 2] - B[:, 0]))
    for v in range(3):
        a, b = B[:, v], B[:, (v + 1) % 3]
        m = P.shape[1]
        d = turn[:, None] * cross((b - a)[:, None], P - a[:, None])                # > 0: inside
        valid = np.arange(m) < count[:, None]
        nxt = np.where(np.arange(m) + 1 < count[:, None], np.arange(m) + 1, 0)
        Q, e = np.take_along_axis(P, nxt[:, :, None], axis=1), np.take_along_axis(d, nxt, axis=1)
        cuts = valid & (d * e < 0)
        t = np.divide(d, d - e, out=np.zeros_like(d), where=cuts)
        out = np.stack((P, P + t[:, :, None] * (Q - P)), axis=2).reshape(n, 2 * m, 2)
        keep = np.stack((valid & (d >= 0), cuts), axis=2).reshape(n, 2 * m)
        order = np.argsort(~keep, axis=1, kind="stable")
        count = keep.sum(axis=1)
        P = np.take_along_axis(out, order[:, :, None], axis=1)[:, :max(count.max(initial=0), 1)]
    return P, count


def _set(new, D_new, basis, dofs, order):
    """new := the piecewise polynomial with the coefficients dofs (ne, n, dim), on D_new."""
    mesh, V = new.space.mesh, new.space
    irs = IntegrationRuleSpace(mesh, order=order)
    rules = irs.GetIntegrationRules()
    xi = np.array([p[:2] for p in rules[TRIG].points])
    values = np.einsum("qj,ejd->eqd", basis(xi), dofs)
    where = np.array([list(irs.GetDofNrs(el)) for el in mesh.Elements(VOL)])
    fields = []
    for d in range(new.dim):
        fields.append(GridFunction(irs))
        fields[-1].vec.FV().NumPy()[where.ravel()] = values[:, :, d].ravel()
    u, v = V.TnT()
    dV = dx(definedonelements=D_new, intrules=rules)
    M, f = BilinearForm(V), LinearForm(V)
    M += InnerProduct(u, v) * dV
    f += InnerProduct(fields[0] if new.dim == 1 else CF(tuple(fields), dims=tuple(v.dims)), v) * dV
    M.Assemble(), f.Assemble()
    on, free = BitArray(V.ndof), V.FreeDofs()                                      # V may have dofs outside D_new: 0 there
    on.Clear()
    for el in mesh.Elements(VOL):
        if D_new[el.nr]:
            for i in V.GetDofNrs(el):
                if free[i]:
                    on.Set(i)
    new.vec.data = M.mat.Inverse(on, inverse="sparsecholesky") * f.vec
