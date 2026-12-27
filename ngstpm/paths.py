"""Quasi-normal transfer paths from Gamma_h to Gamma (Cockburn-Solano)."""

import itertools

import numpy as np
from ngsolve import (CF, EDGE, H1, VERTEX, Discontinuous, ElementId, FacetFESpace, Grad, GridFunction, Id, IfPos,
                     InnerProduct, L2, NodeId, OuterProduct, Parameter, VOL, specialcf, sqrt, x, y, z)

from ._ngstpm import SideEval
from .geometry import boundary_facets, facet_set, whole_mesh


def _floor(v, eps=1e-12):
    return IfPos(v - eps, v, eps)


LEVEL_SET_KINDS = ("quasi-normal", "facet-normal", "vertical")   # the kinds a level set (a callable) supports
ORDER = 6                                               # default degree of the ell, sigma fields
SPREAD = 0.1                                            # the faces' nodes reach this far beyond their ends (pair looks there)
CHECK = 0.05                                            # largest |phi(target)| / |grad phi| allowed, in element sizes


class TransferPath:
    """The straight transfer paths x -> target = x + ell sigma from Gamma_h of
    the element set D (one side) to Gamma; returned by transfer_paths.

    mesh, elements (D), geo, kind: what the paths were built from;
    facets   BitArray of the facets of Gamma_h of this side.
    ell      scalar CF, the signed length (> 0 in Omega_1, < 0 in Omega_2);
    sigma    unit vector CF, the direction;
    target   vector CF, the end x + ell sigma of the path, on Gamma;
    target_normal  unit normal of Gamma at target, from Omega_1 to Omega_2:
             normal(phi, *target) for a level set, sigma for closest-point paths.
    grad_d   matrix CF, the surface gradient on Gamma_h of d = ell sigma,
             grad d (I - n n^T), (grad d)_ij = d_j d_i, n the unit normal of the
             face of Gamma_h (for RegionIntegral, whose Jacobian only sees
             grad d acting on tangent vectors). Only the tangential part: it is
             valid only at points of Gamma_h (facet integration points, where
             specialcf.normal is the face normal), and it is NOT an extension of
             grad d into the element or the patch (the normal part of grad d
             would depend on how d is extended off Gamma_h; on volume points,
             where specialcf.normal is 0, the CF is the plain product rule).
             None for the legacy "facet-normal" kind.
    ell, sigma, grad_d and the start x of target are SideEval nodes: evaluated on
    the element of D at the integration point (an interface measure redirects
    them to the partner element).

    Data at the end of the path: a callable of the coordinates, g(X, Y), is
    evaluated there as g(*p.target) (a vector CF unpacks into its components).
    """

    def __init__(self, mesh, elements, facets, geo, kind, ell, sigma, target, target_normal, grad_d=None,
                 residual=None):
        self.mesh, self.elements, self.facets, self.geo, self.kind = mesh, elements, facets, geo, kind
        self.ell, self.sigma, self.target, self.target_normal = ell, sigma, target, target_normal
        self.grad_d = grad_d
        self.residual = residual        # "quasi-normal": distance of the targets to Gamma, see transfer_paths


def transfer_paths(mesh, geo, D=None, *, kind=None, order=ORDER, facets=None, tol=1e-12, maxit=50,
                   check=True, continuous=False):
    """The TransferPath of the element set D (one side) to Gamma.

    geo: a level set phi (callable of the coordinate CFs, Gamma = {phi = 0}),
    or an explicit geometry (ParametricCurve, BSplineCurve, PointCloud, Outline; with an
    Outline an element may have faces of Gamma_h on one of its pieces only).
    kind: how sigma is chosen; geo.kinds (LEVEL_SET_KINDS for a level set)
    lists the supported ones, the first is the default:
      "quasi-normal"  sigma = grad phi / |grad phi| at x, ell by Newton on
                      phi(x + ell sigma) = 0 (level sets), pointwise at nodes of
                      the faces of Gamma_h, to the tolerance tol (a distance, in
                      element sizes; or to rounding) in at most maxit steps, or a
                      RuntimeError is raised. phi must depend on its arguments only;
      "closest"       the path ends at the closest point of Gamma, sigma is the
                      normal of Gamma there (explicit geometries; h below the
                      reach of Gamma);
      "facet-normal"  sigma = the outward facet normal (level sets). Legacy, not
                      for computing: on unfitted meshes these paths can miss Gamma.
      "vertical"      sigma = +-e_d (the last coordinate direction), the sign of
                      d phi / d x_d at x (from Omega_1 to Omega_2), ell by the same
                      Newton (level sets; MATLAB's SmoothCurveHorizontal
                      mapping="vertical"); target_normal is still the normal of
                      Gamma at the target. It assumes Gamma is a graph over
                      x_1..x_{d-1} and d phi / d x_d keeps its sign on each
                      element of Gamma_h (not checked).
    order: polynomial degree of the elementwise fields ell, sigma (not k, the degree of the spaces).
    D: element BitArray (default: the whole mesh).
    facets: facet BitArray of Gamma_h (default: boundary_facets(mesh, D), the
    faces between an element of D and one outside D), or a boundary Region. Pass
    it when Gamma_h is part of the mesh boundary, e.g. mesh.Boundaries("interface")
    on the mesh of one side (two meshes, outline_mesh). A ValueError is raised if there is none.
    check ("quasi-normal"): the fields ell, sigma fit the pointwise paths on the
    faces of each element; p.residual is the largest distance |phi| / |grad phi|
    of a target to Gamma, over the faces of Gamma_h, in units of the size of the
    element. A RuntimeError is raised if it exceeds CHECK (check=True), or the
    number given as check; check=False only stores it.
    continuous: the space the paths are represented in. False (default): a
    discontinuous space, the elementwise fields above (smooth over folds of the
    pointwise paths, double-valued at the vertices of Gamma_h). True (2D,
    kinds "closest" and "quasi-normal"): a continuous space, the fields of
    _trace_paths (single-valued at the vertices, equal to the geometry of
    extended_elements; plain polynomial extrapolation beyond the facet ends):
    target = x + d with d the trace on Gamma_h of an H1 field
    of degree order interpolating the pointwise paths at the Gauss-Lobatto
    nodes of each facet (each vertex evaluated once), sigma = d / ell, the unit
    direction of d, ell = d . sigma, signed by the interpolated pointwise
    direction; extended_elements(p, k, geometry_order=order) has X_F = target.
    """
    D = whole_mesh(mesh) if D is None else D
    facets = boundary_facets(mesh, D)[0] if facets is None else facet_set(mesh, facets)
    if not facets.NumSet():
        raise ValueError("transfer_paths: Gamma_h is empty; if it is part of the boundary of the mesh (outline_mesh, "
                         "two meshes), pass facets=mesh.Boundaries(...)")
    kinds = getattr(geo, "kinds", LEVEL_SET_KINDS)
    kind = kinds[0] if kind is None else kind
    if kind not in kinds:
        raise ValueError(f"kind {kind!r} not supported by this geometry; supported: {kinds}")
    if continuous:
        return _trace_transfer_paths(mesh, geo, D, facets, kind, order, tol, maxit, check)
    residual = None
    if kind == "closest":
        ell, sigma, grad_d = _closest_point_paths(mesh, geo, D, order, facets=facets)
    elif kind == "quasi-normal":
        ray = _Ray(mesh, geo, tol, maxit)
        ell, sigma, grad_d = _closest_point_paths(mesh, ray, D, order, facets=facets, spread=SPREAD)
        residual = _target_residual(mesh, ray, D, facets, ell, sigma, order)
        limit = CHECK if check is True else check
        if limit is not False and limit is not None and residual > limit:
            raise RuntimeError(f"transfer_paths: the targets are off Gamma by {residual:.1e} element sizes "
                               f"(allowed: {limit:.1e}); refine the mesh, raise order or pass check=False")
    else:
        ell, sigma, grad_d = _level_set_paths(mesh, geo, D, order, kind=kind)
    side = lambda cf: SideEval(cf, None, mesh, D)          # on this side's element (or its partner)
    ell, sigma = side(ell), side(sigma)
    grad_d = None if grad_d is None else side(grad_d)
    # on the partner of an interface measure the path ends at the integration point's xbar
    target = SideEval(side(CF((x, y, z)[:mesh.dim])) + ell * sigma, None, mesh, D, path_end=True)
    nbar = sigma if kind == "closest" else normal(geo, *target).Compile()   # target once per point, not per use
    return TransferPath(mesh, D, facets, geo, kind, ell, sigma, target, nbar, grad_d, residual)


def _trace_transfer_paths(mesh, geo, D, facets, kind, order, tol, maxit, check):
    """transfer_paths(..., continuous=True): see _trace_paths."""
    if mesh.dim != 2:
        raise NotImplementedError("transfer_paths: continuous=True is 2D only")
    if kind not in ("closest", "quasi-normal"):
        raise NotImplementedError(f"transfer_paths: continuous=True supports the kinds 'closest' and "
                                  f"'quasi-normal', not {kind!r}")
    ray = None if kind == "closest" else _Ray(mesh, geo, tol, maxit)
    gfs, hmax = _trace_paths(mesh, geo if ray is None else ray, D, facets, order, batch=ray is None)
    d, s = CF(tuple(gfs[:2])), CF(tuple(gfs[2:]))
    length = sqrt(InnerProduct(d, d))
    sign = IfPos(InnerProduct(d, s), 1.0, -1.0)            # the convention of ell: that of the pointwise paths
    # the direction of d; where d vanishes (to rounding) the interpolated pointwise direction
    sigma = IfPos(length - 1e-10 * hmax, sign / _floor(length, 1e-300) * d, s / _floor(sqrt(InnerProduct(s, s))))
    ell = InnerProduct(d, sigma)
    grad_d = CF(tuple(Grad(g) for g in gfs[:2]), dims=(2, 2)) * (Id(2) - OuterProduct(*[specialcf.normal(2)] * 2))
    residual = None
    if ray is not None:
        residual = _target_residual(mesh, ray, D, facets, ell, sigma, order)
        limit = CHECK if check is True else check
        if limit is not False and limit is not None and residual > limit:
            raise RuntimeError(f"transfer_paths: the targets are off Gamma by {residual:.1e} element sizes "
                               f"(allowed: {limit:.1e}); refine the mesh, raise order or pass check=False")
    side = lambda cf: SideEval(cf, None, mesh, D)
    ell, sigma, grad_d = side(ell), side(sigma), side(grad_d)
    target = SideEval(side(CF((x, y))) + side(d), None, mesh, D, path_end=True)
    nbar = sigma if kind == "closest" else normal(geo, *target).Compile()
    p = TransferPath(mesh, D, facets, geo, kind, ell, sigma, target, nbar, grad_d, residual)
    p._trace = gfs                      # d_x, d_y, s_x, s_y (diagnostics)
    return p


def _trace_paths(mesh, geo, inner, facets, order, batch):
    """The pointwise paths of the facets of Gamma_h as continuous piecewise
    polynomials of degree m = order on Gamma_h (2D): four GridFunctions of
    H1(mesh, order=m), d = xbar - x and the pointwise sigma, whose traces on
    each facet F interpolate the paths at the m + 1 Gauss-Lobatto nodes of F.
    Only the vertex and edge dofs of Gamma_h are set, the rest is zero.

    The paths are evaluated as in ExtendedElements._build_maps (one group per
    facet, in increasing facet number: its two vertices and its interior nodes;
    a vertex keeps its first evaluation; batch: one geo.closest call for all
    groups), so d coincides with its X_F - x. The H1 basis is hierarchical:
    the vertex dofs are the vertex values (the vertex functions are the
    barycentric coordinates, linear on F); the m - 1 edge dofs of F solve the
    interpolation at the interior nodes, the edge shape functions evaluated
    through the owner of F (those of other edges vanish on F). On the line of
    F the owner's polynomial is the edge polynomial, also beyond the ends.
    Returns the GridFunctions and the largest facet length."""
    from .extended import _lobatto01
    V = H1(mesh, order=order)
    verts = np.array([v.point for v in mesh.vertices])[:, :2]
    fs = [(f.nr, [v.nr for v in f.vertices], [e.nr for e in f.elements if inner[e.nr]][0])
          for f in mesh.facets if facets[f.nr]]
    lob = _lobatto01(order)[1:-1]
    groups = [np.vstack([verts[ab], np.outer(1 - lob, verts[ab[0]]) + np.outer(lob, verts[ab[1]])]) for _, ab, _ in fs]
    if batch:                           # explicit geometry: one call for all points
        P, N = (np.asarray(a, dtype=float)[:, :2] for a in geo.closest(np.vstack(groups)))
        cut = np.cumsum([len(g) for g in groups])[:-1]
        out = list(zip(np.split(P, cut), np.split(N, cut)))
    else:                               # the ray's tolerance is relative to the size of the group: one facet
        out = [geo.closest(X) for X in groups]
    vals = np.zeros((V.ndof, 4))
    inner_vals = []
    for (_, ab, _), (P, N), X in zip(fs, out, groups):
        rows = np.column_stack((P - X, N))
        for j, v in enumerate(ab):
            dof = V.GetDofNrs(NodeId(VERTEX, v))[0]
            if not vals[dof].any():     # first evaluation (a path data row is never all zero: |N| = 1)
                vals[dof] = rows[j]
        inner_vals.append(rows[2:])
    mips, trafos = [], []               # the interior nodes, on the owner of each facet (kept: mips refer to it)
    for (_, ab, K), X in zip(fs, groups):
        trafo = mesh.GetTrafo(ElementId(VOL, K))
        trafos.append(trafo)
        p0, *pi = (np.array(trafo(*xi).point)[:2] for xi in ([0, 0], [1, 0], [0, 1]))
        M = np.column_stack([q - p0 for q in pi])
        mips.append([trafo(*np.linalg.solve(M, Xi - p0)) for Xi in X[2:]])
    g = GridFunction(V)
    at = lambda: np.array([[g(mp) for mp in m] for m in mips])           # (facets, m - 1)
    linear = []
    for c in range(4):
        g.vec.FV().NumPy()[:] = vals[:, c]
        linear.append(at())
    edofs = [list(V.GetDofNrs(NodeId(EDGE, nr))) for nr, _, _ in fs]
    B = []
    for j in range(order - 1):          # edge function j of every facet at once
        g.vec[:] = 0
        for e in edofs:
            g.vec[e[j]] = 1.0
        B.append(at())
    B = np.stack(B, axis=-1) if B else np.zeros((len(fs), 0, 0))         # (facets, m - 1, m - 1)
    for i, e in enumerate(edofs):
        if e:
            rhs = inner_vals[i] - np.column_stack([lc[i] for lc in linear])
            vals[e] = np.linalg.solve(B[i], rhs)
    gfs = [GridFunction(V) for _ in range(4)]
    for c, gf in enumerate(gfs):
        gf.vec.FV().NumPy()[:] = vals[:, c]
    hmax = max(np.linalg.norm(verts[ab[1]] - verts[ab[0]]) for _, ab, _ in fs)
    return gfs, hmax


class _Ray:
    """The pointwise quasi-normal paths of a level set, in the form _closest_point_paths
    fits: closest(X) returns the ends of the rays from the points X along
    sigma = grad phi / |grad phi| at X, and sigma."""

    def __init__(self, mesh, phi, tol, maxit, delta=1e-6):
        self.dim, self.tol, self.maxit, self.delta = mesh.dim, tol, maxit, delta
        args = [Parameter(0.0) for _ in range(mesh.dim)]
        cf = phi(*args)
        self._trafo = mesh.GetTrafo(ElementId(VOL, 0))      # kept: the mapped points refer to it
        mip = self._trafo(*([1 / (mesh.dim + 1)] * mesh.dim))

        def one(P):                             # any callable of the coordinate CFs, a point at a time
            for a, v in zip(args, P):
                a.Set(float(v))
            return cf(mip)
        self.phi = lambda P: np.array([one(Pi) for Pi in P])
        # phi is evaluated at the values of its arguments, wherever the point is: it must
        # not depend on the point itself (x, y, z, a GridFunction, ...)
        centre = np.array(mip.point)[:mesh.dim]
        other = self._trafo(*([0.1] * mesh.dim))
        for P in (centre, centre + 0.37):
            v = one(P)
            if cf(other) != v and not (np.isnan(v) and np.isnan(cf(other))):
                raise ValueError("transfer_paths: the level set must depend on its arguments only, "
                                 "phi(X, Y) -> CF of X, Y (not of x, y, z or of a GridFunction)")

    def grad(self, P):
        delta = self.delta * max(1.0, np.abs(P).max())             # relative to the size of the coordinates
        return np.column_stack([(self.phi(P + ei) - self.phi(P - ei)) / (2 * delta) for ei in delta * np.eye(self.dim)])

    def distance(self, P):
        """|phi| / |grad phi| at the points P."""
        return np.abs(self.phi(P)) / np.maximum(np.linalg.norm(self.grad(P), axis=1), 1e-300)

    def closest(self, X):
        g = self.grad(X)
        norm = np.linalg.norm(g, axis=1)
        if norm.min() < 1e-12:
            raise RuntimeError(f"transfer_paths: grad phi vanishes at {X[norm.argmin()]} on Gamma_h")
        s = g / norm[:, None]
        ell = -self.phi(X) / norm
        h = np.linalg.norm(X.max(axis=0) - X.min(axis=0))          # size of the faces of the element
        last = np.full(len(X), np.inf)
        for _ in range(self.maxit):
            P = X + ell[:, None] * s
            r, d = self.phi(P), np.sum(self.grad(P) * s, axis=1)
            bad = np.abs(d) < 1e-12 * norm
            if bad.any():
                raise RuntimeError(f"transfer_paths: the ray from {X[bad.argmax()]} is tangent to a level set of phi")
            step = np.abs(r / d)
            # converged: to the tolerance, or to rounding (a tiny step that no longer decreases)
            far = (step > self.tol * h) & ~((step <= 1e-6 * h) & (step >= 0.5 * last))
            if not far.any():
                return P, s
            ell, last = ell - r / d, step
        raise RuntimeError(f"transfer_paths: Newton did not converge in {self.maxit} steps at {far.sum()} of "
                           f"{len(X)} points of an element, e.g. from {X[far.argmax()]}")


def _target_residual(mesh, ray, inner, facets, ell, sigma, order):
    """Largest distance to Gamma of the targets x + ell sigma of the fitted fields, at
    Gauss points of the faces of Gamma_h, in units of the element size (affine elements)."""
    d = mesh.dim
    verts = np.array([v.point for v in mesh.vertices])
    n = order + 3
    if d == 2:
        t = 0.5 * (np.polynomial.legendre.leggauss(n)[0] + 1)
        lam = np.column_stack((t, 1 - t))
    else:
        lam = np.array([(i, j, n - i - j) for i in range(1, n) for j in range(1, n - i)]) / n
    worst = 0.0
    ref = [np.zeros(d)] + list(np.eye(d))
    for el in mesh.Elements(VOL):
        if not inner[el.nr]:
            continue
        faces = [f for f in el.facets if facets[f.nr]]
        if not faces:
            continue
        trafo = mesh.GetTrafo(el)
        p0, *pi = (np.array(trafo(*xi).point) for xi in ref)
        M = np.column_stack([q - p0 for q in pi])
        X = np.vstack([lam @ verts[[v.nr for v in mesh[f].vertices]] for f in faces])
        mips = [trafo(*np.linalg.solve(M, Xi - p0)) for Xi in X]
        target = X + np.array([ell(m) * np.array(sigma(m)) for m in mips])
        worst = max(worst, ray.distance(target).max() / np.linalg.norm(M, axis=0).max())
    return worst


def _level_set_paths(mesh, phi, inner, degree, newton_steps=4, delta=1e-6, kind="quasi-normal"):
    """ell, sigma and grad_d (None for "facet-normal") of the level-set kinds,
    elementwise of the given degree.

    "quasi-normal": sigma = grad phi / |grad phi| at x; ell solves
    phi(x + ell sigma) = 0 by Newton from -phi/|grad phi|. Both are stored as
    elementwise GridFunctions on inner (projecting each iterate keeps the CF
    trees small).

    "vertical": sigma = sign(d phi / d x_d) e_d at x, ell by the same Newton from
    -phi / |d phi / d x_d|.

    "facet-normal" (legacy, not for computing: on unfitted meshes the normal
    lines of staircase facets can miss Gamma, and Newton then returns an xbar
    off Gamma): sigma = the outward facet normal of the element
    (specialcf.normal), constant on each facet of Gamma_h; only defined on
    element boundaries. ell is the same Newton iteration, from 0, with each
    iterate projected on the facets of each element
    (Discontinuous(FacetFESpace): one value per element side of a facet).

    The Newton derivative is a central difference in ell; it only affects the
    convergence speed, not the endpoint (the residual uses phi itself).
    """
    X = (x, y, z)[:mesh.dim]
    if kind == "facet-normal":
        sigma = specialcf.normal(mesh.dim)
        V = Discontinuous(FacetFESpace(mesh, order=degree))
        at = lambda ell: phi(*(Xi + ell * sigma[i] for i, Xi in enumerate(X)))
        ell, new = GridFunction(V), GridFunction(V)
        for _ in range(newton_steps + 1):
            dphi = (at(ell + delta) - at(ell - delta)) / (2 * delta)
            new.Set(ell - at(ell) / dphi, dual=True, definedonelements=inner)
            ell, new = new, ell
        return ell, sigma, None
    V = L2(mesh, order=degree)
    p = phi(*X)
    grad = [p.Diff(Xi) for Xi in X]
    norm = _floor(sqrt(sum(gi * gi for gi in grad)))
    comps = [GridFunction(V) for _ in X]
    if kind == "vertical":
        comps[-1].Set(IfPos(grad[-1], 1.0, -1.0), definedonelements=inner)
        norm = _floor(IfPos(grad[-1], grad[-1], -grad[-1]))      # |d phi / d x_d|: Newton's start
    else:
        for c, gi in zip(comps, grad):
            c.Set(gi / norm, definedonelements=inner)
    sigma = CF(tuple(comps))

    def phi_at(ell):
        return phi(*(Xi + ell * sigma[i] for i, Xi in enumerate(X)))

    ell, new = GridFunction(V), GridFunction(V)
    ell.Set(-p / norm, definedonelements=inner)
    for _ in range(newton_steps):
        dphi = (phi_at(ell + delta) - phi_at(ell - delta)) / (2 * delta)
        new.Set(ell - phi_at(ell) / dphi, definedonelements=inner)
        ell, new = new, ell
    return ell, sigma, _grad_d(ell, comps)


def _grad_d(ell, comps):
    """The surface gradient on Gamma_h of d = ell sigma, grad d (I - n n^T),
    (grad d)_ij = d_j d_i, from the elementwise GridFunctions ell and sigma_i (the
    product rule; no re-projection), n = specialcf.normal (facet points only)."""
    d = len(comps)
    rows = [c * Grad(ell) + ell * Grad(c) for c in comps]
    n = specialcf.normal(d)
    return CF(tuple(rows), dims=(d, d)) * (Id(d) - OuterProduct(n, n))


def _closest_point_paths(mesh, geo, inner, order, facets=None, spread=0.0):
    """ell, sigma (and grad_d) as elementwise P_order GridFunctions, fitted (least squares
    of minimal norm: only the traces count) to the closest-point data at
    nodes on the facets of Gamma_h: those where an element of inner meets an
    element outside inner or, if given, the facets of the BitArray facets.
    spread (2D): the nodes cover the line of each facet from -spread to
    1 + spread (in facet lengths), so that the fields are also meaningful a
    little beyond its ends. grad_d is the surface gradient on Gamma_h of the
    fitted ell sigma (see TransferPath.grad_d): the fields are fitted on the faces
    of Gamma_h only, so it is only meaningful there."""
    d = mesh.dim
    verts = np.array([v.point for v in mesh.vertices])
    els = [el for el in mesh.Elements(VOL) if inner[el.nr]]
    cen = np.zeros((mesh.ne, d))
    hK = np.ones(mesh.ne)
    for el in els:
        P = verts[[v.nr for v in el.vertices]]
        cen[el.nr] = P.mean(axis=0)
        hK[el.nr] = np.linalg.norm(P - cen[el.nr], axis=1).max()
    n = order + 2
    if d == 2:
        t = 0.5 * (np.polynomial.legendre.leggauss(n)[0] + 1)
        t = -spread + (1 + 2 * spread) * t          # nodes also on the line of the face, beyond its ends
        lam = np.column_stack((t, 1 - t))
    else:
        lam = np.array([(i, j, n - i - j) for i in range(n + 1) for j in range(n + 1 - i)]) / n
    mono = [e for e in itertools.product(range(order + 1), repeat=d) if sum(e) <= order]
    coef = np.zeros((d + 1, len(mono), mesh.ne))
    at_gamma = []                                   # the elements with faces on Gamma_h, and the ends of these faces
    for el in els:
        ends = []
        for f in el.facets:
            other = [e.nr for e in mesh[f].elements if e.nr != el.nr]
            if (facets[f.nr] if facets is not None else
                    other and not inner[other[0]]):
                ends.append(verts[[v.nr for v in mesh[f].vertices]])
        if ends:
            at_gamma.append((el.nr, np.array(ends)))
    if hasattr(geo, "closest_of_faces") and at_gamma:   # Gamma with corners: each face has its own smooth piece
        ends = np.concatenate([e for _, e in at_gamma])
        cut = np.cumsum([len(e) for _, e in at_gamma])[:-1]
        data = zip(*(np.split(q, cut) for q in geo.closest_of_faces(ends, lam @ ends)))
        data = [[q.reshape(-1, d) for q in PN] for PN in data]
    else:
        data = (geo.closest(np.vstack(lam @ e)) for _, e in at_gamma)
    for (nr, ends), (P, N) in zip(at_gamma, data):
        Xn = np.vstack(lam @ ends)
        xi = (Xn - cen[nr]) / hK[nr]
        A = np.column_stack([np.prod(xi ** e, axis=1) for e in mono])
        rhs = np.column_stack((np.sum((P - Xn) * N, axis=1), N))
        coef[:, :, nr] = np.linalg.lstsq(A, rhs, rcond=None)[0].T
    V0 = L2(mesh, order=0)
    gfs = [GridFunction(V0) for _ in range(d + 1)]
    for gf, vals in zip(gfs, list(cen.T) + [hK]):
        gf.vec.FV().NumPy()[:] = vals
    xi = [(Xi - c) / gfs[d] for Xi, c in zip((x, y, z), gfs[:d])]
    psi = []
    for e in mono:
        p = CF(1.0)
        for xij, ej in zip(xi, e):
            if ej:
                p = p * xij ** ej
        psi.append(p)
    psi = CF(tuple(psi))
    V = L2(mesh, order=order)
    fields = []
    for c in coef:
        cm = GridFunction(V0 ** len(mono))
        cm.vec.FV().NumPy()[:] = c.ravel()
        gf = GridFunction(V)
        gf.Set(InnerProduct(cm, psi), definedonelements=inner)
        fields.append(gf)
    return fields[0], CF(tuple(fields[1:])), _grad_d(fields[0], fields[1:])


def normal(phi, *X, delta=1e-6):
    """Unit normal grad phi / |grad phi| of the level sets of phi at the point X
    (coordinate CFs, e.g. the end x + ell sigma of a transfer path), by central
    differences."""
    grad = [(phi(*(Xj + delta if j == i else Xj for j, Xj in enumerate(X)))
             - phi(*(Xj - delta if j == i else Xj for j, Xj in enumerate(X)))) / (2 * delta)
            for i in range(len(X))]
    return CF(tuple(grad)) / _floor(sqrt(sum(gi * gi for gi in grad)))
