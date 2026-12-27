"""Extended boundary elements for the X-TPM-HDG Neumann closure: geometry and guard.

Each element K with a facet F on Gamma_h is extended by the gap region
G_F = {Phi_F(xi, s) = x(xi) + s (X_F(xi) - x(xi)) : xi, s in [0, 1]}, x(xi) the
point of F and X_F the end of the transfer path from it. Gamma_F = X_F([0, 1])
is the image of F on Gamma, and the side S at a vertex v of Gamma_h is the path
from v, shared by the gap regions of the two facets meeting there.

Measures (each calls require_valid() when it is created):
  X.dgap   the gap regions G_F, on the points and signed weights of gap_quad;
  X.dx     D_h (ordinary dx, bonus_intorder: X.dx(bonus_intorder=b)) plus X.dgap;
  X.dGamma the pieces Gamma_F, on the points and dl of gamma_quad; X.nu its normal;
  X.dS     the sides, on the points of side_quad; X.nS their normal (a to b), and
           X.a(w), X.b(w), X.avg(w), X.jump(w) for the two elements of a side;
  X.dF     the element boundaries of D_h without the facets of Gamma_h (one-sided).
X.setup(fes) sets the coupling types of fes for static condensation.
On X.dgap and X.dGamma the integration point is a point of the owning element K outside its
reference triangle: trial functions, test functions and GridFunctions are K's
polynomials evaluated there, x, y and any CF of them the physical gap point. This
is the one place where test functions are extrapolated (Extrapolate, PathIntegral,
RegionIntegral keep "test functions are never extrapolated"); nothing is written
.Extrapolate(). BilinearForm +=: special elements carrying the dofs of K (with
condense=True those dofs must be global, else assembly raises); LinearForm and
Integrate work directly.

Limits: 2D only; transfer paths of kind "closest" (explicit geometries) or
"quasi-normal" (level sets). Folded gap regions (a gap Jacobian <= 0) make the
method fail: check() reports them, require_valid() refuses them.
"""

import numpy as np
from numpy.polynomial import legendre as L
from ngsolve import CF, COUPLING_TYPE, FACET, VOL, BitArray, CoefficientFunction, ElementId, NodeId, dx

from . import measure
from .geometry import _FacetMeasure
from ._ngstpm import CloudDifferentialSymbol, CloudIntegral, CloudSide, CloudVector, PointCloud, _AddCloudIntegral
from .paths import _Ray

KINDS = ("closest", "quasi-normal")
WARN_DEPTH_KAPPA, WARN_DIST_H, WARN_ANGLE = 0.5, 1e-3, 5.0     # thresholds of the guard's warnings


def _gauss01(n):
    t, w = L.leggauss(n)
    return (t + 1) / 2, w / 2


def _lobatto01(m):
    """The m + 1 Gauss-Lobatto nodes on [0, 1], end points included (exactly 0 and 1)."""
    t = np.concatenate([[-1.0], np.sort(L.Legendre.basis(m).deriv().roots().real), [1.0]])
    return (t + 1) / 2


def _cf(w):
    return w if isinstance(w, CoefficientFunction) else CF(w)


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def extended_elements(p, order, geometry_order=None, pieces=1, allow_folds=False):
    """The extended elements of the TransferPath p (2D; kinds "closest" and
    "quasi-normal"), for spaces of polynomial degree order (k).

    From p only mesh, elements, facets, geo and kind are used: the paths are
    evaluated pointwise (geo.closest for an explicit geometry, the Newton ray of
    the level set otherwise), not taken from p's fitted fields. For each facet F
    of Gamma_h, X_F is the continuous interpolant of degree geometry_order
    (m, default k + 3) on `pieces` equal sub-intervals of F, at Gauss-Lobatto
    nodes; the end nodes are the paths from the mesh vertices, each evaluated once,
    so the two facets at a vertex share its path. Gamma_F is the curve X_F,
    within O(h^(m+1)) of Gamma.

    allow_folds: stored; require_valid() (called by the measures) raises on a
    FAIL of check() unless it is True. A folded gap region is a WARN, not a FAIL
    (on coarse meshes the method stays well conditioned on most folds); the name
    of the option is kept.
    """
    return ExtendedElements(p, order, geometry_order, pieces, allow_folds)


class ExtendedElements:
    """Geometry of the extended elements, built once (see extended_elements).

    D_h        BitArray of the elements of the paths (the ordinary part of X.dx);
    elements   BitArray of the boundary elements (owners of facets of Gamma_h);
    facets     BitArray of the facets of Gamma_h;
    Per facet i of Gamma_h (arrays in increasing facet number):
      facet_nr[i], owner[i], ends[i] = (va, vb) vertex numbers, A[i], B[i] their points,
      normal[i] the unit outward normal of the owner on F, sign[i] = sign((B - A) x normal),
      coef[i] (pieces, m + 1, 2) Legendre coefficients of X_F on each piece (xi from A to B);
    vertices   structured array, one row per vertex of Gamma_h: vertex, point, d (path
               vector from it), nfacet, facets (2,), owners (2,) (facet indices and
               elements, -1 where there are fewer than two; the first two if more);
    sides      structured array, one row per side: vertex, point, d, a, b (elements), fa,
               fb (their facet indices); vertices whose two facets have the same owner,
               paths of zero length, and vertices with a number of facets of Gamma_h
               other than two (reachable only with allow_folds=True: the guard FAILs
               on such vertices) have no side.
    """

    def __init__(self, p, order, geometry_order=None, pieces=1, allow_folds=False):
        if p.mesh.dim != 2:
            raise NotImplementedError("extended_elements: 2D only")
        if p.kind not in KINDS:
            raise ValueError(f"extended_elements: paths of kind {p.kind!r} are not supported; supported: {KINDS}")
        self.mesh, self.kind, self.geo = p.mesh, p.kind, p.geo
        self.order, self.pieces, self.allow_folds = order, pieces, allow_folds
        self.m = order + 3 if geometry_order is None else geometry_order
        self.nxi, self.ns, self.nside = (order + 1) * self.m + 2, order + 3, order + 2   # quadrature sizes
        mesh, D = p.mesh, p.elements
        self._ray = None if self.kind == "closest" else _Ray(mesh, p.geo, 1e-12, 50)
        V = np.array([v.point for v in mesh.vertices])[:, :2]
        self.D_h, self.facets = BitArray(D), BitArray(p.facets)
        nr, owner, ends = [], [], []
        for f in mesh.facets:
            if p.facets[f.nr]:
                nr.append(f.nr)
                owner.append([e.nr for e in f.elements if D[e.nr]][0])
                ends.append([v.nr for v in f.vertices])
        self.facet_nr, self.owner, self.ends = np.array(nr, int), np.array(owner, int), np.array(ends, int).reshape(-1, 2)
        if any(len(mesh[ElementId(VOL, int(K))].vertices) != 3 for K in self.owner):
            raise ValueError("extended_elements: triangles only")
        self.elements = BitArray(mesh.ne)
        self.elements.Clear()
        for K in self.owner:
            self.elements[int(K)] = True
        self.A, self.B = V[self.ends[:, 0]], V[self.ends[:, 1]]
        t = self.B - self.A
        nF = np.column_stack((t[:, 1], -t[:, 0])) / np.linalg.norm(t, axis=1)[:, None]
        cen = np.array([V[[v.nr for v in mesh[ElementId(VOL, int(K))].vertices]].mean(0) for K in self.owner])
        cen = cen.reshape(-1, 2)
        flip = np.sum(nF * ((self.A + self.B) / 2 - cen), axis=1) < 0
        nF[flip] *= -1
        self.normal, self.sign = nF, np.sign(_cross(t, nF))
        self._centroids = cen
        self._build_maps()
        self._build_vertices_and_sides()
        self._report = self._gap = self._gamma = self._side = None

    # ---------------------------------------------------------------- paths ----
    def _ends(self, P):
        """End points of the paths from the points P, one call (Newton for a level set)."""
        if self.kind == "closest":
            return np.asarray(self.geo.closest(P)[0], dtype=float)[:, :2]
        return self._ray.closest(P)[0]

    def _build_maps(self):
        m, npc, nf = self.m, self.pieces, len(self.facet_nr)
        lob = _lobatto01(m)
        inner_xi = np.concatenate([(j + lob[1:-1]) / npc for j in range(npc)] + [np.arange(1, npc) / npc])
        vpath = {}                     # vertex number -> end of its path, evaluated once
        groups, seen = [], set()
        for i in range(nf):            # both end vertices in every group: it spans the facet (the ray's h)
            ev = [int(v) for v in self.ends[i]]
            nv = [v for v in ev if v not in seen]
            seen.update(nv)
            P = np.vstack([self._point(v) for v in ev] + [self._x(i, inner_xi)])
            groups.append((nv, P))
        if self.kind == "closest":     # vectorised: one call for all points
            allP = np.vstack([P for _, P in groups])
            allX = self._ends(allP)
            out, o = [], 0
            for nv, P in groups:
                out.append(allX[o:o + len(P)])
                o += len(P)
        else:                          # the ray's tolerance is relative to the size of the group: one facet
            out = [self._ends(P) for _, P in groups]
        nodes = []
        for i, ((nv, _), Xg) in enumerate(zip(groups, out)):
            for j, v in enumerate(self.ends[i]):
                if int(v) in nv:       # the first evaluation of each vertex only
                    vpath[int(v)] = Xg[j]
            nodes.append(Xg[2:])
        self._vpath = vpath
        Vm = L.legvander(2 * lob - 1, m)
        self.coef = np.zeros((nf, npc, m + 1, 2))
        ni = len(lob) - 2
        for i in range(nf):
            Xi = nodes[i]
            brk = [vpath[int(self.ends[i, 0])]] + list(Xi[npc * ni:]) + [vpath[int(self.ends[i, 1])]]
            for j in range(npc):
                Xn = np.vstack([brk[j], Xi[j * ni:(j + 1) * ni], brk[j + 1]])
                self.coef[i, j] = np.linalg.solve(Vm, Xn)

    def _point(self, v):
        return np.array(self.mesh.vertices[int(v)].point)[:2]

    def _build_vertices_and_sides(self):
        at = {}
        for i, (va, vb) in enumerate(self.ends):
            at.setdefault(int(va), []).append(i)
            at.setdefault(int(vb), []).append(i)
        vt = np.dtype([("vertex", int), ("point", float, 2), ("d", float, 2), ("nfacet", int),
                       ("facets", int, 2), ("owners", int, 2)])
        st = np.dtype([("vertex", int), ("point", float, 2), ("d", float, 2), ("a", int), ("b", int),
                       ("fa", int), ("fb", int)])
        verts, sides = [], []
        for v in sorted(at):
            fs = at[v]
            P = self._point(v)
            d = self._vpath[v] - P
            two = (fs + [-1, -1])[:2]
            own = [int(self.owner[i]) if i >= 0 else -1 for i in two]
            verts.append((v, P, d, len(fs), two, own))
            if len(fs) == 2 and own[0] != own[1] and np.linalg.norm(d) > 0:
                sides.append((v, P, d, own[0], own[1], two[0], two[1]))
        self.vertices = np.array(verts, dtype=vt)
        self.sides = np.array(sides, dtype=st)

    # ------------------------------------------------------------ the maps ----
    def _x(self, i, xi):
        return np.outer(1 - xi, self.A[i]) + np.outer(xi, self.B[i])

    def _pw(self, i, xi, deriv=0):
        """X_F (deriv 0) or its derivatives in xi at the points xi of [0, 1], facet i."""
        xi = np.asarray(xi, dtype=float)
        npc = self.pieces
        j = np.minimum((xi * npc).astype(int), npc - 1)
        t = xi * npc - j
        out = np.zeros((len(xi), 2))
        for jj in range(npc):
            sel = j == jj
            if sel.any():
                c = L.legder(self.coef[i, jj], deriv) * (2 * npc) ** deriv if deriv else self.coef[i, jj]
                out[sel] = L.legval(2 * t[sel] - 1, c).T
        return out

    def X(self, i, xi):
        """Points X_F(xi) of Gamma_F, facet i."""
        return self._pw(i, xi)

    def rule(self, n=None):
        """Gauss rule on [0, 1] with n points per piece (default the facet size
        (k + 1) m + 2), composite over the pieces of X_F."""
        n = self.nxi if n is None else n
        t, w = _gauss01(n)
        npc = self.pieces
        return np.concatenate([(j + t) / npc for j in range(npc)]), np.concatenate([w / npc] * npc)

    # ---------------------------------------------------------- quadrature ----
    def gap_quad(self, i):
        """Gap region of facet i: points (n, 2), signed weights (n,) and the
        signed Jacobian (n,) sign * det dPhi_F, with n = ((k + 1) m + 2) * pieces
        * (k + 3) (path index fastest-varying last: blocks of facet points per s).
        sum(weights * f(points)) is int_{G_F} f, signed (negative where folded)."""
        xi, wx = self.rule()
        s, ws = _gauss01(self.ns)
        x, Xp, dX = self._x(i, xi), self.X(i, xi), self._pw(i, xi, 1)
        t = self.B[i] - self.A[i]
        Ps = Xp - x
        P = np.vstack([x + sj * Ps for sj in s])
        J = self.sign[i] * np.concatenate([_cross(t + sj * (dX - t), Ps) for sj in s])
        W = np.concatenate([wx * wj for wj in ws])
        return P, J * W, J

    def gamma_quad(self, i):
        """Gamma_F of facet i: points X_F (n, 2), the normal times dl (n, 2),
        outward of the extended element, and dl (n,); n = ((k + 1) m + 2) * pieces."""
        xi, wx = self.rule()
        dX = self._pw(i, xi, 1)
        N = -self.sign[i] * np.column_stack((dX[:, 1], -dX[:, 0])) * wx[:, None]
        return self.X(i, xi), N, np.linalg.norm(N, axis=1)

    def side_quad(self, j):
        """Side j: points (k + 2, 2), weights (k + 2,) (Gauss on [0, 1] times the
        length), the unit normal (2,) from element a to element b, and the length."""
        S = self.sides[j]
        s, ws = _gauss01(self.nside)
        d = S["d"]
        ln = np.linalg.norm(d)
        i = S["fa"]
        end = int(self.ends[i, 1] == S["vertex"])          # the side at end B (1) or A (0) of facet fa
        base = self.sign[i] * np.array([d[1], -d[0]]) / ln
        return S["point"] + np.outer(s, d), ws * ln, base if end else -base, ln

    # ------------------------------------------------------------ measures ----
    @property
    def dgap(self):
        """The gap regions G_F of all facets of Gamma_h: cf * X.dgap is
        sum_F sum_j w_j cf(P_j) with the points and SIGNED weights of gap_quad.

        At P_j (outside the owning element K) trial functions, TEST functions and
        GridFunctions in cf are K's polynomials, x, y the point P_j; no
        .Extrapolate() is written (it raises here). This is the one place where
        test functions are extrapolated. specialcf.normal raises. BilinearForm
        (+=, special elements carrying the dofs of K; condense=True needs those
        dofs global), LinearForm, Integrate. Raises if check() is FAIL, unless
        allow_folds=True."""
        self.require_valid()
        return CloudDifferentialSymbol(self._gap_cloud())

    @property
    def dx(self):
        """D_h plus the gap regions: cf * X.dx is cf * dx(definedonelements=X.D_h)
        + cf * X.dgap (see dgap; test functions are extrapolated in the gaps).
        X.dx(bonus_intorder=b) passes b to the ordinary part. Raises if check()
        is FAIL, unless allow_folds=True."""
        self.require_valid()
        return CloudDifferentialSymbol(self._gap_cloud(), self.D_h)

    @property
    def dGamma(self):
        """The pieces Gamma_F of all facets of Gamma_h: cf * X.dGamma is
        sum_F sum_j dl_j cf(X_j) with the points and dl of gamma_quad. Evaluation
        as on X.dgap (the owning element's trial, test functions and
        GridFunctions at X_j, x, y the point X_j); X.nu is the normal there.
        Raises if check() is FAIL, unless allow_folds=True."""
        self.require_valid()
        return CloudDifferentialSymbol(self._gamma_cloud())

    @property
    def nu(self):
        """Vector CF: the unit normal of Gamma_F (N / dl of gamma_quad), outward of
        the extended element (out of D_h). Valid only under X.dGamma; evaluating
        it anywhere else raises."""
        return CloudVector(self._gamma_cloud(), "X.nu")

    def _gamma_cloud(self):
        """The PointCloud of X.dGamma: one cell per facet of Gamma_h (element owner[i],
        the points and dl of gamma_quad(i), the unit normals as vectors), built once."""
        if self._gamma is None:
            q = [self.gamma_quad(i) for i in range(len(self.facet_nr))]
            offsets = np.cumsum([0] + [len(dl) for _, _, dl in q])
            self._gamma = PointCloud(self.mesh, "X.dGamma", self.owner, offsets, np.vstack([P for P, _, _ in q]),
                                     np.concatenate([dl for _, _, dl in q]),
                                     vectors=np.vstack([N / dl[:, None] for _, N, dl in q]))
        return self._gamma

    @property
    def dS(self):
        """The sides: cf * X.dS is sum_S sum_j w_j cf(P_j) with the points and
        weights (with the length) of side_quad. Each side has two elements a, b
        (X.sides["a"], ["b"]); in a BilinearForm its special element carries the
        dofs of both. Every trial/test function, GridFunction and
        specialcf.mesh_size in cf must be wrapped in X.a, X.b (or X.avg,
        X.jump): bare ones raise; other element-dependent CFs, if any slip
        through, are evaluated on element a. specialcf.normal and
        specialcf.tangential raise. x, y are the point of the side; X.nS is its
        normal from a to b. Vertices of Gamma_h whose two facets have the same
        owner, paths of zero length, and vertices with a number of facets other
        than two (only with allow_folds=True) have no side. Integrate(...,
        element_wise=True) adds a side's value to the entry of element a.
        Raises if check() is FAIL, unless allow_folds=True."""
        self.require_valid()
        return CloudDifferentialSymbol(self._side_cloud())

    @property
    def nS(self):
        """Vector CF: the unit normal of the side, from element a to element b.
        Valid only under X.dS; evaluating it anywhere else raises."""
        return CloudVector(self._side_cloud(), "X.nS")

    def a(self, w):
        """w on element a of the side (X.dS only). w: a trial or test function
        (also grad(u), div(q), a component of a compound space: differentiate
        before wrapping), evaluated as the polynomial of a at the point; or a CF
        without trial/test functions (GridFunctions, coordinates, data),
        evaluated at the point mapped on a. An expression containing trial/test
        functions raises: wrap each of them."""
        return CloudSide(_cf(w), 0, self._side_cloud())

    def b(self, w):
        """w on element b of the side (X.dS only); as X.a."""
        return CloudSide(_cf(w), 1, self._side_cloud())

    def avg(self, w):
        """(X.a(w) + X.b(w)) / 2 (X.dS only)."""
        return (self.a(w) + self.b(w)) / 2

    def jump(self, w):
        """X.a(w) - X.b(w) (X.dS only)."""
        return self.a(w) - self.b(w)

    def _side_cloud(self):
        """The PointCloud of X.dS: one cell per side (elements a, b, the points and
        weights of side_quad(j), its normal from a to b as vectors), built once."""
        if self._side is None:
            q = [self.side_quad(j) for j in range(len(self.sides))]
            offsets = np.cumsum([0] + [len(w) for _, w, _, _ in q])
            stack = lambda arrs: np.vstack(arrs) if arrs else np.zeros((0, 2))
            self._side = PointCloud(self.mesh, "X.dS", self.sides["a"], offsets, stack([P for P, _, _, _ in q]),
                                    np.concatenate([w for _, w, _, _ in q] + [np.zeros(0)]),
                                    vectors=stack([np.tile(nS, (len(w), 1)) for _, w, nS, _ in q]),
                                    elements2=self.sides["b"])
        return self._side

    def _gap_cloud(self):
        """The PointCloud of X.dgap: one cell per facet of Gamma_h (element owner[i],
        the points and weights of gap_quad(i)), built once."""
        if self._gap is None:
            q = [self.gap_quad(i)[:2] for i in range(len(self.facet_nr))]
            offsets = np.cumsum([0] + [len(w) for _, w in q])
            self._gap = PointCloud(self.mesh, "X.dgap", self.owner, offsets, np.vstack([P for P, _ in q]),
                                   np.concatenate([w for _, w in q]))
        return self._gap

    @property
    def dF(self):
        """The element boundaries of D_h without the facets of Gamma_h: cf * X.dF
        is the one-sided cf * dx(element_boundary=True, definedonelements=X.D_h)
        with the indicator of the other facets (interior facets of D_h and mesh
        boundary facets) multiplied into the integrand, as interior_ds and
        boundary_ds; specialcf.normal is K's outward normal. On the facets of
        Gamma_h the integrand is multiplied by exactly 0. X.dF(bonus_intorder=b)
        passes options through. Raises if check() is FAIL, unless allow_folds=True."""
        self.require_valid()
        F = BitArray(self.mesh.nfacet)
        F.Clear()
        for f in self.mesh.facets:
            F[f.nr] = not self.facets[f.nr] and any(self.D_h[e.nr] for e in f.elements)
        return _FacetMeasure.on(self.mesh, self.D_h, F, {})

    def setup(self, fes):
        """Coupling types of fes for static condensation with the extended elements:
        every LOCAL_DOF of a boundary element (X.elements) becomes INTERFACE_DOF,
        so that BilinearForm(fes, condense=True) keeps the (q, u) unknowns of the
        boundary elements in the global system, and every dof on a facet of
        Gamma_h (X.facets) becomes UNUSED_DOF (the method has no unknown there:
        FreeDofs() and FreeDofs(coupling=True) leave it out). fes is the space the
        forms are built on (a compound space such as restrict(VectorL2) *
        restrict(L2) * restrict(FacetFESpace), or a single space); the types are set
        on fes itself, with its dof numbers (types set on the components of a
        compound space that is already built do not reach it), and
        fes.FinalizeUpdate() recomputes its free dofs. Call it once fes is built and
        before the BilinearForm is created; fes.Update() resets the types."""
        for K in np.flatnonzero(self.elements):
            for d in fes.GetDofNrs(ElementId(VOL, int(K))):
                if d >= 0 and fes.CouplingType(d) == COUPLING_TYPE.LOCAL_DOF:
                    fes.SetCouplingType(d, COUPLING_TYPE.INTERFACE_DOF)
        for f in self.facet_nr:
            for d in fes.GetDofNrs(NodeId(FACET, int(f))):
                if d >= 0:
                    fes.SetCouplingType(d, COUPLING_TYPE.UNUSED_DOF)
        fes.FinalizeUpdate()

    # --------------------------------------------------------------- guard ----
    def check(self):
        """GuardReport (verdict "PASS" | "WARN" | "FAIL", with its reasons).

        FAIL: a vertex of Gamma_h with a number of facets of Gamma_h other than
        two (also where Gamma_h meets the mesh boundary); an element with all its
        facets on Gamma_h.
        WARN: a gap Jacobian <= 0 at a gap quadrature point (fold; listed first,
        with .folded, .jmin and .fold_frac: refine the mesh near those facets);
        depth * kappa > 0.5 (depth: the largest gap |X_F - x| at the facet
        rule points; kappa: the largest curvature of the curves X_F there, a
        substitute for the curvature of Gamma); a point of Gamma_F farther than
        1e-3 h from Gamma (|phi| / |grad phi| for a level set); an angle above 5
        degrees between the normal of Gamma_F and that of Gamma. h is the largest
        diameter of the boundary elements.
        """
        if self._report is None:
            self._report = self._check()
        return self._report

    def require_valid(self):
        """Raise RuntimeError, with the reasons, if check() is FAIL and allow_folds is False."""
        r = self.check()
        if r.verdict == "FAIL" and not self.allow_folds:
            raise RuntimeError("extended elements: the guard fails (" + "; ".join(r.fail)
                               + "); pass allow_folds=True to proceed anyway")

    def _check(self):
        V = np.array([v.point for v in self.mesh.vertices])[:, :2]
        h = 0.0
        for K in set(self.owner.tolist()):
            P = V[[v.nr for v in self.mesh[ElementId(VOL, int(K))].vertices]]
            h = max(h, max(np.linalg.norm(P[a] - P[b]) for a in range(3) for b in range(a)))
        jmin, folded, nneg, ntot = np.inf, [], 0, 0
        ftest_min, nftest, depth, kappa = np.inf, 0, 0.0, 0.0
        Xg_all, N_all = [], []
        xi, _ = self.rule()
        for i in range(len(self.facet_nr)):
            _, _, J = self.gap_quad(i)
            Jmax = np.abs(J).max()
            jmin = min(jmin, (J / Jmax).min() if Jmax > 0 else 0.0)
            nneg += int(np.sum(J <= 0))
            ntot += len(J)
            if (J <= 0).any():
                folded.append(int(self.facet_nr[i]))
            d = self.X(i, xi) - self._x(i, xi)
            nd = np.linalg.norm(d, axis=1)
            ok = nd > 1e-12 * h
            if ok.any():
                c = (d[ok] @ self.normal[i]) / nd[ok]
                ftest_min = min(ftest_min, c.min())
                nftest += int((c <= 0).any())
            depth = max(depth, nd.max())
            d1, d2 = self._pw(i, xi, 1), self._pw(i, xi, 2)
            kappa = max(kappa, (np.abs(_cross(d1, d2)) / np.linalg.norm(d1, axis=1) ** 3).max())
            Xg, N, dl = self.gamma_quad(i)
            Xg_all.append(Xg)
            N_all.append(N / dl[:, None])
        Xg, N = np.vstack(Xg_all), np.vstack(N_all)
        if self.kind == "closest":
            P, nu = self.geo.closest(Xg)
            dist = np.linalg.norm(Xg - np.asarray(P)[:, :2], axis=1)
            value = self.geo.signed_distance(self._centroids)
        else:
            g = self._ray.grad(Xg)
            nu = g / np.linalg.norm(g, axis=1)[:, None]
            dist = self._ray.distance(Xg)
            value = self._ray.phi(self._centroids)
        side = -np.sign(np.median(value)) or 1.0             # nu from D_h's side outward
        cosang = np.clip(side * np.sum(N * np.asarray(nu)[:, :2], axis=1), -1, 1)
        angmax = float(np.degrees(np.arccos(cosang)).max())
        distmax = float(dist.max())
        nfac = np.bincount(self.owner, minlength=self.mesh.ne)
        bad_vertices = [int(v) for v, n in zip(self.vertices["vertex"], self.vertices["nfacet"]) if n != 2]
        three = [int(K) for K in np.flatnonzero(nfac == 3)]
        fail, warn = [], []
        if folded:
            warn.append(f"fold: a gap Jacobian <= 0 on {len(folded)} facets of Gamma_h (min J / max |J| = {jmin:.3g})")
        if bad_vertices:
            fail.append(f"vertex: {len(bad_vertices)} vertices of Gamma_h with a number of facets other than two")
        if three:
            fail.append(f"3facet: {len(three)} elements with all facets on Gamma_h")
        if depth * kappa > WARN_DEPTH_KAPPA:
            warn.append(f"depth*kappa: {depth * kappa:.3g} > {WARN_DEPTH_KAPPA}")
        if distmax > WARN_DIST_H * h:
            warn.append(f"distance: Gamma_F is {distmax / h:.3g} h from Gamma (> {WARN_DIST_H} h)")
        if angmax > WARN_ANGLE:
            warn.append(f"angle: the normals of Gamma_F and Gamma differ by {angmax:.3g} degrees (> {WARN_ANGLE})")
        return GuardReport(
            verdict="FAIL" if fail else ("WARN" if warn else "PASS"), fail=fail, warn=warn, jmin=float(jmin),
            folded=folded, fold_frac=nneg / max(ntot, 1), bad_vertices=bad_vertices, three_facet_elements=three,
            two_facet_elements=[int(K) for K in np.flatnonzero(nfac == 2)], gap_over_h=depth / h,
            depth_kappa=depth * kappa, kappa=kappa, distance_over_h=distmax / h, angle=angmax,
            facet_test_min=float(ftest_min), facet_test_failures=nftest, h=h, nfacet=len(self.facet_nr))


class GuardReport:
    """Result of ExtendedElements.check(): verdict ("PASS" | "WARN" | "FAIL"), fail
    and warn (lists of reasons), jmin (smallest gap Jacobian over its facet's
    largest |J|), folded (facet numbers with a Jacobian <= 0), fold_frac (fraction
    of gap points), bad_vertices (vertex numbers), three_facet_elements,
    two_facet_elements (reported, not failed), gap_over_h, depth_kappa, kappa,
    distance_over_h, angle (degrees), facet_test_min and facet_test_failures
    (n_F . (X - x) / |X - x| <= 0: reported only), h, nfacet."""

    def __init__(self, **kw):
        self.__dict__.update(kw)

    def __repr__(self):
        reasons = self.fail + self.warn
        return f"GuardReport({self.verdict}: " + ("; ".join(reasons) if reasons else
                                                   f"no fold (min J / max |J| = {self.jmin:.3g}), topology "
                                                   f"valid, no warning") + ")"


def _add_cloud(bf, p):
    """bf += p (a CloudIntegral): the ordinary part of X.dx through NGSolve, the points as special elements."""
    if p.volume is not None:
        measure._previous_iadd(bf, p.coef * dx(definedonelements=p.volume, bonus_intorder=p.bonus_intorder))
    _AddCloudIntegral(bf, p)


measure.SPLIT[CloudIntegral] = _add_cloud
