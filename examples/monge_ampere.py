"""det D^2 u = f in Omega, u = g on its boundary, u convex (2D), by mixed HDG
and the Bellman iteration (Le-Wikstroem), on a fitted mesh or on an unfitted
background mesh with the Transfer Path Method (Omega = {phi < 0}).

Each step is a linear non-divergence HDG problem (q = -grad u, so
D^2 u = -Grad q) with the Hessian of the previous iterate frozen,

    cof(S_{j-1}) : D^2 u_j = 2 sqrt(f det S_{j-1})     rhs="bellman"
    cof(S_{j-1}) : D^2 u_j = f + det S_{j-1}           rhs="newton" (Loeper-Rapetti)

with S_{-1} = I (step 0 is the Poisson problem Delta u_0 = 2 sqrt f), S_j the
discrete Hessian H_j = -Grad q_h (elementwise; no Hessian unknown) after the
convexity safeguard (Clip, Replace). With A = cof S the element and facet rows
are

    (A : Grad q, v)_T + <tau (u - uhat), v>_dT = -(s, v)_T
    <{{A}} q.n + tau (u - uhat), mu>_dT        = 0     (interior facets)

No derivative of A is needed: for A = cof(Grad q_h) the Piola identity
div cof = 0 makes the element row the divergence form. The facet flux uses the
single-valued facet average {{A}} (with the two-valued elementwise A the
iteration is unstable). In 2D cof is linear and cof(E) : H = cof(H) : E, so
the consistency error is quadratic in the Hessian error and u_h, q_h converge
at O(h^{k+1}).

rhs="fixedpoint" is the Nguyen-Peraire (J. Sci. Comput. 2024) fixed point for
comparison, -Delta u_j = -sqrt(|H_{j-1}|_F^2 + 2 f) (one factorisation; O(h^k)
for u_h, q_h); hessian="trace" is their Hessian (13), -Grad q_h plus a lifting
of the stabilisation jump.

On an unfitted mesh the facet row on Gamma_h is that of poisson_tpm.py,
uhat.Transfer(p, gradient=-q) = g(xbar).

Manufactured solution u = exp(|x|^2/2) (Nguyen-Peraire Ex. 1 = Le-Wikstroem
Ex. 6.1.1) on the unit disk (TPM or fitted, curved) and an ellipse (TPM).
Ported from ngsolve-tpm (ngshdg.ma, examples/ma_convergence.py).

    python monge_ampere.py                                        all cases, k = 1, 2, 3
    python monge_ampere.py --case disk --k 2 --rhs fixedpoint --hessian trace
    python monge_ampere.py --case "fitted disk" --k 1 2 --replace
"""

import argparse
import math
from functools import partial
from types import SimpleNamespace

import numpy as np
from netgen.geom2d import SplineGeometry
from ngsolve import *

from convergence import coefficients, main
from poisson import solve_linear_system
from poisson_tpm import background_mesh
from ngstpm import boundary_ds, interior_ds, restrict, transfer_paths, unfitted_domain

IDENTITY = CF((1, 0, 0, 1), dims=(2, 2))


def cof2(S):
    """Cofactor matrix of a 2x2 CF (det(S) S^{-1} for invertible S)."""
    return CF((S[1, 1], -S[0, 1], -S[1, 0], S[0, 0]), dims=(2, 2))


def clip_hessian(H, eps, symmetrize=False):
    """Eigenvalue clipping of a 2x2 Hessian CF: H itself where
    lambda_min(sym H) >= eps (unless symmetrize), elsewhere sym H with its
    eigenvalues floored at eps. H is not symmetrised where it is convex: for
    H = -Grad q_h, div cof(H) = 0 elementwise, which sym H loses
    (div cof(sym Grad q_h) ~ grad curl q_h, oscillatory; the iteration was
    observed to diverge). Returns (S, det S, lambda_min(sym H))."""
    a, d = H[0, 0], H[1, 1]
    b = 0.5 * (H[0, 1] + H[1, 0])
    m = 0.5 * (a + d)
    r = sqrt(0.25 * (a - d) ** 2 + b ** 2)
    l1, l2 = m - r, m + r
    l1c = IfPos(l1 - eps, l1, eps)
    l2c = IfPos(l2 - eps, l2, eps)
    mc, rc = 0.5 * (l1c + l2c), 0.5 * (l2c - l1c)
    S = CF((a, b, b, d), dims=(2, 2))
    Sc = mc * IDENTITY + IfPos(r - 1e-14, (rc / r) * (S - m * IDENTITY), 0.0 * IDENTITY)
    detSc = l1c * l2c
    if symmetrize:
        return Sc, detSc, l1
    detH = H[0, 0] * H[1, 1] - H[0, 1] * H[1, 0]
    return IfPos(l1 - eps, H, Sc), IfPos(l1 - eps, detH, detSc), l1


class Clip:
    """Eigenvalue clipping at eps (clip_hessian). The floor must lie between
    what conditions the operator and lambda_min of the solution; for nearly
    degenerate problems that window is empty, use Replace.

    setup(H, mesh, D) returns the CFs (S, det S) of the GridFunction H;
    update(), after every update of H, the area where the safeguard acts."""

    def __init__(self, eps=1e-6):
        self.eps = eps

    def setup(self, H, mesh, D):
        self._mesh, self._dV = mesh, dx(definedonelements=D)
        S, detS, self.lmin = clip_hessian(H, self.eps)
        return S, detS

    def update(self):
        return Integrate(IfPos(self.eps - self.lmin, 1.0, 0.0) * self._dV, self._mesh)


class Replace(Clip):
    """Le-Wikstroem's step (3) on a mesh: on the elements where
    lambda_min(sym H) < eps the Bellman matrix B = cof(H) / sqrt(det H) is
    replaced by the det-1-normalised mean of B over the nearest convex
    elements, filled layer by layer through facet neighbours. Stored as
    H_rep = cof(B) (det H_rep = 1, so the Bellman source is 2 sqrt f).
    Clipping at eps remains as a backstop."""

    def setup(self, H, mesh, D):
        self._mesh, self._dV = mesh, dx(definedonelements=D)
        V0 = L2(mesh, order=0)
        if V0.ndof != mesh.ne:
            raise RuntimeError("unexpected dof layout of L2(order=0)")
        self._mark = GridFunction(V0)
        self._hrep = [GridFunction(V0) for _ in range(3)]    # H00, H01, H11
        h = self._hrep
        Hrep = CF((h[0], h[1], h[1], h[2]), dims=(2, 2))
        self.lmin = clip_hessian(H, self.eps)[2]
        Ssym, detSsym, _ = clip_hessian(H, self.eps, symmetrize=True)
        self._B = cof2(Ssym) / sqrt(detSsym)

        self._inner = np.array(list(D), dtype=bool)
        self._nbrs = [[] for _ in range(mesh.ne)]
        owners = {}
        for el in mesh.Elements(VOL):
            if self._inner[el.nr]:
                for f in el.facets:
                    owners.setdefault(f.nr, []).append(el.nr)
        for pair in owners.values():
            if len(pair) == 2:
                self._nbrs[pair[0]].append(pair[1])
                self._nbrs[pair[1]].append(pair[0])
        self._area = np.array(Integrate(CF(1.0) * self._dV, mesh, element_wise=True))
        S, detS, _ = clip_hessian(IfPos(self._mark - 0.5, Hrep, H), self.eps)
        return S, detS

    def update(self):
        mesh = self._mesh
        bad = np.array(Integrate(IfPos(self.eps - self.lmin, 1.0, 0.0) * self._dV, mesh, element_wise=True)) > 0
        self._mark.vec.FV().NumPy()[:] = bad
        if not bad.any():
            return 0.0
        Bm = np.zeros((mesh.ne, 3))
        for c, (i, j) in enumerate(((0, 0), (0, 1), (1, 1))):
            Bm[:, c] = np.array(Integrate(self._B[i, j] * self._dV, mesh, element_wise=True))
        inner = self._inner
        Bm[inner] /= self._area[inner, None]
        filled = inner & ~bad
        todo = set(np.flatnonzero(bad))
        while todo:
            layer = {}
            for e in todo:
                good = [n for n in self._nbrs[e] if filled[n]]
                if good:
                    layer[e] = Bm[good].mean(axis=0)
            if not layer:                   # no convex element reachable
                layer = {e: np.array([1.0, 0.0, 1.0]) for e in todo}
            for e, b in layer.items():
                Bm[e] = b / math.sqrt(b[0] * b[2] - b[1] ** 2)
                filled[e] = True
            todo -= set(layer)
        self._hrep[0].vec.FV().NumPy()[:] = np.where(bad, Bm[:, 2], 0.0)
        self._hrep[1].vec.FV().NumPy()[:] = np.where(bad, -Bm[:, 1], 0.0)
        self._hrep[2].vec.FV().NumPy()[:] = np.where(bad, Bm[:, 0], 0.0)
        return float(self._area[bad].sum())


def facet_average(mesh, A, order, D):
    """{{A}} = (A_+ + A_-)/2 on interior facets (A on Gamma_h) for a 2x2 CF A,
    as the L2 projection of its two-valued trace onto a single-valued facet
    space. Returns the CF and the function that recomputes it from the
    current GridFunctions in A."""
    space = restrict(FacetFESpace(mesh, order=order), D)
    dS = dx(element_boundary=True, definedonelements=D)
    lam, mu = space.TnT()
    mass = BilinearForm(space)
    mass += lam * mu * dS
    mass.Assemble()
    Minv = mass.mat.Inverse(inverse="sparsecholesky")
    flat = A.Reshape((4,))
    loads = []
    for i in range(4):
        lf = LinearForm(space)
        lf += flat[i] * mu * dS
        loads.append(lf)
    gfs = [GridFunction(space) for _ in range(4)]

    def update():
        with TaskManager():
            for lf, gf in zip(loads, gfs):
                lf.Assemble()
                gf.vec.data = Minv * lf.vec

    update()
    return CF(tuple(gfs), dims=(2, 2)), update


def solve(mesh, order, f, g, phi=None, rhs="bellman", hessian="grad", safeguard=None, tau=1.0,
          maxit=40, tol=1e-9):
    """Iterate until the relative max-change of the coefficients of u_h is
    below tol (at most maxit steps).

    g: callable of the coordinate CFs, g(X, Y) -> CF. phi: None for a fitted
    mesh (u = g on its boundary), or the level set of Omega = {phi < 0} on a
    background mesh. safeguard: Clip() (default) or Replace().
    Returns a namespace with q, u, uhat (the components), H (the discrete
    Hessian of the last solve), D (the elements of D_h), history (per step:
    increment, ma_residual = ||det(-Grad q_h) - f||, safeguard_area),
    converged and ndof (coupled dofs).
    """
    if order < 1:
        raise ValueError("order >= 1 required (Grad q_h vanishes for k = 0)")
    if rhs not in ("bellman", "newton", "fixedpoint"):
        raise ValueError(f"unknown rhs {rhs!r}")
    if hessian not in ("grad", "trace"):
        raise ValueError(f"unknown Hessian {hessian!r}")
    if phi is None:
        D = BitArray(mesh.ne)
        D.Set()
    else:
        D = unfitted_domain(mesh, phi)[0]

    n = specialcf.normal(2)
    dV = dx(definedonelements=D)
    dS = dx(element_boundary=True, definedonelements=D)

    V = restrict(VectorL2(mesh, order=order), D)
    W = restrict(L2(mesh, order=order), D)
    M = restrict(FacetFESpace(mesh, order=order, dirichlet=".*"), D)
    fes = V * W * M
    (q, u, uhat), (r, v, mu) = fes.TnT()

    H = GridFunction(restrict(MatrixValued(L2(mesh, order=order), dim=2), D))
    H.Set(IDENTITY)
    if rhs == "fixedpoint":
        flux = q
        element = -q * grad(v) * dV + (q * n + tau * (u - uhat)) * v * dS
        source = -sqrt(InnerProduct(H, H) + 2 * f)
        update_facet = lambda: None
    else:
        safeguard = Clip() if safeguard is None else safeguard
        S, detS = safeguard.setup(H, mesh, D)
        A = cof2(S)
        A_facet, update_facet = facet_average(mesh, A, order, D)
        flux = A_facet * q
        element = InnerProduct(A, Grad(q)) * v * dV + tau * (u - uhat) * v * dS
        source = -(2 * sqrt(f * detS) if rhs == "bellman" else f + detS)

    lhs = BilinearForm(fes, condense=True)
    rhs_form = LinearForm(fes)
    lhs += (q * r + grad(u) * r) * dV + (uhat - u) * (r * n) * dS
    lhs += element
    rhs_form += source * v * dV
    lhs += (flux * n + tau * (u - uhat)) * mu * interior_ds(mesh, D)
    if phi is not None:
        p = transfer_paths(mesh, phi, D, order=order + 4)
        dB = boundary_ds(mesh, D, bonus_intorder=max(6, 2 * order))
        lhs += uhat.Transfer(p, gradient=-q) * mu * dB
        rhs_form += g(*p.target) * mu * dB

    gfu = GridFunction(fes)
    qh, uh, uhath = gfu.components
    if hessian == "trace":
        Ht, G = H.space.TnT()
        mass = BilinearForm(H.space)
        mass += InnerProduct(Ht, G) * dV
        mass.Assemble()
        Minv = mass.mat.Inverse(inverse="sparsecholesky")
        lift = LinearForm(H.space)
        lift += InnerProduct(-Grad(qh), G) * dV - tau * (uh - uhath) * InnerProduct(G * n, n) * dS

    Hq = -Grad(qh)
    residual = (Hq[0, 0] * Hq[1, 1] - Hq[0, 1] * Hq[1, 0] - f) ** 2 * dx(definedonelements=D, bonus_intorder=2)
    factorization = None

    def inverse(mat, free):
        nonlocal factorization
        if factorization is None or rhs != "fixedpoint":      # the fixed point keeps its operator
            factorization = mat.Inverse(free, inverse="umfpack")
        return factorization

    history = []
    for step in range(maxit):
        uold = uh.vec.FV().NumPy().copy()
        update_facet()
        gfu.vec[:] = 0.0
        uhath.Set(g(x, y), definedon=mesh.Boundaries(".*"))      # fitted boundary
        with TaskManager():
            solve_linear_system(lhs, rhs_form, gfu, inverse)
        unew = uh.vec.FV().NumPy()
        inc = float("inf") if step == 0 else float(np.abs(unew - uold).max() / max(np.abs(unew).max(), 1e-300))
        record = {"step": step, "increment": inc, "ma_residual": math.sqrt(abs(Integrate(residual, mesh)))}
        with TaskManager():
            if hessian == "grad":
                H.Set(Hq, definedonelements=D)
            else:
                lift.Assemble()
                H.vec.data = Minv * lift.vec
        if rhs != "fixedpoint":
            record["safeguard_area"] = safeguard.update()
        history.append(record)
        if inc < tol:
            break
    return SimpleNamespace(q=qh, u=uh, uhat=uhath, H=H, D=D, history=history, converged=history[-1]["increment"] < tol,
                           ndof=sum(fes.FreeDofs(True)), components=gfu.components)


def postprocess(mesh, order, qh, uh, D):
    """Superconvergent u* in P_{k+1}(T) (Cockburn-Gopalakrishnan-Lazarov):
    (grad u*, grad w)_T = -(q_h, grad w)_T, (u*, 1)_T = (u_h, 1)_T."""
    dV = dx(definedonelements=D)
    fes = restrict(L2(mesh, order=order + 1), D) * restrict(L2(mesh, order=0), D)
    (us, lam), (w, z) = fes.TnT()
    a = BilinearForm(fes)
    a += (grad(us) * grad(w) + lam * w + us * z) * dV
    b = LinearForm(fes)
    b += (-qh * grad(w) + uh * z) * dV
    gf = GridFunction(fes)
    with TaskManager():
        a.Assemble()
        b.Assemble()
        gf.vec.data = a.mat.Inverse(fes.FreeDofs(), inverse="umfpack") * b.vec
    return gf.components[0]


def exponential():
    """u = exp(|x|^2/2), f = (1 + |x|^2) exp(|x|^2)
    (Nguyen-Peraire Ex. 1 = Le-Wikstroem Ex. 6.1.1); q = -grad u, H = D^2 u."""
    g = lambda X, Y: exp(0.5 * (X * X + Y * Y))
    u = g(x, y)
    return SimpleNamespace(g=g, f=(1 + x * x + y * y) * exp(x * x + y * y), u=u, q=CF((-x * u, -y * u)),
                           H=u * CF((1 + x * x, x * y, x * y, 1 + y * y), dims=(2, 2)))


def degenerate(eps):
    """u = (x - 1/2)^4 / 2 + eps x^2 + y^2, lambda_min(D^2 u) = 2 eps on
    x = 1/2 (Le-Wikstroem Ex. 6.1.2): nearly degenerate for small eps."""
    g = lambda X, Y: 0.5 * (X - 0.5) ** 4 + eps * X * X + Y * Y
    return SimpleNamespace(g=g, f=(6 * (x - 0.5) ** 2 + 2 * eps) * 2, u=g(x, y),
                           q=CF((-(2 * (x - 0.5) ** 3 + 2 * eps * x), -2 * y)),
                           H=CF((6 * (x - 0.5) ** 2 + 2 * eps, 0, 0, 2), dims=(2, 2)))


def errors(mesh, order, sol, P, u_star=True):
    """L2(D_h) errors of u_h, q_h, H_h and the postprocessed u*."""
    dV = dx(definedonelements=sol.D, bonus_intorder=4)
    l2 = lambda e: math.sqrt(abs(Integrate(InnerProduct(e, e) * dV, mesh)))
    out = {"|u-uh|": l2(sol.u - P.u), "|q-qh|": l2(sol.q - P.q), "|H-Hh|": l2(sol.H - P.H)}
    if u_star:
        out["|u-u*|"] = l2(postprocess(mesh, order, sol.q, sol.u, sol.D) - P.u)
    return out


def fitted_disk(maxh, order):
    """The unit disk, meshed and curved (order + 2)."""
    geo = SplineGeometry()
    geo.AddCircle((0, 0), 1.0, bc="circle")
    mesh = Mesh(geo.GenerateMesh(maxh=maxh))
    mesh.Curve(order + 2)
    return mesh


GEOMETRIES = {
    "disk": lambda X, Y: sqrt(X * X + Y * Y) - 1.0,
    "ellipse": lambda X, Y: sqrt((X / 1.15) ** 2 + (Y / 0.75) ** 2) - 1.0,
}
CASES = {case: {k: (0.2, 0.1, 0.05) for k in (1, 2, 3)} for case in (*GEOMETRIES, "fitted disk")}
COLUMNS = ("|u-uh|", "|q-qh|", "|H-Hh|", "|u-u*|")


def row(case, k, maxh, solution=False, rhs="bellman", hessian="grad", replace=False, maxit=100):
    P = exponential()
    if case == "fitted disk":
        mesh, phi = fitted_disk(maxh, k), None
    else:
        mesh, phi = background_mesh(maxh), GEOMETRIES[case]
    sol = solve(mesh, k, P.f, P.g, phi, rhs=rhs, hessian=hessian, safeguard=Replace() if replace else None,
                maxit=maxit)
    r = dict(errors(mesh, k, sol, P), its=len(sol.history), converged=sol.converged, ndof=sol.ndof)
    if solution:
        r["solution"] = coefficients(sol.components)
    return r


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)     # --h is convergence.main's
    parser.add_argument("--rhs", choices=["bellman", "newton", "fixedpoint"], default="bellman")
    parser.add_argument("--hessian", choices=["grad", "trace"], default="grad")
    parser.add_argument("--replace", action="store_true", help="Le-Wikstroem replacement safeguard")
    parser.add_argument("--maxit", type=int, default=100)
    args, rest = parser.parse_known_args()
    main(partial(row, rhs=args.rhs, hessian=args.hessian, replace=args.replace, maxit=args.maxit), CASES, COLUMNS,
         extras={"its": "3d", "ndof": "6d", "converged": ""}, argv=rest)
