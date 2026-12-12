"""Poisson with the extended-element Neumann closure (X-TPM-HDG): coupling types and
static condensation, X.setup and X.dF (plan step 6).

Problem of HDG/reports/assets/tpm-neumann-robust/lab.py: u = sin(pi x) cos(pi y) on
(-1.3, 1.3)^2 minus a hole of radius R = 0.6 (circle or flower), Dirichlet on the
square, Neumann on the hole."""

import sys
from pathlib import Path

import numpy as np
import pytest
from ngsolve import (
    CF, COUPLING_TYPE, FACET, VOL, BilinearForm, ElementId, FacetFESpace, GridFunction, L2, LinearForm, NodeId,
    VectorL2, cos, div, grad, pi, sin, specialcf, x, y,
)

from ngstpm import extended_elements, interior_ds, restrict, transfer_paths, unfitted_domain
from test_extended_geometry import level_set

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from poisson import solve_linear_system  # noqa: E402
from poisson_tpm import background_mesh  # noqa: E402

R = 0.6
uex = sin(pi * x) * cos(pi * y)
qex = CF((-pi * cos(pi * x) * cos(pi * y), pi * sin(pi * x) * sin(pi * y)))
fex = 2 * pi ** 2 * uex


def extended_problem(mesh, geometry, k):
    phi = level_set(geometry, R)
    inner = unfitted_domain(mesh, phi)[0]
    X = extended_elements(transfer_paths(mesh, phi, inner, order=k + 4), order=k)
    fes = restrict(VectorL2(mesh, order=k), inner) * restrict(L2(mesh, order=k), inner) \
        * restrict(FacetFESpace(mesh, order=k, dirichlet=".*"), inner)
    return X, fes, inner


def poisson_forms(X, fes, inner, condense, tau=1.0):
    """The extended Poisson form (as examples/poisson_tpm_neumann.py, neumann="extended")."""
    mesh = fes.mesh
    n = specialcf.normal(2)
    (q, u, uhat), (r, v, mu) = fes.TnT()
    qhat_n = q * n + tau * (u - uhat)
    lhs, rhs = BilinearForm(fes, condense=condense), LinearForm(fes)
    lhs += q * r * X.dx - u * div(r) * X.dx + uhat * (r * n) * X.dF
    lhs += -q * grad(v) * X.dx + qhat_n * v * X.dF
    lhs += qhat_n * mu * interior_ds(mesh, inner)
    lhs += (u + q * X.nu / tau) * (r * X.nu) * X.dGamma
    uS = X.avg(u) + X.jump(q) * X.nS / (2 * tau)
    qS = X.avg(q) * X.nS + tau / 2 * X.jump(u)
    lhs += (uS * X.jump(r) * X.nS + qS * X.jump(v)) * X.dS
    gN = qex * X.nu
    rhs += fex * v * X.dx + gN / tau * (r * X.nu) * X.dGamma - gN * v * X.dGamma
    return lhs, rhs


def solve_extended(X, fes, inner, condense):
    lhs, rhs = poisson_forms(X, fes, inner, condense)
    gfu = GridFunction(fes)
    gfu.components[2].Set(uex, definedon=fes.mesh.Boundaries(".*"))
    solve_linear_system(lhs, rhs, gfu)
    return gfu, lhs


def gamma_facet_dofs(X, fes):
    return sorted(d for f in X.facet_nr for d in fes.GetDofNrs(NodeId(FACET, int(f))))


# ------------------------------------------------------------------ step 6 ----
@pytest.mark.parametrize("geometry, h", [("circle", 0.1), ("flower", 0.1)])
def test_1_condensed_and_uncondensed_solves_agree(geometry, h):
    """k = 2: the solution vectors (all dofs) of condense=True and condense=False agree to
    1e-11 (max norm); X.setup is called once, on the built compound space, before both forms."""
    mesh = background_mesh(h)
    X, fes, inner = extended_problem(mesh, geometry, 2)
    X.setup(fes)
    vecs = [solve_extended(X, fes, inner, c)[0].vec.FV().NumPy().copy() for c in (True, False)]
    diff = np.abs(vecs[0] - vecs[1]).max()
    print(f"{geometry} h={h}: |condensed - uncondensed| = {diff:.2e} (max |x| {np.abs(vecs[1]).max():.2e})")
    assert np.isfinite(vecs[0]).all() and diff < 1e-11


def test_2_global_dofs_are_the_interior_facets_and_the_boundary_elements():
    """Flower, h = 0.1, k = 2. Global dofs: CouplingType neither LOCAL_DOF nor UNUSED_DOF
    (free or Dirichlet). Their number equals (dofs of the facets of D_h that are not on
    Gamma_h, mesh boundary facets included: Dirichlet) + (q, u dofs of the boundary
    elements); the facet dofs of Gamma_h are UNUSED_DOF and in neither FreeDofs();
    FreeDofs(coupling=True) is the global dofs minus the Dirichlet ones. Before setup the
    q, u dofs of the boundary elements are LOCAL_DOF and the Gamma_h facet dofs are global."""
    mesh = background_mesh(0.1)
    X, fes, inner = extended_problem(mesh, "flower", 2)
    nq = fes.components[0].ndof + fes.components[1].ndof           # q, u dofs come first
    ct = lambda: np.array([fes.CouplingType(d) for d in range(fes.ndof)])
    Q, U = COUPLING_TYPE.LOCAL_DOF, COUPLING_TYPE.UNUSED_DOF
    bnd = sorted({d for K in np.flatnonzero(X.elements) for d in fes.GetDofNrs(ElementId(VOL, int(K))) if d < nq})
    gam = gamma_facet_dofs(X, fes)
    facets = sorted({d for f in mesh.facets if not X.facets[f.nr] and any(inner[e.nr] for e in f.elements)
                     for d in fes.GetDofNrs(NodeId(FACET, f.nr))})
    before = ct()
    assert all(before[d] == Q for d in bnd) and all(before[d] not in (Q, U) for d in gam)
    X.setup(fes)
    after = ct()
    glob = [d for d in range(fes.ndof) if after[d] not in (Q, U)]
    free, free_c = fes.FreeDofs(), fes.FreeDofs(coupling=True)
    dirichlet = [d for d in glob if not free[d]]
    print(f"global {len(glob)} = facets {len(facets)} + boundary-element q,u {len(bnd)}; "
          f"Gamma_h facet dofs {len(gam)} unused; Dirichlet {len(dirichlet)}; free coupling {sum(free_c)}")
    assert len(gam) == 3 * len(X.facet_nr) and set(gam).isdisjoint(facets)
    assert sorted(glob) == sorted(facets + bnd) and len(glob) == len(facets) + len(bnd)
    assert all(after[d] == U and not free[d] and not free_c[d] for d in gam)
    assert sum(free_c) == len(glob) - len(dirichlet) and all(free_c[d] for d in bnd)
    assert all(after[d] == Q for d in range(nq) if d not in set(bnd))       # interior elements: still local


def test_3_unused_facet_dofs_are_outside_the_system():
    """Flower, h = 0.1, k = 2, uncondensed: the rows and columns of the Gamma_h facet dofs
    are exactly zero (no form has a term there: X.dF multiplies by 0, interior_ds excludes
    them); they are kept out of the solve by FreeDofs(), so the system on the free dofs is
    nonsingular and the solution there is 0. The same with condense=True and
    FreeDofs(coupling=True)."""
    mesh = background_mesh(0.1)
    X, fes, inner = extended_problem(mesh, "flower", 2)
    X.setup(fes)
    gam = set(gamma_facet_dofs(X, fes))
    for condense in (False, True):
        gfu, lhs = solve_extended(X, fes, inner, condense)
        r_, c_, val = (np.asarray(t) for t in lhs.mat.COO())
        touch = np.isin(r_, list(gam)) | np.isin(c_, list(gam))
        sol = gfu.vec.FV().NumPy()
        print(f"condense={condense}: {touch.sum()} stored entries on Gamma_h facet dofs, max |value| "
              f"{np.abs(val[touch]).max() if touch.any() else 0:.1e}; solution there {np.abs(sol[list(gam)]).max():.1e}")
        assert np.all(val[touch] == 0) and np.isfinite(sol).all() and np.all(sol[list(gam)] == 0)
