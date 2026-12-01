import sys
from math import log2
from pathlib import Path

import numpy as np
import pytest
from ngsolve import (CF, VOL, BilinearForm, BitArray, COUPLING_TYPE, ElementId, Id, InnerProduct, Integrate, L2,
                     LinearForm, Trace, cos, dx, pi, sin, specialcf, x, y, z)
from ngsolve.meshes import MakeStructured3DMesh

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import elasticity  # noqa: E402
from elasticity import _basis3, compliance, errors, hdg_rows, lame, manufactured, skew, solve, spaces  # noqa: E402

LAM, MU = lame(1.0, 0.3)
BCS = {"dirichlet": (".*", False), "mixed": ("left|bottom|back", True)}
SMOOTH = CF((sin(pi * x) * cos(pi * y) * z, cos(pi * x) * sin(pi * y) * sin(pi * z), x * y * cos(pi * z)))


def run(N, k, u, bc="dirichlet"):
    dirichlet, traction = BCS[bc]
    mesh = MakeStructured3DMesh(hexes=False, nx=N, ny=N, nz=N)
    sigma, gamma, f = manufactured(u, LAM, MU)
    gN = sigma * specialcf.normal(3) if traction else None
    sol = solve(mesh, k, LAM, MU, f, u, gN, dirichlet)
    return mesh, sol, errors(mesh, sol, u, sigma, gamma)


def test_compliance():
    """A (2 mu eps + lam tr(eps) I) = eps in 2D (plane strain) and 3D; lam = inf: dev/(2 mu)."""
    for d in (2, 3):
        e = CF(tuple(0.1 * (i + 1) * (j + 2) for i in range(d) for j in range(d)), dims=(d, d))
        eps = 0.5 * (e + e.trans)
        mesh = MakeStructured3DMesh(hexes=False, nx=1, ny=1, nz=1)
        r = compliance(2 * MU * eps + LAM * Trace(eps) * Id(d), LAM, MU) - eps
        assert Integrate(InnerProduct(r, r), mesh) < 1e-28
        dev = e - Trace(e) / d * Id(d)
        r = compliance(e, float("inf"), MU) - dev / (2 * MU)
        assert Integrate(InnerProduct(r, r), mesh) < 1e-28


@pytest.mark.parametrize("k", [1, 2])
def test_enrichment_basis(k):
    """B_m = curl((curl S(p_m)) b_K) is divergence-free with zero normal trace on each element
    (Cockburn-Shi 2013, (B.1)-(B.2)), and P_k^{3x3} + span(B_m) is direct."""
    mesh = MakeStructured3DMesh(hexes=False, nx=1, ny=1, nz=1)
    B = _basis3(mesh, 3 * (k + 1) * (k + 2) // 2)
    n = specialcf.normal(3)
    w = CF((x * x * y + z ** 3, y * z * z - x, x * y * z + y ** 3))
    gw = CF(tuple(w[i].Diff(v) for i in range(3) for v in (x, y, z)), dims=(3, 3))
    for Bm in B:
        assert Integrate(InnerProduct(Bm * n, Bm * n) * dx(element_boundary=True), mesh) < 1e-24
        # (B, grad w)_K = -(div B, w)_K + <B n, w>_dK = 0
        assert max(abs(np.array(Integrate(InnerProduct(Bm, gw), mesh, element_wise=True)))) < 1e-12
    el = 0
    pts = [mesh(*X) for X in np.random.default_rng(1).dirichlet(np.ones(4), 40)
           @ np.array([mesh[v].point for v in mesh[ElementId(VOL, el)].vertices])]
    vals = np.array([[np.array(Bm(p)) for p in pts] for Bm in B]).reshape(len(B), -1)
    mons = [CF(x ** a * y ** b * z ** c) for a in range(k + 1) for b in range(k + 1 - a) for c in range(k + 1 - a - b)]
    Pk = []
    for m in mons:
        mv = np.array([m(p) for p in pts])
        for i in range(9):
            row = np.zeros((len(pts), 9))
            row[:, i] = mv
            Pk.append(row.reshape(-1))
    A = np.vstack([Pk, vals])
    assert np.linalg.matrix_rank(A, tol=1e-9 * np.abs(A).max()) == len(Pk) + len(B)


@pytest.mark.parametrize("k", [1, 2])
def test_local_problems(k):
    """The local block (sigma_P, enrichment, u, gamma) of each element is well conditioned."""
    mesh = MakeStructured3DMesh(hexes=False, nx=1, ny=1, nz=1)
    fes, _ = spaces(mesh, k)
    a = BilinearForm(fes)
    hdg_rows(a, LinearForm(fes), fes.TrialFunction(), fes.TestFunction(), LAM, MU, CF((0, 0, 0)))
    a.Assemble()
    A = np.array(a.mat.ToDense())
    for el in mesh.Elements(VOL):
        loc = [d for d in fes.GetDofNrs(el) if fes.CouplingType(d) == COUPLING_TYPE.LOCAL_DOF]
        assert len(loc) == 15 * (k + 1) * (k + 2) * (k + 3) // 6 + 3 * (k + 1) * (k + 2) // 2   # sP, u, gamma; B
        assert np.linalg.cond(A[np.ix_(loc, loc)]) < 1e8


@pytest.mark.parametrize("bc", BCS)
@pytest.mark.parametrize("k", [1, 2])
def test_patch(k, bc):
    """A displacement of degree k is reproduced to roundoff (sigma, u, gamma, u*)."""
    u = {1: CF((1 + 2 * x - y + z, -3 + x + 4 * y - z, 2 * x - y + 3 * z)),
         2: CF((x * x - 2 * x * y + y * z, 3 * y * y + x * z - x, z * z - x * y + y))}[k]
    _, _, (es, eu, eg, _, _, eus, *_) = run(2, k, u, bc)
    assert max(es, eu, eg, eus) < 1e-10


def test_weak_symmetry():
    """On each element the skew part of sigma_h is L2-orthogonal to P_k^3, yet nonzero."""
    k = 1
    mesh, (sigma_h, *_), _ = run(2, k, SMOOTH)
    for q in (CF(1), x, y, z):
        for i in range(3):
            eta = CF(tuple(q if j == i else 0 for j in range(3)))
            assert max(abs(v) for v in Integrate(InnerProduct(sigma_h, skew(eta)), mesh, element_wise=True)) < 1e-12
    sk = sigma_h - sigma_h.trans
    assert Integrate(InnerProduct(sk, sk), mesh) > 1e-8


def without_enrichment(monkeypatch):
    """sigma in P_k^{3x3} only: stress drops the enrichment and its (single, unused) space
    is kept out of the solve."""
    def enrichment(mesh, order, D=None):
        Z = L2(mesh, order=0)
        for d in range(Z.ndof):
            Z.SetCouplingType(d, COUPLING_TYPE.INTERFACE_DOF)
        top = BitArray(Z.ndof)
        top.Clear()
        return Z, top
    monkeypatch.setattr(elasticity, "enrichment", enrichment)
    monkeypatch.setattr(elasticity, "stress", lambda sP, p, _=None, at=None: sP)


# Structured meshes, E = 1, nu = 0.3, Dirichlet, tau_S = mu, k = 2, N 2 -> 4 (observed EOC):
#   with the enrichment     sigma 2.87, u 2.82, gamma 2.65, u* 3.79 (N 4 -> 6: 2.95, 2.94, 2.83, 3.93)
#   without (P_k^{3x3})     sigma 2.81, u 2.84, gamma 1.60, u* 2.88 (N 4 -> 6: 2.90, 2.95, 1.78, 2.81)
# the enrichment gives the rotation its order and u* its superconvergence (k + 2). Same at
# k = 1, N 12 -> 16: 1.98, 1.99, 1.98, 2.95 with it; 1.87, 2.00, 0.86, 1.80 without.
@pytest.mark.parametrize("enriched", [True, False])
def test_rates(enriched, monkeypatch):
    k = 2
    if not enriched:
        without_enrichment(monkeypatch)
    e1, e2 = run(2, k, SMOOTH)[2], run(4, k, SMOOTH)[2]
    eoc = [log2(a / b) for a, b in zip(e1, e2)]
    assert min(eoc[0], eoc[1]) > k + 0.7
    if enriched:
        assert eoc[2] > k + 0.5 and eoc[5] > k + 1.6
    else:
        assert eoc[2] < k and eoc[5] < k + 1.1


def test_tpm_patch():
    """Unfitted ball (elasticity_tpm.solve with transfer paths, the 3D stress extrapolated
    along them): a linear displacement is reproduced to roundoff."""
    import elasticity_tpm
    from poisson_tpm_3d import GEOMETRIES, background_mesh

    u = CF((1 + 2 * x - y + z, -3 + x + 4 * y - z, 2 * x - y + 3 * z))
    sigma, gamma, f = manufactured(u, LAM, MU)
    mesh = background_mesh(0.6)
    sol, D = elasticity_tpm.solve(mesh, 1, LAM, MU, f, lambda X, Y, Z: u.Replace({x: X, y: Y, z: Z}),
                                  GEOMETRIES["ball"])
    assert D.NumSet() > 0
    assert max(errors(mesh, sol, u, sigma, gamma, D)) < 1e-10
