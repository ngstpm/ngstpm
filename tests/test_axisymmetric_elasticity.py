"""Checks of examples/axisymmetric_elasticity.py (r-weighted L2 errors of eta, sigma, s, gamma).

Manufactured eta = (sin(pi z) exp(-r^2), r cos(pi z) cos(pi r / 2)) on the unit square (axis r = 0
inert, traction on z = 1, Dirichlet elsewhere), E = 1, nu = 0.3, beta = 1; observed EOCs
n = 16 -> 32 (examples/axisymmetric_elasticity.py, 2026-12-15):
    k = 1: 1.96, 1.92, 1.87, 1.90;  k = 2: 2.97, 2.91, 2.86, 2.84;  k = 3: 3.98, 4.04, 3.95, 4.06
(n = 8 -> 16: k = 1: 2.11, 2.20, 2.03, 2.09; k = 2: 3.13, 3.11, 3.11, 3.15; k = 3: 4.36-4.58).
Nearly incompressible, bounded data (DIVFREE + DISPLACEMENT / lam), k = 2, n = 32: errors
1.342e-5, 1.988e-5, 1.267e-5, 2.783e-5 at nu = 0.49999999 against 1.731e-5, 2.541e-5,
1.672e-5, 3.929e-5 at nu = 0.3, EOCs 2.99, 2.94, 2.93, 2.90 (k = 1: 1.96, 1.94, 1.92, 1.90):
no locking. With DISPLACEMENT itself the errors grow with lam as the exact stress does
(lam tr eps^3D; nu = 0.49: x 16), the rates unchanged."""
import sys
from math import log2
from pathlib import Path

import pytest
from ngsolve import CF, Mesh, x, y

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import axisymmetric_elasticity as ae  # noqa: E402
from elasticity import lame  # noqa: E402


def rates(k, data, nu, ns=(8, 16), beta=1.0):
    lam, mu = lame(1.0, nu)
    eta, sig, s, gam, f = ae.manufactured(*data, lam, mu, beta)
    E = []
    for n in ns:
        mesh = ae.unit_square(n)
        E.append(ae.errors(mesh, ae.solve(mesh, k, lam, mu, f, eta, sig * CF((1, 0)), beta), eta, sig, s, gam, k))
    return [log2(E[0][i] / E[1][i]) for i in range(4)], E


@pytest.mark.parametrize("k", [1, 2])
def test_rates(k):
    r, E = rates(k, ae.DISPLACEMENT, 0.3)
    assert min(r) > k + 1 - 0.25, (r, E)


def test_no_locking():
    """k = 2, bounded data: at nu = 0.49999999 the errors (n = 16) are at most those of nu = 0.3
    (observed 1.066e-4, 1.528e-4, 9.655e-5, 2.083e-4 against 1.371e-4, 1.956e-4, 1.245e-4,
    2.904e-4), and the rates stay 3."""
    k = 2
    E = {}
    for nu in (0.3, 0.49999999):
        r, E[nu] = rates(k, ae.bounded(lame(1.0, nu)[0]), nu)
        assert min(r) > k + 1 - 0.25, (nu, r, E[nu])
    assert all(a <= b for a, b in zip(E[0.49999999][1], E[0.3][1])), E


def test_stretch_exact():
    """Axial stretch plus uniform radial expansion, eta = (0.3 z, -0.2 r), lies in the spaces
    (constant stresses): reproduced to round-off for k = 1 (observed max error 4.3e-15)."""
    k = 1
    lam, mu = lame(1.0, 0.3)
    eta, sig, s, gam, f = ae.manufactured(0.3 * x, CF(-0.2), CF(0), lam, mu)
    mesh = ae.unit_square(4)
    e = ae.errors(mesh, ae.solve(mesh, k, lam, mu, f, eta, sig * CF((1, 0))), eta, sig, s, gam, k)
    assert max(e) < 1e-11, e


def thick_cylinder(n, a=0.5, b=1.0):
    """The meridian (0, 1) x (a, b) of a thick cylinder: "inner" r = a, "outer" r = b, "ends"."""
    from netgen.geom2d import SplineGeometry
    geo = SplineGeometry()
    p = [geo.AppendPoint(*q) for q in ((0, a), (1, a), (1, b), (0, b))]
    for i, bc in enumerate(("inner", "ends", "outer", "ends")):
        geo.Append(["line", p[i], p[(i + 1) % 4]], bc=bc)
    return Mesh(geo.GenerateMesh(maxh=(b - a) / n))


@pytest.mark.parametrize("k", [1, 2])
def test_lame_cylinder(k):
    """Lame's pressurised thick cylinder with axial strain: eta = (C z, A r + B / r), f = 0, the
    pressure on the inner wall r = 1/2 as traction, Dirichlet on the outer wall and the ends.
    Observed (n = 4 -> 8 -> 16): k = 1: 1.98, 2.03, 1.98, 2.08 -> 2.04, 2.08, 2.04, 2.11;
    k = 2: 3.01, 3.03, 3.00, 3.18 -> 3.09, 3.12, 3.10, 3.22."""
    lam, mu = lame(1.0, 0.3)
    eta, sig, s, gam, f = ae.manufactured(0.1 * x, 0.2 + 0.05 / (y * y), CF(0), lam, mu)
    E = []
    for n in (4, 8):
        mesh = thick_cylinder(n)
        gfu = ae.solve(mesh, k, lam, mu, f, eta, sig * CF((0, -1)), dirichlet="outer|ends", neumann="inner")
        E.append(ae.errors(mesh, gfu, eta, sig, s, gam, k))
    r = [log2(E[0][i] / E[1][i]) for i in range(4)]
    assert min(r) > k + 1 - 0.25, (r, E)


def test_fluid_limit():
    """lam = inf and beta = 0: the rows are those of axisymmetric_stress.py; the Stokes solution
    of axisymmetric_stress.oseen is reproduced to round-off (observed 8.1e-14 relative)."""
    import axisymmetric_stress as ax
    k, mu = 2, 0.1
    W, G, Wr_r = ae.DIVFREE
    u, sig, s, gam, f = ae.manufactured(W, G, Wr_r, ae.INF, mu, p=y * y * CF(1) * (1 + x))
    gN = sig * CF((1, 0))
    mesh = ae.unit_square(4)
    a = ae.solve(mesh, k, ae.INF, mu, f, u, gN).vec
    b = ax.oseen(mesh, k, mu, f, u, gN).vec
    d = a.CreateVector()
    d.data = a - b
    assert d.Norm() < 1e-10 * b.Norm(), (d.Norm(), b.Norm())
