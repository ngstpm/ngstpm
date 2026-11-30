"""Checks of examples/axisymmetric_stress.py on the manufactured psi-solution of
test_axisymmetric_ns.py (u_r = O(r), traction outlet, Dirichlet elsewhere, axis inert).
Observed (r-weighted L2, n = 8 -> 16, mu = 0.1): Stokes k = 1, 2, 3: u 2.03, 3.11, 4.17;
sigma 2.00, 3.07, 4.22; s 2.03, 3.14, 4.22; gamma 1.82, 3.00, 4.28; p 1.99, 3.12, 4.23.
Oseen (q = r u, S = mu + 1) k = 1, 2, 3: u 2.08, 3.13, 4.15; p 2.16, 3.15, 4.15.
Picard k = 1, 2, 3: u 2.11, 3.14, 4.17; p 2.12, 3.11, 4.11; 22 steps."""
import sys
from math import log2
from pathlib import Path

import pytest
from ngsolve import CF, InnerProduct, Integrate, cos, div, pi, sin, sqrt, x, y

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import axisymmetric_stress as ax  # noqa: E402
from test_axisymmetric_ns import manufactured, square  # noqa: E402

MU = 0.1


def exact():
    """u, the meridian stress, the hoop stress, gamma, p, f (Navier-Stokes), the convection
    (u . grad) u and the outlet traction."""
    w, ur, p, f, gN = manufactured(MU)
    s_, c = sin(pi * x), cos(pi * x)
    w_z, w_r = pi * c * (2 + 4 * y * y), 8 * y * s_
    ur_z, ur_r = pi * pi * s_ * y * (1 + y * y), -pi * c * (1 + 3 * y * y)
    sig = CF((-p + 2 * MU * w_z, MU * (w_r + ur_z), MU * (w_r + ur_z), -p + 2 * MU * ur_r), dims=(2, 2))
    hoop = -p + 2 * MU * (-pi * c * (1 + y * y))                    # -p + 2 mu u_r / r
    conv = CF((w * w_z + ur * w_r, w * ur_z + ur * ur_r))
    return CF((w, ur)), sig, hoop, (w_r - ur_z) / 2, p, f, conv, gN


def errors(mesh, gfu, k):
    u, sig, hoop, gam, p, *_ = exact()
    sh, s, uh, gh, _, ph = ax.fields(gfu)
    e = lambda a: sqrt(Integrate(InnerProduct(a, a) * y, mesh, order=2 * k + 6))
    return [e(uh - u), e(sh - sig), e(s - hoop), e(gh - gam), e(ph - p)]


def rates(solve, k):
    E = [errors(*solve(square(n)), k) for n in (4, 8, 16)]
    return [log2(E[1][i] / E[2][i]) for i in range(5)], E


@pytest.mark.parametrize("k", [1, 2])
def test_stokes_rates(k):
    u, _, _, _, _, f, conv, gN = exact()
    r, E = rates(lambda m: (m, ax.oseen(m, k, MU, f - conv, u, gN)), k)
    assert min(r) > k + 1 - 0.25, (r, E)


def test_oseen_rates():
    k = 2
    u, _, _, _, _, f, _, gN = exact()
    r, E = rates(lambda m: (m, ax.oseen(m, k, MU, f, u, gN, q=y * u, S=MU + 1)), k)
    assert min(r) > k + 1 - 0.25, (r, E)


def test_q_divergence_free():
    """q** of an Oseen solution: div q** = 0 to round-off, q** . n = 0 on the axis faces,
    and q** close to r u (observed at n = 8, k = 2: 2.6e-12, 7e-19, 3.4e-4)."""
    k = 2
    mesh = square(8)
    u, _, _, _, _, f, _, gN = exact()
    gfu = ax.oseen(mesh, k, MU, f, u, gN, q=y * u, S=MU + 1)
    q = ax.postprocess_q(mesh, k, MU, gfu)
    d = sqrt(Integrate(div(q) ** 2, mesh))
    e = sqrt(Integrate(InnerProduct(q - y * u, q - y * u), mesh))
    assert d < 1e-10, d
    assert e < 1e-3, e


def test_picard():
    """Navier-Stokes by Picard (q** of r u_h): observed u rates 2.11, 3.14, 4.17 (k = 1, 2, 3,
    n = 8 -> 16), 22 steps; here k = 1, n = 4 -> 8 (observed 2.74 in u)."""
    k = 1
    u, _, _, _, _, f, _, gN = exact()
    E = []
    for n in (4, 8):
        mesh = square(n)
        gfu, its, _ = ax.picard(mesh, k, MU, f, u, gN, log=lambda *a: None)
        E.append(errors(mesh, gfu, k)[0])
    assert log2(E[0] / E[1]) > k + 1 - 0.25, E
    assert its < 30


def curved_top(n):
    """The interpolating mesh of the box under r = 0.9 + 0.1 cos(pi z), 0 < z < 1: the wall is
    the polygon through n + 1 points of it (gap O(h^2)); its level set."""
    import numpy as np
    from netgen.geom2d import SplineGeometry
    from ngsolve import Mesh
    geo = SplineGeometry()
    pts = [geo.AppendPoint(0, 0), geo.AppendPoint(1, 0)]
    pts += [geo.AppendPoint(z, 0.9 + 0.1 * np.cos(np.pi * z)) for z in np.linspace(1, 0, n + 1)]
    geo.Append(["line", pts[0], pts[1]], bc="axis")
    geo.Append(["line", pts[1], pts[2]], bc="outlet")
    for i in range(2, len(pts) - 1):
        geo.Append(["line", pts[i], pts[i + 1]], bc="wall")
    geo.Append(["line", pts[-1], pts[0]], bc="inlet")
    return Mesh(geo.GenerateMesh(maxh=1 / n)), lambda X, Y: Y - (0.9 + 0.1 * cos(pi * X))


def wall_velocity(X, Y):
    """u of exact() at (X, Y)."""
    return CF((sin(pi * X) * (2 + 4 * Y * Y), -pi * cos(pi * X) * Y * (1 + Y * Y)))


@pytest.mark.parametrize("picard", [False, True])
def test_interpolating_tpm_rates(picard):
    """Interpolating TPM (vertical paths to the curved wall), k = 2: every field at h^3.
    Observed (n = 8 -> 16) Stokes u, sigma, s, gamma, p 3.14, 3.18, 3.19, 2.91, 3.23 (k = 1:
    2.09-2.25; k = 3: 4.36-4.58); Picard 3.35, 3.28, 3.40, 3.10, 3.39. Without the transfer
    (u(xbar) imposed at x) k = 2 drops to 2.00, 1.83, 1.89, 1.72, 1.88."""
    from ngstpm import transfer_paths
    k = 2
    u, _, _, _, _, f, conv, gN = exact()

    def solve(n):
        mesh, phi = curved_top(n)
        path = transfer_paths(mesh, phi, kind="vertical", order=k + 4, facets=mesh.Boundaries("wall"))
        if picard:
            return mesh, ax.picard(mesh, k, MU, f, u, gN, path=path, gw=wall_velocity, log=lambda *a: None)[0]
        return mesh, ax.oseen(mesh, k, MU, f - conv, u, gN, path=path, gw=wall_velocity)
    E = [errors(*solve(n), k) for n in (8, 16)]
    r = [log2(E[0][i] / E[1][i]) for i in range(5)]
    assert min(r) > k + 1 - 0.35, (r, E)
