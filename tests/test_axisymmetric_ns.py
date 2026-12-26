"""Checks of examples/axisymmetric_ns.py: Poiseuille flow is recovered upstream of the outlet
layer (tau_w / tau_P = 1), and a manufactured solution with u_r != 0 converges at the
Taylor-Hood rates (velocity in the r-weighted L2 norm h^{k+1}; observed 3.14 (k = 2), 4.13 (k = 3)
at n = 8 -> 16)."""
import sys
from math import log2
from pathlib import Path

import pytest
from ngsolve import CF, IfPos, Integrate, Mesh, cos, pi, sin, sqrt, x, y
from netgen.geom2d import SplineGeometry

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import axisymmetric_ns as ax  # noqa: E402


def test_poiseuille_upstream():
    """No stenosis: w = 2 (1 - r^2), u_r = 0, p = -8 nu z + const is in the Taylor-Hood space.
    It is not the exact discrete solution: Tu's outlet condition sigma n = 0 asks for
    nu dw/dr = 0 at the outlet, which Poiseuille flow violates; the outlet layer decays upstream,
    so the check is on z < 12 (25 radii from the outlet), pressure modulo its mean there."""
    mesh = ax.tube_mesh(0.0, 2.5, h=1.0, hnear=0.5, order=2)
    Re = 100.0
    gfu, _ = ax.solve(mesh, 2, [Re], log=lambda s: None)
    w, ur, p = gfu.components
    nu = 2 / Re
    up = IfPos(12 - x, 1, 0) * y
    vol = Integrate(up, mesh)
    pe = p + 8 * nu * x
    pe = pe - Integrate(pe * up, mesh) / vol
    e = sqrt(Integrate(((w - 2 * (1 - y * y)) ** 2 + ur ** 2 + pe ** 2) * up, mesh))
    assert e < 1e-8
    _, tau = ax.wall_shear(mesh, gfu, -10.0, 10.0)
    assert max(abs(tau - 1)) < 1e-8


def square(n):
    geo = SplineGeometry()
    p = [geo.AppendPoint(*q) for q in ((0, 0), (1, 0), (1, 1), (0, 1))]
    for i, bc in enumerate(("axis", "outlet", "wall", "inlet")):
        geo.Append(["line", p[i], p[(i + 1) % 4]], bc=bc)
    return Mesh(geo.GenerateMesh(maxh=1 / n))


def manufactured(nu):
    """psi = r^2 (1 + r^2) sin(pi z): w = psi_r / r, u_r = -psi_z / r (divergence free in
    cylindrical coordinates), p = r^2 cos(pi z); f from the strong form (u_r/r^2 kept exact), gN
    the traction on the outlet z = 1 (the other sides Dirichlet, u_r = 0 on the axis)."""
    s, c = sin(pi * x), cos(pi * x)
    w = s * (2 + 4 * y * y)
    ur = -pi * c * y * (1 + y * y)
    p = y * y * c
    # derivatives by hand (CF.Diff would divide 0/0 on the axis in u_r / r)
    w_z, w_r = pi * c * (2 + 4 * y * y), 8 * y * s
    w_zz, w_rr = -pi * pi * s * (2 + 4 * y * y), 8 * s
    ur_z, ur_r = pi * pi * s * y * (1 + y * y), -pi * c * (1 + 3 * y * y)
    ur_zz = pi ** 3 * c * y * (1 + y * y)
    lap_ur = ur_zz - pi * c * 6 * y - pi * c * 2 * y           # ur_rr + ur_r/r - ur/r^2
    lap_w = w_zz + w_rr + 8 * s                                  # w_r / r = 8 s
    f = CF((w * w_z + ur * w_r - y * y * pi * s - nu * lap_w,
            w * ur_z + ur * ur_r + 2 * y * c - nu * lap_ur))
    gN = CF((-p + 2 * nu * w_z, nu * (w_r + ur_z)))               # sigma n on z = 1, n = (1, 0)
    return w, ur, p, f, gN


@pytest.mark.parametrize("k", [2, 3])
def test_manufactured_rates(k):
    nu = 0.1
    w, ur, p, f, gN = manufactured(nu)
    errs = []
    for n in (4, 8, 16):
        mesh = square(n)
        fes = ax.spaces(mesh, k)
        from ngsolve import GridFunction, Parameter, BND
        gfu = GridFunction(fes)
        gfu.components[0].Set(w, BND)
        gfu.components[1].Set(ur, BND)
        a = ax.form(fes, Parameter(nu), f, gN=gN)
        ax.newton(a, gfu, maxit=20)
        wh, urh, _ = gfu.components
        errs.append(sqrt(Integrate(((wh - w) ** 2 + (urh - ur) ** 2) * y, mesh, order=2 * k + 4)))
    rates = [log2(errs[i] / errs[i + 1]) for i in range(2)]
    assert rates[-1] > k + 1 - 0.3, (errs, rates)


def test_wall_follows_cosine_over_long_zone():
    """AddCurve is a polyline of 1000 segments; drawn over a refinement zone of length 38 (as in
    examples/deshpande_stenosis.py) its sag at the throat of Deshpande's M0 was 2.6e-4, which moved
    the pressure drop by 0.05 % at every hnear. The curve now spans only the stenosis. Observed
    deviation of the quadratic wall from the cosine at hnear 0.1: 6.1e-4 before, 2.9e-5 after."""
    import numpy as np
    from ngsolve import BND
    Ds, Ls = 0.75, 2.0
    r = ax.wall(Ds, Ls)
    mesh = ax.tube_mesh(Ds, Ls, h=0.5, hnear=0.1, zone=(-3.0, 35.0), order=2)
    err = 0.0
    for el in mesh.Elements(BND):
        if el.mat != "wall":
            continue
        tr = mesh.GetTrafo(el)
        for s in np.linspace(0, 1, 9):
            mip = tr(s)
            err = max(err, abs(y(mip) - r(x(mip))))
    assert err < 1e-4
