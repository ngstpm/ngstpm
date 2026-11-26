import sys
from pathlib import Path

import numpy as np
import pytest
from ngsolve import CF, Integrate, InnerProduct, dx, sqrt, y

pytest.importorskip("scipy")                  # examples/superlu.py (the Picard solves)

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import stenosis_interpolating as si  # noqa: E402

MU = si.MU_F


def test_waveform():
    """w0: 100 x the paper's fit, ramped over 0.05 s; maximum 25.676 cm/s at t = 0.317."""
    assert si.w0(0.0) == 0.0
    assert si.w0(0.025) == pytest.approx(0.5 * si.w0(0.025, ramp=0))
    assert si.w0(0.0, ramp=0) == pytest.approx(100 * (185 - 55 - 52 - 28) / 2000)
    assert si.W_MAX == pytest.approx(25.676, abs=1e-3)


@pytest.mark.parametrize("h", [0.2, 0.1])
def test_polyline_gap(h):
    """The wall vertices lie on Sigma (channel_mesh asserts it) and the chords stay within
    O(h^2) of Sigma: max over the chords of |s - chord| <= max |s''| h_c^2 / 8."""
    R = 0.2
    mesh, W = si.channel_mesh(h, R)
    X = np.linspace(0, 6, 20001)
    gap = np.abs(si.wall_y(X, R) - np.interp(X, W[::-1, 0], W[::-1, 1])).max()
    hc = np.abs(np.diff(W[:, 0])).max()
    assert 0 < gap <= 8 * R * hc ** 2 / 8 * 1.01


@pytest.mark.parametrize("variant", si.VARIANTS)
def test_poiseuille(variant):
    """R = 0: the steady Navier-Stokes solution is Poiseuille flow, u = W (1 - 4 y^2),
    p = 8 mu W (6 - x) (convection vanishes; traction (sigma n)_x = 0 at x = 6), in the
    discrete spaces for k = 2: reproduced to round-off, with tau_w = 4 mu W on the wall,
    the pressure drop 8 mu W (5 - 1) between x = 1 and 5 and the flux W/3."""
    W = 2.0
    ch = si.Channel(0.25, 2, R=0.0, variant=variant)
    sol, p_h, S, us, n, inc = ch.steady(W)
    assert inc < si.TOL and n <= 3
    u = CF((W * (1 - 4 * y * y), 0))
    err = sqrt(Integrate(InnerProduct(sol[1] - u, sol[1] - u) * dx, ch.mesh))
    assert err < 1e-9
    X, T = ch.wall_shear(sol[0])
    assert np.abs(T - 4 * MU * W).max() < 1e-8
    o = si.outputs(ch, sol, p_h)
    assert o["dp"] == pytest.approx(8 * MU * W * 4, rel=1e-8)
    assert np.allclose(o["flux"], W / 3, rtol=1e-6)
    assert o["x_sep"] is None


def test_stenosis_steady_coarse():
    """R = 0.1, k = 1, h = 0.2, W = 1 (Stokes-like): Picard converges, the flux is W/3 to
    1% on every section, the wall shear peaks at the throat and stays positive; the
    transfer moves the peak by O(h^2) of the plain polygon only (observed 0.255 vs 0.163
    on this coarse mesh: the plain wall reads sigma on a polygon face)."""
    ch = si.Channel(0.2, 1, R=0.1)
    sol, p_h, S, us, n, inc = ch.steady(1.0)
    assert inc < si.TOL
    o = si.outputs(ch, sol, p_h)
    assert np.allclose(o["flux"], 1 / 3, rtol=1e-2)
    assert abs(o["x_tau_max"] - 3) < 0.1 and o["x_sep"] is None


@pytest.mark.parametrize("variant", si.VARIANTS)
def test_flux_conserved(variant):
    """R = 0.1, k = 1, h = 0.2, W = 1: the flux through x = 1, 3, 5 is W/3 to 5e-3 in both
    variants (the plain wall carries zero data, not the inflow profile)."""
    ch = si.Channel(0.2, 1, R=0.1, variant=variant)
    sol, p_h, S, us, n, inc = ch.steady(1.0)
    assert inc < si.TOL
    assert np.allclose(si.section_flux(ch, sol[1]), 1 / 3, rtol=5e-3)    # observed 0.3340-0.3342


def test_march_from_rest():
    """Three bdf2 steps of the pulsatile drive from rest on a coarse mesh: each Picard loop
    converges and the flux follows w0(t)/3."""
    ch = si.Channel(0.2, 1, R=0.1)
    Q = []
    sol, p_h, iters = ch.march(1e-3, 3, monitor=lambda n, t, sol, p_h: Q.append(
        (t, si.section_flux(ch, sol[1], xs=(1.0,))[0])))
    assert len(iters) == 3
    for t, q in Q:
        assert q == pytest.approx(si.w0(t) / 3, rel=2e-2)
