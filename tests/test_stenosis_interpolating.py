import sys
from pathlib import Path

import numpy as np
import pytest
from ngsolve import CF, InnerProduct, Integrate, dx, sqrt, y

pytest.importorskip("scipy")                  # examples/superlu.py (the Picard solves)

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import stenosis_interpolating as si  # noqa: E402
import stenosis_ns as sn  # noqa: E402

U = 10.0


@pytest.mark.parametrize("h", [0.2, 0.1])
def test_polyline_gap(h):
    """The wall vertices lie on Sigma (interpolating_mesh asserts it) and the chords stay
    within max |s''| h_c^2 / 8 = R h_c^2 of Sigma (O(h^2))."""
    R = 0.2
    mesh, W = si.interpolating_mesh(h, R)
    X = np.linspace(0, 6, 20001)
    gap = np.abs(sn.wall(R)[0](X) - np.interp(X, W[::-1, 0], W[::-1, 1])).max()
    hc = np.abs(np.diff(W[:, 0])).max()
    assert 0 < gap <= R * hc ** 2 * 1.01


# Observed (h = 0.25, k = 2, U = 10): wss, pressure, fluxes to 1e-10 or better, Picard 2 solves.
@pytest.mark.parametrize("variant", si.VARIANTS)
def test_poiseuille_exact(variant):
    """R = 0: Poiseuille flow u = U (1 - 4 y^2), p = 8 mu U (6 - x) is in the discrete spaces at
    k = 2 (the paths have length zero): reproduced by both variants, with the diagnostics of
    stenosis_ns.py."""
    ch = si.Channel(0.25, 2, 0.0, variant)
    sol, p_h, S, us, n, inc = sn.steady(ch, U)
    assert inc < sn.TOL
    d = sn.diagnostics(ch, sol, p_h)
    assert np.abs(d["wss"] - 4 * sn.MU * U).max() < 1e-9
    assert np.abs(d["pressure"] - 8 * sn.MU * U * (6 - d["xp"])).max() < 1e-9
    assert np.allclose(d["flux"], U / 3, atol=1e-9)
    e = CF((U * (1 - 4 * y * y), 0)) - sol[1]
    assert sqrt(Integrate(InnerProduct(e, e) * dx, ch.mesh)) < 1e-10


# Observed (R = 0.1, k = 2, h = 0.1, Stokes at the mean inflow): fluxes U/3 to 1e-5 for both
# variants; with the inflow profile set on the plain wall too, the throat flux fell by 6 %.
@pytest.mark.parametrize("variant", si.VARIANTS)
def test_flux_conserved(variant):
    """No slip on the polygon or at the path ends: the flux through x = 1, 3, 5 is the inflow
    flux U/3 (the plain wall carries zero data, not the inflow profile)."""
    ch = si.Channel(0.1, 2, 0.1, variant)
    ch.U.Set(sn.W0_MEAN)
    sol, p_h, _, _ = ch.solve(CF((0, 0)))
    fl = [sn.flux(ch, sol[1], x0) for x0 in sn.SECTIONS]
    assert np.allclose(fl, sn.W0_MEAN / 3, rtol=1e-4)


def test_march_reaches_poiseuille():
    """BDF2 at a constant inflow speed from rest (stenosis_ns.march) reaches the exact steady
    state on the straight channel (R = 0) through the transferred wall rows."""
    ch = si.Channel(0.25, 2, 0.0, "tpm")
    snaps, iters, norms, status = sn.march(ch, 10.0, 25, speed=lambda t: U)
    assert status == "completed"
    e = CF((U * (1 - 4 * y * y), 0)) - ch.gfu.components[3]
    assert sqrt(Integrate(InnerProduct(e, e) * dx, ch.mesh)) < 1e-8
