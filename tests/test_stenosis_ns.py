import sys
from pathlib import Path

import numpy as np
import pytest
from ngsolve import CF, InnerProduct, Integrate, dx, sqrt, y

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import stenosis_ns as sn  # noqa: E402

U = 10.0
POISEUILLE = CF((U * (1 - 4 * y * y), 0))


def test_waveform():
    """Tu's fit (experiments.tex:214) in cm/s: max 25.676 at phase 0.317, mean 9.25, w0(0) = 25 cm/s
    before the ramp (MATLAB tu_pulse_fourier3: 0.025 m/s), zero at t = 0 with it."""
    assert sn.W0_MAX == pytest.approx(25.6764, abs=1e-4)
    assert sn.W0_MEAN == pytest.approx(9.25, abs=1e-12)
    assert sn.waveform(0.0) == pytest.approx(2.5)
    assert sn.w0(0.0) == 0.0
    assert sn.w0(0.025) == pytest.approx(0.5 * sn.waveform(0.025))
    assert sn.w0(1.317) == pytest.approx(sn.waveform(0.317))


# Observed (h = 0.1, k = 2, U = 10): wall shear, pressure on y = 0 and u_h exact to 2e-13 (fitted)
# and 3e-11 (carved: Gamma_h one row below y = 0.5, vertical paths, P_k transfer), Picard 2 solves.
@pytest.mark.parametrize("family", ["fitted", "carved"])
def test_poiseuille_exact(family):
    """R = 0: Poiseuille flow u = U (1 - 4 y^2), p = 8 mu U (6 - x) (zero at the outlet by
    (sigma n)_x = 0) solves the Navier-Stokes problem and is in the discrete spaces at k = 2."""
    ch = sn.Channel(family, 0.1, 2, 0.0)
    sol, p_h, S, us, n, inc = sn.steady(ch, U)
    assert inc < sn.TOL
    d = sn.diagnostics(ch, sol, p_h)
    assert np.abs(d["wss"] - 4 * sn.MU * U).max() < 1e-9
    assert np.abs(d["pressure"] - 8 * sn.MU * U * (6 - d["xp"])).max() < 1e-9
    assert np.allclose(d["flux"], U / 3, atol=1e-9)
    e = POISEUILLE - sol[1]
    assert sqrt(Integrate(InnerProduct(e, e) * dx(definedonelements=ch.D), ch.mesh)) < 1e-10


# Observed (h = 0.1, k = 2, R = 0.1, Stokes): fluxes 3.08333 at x = 1, 3, 5 to 3e-6 (fitted);
# with the inflow profile set on every Dirichlet face (the wall too) the throat flux was 2.91.
def test_fitted_flux():
    """No slip on the curved wall: the flux through x = 1, 3, 5 is the inflow flux U/3."""
    ch = sn.Channel("fitted", 0.1, 2, 0.1)
    ch.U.Set(sn.W0_MEAN)
    sol, p_h, _, _ = ch.solve(CF((0, 0)))
    fl = [sn.flux(ch, sol[1], x0) for x0 in sn.SECTIONS]
    assert np.allclose(fl, sn.W0_MEAN / 3, rtol=1e-4)


# Observed (R = 0, h = 0.2, k = 2, dt = 10, 25 steps): |u_h - u| 1e-12 at the last step.
def test_march_reaches_poiseuille():
    """BDF2 at a constant inflow speed from rest: the steady state is the steady solution (here
    exact), reached in a few steps of dt = 10 (L-stable damping of the viscous modes)."""
    ch = sn.Channel("carved", 0.2, 2, 0.0)
    snaps, iters, norms, status = sn.march(ch, 10.0, 25, speed=lambda t: U)
    assert status == "completed"
    e = POISEUILLE - ch.gfu.components[3]
    assert sqrt(Integrate(InnerProduct(e, e) * dx(definedonelements=ch.D), ch.mesh)) < 1e-8
