import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")                  # examples/superlu.py

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import stenosis_fsi_interpolating as fsi  # noqa: E402
import stenosis_ns as sn  # noqa: E402
from fsi_transient import t  # noqa: E402


def test_waveform_cf():
    """w0_cf is stenosis_ns.w0 in the time Parameter (ramp included)."""
    cf = fsi.w0_cf()
    mesh = fsi.two_domain_mesh(0.2, 0.1)[0]
    for s in (0.0, 0.01, 0.05, 0.317, 1.4):
        t.Set(s)
        assert cf(mesh(1.0, 0.1)) == pytest.approx(sn.w0(s), abs=1e-12)
    t.Set(0.0)                                # the shared Parameter back at rest


def test_two_domain_mesh():
    """The fluid and the wall share the polyline through points of Sigma (asserted inside);
    their areas are those of the polygon below and above it."""
    from ngsolve import CF, Integrate, dx
    mesh, DF, DS, W = fsi.two_domain_mesh(0.2, 0.2)
    P = W[::-1]
    below = np.trapezoid(P[:, 1], P[:, 0])
    assert Integrate(CF(1) * dx(definedonelements=DF), mesh) == pytest.approx(below, rel=1e-12)
    assert Integrate(CF(1) * dx(definedonelements=DS), mesh) == pytest.approx(6 * 0.6 - below, rel=1e-12)


# Observed (h = 0.2, k = 1, dt = 1e-3, 4 steps): ||U|| 3.84e2, 9.49e2 at steps 2, 4; axis flow
# at the inlet 0.0595, 0.125 against (2/3) w0 = 0.0688, 0.137.
def test_smoke_march():
    """Four steps of the Navier-Stokes FSI from rest on a coarse mesh: the state stays finite,
    the outer wall moves, and the axis flow (2/3) u_x near the inlet follows (2/3) w0(t)."""
    run, norms, snaps, status = fsi.march(0.2, 1, 1e-3, 4, 0.1, 2, log=lambda *a, **k: None)
    assert status == "completed" and np.all(np.isfinite(norms))
    for n, P in snaps.items():
        X, V = P["flow"]
        assert V[np.argmin(X)] == pytest.approx(2 / 3 * sn.w0(n * 1e-3), rel=0.2)
        assert np.abs(P["wall"][1]).max() > 0
