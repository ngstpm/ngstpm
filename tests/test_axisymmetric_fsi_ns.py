"""Checks of the Navier-Stokes (Oseen-step) transient axisymmetric FSI on the stenosed geometry
(examples/axisymmetric_fsi_transient.py, gate 4a: k + 1 with dt = h^((k+2)/2)).

Observed: HDG/reports/axisym-fsi/step4_report.md."""
import sys
from math import log2
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import axisymmetric_fsi_transient as tr  # noqa: E402

SOLID_STRESS = (6, 7, 8)                            # S|s-sh|, S|t-th|, S|g-gh| in tr.COLUMNS


def rates(family, k, hs, T=None):
    E = []
    for h in hs:
        dt = h ** ((k + 2) / 2)
        N = 1 if T is None else int(np.ceil(T / dt - 1e-9))
        E.append(tr.run(family, k, h, dt if T is None else T, N, geometry="stenosis", convect=True)[0])
    return [log2(a / b) / log2(hs[0] / hs[1]) for a, b in zip(*E)], E


@pytest.mark.parametrize("family", ["fitted", "interpolating"])
def test_one_step(family):
    """One Oseen step (Euler, with the corrector) on the stenosis section z in (1.5, 3.5), k = 2,
    h_F = 0.2 -> 0.1 (min 2.69 fitted, S|t; 3.18 at 0.1 -> 0.05). k = 1 is covered by test_march
    (one step at 0.2 -> 0.1 is pre-asymptotic in the solid: 1.60 fitted, 1.74 interpolating; 2.08 at 0.1 -> 0.05)."""
    r, E = rates(family, 2, (0.2, 0.1))
    assert min(r) > 3 - 0.35, (r, E)


@pytest.mark.parametrize("family", ["fitted", "interpolating"])
def test_march(family):
    """k = 1, T = 0.05 (2 / 5 steps), h_F = 0.1 -> 0.05: fitted k + 1; interpolating k + 1 except the
    solid stresses and rotation (k + 1/2, documented in the module docstring)."""
    r, E = rates(family, 1, (0.1, 0.05), T=0.05)
    if family == "fitted":
        assert min(r) > 2 - 0.3, (r, E)
    else:
        assert min(v for i, v in enumerate(r) if i not in SOLID_STRESS) > 2 - 0.3, (r, E)
        assert min(r[i] for i in SOLID_STRESS) > 1.5 - 0.15, (r, E)


def test_stenosis_smoke():
    """Stenosis pulse, k = 2, h_F = 0.25, fitted, 5 steps of 1e-4: the axis pressure at the inlet is
    p_in(0.5 ms) = 3332.5, the wall shear stress is positive (forward flow, no recirculation yet), and
    the stabilisation S grows with the velocity."""
    o = tr.pulse("fitted", 2, 0.25, 0.18, T=5e-4, times=(5e-4,), case="stenosis", log=lambda s: None)
    assert abs(o["p_axis"][0][0] - 0.25 * 1.333e4) < 0.01 * 1.333e4, o["p_axis"][0][0]
    assert o["wss"][0].min() > 0 and np.all(np.isnan(o["rec"][0])), (o["wss"][0].min(), o["rec"][0])
    assert np.all(np.diff(o["S"]) > 0), o["S"]
