"""Checks of examples/axisymmetric_fsi_transient.py (gate 3a: k + 1 with dt = h^((k+2)/2)).

Observed: see the module docstring (tables in HDG/reports/axisym-fsi/step3_report.md)."""
import sys
from math import log2
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import axisymmetric_fsi_transient as tr  # noqa: E402

HS = (0.2, 0.1)


def rates(family, k, T=None, hs=HS):
    E = []
    for h in hs:
        dt = h ** ((k + 2) / 2)
        N = 1 if T is None else int(np.ceil(T / dt - 1e-9))
        E.append(tr.run(family, k, h, dt if T is None else T, N)[0])
    return [log2(a / b) / log2(hs[0] / hs[1]) for a, b in zip(*E)], E


@pytest.mark.parametrize("family", ["fitted", "interpolating"])
@pytest.mark.parametrize("k", [1, 2])
def test_one_step(family, k):
    r, E = rates(family, k)
    assert min(r) > k + 1 - 0.3, (r, E)


SOLID_STRESS = (6, 7, 8)                            # S|s-sh|, S|t-th|, S|g-gh| in tr.COLUMNS


@pytest.mark.parametrize("family", ["fitted", "interpolating"])
@pytest.mark.parametrize("k", [1, 2])
def test_march(family, k):
    """T = 0.1: 2 / 4 steps (k = 1), 3 / 10 steps (k = 2); fitted k = 1 at h_F = 0.1 -> 0.05 (4 / 9
    steps; 0.2 -> 0.1 is pre-asymptotic, as in tests/test_axisymmetric_fsi.py). Interpolating: the solid stresses and
    rotation lose half an order (k + 1/2; module docstring: the time integral of P_S P_F uhat_F
    - P_S u_F in etahat); the other fields k + 1."""
    r, E = rates(family, k, T=0.1, hs=(0.1, 0.05) if (family, k) == ("fitted", 1) else HS)
    if family == "fitted":
        assert min(r) > k + 1 - 0.3, (r, E)
    else:
        assert min(v for i, v in enumerate(r) if i not in SOLID_STRESS) > k + 1 - 0.3, (r, E)
        assert min(r[i] for i in SOLID_STRESS) > k + 0.5 - 0.15, (r, E)


def test_pulse_smoke():
    """Pressure pulse (Meddahi 2025, Example 3, axisymmetric), k = 2, h_F = 0.25, 10 steps of 1e-4:
    the axis pressure at the inlet equals p_in(1 ms) = 9997.5 and both families agree (eta_r at
    r = 0.55: 2.6 %; with k = 1 at this h they differ by 29 %)."""
    out = [tr.pulse(f, 2, 0.25, 0.18, T=1e-3, times=(1e-3,), log=lambda s: None) for f in ("fitted", "interpolating")]
    for o in out:
        assert abs(o["p_axis"][0][0] - 0.75 * 1.333e4) < 0.01 * 1.333e4, o["p_axis"][0][0]
    a, b = (o["eta_mid"][0] for o in out)
    assert np.abs(a - b).max() < 0.05 * np.abs(a).max(), (np.abs(a).max(), np.abs(a - b).max())
