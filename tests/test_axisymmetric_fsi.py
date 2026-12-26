"""Checks of examples/axisymmetric_fsi.py (one frozen step, alpha_S = 1000, h_S = 0.7 h_F).

Observed EOCs (r-weighted L2; fluid u, sigma, s, gamma, p, solid eta, sigma, s, gamma), h_F = 0.05 ->
0.025 (examples/axisymmetric_fsi.py --k 1 2 --h 0.2 0.1 0.05 0.025, 2026-12-15, peak 1.3 GB):
    fitted         k = 1: 1.96 1.95 1.94 1.94 1.94 | 1.96 1.99 1.98 1.99   (OCC wall; rerun 2026-12-15)
                   k = 2: 2.98 3.01 2.97 3.06 3.00 | 3.10 3.23 3.13 3.22
    interpolating  k = 1: 2.02 1.92 2.03 1.81 1.93 | 1.99 1.95 1.97 1.89
                   k = 2: 3.09 3.07 2.99 3.12 3.01 | 3.03 3.03 3.04 3.01
    no transfer    k = 1: 2.00 1.94 1.95 1.90 1.94 | 1.99 1.90 1.96 1.90 (errors x 1.2 - 1.5)
                   k = 2: 1.98 1.99 1.99 1.98 1.99 | 1.96 1.55 1.54 1.52
At h_F = 0.025, k = 2, the fluid sigma error is 2.66e-5 with the transfer, 5.46e-3 without."""
import sys
from math import log2
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import axisymmetric_fsi as af  # noqa: E402

HS = (0.2, 0.1)


def rates(family, k, transfer=True, hs=HS):
    E = [af.run(family, k, h, 0.7 * h, transfer=transfer)[0] for h in hs]
    return [log2(a / b) / log2(hs[0] / hs[1]) for a, b in zip(*E)], E


@pytest.mark.parametrize("family", ["fitted", "interpolating"])
@pytest.mark.parametrize("k", [1, 2])
def test_rates(family, k):
    """Observed at h_F = 0.2 -> 0.1: fitted k = 2: 2.89 - 3.32, interpolating k = 1: 2.13 - 2.66,
    k = 2: 3.02 - 3.83; fitted k = 1 at h_F = 0.1 -> 0.05 (1.90 - 2.28; 0.2 -> 0.1: solid gamma 1.68)."""
    r, E = rates(family, k, hs=(0.1, 0.05) if (family, k) == ("fitted", 1) else HS)
    assert min(r) > k + 1 - 0.25, (r, E)


def test_transfer_off_loses_an_order():
    """Interpolating, k = 2, the paths ignored in the rows: fluid rates 1.94 - 2.05, solid stresses
    1.51 - 1.65 (h_F = 0.2 -> 0.1), the fluid errors at h_F = 0.1 22 - 74 times those with the transfer."""
    k = 2
    r, E = rates("interpolating", k, transfer=False)
    _, Eon = rates("interpolating", k)
    assert max(r[:5]) < 2.25, (r, E)
    assert all(a > 10 * b for a, b in zip(E[1][:5], Eon[1][:5])), (E[1], Eon[1])
