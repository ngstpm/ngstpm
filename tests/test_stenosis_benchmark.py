"""Smoke checks of examples/stenosis_benchmark.py: the paper's figure data parse (four interpolating
curves per panel in stenosis_profiles.tex, interpolated and background in
stenosis_background_profiles.tex), and a few steps of the interpolating stenosis give finite,
nonzero profiles with the flux and the Sigma displacement sampled where expected."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import stenosis_benchmark as sb  # noqa: E402

needs_paper = pytest.mark.skipif(not (sb.FIGURES / "stenosis_profiles.tex").exists(),
                                 reason="the applied paper's figure files are not present")


@needs_paper
def test_paper_curves():
    P = sb.paper_curves("stenosis_profiles.tex")
    B = sb.paper_curves("stenosis_background_profiles.tex")
    assert set(P) == {(n, ms) for n in sb.PANELS for ms in sb.SNAP_MS}
    assert all(len(c) == 4 for c in P.values()) and all(len(c) == 2 for c in B.values())
    # the interpolated R = 0.10 of the two files is the same run, thinned differently (to 1e-3 of
    # the frame, stenosis_profiles_tex.m): observed at most 1.7e-3, the floor of the metric
    a, b = sb.reference("profiles:0.1"), sb.reference("background:interp")
    assert max(sb.rel_difference(a[key], b[key]) for key in a) < 5e-3


def test_interp_steps():
    run = sb.setup("interp", 0.2, 1, 1e-4, 0.1)
    run.march(5, start="euler")
    P = sb.profiles(run)
    x, Q = P["flow"]
    xd, d = P["displacement"]
    assert np.all(np.isfinite(Q)) and np.abs(Q).max() > 0
    assert len(xd) % 2 == 0 and len(xd) >= 2 * round(6 / 0.2)    # k + 1 = 2 points per face of Gamma_h^S
    assert np.all(np.isfinite(d)) and np.count_nonzero(d) > 0.9 * len(d)
