import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import hemodynamics_3d as h3  # noqa: E402

# ngsolve-tpm fsi3d/meddahi_ex3.py build(k = 1, h = 0.5, h_solid = 0.25, solid_outside 2.0,
# symmetric, dt = 1e-4) with L = 1 (ngsolve-tpm at ad3e13d, NGSolve 6.2.2606, macOS arm64): the
# l2 norms of the samples of meddahi_ex3.sample (201 points) after steps 1, 2, 3: pressure, |u_F|
# on the axis, u_y and von Mises on (x, 0.55, 0), and u_y of the transferred solid displacement
# at the points xbar with |theta| < 0.08 (sample_sigma).
REFERENCE = {1: (901.8366318097161, 0.1495193003553091, 9.58392171100694e-06, 203.1187664689932,
                 1.527042925357217e-05),
             2: (3622.324488833193, 0.8681375275335831, 7.655134368988324e-05, 1164.5103989949891,
                 9.811769120759574e-05),
             3: (8071.658659065749, 2.668963074179247, 0.00031125524801901627, 3644.310224535911,
                 0.00035693070811600386)}


@pytest.fixture(scope="module")
def run():
    mF, mS = h3.tube_meshes(0.5, 0.25, length=1.0)
    return h3.TubeFSI(mF, mS, 1, 1e-4)


def test_meshes_and_pairing(run):
    """The coarse pair: as in ngsolve-tpm (296 + 880 tets), boundary names, the fluid's interface
    vertices on Sigma, the solid's outside it, and every fluid face covered by the patches."""
    mF, mS = run.fluid.mesh, run.solid.mesh
    assert (mF.ne, mS.ne) == (296, 880)
    assert set(mF.GetBoundaries()) == {"inlet", "outlet", "interface"}
    assert set(mS.GetBoundaries()) == {"inlet", "outlet", "interface", "wall"}
    rF = np.hypot(*np.concatenate([V for _, V in run.F.faces])[:, 1:].T)
    rS = np.hypot(*np.concatenate([V for _, V in run.S.faces])[:, 1:].T)
    assert np.allclose(rF, h3.R, atol=1e-12)
    assert np.allclose(rS, h3.solid_inner_radius(0.25), atol=1e-12)
    assert np.allclose(run.coverage, 1, atol=1e-12)
    assert run.ndof == 50424


def test_against_ngsolve_tpm(run):
    """Three steps from rest reproduce the ngsolve-tpm samples to round-off."""
    for n in (1, 2, 3):
        run.step()
        s = h3.sample(run, length=1.0)
        got = [np.linalg.norm(s[key]) for key in ("pressure", "speed", "uy", "von_mises", "uy_sigma")]
        assert got == pytest.approx(REFERENCE[n], rel=1e-10)
