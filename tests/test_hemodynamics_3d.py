import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import hemodynamics_3d as h3  # noqa: E402

# ngsolve-tpm fsi3d/meddahi_ex3.py build(k = 1, h = 0.5, h_solid = 0.25, solid_outside 2.0,
# symmetric, dt = 1e-4) with L = 1 (ngsolve-tpm at ad3e13d, NGSolve 6.2.2606, macOS arm64): the
# l2 norms of the samples of meddahi_ex3.sample (201 points) after steps 1, 2, 3: pressure, |u_F|
# on the axis, u_y and von Mises on (x, 0.55, 0); and the largest u_y of the transferred solid
# displacement at the points xbar with |theta| < 0.08 (sample_sigma; the points differ here).
REFERENCE = {1: (901.8366318097161, 0.1495193003553091, 9.58392171100694e-06, 203.1187664689932,
                 3.2129282615356104e-06),
             2: (3622.324488833193, 0.8681375275335831, 7.655134368988324e-05, 1164.5103989949891,
                 2.0989970364177684e-05),
             3: (8071.658659065749, 2.668963074179247, 0.00031125524801901627, 3644.310224535911,
                 7.959871429084408e-05)}
# ngsolve-tpm pairs in the parameter plane (x, theta/2 pi), xbar the image of the parameter point;
# here pair() with radial paths. Measured relative differences (k = 1, steps 1-3): pressure and
# |u_F| <= 9.4e-5, u_y and von Mises <= 1.2e-3, largest transferred u_y <= 2.6e-3 (k = 2: <= 2e-5,
# <= 8.4e-3); rules of order 2k + 8 instead of 2k + 2 (I.points) change the samples by <= 3e-5, so
# the differences come from the paths and pieces, not the quadrature.
REL = (2e-4, 2e-4, 3e-3, 3e-3, 5e-3)
# The same samples from this example at 44f1716, before it used the HDG of elasticity.py (its own
# enrichment basis and forms, same spaces): measured relative differences <= 4e-13 (k = 2: 4e-11).
OWN = {1: (901.8584176538367, 0.14950890615341908, 9.595295201394056e-06, 203.3371894517291,
           3.2151656072166837e-06),
       2: (3622.422705129026, 0.868071194942753, 7.66427763308097e-05, 1165.5891295707065,
           2.1045529880728927e-05),
       3: (8071.978101354299, 2.6687131700870244, 0.0003116229660000996, 3647.363838658012,
           7.969467591838203e-05)}


@pytest.fixture(scope="module")
def run():
    mF, mS = h3.tube_meshes(0.5, 0.25, length=1.0)
    return h3.TubeFSI(mF, mS, 1, 1e-4, kinematic="solid")     # the ngsolve-tpm reference uses these rows


def test_meshes_and_pairing(run):
    """The coarse pair: as in ngsolve-tpm (296 + 880 tets), boundary names, the fluid's interface
    vertices on Sigma, the solid's outside it, and every fluid face covered by the pieces of pair()
    (up to its slivers below MERGE_TOL h^2: measured 3.0e-11)."""
    mF, mS = run.fluid.mesh, run.solid.mesh
    assert (mF.ne, mS.ne) == (296, 880)
    assert set(mF.GetBoundaries()) == {"inlet", "outlet", "interface"}
    assert set(mS.GetBoundaries()) == {"inlet", "outlet", "interface", "wall"}
    rF = np.hypot(*np.concatenate([V for _, V in run.fluid.faces])[:, 1:].T)
    rS = np.hypot(*np.concatenate([V for _, V in run.solid.faces])[:, 1:].T)
    assert np.allclose(rF, h3.R, atol=1e-12)
    assert np.allclose(rS, h3.solid_inner_radius(0.25), atol=1e-12)
    assert np.allclose(run.coverage, 1, rtol=0, atol=1e-10)
    assert run.ndof == 50424


def test_against_ngsolve_tpm(run):
    """Three steps from rest reproduce the ngsolve-tpm samples (up to the pairing, see REL) and
    those of the example's own solver at 44f1716 (OWN)."""
    for n in (1, 2, 3):
        run.step()
        s = h3.sample(run, length=1.0)
        got = [np.linalg.norm(s[key]) for key in ("pressure", "speed", "uy", "von_mises")] + [s["uy_sigma"].max()]
        for g, r, rel in zip(got, REFERENCE[n], REL):
            assert g == pytest.approx(r, rel=rel)
        assert got == pytest.approx(OWN[n], rel=1e-8)
