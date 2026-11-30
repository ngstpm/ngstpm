import sys
from pathlib import Path

import numpy as np
import pytest
from ngsolve import GridFunction
from ngsolve.meshes import MakeStructured2DMesh

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import elastodynamics_spectrum as es  # noqa: E402
from elasticity_tpm import EXAMPLES, domain  # noqa: E402

DISK, KIDNEY = "Example 2 (unfitted disk)", "Example 3 (kidney)"


def tpm(case, h, form, k, dt=0.01):
    phi = EXAMPLES[case]
    mesh, D, dirichlet, _ = domain(case, h, phi)
    return es.build(form, mesh, k, dt, phi, D, dirichlet)


@pytest.mark.parametrize("form", ["displacement", "velocity"])
@pytest.mark.parametrize("k", [1, 2])
def test_fitted_conservative(form, k):
    """Fitted mesh: the displacement generator is conservative (Re lambda = 0), the velocity form
    (impedance flux) dissipative; max Re lambda = 0 to roundoff in both."""
    r = es.build(form, MakeStructured2DMesh(quads=False, nx=3, ny=3), k, 0.05)
    lam = es.dense_spectrum(r)
    assert abs(lam.real.max()) < 1e-10 * np.abs(lam).max()


@pytest.mark.parametrize("form", ["displacement", "velocity"])
def test_cayley_is_the_step(form):
    """G_s (s = 2/dt) applied to the state reproduces three steps of the stepper of
    elastodynamics.py (Newmark after one step, so that its acceleration is consistent; CN)."""
    r = tpm(DISK, 0.4, form, 1, dt=0.02)
    C = es.Cayley(r)
    gf = GridFunction(r.fes)
    gf.vec[:] = 0
    v = gf.components[3].vec.FV().NumPy()
    v[:] = np.random.default_rng(1).standard_normal(len(v))
    if form == "velocity":
        u = gf.vec.FV().NumPy()
        u[C.ifree] = np.random.default_rng(2).standard_normal(len(C.ifree))
    r.U.data = gf.vec
    r.step()
    state = lambda: (np.concatenate((r.U.FV().NumPy()[C.ieta], r.V.FV().NumPy()[C.ieta])) if C.disp
                     else np.array(r.U.FV().NumPy()[C.ifree]))
    z = state()
    for _ in range(3):
        r.step()
        z = C.G @ z
        assert np.linalg.norm(z - state()) < 1e-9 * np.linalg.norm(z)


@pytest.mark.parametrize("case, h, form, k, dt", [(KIDNEY, 0.3, "displacement", 1, 0.1), (DISK, 0.4, "displacement", 2, 0.5),
                                                    (KIDNEY, 0.2, "velocity", 1, 0.01)])
def test_arpack_matches_dense(case, h, form, k, dt):
    """The ARPACK modes of largest |mu| are eigenvalues of the dense generator, with the largest
    Re lambda among them, and their full eigenvectors satisfy lambda^2 M x + K x = 0
    (lambda M x + K x = 0)."""
    r = tpm(case, h, form, k, dt=dt)
    lam_d = es.dense_spectrum(r)
    C = es.Cayley(r)
    mu, lam, Z = es.top_modes(C, nev=4, maxiter=2000)
    assert len(lam) >= 2
    assert max(np.min(np.abs(lam_d - lv)) for lv in lam) < 1e-8 * np.abs(lam_d).max()
    assert lam.real.max() == pytest.approx(lam_d.real.max(), rel=1e-8)
    K, M = es.matrices(r)
    for j in range(len(lam)):
        assert es.residual(K, M, C.full(Z[:, j], lam[j]), lam[j], C.disp, C.ifree) < 1e-8
