import sys
from pathlib import Path

import numpy as np
import pytest
from ngsolve import VOL

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import elastodynamics_geometry as eg  # noqa: E402
import elastodynamics_spectrum as es  # noqa: E402
from elasticity_tpm import EXAMPLES, background_mesh  # noqa: E402
from ngstpm import boundary_facets, unfitted_domain  # noqa: E402

CASES = {"disk": "Example 2 (unfitted disk)", "kidney": "Example 3 (kidney)"}


def snapped(case, h):
    phi = EXAMPLES[CASES[case]]
    mesh, n, refused = eg.snap_closest(background_mesh(h), phi)
    return mesh, phi, unfitted_domain(mesh, phi)[0], n, refused


@pytest.mark.parametrize("case", ["disk", "kidney"])
def test_snap_closest_puts_gamma_h_on_gamma(case):
    """Every vertex of Gamma_h lies on Gamma (up to the inward shift), no element of the
    background mesh is inverted, and the paths are short (R << 1)."""
    mesh, phi, D, n, refused = snapped(case, 0.15)
    assert n > 0 and refused == 0
    gamma = boundary_facets(mesh, D)[0]
    verts = {v for e in mesh.facets if gamma[e.nr] for v in e.vertices}
    assert max(abs(phi(*mesh[v].point)) for v in verts) < 1e-6
    P = np.array([mesh[v].point for v in mesh.vertices])
    area, ang = eg._quality(P, np.array([[v.nr for v in el.vertices] for el in mesh.Elements(VOL)]))
    assert (np.sign(area) == np.sign(area[0])).all()
    assert eg.offsets(mesh, phi, D)[:, 2].max() < 0.3


def test_snapped_kidney_velocity_no_growth():
    """Velocity form on the snapped kidney: max Re lambda = 0 to roundoff (dense spectrum)."""
    mesh, phi, D, _, _ = snapped("kidney", 0.15)
    lam = es.dense_spectrum(es.build("velocity", mesh, 1, 0.01, phi, D, ".*"))
    assert lam.real.max() < 1e-8 * np.abs(lam).max()


def test_snapped_kidney_displacement_growth_drops():
    """Displacement form, kidney h = 0.15: max Re lambda 1.76 unsnapped, 0.023 snapped. The
    residue is of the kind of the fitted Example 1 (gap O(h^2): 9e-4 at h = 0.2), not zero."""
    phi = EXAMPLES[CASES["kidney"]]
    mesh = background_mesh(0.15)
    before = es.dense_spectrum(es.build("displacement", mesh, 1, 0.01, phi, unfitted_domain(mesh, phi)[0], ".*"))
    mesh, phi, D, _, _ = snapped("kidney", 0.15)
    after = es.dense_spectrum(es.build("displacement", mesh, 1, 0.01, phi, D, ".*"))
    assert before.real.max() > 1.0
    assert after.real.max() < 1e-3 * np.abs(after).max()
