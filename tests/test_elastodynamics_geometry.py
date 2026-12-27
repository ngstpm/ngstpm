import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from ngsolve import VOL
from ngsolve.meshes import MakeStructured2DMesh

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import elastodynamics_geometry as eg  # noqa: E402
import ngstpm  # noqa: E402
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


def structured(h, L=1.3):
    from ngsolve.meshes import MakeStructured2DMesh
    N = round(2 * L / h)
    return MakeStructured2DMesh(quads=False, nx=N, ny=N, mapping=lambda x, y: (2 * L * x - L, 2 * L * y - L))


def test_snap_closest_takes_vertices_on_gamma():
    """Structured grid h = 0.1: 12 lattice points lie exactly on the unit circle (disk). They
    are shifted inside, so their elements stay in D_h and the paths stay short."""
    phi = EXAMPLES[CASES["disk"]]
    mesh, n, refused = eg.snap_closest(structured(0.1), phi)
    D = unfitted_domain(mesh, phi)[0]
    assert refused == 0 and eg.offsets(mesh, phi, D)[:, 2].max() < 0.1


@pytest.mark.parametrize("case", ["disk", "kidney"])
def test_smooth_repairs_snapped_structured_grid(case):
    """Structured grid h = 0.1: snap-to-closest leaves angles of 11 degrees in D_h; the smoothing
    (snapped vertices sliding along Gamma) brings them above 30 degrees, keeps D_h and keeps
    Gamma_h on Gamma."""
    phi = EXAMPLES[CASES[case]]
    mesh = structured(0.1)
    P0 = np.array([mesh[v].point for v in mesh.vertices])
    mesh, _, _ = eg.snap_closest(mesh, phi)
    D0 = unfitted_domain(mesh, phi)[0]
    mesh, m = eg.smooth(mesh, phi, P0)
    D = unfitted_domain(mesh, phi)[0]
    assert m > 0 and all(D[i] == D0[i] for i in range(mesh.ne))
    P = np.array([mesh[v].point for v in mesh.vertices])
    tris = np.array([[v.nr for v in el.vertices] for el in mesh.Elements(VOL)])
    area, ang = eg._quality(P, tris)
    inD = np.array([D[i] for i in range(mesh.ne)])
    assert (np.sign(area) == np.sign(area[0])).all() and ang[inD].min() > 30
    gamma = boundary_facets(mesh, D)[0]
    verts = {v for e in mesh.facets if gamma[e.nr] for v in e.vertices}
    assert max(abs(phi(*mesh[v].point)) for v in verts) < 1e-6


def test_inset_removes_the_bulge_mode():
    """Structured kidney h = 0.1, k = 3, velocity form: after snap-to-closest a face of Gamma_h
    on a concave part of Gamma lies outside Omega and carries a real eigenvalue (rate ~ 400);
    moving Gamma_h inside Omega removes it and keeps D_h, also when the smoothing follows."""
    mesh, phi, D = eg.snapped("kidney", eg.load_mesh("structured:0.1"), "closest:10")
    assert eg.probe("velocity", mesh, 3, phi, D)[0] > 100
    for variant in ("tclosest:10", "tsclosest:10"):
        mesh, phi, D2 = eg.snapped("kidney", eg.load_mesh("structured:0.1"), variant)
        assert all(D[i] == D2[i] for i in range(mesh.ne))
        assert eg.probe("velocity", mesh, 3, phi, D2)[0] < 1e-3


@pytest.mark.parametrize("h", [0.1, 0.05, 0.025])
@pytest.mark.parametrize("case", ["disk", "kidney"])
def test_inset_and_smooth_keep_d_h(case, h):
    """Structured grids, the steps of tsclosest one by one: inset leaves Gamma_h inside Omega with
    no inverted element, and neither snap -> inset nor inset -> smooth changes D_h."""
    phi = EXAMPLES[CASES[case]]
    mesh = eg.load_mesh(f"structured:{h}")
    P0 = mesh.ngmesh.Coordinates().copy()
    mesh, _, _ = eg.snap_closest(mesh, phi)
    D0 = unfitted_domain(mesh, phi)[0]
    mesh, bulge, _, inverted = eg.inset(mesh, phi)
    D1 = unfitted_domain(mesh, phi)[0]
    assert bulge <= 0 and inverted == 0
    assert all(D0[i] == D1[i] for i in range(mesh.ne))
    mesh, _ = eg.smooth(mesh, phi, P0)
    D2 = unfitted_domain(mesh, phi)[0]
    assert all(D1[i] == D2[i] for i in range(mesh.ne))


def dense_bulge(mesh, phi, n=2001):
    """Max phi on n equispaced points per face of Gamma_h (D_h = {phi < 0 at all vertices})."""
    P = mesh.ngmesh.Coordinates()[:, :2]
    tris = mesh.ngmesh.Elements2D().NumPy()["nodes"][:, :3].astype(int) - 1
    F = eg._gamma_h_faces(tris, (np.asarray(phi(P[:, 0], P[:, 1]))[tris] < 0).all(1))
    s = np.linspace(0, 1, n)[None, :, None]
    X = P[F[:, 0]][:, None] + s * (P[F[:, 1]] - P[F[:, 0]])[:, None]
    return float(np.max(phi(X[..., 0], X[..., 1])))


@pytest.mark.parametrize("h", [0.1, 0.05, 0.025])
@pytest.mark.parametrize("case", ["disk", "kidney"])
def test_snap_smooth_inset_acceptance(case, h):
    """Structured grids, tsclosest:10: no inverted element, min angle over D_h >= 30 degrees
    (where h kappa_max <= 0.75),
    Gamma_h inside Omega (max phi on its faces <= 0, also on 2001 points per face) and its vertices on Gamma up to the inward
    shift, except the inset ones and those of refused cut edges."""
    mesh, phi, D = eg.snapped(case, eg.load_mesh(f"structured:{h}"), "tsclosest:10")
    inverted, angle, bulge, on, _ = eg.check(mesh, phi, mesh.off_gamma)
    assert inverted == 0 and bulge <= 0 and on < 1e-7
    assert angle >= 30 or mesh.h_kappa > 0.75  # claimed only where h resolves the curvature
    assert dense_bulge(mesh, phi) <= 0  # 17 samples per face missed +2.8e-6 on kidney h = 0.1
    refused = eg.snap_closest(eg.load_mesh(f"structured:{h}"), phi)[2]
    assert len(mesh.refused_edges) <= refused  # those still refused after the retry
    P = mesh.ngmesh.Coordinates()
    tris = mesh.ngmesh.Elements2D().NumPy()["nodes"][:, :3].astype(int) - 1
    V = np.unique(eg._gamma_h_faces(tris, (np.asarray(phi(P[:, 0], P[:, 1]))[tris] < 0).all(1)))
    off = V[np.abs(phi(P[V, 0], P[V, 1])) > 1e-7]
    assert set(off.tolist()) <= set(mesh.off_gamma)


def test_coarse_kidney_warns_curvature_unresolved():
    """Structured kidney h = 0.12 (h kappa_max ~ 1): snapped() warns that the 30-degree bound is
    not guaranteed; h = 0.025 (h kappa_max ~ 0.3) does not."""
    with pytest.warns(UserWarning, match="30-degree bound"):
        mesh = eg.snapped("kidney", eg.load_mesh("structured:0.12"), "tsclosest:10")[0]
    assert mesh.h_kappa > 0.75
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*30-degree")
        mesh = eg.snapped("kidney", eg.load_mesh("structured:0.025"), "tsclosest:10")[0]
    assert mesh.h_kappa < 0.75


def test_mesh_snapping_any_phi():
    """mesh_snapping on a level set that is no example case and not a distance (an ellipse,
    h kappa_max ~ 0.3): D_h is the elements with phi < 0 at all vertices, and the acceptance
    numbers of the tsclosest test hold."""
    phi = lambda X, Y: (X / 0.9)**2 + (Y / 0.55)**2 - 1  # noqa: E731
    mesh, D = ngstpm.mesh_snapping(eg.load_mesh("structured:0.1"), phi)  # the public API
    P = mesh.ngmesh.Coordinates()
    tris = mesh.ngmesh.Elements2D().NumPy()["nodes"][:, :3].astype(int) - 1
    assert list(D) == (np.asarray(phi(P[:, 0], P[:, 1]))[tris] < 0).all(1).tolist()
    inverted, angle, bulge, on, _ = eg.check(mesh, phi, mesh.off_gamma)
    assert mesh.h_kappa < 0.75 and inverted == 0 and angle >= 30 and bulge <= 0 and on < 1e-7
    assert dense_bulge(mesh, phi) <= 0


@pytest.mark.parametrize("case, h", [("disk", "0.05"), ("disk", "0.025"), ("kidney", "0.025")])
def test_mesh_snapping_retries_refused_edges(case, h):
    """The cut edges snap_closest refuses on these structured grids (4, 8, 3) are snapped on the
    retry after smoothing: every vertex of Gamma_h on Gamma but the inset ones (|phi| there
    <= 1e-7 for the disk, no inset), and the acceptance numbers still hold."""
    phi = EXAMPLES[es.CASES[case]]
    mesh, D = ngstpm.mesh_snapping(eg.load_mesh(f"structured:{h}"), phi)
    assert mesh.refused_edges == []
    inverted, angle, bulge, on, every = eg.check(mesh, phi, mesh.off_gamma)
    assert inverted == 0 and angle >= 30 and bulge <= 0 and on < 1e-7
    if case == "disk":
        assert every < 1e-7


@pytest.mark.parametrize("side", [1, 2])
def test_mesh_snapping_curve_and_side(side, capfd):
    """A ParametricCurve gives the mesh of the level set of the same distance, on either side; the background mesh is
    left alone and nothing is printed."""
    background = eg.load_mesh("structured:0.2")
    P0 = background.ngmesh.Coordinates().copy()
    circle = ngstpm.ParametricCurve(lambda t: (0.7 * np.cos(t), 0.7 * np.sin(t)))
    level_set = lambda X, Y: (X * X + Y * Y)**0.5 - 0.7  # noqa: E731
    (m1, D1), (m2, D2) = (ngstpm.mesh_snapping(background, geo, side) for geo in (circle, level_set))
    assert (background.ngmesh.Coordinates() == P0).all() and capfd.readouterr().out == ""
    assert list(D1) == list(D2) and any(D1) and not all(D1)
    assert abs(m1.ngmesh.Coordinates() - m2.ngmesh.Coordinates()).max() < 1e-6
    inverted, angle, bulge, on, _ = ngstpm.snapping.check(m1, circle if side == 1 else -circle, m1.off_gamma)
    assert inverted == 0 and angle > 25 and bulge <= 0 and on < 1e-7


def test_mesh_snapping_arguments():
    mesh = eg.load_mesh("structured:0.5")
    points = np.array([(np.cos(t), np.sin(t)) for t in np.linspace(0, 6, 40)])
    with pytest.raises(ValueError, match="PointCloud"):
        ngstpm.mesh_snapping(mesh, ngstpm.PointCloud(points))
    with pytest.raises(ValueError, match="side"):
        ngstpm.mesh_snapping(mesh, lambda X, Y: X, 10.0)
    with pytest.raises(ValueError, match="triangles"):
        ngstpm.mesh_snapping(MakeStructured2DMesh(nx=4, ny=4), lambda X, Y: X - 0.4)


def test_inset_angle_guard_binds():
    """With a guard that binds (89 degrees on the snapped structured kidney h = 0.1), no element
    of D_h ends below min(89, its angle before the inset); D_h is unchanged and nothing inverts."""
    phi = EXAMPLES[es.CASES["kidney"]]
    mesh, _, _ = eg.snap_closest(eg.load_mesh("structured:0.1"), phi)
    P0, tris = eg._arrays(mesh)
    inD = (np.asarray(phi(P0[:, 0], P0[:, 1])) < 0)[tris].all(1)
    ang0 = eg._quality(P0, tris)[1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the bulge may survive such a guard
        mesh, _, moved, inverted = eg.inset(mesh, phi, min_angle=89.0)
    P = mesh.ngmesh.Coordinates()
    assert inverted == 0 and moved < 8  # unguarded, 8 vertices move here
    assert ((np.asarray(phi(P[:, 0], P[:, 1])) < 0)[tris].all(1) == inD).all()
    ang = eg._quality(P, tris)[1]
    assert (ang[inD] >= np.minimum(89.0, ang0[inD]) - 1e-9).all()


@pytest.mark.parametrize("case", ["disk", "kidney"])
def test_gap_stats(case):
    """Structured h = 0.05, tsclosest:10: the faces of Gamma_h are at most 2 h long (measured
    1.63 h disk, 1.54 h kidney); the disk vertices of Gamma_h are at the inward shift 1e-8 from
    Gamma, the kidney ones up to the inset depth, O(h^2) (measured 0.95 h^2)."""
    mesh, phi, _ = eg.snapped(case, eg.load_mesh("structured:0.05"), "tsclosest:10")
    h_gamma, D, ratio = ngstpm.snapping.gap_stats(mesh, phi)
    h = h_gamma / ratio
    assert 1 < ratio <= 2
    if case == "disk":
        assert abs(D - 1e-8) < 1e-10
    else:
        assert 1e-8 < D <= 1.5 * h**2


def test_gap_stats_empty_gamma_h():
    """No element in D_h (phi > 0 everywhere): a clear error, not a numpy one."""
    with pytest.raises(ValueError, match="Gamma_h is empty"):
        ngstpm.snapping.gap_stats(eg.load_mesh("structured:0.5"), lambda X, Y: X * X + Y * Y + 1)


def test_snap_closest_refused_edge_in_later_round():
    """min_angle = 45 on the structured unit circle refuses a cut edge and needs a further round;
    the refused edge (90, 117) used to raise KeyError there."""
    mesh, n, refused = eg.snap_closest(eg.load_mesh("structured:0.1"), lambda X, Y: X * X + Y * Y - 1,
                                       min_angle=45)
    assert n > 0 and refused == len(mesh.refused_edges) > 0
