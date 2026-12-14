"""transfer_paths(..., representation="trace"): the paths as continuous piecewise
polynomials on Gamma_h (2D prototype; the default "fit" is unchanged)."""

import sys
from pathlib import Path

import numpy as np
import pytest
from ngsolve import CF, VOL, ElementId, Integrate, atan2, cos, sqrt

from ngstpm import ParametricCurve, boundary_ds, extended_elements, unfitted_domain
from ngstpm.extended import _lobatto01
from ngstpm.paths import transfer_paths

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from poisson_tpm import background_mesh  # noqa: E402

R = 0.6                                 # a hole r < R (1 + a cos 5 theta) in (-1.3, 1.3)^2: circle, flower


def hole(kind, a, mesh):
    if kind == "closest":
        geo = ParametricCurve(lambda t: (R * (1 + a * np.cos(5 * t)) * np.cos(t),
                                         R * (1 + a * np.cos(5 * t)) * np.sin(t)))
        return geo, unfitted_domain(mesh, geo, side=2)[0]
    phi = lambda X, Y: R * (1 + a * cos(5 * atan2(Y, X))) - sqrt(X * X + Y * Y)
    return phi, unfitted_domain(mesh, phi)[0]


def on(mesh, K, cf, X):
    """cf on the element K at the points X (n, 2)."""
    trafo = mesh.GetTrafo(ElementId(VOL, K))
    p0, *pi = (np.array(trafo(*xi).point)[:2] for xi in ([0, 0], [1, 0], [0, 1]))
    M = np.column_stack([q - p0 for q in pi])
    return np.array([cf(trafo(*np.linalg.solve(M, Xi - p0))) for Xi in X])


def gamma_h(p):
    """(owner, (va, vb)) of each facet of Gamma_h, in increasing facet number."""
    return [([e.nr for e in f.elements if p.elements[e.nr]][0], [v.nr for v in f.vertices])
            for f in p.mesh.facets if p.facets[f.nr]]


@pytest.mark.parametrize("kind", ["closest", "quasi-normal"])
@pytest.mark.parametrize("a", [0.0, 0.12])
def test_interpolation_property(kind, a):
    """The traces of d and sigma on each facet, seen from its owner, equal the
    pointwise paths at its Gauss-Lobatto nodes, and target = x + d is one point at
    each vertex of Gamma_h from both elements there (h = 0.1, m = 6)."""
    mesh = background_mesh(0.1)
    geo, D = hole(kind, a, mesh)
    p = transfer_paths(mesh, geo, D, kind=kind, order=6, representation="trace")
    X = extended_elements(p, order=3, geometry_order=6)         # its pointwise paths, the same nodes
    d, s = CF(tuple(p._trace[:2])), CF(tuple(p._trace[2:]))
    V = np.array([v.point for v in mesh.vertices])[:, :2]
    lob = _lobatto01(6)
    F = gamma_h(p)
    nodes = [np.outer(1 - lob, V[va]) + np.outer(lob, V[vb]) for _, (va, vb) in F]
    if kind == "closest":               # as transfer_paths: one call (Newton stops when all points converge)
        Xb, N = (np.asarray(c)[:, :2] for c in p.geo.closest(np.vstack(nodes)))
        ends = list(zip(np.split(Xb, len(F)), np.split(N, len(F))))
    else:                               # one call per facet
        ends = [X._ray.closest(P) for P in nodes]
    node, at = 0.0, {}
    for (K, (va, vb)), P, (Xb, N) in zip(F, nodes, ends):
        node = max(node, np.abs(on(mesh, K, d, P) - (Xb - P)).max(), np.abs(on(mesh, K, s, P) - N).max())
        for v in (va, vb):
            at.setdefault(v, []).append(on(mesh, K, p.target, V[[v]])[0])
    assert node < 1e-12
    assert max(np.abs(np.subtract(*t)).max() for t in at.values() if len(t) == 2) < 1e-13


@pytest.mark.parametrize("kind", ["closest", "quasi-normal"])
@pytest.mark.parametrize("a", [0.0, 0.12])
def test_region_integral_is_the_gap(kind, a):
    """With m = geometry_order, the area swept by the paths (RegionIntegral on
    Gamma_h, exact quadrature) is that of the gap regions of extended_elements.
    Measured (h = 0.1, m = 6): <= 1.1e-15 with bonus_intorder 16 (the default
    facet rule: up to 2e-6 on the flower, its quadrature error)."""
    mesh = background_mesh(0.1)
    geo, D = hole(kind, a, mesh)
    p = transfer_paths(mesh, geo, D, kind=kind, order=6, representation="trace")
    X = extended_elements(p, order=3, geometry_order=6)
    area = Integrate(CF(1).RegionIntegral(p) * boundary_ds(mesh, D, bonus_intorder=16), mesh)
    assert abs(area - Integrate(CF(1) * X.dgap, mesh)) < 1e-13


@pytest.mark.parametrize("kind", ["closest", "quasi-normal"])
def test_default_is_fit(kind):
    """The default representation is "fit", bitwise."""
    mesh = background_mesh(0.3)
    geo, D = hole(kind, 0.12, mesh)
    p, q = (transfer_paths(mesh, geo, D, kind=kind, **kw) for kw in ({}, {"representation": "fit"}))
    for K, (va, vb) in gamma_h(p):
        V = np.array([mesh.vertices[v].point for v in (va, vb)])
        P = np.outer((0.0, 0.3, 1.0), V[0]) + np.outer((1.0, 0.7, 0.0), V[1])
        for f in ("ell", "sigma", "target", "target_normal"):
            assert np.array_equal(on(mesh, K, getattr(p, f), P), on(mesh, K, getattr(q, f), P))
    assert not hasattr(p, "_trace")


def test_unsupported_raise():
    from poisson_tpm_3d import background_mesh as background_mesh_3d
    mesh = background_mesh(0.3)
    phi = lambda X, Y: sqrt(X * X + Y * Y) - 1
    D = unfitted_domain(mesh, phi)[0]
    for kind in ("vertical", "facet-normal"):
        with pytest.raises(NotImplementedError, match="trace"):
            transfer_paths(mesh, phi, D, kind=kind, representation="trace")
    with pytest.raises(ValueError, match="representation"):
        transfer_paths(mesh, phi, D, representation="nodal")
    mesh3 = background_mesh_3d(0.5)
    sphere = lambda X, Y, Z: sqrt(X * X + Y * Y + Z * Z) - 1
    with pytest.raises(NotImplementedError, match="2D"):
        transfer_paths(mesh3, sphere, unfitted_domain(mesh3, sphere)[0], representation="trace")
