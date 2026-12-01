"""The vectorised unfitted_domain (vertex values, D_h, Gamma_h indicator) agrees bitwise with
the scalar loops it replaced (ngstpm/geometry.py at d58845c) on meshes off the fast path."""
import numpy as np
import pytest
from netgen.geom2d import unit_square
from ngsolve import H1, VOL, BitArray, FacetFESpace, GridFunction, Mesh, x, y, z
from ngsolve.meshes import MakeStructured2DMesh, MakeStructured3DMesh

from ngstpm import unfitted_domain
from ngstpm.geometry import _vertex_values


# reference: the scalar loops of d58845c
def _old_vertex_values(mesh, phi):
    if hasattr(phi, "closest"):
        return phi.signed_distance(np.array([v.point for v in mesh.vertices]))
    p = phi(*(x, y, z)[:mesh.dim])
    return [p(mesh(*v.point)) for v in mesh.vertices]


def _old_facet_indicator(mesh, facets):
    F0 = FacetFESpace(mesh, order=0)
    ind = GridFunction(F0)
    for f in mesh.facets:
        for d in F0.GetDofNrs(f):
            ind.vec[d] = 1.0 if facets[f.nr] else 0.0
    return ind


def _old_unfitted_domain(mesh, phi, side=1):
    sign = 1 if side == 1 else -1
    vals = _old_vertex_values(mesh, phi)
    inner = BitArray(mesh.ne)
    inner.Clear()
    for el in mesh.Elements(VOL):
        inner[el.nr] = all(sign * vals[v.nr] < 0 for v in el.vertices)
    gamma = BitArray(mesh.nfacet)
    gamma.Clear()
    for f in mesh.facets:
        els = f.elements
        gamma[f.nr] = len(els) == 2 and inner[els[0].nr] != inner[els[1].nr]
    return inner, gamma, _old_facet_indicator(mesh, gamma)


def _sphere(x, y, z):
    return (x - .5)**2 + (y - .5)**2 + (z - .5)**2 - 0.25


def _disk(x, y):
    return (x - .5)**2 + (y - .5)**2 - 0.1


def _refined():
    mesh = Mesh(unit_square.GenerateMesh(maxh=0.2))
    for _ in range(3):
        mesh.Refine()
    return mesh


def _gf_phi(mesh):
    g = GridFunction(H1(mesh, order=1))
    g.Set(_disk(x, y))
    return lambda x, y: g


CASES = {
    "tet-sphere": (lambda: MakeStructured3DMesh(hexes=False, nx=6, ny=6, nz=6), lambda m: _sphere),
    "quad-disk": (lambda: MakeStructured2DMesh(quads=True, nx=9, ny=9), lambda m: _disk),
    "refined-tri-disk": (_refined, lambda m: _disk),
    "refined-tri-gridfunction": (_refined, _gf_phi),
}


@pytest.mark.parametrize("side", [1, 2])
@pytest.mark.parametrize("case", list(CASES))
def test_unfitted_domain_matches_scalar_loop(case, side):
    make_mesh, make_phi = CASES[case]
    mesh = make_mesh()
    phi = make_phi(mesh)
    assert np.array_equal(np.asarray(_vertex_values(mesh, phi), dtype=float),
                          np.asarray(_old_vertex_values(mesh, phi), dtype=float))
    inner, gamma, ind = unfitted_domain(mesh, phi, side=side)
    inner0, gamma0, ind0 = _old_unfitted_domain(mesh, phi, side=side)
    assert list(inner) == list(inner0) and list(gamma) == list(gamma0)
    assert np.array_equal(ind.vec.FV().NumPy(), ind0.vec.FV().NumPy())


def test_sphere_vertex_on_gamma():
    """MakeStructured3DMesh(nx=6) has vertices exactly on the sphere; the one-call evaluation
    flipped their sign (sum(inner) 273 instead of 267 on side 2)."""
    mesh = MakeStructured3DMesh(hexes=False, nx=6, ny=6, nz=6)
    assert sum(unfitted_domain(mesh, _sphere, side=2)[0]) == sum(_old_unfitted_domain(mesh, _sphere, side=2)[0]) == 267
