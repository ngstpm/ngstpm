"""extended_elements: the geometry of the extended boundary elements and the guard."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from ngsolve import CF, VOL, BitArray, ElementId, Integrate, Mesh, atan2, cos, dx, sqrt, unit_cube
from ngsolve.meshes import MakeStructured2DMesh

from ngstpm import ParametricCurve, boundary_facets, extended_elements, unfitted_domain
from ngstpm.paths import TransferPath, _Ray

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from poisson_tpm import background_mesh  # noqa: E402

R = 0.6                                 # square (-1.3, 1.3)^2 minus a hole of radius about R


def level_set(g, R):
    if g == "circle":
        return lambda X, Y: R - sqrt(X * X + Y * Y)
    return lambda X, Y: R * (1 + 0.12 * cos(5 * atan2(Y, X))) - sqrt(X * X + Y * Y)


def curve(g, R):
    """The same Gamma as a ParametricCurve, Omega_1 outside it (closest-point paths)."""
    a = 0.0 if g == "circle" else 0.12
    r, r1, r2 = (lambda t: R * (1 + a * np.cos(5 * t)), lambda t: -5 * a * R * np.sin(5 * t),
                 lambda t: -25 * a * R * np.cos(5 * t))
    c, s = np.cos, np.sin
    return -ParametricCurve(lambda t: (r(t) * c(t), r(t) * s(t)),
                            dgamma=lambda t: (r1(t) * c(t) - r(t) * s(t), r1(t) * s(t) + r(t) * c(t)),
                            d2gamma=lambda t: (r2(t) * c(t) - 2 * r1(t) * s(t) - r(t) * c(t),
                                               r2(t) * s(t) + 2 * r1(t) * c(t) - r(t) * s(t)))


def paths(mesh, inner, g, kind, R=R):
    """A TransferPath with only what extended_elements reads (no fitted fields)."""
    geo = curve(g, R) if kind == "closest" else level_set(g, R)
    return TransferPath(mesh, inner, boundary_facets(mesh, inner)[0], geo, kind, None, None, None, None)


@pytest.fixture(scope="module")
def mesh():
    return background_mesh(0.05)


@pytest.mark.parametrize("kind", ["closest", "quasi-normal"])
def test_1_gap_area_plus_D_h_is_the_area_of_the_domain(mesh, kind):
    """Circle, h = 0.05, k = 2 (m = 5, one piece): signed gap areas + |D_h| = 2.6^2 - pi R^2."""
    inner = unfitted_domain(mesh, level_set("circle", R))[0]
    X = extended_elements(paths(mesh, inner, "circle", kind), order=2)
    gap = sum(X.gap_quad(i)[1].sum() for i in range(len(X.facet_nr)))
    area = Integrate(CF(1) * dx(definedonelements=inner), mesh)
    assert abs(area + gap - (2.6 ** 2 - math.pi * R ** 2)) < 1e-10
    assert X.check().verdict == "PASS"


@pytest.mark.parametrize("g", ["circle", "flower"])
@pytest.mark.parametrize("kind", ["closest", "quasi-normal"])
@pytest.mark.parametrize("pieces", [1, 2])
def test_2_the_path_from_a_vertex_is_shared_by_its_two_facets(mesh, g, kind, pieces):
    inner = unfitted_domain(mesh, level_set(g, R))[0]
    X = extended_elements(paths(mesh, inner, g, kind), order=2, pieces=pieces)
    assert (X.vertices["nfacet"] == 2).all()
    worst = 0.0
    for v in X.vertices:
        ends = []
        for i in v["facets"]:
            xi = float(X.ends[i, 1] == v["vertex"])
            ends.append(X.X(i, np.array([xi]))[0])
        worst = max(worst, *(np.abs(e - v["point"] - v["d"]).max() for e in ends))
    assert worst < 1e-12
    assert len(X.sides) and (X.sides["a"] != X.sides["b"]).all()
    # the side normal from a to b is the outward normal of a's side, opposite to b's
    for j in range(len(X.sides)):
        P, w, nS, ln = X.side_quad(j)
        S = X.sides[j]
        assert abs(nS @ S["d"]) < 1e-12 * ln and abs(w.sum() - ln) < 1e-14
        assert nS @ (centroid(mesh, S["b"]) - centroid(mesh, S["a"])) > 0


def centroid(mesh, K):
    return np.array([mesh.vertices[v.nr].point for v in mesh[ElementId(VOL, int(K))].vertices]).mean(0)


@pytest.mark.parametrize("g", ["circle", "flower"])
@pytest.mark.parametrize("kind", ["closest", "quasi-normal"])
def test_2b_the_boundary_of_every_extended_element_is_closed(mesh, g, kind):
    """sum of n dl over the boundary of each extended element vanishes: the facets of K
    not on Gamma_h (K's outward normal), Gamma_F of its facets and its sides (+1 where
    K is a, -1 where it is b)."""
    inner = unfitted_domain(mesh, level_set(g, R))[0]
    X = extended_elements(paths(mesh, inner, g, kind), order=2)
    total = {int(K): np.zeros(2) for K in X.owner}
    for K in total:
        c = centroid(mesh, K)
        for f in mesh[ElementId(VOL, K)].facets:
            if not X.facets[f.nr]:
                A, B = (np.array(mesh.vertices[v.nr].point) for v in mesh[f].vertices)
                n = np.array([B[1] - A[1], A[0] - B[0]])
                total[K] += n if n @ ((A + B) / 2 - c) > 0 else -n
    for i in range(len(X.facet_nr)):
        total[int(X.owner[i])] += X.gamma_quad(i)[1].sum(0)
    for j in range(len(X.sides)):
        _, _, nS, ln = X.side_quad(j)
        total[int(X.sides[j]["a"])] += nS * ln
        total[int(X.sides[j]["b"])] -= nS * ln
    worst = max(np.abs(t).max() for t in total.values())
    print(f"closure {g} {kind}: {worst:.2e}")
    assert worst < 1e-13


@pytest.mark.parametrize("m", [1, 2])
def test_2c_low_geometry_order_on_a_level_set(m):
    """geometry_order <= 2, one piece: each facet's ray group still spans the facet
    (a group of one point or none had h = 0 and Newton did not converge); the path
    from a vertex is still shared by its two facets."""
    mesh = background_mesh(0.1)
    inner = unfitted_domain(mesh, level_set("circle", R))[0]
    X = extended_elements(paths(mesh, inner, "circle", "quasi-normal"), order=1, geometry_order=m)
    worst = 0.0
    for v in X.vertices:
        for i in v["facets"]:
            xi = float(X.ends[i, 1] == v["vertex"])
            worst = max(worst, np.abs(X.X(i, np.array([xi]))[0] - v["point"] - v["d"]).max())
    print(f"geometry_order {m}: shared-vertex mismatch {worst:.2e}")
    assert worst < 1e-12


def test_3_sides_skip_vertices_with_one_owner():
    """A carved element with two facets on Gamma_h has no side at its common vertex."""
    mesh = background_mesh(0.1)                                     # flower, R = 0.6: one such element
    inner = unfitted_domain(mesh, level_set("flower", 0.6))[0]
    X = extended_elements(paths(mesh, inner, "flower", "closest", 0.6), order=1)
    r = X.check()
    assert len(r.two_facet_elements) == 1 and r.verdict != "FAIL"
    same = X.vertices["owners"][:, 0] == X.vertices["owners"][:, 1]
    assert same.sum() == 1 and len(X.sides) == len(X.vertices) - 1
    assert set(X.sides["vertex"]) == set(X.vertices["vertex"][~same])


def test_4_wrong_kind_and_3d_raise(mesh):
    inner = unfitted_domain(mesh, level_set("circle", R))[0]
    p = paths(mesh, inner, "circle", "quasi-normal")
    p.kind = "vertical"
    with pytest.raises(ValueError, match="kind"):
        extended_elements(p, order=1)
    m3 = Mesh(unit_cube.GenerateMesh(maxh=0.5))
    D = BitArray(m3.ne)
    D.Set()
    with pytest.raises(NotImplementedError, match="2D"):
        extended_elements(TransferPath(m3, D, BitArray(m3.nfacet), None, "closest", None, None, None, None), order=1)


def test_4b_non_triangular_elements_raise():
    qm = MakeStructured2DMesh(quads=True, nx=10, ny=10, mapping=lambda x, y: (2.6 * x - 1.3, 2.6 * y - 1.3))
    inner = unfitted_domain(qm, level_set("circle", R))[0]
    with pytest.raises(ValueError, match="triangles only"):
        extended_elements(paths(qm, inner, "circle", "quasi-normal"), order=1)


def test_5_a_fold_is_a_warning():
    """A folded gap region is a WARN (fold listed first, diagnostics kept); require_valid() passes."""
    mesh = background_mesh(0.2)
    inner = deep(mesh, unfitted_domain(mesh, level_set("flower", 0.6))[0], 2)      # s2|deep2|flower|1|0.2|0.600
    X = extended_elements(paths(mesh, inner, "flower", "closest", 0.6), order=1, pieces=2)
    r = X.check()
    assert r.verdict == "WARN" and not r.fail and r.folded and r.jmin <= 0 and 0 < r.fold_frac < 1
    assert r.warn[0].startswith("fold")
    X.require_valid()


# ------------------------------------------- guard: the prototype's verdicts ----
# Element sets built as in HDG/reports/assets/tpm-neumann-robust/ext_guard_b.py.

def facet_r(mesh, phi, inner, npts=11):
    """{facet: (owner, r)}: r = longest quasi-normal path from the facet / height of the owner."""
    gam = boundary_facets(mesh, inner)[0]
    ray = _Ray(mesh, phi, 1e-12, 50)
    V = np.array([v.point for v in mesh.vertices])
    t = np.linspace(0, 1, npts)
    out = {}
    for fa in mesh.facets:
        if gam[fa.nr]:
            K = [e for e in fa.elements if inner[e.nr]][0]
            PK = V[[v.nr for v in mesh[K].vertices]]
            area = 0.5 * abs(np.linalg.det(np.array([PK[1] - PK[0], PK[2] - PK[0]])))
            A, B = (V[v.nr] for v in fa.vertices)
            Xs = np.outer(1 - t, A) + np.outer(t, B)
            P, _ = ray.closest(Xs)
            out[fa.nr] = (K.nr, np.linalg.norm(P - Xs, axis=1).max() / (2 * area / np.linalg.norm(B - A)))
    return out


def carve(mesh, phi, inner, passes):
    """Remove the owners of facets with r > 1, `passes` times (leaves notches in Gamma_h)."""
    inner = BitArray(inner)
    for i in range(passes + 1):
        bad = {K for K, r in facet_r(mesh, phi, inner).values() if r > 1.0}
        if not bad or i == passes:
            return inner
        for K in bad:
            inner[K] = False


def deep(mesh, inner, layers):
    """Remove all owners of facets of Gamma_h, `layers` times."""
    inner = BitArray(inner)
    for _ in range(layers):
        gam = boundary_facets(mesh, inner)[0]
        for fa in mesh.facets:
            if gam[fa.nr]:
                for e in fa.elements:
                    inner[e.nr] = False
    return inner


def element_set(mesh, phi, name):
    inner = unfitted_domain(mesh, phi)[0]
    if name.startswith("prune"):
        return unfitted_domain(mesh, phi, max_normal_deviation=int(name[5:]))[0]
    if name.startswith("carve1x"):
        return carve(mesh, phi, inner, int(name[7:]))
    if name.startswith("deep"):
        return deep(mesh, inner, 2 if name == "deep2" else 1)
    return inner


def parse(key):
    s = key.split("|")
    if s[0] == "s2":                    # s2|deep|flower|k|h|R
        return s[2], int(s[3]), float(s[4]), float(s[5]), s[1]
    return s[1], int(s[2]), float(s[3]), float(s[4]), s[5] if s[0] == "s1" else "plain"


def test_6_guard_verdicts_match_the_prototype():
    """118 meshes of the prototype's guard study (every verdict, notched meshes
    carve1x*): the same verdict, and no mesh with a gap Jacobian <= 0 passes.
    Closest-point paths and two pieces per facet, as in the prototype. The
    prototype's FAILs all have folds (nfold > 0); a fold is now a WARN, so a stored
    FAIL is expected as WARN, or as FAIL for a topology reason only (notched
    meshes), with the same folded facets."""
    data = json.loads((Path(__file__).parent / "data" / "ext_guard_sample.json").read_text())["meshes"]
    meshes, wrong, seen = {}, [], set()
    for key in sorted(data, key=lambda k: -parse(k)[2]):
        g, k, h, R_, name = parse(key)
        if h not in meshes:
            meshes.clear()
            meshes[h] = background_mesh(h)
        mesh = meshes[h]
        inner = element_set(mesh, level_set(g, R_), name)
        r = extended_elements(paths(mesh, inner, g, "closest", R_), order=k, pieces=2).check()
        ref = data[key]
        seen.add(ref["verdict"])
        assert ref["verdict"] != "FAIL" or ref["nfold"] > 0
        expected = {"WARN", "FAIL"} if ref["verdict"] == "FAIL" else {ref["verdict"]}
        assert r.nfacet == ref["nF"], f"{key}: the element set differs from the prototype's"
        if (r.verdict not in expected or len(r.folded) != ref["nfold"]
                or any(f.startswith("fold") for f in r.fail) or (r.folded and not r.warn[0].startswith("fold"))):
            wrong.append((key, r.verdict, expected, len(r.folded), ref["nfold"], r.fail))
    assert seen == {"PASS", "WARN", "FAIL"}
    assert not wrong, wrong
