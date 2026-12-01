import sys
from math import log
from pathlib import Path

import pytest
from ngsolve import CF, x, y
from ngsolve.meshes import MakeStructured2DMesh

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from monge_ampere import (GEOMETRIES, Replace, background_mesh, degenerate, errors, exponential,  # noqa: E402
                          fitted_disk, solve)

disk = GEOMETRIES["disk"]


def test_quadratic_solution_reproduced():
    """u = x^2 + xy + y^2 lies in the discrete space for k >= 2."""
    g = lambda X, Y: X * X + X * Y + Y * Y
    mesh = MakeStructured2DMesh(quads=False, nx=4, ny=4, mapping=lambda X, Y: (0.9 * X, 0.9 * Y))
    P = exponential()
    P.u, P.q, P.H = g(x, y), CF((-2 * x - y, -x - 2 * y)), CF((2, 1, 1, 2), dims=(2, 2))
    sol = solve(mesh, 2, CF(3.0), g, maxit=6)
    e = errors(mesh, 2, sol, P, u_star=False)
    assert max(e.values()) < 1e-9


# ngsolve-tpm (ngshdg.ma, examples/ma_convergence.py), u = exp(|x|^2/2), maxh = 0.2:
# (steps, |u-uh|, |q-qh|, |H-Hh|, |u-u*|). The fitted disk is the same discretization and
# agrees to rounding. On the unfitted disk ngshdg L2-projected the Newton iterates of the
# path length and direction onto P_{k+4}, ngstpm fits pointwise paths on Gamma_h: the targets
# differ by that projection error, and the errors by up to 3e-8 relative at maxh = 0.2
# (1e-10 at maxh = 0.05).
LEGACY = {
    ("tpm", 1): (7, 7.800803585254476e-03, 8.650329527656821e-03, 2.536948090359583e-01, 3.799036652100061e-03),
    ("tpm", 2): (5, 4.6592150878139484e-04, 7.413929677264776e-04, 1.7913592313100003e-02, 3.824997792739121e-04),
    ("fitted", 1): (8, 1.1450328861760296e-02, 9.966277927184209e-03, 3.723602644172584e-01, 6.162642203238908e-04),
    ("fitted", 2): (6, 4.7922081752309174e-04, 4.041666199813367e-04, 2.547468502569865e-02, 8.38091893522609e-06),
}
REL = {"tpm": 1e-7, "fitted": 1e-10}


@pytest.mark.parametrize("case,k", list(LEGACY))
def test_bellman_matches_legacy(case, k):
    P = exponential()
    mesh = background_mesh(0.2) if case == "tpm" else fitted_disk(0.2, k)
    sol = solve(mesh, k, P.f, P.g, disk if case == "tpm" else None, maxit=100)
    steps, *ref = LEGACY[(case, k)]
    assert sol.converged and len(sol.history) == steps
    e = errors(mesh, k, sol, P)
    assert [e[c] for c in ("|u-uh|", "|q-qh|", "|H-Hh|", "|u-u*|")] == pytest.approx(ref, rel=REL[case])


def test_fixedpoint_matches_legacy():
    """Nguyen-Peraire fixed point with their Hessian (13) (legacy --rhs fixedpoint
    --hessian trace, k = 2, maxh = 0.2, unfitted disk)."""
    P = exponential()
    mesh = background_mesh(0.2)
    sol = solve(mesh, 2, P.f, P.g, disk, rhs="fixedpoint", hessian="trace", maxit=100)
    assert sol.converged and len(sol.history) == 32
    e = errors(mesh, 2, sol, P, u_star=False)
    assert [e["|u-uh|"], e["|q-qh|"], e["|H-Hh|"]] == pytest.approx(
        [5.000254623189621e-04, 8.814553120867836e-04, 1.4603355010995257e-02], rel=1e-7)


def test_replace_safeguard_on_degenerate_problem():
    """Le-Wikstroem Ex. 6.1.2, eps = 0.1: the replacement safeguard converges
    and switches itself off (legacy: 7 steps, |u-uh| = 5.1076e-5)."""
    D = degenerate(0.1)
    mesh = background_mesh(0.1)
    sol = solve(mesh, 2, D.f, D.g, disk, safeguard=Replace())
    assert sol.converged and len(sol.history) == 7
    assert sol.history[0]["safeguard_area"] > 0.5 and sol.history[-1]["safeguard_area"] == 0.0
    assert errors(mesh, 2, sol, D, u_star=False)["|u-uh|"] == pytest.approx(5.1076279773515624e-05, rel=1e-7)


@pytest.mark.parametrize("k", [1, 2])
def test_bellman_tpm_rates(k):
    """O(h^{k+1}) for u_h and q_h on the unfitted disk (legacy EOC, maxh 0.1 -> 0.05:
    1.92, 1.97 for k = 1; 3.15, 3.10 for k = 2)."""
    P = exponential()
    e = []
    for h in (0.1, 0.05):
        mesh = background_mesh(h)
        sol = solve(mesh, k, P.f, P.g, disk, maxit=100)
        assert sol.converged
        e.append(errors(mesh, k, sol, P, u_star=False))
    for c in ("|u-uh|", "|q-qh|"):
        assert log(e[0][c] / e[1][c]) / log(2) > k + 0.8
