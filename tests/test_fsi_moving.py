"""examples/fsi_moving.py: exact solution, the linearised law, and an elastic body released in a fluid."""

import sys
from math import log as ln, pi
from pathlib import Path

import numpy as np
import pytest
from ngsolve import CF, Det, Id, InnerProduct, Integrate, Trace, dx, log, sqrt

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import fsi_moving as example  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore:universal meshes")
MU = 100.0


def run(orders, h, steps, T, law=example.neo_hooke(MU, 2 * MU)):
    data = example.manufactured(law, 1.0)
    exact, curve = data.pop("exact"), data.pop("curve")
    S = example.MovingFSI(mu=MU, dt=T / steps, maxh=h, orders=orders, tau_F=3.0, **data)
    for _ in range(steps):
        S.step()
    return S, example.errors(S, exact, curve)


def test_exact_solution():
    """v, F, sigma_S, u, dev sigma_F, p (relative) and the curve; and sigma_S = law(F) up to the linearisation."""
    S, e = run((2, 1), 0.28, 4, 0.25)
    assert all(a < b for a, b in zip(e, (3e-3, 1.2e-4, 6e-4, 8e-3, 1.3e-2, 2e-2, 3e-4)))
    now = S.levels[0]
    mesh, D = now["solid"][:2]
    q = now["solution"]["sigma_S"] - S.law(now["F"])
    dV = dx(definedonelements=D, bonus_intorder=4)
    assert abs(Integrate(Trace(q) * dV, mesh)) < 0.05 and sqrt(Integrate(InnerProduct(q, q) * dV, mesh)) < 0.1


def test_order_in_time():
    """Degrees (3, 2): on this mesh the time error dominates in every field."""
    a, b = (run((3, 2), 0.28, n, 0.5)[1] for n in (3, 6))
    assert all(ln(p / q) / ln(2) > 1.6 for p, q in zip(a, b))


def neo_hookean_energy(F):
    return 5.0 * (InnerProduct(F, F) - 2 - 2 * log(Det(F))) + 10.0 * log(Det(F))**2


def saint_venant_energy(F):
    E = 0.5 * (F.trans * F - Id(2))
    return 10.0 * InnerProduct(E, E) + 10.0 * Trace(E)**2


@pytest.mark.parametrize("law, energy", [(example.neo_hooke(10.0, 20.0), neo_hookean_energy),
                                         (example.saint_venant_kirchhoff(10.0, 20.0), saint_venant_energy)])
def test_released_body_loses_energy(law, energy):
    """A disk stretched to an ellipse, from rest: the total energy falls, the area stays."""
    s = 2 * pi * np.arange(104) / 104
    gamma = example.Fourier(example.Fourier.fit(0.75 * np.column_stack((1.2 * np.cos(s), np.sin(s) / 1.2)), 12))
    zero, F = CF((0, 0)), CF((1.2, 0, 0, 1 / 1.2), dims=(2, 2))
    S = example.MovingFSI(gamma, law, 10.0, dt=0.02, maxh=0.35, orders=(2, 1), box=((-1.5, -1.5), (1.5, 1.5)),
                          mu_F=0.2, tau_F=1.5, initial=lambda t: (zero, F, zero, gamma))
    totals, area = [sum(S.diagnostics(energy)[2:])], gamma.area()
    for _ in range(6):
        S.step()
        totals.append(sum(S.diagnostics(energy)[2:]))
    assert all(b < a for a, b in zip(totals, totals[1:]))
    assert abs(S.levels[0]["curve"].area() / area - 1) < 2e-3


def test_three_velocity_levels():
    """feet=3 solves the same problem with an error of the same size."""
    data = example.manufactured(example.neo_hooke(MU, 2 * MU), 1.0)
    exact, curve = data.pop("exact"), data.pop("curve")
    e = []
    for feet in (2, 3):
        S = example.MovingFSI(mu=MU, dt=0.5 / 6, maxh=0.28, orders=(3, 2), tau_F=3.0, feet=feet, **data)
        for _ in range(6):
            S.step()
        e.append(example.errors(S, exact, curve))
    assert all(b < 2 * a for a, b in zip(*e))
