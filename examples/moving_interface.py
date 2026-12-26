"""A diffusion interface problem whose interface Gamma(t) moves (prescribed motion), one universal mesh per side.

    u_t + w . grad u - div(kappa_i grad u) = f  in Omega_i(t),
    u_1 - u_2 = gD,  -kappa_1 d_n u_1 + kappa_2 d_n u_2 = gN . n  on Gamma(t),    u_2 = g on the outer boundary.

w = 0: Gamma moves through a material at rest. w given: the velocity of the material, with
w . n = the normal speed of Gamma, so nothing crosses Gamma.

Every time step fits the two background meshes to Gamma(t_n), brings the old solutions there
(ngstpm.carry, transfer path method from the old Gamma_h where the new side covers more than the old one)
and solves one stationary problem, poisson_interface_two_meshes.solve with the reaction term of BDF(k + 1).
The meshes do not follow the material.

Order k + 1 for kappa of size 1 and steps proportional to h. No proof. With small kappa the values
continued into the strip feed back and can grow without bound; that case needs more than this example has.
"""

from math import log2, pi

import numpy as np
from ngsolve import *

from ngstpm import ParametricCurve, carry, equilateral_mesh, universal_mesh
from poisson_interface_two_meshes import solve

BDF = {1: (1, (1,)), 2: (3/2, (2, -1/2)), 3: (11/6, (3, -3/2, 1/3)), 4: (25/12, (4, -3, 4/3, -1/4))}


def flower(center, R, a, angle=0.0, lobes=5):
    """r = R (1 + a cos(lobes (theta - angle))) about center."""
    def curve(s):
        r = R * (1 + a * np.cos(lobes * (s - angle)))
        return center[0] + r * np.cos(s), center[1] + r * np.sin(s)
    return ParametricCurve(curve)


def crossing(t):
    """Moves to the right with speed 0.4 while its lobes flatten; the material is at rest."""
    return flower((-0.2 + 0.4 * t, 0.15 * np.sin(3 * t)), 1, 0.15 * np.cos(2 * t))


class Rigid:
    """The center runs on a circle of radius 1/4 with the given speed, the flower turns with the angular speed spin."""

    def __init__(self, speed=1.0, spin=1.0):
        self.speed, self.spin = speed, spin

    def __call__(self, t):
        return flower((np.cos(4 * self.speed * t) / 4, np.sin(4 * self.speed * t) / 4), 0.8, 0.12, self.spin * t)

    def wind(self, t):
        s, c = 4 * self.speed * t, self.spin
        return CF((-self.speed * sin(s) - c * (y - sin(s) / 4), self.speed * cos(s) + c * (x - cos(s) / 4)))


def exact(t):
    """(u_1, u_2) at the time t (a number or a Parameter)."""
    return (lambda X, Y: sin(1.4 * X + 0.5 * Y + t) + 0.3 * Y * cos(2 * t),
            lambda X, Y: cos(1.1 * Y - 0.6 * X) * exp(-t / 2) + 0.2 * X * Y)


def evolve(gamma, maxh, order, steps, T, kappa=(1.0, 10.0), wind=None, bdf=None, tau=0.0, box=1.7):
    """The exact solution above from t = 0 to T; gamma(t) the interface, wind(t) the CF w or None, tau is
    added to kappa_i in the stabilisation (take the largest |w|). maxh: one number or one per side.
    Returns [(mesh, D, q_h, u_h, uhat_h)] of the two sides at T."""
    h, p, dt = (maxh if isinstance(maxh, tuple) else (maxh, maxh)), bdf or order + 1, T / steps
    a0, a = BDF[p]
    backgrounds = [equilateral_mesh((-box, -box), (box, box), h[0]),
                   equilateral_mesh((-box, -box), (box, box), 0.97 * h[1])]        # nothing in common
    time = Parameter(0.0)
    u = exact(time)
    grad_u = [lambda X, Y, v=v: _gradient(v(x, y), X, Y) for v in u]
    flux = [lambda X, Y, i=i: -kappa[i] * grad_u[i](X, Y) for i in (0, 1)]
    source = [v(x, y).Diff(time) - k * (v(x, y).Diff(x).Diff(x) + v(x, y).Diff(y).Diff(y)) for v, k in zip(u, kappa)]
    fitted = lambda t: [universal_mesh(b, gamma(t), side, split_degree=order) for b, side in zip(backgrounds, (1, 2))]

    history = []                                                     # newest first: per side (mesh, D, u, -q/kappa, uhat)
    for j in range(p):                                               # the exact states at 0, -dt, ...
        time.Set(-j * dt)
        history.append([_state(mesh, D, order, v(x, y), g(x, y)) for (mesh, D), v, g in zip(fitted(-j * dt), u, grad_u)])
    for n in range(1, steps + 1):
        t = n * dt
        time.Set(t)
        sides, f, w = fitted(t), [], None if wind is None else wind(t)
        for i, (mesh, D) in enumerate(sides):
            old = GridFunction(L2(mesh, order=order))
            for c, state in zip(a, history):
                m0, D0, u0, g0, uhat0 = state[i]
                new = GridFunction(L2(mesh, order=order))
                carry(u0, D0, new, D, "transfer", gradient=g0, trace=uhat0)
                old.vec.data += c / dt * new.vec
            f.append(source[i] + old + (0 if w is None else w * grad_u[i](x, y)))
        (mesh1, D1), (mesh2, D2) = sides
        q1, u1, uhat1, q2, u2, uhat2 = solve(
            mesh1, mesh2, order, gamma(t), *(lambda X, Y, k=k: CF(k) for k in kappa), *f,
            lambda X, Y: u[0](X, Y) - u[1](X, Y), lambda X, Y: flux[0](X, Y) - flux[1](X, Y), u[1](x, y),
            tau=tuple(k + tau for k in kappa), D1=D1, D2=D2, outer=".*",
            reaction=a0 / dt, wind=w, trace_on=1 if kappa[0] <= kappa[1] else 2)
        new = []
        for (mesh, D), q, v, vhat, k in ((sides[0], q1, u1, uhat1, kappa[0]), (sides[1], q2, u2, uhat2, kappa[1])):
            g = GridFunction(q.space)
            g.vec.data = -1 / k * q.vec
            new.append((mesh, D, v, g, vhat))
        history = [new] + history[:-1]
    return [(mesh, D, g, v, vhat) for mesh, D, v, g, vhat in history[0]]


def _gradient(v, X, Y):
    g = CF((v.Diff(x), v.Diff(y)))
    return g if X is x else g.Replace({x: X, y: Y})


def _state(mesh, D, order, v, g):
    uh, gh, uhat = (GridFunction(V(mesh, order=order)) for V in (L2, VectorL2, FacetFESpace))
    uh.Set(v), gh.Set(g), uhat.Set(v, dual=True)
    return mesh, D, uh, gh, uhat


def errors(solution, T):
    """L2 errors (u_1, grad u_1, u_2, grad u_2) on D_1, D_2."""
    out = []
    for (mesh, D, g, v, _), u in zip(solution, exact(T)):
        ex = u(x, y)
        for e in (v - ex, g - CF((ex.Diff(x), ex.Diff(y)))):
            out.append(sqrt(Integrate(InnerProduct(e, e) * dx(definedonelements=D, bonus_intorder=6), mesh)))
    return out


if __name__ == "__main__":
    rigid = Rigid()
    for name, gamma, options, T in (("material at rest", crossing, {}, 0.5),
                                    ("moving material", rigid, dict(wind=rigid.wind, tau=2.0), 0.5)):
        for k in (1, 2, 3):
            prev = None
            for maxh, steps in ((0.2, 10), (0.14, 14), (0.1, 20)):
                e = errors(evolve(gamma, maxh, k, steps, T, **options), T)
                rates = "" if prev is None else "  orders " + " ".join(
                    f"{log2(a / b) / log2(prev[1] / maxh):.2f}" for a, b in zip(prev[0], e))
                print(f"{name}, k={k}, h={maxh:4.2f}, {steps} steps: " + " ".join(f"{v:.2e}" for v in e) + rates, flush=True)
                prev = (e, maxh)
