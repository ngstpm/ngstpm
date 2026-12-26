"""The Turek-Hron benchmark (an elastic flag behind a cylinder in a channel), Eulerian, with the moving-domain
scheme of fsi_moving.py: one mesh per side, both fitted to the flag in every step (ngstpm.outline_mesh).

    march(case, ...)     a MovingFSI for one of CASES: CFD1-3 (rigid flag), CSM3 (flag under gravity, no fluid),
                         FSI1-3;
    tip(S), S.load()     displacement of the middle of the tip, and the force (drag, lift) on cylinder and flag.

The outline of the flag has three moving pieces (bottom, tip, top), each a line plus a displacement that is a
polynomial of degree modes in the label. The flag is held (v = 0) on the arc it shares with the cylinder, the fluid
on the rest of the cylinder. SI units.

Reference values: Turek, Hron, Madlik, Razzaq, Wobker, Acker (2010), and for the numpy code this was ported from
the thread "TPM: fuse with Universal Meshes". Known there, and to be expected here:
  - CFD3 settles at 8.3 Hz instead of the published 4.4 Hz (as does a Taylor-Hood code); unexplained;
  - in FSI3 the stored F and the outline drift apart at a rate dt^2 (feet=3 is meant to cure this; not tried on this flow);
  - FSI3 needs degrees (4, 3): with (3, 2) the drag is 2 % low.

    python turek_hron_fsi.py FSI3 --dt 0.0025 --T 6 --orders 4 3
"""

import argparse
import sys
import time

import numpy as np
from netgen.meshing import MeshingParameters
from netgen.occ import OCCGeometry, Rectangle, X, Y
from ngsolve import CF, Id, IfPos, Mesh, Parameter, TaskManager, cos, pi, y
from numpy.polynomial import legendre

from fsi_moving import MovingFSI, Side, saint_venant_kirchhoff
from ngstpm import CurvePiece, Outline, outline_mesh
from ngstpm.geometry import whole_mesh

CENTRE, RADIUS, HEIGHT = np.array([0.2, 0.2]), 0.05, 0.41
END, HALF = 0.6, 0.01                                       # the flag: up to x = END, half its thickness
ANGLE = np.arcsin(HALF / RADIUS)
ROOT = CENTRE[0] + RADIUS * np.cos(ANGLE)
CORNERS = np.array([[ROOT, 0.19], [END, 0.19], [END, 0.21], [ROOT, 0.21]])
CHANNEL, AROUND = (0.0, 2.5, 0.0, HEIGHT), (0.23, 0.63, 0.12, 0.28)    # the boxes of the two backgrounds

#        mean inflow, rho_S, mu_S, gravity; nu_S = 0.4, rho_F = 1000, mu_F = 1
CASES = {"CFD1": (0.2, None, None, 0.0), "CFD2": (1.0, None, None, 0.0), "CFD3": (2.0, None, None, 0.0),
         "CSM3": (None, 1e3, 0.5e6, 2.0),
         "FSI1": (0.2, 1e3, 0.5e6, 0.0), "FSI2": (1.0, 1e4, 0.5e6, 0.0), "FSI3": (2.0, 1e3, 2.0e6, 0.0)}


class Flag:
    """The outline of the flag: c (3, modes + 1, 2), the Legendre coefficients of the displacement of the bottom,
    the tip and the top over their labels in [0, 1]. The curve that MovingFSI moves."""

    def __init__(self, c):
        self.c = c
        self.pieces = [CurvePiece(name, *(_side(CORNERS[i], CORNERS[i + 1], c[i], d) for d in range(3)))
                       for i, name in enumerate(("bottom", "tip", "top"))]

    @staticmethod
    def at_rest(modes=10):
        return Flag(np.zeros((3, modes + 1, 2)))

    def like(self, c):
        return Flag(c)

    def coefficients(self, f, n=24):
        """Fitted to f at n points of each piece, with the values at the corners prescribed: 0 where it is held."""
        t = 0.5 * (legendre.leggauss(n)[0] + 1)
        at = f(np.vstack([p.point(t) for p in self.pieces] + [p.point(np.array([1.0])) for p in self.pieces[:2]]))
        ends = np.vstack(([0, 0], at[3 * n:], [0, 0]))
        return np.array([_fit(t, at[i * n:(i + 1) * n], ends[i], ends[i + 1], self.c.shape[1] - 1) for i in range(3)])

    def side(self, background, side, order):
        a = ANGLE if side == 1 else 2 * pi - ANGLE          # counterclockwise around the flag, or flag and cylinder
        arc = CurvePiece("clamp", *(_arc(ANGLE, -ANGLE, d) for d in range(3))) if side == 1 else \
            CurvePiece("cylinder", *(_arc(ANGLE, a, d) for d in range(3)))
        outline = Outline(self.pieces + [arc])
        mesh = outline_mesh(background, outline, side)
        flag = mesh.Boundaries("bottom|tip|top")
        held = mesh.Boundaries(arc.name)
        return Side(mesh, whole_mesh(mesh), outline, flag + held, flag, held)

    def follow(self, points, old):
        best, move = np.full(len(points), np.inf), np.zeros((len(points), 2))
        for p, q in zip(self.pieces, old.pieces):
            t = p.closest_parameter(points)
            d = np.linalg.norm(p.point(t) - points, axis=1)
            near = d < best
            best[near], move[near] = d[near], (p.point(t) - q.point(t))[near]
        return best, move


def _side(a, b, c, d):
    """The d-th derivative of a + t (b - a) + sum_m c_m P_m(2 t - 1)."""
    dc = 2.0**d * (legendre.legder(c, d) if d else c)
    base = ((lambda t: a + np.multiply.outer(t, b - a)), (lambda t: np.broadcast_to(b - a, np.shape(t) + (2,))),
            (lambda t: np.zeros(np.shape(t) + (2,))))[d]
    return lambda t: tuple(np.moveaxis(base(t), -1, 0) + legendre.legval(2 * np.asarray(t) - 1, dc))


def _arc(t0, t1, d):
    s = RADIUS * (t1 - t0)**d
    angle = lambda t: t0 + (t1 - t0) * np.asarray(t) + d * pi / 2
    centre = CENTRE if d == 0 else (0, 0)
    return lambda t: (centre[0] + s * np.cos(angle(t)), centre[1] + s * np.sin(angle(t)))


def _fit(t, v, first, last, degree):
    """Least squares by a polynomial of the given degree with the given values at t = 0 and 1."""
    s = 2 * t - 1
    bubble = lambda s: (1 - s**2)[:, None] * legendre.legvander(s, degree - 2)
    line = lambda s: np.outer((1 - s) / 2, first) + np.outer((1 + s) / 2, last)
    b = np.linalg.lstsq(bubble(s), v - line(s), rcond=None)[0]
    s = legendre.leggauss(degree + 1)[0]
    return legendre.legfit(s, line(s) + bubble(s) @ b, degree)


def background(box, h, h_corner, hmax, names, grading=0.25, sweep=0.045):
    """A triangulation of the box with the size h on the cylinder and where the flag moves (up to sweep at its
    tip), h_corner at its root, growing to hmax."""
    x0, x1, y0, y1 = box
    face = Rectangle(x1 - x0, y1 - y0).Face().Move((x0, y0, 0))
    for name, e in zip(names, (face.edges.Min(Y), face.edges.Max(X), face.edges.Max(Y), face.edges.Min(X))):
        e.name = name
    step = h / 2
    P = np.stack(np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step)), axis=2).reshape(-1, 2)
    along = np.clip((P[:, 0] - ROOT) / (END - ROOT), 0, 1)
    flag = np.hypot(np.maximum(np.maximum(ROOT - P[:, 0], P[:, 0] - END - 0.005), 0),
                    np.maximum(np.abs(P[:, 1] - CENTRE[1]) - HALF - sweep * along**1.5, 0))
    cylinder = np.abs(np.linalg.norm(P - CENTRE, axis=1) - RADIUS)
    root = np.minimum(*(np.linalg.norm(P - CORNERS[i], axis=1) for i in (0, 3)))
    size = np.minimum(h + grading * np.minimum(flag, cylinder), h_corner + grading * root)
    mp = MeshingParameters(maxh=hmax, grading=0.3)
    for (a, b), s in zip(P[size < hmax], size[size < hmax]):
        mp.RestrictH(x=a, y=b, z=0, h=s)
    return Mesh(OCCGeometry(face, dim=2).GenerateMesh(mp=mp))


def march(case, *, dt, h=0.009, orders=(4, 3), modes=10, ramp=0.5, backgrounds=None, hmax=0.035, corner=0.4, tau_F=None, **kw):
    """The MovingFSI of the case, at rest; the inflow grows during the time ramp (2 s in
    the benchmark). h: mesh size at the flag (a number
    or one per side), corner * h at its root."""
    U, rho_S, mu, gravity = CASES[case]
    fluid, solid = U is not None, mu is not None
    h = h if isinstance(h, tuple) else (h, h)
    if backgrounds is None:
        backgrounds = [background(AROUND, h[0], corner * h[0], h[0], ("box",) * 4,
                                  sweep=0.06 if case == "CSM3" else 0.045) if solid else None,
                       background(CHANNEL, h[1], corner * h[1], hmax, ("wall", "outlet", "wall", "inlet")) if fluid else None]
    t = Parameter(0.0)
    if fluid:
        grow = IfPos(t - ramp, 1.0, 0.5 * (1 - cos(pi * t / ramp))) if ramp else CF(1)
        profile = 6 * U * grow * y * (HEIGHT - y) / HEIGHT**2
        # the outlet: the traction of the developed profile with p = 0 and mu_F = 1
        kw.update(g=CF((profile, 0)), g_out=CF((0, profile.Diff(y))), walls="wall|inlet", rho_F=1e3, mu_F=1.0,
                  tau_F=1.0 + 2.5e3 * U if tau_F is None else tau_F)
    if solid:
        kw.update(rho_S=rho_S, tau_S=lambda alpha: mu / alpha / 0.02 + 2 * rho_S)
    mu = mu or 1.0
    flag, rest = Flag.at_rest(modes), CF((0, 0))
    return MovingFSI(flag, saint_venant_kirchhoff(mu, 4 * mu), mu, dt=dt, orders=orders, t=t, reach=0.06,
                     gravity=CF((0, -gravity)), backgrounds=backgrounds, initial=lambda s: (rest, Id(2), rest, flag), **kw)


def tip(S):
    """The displacement of the middle of the tip."""
    return legendre.legval(0.0, S.levels[0]["curve"].c[1])


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    a.add_argument("case", choices=CASES)
    a.add_argument("--dt", type=float, default=0.0025)
    a.add_argument("--T", type=float, default=6.0)
    a.add_argument("--h", type=float, default=0.009)
    a.add_argument("--orders", type=int, nargs=2, default=(4, 3))
    a.add_argument("--feet", type=int, default=2)
    a.add_argument("--out", help="a .npy file for the rows t, tip x, tip y, drag, lift")
    a = a.parse_args(argv)
    S = march(a.case, dt=a.dt, h=a.h, orders=tuple(a.orders), feet=a.feet)
    rows, start = [], time.time()
    while S.time < a.T - 1e-9:
        with TaskManager():
            S.step()
            rows.append((S.time, *tip(S), *(S.load() if S.backgrounds[1] else (0, 0))))
        if S.steps % 10 == 0 or S.steps < 4:
            print("%5d  t %.4f  tip %9.4f %9.4f mm  drag %9.3f  lift %9.3f  %.0f s" % (
                S.steps, rows[-1][0], 1e3 * rows[-1][1], 1e3 * rows[-1][2], *rows[-1][3:], time.time() - start), flush=True)
            if a.out:
                np.save(a.out, np.array(rows))
    return S, np.array(rows)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
