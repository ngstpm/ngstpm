"""Mesh snapping of one background mesh to a moving domain {phi_t < 0}, 0 <= t <= 1.

phi_t is the kidney of Example 3 rotated by a quarter turn and shifted as t goes from 0 to 1.
Each panel snaps a fresh copy of the same structured background mesh to phi_t
(ngstpm.mesh_snapping: snap to closest, inset, smooth) and shows the mesh, D_h (shaded),
Gamma_h (red, its snapped vertices as dots) and Gamma (black).

    python mesh_snapping_moving.py [--h 0.05] [--n 5] [--out mesh_snapping_moving.png]
"""
import argparse
import math
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from ngsolve.meshes import MakeStructured2DMesh  # noqa: E402

from ngstpm import mesh_snapping  # noqa: E402
from ngstpm.snapping import check  # noqa: E402

L = 1.3                      # the background mesh is the square (-L, L)^2
CENTRE = (-0.17, 0.0)        # rotation centre, about the middle of the kidney


def kidney(X, Y):
    return (2 * ((X + 0.5)**2 + Y * Y) - (X + 0.5))**2 - ((X + 0.5)**2 + Y * Y) + 0.1


def phi_at(t):
    """phi_t(X, Y): the kidney rotated by t pi/2 about CENTRE and shifted by (0.3 t, 0.15 t).
    Polynomial in X, Y, so it takes numpy arrays and the ngsolve x, y alike."""
    c, s = math.cos(math.pi / 2 * t), math.sin(math.pi / 2 * t)
    a, b = CENTRE[0] + 0.3 * t, CENTRE[1] + 0.15 * t

    def phi(X, Y):
        U, V = X - a, Y - b                       # back to the kidney's own frame
        return kidney(c * U + s * V + CENTRE[0], -s * U + c * V + CENTRE[1])
    return phi


def background(h):
    N = round(2 * L / h)
    return MakeStructured2DMesh(quads=False, nx=N, ny=N, mapping=lambda x, y: (2 * L * x - L, 2 * L * y - L))


def panel(ax, t, h):
    phi = phi_at(t)
    mesh0 = background(h)
    P0 = mesh0.ngmesh.Coordinates()[:, :2].copy()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        mesh, D = mesh_snapping(mesh0, phi)
    P = mesh.ngmesh.Coordinates()[:, :2]
    tris = mesh.ngmesh.Elements2D().NumPy()["nodes"][:, :3].astype(int) - 1
    inD = np.array(list(D), dtype=bool)
    inverted, angle, bulge, _, _ = check(mesh, phi, mesh.off_gamma)

    ax.triplot(P[:, 0], P[:, 1], tris, lw=0.25, color="0.6")
    ax.tripcolor(P[:, 0], P[:, 1], tris[inD], facecolors=np.ones(inD.sum()), cmap="Blues", vmin=0, vmax=2.5,
                 edgecolors="none")
    ax.triplot(P[:, 0], P[:, 1], tris[inD], lw=0.35, color="0.25")
    e = np.sort(tris[inD][:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    e, k = np.unique(e, axis=0, return_counts=True)
    F = e[k == 1]                                                 # the faces of Gamma_h
    for a, b in F:
        ax.plot(P[[a, b], 0], P[[a, b], 1], color="tab:red", lw=1.2)
    g = np.linspace(-L, L, 600)
    G = np.meshgrid(g, g)
    ax.contour(G[0], G[1], phi(*G), levels=[0], colors="k", linewidths=0.8)  # Gamma
    V = np.unique(F)
    V = V[np.linalg.norm(P[V] - P0[V], axis=1) > 0]               # the snapped vertices of Gamma_h
    ax.plot(P[V, 0], P[V, 1], ".", color="tab:red", ms=2.5)
    note = " (h kappa > 0.75)" if w else ""
    ax.set_title(f"t = {t:.2f}: min angle {angle:.1f}°, h kappa {mesh.h_kappa:.2f}{note}\n"
                 f"max phi on Gamma_h {bulge:.0e}, inverted {inverted}", fontsize=8)
    ax.set_aspect("equal")
    ax.set_xlim(-1.1, 1.1), ax.set_ylim(-1.0, 1.0)
    ax.set_xticks([]), ax.set_yticks([])
    return angle, mesh.h_kappa, bulge, inverted


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", type=float, default=0.05, help="background mesh size")
    ap.add_argument("--n", type=int, default=5, help="number of values of t in [0, 1]")
    ap.add_argument("--out", default="mesh_snapping_moving.png")
    a = ap.parse_args()
    ts = np.linspace(0, 1, a.n)
    cols = min(a.n, 3)
    rows = math.ceil(a.n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.8 * rows), squeeze=False)
    for ax, t in zip(axes.flat, ts):
        angle, hk, bulge, inverted = panel(ax, t, a.h)
        print(f"t = {t:.3f}: min angle {angle:.2f}, h kappa {hk:.2f}, max phi on Gamma_h {bulge:.1e}, "
              f"inverted {inverted}", flush=True)
    for ax in axes.flat[a.n:]:
        ax.axis("off")
    fig.suptitle(f"Mesh snapping of one structured background mesh (h = {a.h}) to the moving kidney", fontsize=10)
    fig.tight_layout()
    fig.savefig(a.out, dpi=200)
    print(a.out)
