"""poisson_tpm.py and poisson_interface_two_meshes.py on universal meshes (ngstpm.universal): the
background mesh is fitted to Gamma by moving vertices, the triangles stay straight, and the
transfer paths (length O(h^2)) keep the order k + 1.

    dirichlet   -Delta u = f in the flower, u = g on Gamma, one universal mesh; "carved" is
                poisson_tpm.py on the same background mesh (the triangles inside Omega only,
                paths of length O(h));
    interface   poisson_interface_two_meshes.py with one universal mesh per side, from two
                background meshes of different size, not matching on Gamma;
    shared      poisson_interface.py on one universal mesh for both sides.

The carved mesh has order k + 1 on this entire solution too; the gain is in the constant (errors
on D_h, which is smaller for the carved mesh).

The triangles of D_h may reach a little beyond Gamma where Omega is not convex: f is evaluated
there too, so it must be continued smoothly. In the interface problems tau_i = kappa_i on each
side: with tau = 1 the error of u_1 grows in proportion to kappa_1.
"""

from math import log2

from ngsolve import *

import poisson_interface
import poisson_interface_two_meshes
import poisson_tpm
from ngstpm import equilateral_mesh, universal_domains, universal_mesh

flower = poisson_tpm.GEOMETRIES["flower"]


def background(maxh, L=1.5):
    return equilateral_mesh((-L, -L), (L, L), maxh)


def norms(parts):
    """L2 norm over the sides: parts = [(difference, mesh, D), ...]."""
    return sqrt(sum(Integrate(InnerProduct(e, e) * dx(definedonelements=D, bonus_intorder=6), mesh)
                    for e, mesh, D in parts))


def dirichlet(maxh, order, carved=False, phi=flower):
    """(|u - u_h|, |q - q_h|) on D_h."""
    g = lambda X, Y: sin(pi * X) * cos(pi * Y)
    uex = g(x, y)
    qex = -CF((uex.Diff(x), uex.Diff(y)))
    mesh, D = (background(maxh), None) if carved else universal_mesh(background(maxh), phi)
    (qh, uh, _), D = poisson_tpm.solve(mesh, order, 2 * pi**2 * uex, g, phi, inner=D)
    return norms([(uh - uex, mesh, D)]), norms([(qh - qex, mesh, D)])


def interface(maxh, order, shared=False, ratio=1.23, phi=flower, kappa=(10.0, 1.0)):
    """(|u - u_h|, |q - q_h|) on both sides together."""
    kappa1, kappa2 = (lambda X, Y: CF(kappa[0])), (lambda X, Y: CF(kappa[1]))
    u1 = lambda X, Y: sin(pi * X) * cos(pi * Y)
    u2 = lambda X, Y: exp(0.5 * X) * cos(0.5 * Y) + X * Y
    q1 = lambda X, Y: -kappa1(X, Y) * CF((pi * cos(pi * X) * cos(pi * Y), -pi * sin(pi * X) * sin(pi * Y)))
    q2 = lambda X, Y: -kappa2(X, Y) * CF((0.5 * exp(0.5 * X) * cos(0.5 * Y) + Y,
                                          -0.5 * exp(0.5 * X) * sin(0.5 * Y) + X))
    f1, f2 = (q(x, y)[0].Diff(x) + q(x, y)[1].Diff(y) for q in (q1, q2))
    data = (kappa1, kappa2, f1, f2, lambda X, Y: u1(X, Y) - u2(X, Y), lambda X, Y: q1(X, Y) - q2(X, Y), u2(x, y))
    if shared:
        mesh, D1, D2 = universal_domains(background(maxh), phi)
        sol = poisson_interface.solve(mesh, order, phi, D1, D2, *data, tau=kappa, outer=".*")
        mesh1 = mesh2 = mesh
    else:
        mesh1, D1 = universal_mesh(background(maxh), phi, side=1)
        mesh2, D2 = universal_mesh(background(ratio * maxh), phi, side=2)
        sol = poisson_interface_two_meshes.solve(mesh1, mesh2, order, phi, *data, D1=D1, D2=D2, tau=kappa, outer=".*")
    return (norms([(sol[1] - u1(x, y), mesh1, D1), (sol[4] - u2(x, y), mesh2, D2)]),
            norms([(sol[0] - q1(x, y), mesh1, D1), (sol[3] - q2(x, y), mesh2, D2)]))


if __name__ == "__main__":
    for name, errors in (("dirichlet", dirichlet), ("dirichlet, carved", lambda h, k: dirichlet(h, k, carved=True)),
                         ("interface, two universal meshes", interface),
                         ("interface, one shared universal mesh", lambda h, k: interface(h, k, shared=True))):
        print(name)
        for k in (1, 2, 3):
            print(f"  k = {k}")
            prev = None
            for maxh in (0.2, 0.1, 0.05):
                e = errors(maxh, k)
                rates = [f"({log2(p / c):.2f})" for p, c in zip(prev, e)] if prev else ["      "] * 2
                print(f"    h={maxh:5.3f}  |u-uh|={e[0]:.3e} {rates[0]}  |q-qh|={e[1]:.3e} {rates[1]}", flush=True)
                prev = e
