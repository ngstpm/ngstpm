"""The p-Laplacian by HDG with the Transfer Path Method, steady and in time, on a fixed or a moving domain.

    -div(A(grad u)) = f,   A(a) = |a|^(p-2) a,   p >= 2,   u = g on Gamma.

Unknowns q ~ grad u and s ~ A(q) in P_k^2, u in P_k, uhat on the interior faces. For all r, t, v, m

    (q, r) + (u, div r) - <uhat, r.n>_int + <int_x^xbar (E q) . dl, r.n>_Gamma_h = <g(xbar), r.n>_Gamma_h
    (A(q) - s, t) = 0
    (s, grad v) - <s.n, v> + <tau (u - uhat), v - m>_int + <s.n, m>_int = (f, v).

The transfer is linear in q: nothing is divided by |q|^(p-2), which may vanish. There is no
stabilisation and no uhat on Gamma_h, so the transfer stays local to one element.

Splitting: with continuous weights w_1 + w_2 = 1 the operator is the sum of B_i(u) = -div(w_i A(grad u)),
each discretised as above on the support of w_i (s_i ~ w_i A(q_i), its own uhat_i, tau max_K w_i). Time stepping:

    "euler"  implicit Euler, no splitting;
    "dr"     Douglas-Rachford in U and Z = dt B_2(U):
             V = J_1(U - Z + dt f),  W = V + Z,  U := J_2 W,  Z := W - U,    J_i = (I + dt B_i)^-1.

Moving domain, u = 0 on Gamma(t): one background mesh, fitted to Gamma(t) at every step
(universal_mesh); U is brought to the new mesh by ngstpm.carry, outside the old mesh by the transfer path
method from the old Gamma, and Z by zero.

tau = 3 max|grad u|^(p-2), one number for the whole domain, is a good choice.
"""

import math

import numpy as np
from ngsolve import *

from ngstpm import (ParametricCurve, boundary_ds, boundary_facets, carry, equilateral_mesh, restrict, transfer_paths,
                    universal_mesh)

TINY = 1e-28                # in |a|^2: A is differentiable at a = 0


def power(a, p):
    """A(a) = |a|^(p-2) a."""
    return (InnerProduct(a, a) + TINY)**((p - 2) / 2) * a


def quasi(a, p):
    """F(a) = |a|^((p-2)/2) a: |F(a) - F(b)|^2 ~ (A(a) - A(b)).(a - b), the natural distance."""
    return (InnerProduct(a, a) + TINY)**((p - 2) / 4) * a


def gradient(u):
    return CF((u.Diff(x), u.Diff(y)))


class Operator:
    """B(u) ~ -div(w A(grad u)) on D_h, with u = g on Gamma; weight: None (w = 1) or a P1 GridFunction."""

    def __init__(self, mesh, D, gamma, p, k, tau=1.0, weight=None, g=None):
        self.mesh, self.D, self.p, self.k = mesh, D, p, k
        one = weight is None
        top = GridFunction(L2(mesh, order=0))                          # the maximum of w on each element
        support = BitArray(D)
        for el in mesh.Elements(VOL):
            top.vec[el.nr] = 1.0 if one else max(weight.vec[v.nr] for v in el.vertices)
            if top.vec[el.nr] <= 1e-13:
                support[el.nr] = False
        self.support, self.w = support, CF(1) if one else weight

        gamma_h = boundary_facets(mesh, D)[0]                          # and its faces next to the support
        faces = BitArray(mesh.nfacet)
        faces.Clear()
        for el in mesh.Elements(VOL):
            if support[el.nr]:
                for f in el.facets:
                    faces[f.nr] = faces[f.nr] or gamma_h[f.nr]
        interior = GridFunction(FacetFESpace(mesh, order=0))
        for f in mesh.facets:
            for d in interior.space.GetDofNrs(f):
                interior.vec[d] = 0 if gamma_h[f.nr] else 1

        Q = restrict(VectorL2(mesh, order=k), support)
        M = restrict(FacetFESpace(mesh, order=k), support)
        W = restrict(L2(mesh, order=k), D)
        self.X = X = Q * Q * M * W
        self.free = BitArray(X.FreeDofs())
        for f in mesh.facets:
            if gamma_h[f.nr]:
                for d in M.GetDofNrs(f):
                    if d >= 0:
                        self.free[X.Range(2).start + d] = False

        (q, s, uhat, u), (t, r, m, v) = X.TnT()
        n = specialcf.normal(2)
        dV, dD = dx(definedonelements=support), dx(definedonelements=D)
        dS = dx(element_boundary=True, definedonelements=support)
        self.linear = BilinearForm(X)
        self.linear += (q * r + u * div(r) - s * t + s * grad(v)) * dV
        self.linear += interior * (-uhat * (r * n) + tau * top * (u - uhat) * (v - m) + (s * n) * m) * dS
        self.linear += -(s * n) * v * dS
        self.linear += CF(0) * u * v * dD                              # the same sparsity in all matrices
        self.boundary = LinearForm(X)
        if faces.NumSet():
            path = transfer_paths(mesh, gamma, support, order=k + 4, facets=faces)
            dB = boundary_ds(mesh, support, facets=faces, bonus_intorder=max(6, 2 * k))
            self.linear += (r * n) * q.PathIntegral(path) * dB
            if g is not None:
                self.boundary += (r * n) * g(*path.target) * dB
        self.linear.Assemble(), self.boundary.Assemble()
        self.mass = BilinearForm(X)
        self.mass += u * v * dD
        self.mass.Assemble()
        self.nonlinear = {}
        for e in {2.0, float(p)}:                                      # e = 2: the start of Newton
            self.nonlinear[e] = BilinearForm(X)
            self.nonlinear[e] += self.w * power(q, e) * t * dx(definedonelements=support, bonus_intorder=8)
            self.nonlinear[e] += CF(0) * u * v * dD

    def solve(self, load, dt=None, start=None, tol=1e-9, maxit=60):
        """B(u) = load, or with dt: u / dt + B(u) = load, load a vector of the dual of the space of u.
        start: the GridFunctions (q, s, u) to begin from; default the solution for p = 2.
        Returns the GridFunction (q, s, uhat, u)."""
        X, b = self.X, self.nonlinear[float(self.p)]
        gf = GridFunction(X)
        rhs, res, applied, old, step = (gf.vec.CreateVector() for _ in range(5))
        rhs.data = self.boundary.vec
        r = X.Range(3)
        rhs.FV().NumPy()[r.start:r.stop] += load.FV().NumPy()
        A = self.linear.mat.CreateMatrix()
        A.AsVector().data = self.linear.mat.AsVector()
        if dt is not None:
            A.AsVector().data += (1 / dt) * self.mass.mat.AsVector()
        J, proj, nq = A.CreateMatrix(), Projector(self.free, True), X.Range(0).stop

        def residual(form):
            form.Apply(gf.vec, applied)
            res.data = A * gf.vec - rhs + applied
            res.data = proj * res
            return res.Norm()

        def newton(form):
            form.AssembleLinearization(gf.vec)
            J.AsVector().data = A.AsVector() + form.mat.AsVector()
            step.data = J.Inverse(self.free, inverse="umfpack") * res

        if start is None:
            residual(self.nonlinear[2.0])
            newton(self.nonlinear[2.0])
            gf.vec.data -= step
        else:
            for i, c in zip((0, 1, 3), start):
                gf.components[i].vec.data = c.vec
        for _ in range(maxit):
            size = residual(b)
            # the equation s = A(q) is measured against itself: it is tiny when q is
            law = np.linalg.norm(res.FV().NumPy()[:nq]) / max(np.linalg.norm(applied.FV().NumPy()[:nq]), 1e-300)
            if size <= 1e-10 * rhs.Norm() and law < tol:
                return gf
            newton(b)
            old.data, t = gf.vec, 1.0
            while True:                                                # damping
                gf.vec.data = old - t * step
                if residual(b) < (1 - 0.1 * t) * size or t < 1e-3:
                    break
                t /= 2
        raise RuntimeError(f"p-Laplacian: Newton's method did not converge in {maxit} steps")


def load(space, f, D):
    v = space.TestFunction()
    F = LinearForm(space)
    F += f * v * dx(definedonelements=D, bonus_intorder=8)
    return F.Assemble().vec


def steady(mesh, D, gamma, p, k, f, g, tau=1.0):
    """The GridFunctions (q, s, uhat, u), q ~ grad u, s ~ A(q)."""
    B = Operator(mesh, D, gamma, p, k, tau, g=g)
    return B.solve(load(B.X.components[3], f, D)).components


def overlap(s, delta):
    """The weight w_1 as a function of the coordinates: 1 for s < -delta, 0 for s > delta, a smoothstep between."""
    t = 0.5 - s / (2 * delta)
    t = IfPos(t, IfPos(1 - t, t, 1), 0)
    return t * t * (3 - 2 * t)


def evolve(domain, u0, f, p, k, T, steps, tau, time=None, scheme="dr", weight=None, outside="transfer", g=None,
           after=None):
    """u_t - div A(grad u) = f, u = g on Gamma (g constant in time), or u = 0 on a moving Gamma.

    domain: (mesh, D_h, Gamma), or for a moving domain a function of the time that returns them.
    u0: CF; f: CF, which may contain the Parameter time (then set to the end of the step).
    scheme: "dr" (weight: the CF w_1) or "euler". outside: how carry continues U.
    after(t, mesh, D, u): called after every step. Returns (mesh, D, u, q) at the time T."""
    if scheme not in ("dr", "euler"):
        raise ValueError(f"scheme must be 'dr' or 'euler', not {scheme!r}")
    if scheme == "dr" and weight is None:
        raise ValueError("scheme='dr' needs the weight w_1")
    moving, dt, time = callable(domain), T / steps, Parameter(0.0) if time is None else time
    if moving and g is not None:
        raise NotImplementedError("a moving domain with u = g != 0 on Gamma")

    def operators(mesh, D, gamma):
        if scheme == "euler":
            return [Operator(mesh, D, gamma, p, k, tau, g=g)], None
        w1 = GridFunction(H1(mesh, order=1))
        w1.vec.FV().NumPy()[:] = [weight(mesh(*v.point)) for v in mesh.vertices]
        w2 = GridFunction(w1.space)
        w2.vec.FV().NumPy()[:] = 1 - w1.vec.FV().NumPy()
        return [Operator(mesh, D, gamma, p, k, tau, w, g) for w in (w1, w2)], w2

    mesh, D, gamma = domain(0.0) if moving else domain
    B, w2 = operators(mesh, D, gamma)
    W, Q = restrict(L2(mesh, order=k), D), restrict(VectorL2(mesh, order=k), D)
    U, q, Z = GridFunction(W), GridFunction(Q), GridFunction(W)
    q.Set(gradient(u0), definedonelements=D, bonus_intorder=6)
    if scheme == "euler":
        U.vec.data = _project(W, D, u0).vec
    else:                                                              # W = u0 + dt B_2(u0), U = J_2 W
        A0 = power(gradient(u0), p)
        start = _project(W, D, u0 - dt * (w2 * (A0[0].Diff(x) + A0[1].Diff(y)) + grad(w2) * A0))
        U.vec.data = B[1].solve(_dual(W, D, start, dt), dt).components[3].vec
        Z.vec.data = start.vec - U.vec
    guess = [None, None]
    for m in range(1, steps + 1):
        time.Set(m * dt)
        if moving:
            mesh_o, D_o, gamma_o = mesh, D, gamma
            mesh, D, gamma = domain(m * dt)
            B, w2 = operators(mesh, D, gamma)
            W, Q = restrict(L2(mesh, order=k), D), restrict(VectorL2(mesh, order=k), D)
            U_o, Z_o, q_o, U, Z = U, Z, q, GridFunction(W), GridFunction(W)
            extra = {} if outside == "zero" else {"gamma": gamma_o}
            if outside == "transfer":
                extra["gradient"] = q_o
            carry(U_o, D_o, U, D, outside, **extra)
            if scheme == "dr":
                carry(Z_o, D_o, Z, D)
            guess = [None, None]
        F = load(W, f, D)
        if scheme == "euler":
            F.data += _dual(W, D, U, dt)
            sol = B[0].solve(F, dt, guess[0])
            guess[0] = [sol.components[i] for i in (0, 1, 3)]
            U, q = GridFunction(W), GridFunction(Q)
            U.vec.data, q.vec.data = sol.components[3].vec, sol.components[0].vec
        else:
            Y = GridFunction(W)
            Y.vec.data = U.vec - Z.vec
            F.data += _dual(W, D, Y, dt)
            one = B[0].solve(F, dt, guess[0])
            Y.vec.data = one.components[3].vec + Z.vec
            two = B[1].solve(_dual(W, D, Y, dt), dt, guess[1])
            guess = [[s.components[i] for i in (0, 1, 3)] for s in (one, two)]
            U, Z = GridFunction(W), GridFunction(W)
            U.vec.data = two.components[3].vec
            Z.vec.data = Y.vec - U.vec
            q = _join(Q, D, w2, one.components[0], two.components[0])
        if after is not None:
            after(m * dt, mesh, D, U)
    return mesh, D, U, q


def _project(W, D, c):
    u, v = W.TnT()
    M = BilinearForm(W)
    M += u * v * dx(definedonelements=D)
    out = GridFunction(W)
    out.vec.data = M.Assemble().mat.Inverse(W.FreeDofs(), inverse="sparsecholesky") * load(W, c, D)
    return out


def _dual(W, D, u, dt):
    """(u / dt, v) as a vector."""
    v = W.TestFunction()
    F = LinearForm(W)
    F += u / dt * v * dx(definedonelements=D)
    return F.Assemble().vec


def _join(Q, D, w2, q1, q2):
    """The gradient of the splitting: on each element that of the piece with the larger weight."""
    out = GridFunction(Q)
    a, mesh = out.vec.FV().NumPy(), Q.mesh
    parts = [(p.space, p.vec.FV().NumPy()) for p in (q1, q2)]
    for el in mesh.Elements(VOL):
        if D[el.nr]:
            space, values = parts[sum(w2.vec[v.nr] for v in el.vertices) >= 1.5]
            a[list(Q.GetDofNrs(el))] = values[list(space.GetDofNrs(el))]
    return out


# The examples: a disk of radius R, at rest or moving

R = 0.35


def disk(cx=0.5, cy=0.5):
    return ParametricCurve(lambda t: (cx + R * np.cos(t), cy + R * np.sin(t)))


def norm(e, mesh, D):
    return sqrt(Integrate(InnerProduct(e, e) * dx(definedonelements=D, bonus_intorder=8), mesh))


def steady_errors(h, k, p=3.0, tau=1.0):
    """(|F(q_h) - F(grad u)|, |u - u_h|) in L2(D_h) for a solution without critical points."""
    u = lambda X, Y: X + 0.1 * sin(2 * pi * X) * sin(2 * pi * Y)
    uex, A = u(x, y), power(gradient(u(x, y)), p)
    mesh, D = universal_mesh(equilateral_mesh((0, 0), (1, 1), h), disk())
    qh, _, _, uh = steady(mesh, D, disk(), p, k, -(A[0].Diff(x) + A[1].Diff(y)), u, tau)
    return norm(quasi(qh, p) - quasi(gradient(uex), p), mesh, D), norm(uh - uex, mesh, D)


def moving_error(h, k, steps, p=3.0, T=0.1, way=0.2, scheme="dr", outside="transfer", delta=0.1, tau=None):
    """|u - u_h| in L2(D_h) at the time T for a disk whose centre moves by about way; u = 0 on Gamma(t)."""
    angle = 0.35

    def centre(t, sine):
        z = way * t / T
        return 0.413 + math.cos(angle) * z, 0.431 + math.sin(angle) * z + 0.15 * way * sine(math.pi / T * t)

    time = Parameter(0.0)
    cx, cy = centre(time, sin)
    X, Y = x - cx, y - cy
    uex = (1 + 0.4 * sin(12 * time)) * (R**2 - X * X - Y * Y) / (2 * R) * (1 + X / (2 * R))
    A = power(gradient(uex), p)
    f = uex.Diff(time) - A[0].Diff(x) - A[1].Diff(y)
    background = equilateral_mesh((-0.25, -0.25), (1.25, 1.25), h)

    def domain(t):
        gamma = disk(*centre(t, math.sin))
        return *universal_mesh(background, gamma), gamma

    if way == 0:
        domain = domain(0.0)
    mesh, D, u, _ = evolve(domain, uex, f, p, k, T, steps, 3 * 2.1**(p - 2) if tau is None else tau, time, scheme,
                           overlap(x - 0.5, delta), outside)
    return norm(u - uex, mesh, D)


if __name__ == "__main__":
    print("steady, p = 3: |F(q_h) - F(grad u)|, |u - u_h|")
    for k in (1, 2):
        prev = None
        for h in (1 / 8, 1 / 16, 1 / 32):
            e = steady_errors(h, k)
            rates = [f"({math.log2(a / b):.2f})" for a, b in zip(prev, e)] if prev else ["", ""]
            print(f"  k={k} h={h:.4f}  {e[0]:.3e} {rates[0]:6s}  {e[1]:.3e} {rates[1]}", flush=True)
            prev = e
    print("moving disk, p = 3, k = 2, h = 1/16: |u - u_h| at the end")
    for scheme in ("euler", "dr"):
        prev = None
        for steps in (4, 8, 16):
            e = moving_error(1 / 16, 2, steps, scheme=scheme)
            print(f"  {scheme:5s} {steps:3d} steps  {e:.3e}" + (f" ({math.log2(prev / e):.2f})" if prev else ""), flush=True)
            prev = e
