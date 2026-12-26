"""Fluid-structure interaction on moving domains, in Eulerian coordinates, one universal mesh per side.

Solid in Omega_1(t), any hyperelastic law sigma = law(F), density rho_S per volume at rest; Navier-Stokes in
Omega_2(t); both in the CURRENT coordinates:

    (rho_S/J) D_t v - div sigma_S = f_S,   D_t F = (grad v) F,   J = det F        in Omega_1(t),
    rho_F D_t u - div sigma_F = f_F,   A_F sigma_F = grad u - S(gamma),  div u = 0   in Omega_2(t),
    v - u = g_D,   (sigma_S - sigma_F) n = g_N   on Gamma(t),   u = g on the outer boundary.

Gamma(t) moves with v. It is a curve of markers z(s, t), a trigonometric polynomial in the label s. In every
step the two fixed background meshes are fitted to the new Gamma (ngstpm.universal_mesh), the old solution is
brought to them (ngstpm.carry) and ONE linear system is solved for both sides. There is no unknown on Gamma and
no displacement: F carries the history.

The step to t_n, BDF2 (BDF1 for the first one if only the state at t = 0 is known), alpha = a_0/dt:
  Gamma      z = z_h + V/alpha, z_h the BDF combination of the old curves, V the velocity; the meshes are fitted to
             the curve predicted with the extrapolated V;
  solid      along the particles F = F_h + grad_X v/alpha, that is grad v = alpha (I - F_h F^{-1}). The law is
             linearised once, at the predicted F*:
                 grad v = G_0(x) + A(x) sigma + b(x) gamma                 (gamma: the spin part)
             L = P_{k+1} of the right-hand side is a local unknown, and the transfer paths integrate L. v, F and
             grad_X v = L F are carried along the particle paths, which come from the old velocities alone;
  fluid      grid motion w that follows Gamma and fades out at the distance reach: D_t along w and the convection
             (u* - w) . grad u in skew-symmetric form, u* extrapolated;
  Gamma_h^2 (fluid faces) carries v - u = g_D, Gamma_h^1 (solid faces) the tractions.

Take the solid one degree higher than the fluid, orders = (k + 1, k): refitting the solid mesh changes its error,
and with equal degrees that limits the fluid gradient. tau_F has to be larger than rho_F |u - w|/2.

Starting from the state at t = 0 alone, the BDF1 step leaves an error of size dt^2 in det F that does not decay
(F has no equation that restores it), and lambda multiplies it in the pressure: give the history if it is known.

What was found with the numpy code this follows (and is kept here): the old fields have to be integrated exactly
over the intersections of the meshes and projected on polynomials before they enter the law. Gamma may have
corners, parts of it may be held (v = 0), and one side may be missing: turek_hron_fsi.py. Not covered: contact,
3D. No proof.
"""

from copy import copy
from math import log2, pi
from typing import NamedTuple

import numpy as np
from ngsolve import *
from ngsolve.comp import IntegrationRuleSpace, Region

from component_bc import INF
from elasticity import compliance, free_dofs, hdg_rows, skew, spaces, stress
from ngstpm import (ParametricCurve, SideEval, boundary_ds, boundary_facets, carry, equilateral_mesh, interior_ds, on_gamma,
                    pair, restrict, transfer_paths, universal_mesh, values)
from ngstpm.geometry import facet_set

S0 = 8                                              # the number of components of the solid
BDF = {1: (1.0, (1.0,)), 2: (1.5, (2.0, -0.5))}
EXTRAPOLATE = {1: (1.0,), 2: (2.0, -1.0)}


class Side(NamedTuple):
    """The mesh of one side: its elements D, its Gamma (a geometry for transfer_paths), the facets of all of
    Gamma_h, those where the two sides meet, and those with v = 0 (None: no such part)."""
    mesh: object
    D: object
    gamma: object
    facets: object
    coupled: object
    held: object = None


def neo_hooke(mu, lam):
    """sigma = mu/J (F F^T - I) + lam ln(J)/J I."""
    return lambda F: (mu * (F * F.trans - Id(2)) + lam * log(Det(F)) * Id(2)) / Det(F)


def saint_venant_kirchhoff(mu, lam):
    """sigma = F S F^T/J, S = lam tr(E) I + 2 mu E, E = (F^T F - I)/2."""
    def law(F):
        E = 0.5 * (F.trans * F - Id(2))
        return F * (lam * Trace(E) * Id(2) + 2 * mu * E) * F.trans / Det(F)
    return law


class Fourier(ParametricCurve):
    """z(s) = sum_{|m| <= M} c_m exp(i m s) in the complex plane."""

    def __init__(self, c):
        self.c = c
        m = np.arange(len(c)) - len(c) // 2
        f = lambda d: lambda s: (lambda v: (v.real, v.imag))(np.exp(1j * np.multiply.outer(s, m)) @ (c * (1j * m)**d))
        super().__init__(f(0), dgamma=f(1), d2gamma=f(2))

    @staticmethod
    def fit(X, M):
        """The coefficients of the points X (n, 2) at n equidistant labels, n > 2 M."""
        c = np.fft.fft(X[:, 0] + 1j * X[:, 1]) / len(X)
        return np.concatenate((c[-M:], c[:M + 1]))

    def area(self):
        m = np.arange(len(self.c)) - len(self.c) // 2
        return pi * abs((m * abs(self.c)**2).sum())

    # What MovingFSI needs of a curve: the coefficients c, a vector space in which the curves are added, and

    def like(self, c):
        """The curve with the coefficients c."""
        return Fourier(c)

    def coefficients(self, f):
        """The coefficients of the vector field f(X), given at the points of this curve, over the same labels."""
        n = 4 * len(self.c) + 4
        return Fourier.fit(f(self.point(2 * pi * np.arange(n) / n)), len(self.c) // 2)

    def side(self, background, side, order):
        """The Side 1 (solid) or 2 (fluid), its mesh fitted to this curve."""
        mesh, D = universal_mesh(background, self, side, split_degree=order)
        facets = boundary_facets(mesh, D)[0]
        return Side(mesh, D, self, facets, facets)

    def follow(self, X, old):
        """For the points X: the distance to this curve, and the displacement of its closest point since old."""
        s = self.closest_parameter(X)
        Y = self.point(s)
        return np.linalg.norm(X - Y, axis=1), Y - old.point(s)


class MovingFSI:
    """The state is a list of the last two time levels, newest first; step() makes one step.

    gamma: Fourier curve at t = 0 (its labels are material); law: sigma(F), mu: the size of its stiffness (for
    tau_S and the skew stress); initial: a function of t (t = 0 and, with history=True, t = -dt) returning
    (v, F, u, curve) with CFs v, F on both sides of Gamma, u and a Fourier curve; f_S, f_F, g_D(X, Y), g_N(X, Y),
    g: CFs, which may contain the Parameter t.

    gravity: a force per mass on the solid. walls: the outer boundary with u = g (names); on the rest of it
    sigma_F n = g_out. tau_S: a number, or a function of alpha = a_0/dt. backgrounds: the two background meshes
    instead of maxh and box; None in place of one of them leaves out that side (the solid with free Gamma, the
    fluid with u = 0 on a Gamma at rest). feet=3: the particle paths from three old velocities, an order higher
    (F and the curve drift apart more slowly; experimental)."""

    def __init__(self, gamma, law, mu, *, dt, maxh=None, box=None, initial, orders=(3, 2), rho_S=1.0, rho_F=1.0, mu_F=1.0,
                 tau_S=None, tau_F=None, f_S=None, f_F=None, g_D=None, g_N=None, g=None, g_out=None, walls=".*", gravity=None,
                 t=None, history=False, reach=0.3, backgrounds=None, feet=2):
        zero = CF((0, 0))
        self.law, self.mu, self.dt, self.orders = law, mu, dt, orders
        self.rho_S, self.rho_F, self.mu_F, self.reach = rho_S, rho_F, mu_F, reach
        self.tau_S, self.tau_F = tau_S, mu_F if tau_F is None else tau_F
        self.f_S, self.f_F, self.g, self.g_out, self.gravity = (zero if f is None else f for f in (f_S, f_F, g, g_out, gravity))
        self.walls, self.feet = walls, feet
        self.g_D, self.g_N, self.t = g_D, g_N, Parameter(0.0) if t is None else t
        h = maxh if isinstance(maxh, tuple) else (maxh, maxh)
        self.backgrounds = backgrounds or [equilateral_mesh(*box, h[0]), equilateral_mesh(*box, h[1])]
        self.time, self.steps, self.levels = 0.0, 0, []
        for j in range(2 if history else 1):
            self.t.Set(-j * dt)
            v, F, u, curve = initial(-j * dt)
            S = dict(curve=curve, V=0 * curve.c)
            S["solid"], S["fluid"] = solid, fluid = self.fit(curve)
            if solid:
                gv = CF((v[0].Diff(x), v[0].Diff(y), v[1].Diff(x), v[1].Diff(y)), dims=(2, 2))
                P = _project(solid.mesh, orders[0], gv * F)
                at = lambda X: np.asarray(v(self.backgrounds[0](X[:, 0].copy(), X[:, 1].copy()))).reshape(-1, 2)
                S.update(V=curve.coefficients(at), v=_project(solid.mesh, orders[0], v), F=_project(solid.mesh, orders[0], F), P=P)
            if fluid:
                S["u"] = _project(fluid.mesh, orders[1], u)
            self.levels.append(S)
        self.t.Set(0.0)

    def fit(self, curve):
        return [None if b is None else curve.side(b, i, k) for b, i, k in zip(self.backgrounds, (1, 2), self.orders)]

    def step(self):
        p = min(len(self.levels), 2)
        L = self.levels[:p]
        a0, a = BDF[p]
        c, e, al = [q / a0 for q in a], EXTRAPOLATE[p], a0 / self.dt
        self.time += self.dt
        self.steps += 1
        self.t.Set(self.time)
        gamma = L[0]["curve"]
        zh = sum(q * S["curve"].c for q, S in zip(c, L))
        curve = gamma.like(zh + sum(q * S["V"] for q, S in zip(e, L)) / al)
        solid, fluid = self.fit(curve) if self.backgrounds[0] else (None, L[0]["fluid"])
        k1, k2 = self.orders

        old = lambda name, side, order, weights, shifts: _sum(weights, [
            _carried(S[name], S["solid" if side is solid else "fluid"], side, order, d) for S, d in zip(L, shifts)])
        history = {}
        if solid:                                              # the old solid along the particles
            paths = self._paths(solid)
            hv, Fh, Fs = old("v", solid, k1, c, paths), old("F", solid, k1, c, paths), old("P", solid, k1, e, paths)
            Fs.vec.data *= 1 / al                              # Fs.vec.data = Fh.vec + 1/al * Fs.vec would alias
            Fs.vec.data += Fh.vec
            history.update(hv=hv, Fh=Fh, Fs=Fs)
        if fluid:                                              # the old fluid along the grid motion
            motion = [self._motion(fluid.mesh, curve, S["curve"]) for S in L]
            history.update(hu=old("u", fluid, k2, c, motion), us=old("u", fluid, k2, e, motion),
                           w=_sum([al * q for q in c], motion))

        sol = self._solve(solid, fluid, al, **history)
        new = dict(curve=curve, V=0 * curve.c, solid=solid, fluid=fluid, solution=sol)
        if solid:
            L_h = sol["L"]
            V = curve.coefficients(lambda X: on_gamma(X, solid.D, sol["vhat"], L_h, solid.facets))
            F = Inv(Id(2) - _matrix(L_h) / al) * _matrix(Fh)
            new.update(curve=gamma.like(zh + V / al), V=V, v=sol["v"], F=_project(solid.mesh, k1, F, solid.D),
                       P=_project(solid.mesh, k1, _matrix(L_h) * F, solid.D))
        if fluid:
            new["u"] = sol["u"]
        for S in L:
            S.pop("solution", None)
        self.levels = [new] + self.levels[:max(self.feet, 2) - 1]
        return new

    def _paths(self, side):
        """d_j on the new solid mesh: x - d_j(x) is where the particle that is at x now was at t_{n-j}. From the
        velocities of the old levels alone: integrals of the polynomial in time through them."""
        L, dt = self.levels[:self.feet], self.dt
        vel = [lambda X, S=S: values(S["v"], S["solid"].D, X, S["solid"].facets) for S in L]
        # y_{j} = y_{j-1} - dt sum_i rows[j][i] v_i(y_i)
        rows = {1: ((1,),), 2: ((3 / 2, -1 / 2), (1 / 2, 1 / 2)),
                3: ((23 / 12, -16 / 12, 5 / 12), (5 / 12, 8 / 12, -1 / 12), (-1 / 12, 8 / 12, 5 / 12))}[len(L)]

        def feet(X):
            v0 = vel[0](X - dt * vel[0](X)) if len(L) > 1 else vel[0](X)
            Y = [X - (j + 1) * dt * v0 for j in range(len(L))]
            for _ in range(5):
                v, last = [f(y) for f, y in zip(vel, Y)], X
                for j, row in enumerate(rows):
                    Y[j] = last = last - dt * sum(q * vi for q, vi in zip(row, v))
            return [X - y for y in Y[:2]]
        return _interpolate(side.mesh, side.D, self.orders[0] + 1, feet, min(len(L), 2))

    def _motion(self, mesh, new, old):
        """The displacement from the old Gamma to the new one, faded out at the distance reach: P_1, continuous."""
        d = GridFunction(H1(mesh, order=1)**2)
        if new is old:
            return d
        X = np.array([v.point for v in mesh.vertices])
        distance, move = new.follow(X, old)
        r = distance / self.reach
        lo, hi = X.min(axis=0), X.max(axis=0)
        fade = np.where(r < 1, 1 - r**3 * (10 - 15 * r + 6 * r**2), 0) * ((X > lo + 1e-10) & (X < hi - 1e-10)).all(axis=1)
        for i in range(2):
            d.components[i].vec.FV().NumPy()[:len(X)] = fade * move[:, i]
        return d

    def _solve(self, solid, fluid, al, hv=None, Fh=None, Fs=None, hu=None, us=None, w=None):
        k1, k2 = self.orders
        # T = sigma on the elements at Gamma_h as a plain P_{k+1}: an exact copy, much cheaper to evaluate on the
        # paths than the stress with its bubbles
        P = lambda m, k, on: restrict(MatrixValued(L2(m, order=k + 1), dim=2), on)
        if solid:
            p1, C1 = _paths_to_gamma(solid, k1), _at_gamma(solid)
            sp1, top1 = spaces(solid.mesh, k1, "none", solid.D)
            fes = fes1 = sp1 * P(solid.mesh, k1, solid.D) * P(solid.mesh, k1, C1)          # 8 components
        if fluid:
            p2, C2 = _paths_to_gamma(fluid, k2), _at_gamma(fluid)
            sp2, top2 = spaces(fluid.mesh, k2, self.walls, fluid.D, split=True)
            fes = fes2 = sp2 * P(fluid.mesh, k2, C2)                                       # 9
        if solid and fluid:
            I = pair(*(_restricted(p, side.coupled) for p, side in ((p1, solid), (p2, fluid))))
            dI = [I.ds(side=i, bonus_intorder=4) for i in (1, 2)]
            fes = I.Space(fes1, fes2)
            lhs, rhs, gfu = I.BilinearForm(fes, condense=True), I.LinearForm(fes), I.GridFunction(fes)
        else:
            lhs, rhs, gfu = BilinearForm(fes, condense=True), LinearForm(fes), GridFunction(fes)
        trial, test = fes.TnT()
        first = S0 if solid else 0                                                         # the first fluid component
        n = specialcf.normal(2)
        own = _Compiled(lhs)                                                               # the terms of one side
        if solid:
            (sP, q1, q2, v, gam, vhat, L, T1), (tP, r1, r2, z, eta, muh, M, N1) = trial[:S0], test[:S0]
            sigma, tau = stress(sP, q1, q2), stress(tP, r1, r2)
            G0, A, b, rho, rules = self._law(solid.mesh, solid.D, al, Fh, Fs)
            tau_S = self.mu / al if self.tau_S is None else self.tau_S(al) if callable(self.tau_S) else self.tau_S
            dV, dS = dx(definedonelements=solid.D, intrules=rules), dx(element_boundary=True, definedonelements=solid.D)
            flux = sigma * n - tau_S * (v - vhat)
            own += (InnerProduct(L, tau) - InnerProduct(grad(v), tau)) * dx(definedonelements=solid.D)
            own += (v - vhat) * (tau * n) * dS
            own += (InnerProduct(L, M) - (A * _vector(sigma)) * _vector(M) - gam * (b * _vector(M))) * dV
            rhs += G0 * _vector(M) * dV
            own += InnerProduct(sigma, skew(eta)) * dV
            own += (rho * al * v * z + InnerProduct(sigma, grad(z))) * dV - flux * z * dS
            rhs += (rho * (al * hv + self.gravity) + self.f_S) * z * dV
            own += flux * muh * interior_ds(solid.mesh, solid.D)
            own += InnerProduct(T1 - sigma, N1) * dx(definedonelements=C1)
            v_at, t1 = vhat.Transfer(p1, gradient=L), T1.Extrapolate(p1.target) * p1.target_normal - tau_S * (v - vhat)
            if solid.held is not None:
                own += v_at * muh * boundary_ds(solid.mesh, solid.D, solid.held)
            if not fluid:                                      # sigma_S n = 0
                own += t1 * muh * boundary_ds(solid.mesh, solid.D, solid.coupled)

        if fluid:
            nu, tau_F, rF, m2, D2 = self.mu_F, self.tau_F, self.rho_F, fluid.mesh, fluid.D
            fl, ft, T2, N2 = trial[first:-1], test[first:-1], trial[-1], test[-1]
            u, uhat, z, muh2 = fl[3], fl[5], ft[3], ft[5]
            dV = dx(definedonelements=D2, bonus_intorder=k2)
            dS = dx(element_boundary=True, definedonelements=D2, bonus_intorder=k2)
            flux = hdg_rows(own, rhs, fl, ft, INF, nu, self.f_F, tau_F / nu, D2)
            wind = us - CF((w.components[0], w.components[1]))
            div_w = grad(w.components[0])[0] + grad(w.components[1])[1]
            own += rF * ((al + 0.5 * div_w) * u * z + 0.5 * (grad(u) * wind) * z - 0.5 * (grad(z) * wind) * u) * dV
            own += 0.5 * rF * (wind * n) * uhat * z * dS
            own += -0.5 * rF * (wind * n) * u * muh2 * interior_ds(m2, D2, bonus_intorder=k2)
            rhs += rF * al * hu * z * dV
            own += flux * muh2 * interior_ds(m2, D2)
            open_ = _outer(fluid) - m2.Boundaries(self.walls)
            if open_.Mask().NumSet():                          # sigma_F n = g_out
                own += flux * muh2 * boundary_ds(m2, D2, open_)
                rhs += self.g_out * muh2 * boundary_ds(m2, D2, open_, bonus_intorder=2)
            own += InnerProduct(T2 - stress(*fl[:3]), N2) * dx(definedonelements=C2)
            u_at = uhat.Transfer(p2, gradient=compliance(T2, INF, nu) + skew(fl[4]))
            held = fluid.held if solid else fluid.facets
            if held is not None:
                own += u_at * muh2 * boundary_ds(m2, D2, held)
        if solid and fluid:
            # Gamma_h^1, tractions at xbar:  sigma_S n - sigma_F n = g_N
            t2 = T2.Extrapolate(p1.target) * p1.target_normal + tau_F * (u.Extrapolate() - uhat.Extrapolate())
            lhs += ((t1 - t2) * muh).Compile() * dI[0]
            if self.g_N is not None:
                rhs += self.g_N(*p1.target) * p1.target_normal * muh * dI[0]
            # Gamma_h^2, velocities at xbar:  v - u = g_D
            lhs += ((v_at - u_at) * muh2).Compile() * dI[1]
            if self.g_D is not None:
                rhs += self.g_D(*p2.target) * muh2 * dI[1]

        free = fes.FreeDofs(True)
        if solid:
            _clear_unused(free, sp1.Range(1), top1, 0)
        if fluid:
            gfu.components[first + 5].Set(self.g, BND, definedon=fluid.mesh.Boundaries(self.walls))
            _clear_unused(free, sp2.Range(1), top2, fes1.ndof if solid else 0)
        lhs.Assemble(), rhs.Assemble()
        f = rhs.vec.CreateVector()
        f.data = rhs.vec - lhs.mat * gfu.vec
        inverse = lhs.mat.Inverse(free, inverse="umfpack")
        one = IdentityMatrix(len(f))
        gfu.vec.data += lhs.harmonic_extension * gfu.vec
        gfu.vec.data += (one + lhs.harmonic_extension) @ (inverse + lhs.inner_solve) @ (one + lhs.harmonic_extension_trans) * f

        out = dict(gfu=gfu)
        if solid:
            c = gfu.components
            out.update(sigma_S=stress(*c[:3]), v=c[3], vhat=c[5], L=c[6])
        if fluid:
            c = gfu.components[first:]
            sigma_F = stress(*c[:3])
            traction = SideEval(c[8], p2.target, m2, D2) * p2.target_normal + tau_F * (c[3] - c[5])
            out.update(sigma_F=sigma_F, u=c[3], gamma_F=c[4], uhat=c[5], p=-0.5 * Trace(sigma_F), traction=traction, paths_F=p2)
        return out

    def _law(self, mesh, D, al, Fh, Fs):
        """grad v = G_0 + A sigma + b gamma at F* (the matrices as vectors 11, 12, 21, 22), rho_S/J, and the
        integration rules at whose points these coefficients are given.

        F = (I + l) F* to first order: sigma = sigma* + d(l), l = D + S(g), D symmetric, and grad v =
        alpha (I - H + H l), H = F_h F*^{-1}. D is eliminated by the 3 x 3 system of the symmetric part. The skew
        part of sigma_h is zero only weakly; it gets the compliance alpha/(2 mu)."""
        F = CF(tuple(Fs[i, j] for i in (0, 1) for j in (0, 1)), dims=(2, 2)).MakeVariable()
        s = self.law(F)
        E = [CF(m, dims=(2, 2)) for m in ((1, 0, 0, 0), (0, 1, 1, 0), (0, 0, 0, 1), (0, 1, -1, 0))]
        rules, on, (Fsq, Fhq, sq, d0, d1, d2, d3) = _at_quadrature_points(
            mesh, D, 2 * self.orders[0] + 6, [F, Fh, s] + [s.Diff(F, l * F) for l in E])
        sym = lambda q: np.stack((q[:, 0], 0.5 * (q[:, 1] + q[:, 2]), q[:, 3]), axis=1)
        P = np.array([[1, 0, 0, 0], [0, .5, .5, 0], [0, 0, 0, 1]])                    # sym as a matrix
        U = np.array([[1, 0, 0], [0, 1, 0], [0, 1, 0], [0, 0, 1.0]])                  # and back
        K = np.linalg.inv(np.stack([sym(d) for d in (d0, d1, d2)], axis=2))
        H = np.linalg.solve(Fsq.reshape(-1, 2, 2).swapaxes(1, 2), Fhq.reshape(-1, 2, 2).swapaxes(1, 2)).swapaxes(1, 2)
        H4 = np.einsum("nij,kl->nikjl", H, np.eye(2)).reshape(-1, 4, 4)               # q -> H q on vectors
        G0 = al * (np.array([1, 0, 0, 1]) - H.reshape(-1, 4) - np.einsum("nij,jk,nkl,nl->ni", H4, U, K, sym(sq)))
        b = np.einsum("nij,nj->ni", H4, np.array([0, 1, -1, 0]) - np.einsum("jk,nkl,nl->nj", U, K, sym(d3)))
        A = al * (np.einsum("nij,jk,nkl,lm->nim", H4, U, K, P) + (np.eye(4) - U @ P) / (2 * self.mu))
        rho = self.rho_S / np.linalg.det(Fsq.reshape(-1, 2, 2))
        return CF(tuple(map(on, G0.T))), CF(tuple(map(on, A.reshape(-1, 16).T)), dims=(4, 4)), CF(tuple(map(on, b.T))), on(rho), rules

    def diagnostics(self, energy=None):
        """Time, area of the solid, kinetic energy of solid and fluid, elastic energy; energy(F) per volume at rest.
        For both sides present and a closed smooth curve (Fourier)."""
        S = self.levels[0]
        (m1, D1), (m2, D2) = S["solid"][:2], S["fluid"][:2]
        F = _matrix(S["F"])
        on1, on2 = dx(definedonelements=D1, bonus_intorder=4), dx(definedonelements=D2)
        W = 0 if energy is None else Integrate(energy(F) / Det(F) * on1, m1)
        return (self.time, S["curve"].area(), Integrate(self.rho_S / 2 * S["v"] * S["v"] / Det(F) * on1, m1),
                Integrate(self.rho_F / 2 * S["u"] * S["u"] * on2, m2), W)

    def load(self):
        """The force of the fluid on Gamma (all of it, held parts too): the integral of sigma_F n over Gamma."""
        side, sol = self.levels[0]["fluid"], self.levels[0]["solution"]
        n, p = specialcf.normal(2), sol["paths_F"]
        along = CF((-n[1], n[0]))
        stretch = Norm(along + p.grad_d * along)               # length on Gamma per length on Gamma_h
        q = FacetFESpace(side.mesh, order=0).TestFunction()
        out = []
        for i in (0, 1):
            f = LinearForm(q.space)
            f += sol["traction"][i] * stretch * q * boundary_ds(side.mesh, side.D, side.facets, bonus_intorder=6)
            f.Assemble()
            out.append(sum(f.vec))
        return out


class _Compiled:
    """A BilinearForm whose integrands are compiled as they are added: common parts (the coefficients of the law,
    the bubbles) are evaluated once per point and not once per pair of components, about 5 times faster."""

    def __init__(self, form):
        self.form = form

    def __iadd__(self, integrals):
        self.form += integrals.Compile()
        return self


def _paths_to_gamma(side, k):
    return transfer_paths(side.mesh, side.gamma, side.D, order=k + 4, facets=side.facets)


def _restricted(path, facets):
    """The path on some of its facets only."""
    path = copy(path)
    path.facets = facet_set(path.mesh, facets)
    return path


def _outer(side):
    """The boundary of the mesh without Gamma_h."""
    mesh = side.mesh
    return mesh.Boundaries(".*") - side.facets if isinstance(side.facets, Region) else mesh.Boundaries(".*")


def _matrix(gf):
    return gf if len(gf.dims) == 2 else CF(tuple(gf[i] for i in range(4)), dims=(2, 2))


def _vector(q):
    return CF((q[0, 0], q[0, 1], q[1, 0], q[1, 1]))


def _at_quadrature_points(mesh, D, order, functions):
    """The rules of the given order; on(values), the CF with these values at the points in D (0 elsewhere), for
    forms with intrules=rules; the values of the functions there, (n, dim) each."""
    irs = IntegrationRuleSpace(mesh, order=order)
    rules = irs.GetIntegrationRules()
    points = mesh.MapToAllElements(rules, VOL)
    inside = np.array(list(D), dtype=bool)[points["nr"]]
    dofs = np.array([list(irs.GetDofNrs(el)) for el in mesh.Elements(VOL)]).ravel()[inside]

    def on(values):
        g = GridFunction(irs)
        g.vec.FV().NumPy()[dofs] = values
        return g
    points = points[inside]
    return rules, on, [np.asarray(f(points)).reshape(len(points), -1) for f in functions]


def _at_gamma(side):
    """The elements of the Side with a face on Gamma_h."""
    mesh, D, faces = side.mesh, side.D, facet_set(side.mesh, side.facets)
    on = BitArray(mesh.ne)
    on.Clear()
    for f in mesh.facets:
        if faces[f.nr]:
            for e in f.elements:
                if D[e.nr]:
                    on.Set(e.nr)
    return on


def _project(mesh, order, f, D=None):
    """The L2 projection on P_k(K); on D only if given (0 elsewhere)."""
    V = MatrixValued(L2(mesh, order=order), dim=2) if f.dim == 4 else VectorL2(mesh, order=order)
    gf = GridFunction(V)
    if D is None:
        gf.Set(f, bonus_intorder=4)
    else:
        gf.Set(f, definedonelements=D, bonus_intorder=4)
    return gf


def _sum(weights, fields):
    out = GridFunction(fields[0].space)
    for w, f in zip(weights, fields):
        out.vec.data += w * f.vec
    return out


def _carried(old, old_side, side, order, shift):
    V = VectorL2(side.mesh, order=order) if old.dim == 2 else MatrixValued(L2(side.mesh, order=order), dim=2)
    gf = GridFunction(V)
    carry(old, old_side.D, gf, side.D, "polynomial", shift=shift, facets=old_side.facets)
    return gf


def _interpolate(mesh, D, order, f, count):
    """count vector GridFunctions of degree order on the elements D from f(X), a list of values at points X (n, 2)."""
    rules, on_points, (X,) = _at_quadrature_points(mesh, D, 2 * order, [CF((x, y))])
    elements = [el for el in mesh.Elements(VOL) if D[el.nr]]
    out = []
    for d in f(X):
        g = [on_points(d[:, i]) for i in (0, 1)]
        V = VectorL2(mesh, order=order)
        p, q = V.TnT()
        dV = dx(definedonelements=D, intrules=rules)
        M, r = BilinearForm(p * q * dV, diagonal=False), LinearForm(CF(tuple(g)) * q * dV)
        on = BitArray(V.ndof)
        on.Clear()
        for el in elements:
            for k in V.GetDofNrs(el):
                on.Set(k)
        M.Assemble(), r.Assemble()
        gf = GridFunction(V)
        gf.vec.data = M.mat.Inverse(on, inverse="sparsecholesky") * r.vec
        out.append(gf)
    assert len(out) == count
    return out


def _clear_unused(free, component, top, offset):
    for i, d in enumerate(component):
        if not top[i]:
            free.Clear(offset + d)


def manufactured(law, mu_F, *, rho_S=1.0, rho_F=1.0, box=1.7, modes=16):
    """A smooth exact solution on a flower that is strained, turned and moved: the displacement (in current
    coordinates) and the fluid velocity are given, the rest follows. Keyword arguments for MovingFSI (all but dt,
    maxh), and exact = (v, F, sigma_S, u, p) as CFs with the Parameter t in the dictionary."""
    t = Parameter(0.0)
    d = CF((0.1 * sin(1.1 * x + 0.7 * y + t) + 0.3 * sin(t), 0.1 * cos(0.9 * x - 1.2 * y - t) - 0.2 * t * x))
    psi = 0.5 * (sin(1.3 * x + 0.4 + t) * cos(1.1 * y - 0.3) + 0.3 * exp(0.5 * x - 0.7 * y) * cos(2 * t))
    u, p = CF((psi.Diff(y), -psi.Diff(x))), cos(1.2 * x - 0.8 * y + t)
    dt_ = lambda q: CF(tuple(q[i].Diff(t) for i in (0, 1)))
    grad_ = lambda q: CF((q[0].Diff(x), q[0].Diff(y), q[1].Diff(x), q[1].Diff(y)), dims=(2, 2))
    div_ = lambda s: CF((s[0, 0].Diff(x) + s[0, 1].Diff(y), s[1, 0].Diff(x) + s[1, 1].Diff(y)))
    F = _inverse(Id(2) - grad_(d))                                # x = X + d(x, t)
    v = F * dt_(d)                                                # v = d_t d + (grad d) v
    sS, sF = law(F), mu_F * (grad_(u) + grad_(u).trans) - p * Id(2)
    f_S = rho_S / Det(F) * (dt_(v) + grad_(v) * v) - div_(sS)
    f_F = rho_F * (dt_(u) + grad_(u) * u) - div_(sF)

    s = 2 * pi * np.arange(8 * modes) / (8 * modes)
    X = (1 + 0.1 * np.cos(5 * s))[:, None] * np.column_stack((np.cos(s), np.sin(s)))

    def curve(time):
        Y = X.copy()
        for _ in range(80):
            a, b = Y.T
            Y = X + np.column_stack((0.1 * np.sin(1.1 * a + 0.7 * b + time) + 0.3 * np.sin(time),
                                     0.1 * np.cos(0.9 * a - 1.2 * b - time) - 0.2 * time * a))
        return Fourier(Fourier.fit(Y, modes))
    at = lambda q: lambda X, Y: q.Replace({x: X, y: Y})
    return dict(gamma=curve(0.0), law=law, box=((-box, -box), (box, box)), rho_S=rho_S, rho_F=rho_F, mu_F=mu_F,
                f_S=f_S.Compile(), f_F=f_F.Compile(), g_D=at(v - u), g_N=at(sS - sF), g=u, t=t, history=True,
                initial=lambda time: (v, F, u, curve(time)), exact=(v, F, sS, u, p), curve=curve)


def _inverse(A):
    return CF((A[1, 1], -A[0, 1], -A[1, 0], A[0, 0]), dims=(2, 2)) / (A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0])


def errors(S, exact, curve):
    """Relative L2 errors of v, F, sigma_S in the solid and u, sigma_F + p I, p in the fluid; distance of Gamma."""
    now = S.levels[0]
    sol, (v, F, sS, u, p) = now["solution"], exact
    gu = CF((u[0].Diff(x), u[0].Diff(y), u[1].Diff(x), u[1].Diff(y)), dims=(2, 2))
    dev = lambda q: q - 0.5 * Trace(q) * Id(2)
    out = []
    for (mesh, D, *_), pairs in ((now["solid"], ((now["v"], v), (_matrix(now["F"]), F), (sol["sigma_S"], sS))),
                             (now["fluid"], ((now["u"], u), (dev(sol["sigma_F"]), S.mu_F * (gu + gu.trans)), (sol["p"], p)))):
        for a, b in pairs:
            l2 = lambda q: Integrate((InnerProduct(q, q) if q.dim > 1 else q * q) * dx(definedonelements=D, bonus_intorder=4), mesh)
            out.append(sqrt(l2(a - b) / l2(b)))
    s = np.linspace(0, 2 * pi, 200)
    return out + [np.linalg.norm(now["curve"].point(s) - curve(S.time).point(s), axis=1).max()]
