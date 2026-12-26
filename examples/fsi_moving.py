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
over the intersections of the meshes and projected on polynomials before they enter the law. Not covered:
corners of Gamma, contact, 3D. No proof.
"""

from math import log2, pi

import numpy as np
from ngsolve import *
from ngsolve.comp import IntegrationRuleSpace

from component_bc import INF
from elasticity import compliance, free_dofs, hdg_rows, skew, spaces, stress
from ngstpm import (ParametricCurve, boundary_facets, carry, equilateral_mesh, interior_ds, on_gamma, pair, restrict, transfer_paths,
                    universal_mesh, values)

S0 = 8                                              # the first fluid component
BDF = {1: (1.0, (1.0,)), 2: (1.5, (2.0, -0.5))}
EXTRAPOLATE = {1: (1.0,), 2: (2.0, -1.0)}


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


class MovingFSI:
    """The state is a list of the last two time levels, newest first; step() makes one step.

    gamma: Fourier curve at t = 0 (its labels are material); law: sigma(F), mu: the size of its stiffness (for
    tau_S and the skew stress); initial: a function of t (t = 0 and, with history=True, t = -dt) returning
    (v, F, u, curve) with CFs v, F on both sides of Gamma, u and a Fourier curve; f_S, f_F, g_D(X, Y), g_N(X, Y),
    g: CFs, which may contain the Parameter t."""

    def __init__(self, gamma, law, mu, *, dt, maxh, box, initial, orders=(3, 2), rho_S=1.0, rho_F=1.0, mu_F=1.0, tau_S=None,
                 tau_F=None, f_S=None, f_F=None, g_D=None, g_N=None, g=None, t=None, history=False, modes=None, reach=0.3,
                 backgrounds=None):
        zero = CF((0, 0))
        self.law, self.mu, self.dt, self.orders, self.box = law, mu, dt, orders, box
        self.rho_S, self.rho_F, self.mu_F, self.reach = rho_S, rho_F, mu_F, reach
        self.tau_S, self.tau_F = tau_S, mu_F if tau_F is None else tau_F
        self.f_S, self.f_F, self.g = (zero if f is None else f for f in (f_S, f_F, g))
        self.g_D, self.g_N, self.t = g_D, g_N, Parameter(0.0) if t is None else t
        self.M = len(gamma.c) // 2 if modes is None else modes
        self.s = 2 * pi * np.arange(8 * self.M + 8) / (8 * self.M + 8)
        h = maxh if isinstance(maxh, tuple) else (maxh, maxh)
        self.backgrounds = backgrounds or [equilateral_mesh(*box, h[0]), equilateral_mesh(*box, h[1])]
        self.time, self.steps, self.levels = 0.0, 0, []
        for j in range(2 if history else 1):
            self.t.Set(-j * dt)
            v, F, u, curve = initial(-j * dt)
            (m1, D1), (m2, D2) = self.fit(curve)
            k1, k2 = orders
            gv = CF((v[0].Diff(x), v[0].Diff(y), v[1].Diff(x), v[1].Diff(y)), dims=(2, 2))
            V = Fourier.fit(np.array([v(m1(*p)) for p in curve.point(self.s)]), self.M)
            self.levels.append(dict(curve=curve, V=V, solid=(m1, D1), fluid=(m2, D2), v=_project(m1, k1, v),
                                    F=_project(m1, k1, F), P=_project(m1, k1, gv * F), u=_project(m2, k2, u)))
        self.t.Set(0.0)

    def fit(self, curve):
        return [universal_mesh(b, curve, side, split_degree=k) for b, side, k in zip(self.backgrounds, (1, 2), self.orders)]

    def step(self):
        L = self.levels
        p = len(L)
        a0, a = BDF[p]
        c, e, al = [q / a0 for q in a], EXTRAPOLATE[p], a0 / self.dt
        self.time += self.dt
        self.steps += 1
        self.t.Set(self.time)
        zh = sum(q * S["curve"].c for q, S in zip(c, L))
        curve = Fourier(zh + sum(q * S["V"] for q, S in zip(e, L)) / al)
        (m1, D1), (m2, D2) = self.fit(curve)
        k1, k2 = self.orders

        # the old solid along the particles
        old = lambda name, order, dim, weights, shifts, D, side: _sum(weights, [
            _carried(S[name], S[side][1], D, order, dim, d) for S, d in zip(L, shifts)])
        paths = self._paths(m1, D1)
        hv = old("v", k1, 2, c, paths, (m1, D1), "solid")
        Fh = old("F", k1, 4, c, paths, (m1, D1), "solid")
        Fs = old("P", k1, 4, e, paths, (m1, D1), "solid")
        Fs.vec.data *= 1 / al                          # Fs.vec.data = Fh.vec + 1/al * Fs.vec would alias
        Fs.vec.data += Fh.vec
        # the old fluid along the grid motion
        motion = [self._motion(m2, D2, curve, S["curve"]) for S in L]
        w = _sum([al * q for q in c], motion)
        hu = old("u", k2, 2, c, motion, (m2, D2), "fluid")
        us = old("u", k2, 2, e, motion, (m2, D2), "fluid")

        sol = self._solve(curve, (m1, D1), (m2, D2), al, hv, Fh, Fs, hu, us, w)
        Lh, v, vhat, u = sol["L"], sol["v"], sol["vhat"], sol["u"]
        V = Fourier.fit(on_gamma(curve.point(self.s), D1, vhat, Lh), self.M)
        F = Inv(Id(2) - _matrix(Lh) / al) * _matrix(Fh)
        new = dict(curve=Fourier(zh + V / al), V=V, solid=(m1, D1), fluid=(m2, D2), v=v, u=u,
                   F=_project(m1, k1, F, D1), P=_project(m1, k1, _matrix(Lh) * F, D1), solution=sol)
        for S in L:
            S.pop("solution", None)
        self.levels = [new] + L[:1]
        return new

    def _paths(self, mesh, D):
        """d_j on the new solid mesh: x - d_j(x) is where the particle that is at x now was at t_{n-j}. From the
        velocities of the old levels (Adams-Bashforth for the last step, trapezoidal rule for the one before)."""
        L, dt = self.levels, self.dt
        vel = [lambda X, S=S: values(S["v"], S["solid"][1], X) for S in L]

        def feet(X):
            Y = [X - (j + 1) * dt * vel[0](X) for j in range(len(L))]
            for _ in range(5):
                v = [f(y) for f, y in zip(vel, Y)]
                Y = [X - dt * v[0]] if len(L) == 1 else [X - dt * (1.5 * v[0] - 0.5 * v[1])]
                if len(L) == 2:
                    Y.append(Y[0] - 0.5 * dt * (v[0] + v[1]))
            return [X - y for y in Y]
        return _interpolate(mesh, D, self.orders[0] + 1, feet, len(L))

    def _motion(self, mesh, D, new, old):
        """The displacement from the old Gamma to the new one, faded out at the distance reach: P_1, continuous."""
        d = GridFunction(H1(mesh, order=1)**2)
        X = np.array([v.point for v in mesh.vertices])
        s = new.closest_parameter(X)
        Y = new.point(s)
        r = np.linalg.norm(X - Y, axis=1) / self.reach
        lo, hi = np.array(self.box)
        fade = np.where(r < 1, 1 - r**3 * (10 - 15 * r + 6 * r**2), 0) * ((X > lo + 1e-10) & (X < hi - 1e-10)).all(axis=1)
        for i in range(2):
            d.components[i].vec.FV().NumPy()[:len(X)] = fade * (Y - old.point(s))[:, i]
        return d

    def _solve(self, curve, side1, side2, al, hv, Fh, Fs, hu, us, w):
        (m1, D1), (m2, D2) = side1, side2
        k1, k2 = self.orders
        p1, p2 = (transfer_paths(m, curve, D, order=k + 4) for m, D, k in ((m1, D1, k1), (m2, D2, k2)))
        I = pair(p1, p2)
        dI = [I.ds(side=i, bonus_intorder=4) for i in (1, 2)]
        sp1, top1 = spaces(m1, k1, "none", D1)
        sp2, top2 = spaces(m2, k2, ".*", D2, split=True)
        # T_i = sigma_i on the elements at Gamma_h^i as a plain P_{k+1}: an exact copy, much cheaper to evaluate
        # on the paths than the stress with its bubbles
        C1, C2 = _at_gamma(m1, D1), _at_gamma(m2, D2)
        P = lambda m, k, on: restrict(MatrixValued(L2(m, order=k + 1), dim=2), on)
        fes1, fes2 = sp1 * P(m1, k1, D1) * P(m1, k1, C1), sp2 * P(m2, k2, C2)         # 8 and 9 components
        fes = I.Space(fes1, fes2)
        trial, test = fes.TnT()
        lhs, rhs = I.BilinearForm(fes, condense=True), I.LinearForm(fes)
        n = specialcf.normal(2)

        # solid
        (sP, q1, q2, v, gam, vhat, L, T1), (tP, r1, r2, z, eta, muh, M, N1) = trial[:S0], test[:S0]
        sigma, tau = stress(sP, q1, q2), stress(tP, r1, r2)
        G0, A, b, rho, rules = self._law(m1, D1, al, Fh, Fs)
        tau_S = self.mu / al if self.tau_S is None else self.tau_S
        dV, dS = dx(definedonelements=D1, intrules=rules), dx(element_boundary=True, definedonelements=D1)
        flux = sigma * n - tau_S * (v - vhat)
        lhs += (InnerProduct(L, tau) - InnerProduct(grad(v), tau)) * dV + (v - vhat) * (tau * n) * dS
        lhs += (InnerProduct(L, M) - (A * _vector(sigma)) * _vector(M) - gam * (b * _vector(M))) * dV
        rhs += G0 * _vector(M) * dV
        lhs += InnerProduct(sigma, skew(eta)) * dV
        lhs += (rho * al * v * z + InnerProduct(sigma, grad(z))) * dV - flux * z * dS
        rhs += (rho * al * hv + self.f_S) * z * dV
        lhs += flux * muh * interior_ds(m1, D1)

        # fluid
        nu, tau_F, rF = self.mu_F, self.tau_F, self.rho_F
        fl, ft, T2, N2 = trial[S0:-1], test[S0:-1], trial[-1], test[-1]
        u, uhat, z, muh2 = fl[3], fl[5], ft[3], ft[5]
        dV = dx(definedonelements=D2, bonus_intorder=k2)
        dS = dx(element_boundary=True, definedonelements=D2, bonus_intorder=k2)
        flux = hdg_rows(lhs, rhs, fl, ft, INF, nu, self.f_F, tau_F / nu, D2)
        wind = us - CF((w.components[0], w.components[1]))
        div_w = grad(w.components[0])[0] + grad(w.components[1])[1]
        lhs += rF * ((al + 0.5 * div_w) * u * z + 0.5 * (grad(u) * wind) * z - 0.5 * (grad(z) * wind) * u) * dV
        lhs += 0.5 * rF * (wind * n) * uhat * z * dS
        lhs += -0.5 * rF * (wind * n) * u * muh2 * interior_ds(m2, D2, bonus_intorder=k2)
        rhs += rF * al * hu * z * dV
        lhs += flux * muh2 * interior_ds(m2, D2)

        # Gamma_h^1, tractions at xbar:  sigma_S n - sigma_F n = g_N
        xbar, nu1 = p1.target, p1.target_normal
        lhs += InnerProduct(T1 - sigma, N1) * dx(definedonelements=C1)
        lhs += InnerProduct(T2 - stress(*fl[:3]), N2) * dx(definedonelements=C2)
        t1 = T1.Extrapolate(xbar) * nu1 - tau_S * (v - vhat)
        t2 = T2.Extrapolate(xbar) * nu1 + tau_F * (u.Extrapolate() - uhat.Extrapolate())
        lhs += (t1 - t2) * muh * dI[0]
        if self.g_N is not None:
            rhs += self.g_N(*xbar) * nu1 * muh * dI[0]
        # Gamma_h^2, velocities at xbar:  v - u = g_D
        lhs += (vhat.Transfer(p1, gradient=L)
                - uhat.Transfer(p2, gradient=compliance(T2, INF, nu) + skew(fl[4]))) * muh2 * dI[1]
        if self.g_D is not None:
            rhs += self.g_D(*p2.target) * muh2 * dI[1]

        gfu = I.GridFunction(fes)
        gfu.components[S0 + 5].Set(self.g, BND, definedon=m2.Boundaries(".*"))
        free = fes.FreeDofs(True)
        _clear_unused(free, sp1.Range(1), top1, 0)
        _clear_unused(free, sp2.Range(1), top2, fes1.ndof)
        lhs.Assemble(), rhs.Assemble()
        f = rhs.vec.CreateVector()
        f.data = rhs.vec - lhs.mat * gfu.vec
        inverse = lhs.mat.Inverse(free, inverse="umfpack")
        one = IdentityMatrix(sum(s.ndof for s in fes.spaces))
        gfu.vec.data += lhs.harmonic_extension * gfu.vec
        gfu.vec.data += (one + lhs.harmonic_extension) @ (inverse + lhs.inner_solve) @ (one + lhs.harmonic_extension_trans) * f
        c = gfu.components
        return dict(gfu=gfu, sigma_S=stress(*c[:3]), v=c[3], vhat=c[5], L=c[6], sigma_F=stress(*c[S0:S0 + 3]), u=c[S0 + 3],
                    gamma_F=c[S0 + 4], uhat=c[S0 + 5], p=-0.5 * Trace(stress(*c[S0:S0 + 3])))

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
        """Time, area of the solid, kinetic energy of solid and fluid, elastic energy; energy(F) per volume at rest."""
        S = self.levels[0]
        (m1, D1), (m2, D2) = S["solid"], S["fluid"]
        F = _matrix(S["F"])
        on1, on2 = dx(definedonelements=D1, bonus_intorder=4), dx(definedonelements=D2)
        W = 0 if energy is None else Integrate(energy(F) / Det(F) * on1, m1)
        return (self.time, S["curve"].area(), Integrate(self.rho_S / 2 * S["v"] * S["v"] / Det(F) * on1, m1),
                Integrate(self.rho_F / 2 * S["u"] * S["u"] * on2, m2), W)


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


def _at_gamma(mesh, D):
    """The elements of D with a face on Gamma_h."""
    faces, _ = boundary_facets(mesh, D)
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


def _carried(old, D_old, new, order, dim, shift):
    mesh, D = new
    V = VectorL2(mesh, order=order) if dim == 2 else MatrixValued(L2(mesh, order=order), dim=2)
    gf = GridFunction(V)
    carry(old, D_old, gf, D, "polynomial", shift=shift)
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
    for (mesh, D), pairs in ((now["solid"], ((now["v"], v), (_matrix(now["F"]), F), (sol["sigma_S"], sS))),
                             (now["fluid"], ((now["u"], u), (dev(sol["sigma_F"]), S.mu_F * (gu + gu.trans)), (sol["p"], p)))):
        for a, b in pairs:
            l2 = lambda q: Integrate((InnerProduct(q, q) if q.dim > 1 else q * q) * dx(definedonelements=D, bonus_intorder=4), mesh)
            out.append(sqrt(l2(a - b) / l2(b)))
    s = np.linspace(0, 2 * pi, 200)
    return out + [np.linalg.norm(now["curve"].point(s) - curve(S.time).point(s), axis=1).max()]
