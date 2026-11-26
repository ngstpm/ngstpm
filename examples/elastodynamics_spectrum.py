"""Spectrum of the semi-discrete generators of elastodynamics.py (the preprint formulation,
unchanged): is the growth of the kidney march already in the operator, before time stepping?

Both forms are linear with zero data, M x' = -K x after the constraints are eliminated:

  Elastodynamics (Newmark): rho (eta'', v) + [static HDG and TPM rows](x) = 0, x = (sigma, eta,
      gamma, etahat). The rows of sigma, gamma, etahat (and the transferred trace on Gamma_h)
      have no time derivative; eliminating them leaves M eta'' = -S eta, S the Schur complement
      of K onto eta. First order: z = (eta, v), z' = J z, J = [[0, I], [-M^{-1} S, 0]];
      lambda^2 M x = -K x.
  VelocityStress (Crank-Nicolson): M y' = -K y, y = (sigma, v, omega, vhat), M = (A sigma, tau)
      + rho (v, w) + the path integral of A sigma in the row of vhat on Gamma_h (singular: the
      rows of omega and vhat are constraints; their infinite eigenvalues are dropped).

Eigenvalues by the Cayley transform G_s = (s - J)^{-1} (s + J), s = 2/dt, mu = (s + lambda)/
(s - lambda): |mu| > 1 iff Re lambda > 0, and lambda = s (mu - 1)/(mu + 1) exactly. G_s IS one step
of the steppers of elastodynamics.py with dt = 2/s (Newmark(1/4, 1/2) is the trapezoidal rule on
(eta, v); CN on M y' = -K y), so it is applied with their own factorization r.Ainv, and
log|mu|/dt is the growth rate per unit time of the march at that dt. ARPACK (which="LM") gives
the modes of largest |mu|; dense eigensolvers check small cases.

K is assembled from the bilinear forms of elastodynamics.py itself (VelocityStress.bilinear with
the condensation switched off), never rewritten here.
"""
import contextlib
import math

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from ngsolve import *

import elastodynamics as ed
from elasticity import compliance, free_dofs, stress
from elasticity_tpm import EXAMPLES, gamma_ds, prune
from ngstpm import boundary_facets, unfitted_domain

CASES = {"disk": "Example 2 (unfitted disk)", "kidney": "Example 3 (kidney)", "ex1": "Example 1 (fitted disk)"}
NUMPY_PHI = {                           # EXAMPLES for numpy arrays (plots)
    "disk": lambda X, Y: np.sqrt(X * X + Y * Y) - 1,
    "ex1": lambda X, Y: np.sqrt(X * X + Y * Y) - 1,
    "kidney": lambda X, Y: (2 * ((X + 0.5)**2 + Y * Y) - (X + 0.5))**2 - ((X + 0.5)**2 + Y * Y) + 0.1,
}
FORMS = {"displacement": ed.Elastodynamics, "velocity": ed.VelocityStress}


# ---- setting ---------------------------------------------------------------------------------
def setting(case, mesh, pruned):
    """phi, D, dirichlet for a stored mesh (as elasticity_tpm.domain, without remeshing)."""
    phi = EXAMPLES[CASES[case]]
    if case == "ex1":
        return phi, BitArray([el.index == 0 for el in mesh.Elements(VOL)]), "outer"
    D = unfitted_domain(mesh, phi)[0]
    return phi, (prune(mesh, phi, D) if pruned else D), ".*"


def build(form, mesh, k, dt, phi=None, D=None, dirichlet=".*", mat=None):
    """The stepper of elastodynamics.py with zero data (its r.Ainv is the Cayley solve)."""
    mat = ed.material() if mat is None else mat
    assert mat["b0"] == 0, "b0 couples the displacement into the velocity form"
    kw = dict(phi=phi, D=D, dirichlet=dirichlet) if phi is not None else dict(dirichlet=dirichlet)
    return FORMS[form](mesh, k, mat, CF((0, 0)), CF((0, 0)) * ed.t, dt, **kw)


@contextlib.contextmanager
def _uncondensed():
    """elastodynamics.BilinearForm without static condensation."""
    orig = ed.BilinearForm
    ed.BilinearForm = lambda *a, condense=False, **kw: orig(*a, **kw)
    try:
        yield
    finally:
        ed.BilinearForm = orig


def _scipy(mat):
    rows, cols, vals = mat.COO()
    return sp.csr_matrix((np.array(vals), (np.array(rows), np.array(cols))), shape=(mat.height, mat.width))


def matrices(r):
    """K, M (scipy, all dofs) of M x' = -K x (velocity) or lambda^2 M x = -K x (displacement)."""
    if isinstance(r, ed.VelocityStress):
        with _uncondensed():
            K = r.bilinear(0.0, 0.0)
        K.Assemble()
        return _scipy(K.mat), _scipy(r.H.mat) * (r.dt / 2)
    K = r.bilinear(False, 0.0)
    K.Assemble()
    return _scipy(K.mat), _scipy(r.M.mat)


def free_index(r):
    free = free_dofs(r.fes, r.top, False)
    return np.array([i for i in range(r.fes.ndof) if free[i]])


def eta_index(r):
    rng = r.fes.Range(3)
    free = r.fes.FreeDofs()
    return np.array([d for d in range(rng.start, rng.stop) if free[d]])


# ---- the Cayley step G_s ---------------------------------------------------------------------
class Cayley:
    """G_s = one step of r with s = 2/dt (C.G, a scipy LinearOperator on the state), the operator
    handed to ARPACK (C.op), and the map from a state eigenvector to the full dof vector x.

    Displacement: state (eta, v), C.op = G_s.
    Velocity: state y on the free dofs, Q = s (s M + K)^{-1} M (one CN solve), G_s = 2 Q - I.
    The constraints (rows of omega and vhat) are infinite eigenvalues: mu = -1 exactly, with
    Jordan chains, on the unit circle where they compete with the conservative modes. C.op =
    Q G_s instead, with eigenvalues q mu, q = s/(s - lambda): the infinite ones go to 0, |q mu| <= 1
    on the imaginary axis and > 1 for Re lambda > 0, |lambda| << s. lambda and mu are then
    recovered from the Rayleigh quotient of Q (exact for an eigenvector)."""

    def __init__(self, r):
        self.r, self.s = r, 2 / r.dt
        self.disp = not isinstance(r, ed.VelocityStress)
        self.ifree = free_index(r)
        self.ieta = eta_index(r)
        self.b, self.x, self.w = (r.gfu.vec.CreateVector() for _ in range(3))
        n = 2 * len(self.ieta) if self.disp else len(self.ifree)
        self.G = spla.LinearOperator((n, n), matvec=self._G, dtype=float)
        self.op = self.G if self.disp else spla.LinearOperator((n, n), matvec=lambda y: self._Q(self._G(y)),
                                                               dtype=float)
        self.nmv = 0

    def _solve(self, full):
        """Ainv * (M full) (displacement) or Ainv * (H full) = s Ainv M full (velocity)."""
        W = self.w.FV().NumPy()
        W[:] = full
        self.b.data = (self.r.M.mat if self.disp else self.r.H.mat) * self.w
        self.x.data = self.r.Ainv * self.b
        return np.array(self.x.FV().NumPy())

    def _Q(self, y):
        full = np.zeros(self.r.fes.ndof)
        full[self.ifree] = np.asarray(y).ravel()
        self.nmv += 1
        return self._solve(full)[self.ifree]

    def _G(self, z):
        z = np.asarray(z).ravel()
        if not self.disp:
            return 2 * self._Q(z) - z
        self.nmv += 1
        s, full = self.s, np.zeros(self.r.fes.ndof)
        n = len(self.ieta)
        r1, r2 = z[:n], z[n:]
        full[self.ieta] = r2 + s * r1
        eta = self._solve(full)[self.ieta]
        Rz = np.concatenate((eta, s * eta - r1))
        return -z + 2 * s * Rz

    def mu_lam(self, w, Z):
        """(mu, lambda) of the eigenpairs (w, Z) of C.op."""
        if self.disp:
            return w, self.s * (w - 1) / (w + 1)
        q = np.array([np.vdot(z, self._Q(z.real) + 1j * self._Q(z.imag)) / np.vdot(z, z) for z in Z.T])
        return 2 * q - 1, self.s * (1 - 1 / q)

    def full(self, z, lam):
        """The dof vector of the eigenvector z (complex) with eigenvalue lam."""
        out = np.zeros(self.r.fes.ndof, dtype=complex)
        if not self.disp:
            out[self.ifree] = z
            return out
        n = len(self.ieta)
        for part, unit in ((z.real, 1.0), (z.imag, 1j)):
            full = np.zeros(self.r.fes.ndof)
            full[self.ieta] = part[n:] + self.s * part[:n]
            out += unit * self._solve(full)
        return (self.s - lam) * out          # x_full = (s - lambda)^{-1} x


def top_modes(C, nev=12, ncv=None, tol=1e-9, maxiter=5000):
    """mu (descending |mu|), lambda, state eigenvectors of the nev largest eigenvalues of C.op in
    modulus. When they cluster on the unit circle (no growth: Re lambda <= 0 for all, many close
    to 0) ARPACK does not converge; then only the converged pairs are returned (C.converged False)."""
    ncv = ncv or max(6 * nev, 80)
    try:
        v0 = np.random.default_rng(0).standard_normal(C.op.shape[0])          # reproducible
        w, Z = spla.eigs(C.op, k=nev, which="LM", ncv=min(ncv, C.op.shape[0] - 1), tol=tol, maxiter=maxiter, v0=v0)
        C.converged = True
    except spla.ArpackNoConvergence as err:
        w, Z, C.converged = err.eigenvalues, err.eigenvectors, False
    mu, lam = C.mu_lam(w, Z)
    o = np.argsort(-np.abs(mu))
    return mu[o], lam[o], Z[:, o]


def residual(K, M, x, lam, disp, ifree):
    """Relative residual of lambda^2 M x + K x (displacement) or lambda M x + K x on the free rows."""
    c = lam ** 2 if disp else lam
    Kx, Mx = (K @ x)[ifree], (M @ x)[ifree]
    return np.linalg.norm(Kx + c * Mx) / max(np.linalg.norm(Kx) + abs(c) * np.linalg.norm(Mx), 1e-300)


def dense_spectrum(r):
    """All finite eigenvalues of the generator (small cases only)."""
    K, M = matrices(r)
    i = free_index(r)
    K, M = K[i][:, i], M[i][:, i]
    if isinstance(r, ed.VelocityStress):
        w = sla.eigvals(-K.toarray(), M.toarray())
        return w[np.isfinite(w) & (np.abs(w) < 1e12)]
    ie = np.searchsorted(i, eta_index(r))
    io = np.setdiff1d(np.arange(len(i)), ie)
    K = K.tocsr()
    S = K[ie][:, ie].toarray() - K[ie][:, io] @ spla.splu(K[io][:, io].tocsc()).solve(K[io][:, ie].toarray())
    m = sla.eigvals(S, M[ie][:, ie].toarray())
    lam = np.sqrt(-m.astype(complex))
    return np.concatenate((lam, -lam))


# ---- where the modes live --------------------------------------------------------------------
def gamma_elements(mesh, D):
    """BitArrays of the elements of D with a face on Gamma_h, and with a vertex on it."""
    gamma = boundary_facets(mesh, D)[0]
    face, vert = BitArray(mesh.ne), BitArray(mesh.ne)
    face.Clear()
    vert.Clear()
    gv = set()
    for e in mesh.facets:
        if gamma[e.nr]:
            gv.update(v.nr for v in e.vertices)
            for el in e.elements:
                if D[el.nr]:
                    face.Set(el.nr)
    for el in mesh.Elements(VOL):
        if D[el.nr] and any(v.nr in gv for v in el.vertices):
            vert.Set(el.nr)
    return face, vert


def face_table(r, npts=5):
    """Per face of Gamma_h: element K of D, max |ell| (gap), height of K over e, R_e, |K|."""
    mesh, D = r.mesh, r.D
    gamma = boundary_facets(mesh, D)[0]
    t = 0.5 * (np.polynomial.legendre.leggauss(npts)[0] + 1)
    rows = []
    for e in mesh.facets:
        if not gamma[e.nr]:
            continue
        K = next(el for el in e.elements if D[el.nr])
        A, B = (np.array(mesh[v].point) for v in e.vertices)
        trafo = mesh.GetTrafo(K)
        p0, p1, p2 = (np.array(trafo(*xi).point) for xi in ((0, 0), (1, 0), (0, 1)))
        Mt = np.column_stack((p1 - p0, p2 - p0))
        area = abs(np.linalg.det(Mt)) / 2
        height = 2 * area / np.linalg.norm(B - A)
        ell = max(abs(r.paths.ell(trafo(*np.linalg.solve(Mt, A + s * (B - A) - p0)))) for s in t)
        rows.append((e.nr, K.nr, ell, height, ell / height, area, np.linalg.norm(B - A)))
    return np.array(rows)


def velocity_state(r, x, lam):
    """The mode as a state y = (sigma, v, omega, vhat) of the velocity form: x itself, or for
    the displacement form (sigma, lambda eta, lambda gamma, lambda etahat)."""
    if isinstance(r, ed.VelocityStress):
        return x
    y = lam * x
    for c in (0, 1):
        rng = r.fes.Range(c)
        y[rng.start:rng.stop] = x[rng.start:rng.stop]
    return y


def localization(r, x, lam):
    """Of the mode as a velocity state y = (sigma, v, omega, vhat): the per-element energy
    (A sigma : sigma + rho |v|^2) and comp = (strain share of the energy, trace jump
    sum_K h_K |v - vhat|^2_dK / |v|^2, and the shares of (A sigma, sigma), rho |v|^2,
    mu |omega/lambda|^2 (= mu |gamma|^2), rho sum_K h_K |vhat|^2_dK: stress, displacement,
    rotation, trace)."""
    mesh, D, m = r.mesh, r.D, r.mat
    y = velocity_state(r, x, lam)
    dV = dx(definedonelements=D, bonus_intorder=2)
    dS = dx(element_boundary=True, definedonelements=D, bonus_intorder=2)
    h = specialcf.mesh_size
    energy, parts, jump = np.zeros(mesh.ne), np.zeros(4), 0.0
    for part in (y.real, y.imag):
        gf = GridFunction(r.fes)
        gf.vec.FV().NumPy()[:] = part
        c = gf.components
        sig, v, om, vhat = stress(*c[:3]), c[3], c[4], c[5]
        es_ = np.array(Integrate(InnerProduct(compliance(sig, m["lam"], m["mu"]), sig) * dV, mesh, element_wise=True))
        ek = m["rho"] * np.array(Integrate(v * v * dV, mesh, element_wise=True))
        energy += es_ + ek
        parts += [es_.sum(), ek.sum(), m["mu"] * Integrate(om * om * dV, mesh) / abs(lam) ** 2,
                  m["rho"] * Integrate(h * vhat * vhat * dS, mesh)]
        jump += Integrate(h * (v - vhat) * (v - vhat) * dS, mesh)
    return energy, np.concatenate(([parts[0] / energy.sum(), jump * m["rho"] / parts[1]], parts / parts.sum()))


def analyse(r, x, lam, faces=None, fgam=None):
    """Summary numbers of one mode: Gamma_h face/vertex energy fractions, component fractions,
    Spearman correlations of the energy density on the Gamma_h elements with ell, R_e, |K|, and
    the face carrying the most energy."""
    from scipy.stats import spearmanr
    faces = face_table(r) if faces is None else faces
    fgam = gamma_elements(r.mesh, r.D) if fgam is None else fgam
    energy, comp = localization(r, x, lam)
    tot = energy.sum()
    face_frac = sum(energy[i] for i in range(r.mesh.ne) if fgam[0][i]) / tot
    vert_frac = sum(energy[i] for i in range(r.mesh.ne) if fgam[1][i]) / tot
    K = faces[:, 1].astype(int)
    dens = energy[K] / faces[:, 5]
    corr = {name: spearmanr(dens, faces[:, j])[0] for name, j in (("ell", 2), ("R", 4), ("area", 5))}
    j = int(np.argmax(energy[K]))
    rank = lambda col: (faces[:, col] <= faces[j, col]).mean()
    worst = dict(element=int(K[j]), ell=faces[j, 2], R=faces[j, 4], area=faces[j, 5], ell_pct=rank(2),
                 R_pct=rank(4), area_pct=1 - rank(5) + 1 / len(faces), Kfrac=energy[K[j]] / tot)
    return dict(energy=energy, comp=comp, face_frac=face_frac, vert_frac=vert_frac, corr=corr, worst=worst)


def plot_modes(r, panels, path, phi=None):
    """Per-element energy density (log scale, D_h only) of one or more modes, with Gamma_h in red;
    panels: list of (energy, title); phi (numpy callable): Gamma in black. PDF."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    mesh, D = r.mesh, r.D
    pts = np.array([mesh[v].point for v in mesh.vertices])
    tris = np.array([[v.nr for v in el.vertices] for el in mesh.Elements(VOL)])
    area = np.array(Integrate(CF(1) * dx, mesh, element_wise=True))
    inD = np.array([D[i] for i in range(mesh.ne)])
    gamma = boundary_facets(mesh, D)[0]
    segs = [[mesh[v].point[:2] for v in e.vertices] for e in mesh.facets if gamma[e.nr]]
    fig, axes = plt.subplots(1, len(panels), figsize=(5.5 * len(panels), 5), squeeze=False)
    for ax, (energy, title) in zip(axes[0], panels):
        dens = energy / area
        val = np.log10(np.maximum(dens / dens[inD].max(), 1e-16))
        tp = ax.tripcolor(pts[:, 0], pts[:, 1], tris[inD], facecolors=val[inD], cmap="viridis", vmin=-8, vmax=0)
        ax.add_collection(LineCollection(segs, colors="r", linewidths=0.5))
        if phi is not None:
            g = np.linspace(-1.3, 1.3, 400)
            GX, GY = np.meshgrid(g, g)
            ax.contour(GX, GY, phi(GX, GY), levels=[0], colors="k", linewidths=0.5)
        P = pts[np.unique(tris[inD])]
        lo, hi = P.min(0), P.max(0)
        pad = 0.05 * (hi - lo).max()
        ax.set_xlim(lo[0] - pad, hi[0] + pad)
        ax.set_ylim(lo[1] - pad, hi[1] + pad)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=8)
        fig.colorbar(tp, ax=ax, shrink=0.8, label="log10 (energy density / max)")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# ---- driver ----------------------------------------------------------------------------------
UNSTABLE = 1e-3          # Re lambda above which a mode is analysed
RESID = 1e-6             # largest relative residual of an accepted eigenpair


def run_case(case, form, k, mesh, pruned, s_list=(200.0,), nev=12, out=None, plot=None, label="",
             mesh_path="", h=float("nan"), maxiter=300, dense=False):
    """Top modes of G_s for every s (the union, checked by residual, gives max Re lambda; s = 200
    is the campaign dt = 0.01); with dense, also the whole spectrum (displacement: Schur complement
    on eta), and one more s at the largest dense Re lambda when ARPACK missed it. Every mode with
    Re lambda > UNSTABLE is analysed. Returns a dict, saved as .mat if out."""
    import time
    from scipy.io import savemat
    phi, D, dirichlet = setting(case, mesh, pruned)
    res = dict(case=case, form=form, k=k, h=h, prune=int(pruned), mesh=mesh_path, nD=D.NumSet())
    modes = []                                    # (lam, x, s) accepted

    def one(s):
        t0 = time.time()
        r = build(form, mesh, k, 2 / s, phi, D, dirichlet)
        C = Cayley(r)
        mu, lam, Z = top_modes(C, nev=nev, maxiter=maxiter)
        K, M = matrices(r)
        X = np.array([C.full(Z[:, j], lam[j]) for j in range(len(lam))]).T.reshape(r.fes.ndof, len(lam))
        resid = np.array([residual(K, M, X[:, j], lam[j], C.disp, C.ifree) for j in range(len(lam))])
        finite = np.abs(lam) < 1e8 * s                       # CN: the constraints of the velocity form
        ok = finite & (resid < RESID)
        key = f"s{int(round(s))}"
        res[key] = dict(s=s, dt=2 / s, mu=mu, lam=lam, rate=np.log(np.abs(mu)) / (2 / s), resid=resid,
                        accepted=ok.astype(int), converged=int(C.converged), nmv=C.nmv, seconds=time.time() - t0)
        res["ndof"], res["nstate"] = len(C.ifree), C.op.shape[0]
        modes.extend((lam[j], X[:, j], s) for j in np.flatnonzero(ok))
        top = lam[ok].real.max() if ok.any() else float("nan")
        rate = res[key]["rate"][ok].max() if ok.any() else float("nan")
        print(f"{label} s={s:g}: n={C.op.shape[0]} ndof={len(C.ifree)} conv={C.converged} accepted "
              f"{ok.sum()}/{len(lam)} nmv={C.nmv} {time.time() - t0:.1f}s  max Re lam={top:.5g}  "
              f"max log|mu|/dt={rate:.5g}", flush=True)
        if out:                                    # partial results survive a time limit
            savemat(out, _matsafe(res), do_compression=True)
        return r

    for s in s_list:
        r = one(s)
    if dense:
        t0 = time.time()
        lam_d = dense_spectrum(r)
        res["lam_dense"], res["max_re_dense"] = lam_d, lam_d.real.max()
        ld = lam_d[np.argmax(lam_d.real)]
        print(f"{label} dense: {len(lam_d)} eigenvalues, max Re {ld.real:.6g} at {ld:.6g} "
              f"({time.time() - t0:.1f}s)", flush=True)
        if not any(abs(m[0] - ld) < 1e-6 * abs(ld) or abs(m[0] - ld.conjugate()) < 1e-6 * abs(ld) for m in modes):
            r = one(float(f"{1.05 * abs(ld):.3g}"))
    lams = np.array([m[0] for m in modes])
    res["lam_all"], res["s_all"] = lams, np.array([m[2] for m in modes])
    res["max_re_lam"] = lams.real.max() if len(lams) else float("nan")
    if r.phi is not None and len(lams):
        faces, fgam = face_table(r), gamma_elements(r.mesh, r.D)
        res["faces"], res["R"] = faces, faces[:, 4].max()
        res["faces_columns"] = "facet, element of D_h, max |ell|, height of K over e, R_e, |K|, |e|"
        seen, an, energies = [], [], []
        for j in np.argsort(-lams.real):
            lam, x, s = modes[j]
            if lam.real <= UNSTABLE or any(abs(lam - q) < 1e-6 * abs(lam) for q in seen):
                continue
            seen.append(lam)
            if lam.imag < 0:                       # conjugate pair: analyse one
                continue
            a = analyse(r, x, lam, faces, fgam)
            an.append(dict(lam=lam, s=s, face_frac=a["face_frac"], vert_frac=a["vert_frac"], comp=a["comp"],
                           corr=a["corr"], worst=a["worst"]))
            energies.append(a["energy"])
            print(f"  mode lam={lam:.5g}: Gamma_h face/vertex energy {a['face_frac']:.3f}/{a['vert_frac']:.3f}, "
                  f"strain {a['comp'][0]:.3f} jump {a['comp'][1]:.3g} shares(sigma,v,rot,trace) {np.round(a['comp'][2:], 3)}, spearman {dict((q, round(v, 2)) for q, v in a['corr'].items())}, "
                  f"peak element {a['worst']['element']} (ell {a['worst']['ell']:.3g} pct {a['worst']['ell_pct']:.2f}, "
                  f"R {a['worst']['R']:.3g} pct {a['worst']['R_pct']:.2f}, |K| {a['worst']['area']:.3g}, "
                  f"share {a['worst']['Kfrac']:.2f})", flush=True)
            if len(an) == 6:
                break
        res["modes"] = an
        if energies:
            res["energies"] = np.array(energies).T
            jmax = int(np.argmax(lams.real))
            res["x_top"] = modes[jmax][1]
            if plot:
                panels = [(energies[0], f"{label}: lambda = {an[0]['lam']:.4g}")]
                k200 = res.get("s200")
                if k200 is not None and k200["accepted"].any():
                    jj = int(np.argmax(np.where(k200["accepted"] > 0, np.abs(k200["mu"]), -1)))
                    l2 = k200["lam"][jj]
                    l2 = l2.conjugate() if l2.imag < 0 else l2
                    match = [q for q, m in enumerate(an) if abs(m["lam"] - l2) < 1e-6 * abs(l2)]
                    if match and match[0] != 0:
                        panels.append((energies[match[0]], f"dominant at dt = 0.01: lambda = {l2:.4g}"))
                plot_modes(r, panels, plot, NUMPY_PHI.get(case))
    if out:
        savemat(out, _matsafe(res), do_compression=True)
    return res


def _matsafe(v):
    if isinstance(v, dict):
        return {str(a): _matsafe(b) for a, b in v.items()}
    if isinstance(v, list):
        return np.array([_matsafe(b) for b in v], dtype=object) if v else np.zeros(0)
    return v


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--case", choices=CASES, required=True)
    p.add_argument("--form", choices=FORMS, required=True)
    p.add_argument("--k", type=int, required=True)
    p.add_argument("--h", type=float, default=float("nan"))
    p.add_argument("--prune", action="store_true")
    p.add_argument("--mesh", required=True, help="a stored .vol.gz (COSMOS campaign) or 'maxh=H' (Example 1 only)")
    p.add_argument("--s", type=float, nargs="+", default=[200.0], help="Cayley parameters s = 2/dt")
    p.add_argument("--nev", type=int, default=12)
    p.add_argument("--maxiter", type=int, default=300, help="ARPACK restarts per s")
    p.add_argument("--dense", action="store_true", help="also the whole spectrum (small cases)")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--out")
    p.add_argument("--plot")
    a = p.parse_args()
    SetNumThreads(a.threads)
    if a.mesh.startswith("maxh="):
        from poisson_interface import fitted_mesh
        mesh = fitted_mesh(float(a.mesh[5:]))
    else:
        mesh = Mesh(a.mesh)
    label = f"{a.case} h={a.h} k={a.k} {a.form} {'pruned' if a.prune else 'unpruned'}"
    with TaskManager():
        run_case(a.case, a.form, a.k, mesh, a.prune, a.s, a.nev, a.out, a.plot, label, a.mesh, a.h, a.maxiter,
                 a.dense)
