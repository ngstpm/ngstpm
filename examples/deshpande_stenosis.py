"""Steady flow through the axisymmetric stenoses of Deshpande, Giddens & Mabon (J. Biomech. 9
(1976) 165-174; thesis HDG/bibliography/Deshpande1977.pdf, Sec. 2.4), compared with the thesis'
computations and the experiments of Young & Tsai (1973) it reproduces.

Wall (thesis eq. 15, lengths by the tube radius, Z = 0 at the throat):
r_wall = 1 - (a/2)(1 + cos(pi Z/Z_0)) for |Z| < Z_0, i.e. axisymmetric_ns.wall(Ds, Ls) with
delta = a, Ds = 1 - (1 - a)^2, Ls = 2 Z_0. Re = U_max a_0/nu = 2 U_mean R/nu: that of
axisymmetric_ns (nu = 2/Re).

Outputs per Re: separation and reattachment (zero crossings of tau_w downstream of the throat,
linear interpolation between samples), min tau_w/tau_P downstream of the throat (its sign change
in Re gives the onset of separation), Delta p/(rho U_mean^2) between Z = -16 and +16 (the wall taps
of Young & Tsai, +-8 diameters; Poiseuille gives 8 nu L = 512/Re), the solver iterations.

References (thesis Table 1 and Figs. 7-10; curves digitised against the tick labels, about
+-0.05 Z/Z_0): REF_ONSET, REF_REATT below. Method "th": Taylor-Hood (axisymmetric_ns), fitted;
"hdg": the stress HDG, fitted; "tpm": the stress HDG, interpolating mesh with transferred wall
condition (axisymmetric_stress).

    python deshpande_stenosis.py --model M0 --method th --Re 5 8 10 12 15 50 100 200 290 --out m0.json
"""
import json

import numpy as np

import axisymmetric_ns as th

MODELS = {"M0": (0.5, 1.0), "M1": (1 / 3, 4.0), "M2": (2 / 3, 4.0), "M3": (2 / 3, 2.0)}  # (a, Z_0)
REF_ONSET = {"M0": 10.1, "M1": 195.0, "M2": 17.0, "M3": 8.75}            # Table 1 (Lee & Fung M0: 9.9)
REF_REATT = {"M0": {50: 3.12, 100: 5.75, 200: 11.22, 290: 16.15},        # Figs. 7-9, Z in radii
             "M1": {300: 4.68, 400: 5.84, 800: 10.36, 1200: 14.8, 2000: 23.7},
             "M2": {25: 4.36, 50: 8.52, 100: 16.8, 150: 24.9},
             "M3": {25: 4.2, 50: 8.38, 100: 16.8}}
TAPS = (-16.0, 16.0)


def geometry(model):
    a, Z0 = MODELS[model]
    return 1 - (1 - a) ** 2, 2 * Z0


def crossings(zs, tau):
    """(z_sep, z_reatt, min tau) downstream of the throat: the first + to - and the next - to +
    zero crossing of tau_w (None if absent)."""
    m = zs > 0
    z, t = zs[m], tau[m]
    zsep = zre = None
    for i in range(len(t) - 1):
        if zsep is None and t[i] >= 0 > t[i + 1]:
            zsep = z[i] - t[i] * (z[i + 1] - z[i]) / (t[i + 1] - t[i])
        elif zsep is not None and t[i] < 0 <= t[i + 1]:
            zre = z[i] - t[i] * (z[i + 1] - z[i]) / (t[i + 1] - t[i])
            break
    return zsep, zre, float(t.min())


def onset(rows):
    """Re where min tau_w first changes sign (linear in Re between the bracketing runs)."""
    for r0, r1 in zip(rows, rows[1:]):
        if r0["min_tau"] >= 0 > r1["min_tau"]:
            return r0["Re"] - r0["min_tau"] * (r1["Re"] - r0["Re"]) / (r1["min_tau"] - r0["min_tau"])
    return None


def run(model, method, Res, k, h, hnear, log=print):
    from ngsolve import CF, IfPos, x, y
    Ds, Ls = geometry(model)
    zone = (-Ls / 2 - 2.0, 35.0)
    rows = []
    if method == "th":
        mesh = th.tube_mesh(Ds, Ls, h, hnear, zone=zone, order=k)
        gfu = None
        for Re in Res:
            if gfu is None:
                gfu, nu = th.solve(mesh, k, [Re], log=lambda *a: None)
                its = None
            else:
                nu.Set(2.0 / Re)
                its = th.newton(th.form(gfu.space, nu), gfu)
            zs, tau = th.wall_shear(mesh, gfu, zmin=-Ls / 2, zmax=th.Z_OUT - 5)
            p = gfu.components[2]
            dp = p(mesh(TAPS[0], 0.5)) - p(mesh(TAPS[1], 0.5))
            rows.append(dict(Re=Re, its=its, dp=dp, **dict(zip(("sep", "reatt", "min_tau"), crossings(zs, tau)))))
            log(rows[-1])
        return mesh.ne, rows
    import axisymmetric_stress as st
    path = wall = None
    if method == "tpm":
        from ngstpm import transfer_paths
        mesh, phi, wall = st.interpolating_mesh(Ds, Ls, h, hnear, zone=zone)
        path = transfer_paths(mesh, phi, kind="vertical", order=k + 4, facets=mesh.Boundaries("sigma"))
    else:
        mesh = th.tube_mesh(Ds, Ls, h, hnear, zone=zone, order=k)
    g = CF((IfPos(x - th.Z_IN - 1e-9, 0, 2 * (1 - y * y)), 0))                # parabola on the inlet, 0 on the wall
    gfu = None
    for Re in Res:
        mu = 2.0 / Re
        gfu, its, _ = st.picard(mesh, k, mu, CF((0, 0)), g, None, gfu=gfu, maxit=150, log=lambda *a: None,
                                path=path, on="sigma")
        zs, tau = st.wall_shear(mesh, gfu, mu, zmin=-Ls / 2, zmax=th.Z_OUT - 5, wall=wall)
        p = st.fields(gfu)[5]
        dp = p(mesh(TAPS[0], 0.5)) - p(mesh(TAPS[1], 0.5))
        rows.append(dict(Re=Re, its=its, dp=dp, **dict(zip(("sep", "reatt", "min_tau"), crossings(zs, tau)))))
        log(rows[-1])
    return mesh.ne, rows


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--method", choices=("th", "hdg", "tpm"), default="th")
    ap.add_argument("--Re", type=float, nargs="+", required=True)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--h", type=float, default=0.25)
    ap.add_argument("--hnear", type=float, default=0.05)
    ap.add_argument("--zin", type=float, default=-20.0)
    ap.add_argument("--zout", type=float, default=60.0)
    ap.add_argument("--out")
    a = ap.parse_args()
    th.Z_IN, th.Z_OUT = a.zin, a.zout
    ne, rows = run(a.model, a.method, sorted(a.Re), a.k, a.h, a.hnear)
    on = onset(rows)
    ref = REF_REATT[a.model]
    print(f"{a.model} {a.method} k={a.k} h={a.h} hnear={a.hnear} ({ne} elements): onset Re "
          f"{'-' if on is None else f'{on:.2f}'} (Deshpande {REF_ONSET[a.model]})")
    for r in rows:
        rr = ref.get(int(r["Re"])) if r["Re"] == int(r["Re"]) else None
        print(f"  Re {r['Re']:g}: reattach {r['reatt'] if r['reatt'] is None else round(r['reatt'], 3)}"
              + (f" (Deshpande {rr})" if rr else "")
              + f", sep {r['sep'] if r['sep'] is None else round(r['sep'], 3)}, min tau {r['min_tau']:.4f},"
              f" dp {r['dp']:.4f} (Poiseuille {512 / r['Re']:.4f})")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(dict(model=a.model, method=a.method, k=a.k, h=a.h, hnear=a.hnear, ne=ne,
                           zin=a.zin, zout=a.zout, onset=on, rows=rows), f, indent=1)
