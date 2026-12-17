# X-TPM-HDG: API note (step 1, approved 2026-12-12)

Plan: `HDG/reports/x-tpm-hdg-plan.md`. Branch `feat/x-tpm-hdg` (from main cc596b1).

## Findings that change the plan's section 4

1. **The path fields of `transfer_paths` are not exact and not single-valued at the
   vertices of Gamma_h.** `p.ell`, `p.sigma` are elementwise polynomial least-squares
   fits (`_closest_point_paths`). Measured mismatch of `p.target` between the two
   elements meeting at a vertex of Gamma_h (R = 0.6, h = 0.1 / 0.05):

   | geometry | kind | order 6 | order 10 |
   |---|---|---|---|
   | circle | closest, quasi-normal | 3e-11 / 4e-12 | 7e-12 / 4e-12 |
   | flower | closest | 3.2e-06 / 2.0e-07 | 2.1e-08 / 1.5e-10 |
   | flower | quasi-normal | 1.0e-06 / 1.6e-08 | 6.0e-09 / 9.8e-12 |

   The targets are off Gamma by the same amounts. So "the path from a shared vertex
   is the same from both facets, to 1e-12" cannot hold with `p`'s fields, and the gap
   regions would not close against the sides (energy identity and conservation only
   to about 1e-6).
2. **The kind is called `"closest"`**, and only explicit geometries
   (`ParametricCurve`, `BSplineCurve`, `PointCloud`) support it. Level sets, which all
   three examples use, give `"quasi-normal"` paths. Both kinds are single-valued
   functions of the point, so both give a common path at a vertex when evaluated
   pointwise.

Proposal: `extended_elements` takes from `p` only `mesh`, `elements`, `facets`, `geo`,
`kind`, and evaluates the paths itself, pointwise (`geo.closest`, or the Newton ray of
`paths._Ray` for a level set), at `m + 1` Gauss–Lobatto nodes of each facet of Gamma_h,
end points included. The gap map of a facet is the degree-`m` interpolant
`Phi_F(xi, s) = x(xi) + s (X_F(xi) - x(xi))`, as in the prototype (`ext.py::Facet`,
there with two pieces per facet). Then the vertex paths are shared exactly, the
divergence theorem is exact on each extended element, Gamma_F is the curve `X_F`
(within O(h^{m+1}) of Gamma) and `X.nu` is its normal. Kinds `"closest"` and
`"quasi-normal"`; others raise.

Consequence for the step-3 test "gap part of `X.dx` equals `RegionIntegral(p)` to
1e-12": the two use different geometries, so the tolerance becomes the fit error of
`p` (1e-6 on the flower at order 6). It is replaced by the exact-area test of step 2.

## Signatures

```python
X = extended_elements(p, order=k, geometry_order=None, pieces=1, allow_folds=False)
    # order: polynomial degree k of the spaces (sets the quadrature);
    # geometry_order m (default k + 3), pieces per facet of X_F.
    # Raises ValueError for kinds other than "closest", "quasi-normal", and in 3D.
rep = X.check()                 # GuardReport: .verdict in "PASS" | "WARN" | "FAIL",
                                # .fail, .warn (lists of reasons), .jmin, .folded (facets),
                                # .bad_vertices, .three_facet_elements, .gap_over_h
X.setup(fes)                    # every LOCAL_DOF of a boundary element -> INTERFACE_DOF,
                                # every dof on a facet of Gamma_h -> UNUSED_DOF; call before
                                # the BilinearForm is created
X.elements, X.facets, X.vertices, X.sides     # BitArrays / arrays, for tests and plots

X.dx            # D_h (ordinary dx) plus the gap regions (X.dgap alone)
X.dF            # element boundaries of D_h without the facets of Gamma_h
X.dGamma        # the pieces Gamma_F
X.dS            # the sides
X.nu            # CF: unit normal of Gamma_F, out of the extended element (dGamma only)
X.nS            # CF: unit normal of the side, from element a to element b (dS only)
X.a(w), X.b(w)  # w on element a / b of the side: trial or test function, GridFunction
                # or CF (dS only); X.avg(w) = (a + b)/2, X.jump(w) = a - b
```

The measures raise on use when `X.check()` is FAIL, unless `allow_folds=True`.
A fold (a gap Jacobian <= 0) is a WARN, not a FAIL; `.folded`, `.jmin`,
`.fold_frac` keep the diagnostics. FAIL is the vertex topology only (a vertex of
Gamma_h without two facets, an element with all facets on Gamma_h).

How things are evaluated (no user action needed):

- On `X.dgap` and `X.dGamma` the integration point is a point of the owning element K
  outside its reference triangle: trial functions, **test functions** and
  GridFunctions are K's polynomials evaluated there; `x, y` and any CF of them
  (`f`, `gN`) are evaluated at the physical point in the gap or on Gamma_F. No
  `.Extrapolate()` is written; `Extrapolate`, `PathIntegral`, `RegionIntegral` keep
  the rule "test functions are never extrapolated".
- On `X.dS` a bare trial/test function raises: it must be wrapped in `X.a`, `X.b`
  (or `avg`, `jump`). Coordinates are those of the point of the side.
- `specialcf.normal` raises under `dgap`, `dGamma`, `dS`.
- BilinearForm: `+=` splits the new integrals off (the hook of `ngstpm/measure.py`)
  and assembles them as special elements carrying the dofs of one element (gap,
  Gamma_F) or two (sides). LinearForm and `Integrate` work directly.
  `src/ifcmeasure.cpp` is not touched; the new code is `src/extended.cpp`,
  `ngstpm/extended.py`.
- Quadrature: gap `(k + 1) m + 2` points along the facet per piece, `k + 3` along
  the path; Gamma_F the same facet rule; sides `k + 2` (prototype values);
  `X.dx(bonus_intorder=b)` raises the order of its ordinary part on D_h only; the
  rules of the gaps, Gamma_F and the sides are fixed by `order` and `geometry_order`.

Poisson with the Neumann condition on Gamma (flux `q.n + tau (u - uhat)`):

```python
X = extended_elements(p, order=k);  X.check();  X.setup(fes)
a += (q*r - u*div(r) - q*grad(v)) * X.dx
a += (uhat*(r*n) + (q*n + tau*(u - uhat))*v) * X.dF + (q*n + tau*(u - uhat))*mu * dI
a += (u + q*X.nu/tau) * (r*X.nu) * X.dGamma
uS = X.avg(u) + X.jump(q)*X.nS/(2*tau)          # eliminated side trace
qS = X.avg(q)*X.nS + tau/2*X.jump(u)            # eliminated side flux (a -> b)
a += (uS*X.jump(r)*X.nS + qS*X.jump(v)) * X.dS  # signs to be derived in step 5
f += fsrc*v * X.dx + (gN/tau)*(r*X.nu) * X.dGamma - gN*v * X.dGamma
```

Examples: `solve(..., neumann="extrapolated")` (default, unchanged) or `"extended"`;
with `"extended"` a FAIL of `X.check()` raises unless `allow_folds=True`.

## Step 0 record

Worktree `HDG/code/ngstpm-xtpm`, own `.venv` (Python 3.14, ngsolve 6.2.2606).
Baseline suite on cc596b1: 754 passed, 11 skipped (44 min).

Neumann / traction conditions imposed on Gamma_h by an extrapolated row:

| file | row |
|---|---|
| `examples/poisson_tpm_neumann.py:52` | `q.Extrapolate(xbar)*nubar + tau*(u - uhat)` |
| `examples/darcy_tpm.py:72` (`solve_neumann`) | `u.Extrapolate(xbar)*nubar + tau*(p - phat)` |
| `examples/elasticity_tpm_neumann.py:41` | traction row of the stress form |
| `examples/stokes_stress_tpm_neumann.py:47` | `sP.Extrapolate(xbar)*nubar - tau*mu*(u - uhat)` |
| `examples/darcy_interpolating.py:128`, `darcy_snapped.py:94`, `stokes_interpolating.py:89` | the same rows on interpolating / snapped meshes |
| `examples/component_bc.py::traction_rows` | used by `fsi_velocity.py`, `fsi_transient.py`, `stenosis_ns.py`, `stenosis_interpolating.py` |

In scope for the switch (plan steps 7, 8): the first, third and fourth rows. The
plan names `elasticity_tpm.py` and `stokes_stress_tpm.py`; the traction closures
live in `elasticity_tpm_neumann.py` and `stokes_stress_tpm_neumann.py`.

## Decided by Jaime (2026-12-12)

1. Path source: own pointwise facet maps, as proposed. In addition, try to make the
   fields of `transfer_paths` agree with them (improve those paths); scheduled as a
   separate step after step 2, in its own commit.
2. Kinds: `"closest"` and `"quasi-normal"`.
3. The names above are approved.
4. Reviews after steps 3, 5, 7, 8: Fable critic.
