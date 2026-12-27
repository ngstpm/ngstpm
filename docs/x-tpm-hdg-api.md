# Extended elements (X-TPM-HDG)

Reference for `ngstpm.extended_elements`; the README says what it is for. `p` is the `TransferPath` of `D_h`,
of kind `"closest"` or `"quasi-normal"`. Of `p` only the mesh, the element set, the facets and `Gamma` are used:
the paths are evaluated again, pointwise, so that neighbouring facets share the path at their common vertex.

## Signatures

```python
X = extended_elements(p, order=k, geometry_order=None, pieces=1, allow_folds=False)
    # order: polynomial degree k of the spaces (sets the quadrature);
    # geometry_order m (default k + 3), pieces per facet of X_F.
    # Raises ValueError for kinds other than "closest", "quasi-normal", NotImplementedError in 3D.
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
a += (uS*X.jump(r)*X.nS + qS*X.jump(v)) * X.dS
f += fsrc*v * X.dx + (gN/tau)*(r*X.nu) * X.dGamma - gN*v * X.dGamma
```

In the examples, `solve(..., neumann="extended")` uses it (default `"extrapolated"`); a FAIL of `X.check()` then
raises unless `allow_folds=True`.
