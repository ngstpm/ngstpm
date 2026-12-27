# ngstpm

The Transfer Path Method (Cockburn–Solano) for HDG on unfitted level-set
domains, as an NGSolve add-on.

## Quick install

```
git clone https://github.com/ngstpm/ngstpm.git
cd ngstpm
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[test,examples]"
pytest
```

## Install

`ngstpm` has a small C++ part that is compiled on your machine against the
NGSolve that pip installs. You need:

- Python 3.10 to 3.14;
- a C++ compiler: the Xcode command line tools on macOS
  (`xcode-select --install`), `g++` on Linux (`sudo apt install build-essential`),
  Visual Studio Build Tools (C++ workload) on Windows.

You do not need to install NGSolve or CMake yourself: pip fetches both.
NGSolve is pinned to version 6.2.2606, so install into a fresh virtual
environment and not next to another NGSolve (conda, system or older pip
install).

From the cloned `ngstpm` folder:

```
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[test,examples]"
```

The last line downloads NGSolve, compiles the C++ module (about half a
minute) and installs `ngstpm` together with pytest and matplotlib (for the
drawing example). Check the installation with some of the tests (half a minute):

```
pytest tests/test_universal.py tests/test_remesh.py tests/test_corners.py
```

All of them, `pytest`, take most of an hour.

Then run an example:

```
cd examples
python poisson_tpm.py
```

Activate the environment (`source .venv/bin/activate`) in every new
terminal before running anything. After updating the sources, run
`pip install -e .` again to recompile.

If something fails:

- `No module named 'ngstpm._ngstpm'`: the C++ module was not compiled. Use
  the `-e` form above and read the pip output for the compiler error.
- A compiler error mentioning NGSolve headers, or a crash on `import ngstpm`:
  another NGSolve is being picked up. `python -c "import ngsolve; print(ngsolve.__version__, ngsolve.__file__)"`
  must print 6.2.2606 and a path inside `.venv`.

`transfer_paths(mesh, geo, D, kind=...)` gives the `TransferPath` of the
element set `D` (one side): the straight paths `x -> p.target = x + ell sigma`
from `Gamma_h` of `D` to `Gamma`, with `p.ell`, `p.sigma`, `p.target` and the
normal of `Gamma` at the target, `p.target_normal`. Data at the end of the
path is `g(*p.target)`. The `kind` says how `sigma` is chosen:

| | |
|---|---|
| `"quasi-normal"` | `grad phi / \|grad phi\|` at `x` (level sets; the default) |
| `"closest"` | the path ends at the closest point of `Gamma` (explicit geometries) |
| `"facet-normal"` | the facet normal (level sets; legacy only: on unfitted meshes its paths can miss `Gamma`) |

`import ngstpm` adds four methods to NGSolve trial functions and expressions in
them (test functions are never extrapolated):

| | |
|---|---|
| `q.Extrapolate(target)` | `q` of the current element evaluated at `target` (default: `x`), also outside the element (polynomial extrapolation) |
| `G.PathIntegral(p)` | `∫ G · dl` along the path from `x` to `p.target`; `G` any CF linear in trial functions, its coefficients evaluated along the path |
| `u.Transfer(p, gradient=G)` | `u.Extrapolate() + G.PathIntegral(p)`: `u` moved to `p.target`, with `G ≈ grad u` |
| `f.RegionIntegral(p)` | the integrand on `Gamma_h` whose integral is `∫ f` over the region between `Gamma_h` and `Gamma` that the paths sweep; `f` a CF, with trial functions or not |

`shifted_eval(u, forth=d)` is the ngsxfem-compatible spelling of
`u.Extrapolate(x + d)`. All are ordinary proxies, so they go straight into
the bilinear form and are statically condensed with the rest.

`unfitted_domain(mesh, phi)` gives the interior subdomain `D_h` of
`{phi < 0}`. Two measures integrate over its facets, seen from `D`
(one-sided element-boundary integrals, `specialcf.normal` the outward normal
of the element; mesh-boundary faces are left to NGSolve's `ds`):

| | |
|---|---|
| `interior_ds(mesh, D)` | the faces with both neighbours in `D` |
| `boundary_ds(mesh, D)` | `Gamma_h`: the faces with one neighbour in `D` |

`boundary_facets(mesh, D)` gives `Gamma_h` as a facet BitArray, `restrict(fes, D)` the space with the dofs of `D` only.

```python
p = transfer_paths(mesh, phi, D)
dB = boundary_ds(mesh, D, bonus_intorder=b)
lhs += qhat_n * mu * interior_ds(mesh, D)                 # HDG conservativity
lhs += uhat.Transfer(p, gradient=-q) * mu * dB            # u = g on Gamma (q = -grad u)
rhs += g(*p.target) * mu * dB
```

Everything works in 2D and 3D.

### Explicit geometries

Instead of a level set, `Gamma` can be given explicitly; the object goes
wherever `phi` does (`mesh_snapping` takes the two curves only, and corners need
`outline_mesh`, below), and `-geometry` swaps the two sides as `-phi` does:

```python
geo = ParametricCurve(lambda t: (np.cos(t), np.sin(t)))    # closed curve, t in [0, 2 pi)
geo = BSplineCurve(ctrl, degree=3)                         # closed uniform B-spline, ctrl: (n, 2)
geo = PointCloud(points)                                   # 2D, points ordered along Gamma
geo = PointCloud(points, normals)                          # 2D or 3D, any order
D = unfitted_domain(mesh, geo)[0]
p = transfer_paths(mesh, geo, D)                           # kind="closest"
```

The path of `x` ends at the closest point of `Gamma` (for a cloud: on the
tangent plane of the nearest cloud point), so `sigma` is also the normal of
`Gamma` at the end of the path, and `h` must be below the reach of `Gamma`.
A KD-tree is used when scipy is installed.

### Which mesh

Every function returns the element sets to use, and none changes the mesh it is given. `geo` is a level set or an
explicit geometry; `side=2` is the outside.

| | sides | `Gamma` | what it does | use it when |
|---|---|---|---|---|
| `unfitted_domain(mesh, geo, side)` → `D, gamma, ind` | one | any, 2D and 3D | nothing: the elements inside; gap O(h) | the mesh must stay as it is |
| `snapped_domains(mesh, geo)` → `mesh, D1, D2` | both | smooth, 2D and 3D | cut elements collapse onto `Gamma`; gap O(h^2) | both sides on one mesh, or 3D |
| `mesh_snapping(mesh, geo, side)` → `mesh, D` | one | smooth level set or curve, 2D | as `unfitted_domain`, vertices snapped to `Gamma` and smoothed | `D_h` must lie inside `Omega`; any triangle mesh |
| `universal_mesh(mesh, geo, side)` → `mesh, D` | one | smooth, 2D | vertices of cut triangles go to `Gamma`; same connectivity; gap O(h^2) | the usual choice, also for moving domains |
| `universal_domains(mesh, geo)` → `mesh, D1, D2` | both | smooth, 2D | the same, both sides sharing `Gamma_h` | an interface on one mesh |
| `outline_mesh(mesh, outline, side)` → `mesh, D` | one | an `Outline`, 2D | new triangles near `Gamma`, a vertex on every corner; a mesh of this side only | `Gamma` has corners |

After `outline_mesh` `Gamma_h` is part of the boundary of the mesh, so pass `facets=mesh.Boundaries("...")`, the
names of the pieces, to `transfer_paths`, `boundary_ds`, `carry`, `values` and `on_gamma`.

### Universal meshes

`universal_mesh(mesh, geo)` fits a background mesh to `Gamma` by moving
vertices only (Rangarajan and Lew, IJNME 98 (2014) 236–264): `D_h` is the set
of triangles with at least one vertex in `Omega`; its vertices outside `Omega`
go to their closest point on `Gamma`, and its vertices inside, close to
`Gamma`, are moved away from it. All vertices of `Gamma_h` are then on `Gamma` and the paths
have length O(h^2). The triangles stay straight; the transfer does the work of
the curved elements of the original method.

| | |
|---|---|
| `mesh, D = universal_mesh(mesh, geo, side=1)` | one side; `side=2` is `{phi > 0}` |
| `mesh, D1, D2 = universal_domains(mesh, geo)` | both sides on one mesh, sharing `Gamma_h` |
| `equilateral_mesh((x0, y0), (x1, y1), maxh)` | a background mesh for them |

```python
mesh, D = universal_mesh(equilateral_mesh((-1.5, -1.5), (1.5, 1.5), 0.1), phi)
p = transfer_paths(mesh, phi, D)                           # the rest as above
```

`geo` is a level set (a smooth one; it need not be a distance) or an explicit geometry. Use
the returned `D`, not `unfitted_domain` of the new mesh. For an interface
problem, call `universal_mesh` once per side, each with its own background mesh,
and pass the two paths to `pair`.

- 2D triangle meshes, `Gamma` smooth (no corners), at least 1.5 h from the box and
  resolved by the mesh (a hole smaller than a triangle can vanish without a message). The
  background should have acute triangles near `Gamma`; others often work, with
  smaller angles. An inverted triangle raises, an angle below 5 degrees warns.
- Where `Omega` is not convex, `D_h` reaches slightly beyond `Gamma`: the right-hand
  side must be continued smoothly there. Extended by zero it limits the order for
  k >= 2.
- There the transfer paths run back into the triangle. For k >= 2 on a coarse mesh this can make
  the problem lose its positivity, and computations with small time steps blow up.
  `split_degree=k` (both functions) puts one more vertex on `Gamma` on the faces that reach too
  far and cuts the two triangles at each in two; by default nothing is split.

### Moving domains

At every time step the background mesh is fitted to the new `Gamma`, and the
old solution has to be brought to the new `D_h`, which also covers a strip
that the old one did not:

```python
mesh1, D1 = universal_mesh(background, gamma1)
carry(u0, D0, u1, D1)                                                  # zero in the strip
carry(u0, D0, u1, D1, "polynomial", gamma=gamma0)                      # the polynomial of the old element there
carry(u0, D0, u1, D1, "transfer", gamma=gamma0, gradient=-q0, data=g)  # transfer path from the old Gamma, u0 = g
```

`gradient` approximates `grad u0`, so it is minus the flux `q0 = -grad u0`; `data` is `g(X, Y)` on numpy arrays; `gamma0` is
the old geometry. `None` for an element set means the whole mesh. `carry` is the L2 projection, integrated exactly by cutting the new triangles
along the old mesh; the two meshes need nothing in common. With zero in the strip it never
increases the L2 norm. 2D, straight triangles. `examples/p_laplacian_tpm.py` uses it for the
p-Laplacian on a moving disk, with implicit Euler or Douglas-Rachford splitting.

At an interface no value is known on `Gamma`; the path then starts on the old `Gamma_h`,
`carry(u0, D0, u1, D1, "transfer", gradient=-q0, trace=uhat0)`. `examples/moving_interface.py`
does this for a diffusion interface problem with one universal mesh per side, with or without
convection, and has order `k + 1` with BDF(`k + 1`) and steps proportional to `h` (computed, not proved).

`carry(..., shift=d)` takes the old values along moving points, `new(x) = old(x - d(x))`: particle
paths, or a motion that follows `Gamma`. `on_gamma` gives the values of a solution on `Gamma`, `values`
a field at any points. `examples/fsi_moving.py` builds the moving-domain FSI scheme from these: a
hyperelastic solid (any law `sigma(F)`) and Navier-Stokes in Eulerian coordinates, one universal mesh per
side, BDF2, one linear system per step. Order 2 in time for smooth interfaces (computed, no proof).

`Gamma` with corners: describe it by smooth pieces, counterclockwise, and let `outline_mesh` fit the mesh of one side.
A vertex sits on every corner, every boundary face belongs to one piece and carries its name, and no triangle has
faces on two pieces.

```python
g = Outline([CurvePiece("bottom", lambda t: (t, 0*t)), CurvePiece("arc", ...), ...])
mesh, D = outline_mesh(background, g, side=1)       # a mesh of the inside, D all of it; side=2 for the outside
p = transfer_paths(mesh, g, D, facets=mesh.Boundaries("bottom|arc"))
```

These are rules that worked, without theory. `examples/turek_hron_fsi.py` runs the Turek-Hron benchmark (CFD1-3,
CSM3, FSI1-3) with it; its docstring lists what is known not to match the published values.

### Interface problems

Each side `i` has its own element set `D_i` and its own paths
`p_i = transfer_paths(mesh, phi, D_i)` (`D_2` lies in `{phi > 0}`; its paths
run the other way). `I = pair(p1, p2)` is the `Interface`: it subdivides
`Gamma` into segments, each reached from one facet of `Gamma_h^1` and one of
`Gamma_h^2`, so every point `x` of `Gamma_h^i` has a partner `x'` on the
facing `Gamma_h^j` whose own path ends at the same `xbar` (the two paths may
meet at `xbar` with a kink). It raises if a piece of `Gamma_h^i` has no
partner (h too large for the geometry, or inconsistent paths). In 3D
(tetrahedra) a segment is a pair of faces and its pieces are polygons, one
quadrature rule per triangle of a piece. A carved staircase in 3D may fold
(faces of `Gamma_h` facing back into `D_h`) or not be a surface (four faces
at an edge), and `pair` raises there;
`unfitted_domain(mesh, phi, side, max_normal_deviation=85)` drops the
elements owning faces whose normal deviates from that of `Gamma` by more
than 85 degrees (after MATLAB's `prune_infeasible_elements`), which removes
them on the carved spheres of the tests. The interface solve on carved sides
in 3D is experimental: it pairs and reproduces affine solutions, but does not
converge on the sphere (`examples/poisson_interface_3d.py`); two meshes with
their vertices on `Gamma` work.

| | |
|---|---|
| `I.ds(side=i, bonus_intorder=b)` | integral over `Gamma_h^i`, seen from `D_i`; one quadrature rule (order `2k + b`) per segment piece |
| `I.points(side, intorder)` | `x`, `xbar`, `x'`, `sigma(x')`, weights, own and partner element/facet at the quadrature points (numpy) |
| `I.segments()` | the common subdivision: per segment, the pieces of the two facets and their ends on `Gamma` (numpy) |

Under `I.ds(side=i)` a trial function whose space lives on side `i` is
evaluated on the element `K` of `x`, one of the other side on the partner
element `K'`: `u2.Extrapolate()` is `u2(x')`, `q2.Extrapolate(xbar)` is the
polynomial of `K'` at `xbar`, and `uhat2.Transfer(p2, gradient=-q2/kappa2(x, y))`
follows side 2's own path from `x'` to `xbar`. The same measure serves the
bilinear and the linear form and `Integrate`, and the coupling is statically
condensed with the rest (`BilinearForm(fes, condense=True)`). When one space
covers both sides, say which element is meant: `u.Extrapolate(target, side=p)`
with a `TransferPath`, or `side=1` / `side=2` under `I.ds`.

```python
p1, p2 = transfer_paths(mesh, phi, D1), transfer_paths(mesh, phi, D2)
I = pair(p1, p2)
dI = [I.ds(side=i, bonus_intorder=b) for i in (1, 2)]

xbar, nubar = p1.target, p1.target_normal                  # flux, on Gamma_h^1
qn1 = q1.Extrapolate(xbar)*nubar + tau*(u1 - uhat1)
qn2 = q2.Extrapolate(xbar)*nubar - tau*(u2.Extrapolate() - uhat2.Extrapolate())
lhs += (qn1 - qn2) * mu1 * dI[0]
rhs += gN(*xbar) * nubar * mu1 * dI[0]

xbar = p2.target                                           # trace, on Gamma_h^2
ub1 = uhat1.Transfer(p1, gradient=-q1/kappa1(x, y))
ub2 = uhat2.Transfer(p2, gradient=-q2/kappa2(x, y))
lhs += (ub1 - ub2) * mu2 * dI[1]
rhs += gD(*xbar) * mu2 * dI[1]
```

The gap between `D_1` and `D_2` may be the band of cut elements of a
background mesh (width O(h)), empty (a fitted mesh, `D1` and `D2` sharing
facets), or the slivers left by `snapped_domains(mesh, phi)`, which moves the
cut elements onto `Gamma` (width O(h^2)).

The two sides may also live on two independent meshes:
`p1 = transfer_paths(mesh1, phi, facets=mesh1.Boundaries("interface"))` takes
`Gamma_h` as a boundary region, `D` defaults to the whole mesh
(`p1.elements`), and the product space and the forms come from the
Interface: `I.Space(fes1, fes2)`, `I.BilinearForm`, `I.LinearForm`,
`I.GridFunction`. The weak form is unchanged.

### Plotting

`plot(u, p)` draws a scalar field (`uh`, `qh[0]`, `Norm(qh)`, `uh - uex`, ...)
on `D_h = p.elements` with matplotlib (2D; `pip install matplotlib`) and
returns the Axes, with the mesh and `Gamma` (the ends of the paths) on top.
`extend=True` also fills the band between `Gamma_h` and `Gamma` along the
paths: a point `y` of the path of `x`, with `K` the element of `x`, gets
`u_h|K(x) + ∫_x^y G · dl` with `gradient=G` (`G ≈ grad u`), or the polynomial
extrapolation `u_h|K(y)` without it.

```python
ax = plot(uh, p, extend=True, gradient=-qh, cmap="jet")   # q = -grad u
```

### Neumann conditions on carved meshes: extended elements

A Neumann (or traction) condition on `Gamma` has two closures on a carved
mesh. You choose one with the argument `neumann=`; nothing is chosen
automatically.

- `neumann="extrapolated"` (the default): the equation of `uhat` on `Gamma_h`
  is the flux transferred to the end of the path,
  `q.Extrapolate(xbar)*nubar + tau*(u - uhat) = gN(xbar)`. It is exact for
  polynomial solutions of degree k, but it loses robustness when the gap
  between `Gamma_h` and `Gamma` is of order h, as on carved meshes: the errors
  decrease, but below order k + 1.
- `neumann="extended"` (X-TPM-HDG): each element with a facet on `Gamma_h` is
  extended by the region swept by its transfer paths. The HDG equations are
  posed on the extended element, and the traces on the image of the facet on
  `Gamma` and on the sides (the paths from the vertices of `Gamma_h`) are
  eliminated in closed form. Use it for carved meshes. The examples report
  order k + 1 for the flux (or stress) and for `u`.

The Poisson example, abridged (`X.dx` is `D_h` plus the gap regions, `X.dF` the
element boundaries without the facets of `Gamma_h`, `X.dGamma` the pieces of
`Gamma`, `X.dS` the sides):

```python
X = extended_elements(p, order=order, allow_folds=False)   # p = transfer_paths(...)
report = X.check()                                         # GuardReport: PASS, WARN or FAIL
X.require_valid()                                          # raises on FAIL unless allow_folds=True
X.setup(fes)                                               # before the BilinearForm
lhs += q*r*X.dx - u*div(r)*X.dx + uhat*(r*n)*X.dF
lhs += -q*grad(v)*X.dx + qhat_n*v*X.dF
rhs += f * v * X.dx
lhs += (u + q*X.nu/tau) * (r*X.nu) * X.dGamma              # Gamma_F
rhs += gN_nu/tau * (r*X.nu) * X.dGamma - gN_nu * v * X.dGamma     # gN_nu = gN(x, y) * X.nu
uS = X.avg(u) + X.jump(q)*X.nS/(2*tau)                     # sides
qS = X.avg(q)*X.nS + tau/2*X.jump(u)
lhs += (uS * (X.jump(r)*X.nS) + qS * X.jump(v)) * X.dS
```

The three examples take the switch as an argument of `solve`:
`poisson_tpm_neumann.solve(..., neumann="extended", allow_folds=False)`, and
likewise `elasticity_tpm_neumann.solve` and `stokes_stress_tpm_neumann.solve`.
`poisson_tpm_neumann.py` has no flags: it prints both closures side by side.
The other two take the flags `--neumann {extrapolated,extended}` and
`--allow-folds`:

```
python examples/poisson_tpm_neumann.py
python examples/elasticity_tpm_neumann.py --k 2 --h 0.1 0.05 --neumann extended
python examples/stokes_stress_tpm_neumann.py --k 2 --h 0.1 0.05 --neumann extended
```

The guard. `X.check()` returns a `GuardReport` with the verdict `"PASS"`,
`"WARN"` or `"FAIL"` and the reasons (`report.fail`, `report.warn`). FAIL
means a vertex of `Gamma_h` with a number of facets other than two, or an
element with all its facets on `Gamma_h`. The measures `X.dx`, `X.dgap`, `X.dF`,
`X.dGamma` and `X.dS` raise on FAIL, unless you pass `allow_folds=True`. WARN
(a folded gap region, i.e. a gap Jacobian <= 0 at a quadrature point, listed in
`report.folded`; a deep gap on a curved boundary; `Gamma_F` far from `Gamma`;
normals of `Gamma_F` and `Gamma` that differ) is reported and does not stop.
Folds occur on coarse meshes where `Gamma` crosses `Gamma_h`; there the method is
usually still well conditioned, but refine if the results look wrong.

Cost and data:

- The gap regions are integrated by quadrature, with rules fixed by `order` and
  `geometry_order`.
- `f` must be defined in the gap, outside `D_h`.
- The `(q, u)` unknowns of the boundary elements stay in the condensed
  system (`X.setup(fes)` makes them global). The facet unknowns on `Gamma_h`
  are unused.

Limits:

- 2D only, triangles only, paths of kind `"closest"` or `"quasi-normal"`.
- Folded gap regions make the method fail.
- The gap is a polynomial interpolant of the paths, of degree `geometry_order`
  (default k + 3).
- In the stress formulations (elasticity, Stokes) the rotation loses about half
  an order on the boundary elements.
- Elasticity ignores `full`, and the Stokes example does not support `convect`
  with `"extended"`.

## Examples and tests

```
python examples/poisson.py              # fitted HDG, unit square
python examples/poisson_tpm.py          # Dirichlet: disk, flower, annulus, square with a hole
python examples/poisson_tpm_draw.py     # draws u_h on each of them with plot() (needs matplotlib)
python examples/poisson_tpm_RT.py       # the same with mixed Raviart-Thomas instead of HDG
python examples/poisson_tpm_quads.py    # HDG, HDG-Q[k] (enriched flux) and RT on quadrilaterals
python examples/poisson_tpm_3d.py       # Dirichlet: ball, torus (a few minutes)
python examples/poisson_tpm_neumann.py  # Neumann condition on the unfitted boundary
python examples/poisson_interface.py    # interface problem: fitted, snapped, unfitted
python examples/poisson_interface_two_meshes.py  # the same on two non-matching meshes
python examples/poisson_universal.py    # Dirichlet and interface problems on universal meshes (about a minute)
python examples/poisson_interface_two_meshes_3d.py  # two meshes, unit sphere (a few minutes)
python examples/poisson_interface_3d.py  # one carved background mesh: EXPERIMENTAL, does not converge
python examples/monge_ampere.py         # Monge-Ampere (Bellman iteration): disk, ellipse (TPM), fitted disk
pytest
```
