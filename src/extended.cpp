#include <comp.hpp>
#include <integratorcf.hpp>
#include <python_ngstd.hpp>
#include "extrapolate.hpp"
#include "extended.hpp"
using namespace ngcomp;
using namespace ngstpm;

// ---------------------------------------------------------------------------
// Measures on point clouds of the extended elements (ngstpm/extended.py).
// A PointCloud is a list of cells; cell c has an element K = el[c] and
// physical points (in general outside K) with signed weights, computed once in
// Python (X.gap_quad). At a point the integration point is a point of K outside
// its reference element (reference coordinates as MoveTo finds them): trial
// functions, TEST functions and GridFunctions are K's polynomials there, x, y
// the physical point. This is the one place where test functions are
// extrapolated; Extrapolate, PathIntegral, RegionIntegral keep their rule.
//  - BilinearForm: split off in Python (ngstpm/measure.py) and assembled by a
//    CloudGroup, one special element per cell carrying the dofs of K.
//  - LinearForm: CloudLFI (element K gets its cells). Integrate: the override.
//  - X.dx (volume set): plus the ordinary dx on the elements `volume` (D_h),
//    with bonus_intorder; in a BilinearForm the Python hook adds that part.
//  - Per-point vectors (X.nu on X.dGamma, X.nS on X.dS): CloudVectorCF reads
//    them through a thread-local binding (cloud, cell) set while a cell is
//    evaluated, and the point number i of the rule (ip.Nr()); without that
//    binding it raises.
//  - Two-element cells (X.dS): cell c has elements a = el[c], b = el2[c]; the
//    special element carries the dofs of both. X.a(w), X.b(w): a trial/test
//    function becomes a proxy with a SideDiffOp (its base operator on element
//    a / b at the point); any other CF w (GridFunctions, coordinates) a
//    SideValueCF (w at the point mapped on a / b, through the binding). A bare
//    trial/test function or GridFunction under X.dS raises.
// ---------------------------------------------------------------------------

namespace {

class PointCloud
{
public:
  shared_ptr<MeshAccess> ma;
  string name;                          // the measure, for messages
  Array<int> el;                        // cell -> element (element a of a side)
  Array<int> el2;                       // two: cell -> element b
  bool two = false;                     // two elements per cell (X.dS)
  Array<size_t> first;                  // cell c: points first[c] .. first[c+1]-1
  Array<Vec<2>> pts;                    // physical points
  Array<double> w;                      // signed weights
  Array<Vec<2>> vec;                    // per-point vectors (X.nu, X.nS), empty: none
  std::map<int, Array<size_t>> cells;   // element -> its cells (as a or b)

  size_t NCells () const { return el.Size(); }
  size_t NPoints (size_t c) const { return first[c+1] - first[c]; }
  double Weight (size_t c, size_t i) const { return w[first[c] + i]; }
  int NEl () const { return two ? 2 : 1; }
  int El (size_t c, int which) const { return which ? el2[c] : el[c]; }

  // the points of cell c as integration points of its element `which` (0: a, 1: b), outside its
  // reference element; point i has ip.Nr() = i
  const BaseMappedIntegrationRule & Rule (size_t c, LocalHeap & lh, int which = 0) const
  {
    const ElementTransformation & trafo = ma->GetTrafo (ElementId(VOL, El(c, which)), lh);
    IntegrationPoint ipc(1.0/3, 1.0/3, 0, 0);
    MappedIntegrationPoint<2,2> centre(ipc, trafo);
    IntegrationRule & ir = *new (lh) IntegrationRule (NPoints(c), lh);
    for (size_t i = 0; i < NPoints(c); i++) { ir[i] = MoveTo<2> (centre, pts[first[c] + i]); ir[i].SetNr (i); }
    return trafo (ir, lh);
  }
};

// The cell being evaluated, per thread (assembly of a cell, a linear form element, Integrate),
// with its rules on a and b.
struct CloudBinding { const PointCloud * pc; size_t c; const BaseMappedIntegrationRule * mir[2]; };
thread_local const CloudBinding * cloud_binding = nullptr;

class CloudGuard
{
  CloudBinding b;
  const CloudBinding * prev;
public:
  CloudGuard (const PointCloud & pc, size_t c, const BaseMappedIntegrationRule * a,
              const BaseMappedIntegrationRule * bb = nullptr)
    : b{&pc, c, {a, bb}}, prev(cloud_binding) { cloud_binding = &b; }
  ~CloudGuard () { cloud_binding = prev; }
  CloudGuard (const CloudGuard &) = delete;
  CloudGuard & operator= (const CloudGuard &) = delete;
};

// the number i in its cell of the point mip of the bound cell of pc; raises if pc is not bound
size_t BoundPoint (const PointCloud & pc, const string & what, const BaseMappedIntegrationPoint & mip)
{
  auto b = cloud_binding;
  if (!b || b->pc != &pc) throw Exception (what + " is defined only under " + pc.name);
  int i = mip.IP().Nr();
  if (i < 0 || size_t(i) >= pc.NPoints (b->c))
    throw Exception (what + ": a point that is not a point of the bound cell of " + pc.name);
  return i;
}

// X.nu, X.nS: the per-point vector of the cloud, valid only while one of its cells is bound
class CloudVectorCF : public CoefficientFunction
{
  shared_ptr<PointCloud> pc;
  string name;
public:
  CloudVectorCF (shared_ptr<PointCloud> apc, string aname) : CoefficientFunction(2), pc(apc), name(aname)
  {
    if (pc->vec.Size() != pc->pts.Size()) throw Exception (name + ": the cloud " + pc->name + " has no vectors");
  }
  string GetDescription () const override { return name; }
  using CoefficientFunction::Evaluate;
  double Evaluate (const BaseMappedIntegrationPoint & mip) const override
  { throw Exception (name + ": a vector"); }
  void Evaluate (const BaseMappedIntegrationPoint & mip, FlatVector<> result) const override
  {
    size_t i = BoundPoint (*pc, name, mip);
    auto & v = pc->vec[pc->first[cloud_binding->c] + i];
    result(0) = v(0); result(1) = v(1);
  }
};

const char * SideName (int which) { return which ? "X.b" : "X.a"; }

// X.a(u), X.b(u) of a trial/test function u: u's operator on element a / b of the side. Only the
// assembler of a two-element cloud evaluates it (with that element's finite element and point).
class SideDiffOp : public DifferentialOperator
{
  shared_ptr<DifferentialOperator> base;
public:
  shared_ptr<PointCloud> pc;
  int which;                                             // 0: a, 1: b
  SideDiffOp (shared_ptr<DifferentialOperator> abase, shared_ptr<PointCloud> apc, int awhich)
    : DifferentialOperator(abase->Dim(), abase->BlockDim(), abase->VB(), abase->DiffOrder()),
      base(abase), pc(apc), which(awhich)
  { SetDimensions (abase->Dimensions()); }
  string Name () const override { return string(SideName(which)) + "(" + base->Name() + ")"; }
  bool SupportsVB (VorB vb) const override { return base->SupportsVB(vb); }
  IntRange UsedDofs (const FiniteElement & fel) const override { return base->UsedDofs(fel); }
  void CalcMatrix (const FiniteElement & fel, const BaseMappedIntegrationPoint & mip,
                   BareSliceMatrix<double,ColMajor> mat, LocalHeap & lh) const override
  {
    BoundPoint (*pc, string(SideName(which)) + "(...)", mip);
    base->CalcMatrix (fel, mip, mat, lh);
  }
  void CalcMatrix (const FiniteElement & fel, const SIMD_BaseMappedIntegrationRule & mir,
                   BareSliceMatrix<SIMD<double>> mat) const override
  { throw Exception (string(SideName(which)) + "(...) is defined only under " + pc->name); }
};

// X.a(w), X.b(w) of a CF without trial/test functions: w at the point mapped on element a / b.
// Opaque to tree traversal (InputCoefficientFunctions is empty).
class SideValueCF : public CoefficientFunction
{
  shared_ptr<CoefficientFunction> cf;
  shared_ptr<PointCloud> pc;
  int which;
public:
  SideValueCF (shared_ptr<CoefficientFunction> acf, shared_ptr<PointCloud> apc, int awhich)
    : CoefficientFunction(acf->Dimension()), cf(acf), pc(apc), which(awhich)
  { SetDimensions (acf->Dimensions()); }
  using CoefficientFunction::Evaluate;
  double Evaluate (const BaseMappedIntegrationPoint & mip) const override
  {
    double val;
    Evaluate (mip, FlatVector<> (1, &val));
    return val;
  }
  void Evaluate (const BaseMappedIntegrationPoint & mip, FlatVector<> result) const override
  {
    size_t i = BoundPoint (*pc, string(SideName(which)) + "(...)", mip);
    const BaseMappedIntegrationPoint & on = (*cloud_binding->mir[which])[i];
    auto ud = on.GetTransformation().PushUserData();    // w sees a plain point, no integrator caches
    cf->Evaluate (on, result);
  }
};

int Which (const ProxyFunction & p)
{
  auto sd = dynamic_cast<const SideDiffOp*> (p.Evaluator().get());
  return sd ? sd->which : 0;
}

// specialcf.normal and specialcf.tangential have no meaning at the points of a cloud (the
// tangential CF has no description of its own: its type name)
void RefuseFacetVectors (const string & name, CoefficientFunction & node)
{
  string d = node.GetDescription();
  if (d == "normal vector")
    throw Exception (name + ": specialcf.normal is not defined at the points of this measure");
  if (d.find ("TangentialVectorCF") != string::npos)
    throw Exception (name + ": specialcf.tangential is not defined at the points of this measure");
}

// the trial and test functions of cf; cf scalar; specialcf.normal, specialcf.tangential have no
// meaning on a cloud. On a two-element cloud every trial/test function, GridFunction and
// specialcf.mesh_size must be wrapped in X.a / X.b.
void Proxies (const PointCloud & pc, CoefficientFunction & cf, Array<ProxyFunction*> & trial,
              Array<ProxyFunction*> & test)
{
  const string & name = pc.name;
  if (cf.Dimension() != 1) throw Exception (name + ": scalar integrand expected");
  cf.TraverseTree ([&] (CoefficientFunction & node)
  {
    RefuseFacetVectors (name, node);
    if (pc.two && dynamic_cast<GridFunctionCoefficientFunction*> (&node))
      throw Exception (name + ": a GridFunction under this measure must be wrapped in X.a(...) or X.b(...)");
    if (pc.two && node.GetDescription().find ("MeshSizeCF") != string::npos)
      throw Exception (name + ": specialcf.mesh_size under this measure must be wrapped in X.a(...), X.b(...) "
                       "or X.avg(...) to choose the element of the side");
    auto p = dynamic_cast<ProxyFunction*> (&node);
    if (!p) return;
    if (dynamic_cast<const ExtrapolateDiffOp*> (p->Evaluator().get()))
      throw Exception (name + ": no .Extrapolate() under this measure; functions are extrapolated "
                       "to its points automatically");
    auto sd = dynamic_cast<const SideDiffOp*> (p->Evaluator().get());
    if (pc.two && !sd)
      throw Exception (name + ": bare trial/test function '" + p->Evaluator()->Name() + "'; wrap it in "
                       "X.a(...), X.b(...) (or X.avg, X.jump) to choose the element of the side");
    if (sd && sd->pc.get() != &pc)
      throw Exception (sd->Name() + " is defined only under " + sd->pc->name);
    auto & list = p->IsTestFunction() ? test : trial;
    if (!list.Contains(p)) list.Append (p);
  });
}

// Assembly of cf on the cells: rows the test functions, columns the trial functions,
// both of the form's space fes on the cell's element(s) (X.a/X.b: element a/b of a side).
class CloudAssembler
{
public:
  shared_ptr<PointCloud> pc;
  shared_ptr<CoefficientFunction> cf;
  shared_ptr<FESpace> fes;
  bool condense;
  Array<ProxyFunction*> trial, test;

  CloudAssembler (shared_ptr<PointCloud> apc, shared_ptr<CoefficientFunction> acf, shared_ptr<FESpace> afes,
                  bool acondense)
    : pc(apc), cf(acf), fes(afes), condense(acondense)
  {
    Proxies (*pc, *cf, trial, test);
    if (fes->GetMeshAccess() != pc->ma) throw Exception (pc->name + ": the form's space is not on the mesh of the measure");
    for (auto p : trial) if (p->GetFESpace() != fes) throw Exception (pc->name + ": trial function of another space than the form's");
    for (auto p : test) if (p->GetFESpace() != fes) throw Exception (pc->name + ": test function of another space than the form's");
  }

  // the dofs of the cell's element(s), a regular dof of a and b once; pos[w][j]: the position of
  // dof j of element w. condense=True: element-local or hidden dofs become NO_DOF_NR
  void Dofs (size_t c, Array<DofId> & dn, Array<int> (&pos)[2]) const
  {
    Array<DofId> d;
    dn.SetSize0();
    for (int w = 0; w < pc->NEl(); w++)
      {
        fes->GetDofNrs (ElementId(VOL, pc->El(c, w)), d);
        pos[w].SetSize (d.Size());
        for (size_t j = 0; j < d.Size(); j++)
          {
            int at = (w && IsRegularDof(d[j])) ? dn.Pos (d[j]) : -1;
            if (at < 0) { at = dn.Size(); dn.Append (d[j]); }
            pos[w][j] = at;
          }
      }
    if (condense)
      for (auto & x : dn)
        if (IsRegularDof(x) && (fes->GetDofCouplingType(x) & CONDENSABLE_DOF)) x = NO_DOF_NR;
  }

  void Dofs (size_t c, Array<DofId> & dn) const
  {
    Array<int> pos[2];
    Dofs (c, dn, pos);
  }

  // emit(dofs, elmat, ei, lh): rows and columns the dofs of the cell's element(s)
  template <typename EMIT>
  void Assemble (size_t c, LocalHeap & lh, EMIT && emit) const
  {
    HeapReset hr(lh);
    int nw = pc->NEl();
    const FiniteElement * fel[2] = { nullptr, nullptr };
    Array<DofId> d;
    for (int w = 0; w < nw; w++) fel[w] = &fes->GetFE (ElementId(VOL, pc->El(c, w)), lh);
    if (condense)                         // the dofs the integrand uses must be global
      for (auto plist : { &trial, &test })
        for (auto p : *plist)
          {
            int w = Which (*p);
            fes->GetDofNrs (ElementId(VOL, pc->El(c, w)), d);
            for (auto j : p->Evaluator()->UsedDofs (*fel[w]))
              if (IsRegularDof(d[j]) && (fes->GetDofCouplingType(d[j]) & CONDENSABLE_DOF))
                throw Exception (pc->name + " with condense=True: '" + p->Evaluator()->Name() + "' has element-local or "
                                 "hidden dofs on element " + ToString(pc->El(c, w)) + "; the dofs of the extended "
                                 "elements must be global (X.setup(fes) before creating the form)");
          }
    Array<DofId> dn;
    Array<int> pos[2];
    Dofs (c, dn, pos);
    const BaseMappedIntegrationRule * mir[2] = { &pc->Rule (c, lh, 0), nw > 1 ? &pc->Rule (c, lh, 1) : nullptr };
    CloudGuard guard (*pc, c, mir[0], mir[1]);
    size_t np = mir[0]->Size(), n = dn.Size();
    FlatMatrix<double> M(n, n, lh);
    M = 0.0;
    auto & trafo = const_cast<ElementTransformation&> (mir[0]->GetTransformation());
    ProxyUserData ud;
    trafo.userdata = &ud;
    ud.fel = fel[0];
    ud.lh = &lh;
    for (auto p : trial)
      for (auto t : test)
        {
          HeapReset hr2(lh);
          int wp = Which (*p), wt = Which (*t);
          size_t dp = p->Dimension(), dt = t->Dimension(), ndp = fel[wp]->GetNDof(), ndt = fel[wt]->GetNDof();
          FlatMatrix<double> val(np, 1, lh), coef(np, dt * dp, lh), Mpt(ndt, ndp, lh);
          Mpt = 0.0;
          for (size_t l = 0; l < dt; l++)
            for (size_t k = 0; k < dp; k++)
              {
                ud.trialfunction = p; ud.trial_comp = k;
                ud.testfunction = t; ud.test_comp = l;
                cf->Evaluate (*mir[0], val);
                coef.Col(l * dp + k) = val.Col(0);
              }
          for (size_t i = 0; i < np; i++)
            {
              if (L2Norm (coef.Row(i)) == 0.0) continue;
              HeapReset hr3(lh);
              FlatMatrix<double> dmat(dt, dp, lh);
              for (size_t l = 0; l < dt; l++)
                for (size_t k = 0; k < dp; k++) dmat(l, k) = coef(i, l * dp + k);
              FlatMatrix<double,ColMajor> bt(dt, ndt, lh), bp(dp, ndp, lh);
              bt = 0.0; bp = 0.0;
              t->Evaluator()->CalcMatrix (*fel[wt], (*mir[wt])[i], bt, lh);
              p->Evaluator()->CalcMatrix (*fel[wp], (*mir[wp])[i], bp, lh);
              Mpt += pc->Weight (c, i) * Trans(bt) * (dmat * bp);
            }
          for (size_t r = 0; r < ndt; r++)
            for (size_t s = 0; s < ndp; s++) M(pos[wt][r], pos[wp][s]) += Mpt(r, s);
        }
    trafo.userdata = nullptr;
    emit (FlatArray<DofId>(dn), M, ElementId(VOL, pc->el[c]), lh);
  }
};

class CloudGroup : public SpecialElementGroup
{
public:
  CloudAssembler A;
  CloudGroup (shared_ptr<PointCloud> pc, shared_ptr<CoefficientFunction> cf, shared_ptr<FESpace> fes, bool condense)
    : A(pc, cf, fes, condense) { }
  int GetNElements () override { return A.pc->NCells(); }
  void GetDofNrs (std::function<void(int,FlatArray<DofId>)> eldofs) override
  {
    Array<DofId> dn;
    for (size_t c = 0; c < A.pc->NCells(); c++) { A.Dofs (c, dn); eldofs (c, dn); }
  }
  void Assemble (std::function<void(FlatArray<DofId>,FlatArray<DofId>,FlatMatrix<double>,ElementId,LocalHeap&)> addelmat,
                 LocalHeap & lh) override
  {
    for (size_t c = 0; c < A.pc->NCells(); c++)
      A.Assemble (c, lh, [&] (FlatArray<DofId> dn, FlatMatrix<double> M, ElementId ei, LocalHeap & lh)
                  { addelmat (dn, dn, M, ei, lh); });
  }
};

// Linear forms: element K gets the cells of K (on a side: the test functions of its role, a or b);
// plus, for X.dx, the ordinary integrator on volume.
class CloudLFI : public LinearFormIntegrator
{
  shared_ptr<PointCloud> pc;
  shared_ptr<CoefficientFunction> cf;
  shared_ptr<BitArray> volume;
  shared_ptr<LinearFormIntegrator> vol;
  Array<ProxyFunction*> test;

public:
  CloudLFI (shared_ptr<PointCloud> apc, shared_ptr<CoefficientFunction> acf, shared_ptr<BitArray> avolume,
            shared_ptr<LinearFormIntegrator> avol)
    : pc(apc), cf(acf), volume(avolume), vol(avol)
  {
    Array<ProxyFunction*> trial;
    Proxies (*pc, *cf, trial, test);
    if (trial.Size()) throw Exception (pc->name + " in a LinearForm: trial function in the integrand");
    // an integrand that is identically 0 (NGSolve simplifies e.g. CF(0) * v to a zero CF, which has
    // no test function) contributes nothing, as in NGSolve's own linear forms
    if (test.Size() == 0 && !cf->IsZeroCF())
      throw Exception (pc->name + " in a LinearForm: no test function in the integrand");
    for (auto t : test)
      if (t->GetFESpace()->GetMeshAccess() != pc->ma)
        throw Exception (pc->name + " in a LinearForm: the test function's space is not on the mesh of the measure");
  }

  VorB VB () const override { return VOL; }
  bool BoundaryForm () const override { return false; }
  string Name () const override { return "CloudLFI"; }

  void CalcElementVector (const FiniteElement & fel, const ElementTransformation & eltrans,
                          FlatVector<double> elvec, LocalHeap & lh) const override
  {
    int K = eltrans.GetElementNr();
    elvec = 0.0;
    if (vol && volume->Test(K)) vol->CalcElementVector (fel, eltrans, elvec, lh);
    auto it = pc->cells.find (K);
    if (it == pc->cells.end() || test.Size() == 0) return;     // test empty: a zero integrand
    for (ProxyFunction * t : test)        // the form's space is not visible here: its element's dof count
      {
        HeapReset hr(lh);
        if (t->GetFESpace()->GetFE (ElementId(VOL, K), lh).GetNDof() != fel.GetNDof())
          throw Exception (pc->name + " in a LinearForm: test function of another space than the form's");
      }
    for (size_t c : it->second)
      {
        HeapReset hr(lh);
        int w = pc->El(c, 0) == K ? 0 : 1;              // K's role in the cell
        const BaseMappedIntegrationRule * mir[2] = { &pc->Rule (c, lh, 0), pc->two ? &pc->Rule (c, lh, 1) : nullptr };
        CloudGuard guard (*pc, c, mir[0], mir[1]);
        size_t np = mir[w]->Size();
        auto & trafo = const_cast<ElementTransformation&> (mir[w]->GetTransformation());
        ProxyUserData ud;
        ud.fel = &fel;
        ud.lh = &lh;
        trafo.userdata = &ud;
        for (ProxyFunction * t : test)
          {
            if (Which (*t) != w) continue;
            HeapReset hr2(lh);
            size_t dt = t->Dimension();
            FlatMatrix<double> val(np, 1, lh), coef(np, dt, lh);
            for (size_t l = 0; l < dt; l++)
              {
                ud.testfunction = t; ud.test_comp = l;
                cf->Evaluate (*mir[w], val);
                coef.Col(l) = val.Col(0);
              }
            FlatMatrix<double,ColMajor> bt(dt, elvec.Size(), lh);
            for (size_t i = 0; i < np; i++)
              {
                bt = 0.0;
                t->Evaluator()->CalcMatrix (fel, (*mir[w])[i], bt, lh);
                elvec += pc->Weight (c, i) * (Trans(bt) * coef.Row(i));
              }
          }
        trafo.userdata = nullptr;
      }
  }
};

// ew nonempty (element_wise): each cell's sum is added to the entry of its element (element a)
double IntegrateCloud (const PointCloud & pc, CoefficientFunction & cf, LocalHeap & lh, FlatVector<double> ew)
{
  Array<ProxyFunction*> trial, test;
  Proxies (pc, cf, trial, test);
  if (trial.Size() || test.Size()) throw Exception ("Integrate(cf * " + pc.name + "): trial or test function in cf");
  double sum = 0;
  for (size_t c = 0; c < pc.NCells(); c++)
    {
      HeapReset hr(lh);
      const BaseMappedIntegrationRule * mir[2] = { &pc.Rule (c, lh, 0), pc.two ? &pc.Rule (c, lh, 1) : nullptr };
      CloudGuard guard (pc, c, mir[0], mir[1]);
      FlatMatrix<double> val(mir[0]->Size(), 1, lh);
      cf.Evaluate (*mir[0], val);
      double cell = 0;
      for (size_t i = 0; i < mir[0]->Size(); i++) cell += pc.Weight (c, i) * val(i, 0);
      sum += cell;
      if (ew.Size()) ew(pc.el[c]) += cell;
    }
  return sum;
}

class CloudIntegral : public Integral
{
public:
  shared_ptr<PointCloud> pc;
  shared_ptr<BitArray> volume;          // X.dx: the elements of the ordinary part (D_h); nullptr: the cloud only
  CloudIntegral (shared_ptr<CoefficientFunction> acf, const DifferentialSymbol & adx, shared_ptr<PointCloud> apc,
                 shared_ptr<BitArray> avolume)
    : Integral(acf, adx), pc(apc), volume(avolume) { }

  DifferentialSymbol Ordinary () const
  {
    DifferentialSymbol d(VOL);
    d.definedonelements = volume;
    d.bonus_intorder = dx.bonus_intorder;
    return d;
  }

  // element_wise: a cell's sum goes to its element (on a side, element a), plus the ordinary part (X.dx)
  double Integrate (const MeshAccess & ma, FlatVector<double> ew) override
  {
    if (&ma != pc->ma.get()) throw Exception ("Integrate(cf * " + pc->name + "): mesh is not the mesh of the measure");
    LocalHeap lh(10000000, "cloud-integrate");
    double sum = IntegrateCloud (*pc, *cf, lh, ew);
    if (volume) sum += Integral(cf, Ordinary()).Integrate (ma, ew);
    return sum;
  }
  Complex Integrate (const MeshAccess & ma, FlatVector<Complex> ew) override
  { throw Exception (pc->name + ": complex Integrate is not implemented"); }
  shared_ptr<LinearFormIntegrator> MakeLinearFormIntegrator () const override
  {
    return make_shared<CloudLFI> (pc, cf, volume, volume ? Integral(cf, Ordinary()).MakeLinearFormIntegrator() : nullptr);
  }
  shared_ptr<BilinearFormIntegrator> MakeBilinearFormIntegrator () const override
  {
    throw Exception (pc->name + ": add it to a BilinearForm with += after `import ngstpm`, "
                     "not through a BilinearFormIntegrator");
  }
  shared_ptr<Integral> CreateSameIntegralType (shared_ptr<CoefficientFunction> acf) override
  { return make_shared<CloudIntegral> (acf, dx, pc, volume); }
};

class CloudDifferentialSymbol : public DifferentialSymbol
{
public:
  shared_ptr<PointCloud> pc;
  shared_ptr<BitArray> volume;
  CloudDifferentialSymbol (shared_ptr<PointCloud> apc, shared_ptr<BitArray> avolume, int bonus)
    : DifferentialSymbol(VOL, VOL, false, bonus), pc(apc), volume(avolume) { }
  shared_ptr<Integral> MakeIntegral (shared_ptr<CoefficientFunction> cf) const override
  { return make_shared<CloudIntegral> (cf, *this, pc, volume); }
};

} // namespace

void ExportExtended (py::module & m)
{
  typedef py::array_t<int, py::array::c_style | py::array::forcecast> IntArray;
  typedef py::array_t<double, py::array::c_style | py::array::forcecast> DoubleArray;

  py::class_<PointCloud, shared_ptr<PointCloud>> (m, "PointCloud",
      "Quadrature points of a measure of the extended elements, in cells: cell c has element\n"
      "elements[c] and the points offsets[c] .. offsets[c+1]-1 (physical, in general outside\n"
      "the element; points (n, 2), signed weights (n,)). 2D. elements2: a second element per cell\n"
      "(sides: a = elements[c], b = elements2[c]); vectors (n, 2): one vector per point (X.nu, X.nS).")
    .def (py::init ([] (shared_ptr<MeshAccess> ma, string name, IntArray elements, IntArray offsets,
                        DoubleArray points, DoubleArray weights, std::optional<DoubleArray> vectors,
                        std::optional<IntArray> elements2)
                    {
                      if (ma->GetDimension() != 2) throw Exception ("PointCloud: 2D only");
                      size_t nc = elements.size(), n = weights.size();
                      if (size_t(offsets.size()) != nc + 1 || offsets.at(0) != 0 || size_t(offsets.at(nc)) != n
                          || points.ndim() != 2 || size_t(points.shape(0)) != n || points.shape(1) != 2)
                        throw Exception ("PointCloud: offsets (ncell + 1, from 0 to n), points (n, 2), weights (n,)");
                      if (vectors && (vectors->ndim() != 2 || size_t(vectors->shape(0)) != n || vectors->shape(1) != 2))
                        throw Exception ("PointCloud: vectors (n, 2)");
                      if (elements2 && size_t(elements2->size()) != nc)
                        throw Exception ("PointCloud: elements2 (ncell,)");
                      auto pc = new PointCloud;
                      pc->ma = ma; pc->name = name; pc->two = bool(elements2);
                      for (size_t c = 0; c < nc; c++)
                        {
                          int e = elements.at(c);
                          if (e < 0 || size_t(e) >= ma->GetNE(VOL) || offsets.at(c + 1) < offsets.at(c))
                            throw Exception ("PointCloud: bad element number or offsets");
                          pc->el.Append (e);
                          pc->first.Append (offsets.at(c));
                          pc->cells[e].Append (c);
                          if (!elements2) continue;
                          int e2 = elements2->at(c);
                          if (e2 < 0 || size_t(e2) >= ma->GetNE(VOL) || e2 == e)
                            throw Exception ("PointCloud: bad second element number");
                          pc->el2.Append (e2);
                          pc->cells[e2].Append (c);
                        }
                      pc->first.Append (n);
                      for (size_t i = 0; i < n; i++)
                        {
                          pc->pts.Append (Vec<2> (points.at(i, 0), points.at(i, 1)));
                          pc->w.Append (weights.at(i));
                          if (vectors) pc->vec.Append (Vec<2> (vectors->at(i, 0), vectors->at(i, 1)));
                        }
                      return pc;
                    }),
          py::arg("mesh"), py::arg("name"), py::arg("elements"), py::arg("offsets"), py::arg("points"),
          py::arg("weights"), py::arg("vectors") = py::none(), py::arg("elements2") = py::none())
    .def_property_readonly ("name", [] (PointCloud & self) { return self.name; })
    .def_property_readonly ("ncell", [] (PointCloud & self) { return self.NCells(); });

  m.def ("CloudVector", [] (shared_ptr<PointCloud> pc, string name) -> shared_ptr<CoefficientFunction>
         { return make_shared<CloudVectorCF> (pc, name); }, py::arg("cloud"), py::arg("name"),
         "The vectors of the cloud's points (X.nu) as a vector CF; valid only under the cloud's measure.");

  m.def ("CloudSide", [] (shared_ptr<CoefficientFunction> cf, int which, shared_ptr<PointCloud> pc)
         -> shared_ptr<CoefficientFunction>
  {
    string what = SideName (which);
    if (!pc->two) throw Exception (what + ": the cloud " + pc->name + " has one element per cell");
    if (auto proxy = dynamic_pointer_cast<ProxyFunction> (cf))
      {
        if (dynamic_cast<const SideDiffOp*> (proxy->Evaluator().get()) || dynamic_cast<const ExtrapolateDiffOp*> (proxy->Evaluator().get()))
          throw Exception (what + ": the trial/test function is already wrapped (X.a, X.b or Extrapolate)");
        return make_shared<ProxyFunction> (proxy->GetFESpace(), proxy->IsTestFunction(), proxy->IsComplex(),
                                           make_shared<SideDiffOp> (proxy->Evaluator(), pc, which),
                                           nullptr, nullptr, nullptr, nullptr, nullptr);
      }
    bool proxies = false;
    cf->TraverseTree ([&] (CoefficientFunction & node)
                      {
                        RefuseFacetVectors (what + " on " + pc->name, node);
                        proxies = proxies || dynamic_cast<ProxyFunction*> (&node);
                      });
    if (proxies)
      throw Exception (what + ": wrap each trial/test function on its own (" + what + "(u) * "
                       + what + "(v), " + what + "(grad(u))), not an expression containing them");
    return make_shared<SideValueCF> (cf, pc, which);
  }, py::arg("cf"), py::arg("which"), py::arg("cloud"),
  "X.a(cf) (which = 0) or X.b(cf) (which = 1) on a two-element cloud: a trial/test function (also\n"
  "grad(u), a component of a compound space) on element a / b; a CF without trial/test functions\n"
  "(GridFunctions, coordinates) evaluated at the point mapped on element a / b.");

  py::class_<CloudDifferentialSymbol, DifferentialSymbol> (m, "CloudDifferentialSymbol",
      "Integration over a PointCloud (X.dgap); with volume (a BitArray), plus the ordinary dx on\n"
      "those elements with bonus_intorder (X.dx). Trial, test functions and GridFunctions are\n"
      "the polynomials of the cell's element at the points (test functions extrapolated here).")
    .def (py::init ([] (shared_ptr<PointCloud> pc, shared_ptr<BitArray> volume, int bonus_intorder)
                    { return new CloudDifferentialSymbol (pc, volume, bonus_intorder); }),
          py::arg("cloud"), py::arg("volume") = nullptr, py::arg("bonus_intorder") = 0)
    .def ("__call__", [] (CloudDifferentialSymbol & self, int bonus_intorder)
          { return new CloudDifferentialSymbol (self.pc, self.volume, bonus_intorder); },
          py::arg("bonus_intorder") = 0, "the same measure; bonus_intorder for the ordinary part (X.dx)");

  py::class_<CloudIntegral, Integral, shared_ptr<CloudIntegral>> (m, "CloudIntegral")
    .def_property_readonly ("cloud", [] (CloudIntegral & self) { return self.pc; })
    .def_property_readonly ("volume", [] (CloudIntegral & self) { return self.volume; })
    .def_property_readonly ("bonus_intorder", [] (CloudIntegral & self) { return self.dx.bonus_intorder; });

  m.def ("_AddCloudIntegral", [] (shared_ptr<BilinearForm> bf, shared_ptr<CloudIntegral> igl)
  {
    auto fes = bf->GetTrialSpace();
    if (bf->GetTestSpace() != fes) throw Exception (igl->pc->name + ": one space for trial and test functions");
    bf->Add (make_shared<CloudGroup> (igl->pc, igl->cf, fes, bf->UsesEliminateInternal()));
  }, py::arg("bf"), py::arg("integral"), "bf += the cloud part of the integral (not the ordinary part of X.dx)");
}
