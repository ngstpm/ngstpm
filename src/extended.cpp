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
//  - Per-point vectors (X.nu on X.dGamma): CloudVectorCF reads them through a
//    thread-local binding (cloud, cell) set while a cell is evaluated, and the
//    point number i of the rule (ip.Nr()); without that binding it raises.
// ---------------------------------------------------------------------------

namespace {

class PointCloud
{
public:
  shared_ptr<MeshAccess> ma;
  string name;                          // the measure, for messages
  Array<int> el;                        // cell -> element
  Array<size_t> first;                  // cell c: points first[c] .. first[c+1]-1
  Array<Vec<2>> pts;                    // physical points
  Array<double> w;                      // signed weights
  Array<Vec<2>> vec;                    // per-point vectors (X.nu), empty: none
  std::map<int, Array<size_t>> cells;   // element -> its cells

  size_t NCells () const { return el.Size(); }
  size_t NPoints (size_t c) const { return first[c+1] - first[c]; }
  double Weight (size_t c, size_t i) const { return w[first[c] + i]; }

  // the points of cell c as integration points of its element, outside its reference element;
  // point i has ip.Nr() = i
  const BaseMappedIntegrationRule & Rule (size_t c, LocalHeap & lh) const
  {
    const ElementTransformation & trafo = ma->GetTrafo (ElementId(VOL, el[c]), lh);
    IntegrationPoint ipc(1.0/3, 1.0/3, 0, 0);
    MappedIntegrationPoint<2,2> centre(ipc, trafo);
    IntegrationRule & ir = *new (lh) IntegrationRule (NPoints(c), lh);
    for (size_t i = 0; i < NPoints(c); i++) { ir[i] = MoveTo<2> (centre, pts[first[c] + i]); ir[i].SetNr (i); }
    return trafo (ir, lh);
  }
};

// The cell being evaluated, per thread (assembly of a cell, a linear form element, Integrate).
struct CloudBinding { const PointCloud * pc; size_t c; };
thread_local const CloudBinding * cloud_binding = nullptr;

class CloudGuard
{
  CloudBinding b;
  const CloudBinding * prev;
public:
  CloudGuard (const PointCloud & pc, size_t c) : b{&pc, c}, prev(cloud_binding) { cloud_binding = &b; }
  ~CloudGuard () { cloud_binding = prev; }
  CloudGuard (const CloudGuard &) = delete;
  CloudGuard & operator= (const CloudGuard &) = delete;
};

// the number in the cloud of the point mip of the bound cell of pc; raises if pc is not bound
size_t BoundPoint (const PointCloud & pc, const string & what, const BaseMappedIntegrationPoint & mip)
{
  auto b = cloud_binding;
  if (!b || b->pc != &pc) throw Exception (what + " is defined only under " + pc.name);
  int i = mip.IP().Nr();
  if (i < 0 || size_t(i) >= pc.NPoints (b->c))
    throw Exception (what + ": a point that is not a point of the bound cell of " + pc.name);
  return pc.first[b->c] + i;
}

// X.nu: the per-point vector of the cloud, valid only while one of its cells is bound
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
    auto & v = pc->vec[BoundPoint (*pc, name, mip)];
    result(0) = v(0); result(1) = v(1);
  }
};

// the trial and test functions of cf; cf scalar; specialcf.normal has no meaning on a cloud
void Proxies (const string & name, CoefficientFunction & cf, Array<ProxyFunction*> & trial,
              Array<ProxyFunction*> & test)
{
  if (cf.Dimension() != 1) throw Exception (name + ": scalar integrand expected");
  cf.TraverseTree ([&] (CoefficientFunction & node)
  {
    if (node.GetDescription() == "normal vector")
      throw Exception (name + ": specialcf.normal is not defined at the points of this measure");
    auto p = dynamic_cast<ProxyFunction*> (&node);
    if (!p) return;
    if (dynamic_cast<const ExtrapolateDiffOp*> (p->Evaluator().get()))
      throw Exception (name + ": no .Extrapolate() under this measure; functions are extrapolated "
                       "to its points automatically");
    auto & list = p->IsTestFunction() ? test : trial;
    if (!list.Contains(p)) list.Append (p);
  });
}

// Assembly of cf on the cells: rows the test functions, columns the trial functions,
// both of the form's space fes on the cell's element.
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
    Proxies (pc->name, *cf, trial, test);
    if (fes->GetMeshAccess() != pc->ma) throw Exception (pc->name + ": the form's space is not on the mesh of the measure");
    for (auto p : trial) if (p->GetFESpace() != fes) throw Exception (pc->name + ": trial function of another space than the form's");
    for (auto p : test) if (p->GetFESpace() != fes) throw Exception (pc->name + ": test function of another space than the form's");
  }

  // condense=True: the element-local or hidden dofs of the cell's element become NO_DOF_NR
  void Dofs (size_t c, Array<DofId> & dn) const
  {
    fes->GetDofNrs (ElementId(VOL, pc->el[c]), dn);
    if (condense)
      for (auto & d : dn)
        if (IsRegularDof(d) && (fes->GetDofCouplingType(d) & CONDENSABLE_DOF)) d = NO_DOF_NR;
  }

  // emit(dofs, elmat, ei, lh): rows and columns the dofs of the cell's element
  template <typename EMIT>
  void Assemble (size_t c, LocalHeap & lh, EMIT && emit) const
  {
    HeapReset hr(lh);
    ElementId ei(VOL, pc->el[c]);
    const FiniteElement & fel = fes->GetFE (ei, lh);
    Array<DofId> dn;
    fes->GetDofNrs (ei, dn);
    if (condense)                         // the dofs the integrand uses must be global
      for (auto plist : { &trial, &test })
        for (auto p : *plist)
          for (auto j : p->Evaluator()->UsedDofs (fel))
            if (IsRegularDof(dn[j]) && (fes->GetDofCouplingType(dn[j]) & CONDENSABLE_DOF))
              throw Exception (pc->name + " with condense=True: '" + p->Evaluator()->Name() + "' has element-local or hidden "
                               "dofs on element " + ToString(ei.Nr()) + "; the dofs of the extended elements "
                               "must be global (X.setup(fes) before creating the form)");
    Dofs (c, dn);
    const BaseMappedIntegrationRule & mir = pc->Rule (c, lh);
    CloudGuard guard (*pc, c);
    size_t np = mir.Size(), nd = fel.GetNDof();
    FlatMatrix<double> M(nd, nd, lh);
    M = 0.0;
    auto & trafo = const_cast<ElementTransformation&> (mir.GetTransformation());
    ProxyUserData ud;
    trafo.userdata = &ud;
    ud.fel = &fel;
    ud.lh = &lh;
    for (auto p : trial)
      for (auto t : test)
        {
          HeapReset hr2(lh);
          size_t dp = p->Dimension(), dt = t->Dimension();
          FlatMatrix<double> val(np, 1, lh), coef(np, dt * dp, lh);
          for (size_t l = 0; l < dt; l++)
            for (size_t k = 0; k < dp; k++)
              {
                ud.trialfunction = p; ud.trial_comp = k;
                ud.testfunction = t; ud.test_comp = l;
                cf->Evaluate (mir, val);
                coef.Col(l * dp + k) = val.Col(0);
              }
          for (size_t i = 0; i < np; i++)
            {
              if (L2Norm (coef.Row(i)) == 0.0) continue;
              HeapReset hr3(lh);
              FlatMatrix<double> dmat(dt, dp, lh);
              for (size_t l = 0; l < dt; l++)
                for (size_t k = 0; k < dp; k++) dmat(l, k) = coef(i, l * dp + k);
              FlatMatrix<double,ColMajor> bt(dt, nd, lh), bp(dp, nd, lh);
              bt = 0.0; bp = 0.0;
              t->Evaluator()->CalcMatrix (fel, mir[i], bt, lh);
              p->Evaluator()->CalcMatrix (fel, mir[i], bp, lh);
              M += pc->Weight (c, i) * Trans(bt) * (dmat * bp);
            }
        }
    trafo.userdata = nullptr;
    emit (FlatArray<DofId>(dn), M, ei, lh);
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

// Linear forms: element K gets the cells of K; plus, for X.dx, the ordinary integrator on volume.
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
    Proxies (pc->name, *cf, trial, test);
    if (trial.Size()) throw Exception (pc->name + " in a LinearForm: trial function in the integrand");
    if (test.Size() == 0) throw Exception (pc->name + " in a LinearForm: no test function in the integrand");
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
    if (it == pc->cells.end()) return;
    for (size_t c : it->second)
      {
        HeapReset hr(lh);
        const BaseMappedIntegrationRule & mir = pc->Rule (c, lh);
        CloudGuard guard (*pc, c);
        size_t np = mir.Size();
        auto & trafo = const_cast<ElementTransformation&> (mir.GetTransformation());
        ProxyUserData ud;
        ud.fel = &fel;
        ud.lh = &lh;
        trafo.userdata = &ud;
        for (ProxyFunction * t : test)
          {
            HeapReset hr2(lh);
            size_t dt = t->Dimension();
            FlatMatrix<double> val(np, 1, lh), coef(np, dt, lh);
            for (size_t l = 0; l < dt; l++)
              {
                ud.testfunction = t; ud.test_comp = l;
                cf->Evaluate (mir, val);
                coef.Col(l) = val.Col(0);
              }
            FlatMatrix<double,ColMajor> bt(dt, elvec.Size(), lh);
            for (size_t i = 0; i < np; i++)
              {
                bt = 0.0;
                t->Evaluator()->CalcMatrix (fel, mir[i], bt, lh);
                elvec += pc->Weight (c, i) * (Trans(bt) * coef.Row(i));
              }
          }
        trafo.userdata = nullptr;
      }
  }
};

double IntegrateCloud (const PointCloud & pc, CoefficientFunction & cf, LocalHeap & lh)
{
  Array<ProxyFunction*> trial, test;
  Proxies (pc.name, cf, trial, test);
  if (trial.Size() || test.Size()) throw Exception ("Integrate(cf * " + pc.name + "): trial or test function in cf");
  double sum = 0;
  for (size_t c = 0; c < pc.NCells(); c++)
    {
      HeapReset hr(lh);
      const BaseMappedIntegrationRule & mir = pc.Rule (c, lh);
      CloudGuard guard (pc, c);
      FlatMatrix<double> val(mir.Size(), 1, lh);
      cf.Evaluate (mir, val);
      for (size_t i = 0; i < mir.Size(); i++) sum += pc.Weight (c, i) * val(i, 0);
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

  // element_wise: only the ordinary part (X.dx) is filled
  double Integrate (const MeshAccess & ma, FlatVector<double> ew) override
  {
    if (&ma != pc->ma.get()) throw Exception ("Integrate(cf * " + pc->name + "): mesh is not the mesh of the measure");
    LocalHeap lh(10000000, "cloud-integrate");
    double sum = IntegrateCloud (*pc, *cf, lh);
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
      "the element; points (n, 2), signed weights (n,)). 2D.")
    .def (py::init ([] (shared_ptr<MeshAccess> ma, string name, IntArray elements, IntArray offsets,
                        DoubleArray points, DoubleArray weights, std::optional<DoubleArray> vectors)
                    {
                      if (ma->GetDimension() != 2) throw Exception ("PointCloud: 2D only");
                      size_t nc = elements.size(), n = weights.size();
                      if (size_t(offsets.size()) != nc + 1 || offsets.at(0) != 0 || size_t(offsets.at(nc)) != n
                          || points.ndim() != 2 || size_t(points.shape(0)) != n || points.shape(1) != 2)
                        throw Exception ("PointCloud: offsets (ncell + 1, from 0 to n), points (n, 2), weights (n,)");
                      if (vectors && (vectors->ndim() != 2 || size_t(vectors->shape(0)) != n || vectors->shape(1) != 2))
                        throw Exception ("PointCloud: vectors (n, 2)");
                      auto pc = new PointCloud;
                      pc->ma = ma; pc->name = name;
                      for (size_t c = 0; c < nc; c++)
                        {
                          int e = elements.at(c);
                          if (e < 0 || size_t(e) >= ma->GetNE(VOL) || offsets.at(c + 1) < offsets.at(c))
                            throw Exception ("PointCloud: bad element number or offsets");
                          pc->el.Append (e);
                          pc->first.Append (offsets.at(c));
                          pc->cells[e].Append (c);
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
          py::arg("weights"), py::arg("vectors") = py::none())
    .def_property_readonly ("name", [] (PointCloud & self) { return self.name; })
    .def_property_readonly ("ncell", [] (PointCloud & self) { return self.NCells(); });

  m.def ("CloudVector", [] (shared_ptr<PointCloud> pc, string name) -> shared_ptr<CoefficientFunction>
         { return make_shared<CloudVectorCF> (pc, name); }, py::arg("cloud"), py::arg("name"),
         "The vectors of the cloud's points (X.nu) as a vector CF; valid only under the cloud's measure.");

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
