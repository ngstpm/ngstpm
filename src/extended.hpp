#ifndef NGSTPM_EXTENDED_HPP
#define NGSTPM_EXTENDED_HPP

#include <python_ngstd.hpp>

// The measures of the extended elements (X.dgap, X.dx, X.dGamma, X.dS; ngstpm/extended.py): point
// clouds of quadrature points outside their elements, DifferentialSymbol/Integral
// subclasses, their linear form integrator and special element group.
void ExportExtended (pybind11::module & m);

#endif
