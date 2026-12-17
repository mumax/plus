#include "anisotropytensor.hpp"
#include "wrappers.hpp"

void wrap_anisotropytensor(py::module& m) {
  py::class_<AnisotropyTensor>(m, "AnisotropyTensor")
      .def_readonly("xx", &AnisotropyTensor::xx)
      .def_readonly("yy", &AnisotropyTensor::yy)
      .def_readonly("zz", &AnisotropyTensor::zz)
      .def_readonly("xy", &AnisotropyTensor::xy)
      .def_readonly("xz", &AnisotropyTensor::xz)
      .def_readonly("yz", &AnisotropyTensor::yz);
}
