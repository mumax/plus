#include "anisotropytensor.hpp"

#include <memory>
#include <vector>

#include "parameter.hpp"
#include "system.hpp"

AnisotropyTensor::AnisotropyTensor(std::shared_ptr<const System> system)
    : xx(system), yy(system), zz(system), xy(system), xz(system), yz(system) {}

CuAnisotropyTensor AnisotropyTensor::cu() const {
  return CuAnisotropyTensor{
      xx.cu(), yy.cu(), zz.cu(), xy.cu(), xz.cu(), yz.cu(),
  };
}

bool AnisotropyTensor::assuredZero() const {
  return xx.assuredZero() && yy.assuredZero() && zz.assuredZero() && xy.assuredZero() &&
         xz.assuredZero() && yz.assuredZero();
}
