#pragma once

#include <memory>
#include <vector>

#include "parameter.hpp"
#include "system.hpp"

class CuAnisotropyTensor;

/** AnisotropyTensor holds the 6 anisotropy tensor parameters */
struct AnisotropyTensor {
  Parameter xx;
  Parameter yy;
  Parameter zz;
  Parameter xy;
  Parameter xz;
  Parameter yz;

  /** Construct the anisotropy tensor for a given system */
  explicit AnisotropyTensor(std::shared_ptr<const System> system);

  /** Return CuAnisotropyTensor */
  CuAnisotropyTensor cu() const;

  /** Returns true if all 6 anisotropy tensor parameters are equal to zero. */
  bool assuredZero() const;
};

struct CuAnisotropyTensor {
  CuParameter xx;
  CuParameter yy;
  CuParameter zz;
  CuParameter xy;
  CuParameter xz;
  CuParameter yz;
};
