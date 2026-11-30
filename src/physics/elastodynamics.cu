#include "antiferromagnet.hpp"
#include "cudalaunch.hpp"
#include "elasticdamping.hpp"
#include "elastodynamics.hpp"
#include "ferromagnet.hpp"
#include "field.hpp"
#include "fieldops.hpp"
#include "internalbodyforce.hpp"
#include "magnet.hpp"
#include "magnetoelasticfield.hpp"
#include "magnetoelasticforce.hpp"
#include "ncafm.hpp"
#include "parameter.hpp"

bool elasticityAssuredZero(const Magnet* magnet) {
  return ((!magnet->enableElastodynamics()) ||
          (magnet->C11.assuredZero() && magnet->C12.assuredZero() &&
           magnet->C44.assuredZero()));
}

// ========== Effective Body Force ==========

Field evalEffectiveBodyForce(const Magnet* magnet) {
  Field fField = evalInternalBodyForce(magnet);  // safely 0 if assuredZero

  if (!magnet->externalBodyForce.assuredZero())
    fField += magnet->externalBodyForce;

  if (auto host = magnet->asHost()) {
    // add magnetoelastic force of all sublattices
    for (const Ferromagnet* sub : host->sublattices()) {
      if (!magnetoelasticAssuredZero(sub))
        fField += evalMagnetoelasticForce(sub);
    }
  } else {
    // add magnetoelastic force of independent ferromagnet
    const Ferromagnet* fm = magnet->asFM();
    if (!magnetoelasticAssuredZero(fm))
      fField += evalMagnetoelasticForce(fm);
  }

  return fField;
}

M_FieldQuantity effectiveBodyForceQuantity(const Magnet* magnet) {
  return M_FieldQuantity(
      magnet, evalEffectiveBodyForce, 3, "effective_body_force", "N/m3",
      [](const Magnet*) { return false; }, magnet->staggeredSystem());
}

// ========== Elastic Accelleration ==========

__global__ void k_divideByParam(CuField field, const CuParameter param) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const CuSystem system = field.system;
  const Grid grid = system.grid;

  // When outside the geometry, set to zero and return early
  if (!system.inGeometry(idx)) {
    if (grid.cellInGrid(idx)) {
      field.setVectorInCell(idx, real3{0, 0, 0});
    }
    return;
  }

  real p = param.valueAt(idx);
  if (p != 0) {
    field.setVectorInCell(idx, field.vectorAt(idx) / p);
  } else {
    field.setVectorInCell(idx, real3{0, 0, 0});  // substitue for infinity
  }
}

Field evalStaggeredAcceleration(const Magnet* magnet) {
  Field aField = evalEffectiveBodyForce(magnet) + evalElasticDamping(magnet);

  // divide by rho if possible
  // TODO: support non-uniform rho for staggered grids somehow
  if (!magnet->rho.assuredZero())
    cudaLaunch(aField.grid().ncells(), k_divideByParam, aField.cu(), magnet->rho.cu());

  return aField;
}

M_FieldQuantity staggeredAccelerationQuantity(const Magnet* magnet) {
  return M_FieldQuantity(
      magnet, evalStaggeredAcceleration, 3, "staggered_acceleration", "m/s2",
      [](const Magnet*) { return false; }, magnet->staggeredSystem());
}

// ========== Elastic Velocity Quantity ==========

M_FieldQuantity staggeredVelocityQuantity(const Magnet* magnet) {
  return M_FieldQuantity(
      magnet, [](const Magnet* magnet) { return magnet->staggeredVelocity()->eval(); },
      3, "staggered_velocity", "m/s", [](const Magnet*) { return false; },
      magnet->staggeredSystem());
}
