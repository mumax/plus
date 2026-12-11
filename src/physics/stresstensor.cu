// todo: 1D and 3D
#include "cudalaunch.hpp"
#include "elastodynamics.hpp"
#include "field.hpp"
#include "magnet.hpp"
#include "straintensor.hpp"
#include "stresstensor.hpp"
#include "traction.hpp"

// --------------------------------------------------
// Elastic Stress Tensor

// Are these BC correct?
// All cell indices are taken in the staggered grid, not the actual grid.
__global__ void k_StaggeredElasticStress(CuField stressTensor,
                                         const CuField strain,
                                         const CuBoundaryTraction traction,
                                         const CuParameter C11,
                                         const CuParameter C12,
                                         const CuParameter C44,
                                         const Grid mastergrid) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const CuSystem system = stressTensor.system;
  const Grid grid = system.grid;

  // When outside the geometry, set to zero and return early
  if (!system.inGeometry(idx)) {
    if (system.grid.cellInGrid(idx)) {
      for (int i = 0; i < stressTensor.ncomp; i++)
        stressTensor.setValueInCell(idx, i, 0);
    }
    return;
  }

  // BC at shear strains
  const int3 im1_arr[3] = {int3{-1, 0, 0}, int3{0, -1, 0}, int3{0, 0, -1}};
  const int3 ip1_arr[3] = {int3{1, 0, 0}, int3{0, 1, 0}, int3{0, 0, 1}};
  const int3 coo = grid.index2coord(idx);
  real sigma_BC[3] = {0, 0, 0};  // sigma_xy, sigma_xz, sigma_yz
  bool sigma_BCTrue[3] = {false, false, false};

  const int3 tg = traction.posXside.system.grid.size();  // centered grid size
  const int3 o = traction.posXside.system.grid.origin();
  const int3 tcoo = int3{min(coo.x, o.x + tg.x - 1), min(coo.y, o.y + tg.y - 1),
                         min(coo.z, o.z + tg.z - 1)};

  // Active dimensions: a dimension with only one cell is not simulated
  const int3 ms = mastergrid.size();
  const int msize[3] = {ms.x > 0 ? ms.x : tg.x, ms.y > 0 ? ms.y : tg.y,
                        ms.z > 0 ? ms.z : tg.z};

  for (int d = 0; d < 3; d++) {
    if (msize[d] <= 1)
      continue;  // inactive dimension (1D / 2D cases)

    const int3 coo_ip1 = mastergrid.wrap(coo + ip1_arr[d]);
    const int3 coo_im1 = mastergrid.wrap(coo + im1_arr[d]);

    int sgn;
    if (!system.inGeometry(coo_ip1))
      sgn = 1;
    else if (!system.inGeometry(coo_im1))
      sgn = -1;
    else
      continue;  // no boundary in this direction

    // Face with normal d: traction component j gives shear d + j - 1
    for (int j = 0; j < 3; j++) {
      if (j == d)
        continue;  // xx, yy, zz
      const int s = d + j - 1;
      sigma_BC[s] += sgn * traction.getSide(d, sgn).valueAt(tcoo, j);
      sigma_BCTrue[s] = true;
    }
  }

  int ip1, ip2;
  for (int i = 0; i < 3; i++) {
    ip1 = i + 1;
    ip2 = i + 2;
    if (ip1 >= 3)
      ip1 -= 3;
    if (ip2 >= 3)
      ip2 -= 3;

    stressTensor.setValueInCell(idx, i,
                                C11.valueAt(idx) * strain.valueAt(idx, i) +
                                    C12.valueAt(idx) * strain.valueAt(idx, ip1) +
                                    C12.valueAt(idx) * strain.valueAt(idx, ip2));

    if (sigma_BCTrue[i]) {
      stressTensor.setValueInCell(idx, i + 3, sigma_BC[i]);
    } else {
      stressTensor.setValueInCell(idx, i + 3,
                                  2 * C44.valueAt(idx) * strain.valueAt(idx, i + 3));
    }
  }
}

Field evalElasticStress(const Magnet* magnet, const Field* inputStrain) {
  Field stressTensor(magnet->staggeredSystem(), 6);
  if (elasticityAssuredZero(magnet)) {
    stressTensor.makeZero();
    return stressTensor;
  }

  int ncells = stressTensor.grid().ncells();
  CuParameter C11 = magnet->C11.cu();
  CuParameter C12 = magnet->C12.cu();
  CuParameter C44 = magnet->C44.cu();
  CuBoundaryTraction traction = magnet->boundaryTraction.cu();
  Grid mastergrid = magnet->world()->mastergrid();

  Field strain = inputStrain ? *inputStrain : evalElsaticStrainTensor(magnet);

  cudaLaunch(ncells, k_StaggeredElasticStress, stressTensor.cu(), strain.cu(), traction,
             C11, C12, C44, mastergrid);
  return stressTensor;
}

M_FieldQuantity elasticStressQuantity(const Magnet* magnet) {
  return M_FieldQuantity(
      magnet, [](const Magnet* m) { return evalElasticStress(m->asFM()); }, 6,
      "elastic_stress", "N/m2", [](const Magnet*) { return false; },
      magnet->staggeredSystem());
}

// --------------------------------------------------
// Viscous Stress Tensor

bool viscousDampingAssuredZero(const Magnet* magnet) {
  return (viscousDampingTensorAssuredZero(magnet) &&
          viscousDampingRayleighAssuredZero(magnet));
}

bool viscousDampingTensorAssuredZero(const Magnet* magnet) {
  return ((!magnet->enableElastodynamics()) ||
          (magnet->eta11.assuredZero() && magnet->eta12.assuredZero() &&
           magnet->eta44.assuredZero()));
}

bool viscousDampingRayleighAssuredZero(const Magnet* magnet) {
  return ((!magnet->enableElastodynamics()) || magnet->stiffnessDamping.assuredZero() ||
          (magnet->C11.assuredZero() && magnet->C12.assuredZero() &&
           magnet->C44.assuredZero()));
}

// Multiplication field operation, but with CuParameter `a` instead.
__global__ void k_multiplyParameterField(CuField y,
                                         const CuParameter a,
                                         const CuField x) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (!y.cellInGeometry(idx))
    return;
  for (int c = 0; c < y.ncomp; c++) {
    y.setValueInCell(idx, c, a.valueAt(idx) * x.valueAt(idx, c));
  }
}

// todo: check this to be sure
Field evalViscousStress(const Magnet* magnet) {
  Field stressTensor(magnet->staggeredSystem(), 6);
  if (viscousDampingAssuredZero(magnet)) {
    stressTensor.makeZero();
    return stressTensor;
  }

  int ncells = stressTensor.grid().ncells();
  Field strainRate = evalStrainRate(magnet);

  // use viscosity tensor if set
  if (!viscousDampingTensorAssuredZero(magnet)) {
    CuParameter eta11 = magnet->eta11.cu();
    CuParameter eta12 = magnet->eta12.cu();
    CuParameter eta44 = magnet->eta44.cu();
    CuBoundaryTraction traction = magnet->boundaryTraction.cu();
    Grid mastergrid = magnet->world()->mastergrid();

    // same mathematics
    cudaLaunch(ncells, k_StaggeredElasticStress, stressTensor.cu(), strainRate.cu(),
               traction, eta11, eta12, eta44, mastergrid);

  } else {  // or use stiffness tensor multiplied by rayleigh damping stiffness
            // coefficient
    CuParameter C11 = magnet->C11.cu();
    CuParameter C12 = magnet->C12.cu();
    CuParameter C44 = magnet->C44.cu();
    CuField stressCu = stressTensor.cu();
    CuBoundaryTraction traction = magnet->boundaryTraction.cu();
    Grid mastergrid = magnet->world()->mastergrid();

    // same mathematics
    cudaLaunch(ncells, k_StaggeredElasticStress, stressCu, strainRate.cu(), traction,
               C11, C12, C44, mastergrid);

    // use linearity, multiply at the end
    CuParameter coeff = magnet->stiffnessDamping.cu();
    cudaLaunch(ncells, k_multiplyParameterField, stressCu, coeff, stressCu);
  }

  return stressTensor;
}

M_FieldQuantity viscousStressQuantity(const Magnet* magnet) {
  return M_FieldQuantity(
      magnet, evalViscousStress, 6, "viscous_stress", "N/m2",
      [](const Magnet*) { return false; }, magnet->staggeredSystem());
}

// --------------------------------------------------
// Total Stress Tensor

bool stressTensorAssuredZero(const Magnet* magnet) {
  return elasticityAssuredZero(magnet) && viscousDampingAssuredZero(magnet);
}

Field evalStressTensor(const Magnet* magnet, const Field* inputStrain) {
  Field stressTensor =
      evalElasticStress(magnet, inputStrain);  // elastic stress or safely 0
  if (!viscousDampingAssuredZero(magnet))
    stressTensor += evalViscousStress(magnet);

  return stressTensor;
}

M_FieldQuantity stressTensorQuantity(const Magnet* magnet) {
  return M_FieldQuantity(
      magnet, [](const Magnet* m) { return evalStressTensor(m); }, 6, "stress_tensor",
      "N/m2", [](const Magnet*) { return false; }, magnet->staggeredSystem());
}
