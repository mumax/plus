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
// todo: how to determine inside and outside in the staggered grid?
// todo: aka change the inGeometry things to something relevant.
__global__ void k_2DStaggeredElasticStress(CuField stressTensor,
                                           const CuField strain,
                                           const CuParameter C11,
                                           const CuParameter C12,
                                           const CuParameter C44) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const CuSystem system = stressTensor.system;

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
  real3 sigma_BC[3] = {0, 0, 0}  // sigma_xy, sigma_xz, sigma_yz
  bool3 sigma_BCTrue[3] = {false, false, false} for (int i = 0; i < 2; i++) {
    int3 ip1 = ip1_arr[i];  // transl in direction +i
    int3 im1 = im1_arr[i];  // transl in direction -i
    int3 coo_ip1 = mastergrid.wrap(coo + ip1);
    int3 coo_im1 = mastergrid.wrap(coo + im1);

    if (!system.inGeometry(coo_ip1)) {
      sigma_BC[i + 1] = traction.getSide(i, 1).vectorAt(idx)[2];
      sigma_BC[0] += traction.getSide(i, 1).vectorAt(idx)[1 - i];
      sigma_BCTrue[0] = true;
      sigma_BCTrue[i + 1] = true;
    } else if (!system.inGeometry(coo_im1)) {
      sigma_BC[i + 1] = -traction.getSide(i, -1).vectorAt(idx)[2];
      sigma_BC[0] -= traction.getSide(i, 1).vectorAt(idx)[1 - i];
      sigma_BCTrue[0] = true;
      sigma_BCTrue[i + 1] = true;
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

__global__ void k_elasticStress(CuField stressTensor,
                                const CuField strain,
                                const CuParameter C11,
                                const CuParameter C12,
                                const CuParameter C44) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const CuSystem system = stressTensor.system;

  // When outside the geometry, set to zero and return early
  if (!system.inGeometry(idx)) {
    if (system.grid.cellInGrid(idx)) {
      for (int i = 0; i < stressTensor.ncomp; i++)
        stressTensor.setValueInCell(idx, i, 0);
    }
    return;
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

    // factor two because we use real strain, not engineering strain
    stressTensor.setValueInCell(idx, i + 3,
                                2 * C44.valueAt(idx) * strain.valueAt(idx, i + 3));
  }
}

Field evalElasticStress(const Magnet* magnet, const Field* inputStrain) {
  Field stressTensor(magnet->system(), 6);
  if (elasticityAssuredZero(magnet)) {
    stressTensor.makeZero();
    return stressTensor;
  }

  int ncells = stressTensor.grid().ncells();
  CuParameter C11 = magnet->C11.cu();
  CuParameter C12 = magnet->C12.cu();
  CuParameter C44 = magnet->C44.cu();

  Field strain = inputStrain ? *inputStrain : evalStrainTensor(magnet);

  cudaLaunch(ncells, k_elasticStress, stressTensor.cu(), strain.cu(), C11, C12, C44);
  return stressTensor;
}

M_FieldQuantity elasticStressQuantity(const Magnet* magnet) {
  return M_FieldQuantity(
      magnet, [](const Magnet* m) { return evalElasticStress(m); }, 6, "elastic_stress",
      "N/m2");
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

Field evalViscousStress(const Magnet* magnet) {
  Field stressTensor(magnet->system(), 6);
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

    // same mathematics
    cudaLaunch(ncells, k_elasticStress, stressTensor.cu(), strainRate.cu(), eta11,
               eta12, eta44);

  } else {  // or use stiffness tensor multiplied by rayleigh damping stiffness
            // coefficient
    CuParameter C11 = magnet->C11.cu();
    CuParameter C12 = magnet->C12.cu();
    CuParameter C44 = magnet->C44.cu();
    CuField stressCu = stressTensor.cu();

    // same mathematics
    cudaLaunch(ncells, k_elasticStress, stressCu, strainRate.cu(), C11, C12, C44);

    // use linearity, multiply at the end
    CuParameter coeff = magnet->stiffnessDamping.cu();
    cudaLaunch(ncells, k_multiplyParameterField, stressCu, coeff, stressCu);
  }

  return stressTensor;
}

M_FieldQuantity viscousStressQuantity(const Magnet* magnet) {
  return M_FieldQuantity(magnet, evalViscousStress, 6, "viscous_stress", "N/m2");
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
      "N/m2");
}
