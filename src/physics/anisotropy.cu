#include <stdio.h>

#include "anisotropy.hpp"
#include "cudalaunch.hpp"
#include "energy.hpp"
#include "ferromagnet.hpp"
#include "field.hpp"
#include "parameter.hpp"
#include "world.hpp"

bool unianisotropyAssuredZero(const Ferromagnet* magnet) {
  return (magnet->ku1.assuredZero() && magnet->ku2.assuredZero()) ||
         magnet->anisU.assuredZero() || magnet->msat.assuredZero();
}

bool cubicanisotropyAssuredZero(const Ferromagnet* magnet) {
  return (magnet->kc1.assuredZero() && magnet->kc2.assuredZero() &&
          magnet->kc3.assuredZero()) ||
         (magnet->anisC1.assuredZero() && magnet->anisC2.assuredZero()) ||
         magnet->msat.assuredZero();
}

bool tensorisotropyAssuredZero(const Ferromagnet* magnet) {
  return magnet->anisotropyTensor.assuredZero();
}

bool anisotropyAssuredZero(const Ferromagnet* magnet) {
  return (unianisotropyAssuredZero(magnet) && cubicanisotropyAssuredZero(magnet) &&
          tensorisotropyAssuredZero(magnet));
}

__global__ void k_unianisotropyField(CuField hField,
                                     const CuField mField,
                                     const CuVectorParameter anisU,
                                     const CuParameter FM_Ku1,
                                     const CuParameter FM_Ku2,
                                     const CuParameter msat) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;

  // When outside the geometry, set to zero and return early
  if (!hField.cellInGeometry(idx)) {
    if (hField.cellInGrid(idx))
      hField.setVectorInCell(idx, real3{0, 0, 0});
    return;
  }

  if (msat.valueAt(idx) == 0.) {
    hField.setVectorInCell(idx, real3{0, 0, 0});
    return;
  }

  real3 u = normalized(anisU.vectorAt(idx));
  real3 m = mField.vectorAt(idx);
  real k1 = FM_Ku1.valueAt(idx);
  real k2 = FM_Ku2.valueAt(idx);
  real Ms = msat.valueAt(idx);

  real mu = dot(m, u);

  real3 h = (2 * k1 * mu + 4 * k2 * mu * mu * mu) * u / Ms;
  hField.setVectorInCell(idx, h);
}

__global__ void k_cubicanisotropyField(CuField hField,
                                       const CuField mField,
                                       const CuVectorParameter anisC1,
                                       const CuVectorParameter anisC2,
                                       const CuParameter Kc1,
                                       const CuParameter Kc2,
                                       const CuParameter Kc3,
                                       const CuParameter msat) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;

  // When outside the geometry, set to zero and return early
  if (!hField.cellInGeometry(idx)) {
    if (hField.cellInGrid(idx))
      hField.setVectorInCell(idx, real3{0, 0, 0});
    return;
  }

  if (msat.valueAt(idx) == 0.) {
    hField.setVectorInCell(idx, real3{0, 0, 0});
    return;
  }

  real3 c1 = normalized(anisC1.vectorAt(idx));
  real3 c2 = normalized(anisC2.vectorAt(idx));
  real3 c3 = cross(c1, c2);

  real3 m = mField.vectorAt(idx);

  real kc1 = Kc1.valueAt(idx);
  real kc2 = Kc2.valueAt(idx);
  real kc3 = Kc3.valueAt(idx);

  real Ms = msat.valueAt(idx);

  real c1m = dot(c1, m);
  real c2m = dot(c2, m);
  real c3m = dot(c3, m);

  real3 h =
      -2 * kc1 *
          ((c2m * c2m + c3m * c3m) * (c1m * c1) + (c1m * c1m + c3m * c3m) * (c2m * c2) +
           (c1m * c1m + c2m * c2m) * (c3m * c3)) /
          Ms -
      2 * kc2 *
          ((c2m * c2m * c3m * c3m) * (c1m * c1) + (c1m * c1m * c3m * c3m) * (c2m * c2) +
           (c1m * c1m * c2m * c2m) * (c3m * c3)) /
          Ms -
      4 * kc3 *
          ((c2m * c2m * c2m * c2m + c3m * c3m * c3m * c3m) * (c1m * c1m * c1m * c1) +
           (c1m * c1m * c1m * c1m + c3m * c3m * c3m * c3m) * (c2m * c2m * c2m * c2) +
           (c1m * c1m * c1m * c1m + c2m * c2m * c2m * c2m) * (c3m * c3m * c3m * c3)) /
          Ms;

  hField.setVectorInCell(idx, h);
}

__global__ void k_tensoranisotropyField(CuField hField,
                                        const CuField mField,
                                        const CuAnisotropyTensor anisTensor,
                                        const CuParameter msat) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;

  // When outside the geometry, set to zero and return early
  if (!hField.cellInGeometry(idx)) {
    if (hField.cellInGrid(idx))
      hField.setVectorInCell(idx, real3{0, 0, 0});
    return;
  }

  if (msat.valueAt(idx) == 0.) {
    hField.setVectorInCell(idx, real3{0, 0, 0});
    return;
  }

  real anis[6] = {anisTensor.xx.valueAt(idx), anisTensor.yy.valueAt(idx),
                  anisTensor.zz.valueAt(idx), anisTensor.xy.valueAt(idx),
                  anisTensor.xz.valueAt(idx), anisTensor.yz.valueAt(idx)};

  int ip1, ip2;
  for (int i = 0; i < 3; i++) {
    ip1 = i + 1;
    ip2 = i + 2;
    // If they exceed 3, loop around
    if (ip1 >= 3)
      ip1 -= 3;
    if (ip2 >= 3)
      ip2 -= 3;

    hField.setValueInCell(idx, i,
                          2 / msat.valueAt(idx) *
                              (anis[i] * mField.valueAt(idx, i) +
                               anis[i + ip1 + 2] * mField.valueAt(idx, ip1) +
                               anis[i + ip2 + 2] * mField.valueAt(idx, ip2)));
  }
}

Field evalAnisotropyField(const Ferromagnet* magnet) {
  Field result(magnet->system(), 3);

  if (anisotropyAssuredZero(magnet)) {
    result.makeZero();
    return result;
  }

  CuField h = result.cu();
  const CuField m = magnet->magnetization()->field().cu();
  auto msat = magnet->msat.cu();
  int ncells = magnet->grid().ncells();

  if (!unianisotropyAssuredZero(magnet)) {
    auto anisU = magnet->anisU.cu();
    auto ku1 = magnet->ku1.cu();
    auto ku2 = magnet->ku2.cu();
    cudaLaunch(ncells, k_unianisotropyField, h, m, anisU, ku1, ku2, msat);
  } else if (!cubicanisotropyAssuredZero(magnet)) {
    auto anisC1 = magnet->anisC1.cu();
    auto anisC2 = magnet->anisC2.cu();
    auto kc1 = magnet->kc1.cu();
    auto kc2 = magnet->kc2.cu();
    auto kc3 = magnet->kc3.cu();
    cudaLaunch(ncells, k_cubicanisotropyField, h, m, anisC1, anisC2, kc1, kc2, kc3,
               msat);
  } else if (!tensorisotropyAssuredZero(magnet)) {
    CuAnisotropyTensor anisTensor = magnet->anisotropyTensor.cu();
    cudaLaunch(ncells, k_tensoranisotropyField, h, m, anisTensor, msat);
  }
  return result;
}

__global__ void k_unianisotropyEnergyDensity(CuField edens,
                                             const CuField mField,
                                             const CuVectorParameter anisU,
                                             const CuParameter Ku1,
                                             const CuParameter Ku2,
                                             const CuParameter msat) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;

  // When outside the geometry, set to zero and return early
  if (!edens.cellInGeometry(idx)) {
    if (edens.cellInGrid(idx)) {
      edens.setValueInCell(idx, 0, 0.0);
    }
    return;
  }

  if (msat.valueAt(idx) == 0.0) {
    edens.setValueInCell(idx, 0, 0.0);
    return;
  }

  real3 u = normalized(anisU.vectorAt(idx));
  real3 m = mField.vectorAt(idx);
  real k1 = Ku1.valueAt(idx);
  real k2 = Ku2.valueAt(idx);

  real mu = dot(m, u);

  real e = 0.0;
  e -= k1 * mu * mu;
  e -= k2 * mu * mu * mu * mu;
  edens.setValueInCell(idx, 0, e);
}

__global__ void k_cubanisotropyEnergyDensity(CuField edens,
                                             const CuField mField,
                                             const CuVectorParameter anisC1,
                                             const CuVectorParameter anisC2,
                                             const CuParameter Kc1,
                                             const CuParameter Kc2,
                                             const CuParameter Kc3,
                                             const CuParameter msat) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;

  // When outside the geometry, set to zero and return early
  if (!edens.cellInGeometry(idx)) {
    if (edens.cellInGrid(idx)) {
      edens.setValueInCell(idx, 0, 0.0);
    }
    return;
  }

  if (msat.valueAt(idx) == 0.0) {
    edens.setValueInCell(idx, 0, 0.0);
    return;
  }

  real3 c1 = normalized(anisC1.vectorAt(idx));
  real3 c2 = normalized(anisC2.vectorAt(idx));
  real3 c3 = cross(c1, c2);

  real kc1 = Kc1.valueAt(idx);
  real kc2 = Kc2.valueAt(idx);
  real kc3 = Kc3.valueAt(idx);
  real3 m = mField.vectorAt(idx);

  real c1m = dot(c1, m);
  real c2m = dot(c2, m);
  real c3m = dot(c3, m);

  real e = 0.0;
  e += kc1 * (c1m * c1m * c2m * c2m + c1m * c1m * c3m * c3m + c2m * c2m * c3m * c3m);
  e += kc2 * c1m * c1m * c2m * c2m * c3m * c3m;
  e += kc3 * (c1m * c1m * c1m * c1m * c2m * c2m * c2m * c2m +
              c1m * c1m * c1m * c1m * c3m * c3m * c3m * c3m +
              c2m * c2m * c2m * c2m * c3m * c3m * c3m * c3m);
  edens.setValueInCell(idx, 0, e);
}

__global__ void k_tensoranisotropyEnergyDensity(CuField edens,
                                                const CuField mField,
                                                const CuAnisotropyTensor anisTensor,
                                                const CuParameter msat) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;

  // When outside the geometry, set to zero and return early
  if (!edens.cellInGeometry(idx)) {
    if (edens.cellInGrid(idx)) {
      edens.setValueInCell(idx, 0, 0.0);
    }
    return;
  }

  if (msat.valueAt(idx) == 0.0) {
    edens.setValueInCell(idx, 0, 0.0);
    return;
  }

  real anis[6] = {anisTensor.xx.valueAt(idx), anisTensor.yy.valueAt(idx),
                  anisTensor.zz.valueAt(idx), anisTensor.xy.valueAt(idx),
                  anisTensor.xz.valueAt(idx), anisTensor.yz.valueAt(idx)};
  real e = 0.0;
  for (int i = 0; i < 3; i++) {
    for (int j = i; j < 3; j++) {
      if (i == j) {
        e += anis[i] * mField.valueAt(idx, i) * mField.valueAt(idx, i);
      } else {
        e += 2 * anis[i + j + 2] * mField.valueAt(idx, i) * mField.valueAt(idx, j);
      }
    }
  }
  edens.setValueInCell(idx, 0, e);
}

Field evalAnisotropyEnergyDensity(const Ferromagnet* magnet) {
  Field edens(magnet->system(), 1);

  if (anisotropyAssuredZero(magnet)) {
    edens.makeZero();
    return edens;
  }

  CuField e = edens.cu();

  const CuField m = magnet->magnetization()->field().cu();
  auto msat = magnet->msat.cu();
  int ncells = magnet->grid().ncells();

  if (!unianisotropyAssuredZero(magnet)) {
    auto anisU = magnet->anisU.cu();
    auto ku1 = magnet->ku1.cu();
    auto ku2 = magnet->ku2.cu();
    cudaLaunch(ncells, k_unianisotropyEnergyDensity, e, m, anisU, ku1, ku2, msat);
  } else if (!cubicanisotropyAssuredZero(magnet)) {
    auto anisC1 = magnet->anisC1.cu();
    auto anisC2 = magnet->anisC2.cu();
    auto kc1 = magnet->kc1.cu();
    auto kc2 = magnet->kc2.cu();
    auto kc3 = magnet->kc3.cu();
    cudaLaunch(ncells, k_cubanisotropyEnergyDensity, e, m, anisC1, anisC2, kc1, kc2,
               kc3, msat);
  } else if (!tensorisotropyAssuredZero(magnet)) {
    CuAnisotropyTensor anisTensor = magnet->anisotropyTensor.cu();
    cudaLaunch(ncells, k_tensoranisotropyEnergyDensity, e, m, anisTensor, msat);
  }
  return edens;
}

real evalAnisotropyEnergy(const Ferromagnet* magnet) {
  if (unianisotropyAssuredZero(magnet) && cubicanisotropyAssuredZero(magnet))
    return 0;

  real edens = anisotropyEnergyDensityQuantity(magnet).average()[0];
  return energyFromEnergyDensity(magnet, edens);
}

FM_FieldQuantity anisotropyFieldQuantity(const Ferromagnet* magnet) {
  return FM_FieldQuantity(magnet, evalAnisotropyField, 3, "anisotropy_field", "T");
}

FM_FieldQuantity anisotropyEnergyDensityQuantity(const Ferromagnet* magnet) {
  return FM_FieldQuantity(magnet, evalAnisotropyEnergyDensity, 1,
                          "anisotropy_energy_density", "J/m3");
}

FM_ScalarQuantity anisotropyEnergyQuantity(const Ferromagnet* magnet) {
  return FM_ScalarQuantity(magnet, evalAnisotropyEnergy, "anisotropy_energy", "J");
}
