#include "cudalaunch.hpp"
#include "field.hpp"
#include "fieldops.hpp"
#include "magnet.hpp"
#include "parameter.hpp"
#include "straintensor.hpp"

bool strainTensorAssuredZero(const Magnet* magnet) {
  return !magnet->enableElastodynamics();
}

// Staggered case
// All cell indices are taken in the staggered grid, not the actual grid.
// todo: boundaries
__global__ void k_StaggeredStrainTensor(CuField strain,
                                        const CuField u,
                                        const real3 w,
                                        const Grid mastergrid) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const CuSystem system = strain.system;
  const Grid grid = system.grid;
  // When outside the geometry, set to zero and return early
  if (!system.inGeometry(idx)) {
    if (grid.cellInGrid(idx)) {
      for (int i = 0; i < strain.ncomp; i++)
        strain.setValueInCell(idx, i, 0);
    }
    return;
  }

  const real ws[3] = {w.x, w.y, w.z};
  const int3 im1_arr[3] = {int3{-1, 0, 0}, int3{0, -1, 0}, int3{0, 0, -1}};
  const int3 ip1_arr[3] = {int3{1, 0, 0}, int3{0, 1, 0}, int3{0, 0, 1}};
  const int3 coo = grid.index2coord(idx);

  real der[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};  // derivatives ∂i(uj)

  // Loop to calculate ∂i(uj)
#pragma unroll
  for (int i = 0; i < 3; i++) {
    int3 ip1 = ip1_arr[i];  // transl in direction +i
    int3 im1 = im1_arr[i];  // transl in direction -i
    int3 coo_ip1 = mastergrid.wrap(coo + ip1);
    int3 coo_im1 = mastergrid.wrap(coo + im1);

    for (int j = 0; j < 3; j++) {
      if (i == j) {
        if (!system.inGeometry(coo_ip1)) {
          // 1c- zero
          der[i][j] = 0.;
        } else {
          // 1c1 central difference
          der[i][j] = ws[i] * (u.valueAt(coo_ip1, j) - u.valueAt(idx, j));
        }
      } else {  // Should be twice as big
        if (!system.inGeometry(coo_ip1)) {
          // zero
          der[i][j] = 0;
        } else if (!system.inGeometry(coo_im1)) {
          // zero
          der[i][j] = 0;
        } else {
          der[i][j] = ws[i] * (u.valueAt(idx, j) - u.valueAt(coo_im1, j));
        }
      }
    }
  }
  // create the strain tensor
  for (int i = 0; i < 3; i++) {
    for (int j = i; j < 3; j++) {
      if (i == j) {  // diagonals
        strain.setValueInCell(idx, i, der[i][j]);
      } else {  // off-diagonal
        strain.setValueInCell(idx, i + j + 2, 0.5 * (der[i][j] + der[j][i]));
      }
    }
  }
}

Field evalStrainTensor(const Magnet* magnet) {
  Field strain(magnet->staggeredSystem(), 6);
  if (strainTensorAssuredZero(magnet)) {
    strain.makeZero();
    return strain;
  }

  int ncells = strain.grid().ncells();
  CuField u = magnet->staggeredDisplacement()->field().cu();
  real3 w = 1 / magnet->cellsize();
  Grid mastergrid = magnet->world()->mastergrid();

  cudaLaunch(ncells, k_StaggeredStrainTensor, strain.cu(), u, w, mastergrid);
  return strain;
}

M_FieldQuantity strainTensorQuantity(const Magnet* magnet) {
  return M_FieldQuantity(
      magnet, evalStrainTensor, 6, "strain_tensor", "",
      [](const Magnet*) { return false; }, magnet->staggeredSystem());
}

// --------------------
// Strain Rate
Field evalStrainRate(const Magnet* magnet) {
  Field strainRate(magnet->staggeredSystem(), 6);  // symmetric 3x3 tensor
  if (strainTensorAssuredZero(magnet)) {           // same condition
    strainRate.makeZero();
    return strainRate;
  }

  int ncells = strainRate.grid().ncells();
  CuField v = magnet->staggeredVelocity()->field().cu();
  real3 w = 1 / magnet->cellsize();
  Grid mastergrid = magnet->world()->mastergrid();

  // The math for strain rate is exactly the same as for strain tensor,
  // but applied to velocity instead of displacement.
  cudaLaunch(ncells, k_StaggeredStrainTensor, strainRate.cu(), v, w, mastergrid);

  return strainRate;
}

M_FieldQuantity strainRateQuantity(const Magnet* magnet) {
  return M_FieldQuantity(
      magnet, evalStrainRate, 6, "strain_rate", "1/s",
      [](const Magnet*) { return false; }, magnet->staggeredSystem());
}

// ------------------
// magnetically induces strain

__global__ void k_StaggeredMagneticStrainTensor(CuField strain,
                                                const CuField m,
                                                const CuParameter B1,
                                                const CuParameter B2,
                                                const CuParameter C11,
                                                const CuParameter C12,
                                                const CuParameter C44,
                                                const CuParameter msat,
                                                const Grid mastergrid) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const CuSystem system = strain.system;
  const Grid grid = system.grid;
  // When outside the geometry, set to zero and return early
  if (!system.inGeometry(idx)) {
    if (grid.cellInGrid(idx)) {
      for (int i = 0; i < strain.ncomp; i++)
        strain.setValueInCell(idx, i, 0);
    }
    return;
  }

  if (msat.valueAt(idx) == 0) {
    for (int i = 0; i < strain.ncomp; i++)
      strain.setValueInCell(idx, i, 0);
    return;
  }

  const int3 ssize = strain.system.grid.size();
  const int sz[3] = {ssize.x, ssize.y, ssize.z};
  const int3 im1_arr[3] = {int3{-1, 0, 0}, int3{0, -1, 0}, int3{0, 0, -1}};
  const int3 ip1_arr[3] = {int3{1, 0, 0}, int3{0, 1, 0}, int3{0, 0, 1}};
  const int3 zero = {0, 0, 0};
  const int3 coo = grid.index2coord(idx);

  real lambda100 = -2. / 3. * B1.valueAt(idx) / (C11.valueAt(idx) - C12.valueAt(idx));
  real lambda111 = -B2.valueAt(idx) / (3. * C44.valueAt(idx));

  for (int i = 0; i < 3; i++) {
    int3 ip1 = ip1_arr[i];  // transl in direction +i
    int3 coo_ip1 = mastergrid.wrap(coo + ip1);
    if (!strain.cellInGeometry(coo_ip1) && sz[i] > 1) {
      strain.setValueInCell(idx, i, 0);
    }
    strain.setValueInCell(
        idx, i,
        3. / 2. * lambda100 * (m.valueAt(coo, i) * m.valueAt(coo, i) - 1. / 3.));
  }

  for (int i = 0; i < 3; i++) {
    for (int j = i + 1; j < 3; j++) {
      const int3 di = (sz[i] > 1) ? im1_arr[i] : zero;
      const int3 dj = (sz[j] > 1) ? im1_arr[j] : zero;
      const int3 nodes[4] = {coo, mastergrid.wrap(coo + di), mastergrid.wrap(coo + dj),
                             mastergrid.wrap(coo + di + dj)};
      real value = 0;
      int factor = 0;
      for (int k = 0; k < 4; k++) {
        if (!m.cellInGeometry(nodes[k])) {
          continue;
        }
        value += m.valueAt(nodes[k], i) * m.valueAt(nodes[k], j);
        factor += 1;
      }
      strain.setValueInCell(idx, 2 + j + i,
                            real(1) / real(factor) * 3. / 2. * lambda111 * value);
    }
  }
}

// todo: this is only a Ferromagnet!
Field evalMagneticStrainTensor(const Ferromagnet* magnet) {
  Field magneticStrain(magnet->staggeredSystem(), 6);
  if (strainTensorAssuredZero(magnet)) {  // todo: better assuredzero
    magneticStrain.makeZero();
    return magneticStrain;
  }

  int ncells = magneticStrain.grid().ncells();
  Grid mastergrid = magnet->world()->mastergrid();

  CuField m = magnet->magnetization()->field().cu();
  CuParameter B1 = magnet->B1.cu();
  CuParameter B2 = magnet->B2.cu();
  CuParameter C11 = magnet->C11.cu();
  CuParameter C12 = magnet->C12.cu();
  CuParameter C44 = magnet->C44.cu();
  CuParameter msat = magnet->msat.cu();

  cudaLaunch(ncells, k_StaggeredMagneticStrainTensor, magneticStrain.cu(), m, B1, B2,
             C11, C12, C44, msat, mastergrid);
  return magneticStrain;
}

FM_FieldQuantity magneticStrainTensorQuantity(const Ferromagnet* magnet) {
  return FM_FieldQuantity(
      magnet, evalMagneticStrainTensor, 6, "magnetic_strain_tensor", "",
      [](const Magnet*) { return false; }, magnet->staggeredSystem());
}

// --------------------------
// elastic strain
Field evalElsaticStrainTensor(const Ferromagnet* magnet) {
  Field totalStrain = evalStrainTensor(magnet);
  Field magneticStrain = evalMagneticStrainTensor(magnet);

  Field elasticStrain = add(1, totalStrain, -1, magneticStrain);
  return elasticStrain;
}

FM_FieldQuantity elasticStrainTensorQuantity(const Ferromagnet* magnet) {
  return FM_FieldQuantity(
      magnet, evalElsaticStrainTensor, 6, "magnetic_strain_tensor", "",
      [](const Magnet*) { return false; }, magnet->staggeredSystem());
}
