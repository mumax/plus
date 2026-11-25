#include "cudalaunch.hpp"
#include "elastodynamics.hpp"
#include "field.hpp"
#include "internalbodyforce.hpp"
#include "magnet.hpp"
#include "parameter.hpp"
#include "stresstensor.hpp"
#include "traction.hpp"

__device__ int tensorComp(int row, int col) {
  return (row == col) ? row : row + col + 2;
}

__device__ int3 tensorRowComps(int row) {
  return int3{tensorComp(row, 0), tensorComp(row, 1), tensorComp(row, 2)};
}

// todo: check formulas and BC
__global__ void k_StaggeredInternalBodyForce(CuField fField,
                                             const CuField stressTensor,
                                             const CuBoundaryTraction traction,
                                             const real3 w,  // 1 / cellsize
                                             const Grid mastergrid) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const CuSystem system = fField.system;
  const Grid grid = system.grid;

  // When outside the geometry, set to zero and return early
  if (!system.inGeometry(idx)) {
    if (grid.cellInGrid(idx)) {
      fField.setVectorInCell(idx, real3{0, 0, 0});
    }
    return;
  }

  // array instead of real3 to get indexing [i]
  const real ws[3] = {w.x, w.y, w.z};
  const int2 im1_arr[3] = {int3{-1, 0, 0}, int3{0, -1, 0}};
  const int2 ip1_arr[3] = {int3{1, 0, 0}, int3{0, 1, 0}};
  const int2 coo = grid.index2coord(idx);

  real3 f = {0, 0, 0};  // elastic force vector
  for (int i = 0; i < 2; i++) {
    int3 stressRow = tensorRowComps(i);
    for (int j = 0; j < 2; j++) {
      // translate in direction j
      int3 jm1 = im1_arr[j];  // transl in direction -i
      int3 jp1 = ip1_arr[j];  // transl in direction +i

      int3 coo_jm1 = mastergrid.wrap(coo + jm1);
      int3 coo_jp1 = mastergrid.wrap(coo + jp1);

      bool jm1_inGeo = system.inGeometry(coo_jm1);
      bool jp1_inGeo = system.inGeometry(coo_jp1);

      if (i == j) {
        if (!jm1_inGeo) {  // left boundary
          f[i] += 2 * ws[i] *
                  (stressTensor.vectorAt(coo, stressRow)[i] +
                   traction.getSide(i, -1).vectorAt(idx)[i]);  // -- = +
        } else if (!jp1_inGeo) {                               // right boundary
          f[i] += 2 * ws[i] *
                  (traction.getSide(i, 1).vectorAt(idx)[i] -
                   stressTensor.vectorAt(coo_jm1, stressRow)[i]);
        } else {
          // 111, ε ~ h^2
          f[i] += ws[i] * (stressTensor.vectorAt(coo, stressRow)[i] -
                           stressTensor.vectorAt(coo_im1, stressRow)[i]);
        }
      } else {
        if (!jp1_inGeo) {
          // Nothing at i+1 means we are *already* outside the magnet
          f[i] = 0.;
          f[2] = 0;
          break;
        } else {
          // 111, ε ~ h^2
          f[i] += ws[j] * (stressTensor.vectorAt(coo_jp1, stressRow)[j] -
                           stressTensor.vectorAt(coo, stressRow)[j]);

          f[2] += ws[2] * (stressTensor.vectorAt(coo_jp1, stressRow)[2] -
                           stressTensor.vectorAt(coo, stressRow)[2]);
        }
      }
    }
  }
  fField.setVectorInCell(idx, f);
}

/**
 * Numerical divergence of stress with central five-point stencil in bulk
 * material. Lower order accuracy (three-point stencil) central difference is
 * used in bulk 1 cell away from boundary. The traction is applied at the
 * boundary, implemented using a custom second-order-accurate three-point
 * stencil.
 */
__global__ void k_internalBodyForce(CuField fField,
                                    const CuField stressTensor,
                                    const CuBoundaryTraction traction,
                                    const real3 w,  // 1 / cellsize
                                    const Grid mastergrid) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const CuSystem system = fField.system;
  const Grid grid = system.grid;

  // When outside the geometry, set to zero and return early
  if (!system.inGeometry(idx)) {
    if (grid.cellInGrid(idx)) {
      fField.setVectorInCell(idx, real3{0, 0, 0});
    }
    return;
  }

  // array instead of real3 to get indexing [i]
  const real ws[3] = {w.x, w.y, w.z};
  const int3 im2_arr[3] = {int3{-2, 0, 0}, int3{0, -2, 0}, int3{0, 0, -2}};
  const int3 im1_arr[3] = {int3{-1, 0, 0}, int3{0, -1, 0}, int3{0, 0, -1}};
  const int3 ip1_arr[3] = {int3{1, 0, 0}, int3{0, 1, 0}, int3{0, 0, 1}};
  const int3 ip2_arr[3] = {int3{2, 0, 0}, int3{0, 2, 0}, int3{0, 0, 2}};
  const int3 coo = grid.index2coord(idx);

  real3 f = {0, 0, 0};  // elastic force vector
  for (int i = 0; i < 3; i++) {
    // i is {x, y, z} derivative direction and stress tensor row
    // f_j = ∂i σ_ij

    int3 stressRow = tensorRowComps(i);

    // translate in direction i
    int3 im2 = im2_arr[i], im1 = im1_arr[i];  // transl in direction -i
    int3 ip1 = ip1_arr[i], ip2 = ip2_arr[i];  // transl in direction +i

    int3 coo_im2 = mastergrid.wrap(coo + im2);
    int3 coo_im1 = mastergrid.wrap(coo + im1);
    int3 coo_ip1 = mastergrid.wrap(coo + ip1);
    int3 coo_ip2 = mastergrid.wrap(coo + ip2);

    bool im2_inGeo = system.inGeometry(coo_im2);
    bool im1_inGeo = system.inGeometry(coo_im1);
    bool ip1_inGeo = system.inGeometry(coo_ip1);
    bool ip2_inGeo = system.inGeometry(coo_ip2);

    if (!im1_inGeo && !ip1_inGeo) {
      // --1-- central difference of boundary stress, ε ~ h^2
      f += ws[i] * (traction.getSide(i, 1).vectorAt(idx)
                    // -1 from stencil * -1 from normal vector
                    + traction.getSide(i, -1).vectorAt(idx));
    } else if (!im1_inGeo) {
      // --11- left boundary, custom difference + traction BC,  ε ~ h^2
      f += ws[i] * (
                       // stress row at coo_i-1/2 = boundary traction * negative sense
                       // of normal vector -1 from stencil * -1 from normal vector
                       4. / 3. * traction.getSide(i, -1).vectorAt(idx) +
                       stressTensor.vectorAt(idx, stressRow)  // +3/3 weight
                       + 1. / 3. * stressTensor.vectorAt(coo_ip1, stressRow));
    } else if (!ip1_inGeo) {
      // -11-- right boundary, custom difference + traction BC,  ε ~ h^2
      f += ws[i] * (-1. / 3. * stressTensor.vectorAt(coo_im1, stressRow) -
                    stressTensor.vectorAt(idx, stressRow)  // -3/3 weight
                    // stress row at coo_i+1/2 = boundary traction * positive
                    // sense of normal vector
                    + 4. / 3. * traction.getSide(i, 1).vectorAt(idx));
    } else if (!im2_inGeo || !ip2_inGeo) {
      // -111-, 1111-, -1111 central difference,  ε ~ h^2
      f += 0.5 * ws[i] *
           (stressTensor.vectorAt(coo_ip1, stressRow) -
            stressTensor.vectorAt(coo_im1, stressRow));
    } else {  // all 5 points are safe for sure
      // 11111 central difference,  ε ~ h^4
      f += ws[i] * ((4. / 6.) * (stressTensor.vectorAt(coo_ip1, stressRow) -
                                 stressTensor.vectorAt(coo_im1, stressRow)) +
                    (1. / 12.) * (stressTensor.vectorAt(coo_im2, stressRow) -
                                  stressTensor.vectorAt(coo_ip2, stressRow)));
    }
  }

  fField.setVectorInCell(idx, f);
}

Field evalInternalBodyForce(const Magnet* magnet) {
  Field fField(magnet->system(), 3);
  if (stressTensorAssuredZero(magnet)) {
    fField.makeZero();
    return fField;
  }

  int ncells = fField.grid().ncells();
  Field stressTensor = evalStressTensor(magnet);
  CuBoundaryTraction traction = magnet->boundaryTraction.cu();
  real3 w = 1. / magnet->cellsize();
  Grid mastergrid = magnet->world()->mastergrid();

  cudaLaunch(ncells, k_internalBodyForce, fField.cu(), stressTensor.cu(), traction, w,
             mastergrid);

  return fField;
}

M_FieldQuantity internalBodyForceQuantity(const Magnet* magnet) {
  return M_FieldQuantity(magnet, evalInternalBodyForce, 3, "internal_body_force",
                         "N/m3");
}
