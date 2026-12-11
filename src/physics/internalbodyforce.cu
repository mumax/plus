// todo: 1D and 3D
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

// All cell indices are taken in the staggered grid, not the actual grid.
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
  const int3 im1_arr[3] = {int3{-1, 0, 0}, int3{0, -1, 0}, int3{0, 0, -1}};
  const int3 ip1_arr[3] = {int3{1, 0, 0}, int3{0, 1, 0}, int3{0, 0, 1}};
  const int3 coo = grid.index2coord(idx);

  const int3 tg = traction.posXside.system.grid.size();  // centered grid size
  const int3 o = traction.posXside.system.grid.origin();
  const int3 tcoo = int3{min(coo.x, o.x + tg.x - 1), min(coo.y, o.y + tg.y - 1),
                         min(coo.z, o.z + tg.z - 1)};

  // Active dimensions: a dimension with only one cell is not simulated
  const int3 ms = mastergrid.size();
  const int msize[3] = {ms.x > 0 ? ms.x : tg.x, ms.y > 0 ? ms.y : tg.y,
                        ms.z > 0 ? ms.z : tg.z};

  real f[3] = {0, 0, 0};           // elastic force vector
  for (int i = 0; i < 3; i++) {    // force component
    for (int j = 0; j < 3; j++) {  // derivative direction
      if (msize[j] <= 1)
        continue;  // no derivative along an inactive dimension

      const int3 coo_jm1 = mastergrid.wrap(coo + im1_arr[j]);
      const int3 coo_jp1 = mastergrid.wrap(coo + ip1_arr[j]);
      const bool jm1_inGeo = system.inGeometry(coo_jm1);
      const bool jp1_inGeo = system.inGeometry(coo_jp1);

      if (i == j) {
        // Normal stress: d_i sigma_ii
        if (!jm1_inGeo) {  // "left" boundary
          f[i] += 2 * ws[i] *
                  (stressTensor.valueAt(coo, i) +
                   traction.getSide(i, -1).valueAt(tcoo, i));  // -- = +
        } else if (!jp1_inGeo) {                               // "right" boundary
          f[i] += 2 * ws[i] *
                  (traction.getSide(i, 1).valueAt(tcoo, i) -
                   stressTensor.valueAt(coo_jm1, i));
        } else {
          // 111, ε ~ h^2
          f[i] +=
              ws[i] * (stressTensor.valueAt(coo, i) - stressTensor.valueAt(coo_jm1, i));
        }
      } else {
        // Shear stress: d_j sigma_ij
        if (!jp1_inGeo) {  // Nothing at j+1 means we are *already* outside the magnet
          f[i] = 0.;
          break;
        }
        const int s = i + j + 2;  // (0,1)->3 xy, (0,2)->4 xz, (1,2)->5 yz
        f[i] +=
            ws[j] * (stressTensor.valueAt(coo_jp1, s) - stressTensor.valueAt(coo, s));
      }
    }
  }
  fField.setVectorInCell(idx, real3{f[0], f[1], f[2]});
}

Field evalInternalBodyForce(const Magnet* magnet) {
  Field fField(magnet->staggeredSystem(), 3);
  if (stressTensorAssuredZero(magnet)) {
    fField.makeZero();
    return fField;
  }

  int ncells = fField.grid().ncells();
  Field stressTensor = evalStressTensor(magnet);
  CuBoundaryTraction traction = magnet->boundaryTraction.cu();
  real3 w = 1. / magnet->cellsize();
  Grid mastergrid = magnet->world()->mastergrid();

  cudaLaunch(ncells, k_StaggeredInternalBodyForce, fField.cu(), stressTensor.cu(),
             traction, w, mastergrid);

  return fField;
}

M_FieldQuantity internalBodyForceQuantity(const Magnet* magnet) {
  return M_FieldQuantity(
      magnet, evalInternalBodyForce, 3, "internal_body_force", "N/m3",
      [](const Magnet*) { return false; }, magnet->staggeredSystem());
}
