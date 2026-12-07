#include <cassert>

#include "cudalaunch.hpp"
#include "elasticenergies.hpp"
#include "elastodynamics.hpp"
#include "energy.hpp"
#include "field.hpp"
#include "magnet.hpp"
#include "parameter.hpp"
#include "straintensor.hpp"
#include "stresstensor.hpp"
#include "world.hpp"

// ========== Kinetic Energy ==========

bool kineticEnergyAssuredZero(const Magnet* magnet) {
  return ((!magnet->enableElastodynamics()) || magnet->rho.assuredZero());
}

// The velocity components live on the faces of the staggered grid. The energy
// that is conserved by the staggered scheme is the sum of 1/2 rho v_i^2 over the
// components at their own positions. Averaging v to the cell center first and
// squaring afterwards, (a+b)^2/4, is not that quantity: it equals (a^2+b^2)/2 -
// (a-b)^2/4 and thus systematically undercounts rough velocity fields.
// Instead, square at the native position and average the squares to the cell.
__global__ void k_kineticEnergyDensity(CuField kinField,
                                       const CuField velocity,
                                       const CuParameter rho,
                                       const Grid mastergrid) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const CuSystem system = kinField.system;

  // When outside the geometry, set to zero and return early
  if (!system.inGeometry(idx)) {
    if (system.grid.cellInGrid(idx)) {
      kinField.setValueInCell(idx, 0, 0);
    }
    return;
  }

  const int3 coo = system.grid.index2coord(idx);
  const int3 ssize = velocity.system.grid.size();
  const int3 e[3] = {int3{1, 0, 0}, int3{0, 1, 0}, int3{0, 0, 1}};
  const int sz[3] = {ssize.x, ssize.y, ssize.z};

  real sumSquares = 0;
  for (int i = 0; i < 3; i++) {
    // The staggered grid has an extra node only in dimensions with size > 1.
    const int3 coo_ip1 = (sz[i] > 1) ? mastergrid.wrap(coo + e[i]) : coo;
    const real a = velocity.valueAt(coo, i);
    const real b = velocity.cellInGeometry(coo_ip1) ? velocity.valueAt(coo_ip1, i) : a;
    sumSquares += 0.5 * (a * a + b * b);
  }

  kinField.setValueInCell(idx, 0, 0.5 * rho.valueAt(idx) * sumSquares);
}

Field evalKineticEnergyDensity(const Magnet* magnet) {
  Field kinField(magnet->system(), 1);
  if (kineticEnergyAssuredZero(magnet)) {
    kinField.makeZero();
    return kinField;
  }

  int ncells = kinField.grid().ncells();
  CuField velocity = magnet->staggeredVelocity()->field().cu();  // not centered
  CuParameter rho = magnet->rho.cu();
  Grid mastergrid = magnet->world()->mastergrid();
  cudaLaunch(ncells, k_kineticEnergyDensity, kinField.cu(), velocity, rho, mastergrid);
  return kinField;
}

real evalKineticEnergy(const Magnet* magnet) {
  if (kineticEnergyAssuredZero(magnet))
    return 0.0;

  real edens = kineticEnergyDensityQuantity(magnet).average()[0];
  return energyFromEnergyDensity(magnet, edens);
}

M_FieldQuantity kineticEnergyDensityQuantity(const Magnet* magnet) {
  return M_FieldQuantity(magnet, evalKineticEnergyDensity, 1, "kinetic_energy_density",
                         "J/m3");
}

M_ScalarQuantity kineticEnergyQuantity(const Magnet* magnet) {
  return M_ScalarQuantity(magnet, evalKineticEnergy, "kinetic_energy", "J");
}

// ========== Elastic Energy ==========

// Normal stress and strain live at the cell centers, shear stress and strain at
// the nodes of the staggered grid. The energy conserved by the staggered scheme is
// 1/2 sigma_ii eps_ii at the centers plus sigma_ij eps_ij at the nodes, with the
// product taken at each node. Averaging sigma_ij and eps_ij separately to the cell
// center and multiplying afterwards (product of averages) is not that quantity and
// undercounts. Here the products are formed at the nodes, and only then is each
// node's energy distributed over its (up to) four neighbouring cells.
// `stress` and `strain` are the raw staggered fields (not centered).
__global__ void k_elasticEnergyDensity(CuField elField,
                                       const CuField stress,
                                       const CuField strain,
                                       const Grid mastergrid) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const CuSystem system = elField.system;

  // When outside the geometry, set to zero and return early
  if (!system.inGeometry(idx)) {
    if (system.grid.cellInGrid(idx)) {
      elField.setValueInCell(idx, 0, 0);
    }
    return;
  }

  const int3 coo = system.grid.index2coord(idx);
  const int3 ssize = stress.system.grid.size();
  const int3 e[3] = {int3{1, 0, 0}, int3{0, 1, 0}, int3{0, 0, 1}};
  const int sz[3] = {ssize.x, ssize.y, ssize.z};
  const int3 zero = int3{0, 0, 0};

  real value = 0;

  // Normal components, located at the cell center
  for (int i = 0; i < 3; i++)
    value += 0.5 * stress.valueAt(coo, i) * strain.valueAt(coo, i);

  // Shear components (xy, xz, yz = 3, 4, 5), located at the nodes:
  // average of the products over the 4 surrounding nodes.
  int comp = 3;
  for (int i = 0; i < 3; i++) {
    for (int j = i + 1; j < 3; j++, comp++) {
      const int3 di = (sz[i] > 1) ? e[i] : zero;
      const int3 dj = (sz[j] > 1) ? e[j] : zero;
      const int3 nodes[4] = {coo, mastergrid.wrap(coo + di), mastergrid.wrap(coo + dj),
                             mastergrid.wrap(coo + di + dj)};
      for (int k = 0; k < 4; k++)
        value += 0.25 * stress.valueAt(nodes[k], comp) * strain.valueAt(nodes[k], comp);
    }
  }

  elField.setValueInCell(idx, 0, value);
}

Field evalElasticEnergyDensity(const Magnet* magnet) {
  Field elField(magnet->system(), 1);
  if (elasticityAssuredZero(magnet)) {
    elField.makeZero();
    return elField;
  }

  int ncells = elField.grid().ncells();
  // Only the elastic stress belongs in the elastic energy. The total stress tensor
  // also contains the viscous stress whenever damping is enabled, which would add a
  // spurious (non-conservative) term to this energy.
  Field strain = evalStrainTensor(magnet);
  Field stress = evalElasticStress(magnet->asFM(), &strain);
  Grid mastergrid = magnet->world()->mastergrid();
  cudaLaunch(ncells, k_elasticEnergyDensity, elField.cu(), stress.cu(), strain.cu(),
             mastergrid);
  return elField;
}

real evalElasticEnergy(const Magnet* magnet) {
  if (elasticityAssuredZero(magnet))
    return 0.0;

  real edens = elasticEnergyDensityQuantity(magnet).average()[0];
  return energyFromEnergyDensity(magnet, edens);
}

M_FieldQuantity elasticEnergyDensityQuantity(const Magnet* magnet) {
  return M_FieldQuantity(magnet, evalElasticEnergyDensity, 1, "elastic_energy_density",
                         "J/m3");
}

M_ScalarQuantity elasticEnergyQuantity(const Magnet* magnet) {
  return M_ScalarQuantity(magnet, evalElasticEnergy, "elastic_energy", "J");
}
