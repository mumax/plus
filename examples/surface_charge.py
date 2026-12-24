"""
In this example we relax a head-to-head domain wall in a small piece of an infinitely long strip.
Both ends of the simulated piece have magnetic surface charges, which do not exist in the infinite
strip. Their stray field tilts the magnetization at the ends, and pulls the domain wall towards the
closest end. This does not happen when the field of these charges is compensated.
"""

import matplotlib.pyplot as plt

from mumaxplus import Ferromagnet, Grid, World
from mumaxplus.util import plot_field, surface_charge_compensation, twodomain


def relax_strip(compensate):
    world = World((4e-9, 4e-9, 5e-9))
    magnet = Ferromagnet(world, Grid((128, 32, 1)))

    # permalloy
    magnet.msat = 800e3
    magnet.aex = 13e-12

    # start with a domain wall which is not in the center
    wall_position = magnet.center[0] - 80e-9
    magnet.magnetization = twodomain((1, 0, 0), (0, 1, 0), (-1, 0, 0), wall_position, 20e-9)

    if compensate:
        # Use the magnetization of the outer cells before it relaxes
        magnet.bias_magnetic_field = surface_charge_compensation(magnet, axis=0)

    magnet.relax()
    return magnet


fig, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True, layout="constrained")
plot_field(relax_strip(compensate=False).magnetization, ax=axes[0], title="Finite strip")
plot_field(relax_strip(compensate=True).magnetization, ax=axes[1], title="Infinite strip")
fig.savefig("surface_charge.png", dpi=200)
plt.show()
