"""Compensate the magnetic charges at the ends of a magnet."""

import numpy as _np
from scipy.signal import fftconvolve as _fftconvolve

from .constants import MU0 as _MU0


def surface_charge_compensation(magnet, axis=0, boundaries=(0, 1)):
    """Field that compensates the magnetic charges at the ends of a magnet.

    There are magnetic surface charges at the ends of a magnet where its magnetization
    points inwards or outwards. Their stray field demagnetizes the ends. This is
    unwanted when the magnet represents a piece of a much longer one, for example of a
    racetrack or a spin-wave guide.

    This function calculates the field of the opposite charges. With this field as bias
    magnetic field, the magnet behaves as if it continues to infinity at both ends, with
    the magnetization along `axis` that its outer cells have when this function is
    called. This is similar to `ext_rmSurfaceCharge` in mumax³.

    Parameters
    ----------
    magnet : Magnet
        The magnet, of which the magnetization and saturation magnetization are already
        set. For a magnet with multiple sublattices, this is the host magnet.
    axis : int, default=0
        The axis along which the magnet should continue. Possible values are 0
        (x-direction), 1 (y-direction) and 2 (z-direction). The world can only have
        periodic boundary conditions along the other axes.
    boundaries : iterable of int, default=(0, 1)
        The ends at which the charges should be compensated: 0 = Left/Bottom,
        1 = Right/Top.

    Returns
    -------
    ndarray
        Magnetic field (T) in each cell of the magnet, with shape (3, nz, ny, nx).

    Notes
    -----
    The field is averaged over the volume of each cell, just like the demagnetizing
    field. The sum of both is therefore negligible (less than 1e-6 µ0 Ms) in a prism
    which is uniformly magnetized along `axis`.

    Only the charges at the ends are compensated. The stray field from the sides of the
    missing parts is not included, for example if these are magnetized out of plane.

    Examples
    --------
    Let a domain wall move in an infinitely long track.

    >>> magnet.magnetization = twodomain((1, 0, 0), (0, 1, 0), (-1, 0, 0), x0, width)
    >>> magnet.bias_magnetic_field = surface_charge_compensation(magnet)
    >>> world.center_domain_wall(comp=0, axis=0)

    The bias magnetic field of the magnet is now in use. Uniform fields can be applied
    with `World.bias_magnetic_field`, other fields with `Parameter.add_time_term`.

    See Also
    --------
    mumaxplus.World.center_domain_wall
    """
    if axis not in (0, 1, 2):
        raise ValueError("The `axis` should be 0 (x), 1 (y) or 2 (z).")
    boundaries = set(boundaries)
    if not boundaries <= {0, 1}:
        raise ValueError("The `boundaries` should be 0 (left/bottom) or 1 (right/top).")

    world = magnet.world
    if world.pbc_repetitions[axis] != 0:
        raise ValueError("A magnet has no ends along a periodic axis.")

    # Use `axis` as the first axis. The order of the other axes (z, y, x) is kept.
    components = [axis] + [c for c in (2, 1, 0) if c != axis]
    cellsize = [magnet.cellsize[c] for c in components]
    repetitions = [world.pbc_repetitions[c] for c in components[1:]]
    period = [world.mastergrid.size[c] for c in components[1:]]
    magnetization = magnet.full_magnetization.eval()[axis].astype(float)
    magnetization = _np.moveaxis(magnetization, 2 - axis, 0)

    n, *n_side = magnetization.shape
    reach = [r * p + m - 1 for r, p, m in zip(repetitions, period, n_side)]
    field = _np.zeros((3, n, *n_side))

    # Handle a limited number of layers at once to save memory
    kernel_size = 3 * n * _np.prod([2 * r + 1 for r in reach])
    n_chunks = min(n, 1 + kernel_size // 2**24)
    for layers in _np.array_split(_np.arange(n), n_chunks):
        kernel = _end_face_kernel(layers, reach, cellsize)
        for boundary in boundaries:
            charges = _periodic_images(magnetization[-boundary], repetitions, period)
            h = _fftconvolve(kernel, charges[None, None], mode="valid", axes=(2, 3))
            if boundary == 0:
                field[:, layers] += h
            else:  # mirror image with opposite charges
                field[0, n - 1 - layers] += h[0]
                field[1:, n - 1 - layers] -= h[1:]

    result = _np.empty((3, *magnet.grid.shape))
    for component, h in zip(components, field):
        result[component] = _MU0 * _np.moveaxis(h, 0, 2 - axis)
    return result


def _periodic_images(charges, repetitions, period):
    """Add the charges of the periodic images along both axes."""
    for axis in (0, 1):
        r, p, m = repetitions[axis], period[axis], charges.shape[axis]
        size = list(charges.shape)
        size[axis] = 2 * r * p + m
        repeated = _np.zeros(size)
        for i in range(2 * r + 1):
            part = slice(i * p, i * p + m)
            repeated[(slice(None),) * axis + (part,)] = charges
        charges = repeated
    return charges


def _end_face_kernel(layers, reach, cellsize):
    """Field, averaged over a cell, of a charged face at the start of layer 0.

    Parameters
    ----------
    layers : ndarray of int
        Indices of the layers in which the field is calculated.
    reach : list of int
        Largest distance, in number of cells, along the two sides of the face.
    cellsize : list of float
        Dimensions of the cell, normal to the face and along its two sides.

    Returns
    -------
    ndarray
        Magnetic field (A/m) for a surface charge density of 1 A/m, with shape
        (3, len(layers), 2 * reach[0] + 1, 2 * reach[1] + 1). The first component is
        normal to the face.
    """
    dx, dy, dz = cellsize
    ix = layers[:, None, None]
    iy = _np.arange(-reach[0], reach[0] + 1)[None, :, None]
    iz = _np.arange(-reach[1], reach[1] + 1)[None, None, :]
    x, y, z = (ix + 0.5) * dx, iy * dy, iz * dz

    # Integrate the field of a point charge over the face and over the cell. There are
    # two Gauss-Legendre points per integral. In y and z, their distances coincide.
    kernel = _np.zeros((3, *_np.broadcast_shapes(x.shape, y.shape, z.shape)))
    s = 1 / _np.sqrt(3)
    for xi in (x - s * dx / 2, x + s * dx / 2):
        for yi, wy in ((y - s * dy, 1), (y, 2), (y + s * dy, 1)):
            for zi, wz in ((z - s * dz, 1), (z, 2), (z + s * dz, 1)):
                h = wy * wz * (xi**2 + yi**2 + zi**2) ** -1.5
                kernel[0] += h * xi
                kernel[1] += h * yi
                kernel[2] += h * zi
    kernel *= dy * dz / (4 * _np.pi) / 32

    # This is not accurate enough for nearby cells. Use the exact result for these.
    near = x**2 + y**2 + z**2 < (16 * max(cellsize)) ** 2
    ix, iy, iz = (_np.broadcast_to(i, near.shape)[near] for i in (ix, iy, iz))
    exact = _np.zeros((3, ix.size))
    for i, wx in ((0, 1), (1, -1)):
        for j, wy in ((-1, 1), (0, -2), (1, 1)):
            for k, wz in ((-1, 1), (0, -2), (1, 1)):
                corner = (ix + i) * dx, (iy + j) * dy, (iz + k) * dz
                exact += wx * wy * wz * _newell(*corner)
    kernel[:, near] = exact / (4 * _np.pi * dx * dy * dz)
    return kernel


def _newell(x, y, z):
    """Indefinite integrals for the field of a face normal to x."""
    return _np.array([_newell_f(x, y, z), _newell_g(x, y, z), _newell_g(x, z, y)])


def _newell_f(x, y, z):
    """Eq. 27 in the paper of Newell (https://doi.org/10.1029/93JB00694)."""
    R = _np.sqrt(x**2 + y**2 + z**2)
    return (
        y / 2 * (z**2 - x**2) * _np.arcsinh(_ratio(y, _np.hypot(x, z)))
        + z / 2 * (y**2 - x**2) * _np.arcsinh(_ratio(z, _np.hypot(x, y)))
        - x * y * z * _np.arctan(_ratio(y * z, x * R))
        + (2 * x**2 - y**2 - z**2) * R / 6
    )


def _newell_g(x, y, z):
    """Eq. 32 in the paper of Newell (https://doi.org/10.1029/93JB00694)."""
    R = _np.sqrt(x**2 + y**2 + z**2)
    return (
        x * y * z * _np.arcsinh(_ratio(z, _np.hypot(x, y)))
        + y / 6 * (3 * z**2 - y**2) * _np.arcsinh(_ratio(x, _np.hypot(y, z)))
        + x / 6 * (3 * z**2 - x**2) * _np.arcsinh(_ratio(y, _np.hypot(x, z)))
        - z * y**2 / 2 * _np.arctan(_ratio(x * z, y * R))
        - z * x**2 / 2 * _np.arctan(_ratio(y * z, x * R))
        - z**3 / 6 * _np.arctan(_ratio(x * y, z * R))
        - x * y * R / 3
    )


def _ratio(a, b):
    """Return a / b, or 0 if b is 0. The terms with these ratios vanish in that case."""
    return _np.divide(a, b, out=_np.zeros_like(a), where=b != 0)
