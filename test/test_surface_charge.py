import numpy as np
import pytest

from mumaxplus import Antiferromagnet, Ferromagnet, Grid, World
from mumaxplus.util import MU0, surface_charge_compensation

# All fields are compared relative to MU0 * MSAT.
MSAT = 800e3
ATOL = 1e-5 * MU0 * MSAT

CELLSIZE = (3e-9, 4e-9, 5e-9)


def uniform_magnet(axis, size, pbc_repetitions=(0, 0, 0), geometry=None):
    """Return a prism which is magnetized along its axis."""
    world = World(CELLSIZE)
    magnet = Ferromagnet(world, Grid(size), geometry=geometry)
    if pbc_repetitions != (0, 0, 0):
        world.set_pbc(pbc_repetitions)
    magnet.msat = MSAT
    magnet.magnetization = tuple(float(c == axis) for c in range(3))
    return magnet


def track_with_wall(nx, center):
    """Return a track with a domain wall between two domains along x."""
    x = np.arange(nx) - center
    m = np.zeros((3, 2, 16, nx))
    m[0] = np.where(x < -5, 1, np.where(x > 5, -1, 0))
    m[1] = np.abs(x) <= 5

    magnet = Ferromagnet(World(CELLSIZE), Grid((nx, 16, 2)))
    magnet.msat = MSAT
    magnet.magnetization = m
    return magnet


def total_field(magnet, **kwargs):
    return magnet.demag_field.eval() + surface_charge_compensation(magnet, **kwargs)


class TestInfiniteMagnet:
    """There is no demagnetizing field in an infinite, uniformly magnetized prism."""

    @pytest.mark.parametrize(
        "axis, size", [(0, (40, 10, 3)), (1, (10, 40, 3)), (2, (10, 8, 30))]
    )
    def test_axis(self, axis, size):
        magnet = uniform_magnet(axis, size)
        assert np.max(np.abs(magnet.demag_field.eval())) > 0.1 * MU0 * MSAT
        assert np.max(np.abs(total_field(magnet, axis=axis))) < ATOL

    def test_long_strip(self):
        magnet = uniform_magnet(0, (512, 64, 1))
        assert np.max(np.abs(total_field(magnet))) < ATOL

    @pytest.mark.parametrize(
        "axis, pbc_repetitions", [(0, (0, 2, 0)), (0, (0, 2, 1)), (1, (3, 0, 1))]
    )
    def test_pbc(self, axis, pbc_repetitions):
        magnet = uniform_magnet(axis, (16, 16, 3), pbc_repetitions)
        assert np.max(np.abs(total_field(magnet, axis=axis))) < ATOL

    def test_geometry(self):
        def ellipse(x, y, z):
            return ((y - 22e-9) / 24e-9) ** 2 + ((z - 15e-9) / 18e-9) ** 2 <= 1

        magnet = uniform_magnet(0, (30, 12, 7), geometry=ellipse)
        inside = np.broadcast_to(magnet.geometry, (3, *magnet.grid.shape))
        assert np.max(np.abs(total_field(magnet)[inside])) < ATOL

    def test_ferrimagnet(self):
        magnet = Antiferromagnet(World(CELLSIZE), Grid((30, 8, 2)))
        magnet.sub1.msat = MSAT
        magnet.sub2.msat = 0.4 * MSAT
        magnet.sub1.magnetization = (1, 0, 0)
        magnet.sub2.magnetization = (-1, 0, 0)
        assert np.max(np.abs(total_field(magnet))) < ATOL


class TestPartOfLongerMagnet:
    """The field in a short magnet is the same as in the same part of a longer one."""

    def test_domain_wall(self):
        short = total_field(track_with_wall(60, center=30))
        long = total_field(track_with_wall(160, center=80))
        assert np.max(np.abs(short - long[..., 50:110])) < ATOL

    @pytest.mark.parametrize(
        "boundary, part", [(0, slice(-20, None)), (1, slice(None, 20))]
    )
    def test_one_boundary(self, boundary, part):
        short = total_field(uniform_magnet(0, (20, 8, 2)), boundaries=(boundary,))
        long = total_field(uniform_magnet(0, (60, 8, 2)), boundaries=(boundary,))
        # the other end is not compensated
        assert np.max(np.abs(short)) > 0.1 * MU0 * MSAT
        assert np.max(np.abs(short - long[..., part])) < ATOL


def test_use_as_bias_field():
    magnet = uniform_magnet(0, (20, 8, 2))
    field = surface_charge_compensation(magnet)
    assert field.shape == (3, *magnet.grid.shape)

    magnet.bias_magnetic_field = field
    assert np.max(np.abs(magnet.effective_field.eval())) < ATOL


def test_no_charges():
    magnet = uniform_magnet(1, (20, 8, 2))
    assert np.all(surface_charge_compensation(magnet, axis=0) == 0)


class TestInvalidArguments:
    @pytest.mark.parametrize("axis", [-1, 3, None])
    def test_axis(self, axis):
        with pytest.raises(ValueError):
            surface_charge_compensation(uniform_magnet(0, (4, 4, 1)), axis=axis)

    def test_boundary(self):
        with pytest.raises(ValueError):
            surface_charge_compensation(uniform_magnet(0, (4, 4, 1)), boundaries=(0, 2))

    def test_pbc_along_axis(self):
        with pytest.raises(ValueError):
            surface_charge_compensation(uniform_magnet(0, (4, 4, 1), (1, 0, 0)))
