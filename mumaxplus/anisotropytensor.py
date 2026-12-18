"""AnisotropyTensor implementation."""

import numpy as _np

from .parameter import Parameter


class AnisotropyTensorGroup:
    """Proxy class for managing multiple AnisotropyTensor instances."""

    def __init__(self, tensors):
        self.tensors = tensors

    def __getattr__(self, name):

        if any(hasattr(tensor, name) for tensor in self.tensors):

            def method(*args, **kwargs):
                for tensor in self.tensors:
                    if hasattr(tensor, name):
                        getattr(tensor, name)(*args, **kwargs)

            return method

        raise AttributeError(f"'AnisotropyTensor' object has no attribute '{name}'")

    def __setattr__(self, name, value):
        if name == "tensors":
            super().__setattr__(name, value)
        elif name in AnisotropyTensor.__dict__:
            for tensor in self.tensors:
                setattr(tensor, name, value)
        else:
            raise AttributeError(f"'AnisotropyTensor' object has no attribute '{name}'")


class AnisotropyTensor:
    r"""Contains the anisotropy tensor parameters of a ferromagnet.

    The anisotropy due to the anisotropy tensor is defined by the energy density

    .. math:: \varepsilon_{\text{ani}} = -\sum_{\alpha\beta} K_{\alpha\beta}
              m_{\alpha} m_{\beta}

    The anisotropy tensor :math:`D_{ijk}` is symmetric and thus can be fully described
    by only 6 elements.

    :func:`AnisotropyTensor` has 6 Parameter properties: :attr:`xx`, :attr:`yy`,
    :attr:`zz`, :attr:`xy`, :attr:`xz` and :attr:`yz`. These 6 parameters fully define
    the anisotropy tensor of a ferromagnet. The parameters can be set separately.

    See Also
    --------
    Ferromagnet.anisotropy_tensor
    Ferromagnet.anisotropy_field
    Ferromagnet.anisotropy_energy
    Ferromagnet.anisotropy_energy_density
    """

    def __init__(self, impl):
        """Create an AnisotropyTensor from a cpp AnisotropyTensor instance.

        warning
        -------
        The end user should not create AnisotropyTensor instances. Each Ferromagnet
        already has an AnisotropyTensor as an attribute which can be used to set
        the anisotropy parameters. See :attr:`Ferromagnet.anisotropy_tensor`.

        Parameters
        ----------
        impl: _mumaxpluscpp.AnisotropyTensor
        """
        self._impl = impl

    def make_zero(self):
        """Set all anisotropy tensor parameters to zero."""
        self.xx = 0.0
        self.yy = 0.0
        self.zz = 0.0
        self.xy = 0.0
        self.xz = 0.0
        self.yz = 0.0

    def set_uniaxial(self, ku1, anisU):
        """Set uniaxial ansiotropy in the anisotropy tensor. This function will first
        make the anisotropy tensor zero and then add the uniaxial anisotropy.

        Parameters
        ----------
        ku1
            The uniaxial anisotropy strength
        anisU
            The uniaxial anisotropy direction
        """
        self.make_zero()
        if isinstance(anisU, _np.ndarray) and anisU.shape != (3,):
            self.xx.set(ku1 * anisU[0:1] * anisU[0:1])
            self.yy.set(ku1 * anisU[1:2] * anisU[1:2])
            self.zz.set(ku1 * anisU[2:3] * anisU[2:3])
            self.xy.set(ku1 * anisU[0:1] * anisU[1:2])
            self.xz.set(ku1 * anisU[0:1] * anisU[2:3])
            self.yz.set(ku1 * anisU[1:2] * anisU[2:3])
        else:
            self.xx.set(ku1 * anisU[0] * anisU[0])
            self.yy.set(ku1 * anisU[1] * anisU[1])
            self.zz.set(ku1 * anisU[2] * anisU[2])
            self.xy.set(ku1 * anisU[0] * anisU[1])
            self.xz.set(ku1 * anisU[0] * anisU[2])
            self.yz.set(ku1 * anisU[1] * anisU[2])

    def add_uniaxial(self, ku1, anisU):
        """Add an additional uniaxial ansiotropy to the anisotropy tensor.

        Parameters
        ----------
        ku1
            The uniaxial anisotropy strength
        anisU
            The uniaxial anisotropy direction
        """
        if isinstance(anisU, _np.ndarray) and anisU.shape != (3,):
            self.xx.set(self.xx.eval() + ku1 * anisU[0:1] * anisU[0:1])
            self.yy.set(self.yy.eval() + ku1 * anisU[1:2] * anisU[1:2])
            self.zz.set(self.zz.eval() + ku1 * anisU[2:3] * anisU[2:3])
            self.xy.set(self.xy.eval() + ku1 * anisU[0:1] * anisU[1:2])
            self.xz.set(self.xz.eval() + ku1 * anisU[0:1] * anisU[2:3])
            self.yz.set(self.yz.eval() + ku1 * anisU[1:2] * anisU[2:3])
        else:
            self.xx.set(self.xx.eval() + ku1 * anisU[0] * anisU[0])
            self.yy.set(self.yy.eval() + ku1 * anisU[1] * anisU[1])
            self.zz.set(self.zz.eval() + ku1 * anisU[2] * anisU[2])
            self.xy.set(self.xy.eval() + ku1 * anisU[0] * anisU[1])
            self.xz.set(self.xz.eval() + ku1 * anisU[0] * anisU[2])
            self.yz.set(self.yz.eval() + ku1 * anisU[1] * anisU[2])

    @property
    def xx(self) -> Parameter:
        """Anisotropy tensor parameter `K_xx` (J/m²).

        Returns
        -------
        Parameter
            anisotropy parameter `K_xx`
        """
        return Parameter(self._impl.xx)

    @xx.setter
    def xx(self, value):
        self.xx.set(value)

    @property
    def yy(self) -> Parameter:
        """Anisotropy tensor parameter `k_yy` (J/m²).

        Returns
        -------
        Parameter
            Anisotropy parameter `K_yy`
        """
        return Parameter(self._impl.yy)

    @yy.setter
    def yy(self, value):
        self.yy.set(value)

    @property
    def zz(self) -> Parameter:
        """Anisotropy tensor parameter `K_zz` (J/m²).

        Returns
        -------
        Parameter
        """
        return Parameter(self._impl.zz)

    @zz.setter
    def zz(self, value):
        self.zz.set(value)

    @property
    def xy(self) -> Parameter:
        """Anisotropy tensor parameter `K_xy` (J/m²).

        Returns
        -------
        Parameter
        """
        return Parameter(self._impl.xy)

    @xy.setter
    def xy(self, value):
        self.xy.set(value)

    @property
    def xz(self) -> Parameter:
        """Anisotropy tensor parameter `K_xz` (J/m²).

        Returns
        -------
        Parameter
        """
        return Parameter(self._impl.xz)

    @xz.setter
    def xz(self, value):
        self.xz.set(value)

    @property
    def yz(self) -> Parameter:
        """Anisotropy tensor parameter `K_yz` (J/m²).

        Returns
        -------
        Parameter
        """
        return Parameter(self._impl.yz)

    @yz.setter
    def yz(self, value):
        self.yz.set(value)
