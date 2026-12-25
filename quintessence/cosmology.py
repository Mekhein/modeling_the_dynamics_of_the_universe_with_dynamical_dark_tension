from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_HUBBLE_TIME_CONSTANT_GYR = 977.79222168


_PLANCK_MASS_GEV = 2.435363e18
_HUBBLE_KM_S_MPC_TO_INV_S = 1000.0 / 3.0856775814913673e22
_GEV_TO_EV = 1.0e9
_MEV_PER_EV = 1.0e3
_REDUCED_PLANCK_CONSTANT_EV_S = 6.582119569e-16


@dataclass(frozen=True)
class Cosmology:

    H0: float = 67.36
    Omega_m0: float = 0.3153
    Omega_r0: float = 9.2e-5
    N_initial: float = -25.0

    @property
    def Omega_DE0_target(self) -> float:
        return 1.0 - self.Omega_m0 - self.Omega_r0

    @property
    def hubble_time_Gyr(self) -> float:
        return _HUBBLE_TIME_CONSTANT_GYR / self.H0

    def E_lcdm(self, z: float | np.ndarray) -> float | np.ndarray:
        z = np.asarray(z)
        return np.sqrt(
            self.Omega_m0 * (1.0 + z) ** 3
            + self.Omega_r0 * (1.0 + z) ** 4
            + self.Omega_DE0_target
        )

    def H_lcdm(self, z: float | np.ndarray) -> float | np.ndarray:
        return self.H0 * self.E_lcdm(z)

    def density_critical_GeV4(self) -> float:
        H0_inv_s = self.H0 * _HUBBLE_KM_S_MPC_TO_INV_S
        H0_GeV = H0_inv_s * _REDUCED_PLANCK_CONSTANT_EV_S / _GEV_TO_EV
        return 3.0 * _PLANCK_MASS_GEV**2 * H0_GeV**2

    def potential_scale_meV(self, amplitude: float) -> float:
        V0_GeV4 = amplitude * self.density_critical_GeV4()

        return float((V0_GeV4 * 1.0e48) ** 0.25)
