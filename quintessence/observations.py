from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def cpl_w(z: float | np.ndarray, w0: float, wa: float) -> np.ndarray:
    z_arr = np.asarray(z, dtype=float)
    return w0 + wa * z_arr / (1.0 + z_arr)


@dataclass(frozen=True)
class CPLConstraint:

    name: str
    w0: float
    sigma_w0: float
    wa: float
    sigma_wa: float
    correlation: float
    source: str
    note: str = ""

    @property
    def covariance(self) -> np.ndarray:
        return np.array(
            [
                [self.sigma_w0**2, self.correlation * self.sigma_w0 * self.sigma_wa],
                [self.correlation * self.sigma_w0 * self.sigma_wa, self.sigma_wa**2],
            ],
            dtype=float,
        )

    @property
    def mean(self) -> np.ndarray:
        return np.array([self.w0, self.wa], dtype=float)

    def sample(self, n_samples: int = 20000, seed: int = 42) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return rng.multivariate_normal(self.mean, self.covariance, size=n_samples)

    def w_band(
        self,
        z: np.ndarray,
        n_samples: int = 20000,
        seed: int = 42,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        samples = self.sample(n_samples=n_samples, seed=seed)
        z_arr = np.asarray(z, dtype=float)
        w_samples = cpl_w(
            z_arr[None, :], samples[:, 0][:, None], samples[:, 1][:, None]
        )
        median = np.median(w_samples, axis=0)
        low, high = np.percentile(w_samples, [16.0, 84.0], axis=0)
        central = cpl_w(z_arr, self.w0, self.wa)
        return median, low, high, central

    def __str__(self) -> str:
        return (
            f"{self.name}: w0 = {self.w0:.3f} +/- {self.sigma_w0:.3f}, "
            f"wa = {self.wa:.3f} +/- {self.sigma_wa:.3f}, rho = {self.correlation:.3f}"
        )


DESI_DR2_CMB_PANTHEON_PLUS = CPLConstraint(
    name="DESI DR2 + CMB + Pantheon+",
    w0=-0.838,
    sigma_w0=0.055,
    wa=-0.62,
    sigma_wa=0.205,
    correlation=-0.8867,
    source="DESI Collaboration, arXiv:2503.14738 (Phys. Rev. D 112, 083515, 2025)",
    note=(
        "Средние и 1sigma-ошибки — из статьи; корреляция оценена по "
        "публичным цепочкам cmb_pantheonplus.*.txt репозитория "
        "josephelliot1/DR2_BAO_figures."
    ),
)

__all__ = [
    "CPLConstraint",
    "DESI_DR2_CMB_PANTHEON_PLUS",
    "cpl_w",
]
