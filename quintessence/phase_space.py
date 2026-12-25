from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp

from .solver import ModelRun

SQRT6 = np.sqrt(6.0)
SQRT6_OVER_2 = SQRT6 / 2.0


@dataclass(frozen=True)
class FixedPoint:

    x: float
    y: float
    lam: float
    w: float | None
    omega_phi: float
    label: str


@dataclass(frozen=True)
class PhasePortraitResult:

    N: np.ndarray
    x: np.ndarray
    y: np.ndarray
    lam: np.ndarray


@dataclass(frozen=True)
class ExponentialPhaseSpace:

    lam: float
    name: str = "exponential"

    def rhs(self, N: float, state: np.ndarray) -> np.ndarray:
        x, y = state
        bracket = 1.0 + x * x - y * y
        dx = -3.0 * x + SQRT6_OVER_2 * self.lam * y * y + 1.5 * x * bracket
        dy = -SQRT6_OVER_2 * self.lam * x * y + 1.5 * y * bracket
        return np.array([dx, dy], dtype=float)

    @property
    def scaling_point(self) -> FixedPoint | None:
        if self.lam * self.lam >= 6.0:
            return None
        x = self.lam / SQRT6
        y = np.sqrt(1.0 - self.lam * self.lam / 6.0)
        w = -1.0 + self.lam * self.lam / 3.0
        return FixedPoint(
            x=float(x),
            y=float(y),
            lam=float(self.lam),
            w=float(w),
            omega_phi=1.0,
            label="scaling",
        )

    def fixed_points(self) -> list[FixedPoint]:
        points = [
            FixedPoint(0.0, 0.0, self.lam, None, 0.0, "matter"),
            FixedPoint(1.0, 0.0, self.lam, 1.0, 1.0, "kinetic"),
            FixedPoint(-1.0, 0.0, self.lam, 1.0, 1.0, "kinetic"),
        ]
        scaling = self.scaling_point
        if scaling is not None:
            points.append(scaling)
        return points

    def stability_eigenvalues(self) -> tuple[complex, complex] | None:
        point = self.scaling_point
        if point is None:
            return None
        x, y = point.x, point.y
        dfdx = -3.0 + 1.5 * (1.0 + x * x - y * y) + 3.0 * x * x
        dfdy = 2.0 * SQRT6_OVER_2 * self.lam * y - 3.0 * x * y
        dgdx = -SQRT6_OVER_2 * self.lam * y + 3.0 * x * y
        dgdy = -SQRT6_OVER_2 * self.lam * x + 1.5 * (1.0 + x * x - y * y) - 3.0 * y * y
        eigenvalues = np.linalg.eigvals(np.array([[dfdx, dfdy], [dgdx, dgdy]]))
        return complex(eigenvalues[0]), complex(eigenvalues[1])

    def integrate(
        self,
        initial: tuple[float, float],
        N_span: tuple[float, float] = (0.0, 30.0),
        dense_output: bool = True,
    ) -> Any:
        x0, y0 = initial
        if x0 * x0 + y0 * y0 > 1.0 + 1.0e-12 or y0 < -1.0e-12:
            raise ValueError(
                "Начальная точка должна лежать в физической области "
                "x^2 + y^2 <= 1, y >= 0."
            )
        sol = solve_ivp(
            fun=self.rhs,
            t_span=N_span,
            y0=np.array([x0, y0], dtype=float),
            method="DOP853",
            rtol=1.0e-10,
            atol=1.0e-12,
            dense_output=dense_output,
        )
        if not sol.success:
            raise RuntimeError(
                f"Интегрирование фазовой траектории не удалось: {sol.message}"
            )
        return sol


@dataclass(frozen=True)
class PowerLawPhaseSpace:

    alpha: float
    name: str = "inverse_power_law"

    def rhs(self, N: float, state: np.ndarray) -> np.ndarray:
        x, y, lam = state
        bracket = 1.0 + x * x - y * y
        dx = -3.0 * x + SQRT6_OVER_2 * lam * y * y + 1.5 * x * bracket
        dy = -SQRT6_OVER_2 * lam * x * y + 1.5 * y * bracket
        dlam = -SQRT6 * lam * lam * x / self.alpha
        return np.array([dx, dy, dlam], dtype=float)

    @property
    def asymptotic_point(self) -> FixedPoint:
        return FixedPoint(0.0, 1.0, 0.0, -1.0, 1.0, "tracker")

    def integrate(
        self,
        initial: tuple[float, float, float],
        N_span: tuple[float, float] = (0.0, 80.0),
        dense_output: bool = True,
    ) -> Any:
        x0, y0, lam0 = initial
        if x0 * x0 + y0 * y0 > 1.0 + 1.0e-12 or y0 < -1.0e-12 or lam0 < 0.0:
            raise ValueError(
                "Начальная точка должна удовлетворять x^2 + y^2 <= 1, "
                "y >= 0, lambda >= 0."
            )
        sol = solve_ivp(
            fun=self.rhs,
            t_span=N_span,
            y0=np.array([x0, y0, lam0], dtype=float),
            method="DOP853",
            rtol=1.0e-10,
            atol=1.0e-12,
            dense_output=dense_output,
        )
        if not sol.success:
            raise RuntimeError(
                f"Интегрирование фазовой траектории не удалось: {sol.message}"
            )
        return sol


def coordinates_from_run(
    run: ModelRun,
    z: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    state = run.state(z=z)
    x = state.u / SQRT6
    y = np.sqrt(state.U) / state.E
    pot = run.model.potential
    if pot.name == "exponential":
        lam = np.full_like(np.asarray(x, dtype=float), float(pot.parameter))
    elif pot.name == "inverse_power_law":
        lam = float(pot.parameter) / state.phi
    else:
        lam = np.full_like(np.asarray(x, dtype=float), np.nan)
    return x, y, np.asarray(lam, dtype=float)


def trajectory_from_run(
    run: ModelRun,
    z_early: float = 10.0,
    z_late: float = 0.0,
    n_points: int = 500,
) -> PhasePortraitResult:
    if z_early <= z_late:
        raise ValueError("Ожидается z_early > z_late.")
    N_early = -np.log1p(z_early)
    N_late = -np.log1p(z_late)
    N = np.linspace(N_early, N_late, n_points)
    z = np.expm1(-N)
    x, y, lam = coordinates_from_run(run, z)
    return PhasePortraitResult(N=N, x=x, y=y, lam=lam)
