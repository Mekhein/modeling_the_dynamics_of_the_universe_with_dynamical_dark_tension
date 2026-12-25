from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from .cosmology import Cosmology
from .potentials import Potential


@dataclass
class BackgroundState:

    N: np.ndarray
    z: np.ndarray
    a: np.ndarray
    phi: np.ndarray
    u: np.ndarray
    tau: np.ndarray
    t_Gyr: np.ndarray
    E2: np.ndarray
    E: np.ndarray
    Omega_m: np.ndarray
    Omega_r: np.ndarray
    Omega_phi: np.ndarray
    w_phi: np.ndarray
    U: np.ndarray
    Up: np.ndarray


@dataclass
class ModelRun:

    model: "QuintessenceModel"
    amplitude: float
    solution: Any

    def state(
        self,
        z: float | np.ndarray | None = None,
        N: float | np.ndarray | None = None,
    ) -> BackgroundState:
        if z is not None and N is not None:
            raise ValueError("Задайте только один аргумент: z или N.")
        if z is None and N is None:
            N = 0.0
        if z is not None:
            z_arr = np.asarray(z, dtype=float)
            if np.any(z_arr < -1.0):
                raise ValueError("Красное смещение должно удовлетворять z >= -1.")
            N_arr = -np.log1p(z_arr)
        else:
            N_arr = np.asarray(N, dtype=float)
        return self.model.evaluate(self.solution, self.amplitude, N_arr)

    def w(self, z: float | np.ndarray) -> np.ndarray:
        return self.state(z=z).w_phi

    def Omega_DE(self, z: float | np.ndarray) -> np.ndarray:
        return self.state(z=z).Omega_phi

    @property
    def age_Gyr(self) -> float:
        return float(self.state(N=0.0).t_Gyr[0])

    def __repr__(self) -> str:
        return (
            f"ModelRun({self.model.label}, U0={self.amplitude:.6g}, "
            f"w0={float(self.w(0.0)[0]):.4f})"
        )


@dataclass
class QuintessenceModel:

    potential: Potential
    cosmology: Cosmology = field(default_factory=Cosmology)
    phi_initial: float = 0.0
    u_initial: float = 0.0
    N_initial: float | None = None
    amplitude_bracket: tuple[float, float] = (1.0e-6, 1.0e6)
    rtol: float = 1.0e-11
    atol: float = 1.0e-13

    def __post_init__(self) -> None:

        self.potential.value(self.phi_initial)
        if self.u_initial**2 >= 6.0:
            raise ValueError("Начальное значение u должно удовлетворять u^2 < 6.")
        if self.N_initial is None:
            self.N_initial = self.cosmology.N_initial
        if self.N_initial >= 0.0:
            raise ValueError("N_initial должно быть отрицательным (ранняя Вселенная).")

    @property
    def label(self) -> str:
        p = self.potential
        return f"{p.name}({p.parameter_name}={p.parameter:g})"

    def _rhs(self, N: float, y: np.ndarray, amplitude: float) -> list[float]:
        phi, u, _tau = y
        U = amplitude * self.potential.value(phi)
        Up = amplitude * self.potential.derivative(phi)

        OmN = self.cosmology.Omega_m0 * np.exp(-3.0 * N)
        OrN = self.cosmology.Omega_r0 * np.exp(-4.0 * N)

        denominator = 1.0 - u * u / 6.0
        if denominator <= 0.0:
            raise FloatingPointError("Нарушено условие u^2 < 6.")
        E2 = (OmN + OrN + U) / denominator
        if E2 <= 0.0 or not np.isfinite(E2):
            raise FloatingPointError("Получено нефизическое E^2 <= 0.")

        Hrel = -(3.0 * OmN + 4.0 * OrN + E2 * u * u) / (2.0 * E2)
        du = -(3.0 + Hrel) * u - 3.0 * Up / E2
        dphi = u
        dtau = 1.0 / np.sqrt(E2)
        return [dphi, du, dtau]

    def _integrate(self, amplitude: float) -> Any:
        if amplitude <= 0.0:
            raise ValueError("Амплитуда потенциала должна быть положительной.")
        sol = solve_ivp(
            fun=lambda N, y: self._rhs(N, y, amplitude),
            t_span=(self.N_initial, 0.0),
            y0=np.array([self.phi_initial, self.u_initial, 0.0], dtype=float),
            method="DOP853",
            rtol=self.rtol,
            atol=self.atol,
            dense_output=True,
        )
        if not sol.success:
            raise RuntimeError(
                f"Интегрирование не удалось для {self.label}, "
                f"U0={amplitude}: {sol.message}"
            )
        return sol

    def evaluate(
        self,
        solution: Any,
        amplitude: float,
        N: np.ndarray,
    ) -> BackgroundState:
        N_arr = np.atleast_1d(np.asarray(N, dtype=float))
        N_min, N_max = float(solution.t[0]), float(solution.t[-1])
        if np.any(N_arr < N_min - 1.0e-12) or np.any(N_arr > N_max + 1.0e-12):
            raise ValueError(
                f"Запрошенные N вне интервала интегрирования [{N_min}, {N_max}]."
            )
        N_arr = np.clip(N_arr, N_min, N_max)

        Y = solution.sol(N_arr)
        phi = np.atleast_1d(Y[0])
        u = np.atleast_1d(Y[1])
        tau = np.atleast_1d(Y[2])

        U = amplitude * self.potential.value(phi)
        Up = amplitude * self.potential.derivative(phi)
        OmN = self.cosmology.Omega_m0 * np.exp(-3.0 * N_arr)
        OrN = self.cosmology.Omega_r0 * np.exp(-4.0 * N_arr)

        E2 = (OmN + OrN + U) / (1.0 - u * u / 6.0)
        E = np.sqrt(E2)
        Omega_m = OmN / E2
        Omega_r = OrN / E2

        kinetic = E2 * u * u / 6.0
        Omega_phi = kinetic / E2 + U / E2
        w_phi = (kinetic - U) / (kinetic + U)
        t_Gyr = tau * self.cosmology.hubble_time_Gyr
        z = np.exp(-N_arr) - 1.0
        a = np.exp(N_arr)

        return BackgroundState(
            N=N_arr,
            z=z,
            a=a,
            phi=phi,
            u=u,
            tau=tau,
            t_Gyr=t_Gyr,
            E2=E2,
            E=E,
            Omega_m=Omega_m,
            Omega_r=Omega_r,
            Omega_phi=Omega_phi,
            w_phi=w_phi,
            U=U,
            Up=Up,
        )

    def _omega_de_today(self, amplitude: float) -> float:
        sol = self._integrate(amplitude)
        return float(self.evaluate(sol, amplitude, np.array([0.0])).Omega_phi[0])

    def shoot_amplitude(self, target: float | None = None) -> tuple[float, solve_ivp]:
        if target is None:
            target = self.cosmology.Omega_DE0_target

        def residual(amplitude: float) -> float:
            return self._omega_de_today(amplitude) - target

        lo, hi = self.amplitude_bracket
        if lo <= 0.0 or hi <= lo:
            raise ValueError("Некорректный интервал для поиска амплитуды.")

        f_lo, f_hi = residual(lo), residual(hi)
        if f_lo * f_hi > 0.0:

            grid = np.geomspace(lo, hi, 60)
            vals = [residual(a) for a in grid]
            for a0, a1, v0, v1 in zip(grid[:-1], grid[1:], vals[:-1], vals[1:]):
                if v0 == 0.0:
                    return float(a0), self._integrate(float(a0))
                if v0 * v1 < 0.0:
                    lo, hi = float(a0), float(a1)
                    break
            else:
                raise RuntimeError(
                    f"Не удалось локализовать V0 для {self.label}: "
                    f"Omega_DE лежит вне диапазона вокруг target={target:.6f}."
                )

        amplitude = brentq(
            residual,
            lo,
            hi,
            xtol=1.0e-12,
            rtol=1.0e-12,
            maxiter=200,
        )
        amplitude = float(amplitude)
        return amplitude, self._integrate(amplitude)

    def solve(self, target: float | None = None) -> ModelRun:
        amplitude, solution = self.shoot_amplitude(target=target)
        return ModelRun(model=self, amplitude=amplitude, solution=solution)

    def continuation(self, amplitude: float, N_final: float) -> ModelRun:
        if N_final <= 0.0:
            raise ValueError("N_final должно быть положительным.")
        sol = solve_ivp(
            fun=lambda N, y: self._rhs(N, y, amplitude),
            t_span=(self.N_initial, N_final),
            y0=np.array([self.phi_initial, self.u_initial, 0.0], dtype=float),
            method="DOP853",
            rtol=self.rtol,
            atol=self.atol,
            dense_output=True,
        )
        if not sol.success:
            raise RuntimeError(f"Продолжение решения не удалось: {sol.message}")
        return ModelRun(model=self, amplitude=amplitude, solution=sol)
