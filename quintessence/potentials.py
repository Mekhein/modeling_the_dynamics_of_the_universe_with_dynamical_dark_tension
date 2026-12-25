from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar

import numpy as np


class Potential(ABC):

    name: ClassVar[str]
    parameter_name: ClassVar[str]
    parameter_label: ClassVar[str]

    @property
    @abstractmethod
    def parameter(self) -> float:
        pass

    @abstractmethod
    def value(self, phi: float | np.ndarray) -> float | np.ndarray:
        pass

    @abstractmethod
    def derivative(self, phi: float | np.ndarray) -> float | np.ndarray:
        pass

    def second_derivative(self, phi: float | np.ndarray) -> float | np.ndarray:
        raise NotImplementedError

    def __call__(self, phi: float | np.ndarray) -> float | np.ndarray:
        return self.value(phi)


@dataclass(frozen=True)
class ExponentialPotential(Potential):

    lam: float
    name: ClassVar[str] = "exponential"
    parameter_name: ClassVar[str] = "lambda"
    parameter_label: ClassVar[str] = r"\lambda"

    def __post_init__(self) -> None:
        if self.lam < 0:
            raise ValueError("Параметр lambda должен быть неотрицательным.")

    @property
    def parameter(self) -> float:
        return self.lam

    def value(self, phi: float | np.ndarray) -> float | np.ndarray:
        return np.exp(-self.lam * phi)

    def derivative(self, phi: float | np.ndarray) -> float | np.ndarray:
        return -self.lam * np.exp(-self.lam * phi)

    def second_derivative(self, phi: float | np.ndarray) -> float | np.ndarray:
        return self.lam**2 * np.exp(-self.lam * phi)

    def __str__(self) -> str:
        return f"exp({-self.lam:.3g} phi)"


@dataclass(frozen=True)
class InversePowerLawPotential(Potential):

    alpha: float
    name: ClassVar[str] = "inverse_power_law"
    parameter_name: ClassVar[str] = "alpha"
    parameter_label: ClassVar[str] = r"\alpha"

    def __post_init__(self) -> None:
        if self.alpha <= 0:
            raise ValueError("Параметр alpha должен быть положительным.")

    @property
    def parameter(self) -> float:
        return self.alpha

    @staticmethod
    def _check_domain(phi: float | np.ndarray) -> None:
        if np.any(np.asarray(phi) <= 0.0):
            raise ValueError("Для потенциала V ~ phi^(-alpha) требуется phi > 0.")

    def value(self, phi: float | np.ndarray) -> float | np.ndarray:
        self._check_domain(phi)
        return np.power(phi, -self.alpha)

    def derivative(self, phi: float | np.ndarray) -> float | np.ndarray:
        self._check_domain(phi)
        return -self.alpha * np.power(phi, -self.alpha - 1.0)

    def second_derivative(self, phi: float | np.ndarray) -> float | np.ndarray:
        self._check_domain(phi)
        return self.alpha * (self.alpha + 1.0) * np.power(phi, -self.alpha - 2.0)

    def __str__(self) -> str:
        return f"phi^(-{self.alpha:.3g})"
