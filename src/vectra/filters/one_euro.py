"""Low-latency One-Euro filtering for 3D joint streams."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


class OneEuroFilter:
    """Adaptive low-pass filter; raises cutoff with movement speed."""
    def __init__(self, min_cutoff: float = 1.2, beta: float = 0.04, derivative_cutoff: float = 1.0) -> None:
        if min_cutoff <= 0 or derivative_cutoff <= 0 or beta < 0:
            raise ValueError("Cutoffs must be positive and beta cannot be negative.")
        self.min_cutoff, self.beta, self.derivative_cutoff = min_cutoff, beta, derivative_cutoff
        self._value: np.ndarray | None = None
        self._derivative: np.ndarray | None = None
        self._time: float | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self) -> None:
        self._value = self._derivative = None
        self._time = None

    def __call__(self, value, timestamp: float) -> np.ndarray:
        sample = np.asarray(value, dtype=float)
        if not np.all(np.isfinite(sample)):
            raise ValueError("Filter input must contain only finite values.")
        if self._time is None or timestamp <= self._time:
            self._value, self._derivative, self._time = sample.copy(), np.zeros_like(sample), timestamp
            return sample.copy()
        dt = max(timestamp - self._time, 1e-6)
        derivative = (sample - self._value) / dt
        da = self._alpha(self.derivative_cutoff, dt)
        self._derivative += da * (derivative - self._derivative)
        cutoff = self.min_cutoff + self.beta * np.linalg.norm(self._derivative)
        a = self._alpha(cutoff, dt)
        self._value += a * (sample - self._value)
        self._time = timestamp
        return self._value.copy()


@dataclass
class FilteredSkeleton:
    """Independent One-Euro filters per named joint."""
    min_cutoff: float = 1.2
    beta: float = 0.04

    def __post_init__(self) -> None:
        self._filters: dict[str, OneEuroFilter] = {}

    def update(self, joints: dict[str, list[float] | np.ndarray], timestamp: float) -> dict[str, list[float]]:
        output = {}
        for name, position in joints.items():
            filt = self._filters.setdefault(name, OneEuroFilter(self.min_cutoff, self.beta))
            output[name] = filt(position, timestamp).tolist()
        return output

    def set_parameters(
        self, *, min_cutoff: float | None = None, beta: float | None = None
    ) -> None:
        """Update live filter parameters for existing and future joint filters."""
        next_cutoff = self.min_cutoff if min_cutoff is None else float(min_cutoff)
        next_beta = self.beta if beta is None else float(beta)
        if next_cutoff <= 0 or next_beta < 0:
            raise ValueError("Minimum cutoff must be positive and beta cannot be negative.")
        self.min_cutoff = next_cutoff
        self.beta = next_beta
        for filt in self._filters.values():
            filt.min_cutoff = next_cutoff
            filt.beta = next_beta

    def reset(self) -> None:
        for filt in self._filters.values():
            filt.reset()
