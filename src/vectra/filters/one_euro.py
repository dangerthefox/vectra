"""Low-latency One-Euro filtering for 3D joint streams."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


class OneEuroFilter:
    """Adaptive low-pass filter; raises cutoff with movement speed.

    The speed estimate is taken from the previous raw sample, as in Casiez et al.
    (2012). Differentiating the smoothed value instead would add lag to the speed
    estimate and slow the cutoff response during fast motion.

    Samples whose timestamp does not advance (duplicate or out-of-order network
    packets) are ignored: the current estimate is returned and state is kept.
    Resetting on those would produce a visible jump on every reordered packet.
    """
    def __init__(self, min_cutoff: float = 1.2, beta: float = 0.04, derivative_cutoff: float = 1.0) -> None:
        if min_cutoff <= 0 or derivative_cutoff <= 0 or beta < 0:
            raise ValueError("Cutoffs must be positive and beta cannot be negative.")
        self.min_cutoff, self.beta, self.derivative_cutoff = min_cutoff, beta, derivative_cutoff
        self._value: np.ndarray | None = None
        self._raw: np.ndarray | None = None
        self._derivative: np.ndarray | None = None
        self._time: float | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self) -> None:
        self._value = self._raw = self._derivative = None
        self._time = None

    def __call__(self, value, timestamp: float) -> np.ndarray:
        sample = np.asarray(value, dtype=float)
        if not np.all(np.isfinite(sample)):
            raise ValueError("Filter input must contain only finite values.")
        if self._time is None:
            self._value = sample.copy()
            self._raw = sample.copy()
            self._derivative = np.zeros_like(sample)
            self._time = timestamp
            return sample.copy()
        if timestamp <= self._time:
            return self._value.copy()
        dt = timestamp - self._time
        derivative = (sample - self._raw) / dt
        da = self._alpha(self.derivative_cutoff, dt)
        self._derivative = self._derivative + da * (derivative - self._derivative)
        cutoff = self.min_cutoff + self.beta * np.linalg.norm(self._derivative)
        a = self._alpha(cutoff, dt)
        self._value = self._value + a * (sample - self._value)
        self._raw = sample.copy()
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

    def reset(self) -> None:
        for filt in self._filters.values():
            filt.reset()
