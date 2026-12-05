"""Reversible time- and frequency-domain model inputs (paper section III.A)."""

from dataclasses import dataclass
from math import ceil, isqrt

import numpy as np


@dataclass
class SeriesTransform:
    length: int
    domain: str
    minimum: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, series: np.ndarray, domain: str) -> "SeriesTransform":
        features = cls._features(series, domain)
        axis = None if domain == "time" else 0
        minimum = features.min(axis=axis)
        span = features.max(axis=axis) - minimum
        return cls(series.shape[1], domain, np.asarray(minimum), np.where(span > 0, span, 1.0))

    @staticmethod
    def _features(series: np.ndarray, domain: str) -> np.ndarray:
        if domain == "time":
            return series
        if domain != "frequency":
            raise ValueError(f"Unknown model domain: {domain}")
        spectrum = np.fft.rfft(series, axis=1, norm="ortho")
        return np.concatenate((spectrum.real, spectrum.imag), axis=1)

    @property
    def bins(self) -> int:
        return self.length // 2 + 1

    @property
    def feature_count(self) -> int:
        return 2 * self.bins if self.domain == "frequency" else self.length

    @property
    def grid(self) -> tuple[int, int]:
        if self.domain == "time" and self.length == 1440:
            return 36, 40
        width = max(2, isqrt(self.feature_count - 1) + 1)
        return max(2, ceil(self.feature_count / width)), width

    def valid_mask(self) -> np.ndarray:
        """Identify coordinates that can survive the inverse transform."""
        height, width = self.grid
        mask = np.zeros(height * width, dtype=np.float32)
        mask[: self.feature_count] = 1
        if self.domain == "frequency":
            mask[self.bins] = 0  # DC is real.
            if self.length % 2 == 0:
                mask[2 * self.bins - 1] = 0  # Nyquist is real for even lengths.
        return mask.reshape(1, 1, height, width)

    def transform(self, series: np.ndarray) -> np.ndarray:
        if series.ndim != 2 or series.shape[1] != self.length:
            raise ValueError(f"Expected one row per series with {self.length} values per row.")
        features = (self._features(series, self.domain) - self.minimum) / self.scale
        height, width = self.grid
        features = np.pad(features, ((0, 0), (0, height * width - self.feature_count)))
        return features.reshape(-1, 1, height, width)

    def inverse(self, grids: np.ndarray) -> np.ndarray:
        features = grids.reshape(len(grids), -1)[:, : self.feature_count]
        features = features.astype(np.float64) * self.scale + self.minimum
        if self.domain == "time":
            return features
        real, imaginary = np.split(features, 2, axis=1)
        return np.fft.irfft(real + 1j * imaginary, n=self.length, axis=1, norm="ortho")
