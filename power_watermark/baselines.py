"""Fixed-point LSB and one-level additive Haar DWT baselines."""

import numpy as np


LSB_SCALE = 2**16
DWT_STRENGTH = 0.01


def _quantize(samples: np.ndarray) -> np.ndarray:
    scaled = np.rint(samples * LSB_SCALE)
    if np.abs(scaled).max() >= 2**53 - 1:
        raise ValueError("Series values exceed the exact fixed-point range of the LSB baseline.")
    return scaled.astype(np.int64)


def embed_baseline(method: str, samples: np.ndarray, bits: np.ndarray) -> np.ndarray:
    size = bits.shape[1]
    if method == "lsb":
        if size > samples.shape[1]:
            raise ValueError("LSB requires one sample value per bit.")
        quantized = _quantize(samples)
        quantized[:, :size] = (quantized[:, :size] & ~1) | bits
        return quantized / LSB_SCALE
    if method == "dwt":
        if 2 * size > samples.shape[1]:
            raise ValueError("Haar DWT requires one complete pair of sample values per bit.")
        result = samples.copy()
        # A Haar detail coefficient is (even - odd) / sqrt(2).
        delta = DWT_STRENGTH * (2.0 * bits - 1.0) / np.sqrt(2.0)
        result[:, : 2 * size : 2] += delta
        result[:, 1 : 2 * size : 2] -= delta
        return result
    raise ValueError(f"Unknown baseline: {method}")


def extract_baseline(
    method: str, samples: np.ndarray, original: np.ndarray, size: int
) -> np.ndarray:
    if method == "lsb":
        return (_quantize(samples[:, :size]) & 1).astype(np.uint8)
    if method == "dwt":
        difference = samples - original
        detail = difference[:, : 2 * size : 2] - difference[:, 1 : 2 * size : 2]
        return (detail > 0).astype(np.uint8)
    raise ValueError(f"Unknown baseline: {method}")
