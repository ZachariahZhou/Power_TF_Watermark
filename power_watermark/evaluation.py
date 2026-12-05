"""Distortion, watermark recovery, and robustness measurements (paper section IV)."""

import numpy as np


def _cosine(first: np.ndarray, second: np.ndarray) -> float:
    norm = np.linalg.norm(first) * np.linalg.norm(second)
    if not norm:
        return float(np.array_equal(first, second))
    return float(np.clip(np.dot(first, second) / norm, -1, 1))


def distortion(original: np.ndarray, watermarked: np.ndarray) -> dict[str, float]:
    """Compare aligned profiles using the same sample units and histogram edges."""
    if original.shape != watermarked.shape:
        raise ValueError(
            "The original and watermarked CSV files must contain aligned rows of equal length."
        )
    first = original.ravel()
    second = watermarked.ravel()
    edges = np.histogram_bin_edges(np.concatenate((first, second)), bins=100)
    p = np.histogram(first, bins=edges)[0] + 1e-7
    q = np.histogram(second, bins=edges)[0] + 1e-7
    p /= p.sum()
    q /= q.sum()
    # The experiment code compares scalar value distributions with the Fréchet formula.
    frechet = (first.mean() - second.mean()) ** 2 + (first.std(ddof=1) - second.std(ddof=1)) ** 2
    return {
        "rmse": float(np.sqrt(np.mean(np.square(first - second)))),
        "cosine_similarity": _cosine(first, second),
        "spectral_similarity": _cosine(np.abs(np.fft.fft(first)), np.abs(np.fft.fft(second))),
        "kl_divergence": float(np.sum(p * np.log(p / q))),
        "frechet_value_distance": float(frechet),
    }


def spectral_error(original: np.ndarray, watermarked: np.ndarray) -> np.ndarray:
    """Mean absolute coefficient error for each frequency bin across profiles."""
    spectra = np.fft.rfft(watermarked - original, axis=1, norm="ortho")
    return np.abs(spectra).mean(axis=0)


def recovery(extracted: np.ndarray, expected: np.ndarray, threshold: float) -> dict[str, float]:
    if extracted.shape != expected.shape:
        raise ValueError("Extracted and expected payload matrices must have the same shape.")
    per_profile = (extracted == expected).mean(axis=1)
    return {
        "bit_accuracy": float(per_profile.mean()),
        "detection_rate": float((per_profile > threshold).mean()),
    }


def perturb(
    series: np.ndarray,
    fraction: float,
    rng: np.random.Generator,
    std: float | None = None,
) -> np.ndarray:
    """Select a fraction of time-domain points for zero masking or Gaussian noise."""
    result = series.copy()
    count = int(result.size * fraction)
    locations = rng.choice(result.size, count, replace=False)
    flat = result.reshape(-1)
    if std is None:
        flat[locations] = 0.0
    else:
        flat[locations] += rng.normal(0.0, std, count)
    return result


def ats_accuracy(transformed_sets: list[np.ndarray], seed: int) -> dict[str, float | int]:
    """Fit the artificial-training-sets linear SVM on disjoint source profiles."""
    try:
        from sklearn.svm import SVC
    except ImportError as exc:
        raise ValueError("Install the ATS extra with pip install .[ats].") from exc

    original, single, double, triple = transformed_sets
    count = len(original)
    indices = np.random.default_rng(seed).permutation(count)
    train, test = indices[: count // 2], indices[count // 2 :]
    train_features = np.concatenate((original[train], single[train], double[train], triple[train]))
    train_labels = np.repeat([0, 1], 2 * len(train))
    test_features = np.concatenate((single[test], double[test]))
    test_labels = np.repeat([0, 1], len(test))
    classifier = SVC(kernel="linear").fit(train_features, train_labels)
    return {
        "ats_accuracy": float(classifier.score(test_features, test_labels)),
        "train_profiles": len(train),
        "test_profiles": len(test),
    }
