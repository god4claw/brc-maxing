"""Distribution diagnostics for paired handwriting prompts, using fixed features."""

from itertools import combinations

import numpy as np


def energy(real, samples):
    """Return per-prompt fair Energy Score, reference error and repeat spread.

    real has shape [words, features], samples [words, seeds, features].
    Use independent draws for each prompt. Omit self-pairs to avoid rewarding
    large ensembles just for having more seeds.
    """
    real, samples = (np.asarray(x, dtype=np.float64) for x in (real, samples))
    if (
        real.ndim != 2
        or samples.ndim != 3
        or samples.shape[::2] != real.shape
        or not all(real.shape)
        or samples.shape[1] < 2
        or not np.isfinite(real).all()
        or not np.isfinite(samples).all()
    ):
        raise ValueError(
            "Expected finite matching features and at least two draws per word"
        )
    error = np.linalg.norm(samples - real[:, None, :], axis=-1).mean(1)
    spread = np.mean(
        [
            np.linalg.norm(samples[:, i] - samples[:, j], axis=-1)
            for i, j in combinations(range(samples.shape[1]), 2)
        ],
        axis=0,
    )
    return error - spread / 2, error, spread


def pooled_distance(real, samples, real_counts, sample_counts):
    """L2 between pooled feature means. Supply feature sums and their patch counts."""

    def pooled(features, counts):
        features, counts = (np.asarray(x, dtype=np.float64) for x in (features, counts))
        if (
            features.ndim < 2
            or features.shape[:-1] != counts.shape
            or features.size == 0
            or np.any(counts <= 0)
            or not np.isfinite(features).all()
            or not np.isfinite(counts).all()
        ):
            raise ValueError("Invalid features or patch counts")
        return features.reshape(-1, features.shape[-1]).sum(0) / counts.sum()

    a, b = pooled(real, real_counts), pooled(samples, sample_counts)
    if a.shape != b.shape:
        raise ValueError("Incompatible feature dimensions")
    return float(np.linalg.norm(a - b))
