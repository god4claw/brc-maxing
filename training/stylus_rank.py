"""Research-only four-draw selection. A fitted profile contains no ordered pen paths."""

from dataclasses import dataclass
import string
import numpy as np
from training.condition_study import signature


def letters(word):
    if not word or any(c not in string.ascii_lowercase for c in word):
        raise ValueError("This estimator expects lowercase English")
    return [1.0, len(word) - 1, *(word.count(c) for c in string.ascii_lowercase)]


def lifts(q):
    # The final pen-up marks the end of the sequence, not a break in the word.
    return int(np.count_nonzero(q[:-1, 2] > 0.5))


def design(rows):
    x = np.array([letters(w) for w, q in rows], dtype=float)
    y = np.array([lifts(q) for w, q in rows], dtype=float)
    return x, y


def ridge(x, y, alpha):
    return np.linalg.solve(x.T @ x + np.eye(x.shape[1]) * alpha, x.T @ y)


def population(development):
    x, y = map(np.concatenate, zip(*development))
    return ridge(x, y, 10.0)


def residual(x):
    # Shared writer rate per transition, plus strongly regularized letter offsets.
    return x * np.r_[1.0, 1.0, np.full(26, 0.7)]


def tune(development):
    """Leave a writer out of the global prior and each scored word out of local fit."""
    grid = [1.0, 4.0, 16.0, 64.0, 256.0]
    errors = []
    for i, (x, y) in enumerate(development):
        prior = population(development[:i] + development[i + 1 :])
        u = residual(x)
        delta = y - x @ prior
        loss = []
        for alpha in grid:
            a = np.linalg.solve(u.T @ u + np.eye(u.shape[1]) * alpha, u.T)
            leverage = np.sum(u * a.T, axis=1)
            loo = (delta - u @ (a @ delta)) / (1 - leverage)
            loss.append(float(np.mean(abs(loo))))
        errors.append(loss)
    avg = np.mean(errors, 0)
    return dict(
        alpha=grid[int(avg.argmin())],
        loo=dict(zip(map(str, grid), avg.tolist())),
        prior=population(development).tolist(),
    )


@dataclass
class MotionProfile:
    prior: np.ndarray
    offsets: np.ndarray
    distribution: np.ndarray

    @classmethod
    def fit(cls, rows, state):
        x, y = design(rows)
        prior = np.asarray(state["prior"])
        offsets = ridge(residual(x), y - x @ prior, state["alpha"])
        hist = np.mean([signature(q) for w, q in rows], axis=0)
        return cls(prior, offsets, np.sqrt(hist))

    def predict(self, word):
        x = np.array(letters(word))
        p = x @ self.prior
        return float(max(0, p)), float(max(0, p + residual(x) @ self.offsets))

    def distance(self, q):
        return float(
            np.linalg.norm(np.sqrt(signature(q)) - self.distribution) / np.sqrt(2)
        )


def choose(item, rate, weight, margin):
    base = item["base"]
    target = item[rate]

    def cost(j):
        return (
            abs(item["lifts"][j] - target)
            + weight * item["motion"][j]
            + margin * (j != base)
        )

    # A stable tie never replaces the incumbent. Both recognizer probes are binding.
    eligible = [
        j
        for j in range(len(item["cer"]))
        if all(item[m][j] <= item[m][base] for m in ["cer", "retime"])
    ]
    return min(eligible, key=lambda j: (cost(j), j != base, -item["cos"][j % 4], j))


def describe(profile, word, pool):
    prior, personal = profile.predict(word)
    lines = pool["lines"]
    # Unchanged pen lifts and slopes need only one measurement per distinct path.
    return dict(
        base=int(pool["base"]),
        prior=prior,
        personal=personal,
        lifts=[lifts(q) for q in lines],
        motion=[profile.distance(q) for q in lines],
        **{k: pool[k].tolist() for k in ["cer", "retime", "cos"]},
    )


def sample(writer, word, profile, width, slant, state):
    """Opt-in G20 sampling from a loaded G19 tablet writer; use with joins disabled."""
    from training.stylus_candidates import pool

    batch = pool(writer, word, width, slant)
    item = describe(profile, word, batch)
    j = choose(item, "personal", state["weight"], state["margin"])
    return batch["lines"][j], item["cer"][j], j
