"""Adapt pen trajectories to an individual at inference time. No writer table or saved parameters."""

import re
import numpy as np


def slant(deltas):
    """Estimate inclination from actual downward motion, excluding pen lifts."""
    if len(deltas) < 48:
        return None
    x, y = deltas.T
    keep = (y > np.percentile(y, 74)) & (y > 1e-5)
    if keep.sum() < 12:
        return None
    return float(np.median(-x[keep] / y[keep]))


def features(seq):
    """Downstroke slope, horizontal excursion, curvature, pen lifts and advance per unit length."""
    d = seq[1:, :2].astype(float)
    continuous = seq[:-1, 2] < 0.5
    lens = np.linalg.norm(d, axis=1)
    keep = continuous & (lens > 1e-5)
    if keep.sum() < 48:
        return None
    a = slant(d[keep])
    if a is None:
        return None
    a = np.clip(a, -0.85, 1.15)
    de = d.copy()
    de[:, 0] += a * de[:, 1]
    unit = de / np.maximum(np.linalg.norm(de, axis=1, keepdims=True), 1e-6)
    pair = keep[:-1] & keep[1:]
    if pair.sum() < 20:
        return None
    arc = np.linalg.norm(unit[:-1] - unit[1:], axis=1)[pair]
    length = max(1e-5, lens[keep].sum())
    x, y = np.abs(de[keep]).sum(0)
    return np.array(
        [
            a,
            np.log((x + 0.01) / (y + 0.01)),
            np.mean(np.minimum(arc, 1.3)),
            (~continuous).sum() / length,
            d[:, 0].sum() / length,
        ]
    )


def letters(s):
    return "".join(re.findall("[а-яёa-z]+", s.lower()))


def pairs(text):
    return set(zip(text, text[1:]))


def directions(q):
    """Circular histogram of ink directions. A pen lift contributes no mass."""
    d = q[1:, :2][q[:-1, 2] < 0.5].astype(float)
    if len(d) < 48:
        return None
    step = np.linalg.norm(d, axis=1)
    weights = np.minimum(step, np.median(step) * 2.5)
    if weights.sum() < 1e-6:
        return None
    bins = 16
    angle = np.arctan2(d[:, 1], d[:, 0]) * (bins / (2 * np.pi))
    left = np.floor(angle).astype(int)
    fract = angle - left
    counts = np.bincount(left % bins, weights * (1 - fract), minlength=bins)
    counts += np.bincount((left + 1) % bins, weights * fract, minlength=bins)
    return counts / counts.sum()


class Profile:
    """Small request-local style summary, also usable on CPU-only installations."""

    def __init__(self, refs):
        self.words = [letters(text) for _, text in refs]
        feats = [features(q) for q, _ in refs]
        valid = [f for f in feats if f is not None]
        self.target = np.median(valid, axis=0) if valid else None
        self.n = len(valid)
        self.weights = np.array(
            [
                max(0.1, min(1, len(w) / 18)) / (1 + self.distance(f))
                for f, w in zip(feats, self.words)
            ]
        )
        self.weights /= self.weights.sum()
        hist = [
            (h, w)
            for (q, _), w in zip(refs, self.weights)
            if (h := directions(q)) is not None
        ]
        self.orientation = (
            np.average([h for h, _ in hist], axis=0, weights=[w for _, w in hist])
            if hist
            else None
        )

    def direction_distance(self, q):
        h = directions(q)
        if self.orientation is None or h is None:
            return 0.0
        return float(np.linalg.norm(np.sqrt(self.orientation) - np.sqrt(h)))

    def distance(self, f):
        if self.target is None or f is None:
            return 0.0
        return float(
            np.minimum(
                3, np.abs(f - self.target) / [0.19, 0.18, 0.12, 0.34, 0.12]
            ).mean()
        )

    def anchor(self, text):
        word = letters(text)
        uni = set(word)
        bi = pairs(word)

        def score(i):
            w = self.words[i]
            return (
                len(uni.intersection(w)) / max(len(uni), 1)
                + 2 * len(bi & pairs(w)) / max(len(bi), 1)
                + 0.5 * self.weights[i] / self.weights.max()
            )

        return max(range(len(self.words)), key=score)

    def transfer(self, q, f, motion=True):
        if self.target is None or f is None:
            return q
        # A soft fit keeps short words from inheriting the statistics of a full sentence.
        trust = min(1.0, len(q) / 310) * (0.8 if self.n < 2 else 1.0)
        width = np.exp(
            trust
            * np.clip(
                0.55 * (self.target[1] - f[1]) + 0.48 * (self.target[4] - f[4]),
                -0.13,
                0.13,
            )
        )
        tilt = trust * np.clip(0.86 * (self.target[0] - f[0]), -0.26, 0.26)
        if motion:
            width = np.exp(
                trust
                * np.clip(
                    0.9 * (self.target[1] - f[1]) + 0.55 * (self.target[4] - f[4]),
                    -0.21,
                    0.21,
                )
            )
            tilt = trust * np.clip(self.target[0] - f[0], -0.39, 0.39)
        out = q.copy()
        out[:, 0] = width * q[:, 0] + ((width - 1) * f[0] - tilt) * q[:, 1]
        # Smooth/sharpen inside continuous strokes only. The endpoints stay fixed.
        xy = out[:, :2].cumsum(axis=0)
        live = (out[:-2, 2] < 0.5) & (out[1:-1, 2] < 0.5)
        strength = trust * np.clip(0.85 * (f[2] - self.target[2]), -0.1, 0.13)
        xy[1:-1] += strength * np.diff(xy, n=2, axis=0) * live[:, None]
        out[1:, :2] = np.diff(xy, axis=0)
        return out

    def choose(self, model, ref, out, text, rule="auto"):
        """Keep all raw candidates. Compare corrected variants after OCR and re-embedding."""
        from scrawler.site_model import _edit_rate

        if rule == "auto":
            rule = "directions" if self.n >= 2 else "motion"
        motion = rule != "base"
        candidates = out["lines"]
        fs = [features(q) for q in candidates]
        adjusted = [self.transfer(q, f, motion) for q, f in zip(candidates, fs)]
        from .joins import propose

        linked = [
            s
            for q in adjusted
            if (s := propose(q, self.target, text, out["durations"])) is not None
        ]
        adjusted.extend(linked)
        ids = [model.stoi[c] for c in text]
        errors = list(out["cer"]) + [_edit_rate(ids, h) for h in model._read(adjusted)]
        n = len(candidates)
        best_error = min(errors)

        from .legibility import defects, retime
        from write_pages import in_x_heights

        pool = candidates + adjusted
        finalists = [i for i, err in enumerate(errors) if err <= best_error + 0.0001]
        readings = model._read([retime(pool[i]) for i in finalists])

        def score(i, reading):
            q = pool[i]
            f = fs[i] if i < n else features(q)
            cos = (
                float(out["cos"][i])
                if i < n
                else float(model._embed(q) @ ref["embedding"])
            )
            fit = cos - (0.19 if motion else 0.055) * self.distance(f)
            if rule == "directions":
                fit -= 0.48 * self.direction_distance(q)
            noise = defects(*in_x_heights(q), text)
            misread = _edit_rate(ids, reading) * len(ids)
            return fit - 0.21 * noise - 0.11 * misread - 0.035 * (i >= 2 * n)

        k, _ = max(zip(finalists, readings), key=lambda pair: score(*pair))
        return (candidates + adjusted)[k], float(errors[k]), k < n, k >= 2 * n
