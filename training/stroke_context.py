"""Fit movement at letter boundaries from aligned, normalized training strokes."""

from collections import Counter

import numpy as np
import torch

from app.motion import endpoint, features


def observations(word, letters, connected):
    """letters is a sequence of lists of arrays, in units of lowercase height."""
    if len(letters) != len(word) or len(connected) != len(word) - 1 or not word:
        raise ValueError("Проверьте границы букв.")
    for i in range(len(word) + 1):
        left = endpoint(letters[i - 1][-1], False) if i else np.zeros(3)
        right = endpoint(letters[i][0], True) if i < len(word) else np.zeros(3)
        both = 0 < i < len(word)
        yield word, i, np.r_[left, right, float(both and connected[i - 1])]


def fit(rows, penalty=3.0, design=features):
    x = [design(w, i) for w, i, v in rows]
    counts = Counter(k for item in x for k in item)
    keys = sorted(k for k in counts if counts[k] >= 2 or k == "*")
    index = {k: i for i, k in enumerate(keys)}
    a = np.zeros((len(x), len(keys)), dtype=float)
    for r, values in enumerate(x):
        for k, v in values.items():
            if k in index:
                a[r, index[k]] = v
    y = np.stack([v for w, i, v in rows])
    if not np.isfinite(y).all() or penalty <= 0:
        raise ValueError("Проверьте выборку и регуляризацию.")
    y[:, [0, 3]] = y[:, [0, 3]].clip(-1.6, 0.6)
    gram = a.T @ a
    gram.flat[:: len(keys) + 1] += penalty
    weights = np.linalg.solve(gram, a.T @ y)
    return dict(keys=keys, weights=torch.tensor(weights, dtype=torch.float32))


def fit_continuity(samples):
    """Learn visible breaks and reliable single-stroke words from training data."""
    from app.ink_reader import components, parts

    counts = Counter()
    lifts = set()
    rows = []
    labels = []
    for word, paths, diameter in samples:
        if not word.isalpha() or not paths or diameter <= 0:
            raise ValueError("Проверьте образцы связности.")
        counts[word] += 1
        if len(paths) > 1:
            lifts.add(word)
        rows.append(Counter(parts(word)))
        labels.append(components(paths, diameter) - 1)
    if not rows:
        raise ValueError("Нужны образцы слов.")
    keys = sorted(set().union(*rows))
    x = np.array([[row[k] for k in keys] for row in rows], dtype=float)
    a = np.linalg.solve(x.T @ x + 4 * np.eye(len(keys)), x.T @ labels)
    single = sorted(
        w for w, n in counts.items() if 3 <= n and w not in lifts and len(w) <= 11
    )
    return dict(costs=dict(zip(keys, map(float, a))), single=single)


def fit_variation(examples):
    """Fit local bending remaining after aligning repeated handwritten glyphs.

    examples yields (word, sequence of letters), each letter is a list of pen
    traces. Only match the same position in the same spelling and case.
    """
    from collections import defaultdict
    from itertools import combinations
    from app.hand_variation import basis

    groups = defaultdict(list)
    for word, letters in examples:
        for i, paths in enumerate(letters):
            if not paths or i >= len(word):
                continue
            p = np.vstack(paths)
            half = np.ptp(p, axis=0).max() * 0.5
            if len(p) < 10 or half < 1.0e-6:
                continue
            # The input letter curves are sampled at uniform arc length.
            q = (p - (p.min(0) + p.max(0)) * 0.5) / half
            q = np.stack(
                [
                    np.interp(np.linspace(0, len(q) - 1, 32), np.arange(len(q)), a)
                    for a in q.T
                ],
                1,
            )
            groups[word, i, len(paths)].append(q)
    effects = defaultdict(list)
    for (word, i, _), views in groups.items():
        for u, v in combinations(views, 2):
            # Reject unrelated shapes, e.g. a shifted cut or a different loop.
            if np.mean((u - v) ** 2) > 0.15:
                continue
            mid = (u + v) / 2
            affine = np.column_stack((mid, np.ones(len(mid))))
            residual = v - u - affine @ np.linalg.lstsq(affine, v - u, rcond=None)[0]
            m = basis(mid)
            coef = (
                np.linalg.solve(m.T @ m + 1.25 * np.eye(m.shape[1]), m.T @ residual) / 2
            )
            norm = np.linalg.norm(coef)
            if norm < 0.008:
                continue
            coef *= min(1.0, 0.12 / norm)
            for key in (word[i], "*"):
                effects[key].extend((coef, -coef))
    return {
        k: torch.tensor(np.array(items[:4096]), dtype=torch.float32)
        for k, items in effects.items()
        if len(items) >= 4
    }


def fit_patterns(records):
    """Learn correlated lifts from aligned repetitions, retaining their frequencies."""
    from collections import defaultdict

    patterns = defaultdict(list)
    for word, joins in records:
        if len(joins) != len(word) - 1 or any(v not in (0, 1) for v in joins):
            raise ValueError("Неверная разметка стыков.")
        if 2 <= len(word) <= 32 and word.isalpha():
            patterns[word].append("".join("1" if v else "0" for v in joins))
    rng = np.random.default_rng(42)
    return {
        w: [runs[i] for i in rng.choice(len(runs), min(64, len(runs)), replace=False)]
        for w, runs in patterns.items()
        if len(runs) >= 3
    }


def fit_writing_rhythm(samples):
    """Fit separate document and within-document effects from repeated words.

    Each record has a document ID, spelling, a sequence of pen paths and a
    constant pen diameter. The ID is only used to group measurements here.
    """
    from collections import defaultdict
    from itertools import combinations
    from app.hand_variation import silhouette

    by_word = defaultdict(list)
    for doc, word, paths, diameter in samples:
        if not word.isalpha() or not 2 <= len(word) <= 32:
            continue
        p = np.vstack(paths)
        size = np.ptp(p, axis=0)
        if (
            not np.isfinite(diameter)
            or diameter <= 0
            or p.ndim != 2
            or p.shape[1] != 2
            or np.min(size) <= 0
            or not np.isfinite(p).all()
        ):
            raise ValueError("Проверьте толщину пера и координаты.")
        v = np.vstack([np.diff(path, axis=0) for path in paths])
        v = v[np.any(v != 0, axis=1)]
        if not len(v):
            raise ValueError("Нужны непрерывные движения пера.")
        angle = np.arctan2(v[:, 0], v[:, 1])
        tilt = np.angle(np.exp(2j * angle).mean()) * 0.5
        x, y = (p - p.mean(0)).T
        slope = (x @ y) / (x @ x)
        # Work in units of pen diameter. PDF zoom must not look like a faster hand.
        f = np.array([*np.log(size / diameter), tilt, slope])
        by_word[word].append((doc, f, silhouette(paths, len(word))))

    docs, residuals, distances = defaultdict(list), [], {}
    for word, records in by_word.items():
        if len(records) < 2:
            continue
        values = np.stack([r[1] for r in records])
        centre = np.median(values, axis=0)
        delta = values - centre
        delta[:, 2] = (delta[:, 2] + np.pi / 2) % np.pi - np.pi / 2
        if len({r[0] for r in records}) > 1:
            for (doc, _, _), v in zip(records, delta):
                docs[doc].append(v)
        groups = defaultdict(list)
        for doc, f, raster in records:
            groups[doc].append((f, raster))
        pairs = []
        for same in groups.values():
            if len(same) < 2:
                continue
            a = np.stack([r[0] for r in same])
            a[:, 2] = (a[:, 2] - centre[2] + np.pi / 2) % np.pi - np.pi / 2
            residuals.extend((a - a.mean(0)) * np.sqrt(len(a) / (len(a) - 1)))
            pairs.extend(1 - float(u @ v) for (_, u), (_, v) in combinations(same, 2))
        if pairs:
            distances[word] = pairs

    if not residuals:
        raise ValueError("Нужны повторения слов внутри работы.")
    # Shrink uncertain estimates for words seen only a few times.
    prior = float(
        np.clip(
            np.median([np.quantile(v, 0.25) for v in distances.values()]), 0.32, 0.48
        )
    )
    floors = {"*": prior}
    for word, pairs in distances.items():
        if len(pairs) >= 3:
            n = min(len(pairs), 16)
            floors[word] = float(
                np.clip(
                    (n * np.quantile(pairs, 0.25) + 8 * prior) / (n + 8), 0.28, 0.51
                )
            )
    # Only part of the observed spread is left to draw. Selecting a different
    # gesture already accounts for some of the length and height variance.
    posture = [
        np.median(v, axis=0) * len(v) / (len(v) + 6)
        for v in docs.values()
        if len(v) >= 5
    ]
    result = {}
    if posture:
        p = np.stack(posture)
        p = (p - np.median(p, axis=0)) * [1, 1, 0.75, 0.75]
        cap = np.array([0.08, 0.08, 0.105, 0.03])
        result["documents"] = torch.tensor(
            np.clip(p, -cap, cap)[:4096], dtype=torch.float32
        )
    within = np.stack(residuals)
    within = within[np.random.default_rng(151).permutation(len(within))[:4096]]
    xy = np.exp(0.72 * within[:, :2] + [-0.021, 0.018])
    shape = np.column_stack((xy, 0.53 * within[:, 2] + 0.03, 0.82 * within[:, 3]))
    shape = np.clip(shape, [0.835, 0.83, -0.18, -0.062], [1.165, 1.17, 0.20, 0.062])
    result["cadence"] = torch.tensor(shape, dtype=torch.float32)
    return result, floors


def fit_proportions(samples):
    """Fit bounded log-size corrections from training references and baseline renders.

    Rows are spelling, real and generated [width, height] arrays in units of
    pen diameter. Give each spelling a capped weight to avoid fitting a course's
    most common noun at the expense of infrequent words.
    """
    from app.motion import size_features

    rows, weights, residuals = [], [], []
    for word, reference, generated in samples:
        if not word.isalpha() or not 3 <= len(word) <= 12:
            continue
        a, b = np.asarray(reference), np.asarray(generated)
        for sizes in (a, b):
            if (
                sizes.ndim != 2
                or sizes.shape[1] != 2
                or not len(sizes)
                or not np.isfinite(sizes).all()
                or sizes.min() <= 0
            ):
                raise ValueError("Проверьте размеры слов.")
        rows.append(size_features(word))
        weights.append(min(3, len(a)) ** 0.5)
        residuals.append(np.median(np.log(a), 0) - np.mean(np.log(b), 0))
    return _fit_size(rows, weights, residuals, penalty=4, limit=0.32, gain=0.85)


def _fit_size(rows, weights, residuals, *, penalty, limit, gain):
    if not rows:
        raise ValueError("Нужны образцы и результаты генератора.")
    counts = Counter(k for item in rows for k in item)
    keys = sorted(k for k, n in counts.items() if n >= 3 or k == "*")
    x = np.array([[r.get(k, 0) for k in keys] for r in rows])
    xt = x.T * np.asarray(weights)
    y = np.clip(residuals, -limit, limit)
    coef = np.linalg.solve(xt @ x + penalty * np.eye(len(keys)), xt @ y)
    return {k: torch.tensor(gain * v, dtype=torch.float32) for k, v in zip(keys, coef)}


def log_descent(paths):
    """Measure the lower extension independent of sampling rate and PDF scale."""
    lines = []
    for path in paths:
        p = np.asarray(path)
        if p.ndim != 2 or p.shape[1] != 2 or not np.isfinite(p).all():
            raise ValueError("Проверьте координаты штрихов.")
        distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        if distance[-1] > 0:
            lines.append((p[:, 1], distance))
    length = sum(s[-1] for _, s in lines)
    if length <= 0:
        raise ValueError("Нет движений пера.")
    y = np.concatenate(
        [
            np.interp(np.linspace(0, s[-1], max(3, round(850 * s[-1] / length))), s, ys)
            for ys, s in lines
        ]
    )
    low, middle, high, bottom = np.percentile(y, [18, 50, 82, 99])
    if bottom <= middle or high <= low:
        raise ValueError("Недостаточная высота строчных букв.")
    return float(np.log((bottom - middle) / (high - low)))


def fit_descenders(samples):
    """Input per spelling is two groups of log_descent measurements."""
    from app.motion import has_descender, size_features

    rows, weights, residuals = [], [], []
    for word, reference, generated in samples:
        if not word.isalpha() or not has_descender(word):
            continue
        if any(
            np.ndim(a) != 1 or not len(a) or not np.isfinite(a).all()
            for a in (reference, generated)
        ):
            raise ValueError("Проверьте длину нижних штрихов.")
        rows.append(size_features(word))
        weights.append(min(3, len(reference)) ** 0.5)
        residuals.append([np.median(reference) - np.mean(generated)])
    return _fit_size(rows, weights, residuals, penalty=8, limit=0.35, gain=1)


def fit_density(samples):
    """Fit the distribution of ink conditioned on neighbours and pen extents."""
    from app.ink_reader import density_features, ink_density

    x, y = [], []
    for w, paths in samples:
        if not w.isalpha() or not 3 <= len(w) <= 11:
            continue
        y.append(ink_density(paths, len(w)))
        x.extend(density_features(w, i) for i in range(len(w)))
    counts = Counter(k for features in x for k in features)
    keys = sorted(k for k, n in counts.items() if n >= 4 or k == "*")
    if not keys or len(keys) > 8192:
        raise ValueError("Проверьте объём выборки для распределения чернил.")
    cols = {k: i for i, k in enumerate(keys)}
    # Sparse binary rows. Accumulate normal equations without a dependency
    # on SciPy or storage proportional to the number of characters.
    gram = np.eye(len(keys)) * 6
    rhs = np.zeros((len(keys), 48))
    for feat, target in zip(x, np.vstack(y)):
        idx = [cols[k] for k in feat if k in cols]
        gram[np.ix_(idx, idx)] += 1
        rhs[idx] += target
    weights = np.linalg.solve(gram, rhs)
    return {k: torch.tensor(w, dtype=torch.float32) for k, w in zip(keys, weights)}


def fit_bridges(samples):
    """Typical forward moves across a boundary, sampled at uniform arc length.

    Nine consecutive points, centred on a *connected* letter boundary,
    measured in units of handwriting height. Ignore reversals and terminals.
    """
    from collections import defaultdict

    rows = defaultdict(list)
    for pair, stroke in samples:
        p = np.asarray(stroke, dtype=float)
        if (
            len(pair) != 2
            or not pair.isalpha()
            or p.shape != (9, 2)
            or not np.isfinite(p).all()
        ):
            raise ValueError("Проверьте границы связки.")
        chord = p[6] - p[2]
        if not (
            0.055 <= chord[0] <= 0.52
            and abs(chord[1]) < 0.51
            and -0.98 <= p[4, 1] <= 0.18
        ):
            continue
        row = np.r_[chord, p[4, 1]]
        rows["*"].append(row)
        rows[pair].append(row)
    if not rows:
        raise ValueError("Нет плавных переходов между буквами.")
    prior = np.median(rows["*"], axis=0)
    return {
        key: torch.tensor(
            (np.median(obs, axis=0) * len(obs) + prior * 6) / (len(obs) + 6),
            dtype=torch.float32,
        )
        for key, obs in rows.items()
        if key == "*" or len(obs) >= 3
    }


def fit_proof_rhythm(pages):
    """Fit grid layout from ordered pages. Never pair rows across page breaks.

    Columns in cells: y, indent, gap, slope, ink height, width,
    longest unbroken horizontal run, count of measured gaps.
    """
    sequences = [np.asarray(page, dtype=float) for page in pages if len(page) >= 2]
    if not sequences or any(
        p.ndim != 2
        or p.shape[1] != 8
        or not np.isfinite(p).all()
        or np.any(np.diff(p[:, 0]) <= 0)
        for p in sequences
    ):
        raise ValueError("Нужны строки в порядке чтения.")
    a = np.vstack([p[:-1] for p in sequences])
    b = np.vstack([p[1:] for p in sequences])
    dy = b[:, 0] - a[:, 0]
    adjacent = (dy > 1.3) & (dy < 3.1)
    if adjacent.sum() < 24:
        raise ValueError("Мало соседних строк.")

    def persistence(j):
        x, y = a[adjacent, j], b[adjacent, j]
        if min(x.std(), y.std()) < 1e-6:
            return 0.0
        return float(np.clip(np.corrcoef(x, y)[0, 1], -0.5, 0.8))

    def stats(x):
        if len(x) < 12:
            raise ValueError("Мало наблюдений для оценки расстояний.")
        q1, median, q3 = np.percentile(x, [25, 50, 75])
        return median, (q3 - q1) / 1.349

    rows = np.vstack(sequences)
    # A proxy for prose, not a transcription. Short runs include many symbols.
    prose = rows[:, 6] > 3.25
    gaps = (rows[:, 7] > 0) & (rows[:, 2] > 0)
    return torch.tensor(
        [
            persistence(1),
            persistence(4),
            persistence(3),
            *stats(dy[adjacent]),
            *stats(rows[prose, 1]),
            *stats(rows[~prose, 1]),
            *stats(rows[prose & gaps, 2]),
            *stats(rows[~prose & gaps, 2]),
        ],
        dtype=torch.float32,
    )
