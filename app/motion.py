"""Choose short pen movements in context, with explicit pen-up boundaries."""

from collections import Counter

import numpy as np
import torch


def features(word, i):
    """Sparse design for the junction before word[i], including the two ends."""
    w = "^^" + word + "$$"
    a, left, right, b = w[i : i + 4]
    return {
        "*": 3.0,
        "l" + left: 1.2,
        "r" + right: 1.2,
        "p" + left + right: 1.0,
        "s" + a + left: 0.51,
        "t" + right + b: 0.51,
        "u" + a + left + right: 0.42,
        "v" + left + right + b: 0.42,
        "a" + a: 0.32,
        "b" + b: 0.32,
        "x": i / max(1, len(word)) - 0.5,
        "n": min(1.0, len(word) / 10),
        "f" + word[:2]: 0.2,
        "e" + word[-2:]: 0.2,
    }


def size_features(word):
    """Whole word proportions depend on the letters and the two ends."""
    row = {"*": 1.5}
    for c, count in Counter(word).items():
        row[c] = min(count, 2) ** 0.5
    for a, b in zip(word, word[1:]):
        row[a + b] = 0.42
    row["^" + word[0]] = row[word[-1] + "$"] = 0.52
    return row


def has_descender(word):
    return 3 <= len(word) <= 12 and any(c in "рдуцзфщ" for c in word)


def _coefficients(values, n):
    if (
        not isinstance(values, dict)
        or not 1 <= len(values) <= 4096
        or "*" not in values
    ):
        raise ValueError("Повреждены пропорции слов.")
    if any(not isinstance(k, str) or not 1 <= len(k) <= 2 for k in values):
        raise ValueError("Проверьте признаки пропорций слов.")
    return {k: _matrix(v, (n,)) for k, v in values.items()}


def _correction(weights, word):
    return sum(weights[k] * v for k, v in size_features(word).items() if k in weights)


def endpoint(path, entering):
    """Position and tangent, measured over about 1/4 of a letter height."""
    p = path if entering else path[::-1]
    d = p[min(3, len(p) - 1)] - p[0]
    d = d / max(float(np.linalg.norm(d)), 0.01)
    if not entering:
        d = -d
    return np.array([p[0, 1], *d])


def _matrix(value, shape):
    if (
        not isinstance(value, torch.Tensor)
        or value.dtype != torch.float32
        or tuple(value.shape) != shape
        or not torch.isfinite(value).all()
        or value.abs().max() > 8
    ):
        raise ValueError("Повреждены веса переходов.")
    return value.detach().cpu().numpy()


class Motion:
    """Ridge estimates of the two tangent vectors, levels and continuity."""

    def __init__(self, data, bank):
        if (
            not bank
            or not isinstance(data, dict)
            or set(data)
            - {
                "cadence",
                "isolated",
                "patterns",
                "bridges",
                "documents",
                "proportions",
                "descenders",
                "repeat_gain",
            }
            != {"keys", "weights", "sources"}
        ):
            raise ValueError("Повреждён профиль переходов.")
        terms = data["keys"]
        if (
            not isinstance(terms, list)
            or not 1 <= len(terms) <= 8192
            or any(not isinstance(k, str) or not 1 <= len(k) <= 8 for k in terms)
            or len(set(terms)) != len(terms)
            or "*" not in terms
        ):
            raise ValueError("Неверные признаки переходов.")
        self.weights = dict(zip(terms, _matrix(data["weights"], (len(terms), 7))))
        self.patterns = data.get("patterns", {})
        if not isinstance(self.patterns, dict) or len(self.patterns) > 4096:
            raise ValueError("Повреждены варианты соединений.")
        for word, runs in self.patterns.items():
            if (
                not isinstance(word, str)
                or not word.isalpha()
                or not 2 <= len(word) <= 32
                or not isinstance(runs, list)
                or not 2 <= len(runs) <= 64
                or any(
                    not isinstance(run, str)
                    or len(run) != len(word) - 1
                    or set(run) - {"0", "1"}
                    for run in runs
                )
            ):
                raise ValueError("Проверьте отрывы пера внутри слова.")
        self.cadence = None
        if "cadence" in data:
            t = data["cadence"]
            if (
                not isinstance(t, torch.Tensor)
                or t.ndim != 2
                or not 1 <= len(t) <= 4096
            ):
                raise ValueError("Повреждены параметры наклона.")
            self.cadence = _matrix(t, (len(t), 4))
            if np.any(np.abs(self.cadence - [1, 1, 0, 0]) > [0.22, 0.22, 0.24, 0.08]):
                raise ValueError("Слишком сильное изменение пропорций слова.")
        self.documents = None
        self.proportions = {}
        self.descenders = {}
        if self.cadence is None and ({"proportions", "descenders"} & data.keys()):
            raise ValueError("Для пропорций нужны параметры наклона.")
        if "proportions" in data:
            self.proportions = _coefficients(data["proportions"], 2)
        if "descenders" in data:
            self.descenders = _coefficients(data["descenders"], 1)
        if "documents" in data:
            t = data["documents"]
            if (
                self.cadence is None
                or not isinstance(t, torch.Tensor)
                or t.ndim != 2
                or not 1 <= len(t) <= 4096
            ):
                raise ValueError("Повреждены параметры документа.")
            self.documents = _matrix(t, (len(t), 4))
            if np.any(np.abs(self.documents) > [0.09, 0.09, 0.12, 0.035]):
                raise ValueError("Слишком большой сдвиг стиля документа.")
        self.repeat_gain = None
        if "repeat_gain" in data:
            gain = _matrix(data["repeat_gain"], (4,))
            if self.documents is None or np.any((gain < 0) | (gain > 0.6)):
                raise ValueError("Некорректный разброс при повторном написании.")
            self.repeat_gain = gain
            self.repeat_center = self.cadence.mean(0).astype(float).round(2)
        self.bridges = {}
        if "bridges" in data:
            self.bridges = _coefficients(data["bridges"], 3)
            if any(
                not (0.05 <= dx <= 0.52 and abs(dy) <= 0.51 and -0.98 <= y <= 0.18)
                for dx, dy, y in self.bridges.values()
            ):
                raise ValueError("Недопустимый размер связки.")
        self.sources = data["sources"]
        if not isinstance(self.sources, dict) or self.sources.keys() != bank.keys():
            raise ValueError("Нет источника связки.")
        self.span = max(map(len, bank))
        self.ends = {}
        for key, pieces in bank.items():
            items = self.sources[key]
            if not isinstance(items, list) or len(items) != len(pieces):
                raise ValueError("Число связок изменилось.")
            for meta in items:
                if (
                    not isinstance(meta, str)
                    or len(meta) != 4
                    or meta[2:] not in {"00", "01", "10", "11"}
                    or not (meta[0].isalpha() or meta[0] == "^")
                    or not (meta[1].isalpha() or meta[1] == "$")
                ):
                    raise ValueError("Неверный контекст связки.")
            self.ends[key] = [
                (endpoint(p[0], True), endpoint(p[-1], False)) for p in pieces
            ]
        # A cropped stroke can carry part of its neighbour. Only the subset
        # checked in isolation can also serve as a one-letter preposition.
        self.isolated = data.get("isolated", {})
        if not isinstance(self.isolated, dict):
            raise ValueError("Повреждены формы отдельных букв.")
        for key, indices in self.isolated.items():
            if (
                key not in bank
                or len(key) != 1
                or not isinstance(indices, list)
                or not 1 <= len(indices) <= len(bank[key])
                or any(
                    type(i) is not int
                    or not 0 <= i < len(bank[key])
                    or self.sources[key][i][:2] == "^$"
                    for i in indices
                )
            ):
                raise ValueError("Проверьте варианты отдельной буквы.")

    def word_cadence(self, seed, document_seed, text, *, repeated=False):
        """One persistent writing posture and the residual of one word."""
        rng = np.random.default_rng([seed, 1783])
        residual = self.cadence[rng.integers(len(self.cadence))]
        word = residual.copy()
        if self.documents is not None and document_seed is not None:
            page = np.random.default_rng([document_seed, 4273])
            word += self.documents[page.integers(len(self.documents))]
        if self.proportions and 3 <= len(text) <= 12:
            correction = _correction(self.proportions, text)
            word[:2] *= np.exp(np.clip(correction, -0.115, 0.115))
        if self.proportions or self.documents is not None:
            lo, hi = [0.8, 0.8, -0.23, -0.075], [1.2, 1.2, 0.23, 0.075]
            word = np.clip(word, lo, hi)
            # Restore measured within-page spread lost in visual selection.
            # Amplify only the residual, never the offset for the document.
            if repeated and self.repeat_gain is not None:
                word = np.clip(
                    word + (residual - self.repeat_center) * self.repeat_gain, lo, hi
                )
            return word
        return word

    def descent(self, word):
        if not self.descenders or not has_descender(word):
            return 0.0
        # The target measures from mid-letter, but only the part below the
        # baseline is stretched. Limit the effect on unusually short letters.
        return float(np.clip(1.6 * _correction(self.descenders, word)[0], -0.21, 0.12))

    def predict(self, word):
        q = np.zeros((len(word) + 1, 7))
        for i, row in enumerate(q):
            for term, x in features(word, i).items():
                if term in self.weights:
                    row += x * self.weights[term]
        q[:, 6] = q[:, 6].clip(0, 1)
        q[[0, -1], 6] = 0
        return q

    def plan(self, bank, word, rng):
        """Decode a whole word. A short local match must not hide a better suffix."""
        prediction = self.predict(word)
        patterns = self.patterns.get(word)
        if patterns:
            # Lifts are correlated within a word. Sample a complete sequence
            # of junctions, never the positions of the original strokes.
            pattern = patterns[rng.integers(len(patterns))]
            joined = np.fromiter((c == "1" for c in pattern), dtype=float)
            prediction[1:-1, 6] = 0.30 * prediction[1:-1, 6] + 0.70 * joined
        if word in self.isolated:
            choices = self.isolated[word]
            i = rng.integers(len(choices) + 1)
            glyph = bank[word][choices[i]] if i < len(choices) else None
            return [(1, glyph)], prediction
        # For a profile with transition statistics, retain several suffixes.
        # The best individual gesture may have the wrong exit for its neighbour.
        routes = [[] for _ in word]
        cost = np.zeros(len(word) + 1)
        plan = [None] * len(word)
        for i in reversed(range(len(word))):
            best = cost[i + 1] + 0.89 - 0.29 * rng.gumbel()
            choice = (1, None)
            if self.bridges:
                routes[i].append(
                    self._route(
                        routes, word, prediction, i, 1, None, best - cost[i + 1]
                    )
                )
            before = word[i - 1] if i else "^"
            for n in range(1, min(self.span, len(word) - i) + 1):
                if n == len(word):
                    continue
                key = word[i : i + n]
                if key not in self.ends:
                    continue
                after = word[i + n : i + n + 1] or "$"
                a = prediction[i]
                b = prediction[i + n]
                for ix, ((entry, exit_), tag) in enumerate(
                    zip(self.ends[key], self.sources[key])
                ):
                    left, right, on, off = tag
                    # A compatible continuation has consistent height and tangent
                    # on both sides. Prefer a genuine pen lift over a spurious arc.
                    e = entry - a[3:6]
                    f = exit_ - b[:3]
                    loss = 0.40 * (e[0] ** 2 + f[0] ** 2) + 0.18 * (e @ e + f @ f)
                    loss += 0.46 * ((a[6] - int(on)) ** 2 + (b[6] - int(off)) ** 2)
                    loss += 0.34 * ((before == "^") != (left == "^")) + 0.34 * (
                        (after == "$") != (right == "$")
                    )
                    loss -= 0.33 * ((before == left) + (after == right))
                    if patterns and n > 1 and not any(c in "йёжх" for c in key):
                        # A single connected gesture cannot realize an internal lift.
                        expected = 1 + pattern[i : i + n - 1].count("0")
                        loss += 0.29 * abs(len(bank[key][ix]) - expected)
                    score = cost[i + n] + loss + 0.54 - 0.32 * rng.gumbel()
                    if self.bridges:
                        # Fewer splices when a multi-letter gesture preserves the
                        # requested sequence of lifts. Never draw the entire word.
                        bonus = 0.19 * (n - 1) if len(bank[key][ix]) == 1 else 0
                        routes[i].append(
                            self._route(
                                routes,
                                word,
                                prediction,
                                i,
                                n,
                                bank[key][ix],
                                score - cost[i + n] - bonus,
                            )
                        )
                    if score < best:
                        best = score
                        choice = (n, bank[key][ix])
            plan[i] = choice
            cost[i] = best
            if self.bridges:
                routes[i] = sorted(routes[i], key=lambda route: route[0])[:5]
        if self.bridges and word:
            cursor = 0
            chain = routes[0][0]
            while chain is not None:
                _, span, piece, chain = chain
                plan[cursor] = (span, piece)
                cursor += span
        return plan, prediction

    def _route(self, routes, word, prediction, i, span, piece, cost):
        stop = i + span
        if stop == len(word):
            return cost, span, piece, None
        suffixes = routes[stop]
        if (
            prediction[stop, 6] <= 0.45
            or not word[stop].islower()
            or word[stop - 1] in "йё"
        ):
            return cost + suffixes[0][0], span, piece, suffixes[0]
        goal = self.bridges.get(word[stop - 1 : stop + 1], self.bridges["*"])
        best = float("inf")
        for other in suffixes:
            delta = other[0] + seam_cost(piece, other[2], goal)
            if delta < best:
                best = delta
                chosen = other
        return cost + best, span, piece, chosen


def stitch(left, right):
    """Replace only the small gap between two compatible pen movements.

    Keep both loops intact. On a backward stroke, a crossbar or an accent,
    return None instead of trying to force a connection.
    """
    if min(len(left), len(right)) < 5:
        return None
    v = right[0] - left[-1]
    dx, dy = v
    if not (
        -0.04 < dx < 0.52
        and abs(dy) < 0.50
        and -0.94 < left[-1, 1] < 0.19
        and -0.97 < right[0, 1] < 0.20
    ):
        return None
    direction = left[-1] - left[-4]
    next_direction = right[3] - right[0]
    if min(direction[0], next_direction[0]) < 0.05:
        return None
    if left[:, 0].max() - left[-1, 0] > 0.18 or right[0, 0] - right[:, 0].min() > 0.18:
        return None
    # Cut inside the two incoming segments, matching both endpoint tangents.
    a, b = left[-2], right[1]
    u = b - a
    length = np.linalg.norm(u)
    if not (0.045 < length < 0.78 and u[0] > 0.03):
        return None
    p = left[-2] - left[-4]
    q = right[3] - right[1]
    p /= max(np.linalg.norm(p), 1e-8)
    q /= max(np.linalg.norm(q), 1e-8)
    if min(p[0], q[0]) < 0 or min(p @ u, q @ u) < -0.16 * length:
        return None
    h = min(0.34 * length, 0.48 * u[0])
    t = np.linspace(0, 1, 10)[1:-1, None]
    bridge = a + u * (3 - 2 * t) * t * t + 3 * h * t * (1 - t) * ((1 - t) * p - t * q)
    return np.vstack([left[:-1], bridge, right[1:]])


def seam_cost(piece, other, goal):
    """Penalties in the units of the calibrated letter model."""
    if piece is None or other is None:
        return 0.72
    a, b = piece[-1], other[0]
    if min(len(a), len(b)) < 5:
        return 0.95
    da = a[-1] - a[-4]
    db = b[3] - b[0]
    e = a[:, 0].max() - a[-1, 0] + b[0, 0] - b[:, 0].min()
    dy = b[0, 1] - a[-1, 1]
    y = (a[-1, 1] + b[0, 1]) * 0.5
    return min(
        1.02,
        0.76 * abs(dy - goal[1])
        + 0.42 * abs(y - goal[2])
        + 1.8 * max(0.0, e - 0.09)
        + 2.8 * max(0.0, 0.086 - min(da[0], db[0])),
    )


def flow_stitch(left, right, goal):
    """Guide the next stroke toward an observed transition before joining.

    Trim one endpoint on each side, preserve the two tangents and never add
    turns to rescue a long gap, crossbar or backward stroke.
    """
    if min(len(left), len(right)) < 5:
        return None
    a, b = left[-2], right[1]
    p = a - left[-4]
    q = right[3] - b
    u = b - a
    if not (
        -0.09 < u[0] < 0.72
        and abs(u[1]) < 0.67
        and -0.99 < left[-1, 1] < 0.2
        and -0.99 < right[0, 1] < 0.2
    ):
        return None
    if left[:, 0].max() - left[-1, 0] > 0.24 or right[0, 0] - right[:, 0].min() > 0.24:
        return None
    p /= max(1e-8, np.linalg.norm(p))
    q /= max(1e-8, np.linalg.norm(q))
    if min(p[0], q[0]) < -0.05:
        return None
    # Keep side bearings. Only the complete following gesture moves.
    shift = np.array(
        [
            np.clip(goal[0] - u[0], 0, 0.145),
            np.clip(0.62 * (goal[1] - u[1]), -0.10, 0.10),
        ]
    )
    chord = u + shift
    length = np.linalg.norm(chord)
    if not (
        0.07 < length < 0.78
        and 0.055 < chord[0]
        and min(p @ chord, q @ chord) > -0.15 * length
    ):
        return None
    h = min(0.34 * length, 0.48 * chord[0])
    t = np.linspace(0, 1, 10)[1:-1, None]
    points = (
        a + chord * (3 - 2 * t) * t * t + 3 * h * t * (1 - t) * ((1 - t) * p - t * q)
    )
    return np.vstack([left[:-1], points, right[1:] + shift]), shift
