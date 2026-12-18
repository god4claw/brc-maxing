"""Public RHT ablations. Read inside ZIP because case-folding disks merge letter pairs."""

from zipfile import ZipFile

import numpy as np
from make_ref import to_ref


def strokes(archive, group, word):
    prefix = archive.namelist()[0] + group + "/"
    prefix += ("extra/" if len(word) > 1 else "") + word

    def numbers(suffix):
        return np.fromstring(
            archive.read(prefix + suffix).decode().replace('"', ""), sep=","
        )

    xy = numbers("").reshape(-1, 2) * [1, -1]
    times = numbers("_times")
    if len(times) != len(xy) or not np.isfinite(xy).all():
        raise ValueError("Malformed recording")
    return [v for v in np.split(xy, np.flatnonzero(times[1:] > 90) + 1) if len(v) > 1]


def layout(units):
    """Preserve aspect, stroke order and lift points. Align lower-case bodies."""
    heights = np.array([np.ptp(np.concatenate(s)[:, 1]) for s in units])
    if not len(heights) or heights.min() <= 0:
        raise ValueError("Empty character")
    median = np.median(heights)
    out = []
    x = 0.0
    for block, height in zip(units, heights):
        p = np.concatenate(block)
        size = np.clip((height / median) ** 0.55, 0.74, 1.24)
        scale = size / height
        # Ignore the tips at the ends of the entry / exit strokes when fitting.
        a, b = np.percentile(p[:, 0], [4, 96])
        for v in block:
            out.append((v - [a, np.percentile(p[:, 1], 96)]) * scale + [x, 0.0])
        x += (b - a) * scale + 0.125
    return to_ref(out)


def compose(z, group, text):
    return layout([strokes(z, group, c) for c in text])


def expand(root, group, fit, words):
    # No target WORD can enter, including from repeated sessions.
    with ZipFile(root) as z:

        def present(g):
            return z.namelist()[0] + g + "/extra/булок" in z.namelist()

        result = list(fit)
        for rec in ("1", "3", "4"):
            g = group[:-1] + rec
            if not present(g):
                continue
            for w in ("булок", "чаю", "французских", "ещё", "выпей", "да", "cъешь"):
                if w in words or (rec == "1" and w in {r[1] for r in fit}):
                    continue
                q = to_ref(strokes(z, g, w))
                if 80 <= len(q) <= 1024:
                    result.append((q, w.replace("c", "с"), None))
        for chunk in ("абвгд", "еёжз", "ийкл", "мноп", "рсту", "фхцч", "шщъы", "ьэюя"):
            q = compose(z, group, chunk)
            if 80 <= len(q) <= 1024:
                result.append((q, chunk, 1.0))
        return result


def guided(writer, word, guide):
    """Only choose among candidates with the best reading. No target trajectory."""
    from training.contour import distance
    from app.transfer import features

    seq, error, raw = writer.sample(word)
    if error > 0:
        return seq, error, raw
    candidates = [seq]
    for q, err in zip(raw["lines"], raw["cer"], strict=True):
        if float(err) == 0:
            candidates.append(q)

    def score(q):
        return distance(q, guide) + 0.035 * writer.profile.distance(features(q))

    return min(candidates, key=score), error, raw
