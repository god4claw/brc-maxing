"""Visual checks for prose. Never erase marks from the selected handwriting."""

import numpy as np


def limit_spread(model, ref, text):
    """Short isolated prompts can receive twice the pen budget of running text."""
    letters = sum(c.isalpha() for c in text)
    if not 3 <= letters <= 16:
        return
    planned = model._durations(text, ref["semb"])
    steps = sum(n for n, c in zip(planned, text) if c.isalpha())
    if steps:
        ref["spread"] = min(ref["spread"], 33 * letters / steps)


def defects(points, pen, text):
    """Estimate stray ink and local tangles in units of lowercase letter height."""
    if len(points) < 10:
        return 0.0
    cuts = np.flatnonzero(pen[:-1] > 0.5) + 1
    starts = np.r_[0, cuts]
    sizes = np.maximum.reduceat(points, starts) - np.minimum.reduceat(points, starts)
    # Expect separate punctuation, dots, and short accents. Classify only surplus
    # fragments. A full-size T crossbar or the top of a п is not a speck.
    marks = sum(
        2 if c in "ёЁ:;!?" else 1
        for c in text
        if not c.isalnum() or c in "ёЁйЙij"
        if not c.isspace()
    )
    small = np.max(sizes, axis=1) < 0.44
    stray = max(0, int(small.sum()) - marks)
    leading = (
        text[0].isalpha()
        and text[0] not in "йЙёЁij"
        and sizes[0, 0] < 0.72
        and sizes[0, 1] < 0.64
        and len(starts) > 1
    )
    # A compact pile of ink may pass the time-based recogniser. Measure the
    # length drawn in each sliding square, ignoring movement with the pen up.
    d = np.linalg.norm(np.diff(points, axis=0), axis=1)
    d[pen[:-1] > 0.5] = 0
    cells = np.floor((points[:-1] - points.min(0)) * 5).astype(int)
    width, height = cells.max(0) + 1
    if width > 1200 or height > 90:
        return 4.0
    ink = np.zeros((height + 4, width + 4))
    np.add.at(ink, (cells[:, 1] + 2, cells[:, 0] + 2), d)
    acc = ink.cumsum(0).cumsum(1)
    peak = (acc[4:, 4:] - acc[4:, :-4] - acc[:-4, 4:] + acc[:-4, :-4]).max()
    return float(
        max(stray, int(leading))
        + 0.60 * max(0, peak - 4.1)
        + 2 * max(0, d.max() - 0.65)
    )


def retime(q):
    """Read ink once more without the generator's local speed cues or new joins."""
    xy = q[:, :2].cumsum(axis=0)
    cuts = np.flatnonzero(q[:-1, 2] > 0.5) + 1
    for part in np.split(xy, cuts):
        if len(part) < 4:
            continue
        arc = np.r_[0.0, np.linalg.norm(np.diff(part, axis=0), axis=1).cumsum()]
        steps = np.linspace(0, arc[-1], len(part))
        for axis in part.T:
            axis[:] = np.interp(steps, arc, axis)
    result = q.copy()
    result[1:, :2] = np.diff(xy, axis=0)
    return result
