"""Write a compact paired training archive, without ANY evaluation labels or paths."""

import json
from pathlib import Path
import sys
import numpy as np
from training.stylus_motion import Personal, train_prior, reshape
from training.stylus_rank_study import references
from training.stylus_warp import encode_text, pack_path


def descriptor(person, features, word):
    return np.r_[person.predict(word), np.median(features, axis=0)].astype("f")


def collect(root, g19, g22):
    stats = []
    held = []
    for i in range(32):
        with np.load(g22 / f"fit{i}.npz") as f:
            stats.append((f["x"], f["y"]))
        words = json.loads((root / "inputs" / f"{i}.json").read_text())
        held.append(set(words[::8]))
    rows = []
    for i in range(32):
        refs = references(g19, i)
        words = [w for w, q in refs]
        x, y = stats[i]
        # Never fit the global style descriptor on this writer.
        prior = train_prior(stats[:i] + stats[i + 1 :])
        keep = np.array([w not in held[i] for w in words])
        with np.load(root / "pairs" / f"{i}.npz") as cache:
            labels = cache["words"].tolist()
            if labels != json.loads((root / "inputs" / f"{i}.json").read_text()):
                raise ValueError("Unexpected pair order")
            for j, w in enumerate(labels):
                idx = words.index(w)
                valid = keep.copy()
                valid[idx] = False
                if not valid.any():
                    raise ValueError("No conditioning words")
                person = Personal.from_stats((x[valid], y[valid]), prior)
                style = descriptor(person, y[valid], w)
                target = pack_path(refs[idx][1])
                samples = np.concatenate([cache[f"x{j}"][None], cache[f"p{j}"]])
                g = person.predict(w)
                # Same preconditioning as a generated G22 word. This baseline
                # is deliberately cheaper than G23. The evaluation uses G23b.
                traces = np.stack([pack_path(reshape(q, w, g, 0.85)) for q in samples])
                rows.append(
                    dict(
                        author=i,
                        hold=j % 8 == 0,
                        text=encode_text(w),
                        style=style,
                        source=traces,
                        target=target,
                        cer=float(cache[f"c{j}"]),
                    )
                )
    pack = {k: np.asarray([r[k] for r in rows]) for k in rows[0]}
    np.savez_compressed(root / "train.npz", **pack)
    print(len(rows), int(pack["hold"].sum()), pack["source"].shape, flush=True)


if __name__ == "__main__":
    collect(*map(Path, sys.argv[1:]))
