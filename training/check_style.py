"""Run a paired ablation against the full-reference selector, using a reserved set."""

import argparse
import json
from pathlib import Path
import numpy as np
from app import pen, styles, ink, transfer
from .fit_style import records


def compare(folder, split, models, out):
    base = records(folder, "fit")
    held = records(folder, split)
    controls = [(q, t) for q, t, _ in base]
    results = []
    samples = {}
    model = ink.pen_model()
    for name in ["baseline", *models]:
        refs = controls if name == "baseline" else styles.Style(name, "candidate")
        for seed in [451, 892, 1250]:
            w = pen.Writer(refs, seed, 6)
            for i, (ref, text, _) in enumerate(held):
                q, err, _ = w.sample(text)
                target = transfer.Profile([(ref, text)])
                results.append(
                    dict(
                        model=Path(name).stem,
                        row=i,
                        seed=seed,
                        cosine=float(model._embed(q) @ model._embed(ref)),
                        geometry=target.distance(transfer.features(q)),
                        direction=target.direction_distance(q),
                        cer=float(err),
                    )
                )
                samples[f"{Path(name).stem}_{seed}_{i}"] = q
        group = results[-3 * len(held) :]
        print(
            name,
            {
                k: round(float(np.mean([r[k] for r in group])), 5)
                for k in ["cosine", "geometry", "direction", "cer"]
            },
            flush=True,
        )
    out.with_suffix(".json").write_text(json.dumps(results, indent=2))
    np.savez_compressed(out.with_suffix(".npz"), **samples)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("split", choices=["dev", "test"])
    p.add_argument("out", type=Path)
    p.add_argument("models", nargs="+")
    a = p.parse_args()
    compare(a.folder, a.split, a.models, a.out)
