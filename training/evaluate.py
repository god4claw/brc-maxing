"""Evaluate sample transfer against withheld trajectories by author. No training or downloads."""

from pathlib import Path
import argparse
import json
import numpy as np
import torch
from app import ink, pen


@torch.inference_mode()
def run(root, output):
    from scrawler.site_model import _edit_rate

    model = ink.pen_model()
    samples = {}
    authors = []
    for f in sorted(root.glob("w*.npz")):
        with np.load(f) as d:
            rows = sorted((d[k] for k in d.files), key=lambda q: abs(len(q) - 485))
        if len(rows) < 6:
            continue
        gallery = torch.stack([model._embed(q) for q in rows[3:8]]).mean(0)
        refs = [(q, model.read(q)) for q in rows[:3]]
        authors.append((f.stem, refs, torch.nn.functional.normalize(gallery, dim=0)))
    if len(authors) < 2:
        raise ValueError("Need at least two writers with six traces each")
    gallery = torch.stack([e for _, _, e in authors])
    queries = ["Пусть дана матрица", "Тогда получим ответ"]
    results = []
    for i, (name, refs, _) in enumerate(authors):
        samples[name + "_ref"] = refs[0][0]
        for j, text in enumerate(queries):
            ids = [model.stoi[c] for c in text]
            variants = {}
            joins = []
            for count, trials in [(1, 2), (3, 2), (1, 6), (3, 6)]:
                writer = pen.Writer(refs[:count], 805 + j - 1, trials)
                q, _, out = writer.sample(text)
                joins.append(int(writer.metrics[-1]["linked"]))
                if count == 1 and trials == 2:
                    variants["base"] = out["lines"][out["pick"]]
                variants[f"ref{count}_n{trials}"] = q
            row = {"writer": name, "text": text, "joins": joins}
            for k, q in variants.items():
                sim = gallery @ model._embed(q)
                row[k] = dict(
                    rank=int((sim > sim[i]).sum()) + 1,
                    cos=float(sim[i]),
                    cer=_edit_rate(ids, model._read([q])[0]),
                )
                samples[f"{name}_{j}_{k}"] = q
            results.append(row)
        print(name, flush=True)
    output.with_suffix(".json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2)
    )
    np.savez_compressed(output.with_suffix(".npz"), **samples)
    for k in variants:
        print(
            k,
            sum(r[k]["rank"] == 1 for r in results),
            len(results),
            np.mean([r[k]["cos"] for r in results]),
            np.mean([r[k]["cer"] for r in results]),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    run(args.root, args.output)
