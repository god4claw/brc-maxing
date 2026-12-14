"""Make weakly labelled trajectories from public wNNN traces only."""

from pathlib import Path
import numpy as np
import torch
import argparse
from app import ink


@torch.inference_mode()
def run(source, dest):
    from scrawler.common import DEVICE

    model = ink.pen_model()
    dest.mkdir(exist_ok=True, parents=True)
    for f in sorted(source.glob("w[0-9][0-9][0-9].npz")):
        items = {}
        with np.load(f) as data:
            for k in data.files:
                q = data[k].astype(np.float32)
                if len(q) < 155 or not np.isfinite(q).all():
                    continue
                x = np.stack(
                    (20 * q[:, 0], 20 * q[:, 1], q[:, 2], q[:, 1].cumsum()), axis=-1
                )
                logits = model.recognisers["any"](torch.from_numpy(x)[None].to(DEVICE))[
                    0
                ]
                conf, ids = logits.softmax(-1).max(dim=-1)
                ids = ids.cpu().numpy()
                hits = np.flatnonzero((ids != 0) & (ids != np.r_[-1, ids[:-1]]))
                if len(hits) < 5 or len(hits) > len(q) / 9:
                    continue
                tokens = [model.itos[ids[i]] for i in hits]
                if sum(
                    ch.lower() in "абвгдеёжзийклмнопрстуфхцчшщъыьэюя" for ch in tokens
                ) < 0.68 * len(tokens):
                    continue
                if float(conf[hits].mean()) < 0.65:
                    continue
                alphabet = " абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
                labels = np.array(
                    [alphabet.find(t.lower()) + 1 if len(t) == 1 else 0 for t in tokens]
                )
                mid = (hits[1:] + hits[:-1]) // 2
                pos = np.searchsorted(mid, np.arange(len(q)))
                items[k] = np.column_stack([q, labels[pos]]).astype(np.float32)
        if items:
            np.savez_compressed(dest / f.name, **items)
        print(f.stem, len(items), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    run(args.source, args.dest)
