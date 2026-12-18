"""Paired source-domain experiment on Russian Handwritings Tracked (public extra words)."""

from pathlib import Path
import argparse
import json
import tempfile
import time

import numpy as np
import torch

from app import ink, pen, styles, transfer, adapters
from training.fit_style import encode
from training.contour import distance
from make_ref import to_ref


def read_word(folder, word):
    def numbers(path):
        return np.fromstring(path.read_text().replace('"', ""), sep=",")

    points = numbers(folder / word).reshape(-1, 2)
    times = numbers(folder / (word + "_times"))
    if len(points) != len(times):
        raise ValueError("Unaligned timestamps")
    points[:, 1] *= -1
    # Recorder logs time deltas, no explicit lift. This is a proxy.
    return to_ref(np.split(points, np.flatnonzero(times[1:] > 90) + 1))


@torch.no_grad()
def run(root, output):
    torch.set_num_threads(3)
    model = ink.pen_model()
    with (
        tempfile.TemporaryDirectory() as tmp,
        output.open("x", encoding="utf-8") as log,
    ):
        path = Path(tmp) / "prompt.pt"
        for folder in sorted(root.glob("w_*_1")):
            ref = folder / "extra"
            torch.manual_seed(614)
            train = [
                (read_word(ref, w), w)
                for w in ["мягких", "этих", "ещё", "выпей", "французских"]
            ]
            packed = encode(model, train)
            state = {k: v.float().cpu() for k, v in packed.items()}
            state.update(
                weight=torch.tensor(1.0),
                delta=torch.zeros_like(state["semb"]),
                pen_lora=adapters.PenProjection(model.net.gout, 4).export(),
            )
            torch.save(state, path)
            st = styles.load_adapter(path)
            for i, word in enumerate(["булок", "чаю"]):
                truth = read_word(ref, word)
                for source in [1, 0]:
                    start = time.monotonic()
                    writer = pen.Writer(st, 450 + i, 2)
                    writer.code["style"] = (
                        model.net.semb_proj(writer.code["semb"])
                        + model.net.src_emb[source : source + 1]
                    )
                    pred, err, _ = writer.sample(word)
                    row = dict(
                        group=folder.name,
                        word=word,
                        source=source,
                        cer=float(err),
                        cosine=float(model._embed(pred) @ model._embed(truth)),
                        outline=distance(pred, truth),
                        orientation=float(
                            abs(
                                transfer.directions(pred) - transfer.directions(truth)
                            ).sum()
                        ),
                        lifts=abs(int(pred[:, 2].sum()) - int(truth[:, 2].sum())),
                        seconds=time.monotonic() - start,
                    )
                    print(json.dumps(row, ensure_ascii=False), file=log, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.root, args.output)
