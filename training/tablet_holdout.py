"""Leave each RHT word out of every recording. Evaluation on session two."""

import argparse
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch

from app import ink, joins, pen, styles
from training.condition_study import signature
from training.contour import distance
from training.fit_lora import prompt
from training.tablet_parts import compose, strokes, to_ref

WORDS = ("булок", "чаю", "французских", "ещё", "выпей", "да", "cъешь", "этих", "мягких")


def split(rows, held):
    """Split by transcription before slicing, including repeated sessions."""
    return [
        (q, w, None)
        for rec, w, q in rows
        if rec != 2 and w.casefold() != held.casefold() and 80 <= len(q) <= 1200
    ]


def metrics(q, gallery, model, word):
    gap = np.linalg.norm(np.sqrt(signature(q)) - np.sqrt(signature(gallery))) / np.sqrt(
        2
    )
    return dict(
        correct=int(model.read(q) == word),
        turn=float(gap),
        outline=distance(q, gallery),
    )


@torch.no_grad()
def run(path, dest):
    torch.set_num_threads(2)
    model = ink.pen_model()
    dest.mkdir(parents=True, exist_ok=True)
    with ZipFile(path) as z, tempfile.TemporaryDirectory() as tmp:
        names = set(z.namelist())
        for i in [*range(10), 11, 12]:
            rows = []
            for rec in (1, 2, 3, 4):
                group = f"w_{i}_{rec}"
                for word in WORDS:
                    if z.namelist()[0] + group + "/extra/" + word in names:
                        rows.append(
                            (
                                rec,
                                word.replace("c", "с"),
                                to_ref(strokes(z, group, word)),
                            )
                        )
            for j, text in enumerate(WORDS):
                word = text.replace("c", "с")
                fit = split(rows, word)
                if len(fit) < 4:
                    raise ValueError(f"{i}: missing samples")
                samples = {r: q for r, w, q in rows if w == word}
                result = {
                    "real": samples[1],
                    "check": samples[2],
                    "letters": compose(z, f"w_{i}_1", word),
                }
                for size, data in [("four", fit[:4]), ("more", fit)]:
                    file = Path(tmp) / "style.pt"
                    torch.save(prompt(data, tablet=True), file)
                    # Identical six draws, no retry. A separate seed for each word.
                    q, _, _ = pen.Writer(styles.load_adapter(file), 4517 + j, 6).sample(
                        word
                    )
                    result[size] = q
                np.savez_compressed(dest / f"{i}-{j}.npz", **result)
                print(
                    json.dumps(
                        dict(
                            group=i,
                            word=word,
                            fit=len(fit),
                            arms={
                                k: metrics(q, samples[2], model, word)
                                for k, q in result.items()
                            },
                        ),
                        ensure_ascii=False,
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    with patch.object(joins, "network", return_value=None):
        run(args.archive, args.dest)
