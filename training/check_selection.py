"""Cross-check a three-way choice on a different word in each public session."""

from pathlib import Path
import argparse
import json
import tempfile

import torch

from training.benchmark_writers import read_word
from training.fit_lora import train, evaluate, select_profile


def run(root, output):
    torch.set_num_threads(3)
    with (
        tempfile.TemporaryDirectory() as tmp,
        output.open("x", encoding="utf-8") as log,
    ):
        folder = Path(tmp)
        for group in sorted(root.glob("w_*_1")):

            def rows(words):
                return [
                    (read_word(group / "extra", word), word, None) for word in words
                ]

            state = train(
                rows(["мягких", "этих", "ещё", "выпей", "французских"]),
                steps=24,
                tablet=True,
            )
            selected, report = select_profile(
                state,
                rows(["булок"]),
                folder,
                seed=450,
                compare_scan=True,
                exploratory=True,
            )
            test = rows(["чаю"])
            frozen = folder / "scan.pt"
            control = evaluate(frozen, test, 451)
            trial = control if selected == frozen else evaluate(selected, test, 451)
            print(
                json.dumps(
                    dict(group=group.name, dev=report, control=control, trial=trial)
                ),
                file=log,
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.root, args.output)
