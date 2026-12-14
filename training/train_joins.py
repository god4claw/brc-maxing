"""Train an independent short trajectory decoder using public, weakly aligned pen lines."""

import argparse
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from app.joins import JoinNet, windows, HALF, CONTEXT
from app.transfer import features


def split(folder):
    sets = [[], []]
    for f in sorted(folder.glob("w[0-9][0-9][0-9].npz")):
        group = sets[int(f.stem[1:]) % 5 == 0]
        with np.load(f) as d:
            rows = [d[k] for k in d.files]
        if len(rows) < 2:
            continue
        for j, row in enumerate(rows):
            q = row[:, :3]
            labels = row[:, 3].astype(int)
            style = features(rows[j - 1][:, :3])
            if style is None:
                continue
            margin = CONTEXT + HALF + 1
            lifts = q[:, 2].cumsum()
            c = np.arange(margin, len(q) - margin, 2)
            inside = lifts[c + HALF - 1] - lifts[c - HALF - 1]
            c = c[
                ((inside == 0) | (q[c, 2] == 1))
                & (inside <= 1)
                & (labels[c - HALF] > 1)
                & (labels[c + HALF] > 1)
            ]
            if not len(c):
                continue
            x, ids, base, xy = windows(q, labels, style, c)
            y = (xy[c[:, None] + np.arange(1 - HALF, HALF)] - base) * 10
            group.append((x, ids, y.astype("f"), q[c, 2]))
    return [
        tuple(torch.from_numpy(np.concatenate(t)).to(device) for t in zip(*dataset))
        for dataset in sets
    ]


def loss(net, batch):
    x, ids, y, lift = batch
    pred, logits = net(x, ids)
    keep = lift < 0.5
    error = pred[keep] - y[keep]
    move = F.pad(error, (0, 0, 1, 1)).diff(dim=1)
    return (
        error.abs().mean()
        + 0.45 * move.abs().mean()
        + 0.09
        * F.binary_cross_entropy_with_logits(
            logits, lift, pos_weight=logits.new_tensor(4.0)
        )
    )


def main(args):
    torch.manual_seed(86)
    torch.set_num_threads(3)
    train, valid = split(args.folder)
    print(
        device,
        len(train[0]),
        len(valid[0]),
        "lifts",
        train[-1].mean().item(),
        flush=True,
    )
    net = JoinNet().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    best = float("inf")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    for it in range(1, 3201):
        ids = torch.randint(len(train[0]), (384,), device=device)
        err = loss(net, [a[ids] for a in train])
        opt.zero_grad()
        err.backward()
        opt.step()
        if it % 200 == 0:
            with torch.no_grad():
                error = float(loss(net, valid))
                if error < best:
                    best = error
                    torch.save(
                        {k: v.cpu() for k, v in net.state_dict().items()}, args.out
                    )
                pred, _ = net(*valid[:2])
                keep = valid[3] == 0
                print(
                    it,
                    round(error, 5),
                    "mae",
                    round(float((pred[keep] - valid[2][keep]).abs().mean()) / 10, 6),
                    "linear",
                    round(float(valid[2][keep].abs().mean()) / 10, 6),
                    flush=True,
                )


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    main(p.parse_args())
