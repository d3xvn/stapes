"""Overfit one fixed batch: the loss should approach zero if model, features and CTC are wired correctly."""

import argparse
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stapes.ctc import ctc_loss  # noqa: E402
from stapes.data import Corpus  # noqa: E402
from stapes.model import Config, SpeechModel, greedy_decode  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=32)
p.add_argument("--steps", type=int, default=300)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--layers", type=int, default=10)
args = p.parse_args()

corpus = Corpus(["cv"], "train")
feats, lengths, targets, tlens, items = corpus.collate(corpus.items[: args.n])
feats, lengths, targets, tlens = map(mx.array, (feats, lengths, targets, tlens))
model = SpeechModel(Config(layers=args.layers, inter_layer=args.layers // 2))
opt = optim.AdamW(args.lr)


def loss_fn(m):
    logits, out_len = m(feats, lengths)
    return ctc_loss(logits, out_len, targets, tlens).sum() / tlens.sum()


step = nn.value_and_grad(model, loss_fn)
for i in range(args.steps):
    loss, grads = step(model)
    opt.update(model, grads)
    mx.eval(loss, model.parameters(), opt.state)
    if i % 25 == 0 or i == args.steps - 1:
        print(i, round(loss.item(), 4), flush=True)
logits, out_len = model(feats, lengths)
for ref, hyp in list(zip([r["text"] for r in items], greedy_decode(logits, out_len)))[:3]:
    print("ref:", ref, "\nhyp:", hyp)
