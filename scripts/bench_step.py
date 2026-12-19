"""Time a full training step (forward, CTC, backward, update) on random 15 s clips."""

import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

from stapes.ctc import ctc_loss
from stapes.model import Config, SpeechModel, num_params

cfg = Config()
model = SpeechModel(cfg)
print("params", num_params(model))

B, T, L = 32, 1500, 200
feats = mx.random.normal((B, T, 80))
lengths = mx.full((B,), T, dtype=mx.int32)
targets = mx.random.randint(1, cfg.vocab, (B, L))
tlens = mx.full((B,), L, dtype=mx.int32)
opt = optim.AdamW(1e-3)


def loss_fn(m):
    logits, inter, out_len = m(feats, lengths, return_inter=True)
    loss = ctc_loss(logits, out_len, targets, tlens) * 0.7 + ctc_loss(inter, out_len, targets, tlens) * 0.3
    return loss.sum() / tlens.sum()


step = nn.value_and_grad(model, loss_fn)
for i in range(6):
    t0 = time.perf_counter()
    loss, grads = step(model)
    opt.update(model, grads)
    mx.eval(loss, model.parameters(), opt.state)
    dt = time.perf_counter() - t0
    print(f"step {i}: {dt * 1000:.0f} ms, loss {loss.item():.2f}, {B * T / 100 / dt:.0f} audio-s/s")
