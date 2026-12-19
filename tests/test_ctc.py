"""Check the MLX CTC loss and gradient against torch.nn.functional.ctc_loss."""

import mlx.core as mx
import numpy as np
import torch

from stapes.ctc import ctc_loss


def test_matches_torch():
    rng = np.random.default_rng(0)
    B, T, V, L = 5, 40, 12, 9
    logits = rng.normal(size=(B, T, V)).astype(np.float32) * 2
    in_lens = np.array([40, 33, 20, 40, 12])
    tgt_lens = np.array([9, 5, 7, 1, 3])
    targets = rng.integers(1, V, size=(B, L))
    targets[0, 3] = targets[0, 4]  # repeated label needs a blank in between
    for b in range(B):
        targets[b, tgt_lens[b]:] = 0

    tl = torch.tensor(logits, requires_grad=True)
    ref = torch.nn.functional.ctc_loss(
        tl.log_softmax(-1).transpose(0, 1), torch.tensor(targets), torch.tensor(in_lens),
        torch.tensor(tgt_lens), blank=0, reduction="none", zero_infinity=False,
    )
    ref.sum().backward()

    def f(x):
        return ctc_loss(x, mx.array(in_lens), mx.array(targets), mx.array(tgt_lens))

    loss = f(mx.array(logits))
    grad = mx.grad(lambda x: f(x).sum())(mx.array(logits))
    np.testing.assert_allclose(np.array(loss), ref.detach().numpy(), rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(np.array(grad), tl.grad.numpy(), rtol=1e-3, atol=1e-4)


if __name__ == "__main__":
    test_matches_torch()
    print("ok")
