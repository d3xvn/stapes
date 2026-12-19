"""CTC loss for MLX: log-space forward-backward with an explicit gradient.

ctc_loss(logits, input_lengths, targets, target_lengths) returns the per-utterance
negative log-likelihood (B,). Blank is index 0. The gradient with respect to the
logits is the usual softmax minus state occupancy, so autodiff never has to unroll
the time recursion.
"""

import mlx.core as mx

NEG = -1e30


def _extend(targets, target_lengths):
    """Interleave blanks: (B, L) labels -> (B, 2L+1) states, plus skip-allowed mask."""
    B, L = targets.shape
    S = 2 * L + 1
    ext = mx.zeros((B, S), dtype=targets.dtype)
    ext[:, 1::2] = targets
    prev2 = mx.concatenate([mx.zeros((B, 2), dtype=ext.dtype), ext[:, :-2]], axis=1)
    skip = (ext != 0) & (ext != prev2)
    skip[:, :2] = False
    valid = mx.arange(S)[None, :] < (2 * target_lengths + 1)[:, None]
    return ext, skip, valid


def _shift(x, k):
    """x[:, s-k] with NEG fill on the left."""
    B = x.shape[0]
    return mx.concatenate([mx.full((B, k), NEG, dtype=x.dtype), x[:, :-k]], axis=1)


def _unshift(x, k):
    """x[:, s+k] with NEG fill on the right."""
    B = x.shape[0]
    return mx.concatenate([x[:, k:], mx.full((B, k), NEG, dtype=x.dtype)], axis=1)


def _forward_backward(logits, input_lengths, targets, target_lengths):
    B, T, V = logits.shape
    logp = logits.astype(mx.float32) - mx.logsumexp(logits.astype(mx.float32), axis=-1, keepdims=True)
    ext, skip, valid = _extend(targets, target_lengths)
    S = ext.shape[1]
    # emissions per state: (B, T, S)
    emis = mx.take_along_axis(logp, mx.broadcast_to(ext[:, None, :], (B, T, S)), axis=2)
    emis = mx.where(valid[:, None, :], emis, NEG)

    t_idx = mx.arange(T)
    alive = t_idx[None, :] < input_lengths[:, None]  # (B, T)

    alphas = []
    first = mx.full((B, S), NEG)
    first[:, :2] = emis[:, 0, :2]
    alpha = first
    alphas.append(alpha)
    for t in range(1, T):
        a = mx.logaddexp(alpha, _shift(alpha, 1))
        a = mx.logaddexp(a, mx.where(skip, _shift(alpha, 2), NEG))
        nxt = a + emis[:, t]
        alpha = mx.where(alive[:, t : t + 1], nxt, alpha)
        alphas.append(alpha)
    alpha_all = mx.stack(alphas, axis=1)  # (B, T, S)

    last = 2 * target_lengths  # index of final blank state
    a_last = mx.take_along_axis(alpha, last[:, None], axis=1)[:, 0]
    a_prev = mx.take_along_axis(alpha, mx.maximum(last - 1, 0)[:, None], axis=1)[:, 0]
    a_prev = mx.where(target_lengths > 0, a_prev, NEG)
    log_p = mx.logaddexp(a_last, a_prev)

    s_idx = mx.arange(S)[None, :]
    final_mask = (s_idx == last[:, None]) | ((s_idx == (last - 1)[:, None]) & (target_lengths[:, None] > 0))
    skip_next = _unshift(skip, 2)
    betas = [None] * T
    beta = mx.full((B, S), NEG)
    for t in range(T - 1, -1, -1):
        b = mx.logaddexp(beta, _unshift(beta, 1))
        b = mx.logaddexp(b, mx.where(skip_next, _unshift(beta, 2), NEG))
        rec = b + emis[:, t]
        init = mx.where(final_mask, emis[:, t], NEG)
        is_last = (input_lengths - 1 == t)[:, None]
        before = (t < input_lengths - 1)[:, None]
        beta = mx.where(is_last, init, mx.where(before, rec, NEG))
        betas[t] = beta
    beta_all = mx.stack(betas, axis=1)

    log_gamma = alpha_all + beta_all - emis - log_p[:, None, None]
    gamma = mx.where(valid[:, None, :] & alive[:, :, None], mx.exp(log_gamma), 0.0)
    onehot = (ext[:, :, None] == mx.arange(V)[None, None, :]).astype(mx.float32)  # (B, S, V)
    occupancy = gamma @ onehot  # (B, T, V)
    grad = mx.where(alive[:, :, None], mx.exp(logp) - occupancy, 0.0)
    return -log_p, grad


def ctc_loss(logits, input_lengths, targets, target_lengths):
    loss, grad = _forward_backward(mx.stop_gradient(logits), input_lengths, targets, target_lengths)
    loss, grad = mx.stop_gradient(loss), mx.stop_gradient(grad)
    # Zero-valued surrogate whose gradient with respect to the logits is `grad`.
    surrogate = (grad * (logits - mx.stop_gradient(logits)).astype(mx.float32)).sum(axis=(1, 2))
    return loss + surrogate
