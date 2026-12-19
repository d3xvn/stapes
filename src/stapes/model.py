"""Small CTC speech encoder in MLX.

log-mel (B, T, 80) -> per-utterance mean/var normalization -> 2-layer conv stem
(time strides (2, 2) by default: T/4, 40 ms frames) -> N blocks of [RoPE attention with
QK-norm, depthwise conv, SwiGLU], pre-RMSNorm residuals -> RMSNorm -> linear head over
blank + characters. The head and norms run in float32. An intermediate CTC head after
block `inter_layer` shares the final norm and head, so it costs no parameters.

With rate_bias, attention also gets a learned bias over the distance between frames
measured in estimated characters, so its notion of "nearby" follows the speaking rate.
"""

from dataclasses import asdict, dataclass

import mlx.core as mx
import mlx.nn as nn

from stapes.text import ALPHABET


@dataclass
class Config:
    n_mels: int = 80
    dim: int = 192
    layers: int = 10
    heads: int = 4
    ff: int = 512
    conv_kernel: int = 15
    stem_channels: int = 64
    inter_layer: int = 5
    vocab: int = len(ALPHABET) + 1
    time_strides: tuple = (2, 2)
    rate_bias: bool = False

    def to_dict(self):
        return asdict(self)


def out_lengths(lengths, strides=(2, 2)):
    """Frames after the stem: each 3-tap, padding-1 conv maps L to (L - 1) // s + 1."""
    for s in strides:
        lengths = (lengths - 1) // s + 1
    return lengths


# Rate-aware attention bias: fixed bumps over the signed distance between two frames measured
# in estimated characters, mixed by learned per-layer, per-head weights.
RATE_MU = [-24.0, -12.0, -6.0, -3.0, -1.5, 0.0, 1.5, 3.0, 6.0, 12.0, 24.0]
RATE_SIGMA = [max(0.75, abs(m) / 2) for m in RATE_MU]


def normalize_features(x, mask):
    """Per-utterance, per-bin mean/variance normalization over valid frames."""
    m = mask[..., None].astype(x.dtype)
    n = mx.maximum(m.sum(axis=1, keepdims=True), 1.0)
    mean = (x * m).sum(axis=1, keepdims=True) / n
    var = (((x - mean) * m) ** 2).sum(axis=1, keepdims=True) / n
    return (x - mean) * mx.rsqrt(var + 1e-5) * m


class Stem(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        c = cfg.stem_channels
        s1, s2 = cfg.time_strides
        self.conv1 = nn.Conv2d(1, c, 3, stride=(s1, 2), padding=1)
        self.conv2 = nn.Conv2d(c, c, 3, stride=(s2, 2), padding=1)
        self.proj = nn.Linear(c * ((cfg.n_mels + 3) // 4), cfg.dim)

    def __call__(self, x):
        x = nn.silu(self.conv1(x[..., None]))
        x = nn.silu(self.conv2(x))
        B, T, F, C = x.shape
        return self.proj(x.reshape(B, T, F * C))


class Attention(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.heads = cfg.heads
        self.head_dim = cfg.dim // cfg.heads
        self.qkv = nn.Linear(cfg.dim, 3 * cfg.dim, bias=False)
        self.out = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim)
        self.k_norm = nn.RMSNorm(self.head_dim)
        self.rope = nn.RoPE(self.head_dim)

    def __call__(self, x, bias):
        B, T, D = x.shape
        q, k, v = mx.split(self.qkv(x).reshape(B, T, 3, self.heads, self.head_dim), 3, axis=2)
        q, k, v = (t.squeeze(2).transpose(0, 2, 1, 3) for t in (q, k, v))
        q, k = self.rope(self.q_norm(q)), self.rope(self.k_norm(k))
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.head_dim ** -0.5, mask=bias)
        return self.out(y.transpose(0, 2, 1, 3).reshape(B, T, D))


class ConvModule(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.pw_in = nn.Linear(cfg.dim, 2 * cfg.dim)
        self.dw = nn.Conv1d(cfg.dim, cfg.dim, cfg.conv_kernel, padding=cfg.conv_kernel // 2, groups=cfg.dim)
        self.norm = nn.RMSNorm(cfg.dim)
        self.pw_out = nn.Linear(cfg.dim, cfg.dim)

    def __call__(self, x, mask):
        a, g = mx.split(self.pw_in(x), 2, axis=-1)
        x = a * mx.sigmoid(g) * mask[..., None]
        return self.pw_out(nn.silu(self.norm(self.dw(x))))


class SwiGLU(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.w1 = nn.Linear(cfg.dim, cfg.ff, bias=False)
        self.w3 = nn.Linear(cfg.dim, cfg.ff, bias=False)
        self.w2 = nn.Linear(cfg.ff, cfg.dim, bias=False)

    def __call__(self, x):
        return self.w2(nn.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.norm_attn = nn.RMSNorm(cfg.dim)
        self.attn = Attention(cfg)
        self.norm_conv = nn.RMSNorm(cfg.dim)
        self.conv = ConvModule(cfg)
        self.norm_ff = nn.RMSNorm(cfg.dim)
        self.ff = SwiGLU(cfg)

    def __call__(self, x, mask, bias):
        x = x + self.attn(self.norm_attn(x), bias)
        x = x + self.conv(self.norm_conv(x), mask)
        return x + self.ff(self.norm_ff(x))


class SpeechModel(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.stem = Stem(cfg)
        self.blocks = [Block(cfg) for _ in range(cfg.layers)]
        self.norm = nn.RMSNorm(cfg.dim)
        self.head = nn.Linear(cfg.dim, cfg.vocab)
        if cfg.rate_bias:
            self.rate = nn.Linear(cfg.dim, 1)
            self.rate_w = mx.zeros((cfg.layers, cfg.heads, len(RATE_MU)))

    def rate_biases(self, x, mask):
        """Per-layer (B, H, T, T) attention biases from the char-distance between frames, plus
        each utterance's estimated character count (trained against the transcript length)."""
        chars = nn.softplus(self.rate(x)[..., 0].astype(mx.float32)) * mask
        pos = mx.cumsum(chars, axis=1)
        d = pos[:, None, :] - pos[:, :, None]
        mu, sigma = mx.array(RATE_MU), mx.array(RATE_SIGMA)
        phi = mx.exp(-0.5 * ((d[..., None] - mu) / sigma) ** 2)  # (B, T, T, K)
        B, T = mask.shape
        flat = phi.reshape(-1, len(RATE_MU))
        biases = [(flat @ w.T).reshape(B, T, T, -1).transpose(0, 3, 1, 2) for w in self.rate_w]
        return biases, chars.sum(axis=1)

    def logits(self, h):
        h = self.norm(h.astype(mx.float32))
        return self.head(h)

    def __call__(self, feats, lengths, return_inter=False, aug=None):
        """feats (B, T, 80), lengths (B,) -> logits (B, T/4, vocab), out lengths.

        aug: optional (B, T, 80) SpecAugment mask, applied after normalization so masked
        cells sit at the utterance mean."""
        T = feats.shape[1]
        in_mask = mx.arange(T)[None, :] < lengths[:, None]
        x = normalize_features(feats, in_mask)
        if aug is not None:
            x = x * aug
        x = self.stem(x)
        out_len = out_lengths(lengths, self.cfg.time_strides)
        mask = mx.arange(x.shape[1])[None, :] < out_len[:, None]
        bias = mx.where(mask, 0.0, -1e9)[:, None, None, :].astype(x.dtype)
        layer_bias, char_count = None, None
        if self.cfg.rate_bias:
            layer_bias, char_count = self.rate_biases(x, mask)
        inter = None
        for i, block in enumerate(self.blocks):
            x = block(x, mask, bias if layer_bias is None else bias + layer_bias[i])
            if return_inter and i + 1 == self.cfg.inter_layer:
                inter = self.logits(x)
        out = self.logits(x)
        return (out, inter, out_len, char_count) if return_inter else (out, out_len)


def load(prefix):
    """Released weights: <prefix>.json (config) + <prefix>.safetensors, stored in float16 and
    run in float32."""
    import json
    from pathlib import Path

    from mlx.utils import tree_unflatten

    meta = json.loads(Path(f"{prefix}.json").read_text())
    model = SpeechModel(Config(**meta["model"]))
    weights = mx.load(f"{prefix}.safetensors")
    model.update(tree_unflatten([(k, v.astype(mx.float32)) for k, v in weights.items()]))
    model.eval()
    return model, meta


def num_params(model):
    from mlx.utils import tree_flatten

    return sum(v.size for _, v in tree_flatten(model.parameters()))


def greedy_decode(logits, lengths):
    """Collapse repeats, drop blanks -> list of strings."""
    ids = mx.argmax(logits, axis=-1)
    mx.eval(ids)
    ids, lengths = ids.tolist(), lengths.tolist()
    out = []
    for seq, n in zip(ids, lengths):
        chars, prev = [], 0
        for i in seq[:n]:
            if i != prev and i != 0:
                chars.append(ALPHABET[i - 1])
            prev = i
        out.append(" ".join("".join(chars).split()))
    return out
