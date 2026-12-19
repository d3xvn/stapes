"""Transcribe Dutch audio with Stapes.

    uv run transcribe.py speech.wav                 # greedy CTC
    uv run transcribe.py speech.wav --lm            # beam search with the 3-gram LM
    uv run transcribe.py a.wav b.mp3 --lm --beam 64

Audio longer than --chunk seconds is cut at its quietest point near each boundary, since the
model was trained on clips of up to 24 s. Output is in the leaderboard's normalized form:
lowercase, no punctuation, numbers written out.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import mlx.core as mx  # noqa: E402

from stapes.features import HOP, SR, decode, log_mel  # noqa: E402
from stapes.model import load  # noqa: E402


def chunks(wav, max_s):
    """Split points at the lowest-energy 100 ms window in the last third of each chunk."""
    n, step = len(wav), int(max_s * SR)
    start = 0
    while n - start > step:
        lo, hi = start + 2 * step // 3, start + step
        win = int(0.1 * SR)
        energy = np.convolve(wav[lo:hi] ** 2, np.ones(win), "valid")
        cut = lo + int(np.argmin(energy)) + win // 2
        yield wav[start:cut]
        start = cut
    yield wav[start:]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("audio", nargs="+")
    p.add_argument("--weights", default=str(ROOT / "weights" / "stapes-nl-9m"))
    p.add_argument("--lm", action="store_true", help="decode with the 3-gram word LM (needs pyctcdecode, kenlm)")
    p.add_argument("--beam", type=int, default=None)
    p.add_argument("--chunk", type=float, default=20.0)
    args = p.parse_args()

    model, meta = load(args.weights)
    alphabet = list(meta["alphabet"])
    decoder = None
    if args.lm:
        from pyctcdecode import build_ctcdecoder

        lm = meta["lm"]
        folder = Path(args.weights).parent
        vocab = (folder / lm["vocab"]).read_text(encoding="utf-8").split()
        decoder = build_ctcdecoder([""] + alphabet, kenlm_model_path=str(folder / lm["file"]), unigrams=vocab,
                                   alpha=lm["alpha"], beta=lm["beta"])
        beam = args.beam or lm["beam"]

    for path in args.audio:
        words = []
        for piece in chunks(decode(path), args.chunk):
            if len(piece) < HOP * 4:
                continue
            feats = log_mel(piece)
            logits, _ = model(mx.array(feats[None]), mx.array([len(feats)]))
            lp = np.array(logits[0] - mx.logsumexp(logits[0], axis=-1, keepdims=True))
            if decoder:
                text = decoder.decode(lp, beam_width=beam)
            else:
                ids = lp.argmax(-1)
                text = "".join(alphabet[i - 1] for k, i in enumerate(ids) if i and (k == 0 or i != ids[k - 1]))
            words += text.split()
        print(f"{path}\t{' '.join(words)}" if len(args.audio) > 1 else " ".join(words))


if __name__ == "__main__":
    main()
