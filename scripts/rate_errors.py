"""Dev WER binned by speaking rate (characters per second), per source, EMA weights."""

import json
import sys
from collections import defaultdict
from pathlib import Path

import jiwer
import mlx.core as mx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stapes.data import Corpus, make_batches  # noqa: E402
from stapes.model import Config, SpeechModel, greedy_decode  # noqa: E402

run = ROOT / "runs" / (sys.argv[1] if len(sys.argv) > 1 else "v1_9m")
mx.set_cache_limit(1 << 30)
model = SpeechModel(Config(**json.loads((run / "config.json").read_text())["model"]))
model.load_weights(str(run / "ema.safetensors"))

BINS = [(0, 11), (11, 13), (13, 15), (15, 17), (17, 99)]
dev = Corpus(["mls", "cv", "voxpopuli", "fleurs"], "dev", 3000)
pairs = defaultdict(lambda: ([], []))
for batch in make_batches(dev.items, 30000):
    feats, lengths, _, _, items = dev.collate(batch)
    for r, hyp in zip(items, greedy_decode(*model(mx.array(feats), mx.array(lengths)))):
        rate = len(r["text"]) / r["duration"]
        b = next(i for i, (lo, hi) in enumerate(BINS) if lo <= rate < hi)
        for key in [(r["source"], b), ("all", b)]:
            pairs[key][0].append(r["text"])
            pairs[key][1].append(hyp or "-")

print(f"{'source':10s} " + " ".join(f"{f'{lo}-{hi}' if hi < 99 else f'{lo}+':>13s}" for lo, hi in BINS))
for source in ["all", "cv", "fleurs", "mls", "voxpopuli"]:
    cells = []
    for b in range(len(BINS)):
        refs, hyps = pairs[(source, b)]
        cells.append(f"{100 * jiwer.wer(refs, hyps):5.1f} (n={len(refs):4d})" if len(refs) >= 20 else " " * 13)
    print(f"{source:10s} " + " ".join(cells))
