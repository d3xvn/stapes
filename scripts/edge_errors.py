"""Are words lost at utterance starts more than at ends? Per source and clip length, EMA weights."""

import json
import sys
from collections import defaultdict
from pathlib import Path

import mlx.core as mx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stapes.data import Corpus, make_batches  # noqa: E402
from stapes.model import Config, SpeechModel, greedy_decode  # noqa: E402

run = ROOT / "runs" / (sys.argv[1] if len(sys.argv) > 1 else "v0")
mx.set_cache_limit(1 << 30)
model = SpeechModel(Config(**json.loads((run / "config.json").read_text())["model"]))
model.load_weights(str(run / "ema.safetensors"))

dev = Corpus(["mls", "cv", "voxpopuli", "fleurs"], "dev", 3000)
stats = defaultdict(lambda: [0, 0, 0])  # n, first word wrong, last word wrong
examples = defaultdict(list)
for batch in make_batches(dev.items, 30000):
    feats, lengths, _, _, items = dev.collate(batch)
    for r, hyp in zip(items, greedy_decode(*model(mx.array(feats), mx.array(lengths)))):
        ref, h = r["text"].split(), hyp.split()
        if len(ref) < 3:
            continue
        key = (r["source"], "short<3s" if r["duration"] < 3 else "long")
        s = stats[key]
        s[0] += 1
        s[1] += not h or h[0] != ref[0]
        s[2] += not h or h[-1] != ref[-1]
        if (not h or h[0] != ref[0]) and len(examples[key]) < 2:
            examples[key].append((r["text"], hyp))

for key in sorted(stats):
    n, f, l = stats[key]
    print(f"{key[0]:10s} {key[1]:9s} n={n:5d}  first wrong {100 * f / n:5.1f}%  last wrong {100 * l / n:5.1f}%")
    for ref, hyp in examples[key]:
        print(f"      ref: {ref}\n      hyp: {hyp}")
