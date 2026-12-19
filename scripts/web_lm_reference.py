"""Reference scores for checking the browser LM against KenLM: random n-grams from the dev
transcripts, scored with the released binary. Writes data/web_ref/lm_scores.json.

Also dumps the cached test-set log-probs of a run (from scripts/decode_lm.py logits) to
data/web_ref/<config>.lp.f32 with an index, so the browser decoder can be scored on the full sets.

    uv run python scripts/web_lm_reference.py v2
"""

import json
import pickle
import random
import sys
from pathlib import Path

import kenlm
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "web_ref"


def main():
    run = sys.argv[1] if len(sys.argv) > 1 else "v2"
    OUT.mkdir(parents=True, exist_ok=True)
    model = kenlm.Model(str(ROOT / "weights" / "stapes-nl-lm.bin"))
    dev = pickle.load(open(ROOT / "runs" / run / "logits" / "dev.pkl", "rb"))
    rng = random.Random(0)
    cases = []
    for r in rng.sample(dev, 300):
        words = r["text"].split()
        state = kenlm.State()
        model.BeginSentenceWrite(state)
        scores = []
        for w in words + ["</s>"]:
            out = kenlm.State()
            scores.append(model.BaseScore(state, w, out))
            state = out
        cases.append({"words": words, "scores": scores})
    (OUT / "lm_scores.json").write_text(json.dumps(cases, ensure_ascii=False) + "\n")

    for config in ["fleurs_nl", "mcv_nl", "mls_nl"]:
        rows = pickle.load(open(ROOT / "runs" / run / "logits" / f"{config}.pkl", "rb"))
        lp = np.concatenate([r["lp"].astype("<f4") for r in rows])
        lp.tofile(OUT / f"{config}.lp.f32")
        meta = [{"frames": len(r["lp"]), "text": r["text"], "audio_filepath": r["file_name"] or f"sample_{r['id']}",
                 "duration": r["duration"]} for r in rows]
        (OUT / f"{config}.index.json").write_text(json.dumps(meta, ensure_ascii=False) + "\n")
    print(f"wrote {len(cases)} LM cases and test log-probs for {run}")


if __name__ == "__main__":
    main()
