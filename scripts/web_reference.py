"""Reference outputs for checking the browser port against MLX.

Writes data/web_ref/<name>.{wav,mel,lp}.f32 (raw little-endian float32: 16 kHz samples, log-mel
frames x 80, log-probs frames x 46) and data/web_ref/index.json with shapes, reference text and
the greedy and LM transcripts.

    uv run python scripts/web_reference.py --per_set 4
"""

import argparse
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stapes.features import log_mel  # noqa: E402
from stapes.model import load  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--per_set", type=int, default=4)
    args = p.parse_args()

    model, meta = load(ROOT / "weights" / "stapes-nl-9m")
    alphabet = list(meta["alphabet"])
    from pyctcdecode import build_ctcdecoder

    lm = meta["lm"]
    vocab = (ROOT / "weights" / lm["vocab"]).read_text(encoding="utf-8").split()
    decoder = build_ctcdecoder([""] + alphabet, kenlm_model_path=str(ROOT / "weights" / lm["file"]),
                               unigrams=vocab, alpha=lm["alpha"], beta=lm["beta"])
    out = ROOT / "data" / "web_ref"
    out.mkdir(parents=True, exist_ok=True)
    index = []
    for config in ["fleurs_nl", "mcv_nl", "mls_nl"]:
        rows = [json.loads(line) for line in open(ROOT / "data/eval" / config / "manifest.jsonl", encoding="utf-8")]
        for r in rows[:: max(1, len(rows) // args.per_set)][: args.per_set]:
            wav, _ = sf.read(ROOT / r["path"], dtype="float32")
            mel = log_mel(wav)
            logits, _ = model(mx.array(mel[None]), mx.array([len(mel)]))
            lp = np.array(logits[0] - mx.logsumexp(logits[0], axis=-1, keepdims=True), dtype=np.float32)
            ids = lp.argmax(-1)
            greedy = "".join(alphabet[i - 1] for k, i in enumerate(ids) if i and (k == 0 or i != ids[k - 1]))
            name = f"{config}_{r['id']:05d}"
            for ext, arr in [("wav", wav), ("mel", mel), ("lp", lp)]:
                np.ascontiguousarray(arr, dtype="<f4").tofile(out / f"{name}.{ext}.f32")
            index.append({"name": name, "samples": len(wav), "frames": len(mel), "out_frames": len(lp),
                          "text": r["text"], "greedy": " ".join(greedy.split()),
                          "lm": decoder.decode(lp, beam_width=lm["beam"])})
    (out / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1) + "\n")
    print(f"wrote {len(index)} clips to {out}")


if __name__ == "__main__":
    main()
