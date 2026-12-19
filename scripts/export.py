"""Export a training run's EMA weights as a release: weights/<name>.safetensors (float16) and
weights/<name>.json (model config, alphabet, front end and LM decoding settings).

    uv run python scripts/export.py --run v2 --name stapes-nl-9m --lm 3g_v100k_y
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import mlx.core as mx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stapes import features  # noqa: E402
from stapes.text import ALPHABET  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--lm", default="")
    args = p.parse_args()

    run = ROOT / "runs" / args.run
    out = ROOT / "weights"
    out.mkdir(exist_ok=True)
    weights = mx.load(str(run / "ema.safetensors"))
    mx.save_safetensors(str(out / f"{args.name}.safetensors"), {k: v.astype(mx.float16) for k, v in weights.items()})

    meta = {
        "model": json.loads((run / "config.json").read_text())["model"],
        "params": sum(v.size for v in weights.values()),
        "alphabet": "".join(ALPHABET),
        "features": {"sample_rate": features.SR, "n_fft": features.N_FFT, "win": features.WIN, "hop": features.HOP,
                     "n_mels": features.N_MELS, "fmin": features.FMIN, "fmax": features.FMAX,
                     "log_floor": features.LOG_FLOOR},
    }
    if args.lm:
        tuned = json.loads((ROOT / "results/manifests" / f"stapes-{args.run}+{args.lm}" / "meta.json").read_text())
        lm = f"{args.name.rsplit('-', 1)[0]}-lm"
        shutil.copy(ROOT / "data/lm" / f"{args.lm}.bin", out / f"{lm}.bin")
        shutil.copy(ROOT / "data/lm" / f"{args.lm}.vocab.txt", out / f"{lm}.vocab.txt")
        meta["lm"] = {"file": f"{lm}.bin", "vocab": f"{lm}.vocab.txt", "alpha": tuned["alpha"],
                      "beta": tuned["beta"], "beam": tuned["beam"]}
    (out / f"{args.name}.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote weights/{args.name}: {meta['params']:,} params")


if __name__ == "__main__":
    main()
