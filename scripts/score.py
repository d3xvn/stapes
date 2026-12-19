"""Score every results/manifests/<name>/ with the Open ASR Leaderboard's Dutch scorer.

Uses normalizer.eval_utils.score_manifests(language="nl", multilingual=True) from
third_party/open_asr_leaderboard, the function behind the board's published WERs:
multilingual normalizer with digits read out via num2words, compound-boundary
alignment, kaldialign with merge_compounds. Writes results/baselines.{md,json}.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "open_asr_leaderboard"))

from normalizer import data_utils  # noqa: E402
from normalizer.eval_utils import score_manifests  # noqa: E402

CONFIGS = ["fleurs_nl", "mcv_nl", "mls_nl"]
LABELS = {"fleurs_nl": "FLEURS", "mcv_nl": "MCV", "mls_nl": "MLS"}


def read(path):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    return [r for r in rows if data_utils.is_target_text_in_range(r["text"])]


def main():
    rows = []
    for d in sorted((ROOT / "results" / "manifests").iterdir()):
        if not d.is_dir():
            continue
        meta = json.loads((d / "meta.json").read_text())
        present = [c for c in CONFIGS if (d / f"{c}.jsonl").exists()]
        manifests = [read(d / f"{c}.jsonl") for c in present]
        scores = score_manifests(manifests, language="nl", multilingual=True)
        per = {c: s for c, s in zip(present, scores)}
        complete = len(present) == len(CONFIGS)
        audio = sum(s["audio_length"] or 0 for s in scores)
        compute = sum(s["inference_time"] or 0 for s in scores)
        rows.append({
            **meta,
            "wer": {c: per[c]["wer"] for c in present},
            "avg": round(sum(per[c]["wer"] for c in present) / len(present), 2) if complete else None,
            "rtfx": round(audio / compute, 1) if compute else None,
            "clips": {c: len(m) for c, m in zip(present, manifests)},
        })

    rows.sort(key=lambda r: (r["avg"] is None, r["avg"] or 0))
    (ROOT / "results" / "baselines.json").write_text(json.dumps(rows, indent=2) + "\n")

    def fmt_params(r):
        n = r["params"]
        if not n:
            return "?"
        s = f"{n / 1e9:.2f}B" if n >= 1e9 else f"{n / 1e6:.1f}M" if n < 20e6 else f"{n / 1e6:.0f}M"
        return f"{s} + {r['lm_mb']:.0f} MB LM" if r.get("lm_mb") else s

    lines = [
        "| Model | Params | " + " | ".join(LABELS[c] for c in CONFIGS) + " | Avg | RTFx (M4 Pro) |",
        "|---|---|" + "---|" * len(CONFIGS) + "---|---|",
    ]
    for r in rows:
        cells = [f"{r['wer'][c]:.2f}" if c in r["wer"] else "–" for c in CONFIGS]
        avg = f"{r['avg']:.2f}" if r["avg"] is not None else "–"
        lines.append(f"| {r['name']} | {fmt_params(r)} | " + " | ".join(cells)
                     + f" | {avg} | {r['rtfx'] or '–'} |")
    table = "\n".join(lines)
    (ROOT / "results" / "baselines.md").write_text(table + "\n")
    print(table)


if __name__ == "__main__":
    main()
