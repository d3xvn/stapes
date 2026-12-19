"""Collect what must never appear in training: leaderboard test sentences and clip ids.

Writes data/eval/test_index.json with
  keys:      normalized, space-free text of every test transcript (all three sets)
  cv_clips:  Common Voice clip stems in the MCV (CoVoST 2) test set
  mls_ids:   MLS utterance ids in the MLS test set
  mls_speakers / mls_books: MLS speaker and book ids in the MLS test set
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stapes.text import match_key  # noqa: E402


def records(config):
    with open(ROOT / "data" / "eval" / config / "manifest.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    keys, cv_clips, mls_ids, speakers, books = set(), set(), set(), set(), set()
    for config in ["fleurs_nl", "mcv_nl", "mls_nl"]:
        for r in records(config):
            keys.add(match_key(r["text"]))
            stem = Path(r["file_name"]).stem
            if config == "mcv_nl":
                cv_clips.add(stem)
            if config == "mls_nl":
                mls_ids.add(stem)
                m = re.match(r"(\d+)_(\d+)_\d+", stem)
                speakers.add(m.group(1))
                books.add(m.group(2))
    keys.discard("")
    out = {
        "keys": sorted(keys),
        "cv_clips": sorted(cv_clips),
        "mls_ids": sorted(mls_ids),
        "mls_speakers": sorted(speakers),
        "mls_books": sorted(books),
    }
    path = ROOT / "data" / "eval" / "test_index.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print({k: len(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
