"""Build a decontaminated Dutch word n-gram LM with KenLM for CTC beam search.

    uv run python scripts/build_lm.py corpus            # data/lm/corpus.txt
    uv run python scripts/build_lm.py lm --name 4g_p1 --order 4 --prune 0 0 1 1

Text: Common Voice's validated sentence pool, every training transcript (already
decontaminated), and sentences from Dutch Wikipedia. Every line is normalized with the
leaderboard normalizer, then dropped if it matches a test transcript or shares an 8-word
sequence with one. Sentences are deduplicated.
"""

import argparse
import csv
import json
import re
import subprocess
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from stapes.text import is_clean, normalize  # noqa: E402

LM = ROOT / "data" / "lm"
KENLM = ROOT / "third_party" / "kenlm" / "build" / "bin"
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-ZÀ-Ý0-9\"'(])")


def _norm(line):
    t = normalize(line)
    return t if is_clean(t) and 2 <= len(t.split()) <= 80 else None


def wiki_sentences(limit):
    n = 0
    for path in sorted((ROOT / "data" / "raw" / "wikipedia").rglob("*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=512, columns=["text"]):
            for text in batch.column(0).to_pylist():
                for para in text.split("\n"):
                    if len(para) < 40:
                        continue
                    for s in SENT_SPLIT.split(para):
                        yield s
                        n += 1
                        if n >= limit:
                            return


def corpus(args):
    from prepare_train import NGRAM, TEST_KEYS, test_ngrams
    from stapes.text import match_key

    grams = test_ngrams()
    LM.mkdir(parents=True, exist_ok=True)
    seen, stats = set(), {"cv_pool": 0, "transcripts": 0, "wiki": 0, "test_overlap": 0}

    def keep(t, source):
        if t is None or t in seen:
            return
        w = t.split()
        if match_key(t) in TEST_KEYS or any(tuple(w[i : i + NGRAM]) in grams for i in range(len(w) - NGRAM + 1)):
            stats["test_overlap"] += 1
            return
        seen.add(t)
        stats[source] += 1
        out.write(t + "\n")

    with open(LM / "corpus.txt", "w", encoding="utf-8") as out, Pool(args.workers) as pool:
        csv.field_size_limit(10**9)
        with open(ROOT / "data/raw/common_voice_22/transcript/nl/validated_sentences.tsv", encoding="utf-8") as f:
            pool_sents = [r["sentence"] for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)]
        for t in pool.imap(_norm, pool_sents, chunksize=256):
            keep(t, "cv_pool")
        for index in sorted((ROOT / "data" / "features").glob("*/index.jsonl")):
            for line in open(index, encoding="utf-8"):
                r = json.loads(line)
                if r.get("split", "train") == "train":
                    keep(" ".join(r["text"].split()), "transcripts")
        for t in pool.imap(_norm, wiki_sentences(args.wiki_limit), chunksize=256):
            keep(t, "wiki")
    words = sum(len(t.split()) for t in seen)
    stats["sentences"], stats["words"] = len(seen), words
    (LM / "corpus_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats)


def build(args):
    arpa, binary = LM / f"{args.name}.arpa", LM / f"{args.name}.bin"
    extra = []
    if args.vocab:
        counts = Counter()
        for line in open(LM / "corpus.txt", encoding="utf-8"):
            counts.update(line.split())
        vocab_file = LM / f"{args.name}.limit.txt"
        vocab_file.write_text("\n".join(w for w, _ in counts.most_common(args.vocab)) + "\n", encoding="utf-8")
        extra = ["--limit_vocab_file", str(vocab_file)]
    with open(LM / "corpus.txt", "rb") as src, open(arpa, "wb") as dst:
        subprocess.run([str(KENLM / "lmplz"), "-o", str(args.order), "--prune", *args.prune, *extra,
                        "-S", "30%", "-T", "/tmp", "--discount_fallback"], stdin=src, stdout=dst, check=True)
    subprocess.run([str(KENLM / "build_binary"), "-q", "8", "-b", "8", "-a", "22", "trie",
                    str(arpa), str(binary)], check=True)
    # Unigram list for pyctcdecode's partial-word scoring.
    words, in_unigrams = [], False
    for line in open(arpa, encoding="utf-8"):
        if line.startswith("\\1-grams:"):
            in_unigrams = True
        elif line.startswith("\\2-grams:"):
            break
        elif in_unigrams and "\t" in line:
            w = line.split("\t")[1]
            if w not in ("<s>", "</s>", "<unk>"):
                words.append(w)
    (LM / f"{args.name}.vocab.txt").write_text("\n".join(words) + "\n", encoding="utf-8")
    if not args.keep_arpa:
        arpa.unlink()
    print(f"{binary.name}: {binary.stat().st_size / 1e6:.1f} MB, {len(words):,} words", flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("corpus")
    c.add_argument("--wiki_limit", type=int, default=6_000_000, help="max Wikipedia sentences")
    c.add_argument("--workers", type=int, default=6)
    b = sub.add_parser("lm")
    b.add_argument("--name", required=True)
    b.add_argument("--order", type=int, default=4)
    b.add_argument("--prune", nargs="+", default=["0", "0", "1", "1"])
    b.add_argument("--vocab", type=int, default=0, help="keep only the N most frequent words")
    b.add_argument("--keep_arpa", action="store_true", help="keep the ARPA file (scripts/export_web.py reads it)")
    args = p.parse_args()
    corpus(args) if args.cmd == "corpus" else build(args)


if __name__ == "__main__":
    main()
