"""Turn raw Dutch corpora into decontaminated log-mel feature shards.

    uv run python scripts/prepare_train.py voxpopuli fleurs cv mls

Per source writes data/features/<source>/shard_XXXX.npy (concatenated frames, float16,
80 bins) and data/features/<source>/index.jsonl with one record per utterance:
{"id", "shard", "offset", "frames", "duration", "text", "speaker", "split"}.

Dropped before feature extraction:
  * transcripts that normalize to characters outside stapes.text.ALPHABET or to nothing
  * any transcript whose normalized form matches a leaderboard test transcript
  * Common Voice clips in the MCV test set, and every clip by those test speakers
  * MLS utterances by test speakers or from test books
  * YODAS videos with any segment sharing an 8-word sequence with a test reference
  * clips shorter than 0.5 s or longer than 30 s
"""

import argparse
import csv
import hashlib
import json
import shutil
import sys
import tarfile
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stapes.features import SR, decode, log_mel  # noqa: E402
from stapes.text import is_clean, match_key, normalize  # noqa: E402

RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "features"
SHARD_FRAMES = 12_000_000  # ~1.9 GB of float16 per shard
MIN_S, MAX_S = 0.5, 30.0

INDEX = json.loads((ROOT / "data" / "eval" / "test_index.json").read_text())
TEST_KEYS = set(INDEX["keys"])
CV_TEST_CLIPS = set(INDEX["cv_clips"])
MLS_TEST_SPEAKERS = set(INDEX["mls_speakers"])
MLS_TEST_BOOKS = set(INDEX["mls_books"])


def parquet_rows(paths, columns):
    for path in paths:
        f = pq.ParquetFile(path)
        for batch in f.iter_batches(batch_size=256, columns=columns):
            yield from batch.to_pylist()


# Each source yields (id, audio_bytes, raw_text, speaker, split, drop_reason_or_None),
# where split is "train" or "dev" (the corpus' own validation split, never a leaderboard set).

def voxpopuli():
    for path in sorted((RAW / "voxpopuli" / "nl").glob("*.parquet")):
        split = "dev" if path.name.startswith("validation") else "train"
        for r in parquet_rows([path], ["audio_id", "audio", "raw_text", "speaker_id"]):
            yield r["audio_id"], r["audio"]["bytes"], r["raw_text"], f"vp_{r['speaker_id']}", split, None


def fleurs():
    for path in sorted((RAW / "fleurs" / "nl_nl").glob("*/*.parquet")):
        split = "dev" if path.parent.name == "validation" else "train"
        for r in parquet_rows([path], ["id", "path", "audio", "raw_transcription"]):
            uid = Path(r["audio"].get("path") or r["path"] or str(r["id"])).stem
            yield f"fleurs_{uid}", r["audio"]["bytes"], r["raw_transcription"], None, split, None


def common_voice():
    base = RAW / "common_voice_22"
    csv.field_size_limit(10**9)

    def rows(name):
        with open(base / "transcript" / "nl" / name, encoding="utf-8") as f:
            return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))

    validated = rows("validated.tsv")
    test_speakers = {r["client_id"] for r in validated if r["path"].rsplit(".", 1)[0] in CV_TEST_CLIPS}
    meta = {}
    for split in ["train", "dev", "test"]:
        for r in rows(f"{split}.tsv"):
            meta[r["path"]] = (r, "dev" if split == "dev" else "train")
    for tar_path in sorted((base / "audio" / "nl").glob("*/*.tar")):
        with tarfile.open(tar_path) as tar:
            for member in tar:
                name = Path(member.name).name
                if name not in meta or not member.isfile():
                    continue
                r, split = meta[name]
                stem = name.rsplit(".", 1)[0]
                reason = None
                if stem in CV_TEST_CLIPS:
                    reason = "test_clip"
                elif r["client_id"] in test_speakers:
                    reason = "test_speaker"
                data = tar.extractfile(member).read()
                yield stem, data, r["sentence"], f"cv_{r['client_id'][:16]}", split, reason


def mls():
    cols = ["id", "audio", "transcript", "speaker_id", "chapter_id"]
    for path in sorted((RAW / "mls" / "dutch").glob("*.parquet")):
        split = "dev" if path.name.startswith("dev") else "train"
        for r in parquet_rows([path], cols):
            speaker, book = str(r["speaker_id"]), str(r["chapter_id"])
            reason = None
            if speaker in MLS_TEST_SPEAKERS:
                reason = "test_speaker"
            elif book in MLS_TEST_BOOKS:
                reason = "test_book"
            yield str(r["id"]), r["audio"]["bytes"], r["transcript"], f"mls_{speaker}", split, reason


NGRAM = 8


def test_ngrams():
    grams = set()
    for manifest in (ROOT / "data" / "eval").glob("*/manifest.jsonl"):
        for line in open(manifest, encoding="utf-8"):
            words = normalize(json.loads(line)["text"]).split()
            grams.update(tuple(words[i : i + NGRAM]) for i in range(len(words) - NGRAM + 1))
    return grams


def yodas():
    """YODAS-Granary Dutch. Whole videos are dropped if any segment shares an 8-word sequence
    with a leaderboard test reference; 1 in 200 videos (by id hash) is held out as dev."""
    files = []
    for path in sorted((RAW / "yodas" / "data").glob("nl*/*/*.parquet")):
        if time.time() - path.stat().st_mtime < 120:
            continue  # possibly still being written by the downloader
        try:
            pq.ParquetFile(path)
        except Exception:
            continue
        files.append(path)
    print(f"yodas: {len(files)} complete parquet files", flush=True)
    grams = test_ngrams()
    tainted = set()
    for r in parquet_rows(files, ["text", "original_audio_id"]):
        words = normalize(r["text"] or "").split()
        if any(tuple(words[i : i + NGRAM]) in grams for i in range(len(words) - NGRAM + 1)):
            tainted.add(r["original_audio_id"])
    print(f"yodas: {len(tainted)} videos overlap test references", flush=True)
    for r in parquet_rows(files, ["utt_id", "audio", "text", "original_audio_id"]):
        vid = r["original_audio_id"]
        split = "dev" if int(hashlib.md5(vid.encode()).hexdigest(), 16) % 200 == 0 else "train"
        reason = "test_ngram_video" if vid in tainted else None
        yield r["utt_id"], r["audio"]["bytes"], r["text"], f"yt_{vid}", split, reason


SOURCES = {"voxpopuli": voxpopuli, "fleurs": fleurs, "cv": common_voice, "mls": mls, "yodas": yodas}


def work(item):
    uid, data, raw_text, speaker, split, reason = item
    meta = (uid, speaker, split)
    if reason:
        return meta, None, reason, None
    text = normalize(raw_text or "")
    if not is_clean(text):
        return meta, None, "bad_text", None
    if match_key(text) in TEST_KEYS:
        return meta, None, "test_sentence", None
    try:
        wav = decode(data)
    except Exception:
        return meta, None, "decode_error", None
    dur = len(wav) / SR
    if not MIN_S <= dur <= MAX_S:
        return meta, None, "duration", None
    return meta, log_mel(wav).astype(np.float16), text, dur


def prepare(source, workers):
    final = OUT / source
    out = OUT / f"{source}.tmp"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    stats = Counter()
    shard, buf, buf_frames = 0, [], 0
    index = open(out / "index.jsonl", "w", encoding="utf-8")

    def flush():
        nonlocal shard, buf, buf_frames
        if buf:
            np.save(out / f"shard_{shard:04d}.npy", np.concatenate(buf))
            shard, buf, buf_frames = shard + 1, [], 0

    with Pool(workers) as pool:
        for (uid, speaker, split), feats, text, dur in pool.imap(work, SOURCES[source](), chunksize=16):
            if feats is None:
                stats[text] += 1
                continue
            index.write(json.dumps({
                "id": uid, "shard": shard, "offset": buf_frames, "frames": len(feats),
                "duration": round(dur, 3), "text": text, "speaker": speaker, "split": split,
            }, ensure_ascii=False) + "\n")
            buf.append(feats)
            buf_frames += len(feats)
            stats["kept"] += 1
            stats["hours"] += dur / 3600
            stats[f"{split}_hours"] += dur / 3600
            if buf_frames >= SHARD_FRAMES:
                flush()
            if stats["kept"] % 20_000 == 0:
                print(source, dict(stats), flush=True)
    flush()
    index.close()
    for k in [k for k in stats if k.endswith("hours")]:
        stats[k] = round(stats[k], 1)
    (out / "stats.json").write_text(json.dumps(dict(stats), indent=2) + "\n")
    # Swap directories rather than overwrite shards a running training job may have memory-mapped.
    old = OUT / f"{source}.old"
    shutil.rmtree(old, ignore_errors=True)
    if final.exists():
        final.rename(old)
    out.rename(final)
    shutil.rmtree(old, ignore_errors=True)
    print(source, "done", dict(stats), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("sources", nargs="+", choices=list(SOURCES))
    p.add_argument("--workers", type=int, default=10)
    args = p.parse_args()
    for s in args.sources:
        prepare(s, args.workers)


if __name__ == "__main__":
    main()
