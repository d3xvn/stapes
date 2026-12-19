"""Feature-shard corpus, length-bucketed batching and background prefetch."""

import json
import queue
import random
import threading
from pathlib import Path

import numpy as np

from stapes.model import out_lengths
from stapes.text import ALPHABET

FEATURES = Path(__file__).resolve().parents[2] / "data" / "features"
CHAR_ID = {c: i + 1 for i, c in enumerate(ALPHABET)}


def encode(text):
    return [CHAR_ID[c] for c in text]


def ctc_min_frames(ids):
    return len(ids) + sum(a == b for a, b in zip(ids, ids[1:]))


class Corpus:
    """All utterances of the given sources and split, with lazily memory-mapped shards."""

    def __init__(self, sources, split, max_frames=3000, pad_frames=1, pad_labels=1, strides=(2, 2)):
        self.items, self.shards, self.dropped = [], {}, 0
        self.pad_frames, self.pad_labels = pad_frames, pad_labels
        for source in sources:
            with open(FEATURES / source / "index.jsonl", encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    if r.get("split", "train") != split or r["frames"] > max_frames:
                        continue
                    r["text"] = " ".join(r["text"].split())
                    if not r["text"]:
                        continue
                    ids = encode(r["text"])
                    if int(out_lengths(np.int64(r["frames"]), strides)) < ctc_min_frames(ids):
                        self.dropped += 1
                        continue
                    r["source"], r["ids"] = source, ids
                    self.items.append(r)

    def hours(self, source=None):
        return sum(r["duration"] for r in self.items if source in (None, r["source"])) / 3600

    def feats(self, r):
        key = (r["source"], r["shard"])
        if key not in self.shards:
            path = FEATURES / r["source"] / f"shard_{r['shard']:04d}.npy"
            self.shards[key] = np.load(path, mmap_mode="r")
        return self.shards[key][r["offset"]: r["offset"] + r["frames"]]

    def collate(self, batch):
        """Pad to multiples of pad_frames / pad_labels so a compiled step sees few distinct shapes."""
        T = -(-max(r["frames"] for r in batch) // self.pad_frames) * self.pad_frames
        L = -(-max(len(r["ids"]) for r in batch) // self.pad_labels) * self.pad_labels
        feats = np.zeros((len(batch), T, 80), np.float32)
        targets = np.zeros((len(batch), L), np.int32)
        for i, r in enumerate(batch):
            feats[i, : r["frames"]] = self.feats(r)
            targets[i, : len(r["ids"])] = r["ids"]
        lengths = np.array([r["frames"] for r in batch], np.int32)
        tlens = np.array([len(r["ids"]) for r in batch], np.int32)
        return feats, lengths, targets, tlens, batch


def make_batches(items, frame_budget, max_batch=512, rng=None):
    """Sort by length, cut into batches with padded frames <= frame_budget, shuffle batches."""
    order = sorted(items, key=lambda r: r["frames"])
    batches, cur = [], []
    for r in order:
        if cur and (len(cur) + 1) * r["frames"] > frame_budget or len(cur) >= max_batch:
            batches.append(cur)
            cur = []
        cur.append(r)
    if cur:
        batches.append(cur)
    if rng is not None:
        rng.shuffle(batches)
    return batches


def epoch_items(corpus, mix, rng):
    """Resample items per source: weight 2.5 means every item twice plus half of them once more."""
    out = []
    by_source = {}
    for r in corpus.items:
        by_source.setdefault(r["source"], []).append(r)
    for source, items in by_source.items():
        w = mix.get(source, 1.0)
        whole, frac = int(w), w - int(w)
        out.extend(items * whole)
        out.extend(rng.sample(items, int(round(frac * len(items)))))
    return out


def train_stream(corpus, mix, frame_budget, seed=0, sortagrad_steps=0):
    """Endless shuffled batches; the first `sortagrad_steps` batches go shortest-first."""
    rng = random.Random(seed)
    if sortagrad_steps:
        yield from ((-1, b) for b in make_batches(corpus.items, frame_budget)[:sortagrad_steps])
    epoch = 0
    while True:
        for batch in make_batches(epoch_items(corpus, mix, rng), frame_budget, rng=rng):
            yield epoch, batch
        epoch += 1


def prefetch(gen, corpus, depth=4):
    """Collate batches on a background thread."""
    q = queue.Queue(maxsize=depth)

    def worker():
        for epoch, batch in gen:
            q.put((epoch, corpus.collate(batch)))
        q.put(None)

    threading.Thread(target=worker, daemon=True).start()
    while (item := q.get()) is not None:
        yield item
