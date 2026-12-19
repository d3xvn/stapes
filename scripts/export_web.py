"""Convert the 3-gram ARPA LM into a compact file the browser demo can query directly.

    uv run python scripts/build_lm.py lm --name 3g_v100k_y --order 3 --vocab 100000 --prune 0 2 4 --keep_arpa
    uv run python scripts/export_web.py --arpa data/lm/3g_v100k_y.arpa --out weights/stapes-nl-lm.web.safetensors

A safetensors file (so it needs no new parser format) holding a backoff trie:
  vocab          U8   words in id order, joined by "\n" (ids follow the ARPA's unigram order)
  uni_prob/bo    F32  log10 probability and backoff per word, unquantized
  bi_start       U32  bigrams with first word w live at [bi_start[w], bi_start[w + 1])
  bi_word        U32  second word ids, sorted within each first word, packed 17 bits apiece
  bi_prob/bo     U8   codes into bi_prob_q / bi_bo_q (F32, 256 entries; bo code 0 is exactly 0)
  ctx_bigram     U32  sorted indices of the bigrams that have trigrams
  ctx_start      U32  their trigrams live at [ctx_start[i], ctx_start[i + 1])
  tri_word       U32  third word ids, sorted within each context, packed 17 bits apiece
  tri_prob       U8   codes into tri_prob_q
Probabilities and backoffs above unigrams are quantized to 8 bits, like KenLM's -q 8 -b 8.
"""

import argparse
import json
import struct
from pathlib import Path

import numpy as np

BITS = 17


def read_arpa(path):
    sections = {1: [], 2: [], 3: []}
    order = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("\\") and line.endswith("-grams:"):
                order = int(line[1:-7])
                continue
            if line.startswith("\\end\\"):
                break
            if order and line:
                parts = line.split("\t")
                sections[order].append((float(parts[0]), parts[1].split(" "), float(parts[2]) if len(parts) > 2 else 0.0))
    return sections


QBITS = 8


def codebook(values, reserve_zero=False):
    """2^QBITS centers of equal-population bins (code 0 reserved for exact zero if asked), and codes."""
    dtype = np.uint8 if QBITS == 8 else np.uint16
    size = 1 << QBITS
    values = np.asarray(values, np.float64)
    codes = np.zeros(len(values), dtype)
    mask = values != 0 if reserve_zero else np.ones(len(values), bool)
    n_bins = size - 1 if reserve_zero else size
    v = values[mask]
    order = np.argsort(v, kind="stable")
    bins = np.array_split(order, n_bins)
    centers = np.zeros(size, np.float32)
    sub = np.zeros(len(v), dtype)
    for b, idx in enumerate(bins):
        if len(idx):
            centers[b + (1 if reserve_zero else 0)] = v[idx].mean()
            sub[idx] = b + (1 if reserve_zero else 0)
    codes[mask] = sub
    return centers, codes


def pack(ids):
    ids = np.asarray(ids, np.uint64)
    n = len(ids)
    words = np.zeros((n * BITS + 31) // 32 + 1, np.uint64)
    bit = np.arange(n, dtype=np.uint64) * BITS
    w, off = bit // 32, bit % 32
    np.add.at(words, w, (ids << off) & 0xFFFFFFFF)
    np.add.at(words, w + 1, ids >> (32 - off))
    return words.astype(np.uint32)


def write_safetensors(path, tensors, metadata):
    header, blobs, offset = {"__metadata__": metadata}, [], 0
    for name, arr in tensors.items():
        dtype = {np.uint8: "U8", np.uint16: "U16", np.uint32: "U32", np.float32: "F32"}[arr.dtype.type]
        data = np.ascontiguousarray(arr).tobytes()
        header[name] = {"dtype": dtype, "shape": list(arr.shape), "data_offsets": [offset, offset + len(data)]}
        blobs.append(data)
        offset += len(data)
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)) + raw)
        for b in blobs:
            f.write(b)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arpa", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--qbits", type=int, default=8, choices=[8, 16])
    args = p.parse_args()
    global QBITS
    QBITS = args.qbits

    s = read_arpa(args.arpa)
    words = [w[0] for _, w, _ in s[1]]
    wid = {w: i for i, w in enumerate(words)}
    assert len(words) < 1 << BITS
    uni_prob = np.array([lp for lp, _, _ in s[1]], np.float32)
    uni_bo = np.array([bo for _, _, bo in s[1]], np.float32)

    bi = sorted((wid[a], wid[b], lp, bo) for lp, (a, b), bo in s[2])
    bi_w1 = np.array([x[0] for x in bi], np.int64)
    bi_start = np.searchsorted(bi_w1, np.arange(len(words) + 1)).astype(np.uint32)
    bi_index = {(x[0], x[1]): i for i, x in enumerate(bi)}
    bi_prob_q, bi_prob = codebook([x[2] for x in bi])
    bi_bo_q, bi_bo = codebook([x[3] for x in bi], reserve_zero=True)

    tri = sorted((bi_index[(wid[a], wid[b])], wid[c], lp) for lp, (a, b, c), _ in s[3])
    tri_ctx = np.array([x[0] for x in tri], np.int64)
    ctx_bigram, ctx_first = np.unique(tri_ctx, return_index=True)
    ctx_start = np.append(ctx_first, len(tri)).astype(np.uint32)
    tri_prob_q, tri_prob = codebook([x[2] for x in tri])

    tensors = {
        "vocab": np.frombuffer("\n".join(words).encode("utf-8"), np.uint8),
        "uni_prob": uni_prob, "uni_bo": uni_bo,
        "bi_start": bi_start, "bi_word": pack([x[1] for x in bi]),
        "bi_prob": bi_prob, "bi_bo": bi_bo, "bi_prob_q": bi_prob_q, "bi_bo_q": bi_bo_q,
        "ctx_bigram": ctx_bigram.astype(np.uint32), "ctx_start": ctx_start,
        "tri_word": pack([x[1] for x in tri]), "tri_prob": tri_prob, "tri_prob_q": tri_prob_q,
    }
    meta = {"order": "3", "bits": str(BITS), "words": str(len(words)), "bigrams": str(len(bi)),
            "trigrams": str(len(tri))}
    write_safetensors(args.out, tensors, meta)
    print(f"{args.out}: {Path(args.out).stat().st_size / 1e6:.1f} MB, {len(words):,} words, "
          f"{len(bi):,} bigrams, {len(tri):,} trigrams")


if __name__ == "__main__":
    main()
