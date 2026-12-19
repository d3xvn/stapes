"""Beam-search decoding with a KenLM word LM, tuned on dev, applied to the leaderboard sets.

    uv run python scripts/decode_lm.py logits --run v1_9m          # cache log-probs (MLX)
    uv run python scripts/decode_lm.py decode --run v1_9m --lm 4g   # tune on dev, decode test

The decode step never imports MLX, so it can fork worker processes for pyctcdecode.
Writes results/manifests/stapes-<run>+<lm>/ in the leaderboard format, with the LM's size
recorded so scripts/score.py can report acoustic model plus LM.
"""

import argparse
import json
import multiprocessing as mp
import pickle
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

CONFIGS = ["fleurs_nl", "mcv_nl", "mls_nl"]
ALPHAS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9]
BETAS = [-1.0, 0.0, 1.0, 2.0, 3.0]


def cache_path(run, split):
    return ROOT / "runs" / run / "logits" / f"{split}.pkl"


def logits(args):
    import mlx.core as mx
    import soundfile as sf

    from stapes.data import Corpus, make_batches
    from stapes.features import log_mel
    from stapes.model import Config, SpeechModel

    mx.set_cache_limit(1 << 30)
    run = ROOT / "runs" / args.run
    model = SpeechModel(Config(**json.loads((run / "config.json").read_text())["model"]))
    model.load_weights(str(run / "ema.safetensors"))
    (run / "logits").mkdir(exist_ok=True)

    def forward(feats_list):
        T = max(len(f) for f in feats_list)
        x = np.zeros((len(feats_list), T, 80), np.float32)
        for i, f in enumerate(feats_list):
            x[i, : len(f)] = f
        start = time.perf_counter()
        out, out_len = model(mx.array(x), mx.array([len(f) for f in feats_list]))
        lp = out - mx.logsumexp(out, axis=-1, keepdims=True)
        mx.eval(lp)
        elapsed = time.perf_counter() - start
        lp, out_len = np.array(lp), out_len.tolist()
        return [lp[i, : out_len[i]].astype(np.float16) for i in range(len(feats_list))], elapsed

    sources = [p.parent.name for p in (ROOT / "data" / "features").glob("*/index.jsonl")]
    dev = Corpus(sorted(sources), "dev", 3000)
    rng = random.Random(0)
    by_source = {}
    for r in dev.items:
        by_source.setdefault(r["source"], []).append(r)
    items = [r for rs in by_source.values() for r in rng.sample(rs, min(len(rs), args.dev_per_source))]
    records = []
    for batch in make_batches(items, 30000):
        lps, _ = forward([np.asarray(dev.feats(r), np.float32) for r in batch])
        records += [{"source": r["source"], "text": r["text"], "lp": lp} for r, lp in zip(batch, lps)]
    pickle.dump(records, open(cache_path(args.run, "dev"), "wb"))
    print(f"dev: {len(records)} utterances", flush=True)

    for config in CONFIGS:
        rows = [json.loads(line) for line in open(ROOT / "data/eval" / config / "manifest.jsonl", encoding="utf-8")]
        order = sorted(range(len(rows)), key=lambda i: rows[i]["duration"])
        out = [None] * len(rows)
        for k in range(0, len(order), 16):
            idx = order[k : k + 16]
            feats = []
            t0 = time.perf_counter()
            for i in idx:
                wav, _ = sf.read(ROOT / rows[i]["path"], dtype="float32")
                feats.append(log_mel(wav))
            feat_s = time.perf_counter() - t0
            lps, elapsed = forward(feats)
            for i, lp in zip(idx, lps):
                out[i] = {**rows[i], "lp": lp, "time": (elapsed + feat_s) / len(idx)}
        pickle.dump(out, open(cache_path(args.run, config), "wb"))
        print(f"{config}: {len(out)} clips", flush=True)


_decoder = None


def _decode_one(args):
    lp, beam = args
    return _decoder.decode(lp.astype(np.float32), beam_width=beam)


def make_decoder(lm, alpha, beta):
    from pyctcdecode import build_ctcdecoder

    from stapes.text import ALPHABET

    vocab = (ROOT / "data/lm" / f"{lm}.vocab.txt").read_text(encoding="utf-8").split()
    return build_ctcdecoder([""] + ALPHABET, kenlm_model_path=str(ROOT / "data/lm" / f"{lm}.bin"),
                            unigrams=vocab, alpha=alpha, beta=beta)


def decode_all(lps, beam, workers):
    with mp.get_context("fork").Pool(workers) as pool:
        return pool.map(_decode_one, [(lp, beam) for lp in lps], chunksize=8)


def wer_by_source(records, hyps):
    import jiwer

    out = {}
    for s in sorted({r["source"] for r in records}):
        idx = [i for i, r in enumerate(records) if r["source"] == s]
        out[s] = 100 * jiwer.wer([records[i]["text"] for i in idx], [hyps[i] or "-" for i in idx])
    return out


def decode(args):
    global _decoder
    dev = pickle.load(open(cache_path(args.run, "dev"), "rb"))
    lps = [r["lp"] for r in dev]
    results = []
    for alpha in ALPHAS:
        for beta in BETAS:
            _decoder = make_decoder(args.lm, alpha, beta)
            w = wer_by_source(dev, decode_all(lps, args.tune_beam, args.workers))
            avg = sum(w.values()) / len(w)
            results.append((avg, alpha, beta, w))
            print(f"alpha {alpha} beta {beta}: dev avg {avg:.2f} " + " ".join(f"{k} {v:.1f}" for k, v in w.items()),
                  flush=True)
    greedy = wer_by_source(dev, [_greedy(r["lp"]) for r in dev])
    best = min(results)
    print(f"greedy dev avg {sum(greedy.values()) / len(greedy):.2f}; best alpha {best[1]} beta {best[2]} "
          f"dev avg {best[0]:.2f}", flush=True)

    _decoder = make_decoder(args.lm, best[1], best[2])
    name = f"stapes-{args.run}+{args.lm}"
    out_dir = ROOT / "results" / "manifests" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    run_cfg = json.loads((ROOT / "runs" / args.run / "config.json").read_text())
    params = json.loads((ROOT / "results/manifests" / f"stapes-{args.run}" / "meta.json").read_text())["params"]
    lm_mb = (ROOT / "data/lm" / f"{args.lm}.bin").stat().st_size / 1e6
    meta = {"name": name, "backend": "stapes+kenlm", "model": f"runs/{args.run}", "params": params,
            "lm": args.lm, "lm_mb": round(lm_mb, 1), "model_mb_fp16": round(params * 2 / 1e6, 1),
            "alpha": best[1], "beta": best[2], "beam": args.beam, "model_config": run_cfg["model"]}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    for config in CONFIGS:
        rows = pickle.load(open(cache_path(args.run, config), "rb"))
        t0 = time.perf_counter()
        hyps = decode_all([r["lp"] for r in rows], args.beam, args.workers)
        per_clip = (time.perf_counter() - t0) * args.workers / len(rows)
        with open(out_dir / f"{config}.jsonl", "w", encoding="utf-8") as f:
            for r, h in zip(rows, hyps):
                f.write(json.dumps({"audio_filepath": r["file_name"] or f"sample_{r['id']}", "duration": r["duration"],
                                    "time": r["time"] + per_clip, "text": r["text"], "pred_text": h},
                                   ensure_ascii=False) + "\n")
        print(f"{config}: decoded {len(rows)} clips", flush=True)


def _greedy(lp):
    from stapes.text import ALPHABET

    ids = lp.argmax(-1)
    chars, prev = [], 0
    for i in ids:
        if i != prev and i != 0:
            chars.append(ALPHABET[i - 1])
        prev = i
    return " ".join("".join(chars).split())


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("logits")
    a.add_argument("--run", required=True)
    a.add_argument("--dev_per_source", type=int, default=400)
    d = sub.add_parser("decode")
    d.add_argument("--run", required=True)
    d.add_argument("--lm", required=True)
    d.add_argument("--beam", type=int, default=64)
    d.add_argument("--tune_beam", type=int, default=24)
    d.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    logits(args) if args.cmd == "logits" else decode(args)


if __name__ == "__main__":
    main()
