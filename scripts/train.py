"""Train the CTC model on prepared feature shards.

    uv run python scripts/train.py --name v0 --sources voxpopuli fleurs cv mls --steps 60000

Writes runs/<name>/{config.json, log.jsonl, model.safetensors, ema.safetensors, opt.safetensors}.
"""

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import jiwer
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_map, tree_unflatten

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stapes.ctc import ctc_loss  # noqa: E402
from stapes.data import Corpus, make_batches, prefetch, train_stream  # noqa: E402
from stapes.model import Config, SpeechModel, greedy_decode, num_params  # noqa: E402


def spec_augment(B, T, lengths, args):
    """Multiplicative (B, T, 80) mask: freq masks of width <= F, time masks of width <= p * length."""
    f = mx.arange(80)[None, None, :]
    t = mx.arange(T)[None, :, None]
    keep = mx.ones((B, T, 80), dtype=mx.bool_)
    for _ in range(args.freq_masks):
        w = mx.random.randint(0, args.freq_width + 1, (B, 1, 1))
        s = (mx.random.uniform(shape=(B, 1, 1)) * (80 - w)).astype(mx.int32)
        keep = keep & ~((f >= s) & (f < s + w))
    L = lengths[:, None, None].astype(mx.float32)
    for _ in range(args.time_masks):
        w = (mx.random.uniform(shape=(B, 1, 1)) * args.time_width * L).astype(mx.int32)
        s = (mx.random.uniform(shape=(B, 1, 1)) * (L - w)).astype(mx.int32)
        keep = keep & ~((t >= s) & (t < s + w))
    return keep.astype(mx.float32)


def is_muon(path, w):
    return w.ndim == 2 and path.endswith("weight") and (path.startswith("blocks.") or path == "stem.proj.weight")


def schedule(peak, warmup, total, floor=0.02):
    return optim.join_schedules(
        [optim.linear_schedule(peak * 1e-3, peak, warmup), optim.cosine_decay(peak, total - warmup, peak * floor)],
        [warmup],
    )


def evaluate(model, corpus, frame_budget):
    refs, hyps, sources = [], [], []
    for batch in make_batches(corpus.items, frame_budget):
        feats, lengths, _, _, items = corpus.collate(batch)
        logits, out_len = model(mx.array(feats), mx.array(lengths))
        hyps += greedy_decode(logits, out_len)
        refs += [r["text"] for r in items]
        sources += [r["source"] for r in items]
    out = {}
    for s in sorted(set(sources)):
        idx = [i for i, x in enumerate(sources) if x == s]
        r, h = [refs[i] for i in idx], [hyps[i] or "-" for i in idx]
        out[f"wer_{s}"] = round(100 * jiwer.wer(r, h), 2)
        out[f"cer_{s}"] = round(100 * jiwer.cer(r, h), 2)
    return out, list(zip(refs[:3], hyps[:3]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--sources", nargs="+", default=["voxpopuli", "fleurs", "cv", "mls"])
    p.add_argument("--mix", default="", help="source=weight,... epoch resampling weights")
    p.add_argument("--steps", type=int, default=60000)
    p.add_argument("--warmup", type=int, default=2000)
    p.add_argument("--frame_budget", type=int, default=60000, help="padded input frames per batch (100/s)")
    p.add_argument("--max_frames", type=int, default=2000)
    p.add_argument("--muon_lr", type=float, default=0.02, help="0 puts every weight on AdamW")
    p.add_argument("--sortagrad", type=int, default=0, help="first N batches shortest-first")
    p.add_argument("--adam_lr", type=float, default=2e-3)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--ema", type=float, default=0.9995)
    p.add_argument("--inter_weight", type=float, default=0.3)
    p.add_argument("--freq_masks", type=int, default=2)
    p.add_argument("--freq_width", type=int, default=15)
    p.add_argument("--time_masks", type=int, default=5)
    p.add_argument("--time_width", type=float, default=0.04)
    p.add_argument("--dim", type=int, default=192)
    p.add_argument("--layers", type=int, default=10)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--ff", type=int, default=512)
    p.add_argument("--time_strides", type=int, nargs=2, default=[2, 2], help="stem time strides; 3 1 = 33 fps")
    p.add_argument("--rate_bias", type=int, default=0, help="speaking-rate-aware attention bias")
    p.add_argument("--rate_weight", type=float, default=0.1, help="weight of the character-count loss")
    p.add_argument("--eval_every", type=int, default=2000)
    p.add_argument("--dev_per_source", type=int, default=1000, help="dev utterances sampled per source")
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--init", default="", help="start from runs/<init>/ema.safetensors (fresh optimizer)")
    p.add_argument("--compile", type=int, default=1)
    p.add_argument("--mem_gb", type=float, default=16, help="MLX memory limit")
    p.add_argument("--cache_gb", type=float, default=2, help="MLX buffer cache limit")
    p.add_argument("--pad_to", type=int, default=64, help="pad batch frames to a multiple, bounding compiled shapes")
    args = p.parse_args()

    # Without a cache limit MLX keeps freed buffers for every batch shape and can fill all of RAM.
    mx.set_memory_limit(int(args.mem_gb * 2**30))
    mx.set_cache_limit(int(args.cache_gb * 2**30))
    run = ROOT / "runs" / args.name
    run.mkdir(parents=True, exist_ok=True)
    mx.random.seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    cfg = Config(dim=args.dim, layers=args.layers, heads=args.heads, ff=args.ff, inter_layer=args.layers // 2,
                 time_strides=tuple(args.time_strides), rate_bias=bool(args.rate_bias))
    model = SpeechModel(cfg)
    (run / "config.json").write_text(json.dumps({"model": cfg.to_dict(), "train": vars(args)}, indent=2) + "\n")

    train = Corpus(args.sources, "train", args.max_frames, pad_frames=args.pad_to, pad_labels=32,
                   strides=cfg.time_strides)
    dev = Corpus(args.sources, "dev", 3000, strides=cfg.time_strides)
    if args.dev_per_source:
        rng = random.Random(0)
        by_source = {}
        for r in dev.items:
            by_source.setdefault(r["source"], []).append(r)
        dev.items = [r for items in by_source.values()
                     for r in rng.sample(items, min(len(items), args.dev_per_source))]
    mix = {k: float(v) for k, v in (kv.split("=") for kv in args.mix.split(",") if kv)}
    print(f"params {num_params(model):,}  train {train.hours():.1f} h ({len(train.items):,} utts, "
          f"{train.dropped} too fast)  dev {dev.hours():.1f} h", flush=True)
    for s in args.sources:
        print(f"  {s}: train {train.hours(s):.1f} h  dev {dev.hours(s):.1f} h  weight {mix.get(s, 1.0)}", flush=True)

    muon_filter = is_muon if args.muon_lr > 0 else (lambda path, w: False)
    opt = optim.MultiOptimizer(
        [optim.Muon(schedule(max(args.muon_lr, 1e-9), args.warmup, args.steps), weight_decay=args.weight_decay),
         optim.AdamW(schedule(args.adam_lr, args.warmup, args.steps), betas=[0.9, 0.98],
                     weight_decay=args.weight_decay)],
        [muon_filter],
    )

    step = 0
    if args.init:
        model.load_weights(str(ROOT / "runs" / args.init / "ema.safetensors"))
    opt.init(model.trainable_parameters())
    if args.resume and (run / "model.safetensors").exists():
        model.load_weights(str(run / "model.safetensors"))
        opt.state = tree_unflatten(list(mx.load(str(run / "opt.safetensors")).items()))
        step = json.loads((run / "state.json").read_text())["step"]
    ema = tree_map(lambda x: mx.array(x), model.parameters())
    if args.resume and (run / "ema.safetensors").exists():
        ema = tree_unflatten(list(mx.load(str(run / "ema.safetensors")).items()))

    def loss_fn(m, feats, lengths, targets, tlens, aug):
        logits, inter, out_len, char_count = m(feats, lengths, return_inter=True, aug=aug)
        n = tlens.sum()
        loss = ctc_loss(logits, out_len, targets, tlens).sum() / n
        inter_loss = ctc_loss(inter, out_len, targets, tlens).sum() / n
        total = (1 - args.inter_weight) * loss + args.inter_weight * inter_loss
        if char_count is not None:
            total = total + args.rate_weight * (((char_count - tlens) / tlens) ** 2).mean()
        return total, (loss, inter_loss)

    grad_fn = nn.value_and_grad(model, loss_fn)

    def step_fn(feats, lengths, targets, tlens):
        aug = spec_augment(feats.shape[0], feats.shape[1], lengths, args)
        (_, (main_loss, inter_loss)), grads = grad_fn(model, feats, lengths, targets, tlens, aug)
        grads, gnorm = optim.clip_grad_norm(grads, args.clip)
        opt.update(model, grads)
        return main_loss, inter_loss, gnorm

    def ema_fn(ema, params, d):
        return tree_map(lambda e, w: d * e + (1 - d) * w, ema, params)

    if args.compile:
        # The optimizer's sub-states are listed directly: MultiOptimizer.state builds a new wrapper per access.
        state = [model.state, *(o.state for o in opt.optimizers), mx.random.state]
        step_fn = mx.compile(step_fn, inputs=state, outputs=state)
        ema_fn = mx.compile(ema_fn)

    def save():
        model.save_weights(str(run / "model.safetensors"))
        mx.save_safetensors(str(run / "ema.safetensors"), dict(tree_flatten(ema)))
        mx.save_safetensors(str(run / "opt.safetensors"), dict(tree_flatten(opt.state)))
        (run / "state.json").write_text(json.dumps({"step": step}) + "\n")

    def run_eval():
        live = model.parameters()
        model.update(ema)
        metrics, samples = evaluate(model, dev, args.frame_budget)
        model.update(live)
        rec = {"step": step, "eval": metrics}
        print(json.dumps(rec), flush=True)
        for ref, hyp in samples:
            print(f"   ref: {ref}\n   hyp: {hyp}", flush=True)
        with open(run / "log.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")

    log = open(run / "log.jsonl", "a")
    sortagrad = 0 if step else args.sortagrad
    stream = prefetch(train_stream(train, mix, args.frame_budget, seed=args.seed + step,
                                   sortagrad_steps=sortagrad), train)
    t0, audio_s, acc, hours_seen = time.perf_counter(), 0.0, [], 0.0
    for epoch, (feats, lengths, targets, tlens, _) in stream:
        if step >= args.steps:
            break
        feats, lengths = mx.array(feats), mx.array(lengths)
        targets, tlens = mx.array(targets), mx.array(tlens)
        main_loss, inter_loss, gnorm = step_fn(feats, lengths, targets, tlens)
        ema = ema_fn(ema, model.parameters(), mx.array(min(args.ema, (1 + step) / (10 + step))))
        mx.eval(model.parameters(), opt.state, ema, main_loss, inter_loss, gnorm)
        step += 1
        batch_s = float(lengths.sum().item()) / 100
        audio_s += batch_s
        hours_seen += batch_s / 3600
        acc.append((main_loss.item(), inter_loss.item(), gnorm.item()))
        if not all(math.isfinite(x) for x in acc[-1]):
            print("non-finite loss, stopping", acc[-1], flush=True)
            break
        if step % args.log_every == 0:
            dt = time.perf_counter() - t0
            a = np.mean(acc, axis=0)
            rec = {"step": step, "epoch": epoch, "loss": round(a[0], 4), "inter": round(a[1], 4),
                   "gnorm": round(a[2], 3), "lr": round(opt.optimizers[1].learning_rate.item(), 6),
                   "audio_per_s": round(audio_s / dt), "hours_seen": round(hours_seen, 1),
                   "peak_gb": round(mx.get_peak_memory() / 2**30, 1)}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            t0, audio_s, acc = time.perf_counter(), 0.0, []
        if step % args.eval_every == 0:
            save()
            run_eval()
    if step % args.eval_every:
        save()
        run_eval()


if __name__ == "__main__":
    main()
