"""Transcribe the Dutch leaderboard test sets with a baseline model.

Writes results/manifests/<name>/<config>.jsonl in the Open ASR Leaderboard
manifest format ({"audio_filepath", "duration", "time", "text", "pred_text"}),
so scripts/score.py can score it with the leaderboard's own normalizer.

    uv run python scripts/evaluate.py --backend whisper --model openai/whisper-tiny --name whisper-tiny
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ["fleurs_nl", "mcv_nl", "mls_nl"]
SR = 16_000


def load_manifest(config):
    with open(ROOT / "data" / "eval" / config / "manifest.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def load_audio(record):
    wav, sr = sf.read(ROOT / record["path"], dtype="float32")
    assert sr == SR
    return wav


class WhisperBackend:
    """Any Whisper-architecture checkpoint via transformers, greedy, language forced to Dutch."""

    def __init__(self, model_id, dtype="float32", batch_size=16):
        import torch
        from transformers import AutoProcessor, WhisperForConditionalGeneration

        self.torch = torch
        self.dtype = getattr(torch, dtype)
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = WhisperForConditionalGeneration.from_pretrained(model_id, dtype=self.dtype)
        self.model.to(self.device).eval()
        self.batch_size = batch_size
        self.params = sum(p.numel() for p in self.model.parameters())

    def run(self, records):
        preds, times = [], []
        for i in tqdm(range(0, len(records), self.batch_size), leave=False):
            batch = records[i : i + self.batch_size]
            wavs = [load_audio(r) for r in batch]
            start = time.perf_counter()
            inputs = self.processor(
                wavs, sampling_rate=SR, return_tensors="pt",
                padding="max_length", return_attention_mask=True,
            ).to(self.device, self.dtype)
            with self.torch.inference_mode():
                ids = self.model.generate(
                    **inputs, language="nl", task="transcribe", num_beams=1, do_sample=False,
                )
            text = self.processor.batch_decode(ids, skip_special_tokens=True)
            self.torch.mps.synchronize()
            elapsed = time.perf_counter() - start
            preds += text
            times += [elapsed / len(batch)] * len(batch)
        return preds, times


_vosk_model = None


def _vosk_init(path):
    global _vosk_model
    from vosk import Model, SetLogLevel

    SetLogLevel(-1)
    _vosk_model = Model(path)


def _vosk_one(path):
    from vosk import KaldiRecognizer

    wav, _ = sf.read(path, dtype="int16")
    start = time.perf_counter()
    rec = KaldiRecognizer(_vosk_model, SR)
    pcm = wav.tobytes()
    step = 8000 * 2
    for j in range(0, len(pcm), step):
        rec.AcceptWaveform(pcm[j : j + step])
    text = json.loads(rec.FinalResult())["text"]
    return text, time.perf_counter() - start


class VoskBackend:
    """Kaldi small model; one CPU core per clip, clips spread over worker processes."""

    def __init__(self, model_dir, workers=8):
        self.model_dir = str(ROOT / model_dir)
        self.workers = workers
        self.params = None

    def run(self, records):
        paths = [str(ROOT / r["path"]) for r in records]
        with ProcessPoolExecutor(self.workers, initializer=_vosk_init, initargs=(self.model_dir,)) as pool:
            out = list(tqdm(pool.map(_vosk_one, paths, chunksize=4), total=len(paths), leave=False))
        return [t for t, _ in out], [s for _, s in out]


class KrokoBackend:
    """Kroko community streaming Zipformer transducer (int8 ONNX) through sherpa-onnx.

    Mirrors Kroko's runtime: modified beam search with 4 paths, and enough trailing
    silence that the final 1.28 s chunk is decoded.
    """

    def __init__(self, model_dir, threads=4):
        import sherpa_onnx

        d = ROOT / model_dir
        self.rec = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(d / "tokens.txt"),
            encoder=str(d / "encoder.onnx"),
            decoder=str(d / "decoder.onnx"),
            joiner=str(d / "joiner.onnx"),
            num_threads=threads,
            sample_rate=SR,
            feature_dim=80,
            decoding_method="modified_beam_search",
            max_active_paths=4,
        )
        self.tail = np.zeros(int(2.0 * SR), dtype=np.float32)
        self.params = 149_000_000

    def run(self, records):
        preds, times = [], []
        for r in tqdm(records, leave=False):
            wav = load_audio(r)
            start = time.perf_counter()
            stream = self.rec.create_stream()
            stream.accept_waveform(SR, wav)
            stream.accept_waveform(SR, self.tail)
            stream.input_finished()
            while self.rec.is_ready(stream):
                self.rec.decode_stream(stream)
            text = self.rec.get_result(stream)
            times.append(time.perf_counter() - start)
            preds.append(text if isinstance(text, str) else text.text)
        return preds, times


class ParakeetBackend:
    """NVIDIA Parakeet TDT through parakeet-mlx, greedy, bf16."""

    def __init__(self, model_id):
        from parakeet_mlx import from_pretrained

        self.model = from_pretrained(model_id)
        self.params = None

    def run(self, records):
        preds, times = [], []
        for r in tqdm(records, leave=False):
            start = time.perf_counter()
            result = self.model.transcribe(str(ROOT / r["path"]))
            times.append(time.perf_counter() - start)
            preds.append(result.text)
        return preds, times


class StapesBackend:
    """Our MLX CTC model, greedy decoding, batched by length. `model` is a training run
    (runs/<name>, EMA weights) or a release prefix (weights/<name>)."""

    def __init__(self, model, batch_size=16, weights="ema"):
        import sys

        import mlx.core as mx

        sys.path.insert(0, str(ROOT / "src"))
        from stapes.features import log_mel
        from stapes.model import Config, SpeechModel, greedy_decode, load, num_params

        d = ROOT / model
        if d.is_dir():
            cfg = Config(**json.loads((d / "config.json").read_text())["model"])
            self.model = SpeechModel(cfg)
            self.model.load_weights(str(d / f"{weights}.safetensors"))
            self.model.eval()
        else:
            self.model, _ = load(d)
        self.mx, self.log_mel, self.decode = mx, log_mel, greedy_decode
        self.batch_size = batch_size
        self.params = num_params(self.model)

    def run(self, records):
        mx = self.mx
        order = sorted(range(len(records)), key=lambda i: records[i]["duration"])
        preds, times = [None] * len(records), [None] * len(records)
        for i in tqdm(range(0, len(order), self.batch_size), leave=False):
            idx = order[i : i + self.batch_size]
            wavs = [load_audio(records[j]) for j in idx]
            start = time.perf_counter()
            feats = [self.log_mel(w) for w in wavs]
            T = max(len(f) for f in feats)
            x = np.zeros((len(feats), T, feats[0].shape[1]), np.float32)
            for k, f in enumerate(feats):
                x[k, : len(f)] = f
            lengths = mx.array([len(f) for f in feats])
            logits, out_len = self.model(mx.array(x), lengths)
            text = self.decode(logits, out_len)
            elapsed = time.perf_counter() - start
            for k, j in enumerate(idx):
                preds[j], times[j] = text[k], elapsed / len(idx)
        return preds, times


def build(args):
    if args.backend == "stapes":
        return StapesBackend(args.model, batch_size=args.batch_size)
    if args.backend == "whisper":
        return WhisperBackend(args.model, dtype=args.dtype, batch_size=args.batch_size)
    if args.backend == "vosk":
        return VoskBackend(args.model)
    if args.backend == "kroko":
        return KrokoBackend(args.model)
    if args.backend == "parakeet":
        return ParakeetBackend(args.model)
    raise ValueError(args.backend)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", required=True, choices=["whisper", "vosk", "kroko", "parakeet", "stapes"])
    p.add_argument("--model", required=True, help="HF model id or local model dir")
    p.add_argument("--name", required=True, help="label used for the results folder")
    p.add_argument("--dtype", default="float32")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--configs", nargs="+", default=CONFIGS)
    p.add_argument("--limit", type=int, default=None, help="first N clips per config (smoke test)")
    args = p.parse_args()

    backend = build(args)
    out_dir = ROOT / "results" / "manifests" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"name": args.name, "backend": args.backend, "model": args.model,
            "dtype": args.dtype, "params": backend.params}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    for config in args.configs:
        records = load_manifest(config)[: args.limit]
        preds, times = backend.run(records)
        with open(out_dir / f"{config}.jsonl", "w", encoding="utf-8") as f:
            for r, pred, t in zip(records, preds, times):
                f.write(json.dumps({
                    "audio_filepath": r["file_name"] or f"sample_{r['id']}",
                    "duration": r["duration"],
                    "time": t,
                    "text": r["text"],
                    "pred_text": pred,
                }, ensure_ascii=False) + "\n")
        audio = sum(r["duration"] for r in records)
        print(f"{args.name} {config}: {len(records)} clips, RTFx {audio / sum(times):.1f}")


if __name__ == "__main__":
    main()
