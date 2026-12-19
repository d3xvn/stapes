"""Export the Open ASR Leaderboard Dutch test sets to local 16 kHz FLAC + manifest.

Output: data/eval/<config>/audio/<idx>.flac and data/eval/<config>/manifest.jsonl
with one {"id", "path", "duration", "text", "file_name"} record per clip.
"""

import io
import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from datasets import Audio, load_dataset
from tqdm import tqdm

DATASET = "hf-audio/open-asr-leaderboard-multilingual-datasets"
CONFIGS = ["fleurs_nl", "mcv_nl", "mls_nl"]
SR = 16_000
ROOT = Path(__file__).resolve().parents[1] / "data" / "eval"


def decode(audio: dict) -> np.ndarray:
    raw = audio["bytes"]
    if raw is None:
        wav, sr = librosa.load(audio["path"], sr=None, mono=True)
    else:
        try:
            wav, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
            wav = wav.mean(axis=1)
        except sf.LibsndfileError:
            wav, sr = librosa.load(io.BytesIO(raw), sr=None, mono=True)
    if sr != SR:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=SR)
    return wav.astype(np.float32)


def main():
    for config in CONFIGS:
        out = ROOT / config
        (out / "audio").mkdir(parents=True, exist_ok=True)
        ds = load_dataset(DATASET, config, split="test").cast_column("audio", Audio(decode=False))
        records = []
        for i, ex in enumerate(tqdm(ds, desc=config)):
            wav = decode(ex["audio"])
            path = out / "audio" / f"{i:05d}.flac"
            sf.write(path, wav, SR)
            records.append({
                "id": i,
                "path": str(path.relative_to(ROOT.parents[1])),
                "duration": len(wav) / SR,
                "text": ex["text"],
                "file_name": ex.get("file_name") or ex["audio"].get("path"),
            })
        with open(out / "manifest.jsonl", "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        hours = sum(r["duration"] for r in records) / 3600
        print(f"{config}: {len(records)} clips, {hours:.2f} h")


if __name__ == "__main__":
    main()
