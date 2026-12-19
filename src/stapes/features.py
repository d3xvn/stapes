"""Audio front end: 16 kHz mono -> 80-bin log-mel, 25 ms window, 10 ms hop.

Kept to plain numpy (Hann window, |rfft|^2, Slaney mel filterbank, natural log) so the
browser port can reproduce it exactly. No centering: frame t covers samples
[160 t, 160 t + 400).
"""

import io

import librosa
import numpy as np
import soundfile as sf

SR = 16_000
N_FFT = 512
WIN = 400
HOP = 160
N_MELS = 80
FMIN, FMAX = 20.0, 7600.0
LOG_FLOOR = 1e-6

_WINDOW = np.hanning(WIN + 1)[:-1].astype(np.float32)
_MEL = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=FMIN, fmax=FMAX).astype(np.float32)


def log_mel(wav: np.ndarray) -> np.ndarray:
    """(samples,) float32 in [-1, 1] -> (frames, 80) float32."""
    if len(wav) < WIN:
        wav = np.pad(wav, (0, WIN - len(wav)))
    n = 1 + (len(wav) - WIN) // HOP
    idx = np.arange(WIN)[None, :] + HOP * np.arange(n)[:, None]
    frames = wav[idx] * _WINDOW
    power = np.abs(np.fft.rfft(frames, n=N_FFT, axis=1)) ** 2
    return np.log(power.astype(np.float32) @ _MEL.T + LOG_FLOOR)


def decode(data, sr_hint=None) -> np.ndarray:
    """Encoded audio bytes (wav/flac/ogg/opus/mp3) or a path -> 16 kHz mono float32."""
    src = io.BytesIO(data) if isinstance(data, (bytes, bytearray)) else data
    try:
        wav, sr = sf.read(src, dtype="float32", always_2d=True)
        wav = wav.mean(axis=1)
    except sf.LibsndfileError:
        if isinstance(src, io.BytesIO):
            src.seek(0)
        wav, sr = librosa.load(src, sr=None, mono=True)
    if sr != SR:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=SR)
    return np.ascontiguousarray(wav, dtype=np.float32)
