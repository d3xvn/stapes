---
license: mit
language:
  - nl
library_name: mlx
pipeline_tag: automatic-speech-recognition
datasets:
  - facebook/multilingual_librispeech
  - espnet/yodas-granary
  - facebook/voxpopuli
  - google/fleurs
tags:
  - speech-recognition
  - asr
  - dutch
  - ctc
  - conformer
  - mlx
---

# stapes-nl

A **9.3M-parameter** Dutch speech recognizer. On the Dutch track of the
[Open ASR Leaderboard](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard) it averages
**18.3% WER** with a 25 MB word language model, ahead of Vosk's small Dutch model (29.9%),
Whisper base (34.4%) and the Whisper tiny fine-tunes. Whisper small, at 26 times the size,
averages 16.3%.

Trained from scratch on a single MacBook (M4 Pro) in 7 hours 17 minutes, on 2,302 hours of Dutch
speech.

**Code, training and evaluation: [github.com/d3xvn/stapes](https://github.com/d3xvn/stapes)**

## Files

| File | Contents |
|---|---|
| `stapes-nl-9m.safetensors`, `stapes-nl-9m.json` | The acoustic model in float16 (18.6 MB), with its config, alphabet and front-end settings |
| `stapes-nl-lm.bin`, `stapes-nl-lm.vocab.txt` | 3-gram KenLM word LM (24.9 MB) and its 100K-word vocabulary, for beam search |
| `stapes-nl-lm.web.safetensors` | The same LM re-packed for the browser demo (25.8 MB) |

## Results

Word error rate, leaderboard normalizer, equal average over the three sets.

| Model | Size | FLEURS | MCV | MLS | Avg |
|---|---|---|---|---|---|
| whisper-small | 242M | 16.27 | 16.09 | 16.44 | 16.27 |
| **stapes-nl + LM** | **9.3M + 25 MB LM** | **21.98** | **18.46** | **14.46** | **18.30** |
| **stapes-nl** | **9.3M** | 33.58 | 27.52 | 19.06 | 26.72 |
| vosk-model-small-nl-0.22 | 66 MB | 37.37 | 24.88 | 27.54 | 29.93 |
| whisper-base | 73M | 37.51 | 37.13 | 28.40 | 34.35 |
| whisper-tiny | 38M | 52.26 | 54.43 | 41.60 | 49.43 |

The GitHub README has the full table, including the large models, and how the test sets were
kept out of training.

## Model

A Conformer-style CTC encoder over characters: 80-bin log-mel input, a two-layer convolutional
stem to 33 frames per second, 10 blocks of width 240 (RoPE attention with QK-norm, a depthwise
convolution module, SwiGLU), and a linear head over blank, space and 44 letters. It outputs the
leaderboard's normalized text: lowercase, no punctuation, numbers written out.

## Usage

Requires macOS on Apple silicon (MLX).

```bash
git clone https://github.com/d3xvn/stapes && cd stapes
uv sync --extra lm
uv run transcribe.py speech.wav --lm
```

## License

Model weights: MIT. The LM is built partly from Wikipedia text and is shared under CC BY-SA 4.0.
