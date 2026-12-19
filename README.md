# Stapes

**stapes-nl** is a **9.3M-parameter** Dutch speech recognizer trained from scratch on a single
MacBook. On the Dutch track of the [Open ASR Leaderboard](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard)
(FLEURS, Common Voice and Multilingual LibriSpeech) it averages **18.3% WER** with a 25 MB word
language model, ahead of Vosk's small Dutch model (29.9%), Whisper base (34.4%) and every
Whisper tiny fine-tune we could find. Whisper small, at 26 times the size, averages 16.3%.

**Weights: [huggingface.co/d3xvn/stapes-nl](https://huggingface.co/d3xvn/stapes-nl)**, also in
[`weights/`](weights).

The stapes is the smallest bone in the human body, and the last link between the eardrum and the
inner ear. The `-nl` leaves room for other languages.

## Results

Word error rate on the three Dutch leaderboard test sets, scored with the leaderboard's own
normalizer and averaged equally across the sets. Every model was run on the same machine with the
same scorer; Whisper large-v3-turbo's numbers match its published ones.

| Model | Size | FLEURS | MCV | MLS | Avg WER | Speed (RTFx) |
|---|---|---|---|---|---|---|
| whisper-large-v3-turbo | 809M | 5.01 | 7.07 | 4.95 | 5.68 | 19 |
| parakeet-tdt-0.6b-v3 | 600M | 6.74 | 5.63 | 11.20 | 7.86 | 10 |
| kroko-nl-64L | 149 MB | 8.64 | 6.13 | 11.29 | 8.69 | 49 |
| whisper-small | 242M | 16.27 | 16.09 | 16.44 | 16.27 | 40 |
| **stapes-nl + LM** | **9.3M + 25 MB LM** | **21.98** | **18.46** | **14.46** | **18.30** | **391** |
| **stapes-nl** | **9.3M** | 33.58 | 27.52 | 19.06 | 26.72 | 1,381 |
| vosk-model-small-nl-0.22 | 66 MB | 37.37 | 24.88 | 27.54 | 29.93 | 5 |
| whisper-base | 73M | 37.51 | 37.13 | 28.40 | 34.35 | 156 |
| whisper-tiny-nl (yuriyvnv) | 38M | 41.74 | 36.13 | 33.06 | 36.98 | 193 |
| whisper-tiny-nl (lokaalhub) | 38M | 44.85 | 31.59 | 35.68 | 37.37 | 210 |
| whisper-tiny | 38M | 52.26 | 54.43 | 41.60 | 49.43 | 288 |

RTFx is seconds of audio transcribed per second on an M4 Pro: MLX on the GPU for Stapes and
Whisper, CPU for Vosk and Kroko. The LM row's beam search runs on one CPU core per clip. Sizes are
parameter counts where they're published and disk size otherwise.

- On MLS, read audiobooks, stapes-nl with its LM beats Whisper small (14.5 against 16.4).
- Without the LM, the 9.3M model alone still beats Vosk small, Whisper base and the Whisper tiny
  fine-tunes.
- FLEURS is its weakest set: read Wikipedia sentences full of names and rare words, which is hard
  for a character model with a 100K-word vocabulary.
- The large models are still 2–3× more accurate, at 15–90× the size.
- [murmel-flash-m-v5](https://github.com/The-AI-Factory/murmel-flash-dutch-stt), a 128M-parameter
  Dutch model, reports 8.7% averaged over FLEURS, Common Voice 17, MLS and VoxPopuli. It's gated
  and we haven't run it, so it's not in the table.

Per-clip predictions for every row are in [`results/manifests`](results/manifests), and the table
is rebuilt from them by [`scripts/score.py`](scripts/score.py).

### Storage

The weights are stored in float16 (18.6 MB) and run in float32. Rounding to float16 changes the
average WER by less than 0.01. The LM is a pruned 3-gram KenLM binary with 8-bit quantized
probabilities (24.9 MB).

## Architecture

A Conformer-style CTC encoder over characters.

- **Input:** 80-bin log-mel features (25 ms window, 10 ms hop), normalized per utterance.
- **Stem:** two 3×3 convolutions, strided (3, 1) in time and (2, 2) in frequency, then a linear
  projection to width 240. That's one output frame every 30 ms, 33 per second.
- **Body:** 10 pre-norm blocks of width 240, each with RoPE attention (4 heads, QK-norm), a
  convolution module (GLU, depthwise kernel 15) and a SwiGLU MLP (hidden size 672).
- **Output:** RMSNorm and a linear head over blank, space and 44 letters, including the accented
  ones Dutch uses. An intermediate CTC loss after block 5 reuses the same head, so it costs no
  parameters. The norm and head run in float32.

The model emits the leaderboard's normalized text directly: lowercase, no punctuation, and numbers
written out in Dutch, since the training transcripts go through the same normalizer.

### Why 33 frames per second

CTC needs at least one output frame per character, plus a blank between repeated letters. At
25 frames per second, fast Dutch speech leaves almost no slack, and v1 was much worse on it.
Striding the stem by 3 instead of 4 gives the model a third more frames to work with. Dev WER by
speaking rate, greedy, on the same clips ([`scripts/rate_errors.py`](scripts/rate_errors.py)):

| Characters per second | Under 11 | 11–13 | 13–15 | 15–17 | Over 17 |
|---|---|---|---|---|---|
| Share of dev clips | 26% | 23% | 21% | 16% | 13% |
| v1 (25 frames per second) | 25.6 | 24.9 | 28.5 | 33.6 | 43.6 |
| v2 (33 frames per second, plus YODAS) | 19.7 | 19.2 | 23.4 | 28.3 | 35.0 |

v2 also has more data, so this table mixes the two changes: the fastest clips improved most, by
8.6 points, but they're still the hardest. The controlled comparison is the ablation below.

Ablations at 5.9M parameters, 12K steps, each trained on the same data:

| Config | Greedy avg WER | With LM |
|---|---|---|
| 25 frames per second (control) | 49.77 | 34.72 |
| 33 frames per second | **42.13** | **28.92** |
| 25 frames per second + speaking-rate attention bias | 49.65 | 35.30 |

The speaking-rate bias was the other idea for fast speech. A small head estimates characters
per frame, and each attention head gets a learned bias over the distance between frames measured
in estimated characters rather than in frames, in the spirit of Pawn's Geometric Attention Bias.
Its weights did grow from zero to about 0.9 in the middle layers, so the model used it, but WER
didn't move. It's still in [`src/stapes/model.py`](src/stapes/model.py) behind `--rate_bias`,
off in the released model.

## Training

- **Data:** 2,302 hours of Dutch speech.

  | Corpus | Hours | Transcripts | License |
  |---|---|---|---|
  | [Multilingual LibriSpeech](https://huggingface.co/datasets/facebook/multilingual_librispeech) | 1,519 | Human | CC BY 4.0 |
  | [YODAS-Granary](https://huggingface.co/datasets/espnet/yodas-granary) | 661 | Pseudo-labels from [Granary](https://huggingface.co/datasets/nvidia/Granary) | CC BY 3.0 |
  | [Common Voice 22](https://commonvoice.mozilla.org) | 68 | Human | CC0 |
  | [VoxPopuli](https://huggingface.co/datasets/facebook/voxpopuli) | 46 | Human | CC0 |
  | [FLEURS](https://huggingface.co/datasets/google/fleurs) | 8 | Human | CC BY 4.0 |

  Common Voice, VoxPopuli and FLEURS are sampled 3, 2 and 4 times as often as their size alone
  would give. Clips are capped at 24 s.
- **Optimizer:** AdamW (betas 0.9/0.98, weight decay 0.01), peak learning rate 2e-3 with 2,000
  warmup steps and cosine decay to 2%, gradient clipping at 1.0, and an EMA of the weights
  (decay 0.9995), which is what's released.
- **Batches:** about 10 minutes of audio each, bucketed by length. SpecAugment with 2 frequency
  masks and 5 time masks.
- **Schedule:** 33,000 steps, about 5,400 hours of audio seen, in 7 hours 17 minutes on a MacBook
  Pro (M4 Pro) with [MLX](https://github.com/ml-explore/mlx), peaking at 11.8 GB of memory.

The CTC loss is written in MLX ([`src/stapes/ctc.py`](src/stapes/ctc.py)) and checked against
PyTorch's in [`tests/test_ctc.py`](tests/test_ctc.py).

How the released model got there, as test-set average WER:

| Model | Change | Greedy | With LM |
|---|---|---|---|
| v0 (5.9M) | MLS, CV, VoxPopuli, FLEURS; 33K steps | 40.36 | |
| v1 (9.3M) | Width 192 → 240 | 34.08 | 23.49 |
| v1 fine-tuned | 20K more steps with YODAS-Granary added | 29.88 | 20.58 |
| **v2, released** | 33 frames per second, trained from scratch with YODAS-Granary | **26.72** | **18.30** |

Two things that didn't work:

- **Muon.** It trained Pawn and Isobar well, but on the same recipe as v0, at learning rate 0.02,
  dev CER was still about 50% at step 3,000, against 23% for AdamW, so the run was stopped. Its log
  is in [`results/runs/v0_muon`](results/runs/v0_muon).
- **A bigger LM.** On v1, a 4-gram with a 200K-word vocabulary (40 MB) scored 23.67, slightly
  worse than the 3-gram with 100K words (24 MB, 23.49). A 60K-word 3-gram (12 MB) scored 24.21.

One known flaw: the filter that drops clips too fast for CTC counted frames at 25 per second even
for the 33-per-second model, so v2 skipped 59,769 clips (33 hours) that it could have used, mostly
fast speech from YODAS. It's fixed in [`src/stapes/data.py`](src/stapes/data.py), but the released
model was trained without them.

### Keeping the test sets out

Everything that touches a test set is filtered before training, using
[`scripts/build_test_index.py`](scripts/build_test_index.py):

- Any training transcript that matches a test transcript, after normalization and with spaces
  removed, is dropped.
- Common Voice: the 1,524 test clips themselves, and 876 more clips by test-set speakers.
- MLS: every utterance by a test-set speaker or from a test-set book (8,691 clips).
- YODAS: every video with any segment sharing an 8-word sequence with a test reference.
- The LM text gets the same sentence filter (1,784 sentences removed).

The LM weight and word bonus (`alpha` 0.3, `beta` 0) were tuned on the corpora's own dev
splits, never on the test sets.

## Language model

Beam search (width 64) with [pyctcdecode](https://github.com/kensho-technologies/pyctcdecode) and
a [KenLM](https://github.com/kpu/kenlm) 3-gram, trained on 6.8M sentences (113M words): Common Voice's
validated sentence pool, the training transcripts and Dutch Wikipedia. The vocabulary is the 100K
most frequent words; 2-grams seen twice or less and 3-grams seen four times or less are pruned. It takes the average WER from 26.7 to 18.3, and its 24.9 MB count towards the model's
size above.

## Usage

Requires macOS on Apple silicon (MLX) and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra lm
uv run transcribe.py speech.wav --lm     # beam search with the LM
uv run transcribe.py speech.wav          # greedy, no LM
```

It reads wav, flac, mp3, ogg and anything else librosa can open, resamples to 16 kHz, and cuts
audio longer than 20 s at its quietest points. Output is the leaderboard's normalized text.

**In the browser:** [d3xvn.com/stapes](https://d3xvn.com/stapes) runs the same model and beam
search client-side in plain TypeScript, with no server. Its outputs match MLX on every test clip
checked, and decoding the three test sets with its LM gives an average WER of 18.29 (18.30 here).
The LM is re-packed for it by [`scripts/export_web.py`](scripts/export_web.py) into
`weights/stapes-nl-lm.web.safetensors` (25.8 MB): a word trie with 8-bit quantized probabilities,
the same as the KenLM binary's. [`scripts/web_reference.py`](scripts/web_reference.py) and
[`scripts/web_lm_reference.py`](scripts/web_lm_reference.py) write the reference outputs the port
is checked against.

**Score the leaderboard sets:**

```bash
scripts/setup.sh                                   # the leaderboard's text normalizer
uv run python scripts/prepare_eval.py              # export the three test sets
uv run python scripts/evaluate.py --backend stapes --model weights/stapes-nl-9m --name stapes-nl
uv run python scripts/score.py                     # rebuilds results/baselines.md
```

**Reproduce training:**

```bash
scripts/setup.sh --kenlm                           # also builds KenLM (needs cmake and boost)
uv run python scripts/prepare_eval.py
uv run python scripts/build_test_index.py
uv run python scripts/download_mls.py               # and download_cv, download_vp_fleurs,
                                                   # download_yodas, download_wiki (~250 GB in total)
uv run python scripts/prepare_train.py mls cv voxpopuli fleurs yodas --workers 8
uv run python scripts/train.py --name v2 --dim 240 --ff 672 --layers 10 --time_strides 3 1 \
  --sources mls cv voxpopuli fleurs yodas --mix cv=3,voxpopuli=2,fleurs=4 --muon_lr 0 \
  --frame_budget 60000 --max_frames 2400 --steps 33000 --warmup 2000 --eval_every 3000
uv run python scripts/build_lm.py corpus --wiki_limit 6000000
uv run python scripts/build_lm.py lm --name 3g_v100k_y --order 3 --vocab 100000 --prune 0 2 4 --keep_arpa
uv run python scripts/decode_lm.py logits --run v2
uv run python scripts/decode_lm.py decode --run v2 --lm 3g_v100k_y   # tunes alpha/beta on dev
uv run python scripts/export.py --run v2 --name stapes-nl-9m --lm 3g_v100k_y
uv run python scripts/export_web.py --arpa data/lm/3g_v100k_y.arpa --out weights/stapes-nl-lm.web.safetensors
```

## Repository layout

| Path | Contents |
|---|---|
| `src/stapes/model.py` | The model, and loading released weights |
| `src/stapes/features.py` | Log-mel front end, in plain numpy so the browser port can match it |
| `src/stapes/ctc.py` | CTC loss in MLX |
| `src/stapes/data.py` | Memory-mapped feature shards, length-bucketed batches |
| `src/stapes/text.py` | Alphabet and transcript normalization |
| `transcribe.py` | Command-line transcription |
| `scripts/prepare_train.py` | Raw corpora to decontaminated feature shards |
| `scripts/train.py` | Training loop |
| `scripts/build_lm.py`, `scripts/decode_lm.py` | LM corpus and KenLM build; beam search tuned on dev |
| `scripts/evaluate.py`, `scripts/score.py` | Runs every model in the table; builds the table |
| `scripts/export.py`, `scripts/export_web.py` | Release weights; the LM re-packed for the browser |
| `weights/` | stapes-nl-9m (float16) and its LM, as a KenLM binary and for the browser |
| `results/` | Results table, per-clip predictions, and every training run's config and log |

## Acknowledgements

Training data from Multilingual LibriSpeech, Common Voice, VoxPopuli, FLEURS and YODAS with
NVIDIA's Granary pseudo-labels; evaluation sets and text normalizer from the Open ASR Leaderboard.

## License

Code and model weights: MIT. The LM is built partly from Wikipedia text and is shared under
CC BY-SA 4.0. The test-set references in `results/manifests` come from the leaderboard's dataset,
which is CC BY-NC-SA 4.0.
