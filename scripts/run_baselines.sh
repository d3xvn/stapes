#!/bin/zsh
# Full baseline sweep over the Dutch leaderboard test sets. Two queues: GPU (MPS/MLX) and CPU.
cd "$(dirname "$0")/.."
export TOKENIZERS_PARALLELISM=false
ev() { uv run --no-sync python scripts/evaluate.py "$@" > "results/logs/${@[-1]}.log" 2>&1; echo "done ${@[-1]} (exit $?)"; }

gpu() {
  ev --backend whisper --model openai/whisper-tiny --name whisper-tiny
  ev --backend whisper --model openai/whisper-base --name whisper-base
  ev --backend whisper --model yuriyvnv/whisper-tiny-cv-fully-synthetic-nl --name whisper-tiny-nl-yuriyvnv
  ev --backend whisper --model LokaalHub/whisper-klein-nl --name whisper-tiny-nl-lokaalhub
  ev --backend whisper --model openai/whisper-small --name whisper-small
  ev --backend parakeet --model mlx-community/parakeet-tdt-0.6b-v3 --name parakeet-tdt-0.6b-v3
  ev --backend whisper --model openai/whisper-large-v3-turbo --dtype float16 --batch_size 8 --name whisper-large-v3-turbo
}
cpu() {
  ev --backend kroko --model data/models/kroko-onnx/nl --name kroko-nl-64L
  ev --backend vosk --model data/models/vosk-model-small-nl-0.22 --name vosk-small-nl
}
gpu &
cpu &
wait
echo ALL DONE
