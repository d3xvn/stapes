#!/bin/zsh
# Third-party code that isn't on PyPI:
#   * the Open ASR Leaderboard repo, for its Dutch text normalizer (needed for data prep and scoring)
#   * KenLM's lmplz and build_binary, for building the word LM (needs cmake and boost)
set -e
cd "${0:A:h}/.."
mkdir -p third_party

if [[ ! -d third_party/open_asr_leaderboard ]]; then
  git clone https://github.com/huggingface/open_asr_leaderboard third_party/open_asr_leaderboard
  git -C third_party/open_asr_leaderboard checkout 7696cace212dd1f0ae15122b43016a3df4370794
fi

if [[ "$1" == "--kenlm" && ! -x third_party/kenlm/build/bin/lmplz ]]; then
  [[ -d third_party/kenlm ]] || git clone https://github.com/kpu/kenlm third_party/kenlm
  cmake -S third_party/kenlm -B third_party/kenlm/build -DCMAKE_BUILD_TYPE=Release
  cmake --build third_party/kenlm/build -j 8 --target lmplz build_binary
fi
