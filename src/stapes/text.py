"""Transcript normalization shared by data prep, training and scoring.

Training targets use the Open ASR Leaderboard's own Dutch normalizer, so the model
learns to emit exactly the form the board scores: lowercase, punctuation (including
apostrophes and hyphens) mapped to spaces, digits read out in Dutch, accents kept.
"""

import re
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

ALPHABET = list(" abcdefghijklmnopqrstuvwxyzàáâäçèéêëíïîóôöúûü")
_ALLOWED = set(ALPHABET)


@lru_cache(maxsize=None)
def _normalizer():
    """The leaderboard's normalizer, from a checkout in third_party/ (see scripts/setup.sh)."""
    sys.path.insert(0, str(ROOT / "third_party" / "open_asr_leaderboard"))
    from normalizer import data_utils

    return data_utils.ml_normalizer


def normalize(text: str) -> str:
    return " ".join(_normalizer()(text, lang="nl").split())


def is_clean(text: str) -> bool:
    """True if every character of a normalized transcript is in the model alphabet."""
    return bool(text) and set(text) <= _ALLOWED


@lru_cache(maxsize=None)
def _ws():
    return re.compile(r"\s+")


def match_key(text: str) -> str:
    """Key for test-set overlap checks: normalized text without spaces."""
    return _ws().sub("", normalize(text))
