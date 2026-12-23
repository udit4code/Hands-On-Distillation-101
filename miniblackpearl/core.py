"""Compatibility imports for earlier notebooks. Each topic lives in its own module."""

from .adapters import average_states
from .artifacts import file_digest, fingerprint, write_json
from .batching import pack_tokens
from .config import (
    CLASSES,
    LARGE_STUDENT,
    MODES,
    STUDENT,
    TEACHERS,
    Config,
    make_config,
)
from .data import decode_turns, orient, prompt_key, read_rows, swap_row, unswap_scores
from .losses import distillation_loss
from .metrics import metrics, tta_probs
from .splits import assert_isolated, grouped_folds
from .teacher_cache import join_teacher_cache, load_cache, save_cache

__all__ = [
    "CLASSES",
    "LARGE_STUDENT",
    "MODES",
    "STUDENT",
    "TEACHERS",
    "Config",
    "make_config",
    "decode_turns",
    "orient",
    "prompt_key",
    "read_rows",
    "swap_row",
    "unswap_scores",
    "assert_isolated",
    "grouped_folds",
    "pack_tokens",
    "distillation_loss",
    "join_teacher_cache",
    "load_cache",
    "save_cache",
    "average_states",
    "metrics",
    "tta_probs",
    "file_digest",
    "fingerprint",
    "write_json",
]
