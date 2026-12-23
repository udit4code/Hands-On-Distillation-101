"""Device checks, reproducible random seeds and resource measurements."""

import gc
import random

import numpy as np
import torch


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clear_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def require_gpu():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError(
            "This phase requires a CUDA GPU with BF16 support; use local-smoke on CPU"
        )


def resource_metrics(seconds, examples, cfg):
    return dict(
        duration_seconds=seconds,
        examples_processed=examples,
        examples_per_second=examples / seconds if seconds else 0.0,
        peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20
        if torch.cuda.is_available()
        else None,
        peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20
        if torch.cuda.is_available()
        else None,
        estimated_compute_cost_usd=None
        if cfg.hourly_cost is None
        else seconds / 3600 * cfg.hourly_cost,
    )
