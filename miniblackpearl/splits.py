"""P03. Split by prompt group before adding swapped examples."""

import random
from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from .data import read_rows


def assert_isolated(a, b):
    if {row["group"] for row in a} & {row["group"] for row in b}:
        raise ValueError("Prompt-group leakage")
    if {row["id"] for row in a} & {row["id"] for row in b}:
        raise ValueError("Sample leakage")


def grouped_folds(rows, k, seed=42):
    """Return pairs of training and validation indices with disjoint prompt groups."""
    labels = [row["label"] for row in rows]
    groups = [row["group"] for row in rows]
    if len(set(groups)) < k:
        raise ValueError(f"Need at least {k} distinct prompt groups")

    splitter = StratifiedGroupKFold(k, shuffle=True, random_state=seed)
    folds = list(splitter.split(np.zeros(len(rows)), labels, groups))
    for train_indices, validation_indices in folds:
        if not len(train_indices) or not len(validation_indices):
            raise ValueError("Empty fold. Increase --rows")
        assert_isolated([rows[i] for i in train_indices], [rows[i] for i in validation_indices])
    return folds


def inner_splits(rows, cfg):
    """Use the exact same split order when writing and reading teacher predictions."""
    for index, (train, validation) in enumerate(grouped_folds(rows, cfg.inner_folds, cfg.seed)):
        yield index, [rows[i] for i in train], [rows[i] for i in validation]


@dataclass
class DatasetSplits:
    """The outer folds index the pool. The holdout is reserved for final scoring."""

    pool: list
    holdout: list
    folds: list
    extra: list
    warm: list

    def assignments(self):
        """Save row IDs so a resume can check the split without copying the text."""
        return {
            "holdout": [row["id"] for row in self.holdout],
            "folds": [
                {
                    "train": [self.pool[i]["id"] for i in train],
                    "val": [self.pool[i]["id"] for i in validation],
                }
                for train, validation in self.folds
            ],
            "extra": [row["id"] for row in self.extra],
            "warm": [row["id"] for row in self.warm],
        }


def _external_rows(path, namespace, excluded_groups, limit):
    rows = read_rows(path, namespace)
    eligible = [row for row in rows if row["group"] not in excluded_groups]
    return eligible[:limit] if limit else eligible


def split_dataset(data_dir, cfg):
    """Set aside one fifth of the main data and filter overlapping external prompts."""
    rows = read_rows(data_dir / "train.csv", "kaggle")
    all_groups = {row["group"] for row in rows}
    random.Random(cfg.seed).shuffle(rows)
    if cfg.rows:
        rows = rows[: cfg.rows]

    train_indices, test_indices = grouped_folds(rows, 5, cfg.seed)[0]
    pool = [rows[i] for i in train_indices]
    holdout = [rows[i] for i in test_indices]
    folds = grouped_folds(pool, cfg.folds, cfg.seed)

    extra = []
    if cfg.use_external:
        extra = _external_rows(data_dir / "extra.csv", "extra", all_groups, cfg.extra_limit)
    warm = []
    if cfg.warmup:
        # Warm-up is shared across folds, so it must also exclude every extra group.
        blocked = all_groups | {row["group"] for row in extra}
        warm = _external_rows(data_dir / "ut.csv", "ut", blocked, cfg.warmup_limit)
    return DatasetSplits(pool, holdout, folds, extra, warm)
