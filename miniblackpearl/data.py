"""P01–P02. Read preference examples and keep A/B labels aligned during swaps."""

import hashlib
import json

import numpy as np
import pandas as pd

from .config import CLASSES


def decode_turns(value):
    if value is None:
        return ""
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError:
            return value
        if isinstance(decoded, (list, type(None))):
            return decode_turns(decoded)
        return value
    if isinstance(value, list):
        if any(x is not None and not isinstance(x, str) for x in value):
            raise ValueError("Turns must be strings or null")
        return "\n".join("" if x is None else x for x in value)
    raise ValueError("Expected text, a list of turns, or null")


def prompt_key(prompt):
    return hashlib.sha256(" ".join(prompt.casefold().split()).encode()).hexdigest()


def read_rows(path, namespace):
    """Convert one-hot labels to class indices and give each dataset its own ID prefix."""
    table = pd.read_csv(path, dtype={"id": str})
    required = {"id", "prompt", "response_a", "response_b", *CLASSES}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"Missing columns in {path}: {missing}")
    if table.id.isna().any() or table.id.duplicated().any():
        raise ValueError("IDs must be non-null and unique")

    labels = table[CLASSES].to_numpy()
    if not np.isin(labels, [0, 1]).all() or not (labels.sum(axis=1) == 1).all():
        raise ValueError("Expected one-hot observed labels")

    def text(value):
        return decode_turns(None if pd.isna(value) else value)

    rows = []
    for index, row in enumerate(table.itertuples(index=False)):
        prompt = text(row.prompt)
        rows.append(
            {
                "id": f"{namespace}:{row.id}",
                "prompt": prompt,
                "a": text(row.response_a),
                "b": text(row.response_b),
                "label": int(labels[index].argmax()),
                "group": prompt_key(prompt),
            }
        )
    return rows


def swap_row(row):
    return dict(row, a=row["b"], b=row["a"], label=(1, 0, 2)[row["label"]])


def unswap_scores(scores):
    return scores[..., [1, 0, 2]]


def orient(rows, augment):
    """Give each orientation a unique cache key while keeping the same sample ID."""
    result = []
    for row in rows:
        result.append(dict(row, key=row["id"] + ":orig", orientation="orig"))
        if augment:
            result.append(dict(swap_row(row), key=row["id"] + ":swap", orientation="swap"))
    return result
