"""P07. Persist raw logits and match them to samples by ID and orientation."""

import json
from pathlib import Path

import numpy as np


def join_teacher_cache(keys, *caches):
    """Return [examples, teachers, classes] in the requested example order."""
    if len(keys) != len(set(keys)) or not caches:
        raise ValueError("Duplicate keys or no caches")
    arrays = []
    for cache in caches:
        if set(cache) != set(keys):
            raise ValueError("Teacher cache keys mismatch")
        logits = np.asarray([cache[k] for k in keys], dtype=np.float32)
        if logits.shape != (len(keys), 3) or not np.isfinite(logits).all():
            raise ValueError("Invalid cached logits")
        arrays.append(logits)
    return np.stack(arrays, axis=1)


def _sample(row):
    return {key: row[key] for key in ("id", "group", "orientation")}


def save_cache(path, rows, logits, metadata):
    keys = [r["key"] for r in rows]
    logits = np.asarray(logits, dtype=np.float32)
    if (
        len(set(keys)) != len(keys)
        or logits.shape != (len(keys), 3)
        or not np.isfinite(logits).all()
    ):
        raise ValueError("Invalid cache")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        keys=np.array(keys),
        logits=logits,
        metadata=np.array(json.dumps(metadata, sort_keys=True)),
        samples=np.array(json.dumps([_sample(r) for r in rows])),
    )
    tmp.replace(path)


def load_cache(path, rows, metadata):
    with np.load(path, allow_pickle=False) as d:
        if json.loads(str(d["metadata"])) != json.loads(json.dumps(metadata)):
            raise ValueError(f"Stale cache metadata: {path}")
        keys = d["keys"].tolist()
        logits = d["logits"]
        samples = json.loads(str(d["samples"]))
    if (
        len(set(keys)) != len(keys)
        or len(samples) != len(keys)
        or logits.shape != (len(keys), 3)
    ):
        raise ValueError("Malformed cache")
    expected = {r["key"]: _sample(r) for r in rows}
    if dict(zip(keys, samples)) != expected:
        raise ValueError("Cache sample/orientation/group mismatch")
    cache = dict(zip(keys, logits))
    join_teacher_cache([r["key"] for r in rows], cache)
    return cache
