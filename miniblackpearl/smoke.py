"""Opt-in synthetic GPU smoke test for model loading, one update and reload."""

import json
from dataclasses import replace

import numpy as np

from .artifacts import write_json
from .data import orient, prompt_key
from .runtime import require_gpu


def gpu_smoke(cfg, work, persist=None):
    """One optimizer step per requested model, save/restore and independent inference."""
    from huggingface_hub import model_info

    from .pipeline import Pipeline

    require_gpu()
    cfg = replace(
        cfg,
        run_id=cfg.run_id + "-gpu-smoke",
        epochs=1,
        batch=1,
        accum=3,
        checkpoint_steps=1,
        augment=False,
        warmup=False,
        use_external=False,
    )
    pipe = Pipeline(cfg, work, persist)
    names = list(dict.fromkeys([*cfg.active_teachers, cfg.student]))
    # Persist immutable revisions across smoke retries too.
    path = pipe.out / "smoke_manifest.json"
    if path.exists():
        pipe.manifest = json.loads(path.read_text())
        if pipe.manifest["config"] != json.loads(json.dumps(cfg.__dict__)):
            raise ValueError("Smoke configuration changed; use a new run_id")
    else:
        pipe.manifest = dict(
            config=cfg.__dict__, revisions={n: model_info(n).sha for n in names}
        )
        write_json(path, pipe.manifest)
        pipe.persist()
    rows = [
        dict(
            id=f"smoke:{i}",
            prompt="Compare responses. " * cfg.max_len,
            a="First answer. " * cfg.max_len,
            b="Second answer. " * cfg.max_len,
            group=prompt_key(str(i)),
            label=i,
        )
        for i in range(3)
    ]
    result = {}
    for name in names:
        teacher = name in cfg.active_teachers
        root = pipe.out / name.replace("/", "--")
        # The student smoke also exercises cached-logit-shaped distillation gradients.
        targets = None
        if not teacher and cfg.active_teachers:
            targets = np.zeros((len(rows), len(cfg.active_teachers), 3), np.float32)
        adapter = pipe.fit(name, orient(rows, False), root, teacher, targets)
        result[name] = pipe.evaluate(name, adapter, rows, root / "smoke_metrics.json", teacher)
    write_json(pipe.out / "smoke_results.json", result)
    pipe.persist()
    return result
