"""Run inference and report original and response-swapped predictions separately."""

import json
import time
from pathlib import Path

import torch

from .artifacts import fingerprint, write_json
from .batching import loader
from .checkpoints import checkpoint_info
from .data import orient, swap_row, unswap_scores
from .metrics import metrics, tta_probs
from .models import load_model
from .runtime import clear_gpu, require_gpu, resource_metrics


@torch.inference_mode()
def predict(name, adapter, rows, *, revision, cfg, teacher, quant):
    """Return CPU logits in input order and release the GPU model."""
    model = None
    try:
        model, tokenizer = load_model(
            name, revision, cfg, teacher=teacher, adapter=adapter, quant_override=quant
        )
        model.eval()
        predictions = []
        for batch in loader(rows, tokenizer, cfg, length=cfg.infer_len):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = model(
                    input_ids=batch["input_ids"].to("cuda"),
                    attention_mask=batch["attention_mask"].to("cuda"),
                )
            predictions.append(output.logits.float().cpu())
        return torch.cat(predictions)
    finally:
        del model
        clear_gpu()


def score_predictions(labels, original, swapped):
    """Compare both orders in the same class space before averaging probabilities."""
    probabilities = original.softmax(-1)
    aligned = unswap_scores(swapped.softmax(-1))
    agreement = probabilities.argmax(-1) == aligned.argmax(-1)
    return {
        "single": metrics(labels, probabilities.numpy()),
        "tta": metrics(labels, tta_probs(original, swapped).numpy()),
        "swap_mean_absolute_gap": float((probabilities - aligned).abs().mean()),
        "swap_prediction_agreement": float(agreement.float().mean()),
    }


def evaluate_adapter(
    name, adapter, rows, path, *, cfg, manifest, infer, persist, teacher, quant
):
    """Reuse a report only for the same run, adapter, examples and quantization."""
    path = Path(path)
    identity = fingerprint(
        {
            "manifest": manifest,
            "adapter": checkpoint_info(adapter),
            "rows": rows,
            "quant": quant,
        }
    )
    if path.exists():
        result = json.loads(path.read_text())
        if result["identity"] != identity:
            raise ValueError("Stale evaluation")
        return result

    require_gpu()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    original = infer(name, adapter, orient(rows, False), teacher, quant)
    reversed_rows = [
        dict(swap_row(row), key=row["id"] + ":swap", orientation="swap") for row in rows
    ]
    swapped = infer(name, adapter, reversed_rows, teacher, quant)
    result = score_predictions([row["label"] for row in rows], original, swapped)
    result["identity"] = identity
    result["resources"] = resource_metrics(time.perf_counter() - start, len(rows) * 2, cfg)
    write_json(path, result)
    persist()
    return result
