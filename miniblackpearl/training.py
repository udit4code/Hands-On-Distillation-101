"""Train one adapter, resuming from the last saved optimizer update."""

import json
import math
import time
from pathlib import Path

import torch

from .artifacts import fingerprint, write_json
from .batching import loader
from .checkpoints import (
    checkpoint_info,
    latest_checkpoint,
    restore_training,
    save_checkpoint,
    training_snapshot,
)
from .losses import distillation_loss
from .models import load_model
from .runtime import clear_gpu, require_gpu, resource_metrics


def _batch_loss(model, batch, cfg):
    """Teachers and baseline students use labels alone. Other students also use logits."""
    labels = batch["labels"].to("cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        output = model(
            input_ids=batch["input_ids"].to("cuda"),
            attention_mask=batch["attention_mask"].to("cuda"),
        )
        logits = output.logits.float()
        if "teachers" in batch:
            loss, _ = distillation_loss(
                logits,
                labels,
                batch["teachers"].to("cuda"),
                mode=cfg.mode,
                temperature=cfg.temperature,
                weights=cfg.loss_weights,
            )
        else:
            loss, _ = distillation_loss(logits, labels, mode="supervised")
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite loss")
    return loss


def _train_epoch(model, batches, optimizer, scheduler, cfg, start_batch):
    """Yield the next batch index and examples consumed after each optimizer update."""
    optimizer.zero_grad(set_to_none=True)
    examples = 0
    for index, batch in enumerate(batches):
        if index < start_batch:
            continue

        # Average by example, even if the last accumulation window is shorter.
        window_start = (index // cfg.accum) * cfg.accum * cfg.batch
        remaining = len(batches.dataset) - window_start
        window_size = min(cfg.accum * cfg.batch, remaining)
        batch_size = len(batch["labels"])
        loss = _batch_loss(model, batch, cfg)
        (loss * batch_size / window_size).backward()
        examples += batch_size

        next_batch = index + 1
        if next_batch % cfg.accum == 0 or next_batch == len(batches):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            yield next_batch, examples
            examples = 0


def _optimize(
    model, tokenizer, rows, *, cfg, targets, dest, identity, checkpoint, persist, start
):
    """Resume at a saved batch cursor and checkpoint only after complete updates."""
    from transformers import get_cosine_schedule_with_warmup

    model.train()
    num_batches = math.ceil(len(rows) / cfg.batch)
    if not num_batches:
        raise ValueError("Empty training data")
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=cfg.lr)
    steps = math.ceil(num_batches / cfg.accum) * cfg.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, min(100, steps // 10), steps)

    progress = dict(epoch=0, batch=0, step=0, examples=0, seconds=0.0)
    if checkpoint:
        restored = restore_training(checkpoint, optimizer, scheduler)
        progress = {key: restored[key] for key in progress}
        del restored
    prior_seconds = progress["seconds"]

    for epoch in range(progress["epoch"], cfg.epochs):
        batches = loader(rows, tokenizer, cfg, targets, epoch)
        updates = _train_epoch(model, batches, optimizer, scheduler, cfg, progress["batch"])
        for next_batch, examples in updates:
            progress["step"] += 1
            progress["examples"] += examples
            epoch_done = next_batch == len(batches)
            if not epoch_done and progress["step"] % cfg.checkpoint_steps:
                continue

            # Store where the next update starts, including across epoch boundaries.
            progress["epoch"] = epoch + 1 if epoch_done else epoch
            progress["batch"] = 0 if epoch_done else next_batch
            torch.cuda.synchronize()
            progress["seconds"] = prior_seconds + time.perf_counter() - start
            state = training_snapshot(progress, optimizer, scheduler)
            checkpoint = save_checkpoint(dest, model, tokenizer, state, identity, persist)
        print(
            f"{dest.name}: epoch {epoch+1}/{cfg.epochs}, optimizer step {progress['step']}",
            flush=True,
        )

    elapsed = prior_seconds + time.perf_counter() - start
    write_json(
        dest / "training_metrics.json", resource_metrics(elapsed, progress["examples"], cfg)
    )
    write_json(dest / "DONE.json", {"identity": identity})
    persist()
    return checkpoint


def train_adapter(name, rows, dest, *, cfg, manifest, persist, teacher, targets, initial):
    """Select the starting weights, train one model and release it before the next stage."""
    dest = Path(dest)
    identity = fingerprint(
        {
            "manifest": manifest,
            "model": name,
            "rows": rows,
            "teacher": teacher,
            "targets": None if targets is None else fingerprint(targets.tolist()),
            "initial": None if initial is None else checkpoint_info(initial),
        }
    )
    checkpoint = latest_checkpoint(dest, identity)
    if (dest / "DONE.json").exists():
        done = json.loads((dest / "DONE.json").read_text())
        if done["identity"] != identity or checkpoint is None:
            raise ValueError("Invalid completed stage")
        return checkpoint

    require_gpu()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    model = None
    try:
        model, tokenizer = load_model(
            name,
            manifest["revisions"][name],
            cfg,
            teacher=teacher,
            train=True,
            adapter=checkpoint or initial,
        )
        return _optimize(
            model,
            tokenizer,
            rows,
            cfg=cfg,
            targets=targets,
            dest=dest,
            identity=identity,
            checkpoint=checkpoint,
            persist=persist,
            start=start,
        )
    finally:
        del model
        clear_gpu()
