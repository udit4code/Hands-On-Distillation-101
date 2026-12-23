"""P04. Pack one preference example, then pad examples into reproducible batches."""

import random

import numpy as np
import torch
from torch.utils.data import DataLoader


def pack_tokens(row, tokenizer, max_len):
    """Reserve the headers first, then share remaining space between responses."""

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    prompt_header = encode("Prompt:\n")
    first_header = encode("\nResponse A:\n")
    second_header = encode("\nResponse B:\n")
    start = [] if tokenizer.bos_token_id is None else [tokenizer.bos_token_id]
    end = [] if tokenizer.eos_token_id is None else [tokenizer.eos_token_id]
    overhead = sum(map(len, [start, prompt_header, first_header, second_header, end]))
    budget = max_len - overhead
    if budget < 3:
        raise ValueError("max_len cannot fit field headers and payload")

    prompt = encode(row["prompt"])[: budget // 4]
    first = encode(row["a"])
    second = encode(row["b"])
    remaining = budget - len(prompt)
    # Give each answer half, then let the longer answer use any spare space.
    reserved_first = min(len(first), remaining // 2)
    second = second[: remaining - reserved_first]
    first = first[: remaining - len(second)]
    return start + prompt_header + prompt + first_header + first + second_header + second + end


def loader(rows, tok, cfg, targets=None, epoch=None, length=None):
    """Pair targets with rows before shuffling. Inference keeps the input order."""
    examples = []
    for index, row in enumerate(rows):
        example = {
            "input_ids": pack_tokens(row, tok, length or cfg.max_len),
            "label": row["label"],
            "key": row["key"],
        }
        if targets is not None:
            example["teachers"] = targets[index]
        examples.append(example)

    if epoch is not None:
        random.Random(cfg.seed + epoch).shuffle(examples)

    def collate(items):
        inputs = [{"input_ids": item["input_ids"]} for item in items]
        batch = dict(tok.pad(inputs, padding=True, return_tensors="pt"))
        batch["labels"] = torch.tensor([item["label"] for item in items])
        batch["keys"] = [item["key"] for item in items]
        if targets is not None:
            batch["teachers"] = torch.from_numpy(np.stack([item["teachers"] for item in items]))
        return batch

    return DataLoader(
        examples,
        batch_size=cfg.batch,
        collate_fn=collate,
        num_workers=0,
        generator=torch.Generator().manual_seed(cfg.seed),
    )
