"""P08. Average LoRA factors and classification heads across student folds."""

import json
import shutil

import torch

from .artifacts import file_digest, fingerprint, write_json
from .checkpoints import checkpoint_info


def average_states(states):
    if not states or any(set(s) != set(states[0]) for s in states):
        raise ValueError("Incompatible adapter keys")
    result = {}
    for key, reference in states[0].items():
        values = [state[key] for state in states]
        if any(
            tensor.shape != reference.shape or tensor.dtype != reference.dtype
            for tensor in values
        ):
            raise ValueError("Incompatible tensor shapes/dtypes")
        if reference.is_floating_point():
            stacked = torch.stack([tensor.float() for tensor in values])
            result[key] = stacked.mean(0).to(reference.dtype)
        else:
            if any(not torch.equal(tensor, reference) for tensor in values):
                raise ValueError("Non-floating tensors differ")
            result[key] = reference.clone()
    return result


def average_adapters(paths, dest, persist):
    """Average compatible fold adapters, including their three-class heads."""
    from safetensors.torch import load_file, save_file

    configs = [json.loads((p / "adapter_config.json").read_text()) for p in paths]
    if any(c != configs[0] for c in configs[1:]):
        raise ValueError("Adapter configurations differ")
    identity = fingerprint([checkpoint_info(p) for p in paths])
    if dest.exists():
        if checkpoint_info(dest)["identity"] != identity:
            raise ValueError("Stale averaged adapter")
        return dest
    tmp = dest.with_suffix(".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    shutil.copytree(
        paths[0], tmp, ignore=shutil.ignore_patterns("training.pt", "complete.json")
    )
    states = [load_file(str(p / "adapter_model.safetensors")) for p in paths]
    merged = {k: v.contiguous() for k, v in average_states(states).items()}
    save_file(merged, str(tmp / "adapter_model.safetensors"))
    write_json(
        tmp / "complete.json",
        dict(
            identity=identity,
            files={p.name: file_digest(p) for p in tmp.iterdir() if p.is_file()},
        ),
    )
    tmp.replace(dest)
    persist()
    return dest
