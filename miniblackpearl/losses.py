"""P05–P06. Teach a student with labels and optional teacher predictions."""

import numpy as np
import torch
from torch.nn import functional as F

from .config import MODES

# The CLI accepts weights in this order, even when a mode skips some terms.
LOSS_NAMES = ("ce", "kl1", "kl2", "cos1", "cos2")


def _teacher_losses(student, teachers, mode, temperature):
    """Compare probability distributions, with gradients only through the student."""
    count = 1 if mode == "single" else 2
    if teachers is None or teachers.shape != (len(student), count, 3):
        raise ValueError(f"Expected teacher logits [N,{count},3]")
    if not torch.isfinite(teachers).all():
        raise ValueError("Nonfinite teacher logits")

    student_log_probs = F.log_softmax(student / temperature, dim=-1)
    student_probs = student_log_probs.exp()
    terms = {}
    for number, logits in enumerate(teachers.detach().float().unbind(dim=1), start=1):
        teacher_probs = F.softmax(logits / temperature, dim=-1)
        # PyTorch takes the student log probabilities first for KL(teacher || student).
        terms[f"kl{number}"] = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean")
        if mode != "no-cosine":
            similarity = F.cosine_similarity(student_probs, teacher_probs, dim=-1)
            terms[f"cos{number}"] = (1 - similarity).mean()
    return terms


def distillation_loss(
    student, labels, teachers=None, mode="multi", temperature=2.0, weights=(1.0,) * 5
):
    """Return the weighted mean and detached components for logging.

    Student logits have shape [batch, 3]. Teacher logits add a middle axis
    for the teachers. Cross-entropy always uses the unscaled student logits.
    """
    if mode not in MODES or temperature <= 0 or not np.isfinite(temperature):
        raise ValueError("Invalid mode or temperature")
    if student.ndim != 2 or student.shape[1] != 3 or labels.shape != student.shape[:1]:
        raise ValueError("Expected student [N,3] and labels [N]")
    if len(weights) != len(LOSS_NAMES) or any(not np.isfinite(w) or w < 0 for w in weights):
        raise ValueError("Invalid loss weights")

    student = student.float()
    terms = {"ce": F.cross_entropy(student, labels)}
    if mode != "supervised":
        terms.update(_teacher_losses(student, teachers, mode, temperature))

    weight = dict(zip(LOSS_NAMES, weights))
    total_weight = sum(weight[name] for name in terms)
    if total_weight <= 0:
        raise ValueError("Active loss weights sum to zero")
    loss = sum(weight[name] * term for name, term in terms.items()) / total_weight
    return loss, {name: term.detach() for name, term in terms.items()}
