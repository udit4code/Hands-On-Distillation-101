"""P09–P10. Combine both response orders and score three-class predictions."""

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss

from .data import unswap_scores

CLASS_IDS = [0, 1, 2]


def tta_probs(a, b):
    """Put swapped predictions back in A/B/tie order before averaging."""
    original = a.float().softmax(-1)
    swapped = b.float().softmax(-1)
    return (original + unswap_scores(swapped)) / 2


def _calibration_error(confidence, correct, bins):
    """Weight each confidence bin's accuracy gap by its fraction of examples."""
    # Confidence 1.0 belongs to the last bin.
    bin_ids = np.minimum((confidence * bins).astype(int), bins - 1)
    error = 0.0
    for index in range(bins):
        in_bin = bin_ids == index
        if in_bin.any():
            gap = abs(correct[in_bin].mean() - confidence[in_bin].mean())
            error += in_bin.mean() * gap
    return float(error)


def metrics(labels, probabilities, bins=10):
    """Score one set of predictions, including classes missing from this fold."""
    probabilities = np.asarray(probabilities)
    labels = np.asarray(labels)
    if (
        not len(labels)
        or probabilities.shape != (len(labels), 3)
        or not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or not np.allclose(probabilities.sum(1), 1, atol=1e-5)
        or not np.isin(labels, CLASS_IDS).all()
    ):
        raise ValueError("Invalid probabilities or labels")

    predicted = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    per_class = f1_score(labels, predicted, labels=CLASS_IDS, average=None, zero_division=0)
    return {
        "log_loss": float(log_loss(labels, probabilities, labels=CLASS_IDS)),
        "accuracy": float(accuracy_score(labels, predicted)),
        "macro_f1": float(per_class.mean()),
        "per_class_f1": per_class.tolist(),
        "confusion_matrix": confusion_matrix(labels, predicted, labels=CLASS_IDS).tolist(),
        "ece": _calibration_error(confidence, predicted == labels, bins),
    }
