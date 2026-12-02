"""Binary classification metrics (positive class = pneumonia) and test-set sampling."""

import numpy as np
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score)

METRIC_NAMES = ("accuracy", "precision", "recall_sensitivity", "specificity", "f1", "auroc")


def classification_metrics(y_true, y_pred, y_prob) -> dict[str, float]:
    m = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall_sensitivity": recall_score(y_true, y_pred, zero_division=0),
        "specificity": recall_score(y_true, y_pred, pos_label=0, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
    m["auroc"] = roc_auc_score(y_true, y_prob) if len(set(y_true)) > 1 else float("nan")
    return {k: float(v) for k, v in m.items()}


def sample_indices(labels, num_images: int, seed: int) -> np.ndarray:
    """Class-balanced random sample so every metric (incl. AUROC/specificity) is defined."""
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    per_class = num_images // 2
    idx = np.concatenate([rng.choice(np.where(labels == c)[0], n, replace=False)
                          for c, n in ((0, per_class), (1, num_images - per_class))])
    rng.shuffle(idx)
    return idx
