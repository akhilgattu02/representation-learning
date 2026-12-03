"""Quality of frozen encoder features: extraction, kNN, and label efficiency."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


FloatArray = npt.NDArray[np.floating[Any]]


@torch.no_grad()
def extract_features(probe: Any, ds: torch.utils.data.Dataset[Any], device: torch.device,
                     batch_size: int = 256) -> tuple[FloatArray, FloatArray]:
    """(encoder features, probe P(pneumonia)) for every image in `ds`."""
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size)
    feats, probs = [], []
    for x, _ in loader:
        f = probe.encoder(x.to(device))
        feats.append(f.cpu())
        probs.append(probe.head(f).softmax(dim=1)[:, 1].cpu())
    return torch.cat(feats).numpy(), torch.cat(probs).numpy()


def knn_accuracy(f_tr: FloatArray, y_tr: npt.ArrayLike, f_te: FloatArray, y_te: npt.ArrayLike,
                 k: int = 20) -> float:
    y_tr = np.asarray(y_tr)
    knn = KNeighborsClassifier(n_neighbors=min(k, len(y_tr)), metric="cosine").fit(f_tr, y_tr)
    return float((knn.predict(f_te) == np.asarray(y_te)).mean())


def label_efficiency(f_tr: FloatArray, y_tr: npt.ArrayLike, f_te: FloatArray, y_te: npt.ArrayLike,
                     fractions: Sequence[float] = (0.01, 0.1, 1.0),
                     seeds: Sequence[int] = (0, 1, 2)) -> dict[float, tuple[float, float]]:
    """Test AUROC (mean, std) of a logistic regression on frozen features, per label fraction."""
    y_tr = np.asarray(y_tr)
    out: dict[float, tuple[float, float]] = {}
    for frac in fractions:
        aucs: list[float] = []
        for seed in seeds if frac < 1 else (0,):
            idx = (np.arange(len(y_tr)) if frac >= 1 else
                   train_test_split(np.arange(len(y_tr)), train_size=frac, stratify=y_tr,
                                    random_state=seed)[0])
            sc = StandardScaler().fit(f_tr[idx])
            clf = LogisticRegression(max_iter=3000).fit(sc.transform(f_tr[idx]), y_tr[idx])
            aucs.append(float(roc_auc_score(y_te, clf.predict_proba(sc.transform(f_te))[:, 1])))
        out[frac] = (float(np.mean(aucs)), float(np.std(aucs)))
    return out
