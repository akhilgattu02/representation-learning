"""Quality of frozen encoder features: extraction, kNN, and label efficiency."""

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


@torch.no_grad()
def extract_features(probe, ds, device, batch_size=256):
    """(encoder features, probe P(pneumonia)) for every image in `ds`."""
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size)
    feats, probs = [], []
    for x, _ in loader:
        f = probe.encoder(x.to(device))
        feats.append(f.cpu())
        probs.append(probe.head(f).softmax(dim=1)[:, 1].cpu())
    return torch.cat(feats).numpy(), torch.cat(probs).numpy()


def knn_accuracy(f_tr, y_tr, f_te, y_te, k=20) -> float:
    knn = KNeighborsClassifier(n_neighbors=min(k, len(y_tr)), metric="cosine").fit(f_tr, y_tr)
    return float((knn.predict(f_te) == np.asarray(y_te)).mean())


def label_efficiency(f_tr, y_tr, f_te, y_te, fractions=(0.01, 0.1, 1.0), seeds=(0, 1, 2)):
    """Test AUROC (mean, std) of a logistic regression on frozen features, per label fraction."""
    y_tr = np.asarray(y_tr)
    out = {}
    for frac in fractions:
        aucs = []
        for seed in seeds if frac < 1 else (0,):
            idx = (np.arange(len(y_tr)) if frac >= 1 else
                   train_test_split(np.arange(len(y_tr)), train_size=frac, stratify=y_tr,
                                    random_state=seed)[0])
            sc = StandardScaler().fit(f_tr[idx])
            clf = LogisticRegression(max_iter=3000).fit(sc.transform(f_tr[idx]), y_tr[idx])
            aucs.append(roc_auc_score(y_te, clf.predict_proba(sc.transform(f_te))[:, 1]))
        out[frac] = (float(np.mean(aucs)), float(np.std(aucs)))
    return out
