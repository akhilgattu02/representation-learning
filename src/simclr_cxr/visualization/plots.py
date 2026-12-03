"""Comparison and training-curve figures."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
from matplotlib.ticker import MaxNLocator
from sklearn.manifold import TSNE
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler

from ..config import Variant
from ..domain import CLASS_NAMES
from ..evaluation import RunLog
from .style import (CLASS_COLORS, GRID, INK, INK_2, SURFACE, VARIANT_COLORS, VARIANT_LABELS,
                    bare, plt, save)

# Per stage: (metric prefix, y label, how the tested checkpoint was selected on validation)
_STAGES = {
    "pretrain": ("pretrain", "NT-Xent loss", ("pretrain_val/loss", "min")),
    "probe": ("probe", "Cross-entropy loss", ("probe_val/auroc", "max")),
}


def plot_loss_curves(runs: Mapping[Variant, Mapping[str, RunLog]], path: str | Path) -> None:
    """2x2 grid: rows = stage (SimCLR pretraining, linear probe), cols = variant.

    Each panel shows train (solid) and validation (dashed) loss per epoch, plus the test loss
    as a diamond at the epoch whose checkpoint was evaluated on the test split.
    `runs[variant][stage]` is a RunLog.
    """
    variants = list(runs)
    fig, axes = plt.subplots(2, len(variants), figsize=(5.2 * len(variants), 7.4), squeeze=False)
    for col, v in enumerate(variants):
        color = VARIANT_COLORS[v]
        for row, (stage, (prefix, ylabel, (sel_col, sel_mode))) in enumerate(_STAGES.items()):
            ax, run = axes[row][col], runs[v][stage]
            ep = run.epochs
            x = ep.index + 1
            ax.plot(x, ep[f"{prefix}_train/loss"], color=color, label="train")
            ax.plot(x, ep[f"{prefix}_val/loss"], color=color, ls="--", label="validation")
            sel = ep[sel_col]
            best = int(sel.idxmin() if sel_mode == "min" else sel.idxmax()) + 1
            test_loss = run.test.get(f"{prefix}_test/loss")
            if test_loss is not None:
                ax.plot([best], [test_loss], marker="D", ms=8, color=color, ls="none",
                        markeredgecolor=SURFACE, markeredgewidth=1.5, label="test (selected ckpt)")
                # Label on the side away from the curves so it never sits on a line
                below = test_loss < ep[f"{prefix}_val/loss"].loc[best - 1]
                ax.annotate(f"test {test_loss:.3f}", (best, test_loss),
                            xytext=(-10, 0) if below else (0, 10), textcoords="offset points",
                            ha="right" if below else "center", va="center" if below else "bottom",
                            fontsize=9, color=INK)
            ax.set_xlim(0, x[-1] + 1)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.set(xlabel="Epoch", ylabel=ylabel)
            stage_name = "SimCLR pretraining" if stage == "pretrain" else "Linear probe"
            ax.set_title(f"{VARIANT_LABELS[v]} · {stage_name}", color=color, pad=10)
            ax.legend(loc="best", fontsize=8.5)
    fig.suptitle("Train / validation / test loss", x=0.01, ha="left", fontweight="bold",
                 fontsize=13)
    fig.tight_layout(h_pad=2.0)
    save(fig, path)


def plot_contrastive_accuracy(curves: Mapping[Variant, pd.DataFrame], path: str | Path) -> None:
    """Validation positive-pair top-1 accuracy per pretraining epoch, one line per variant."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for v, df in curves.items():
        s = df["pretrain_val/contrastive_acc"].dropna()
        ax.plot(s.index + 1, s.values * 100, color=VARIANT_COLORS[v], label=VARIANT_LABELS[v])
        ax.annotate(f"{VARIANT_LABELS[v]}  {s.values[-1] * 100:.1f}%",
                    (s.index[-1] + 1, s.values[-1] * 100), xytext=(6, 0),
                    textcoords="offset points", va="center", color=INK, fontsize=9)
    ax.set(xlabel="Pretraining epoch", ylabel="Positive-pair top-1 accuracy (%)", ylim=(0, 100))
    ax.set_title("Contrastive accuracy on validation views", pad=12)
    ax.legend(loc="upper left")
    n_epochs = max(len(d) for d in curves.values())
    ax.set_xlim(0, n_epochs * 1.28 + 1)
    fig.tight_layout()
    save(fig, path)


def plot_roc(y: npt.ArrayLike, probs: Mapping[Variant, npt.NDArray[np.floating]],
             path: str | Path) -> None:
    y = np.asarray(y)
    fig, ax = plt.subplots(figsize=(5, 4.6))
    ax.plot([0, 1], [0, 1], color=GRID, lw=1.2, ls="--")
    for v, p in probs.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, color=VARIANT_COLORS[v],
                label=f"{VARIANT_LABELS[v]} (AUROC {roc_auc_score(y, p):.3f})")
    ax.set(xlabel="False positive rate (1 − specificity)", ylabel="True positive rate (sensitivity)",
           xlim=(0, 1), ylim=(0, 1.02))
    ax.set_title(f"ROC — full test split ({len(y)} images)", pad=12)
    ax.legend(loc="lower right")
    fig.tight_layout()
    save(fig, path)


def plot_label_efficiency(eff: Mapping[Variant, Mapping[float, tuple[float, float]]], n_train: int,
                          path: str | Path) -> None:
    """Grouped bars of test AUROC vs. fraction of labels; `eff[variant][fraction] = (mean, std)`."""
    fig, ax = plt.subplots(figsize=(7.4, 4))
    fracs = sorted(next(iter(eff.values())))
    x = np.arange(len(fracs))
    w = 0.8 / len(eff)
    lo = min(m - s for res in eff.values() for m, s in res.values())
    floor = max(0.0, np.floor((lo - 0.05) * 20) / 20)
    for i, (v, res) in enumerate(eff.items()):
        means = [res[f][0] for f in fracs]
        errs = [res[f][1] for f in fracs]
        bars = ax.bar(x + (i - (len(eff) - 1) / 2) * (w + 0.02), means, w, yerr=errs,
                      color=VARIANT_COLORS[v], label=VARIANT_LABELS[v],
                      error_kw=dict(ecolor=INK_2, lw=1, capsize=3))
        for b, m in zip(bars, means):
            ax.text(b.get_x() + b.get_width() / 2, floor + 0.005, f"{m:.3f}", ha="center",
                    va="bottom", fontsize=8, color=SURFACE, fontweight="bold")
    ax.set_xticks(x, [f"{f:.0%} ({int(round(f * n_train))} imgs)" for f in fracs])
    ax.set(xlabel="Labelled training images used", ylabel="Test AUROC", ylim=(floor, 1.0))
    ax.set_title("Label efficiency of frozen features", pad=12)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    save(fig, path)


def plot_tsne(embeds: Mapping[Variant, npt.NDArray[np.floating]], y: npt.ArrayLike,
              path: str | Path) -> None:
    """Side-by-side t-SNE of frozen features, colored by (unseen-in-pretraining) class."""
    y = np.asarray(y)
    fig, axes = plt.subplots(1, len(embeds), figsize=(5 * len(embeds), 4.6), squeeze=False)
    for ax, (v, f) in zip(axes[0], embeds.items()):
        perplexity = min(30.0, (len(f) - 1) / 3)
        z = TSNE(n_components=2, init="pca", perplexity=perplexity, random_state=0).fit_transform(
            StandardScaler().fit_transform(f))
        for c in (0, 1):
            m = y == c
            ax.scatter(z[m, 0], z[m, 1], s=10, color=CLASS_COLORS[c], label=CLASS_NAMES[c],
                       alpha=0.85, linewidths=0.4, edgecolors=SURFACE)
        for c in (0, 1):  # direct labels at class medians (aqua is < 3:1 on the surface)
            cx, cy = np.median(z[y == c], axis=0)
            ax.text(cx, cy, CLASS_NAMES[c], ha="center", va="center", fontsize=10,
                    fontweight="bold", color=INK,
                    bbox=dict(boxstyle="round,pad=0.25", fc=SURFACE, ec=GRID, alpha=0.9))
        ax.set_title(VARIANT_LABELS[v], color=VARIANT_COLORS[v], pad=8)
        bare(ax)
    axes[0][0].legend(loc="lower left", markerscale=2)
    fig.suptitle("t-SNE of frozen 512-d SimCLR features — test split", x=0.01, ha="left",
                 fontweight="bold", fontsize=12)
    fig.tight_layout()
    save(fig, path)


def plot_inference_grid(images: Mapping[int, object], idx: Sequence[int] | npt.NDArray[np.integer],
                        y: npt.NDArray[np.integer], probs: Mapping[Variant, npt.NDArray[np.floating]],
                        path: str | Path) -> None:
    """The N inference images with true label and each model's P(pneumonia)."""
    cols = 5
    rows = int(np.ceil(len(idx) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(11, 3.1 * rows), squeeze=False)
    for ax in axes.flat:
        bare(ax)
    for ax, j in zip(axes.flat, idx):
        ax.imshow(images[int(j)], cmap="gray")
        ax.set_title(f"#{j}  true: {CLASS_NAMES[y[j]]}", fontsize=9, color=INK, loc="center")
        lines = [f"{v}: {p[j]:.2f} {'✓' if int(p[j] >= 0.5) == y[j] else '✗'}"
                 for v, p in probs.items()]
        ax.set_xlabel("\n".join(lines), fontsize=8.5, color=INK_2)
    fig.suptitle(f"The {len(idx)} inference images — P(pneumonia) from each model", x=0.01,
                 ha="left", fontweight="bold", fontsize=12)
    fig.tight_layout(h_pad=2.5)
    save(fig, path)
