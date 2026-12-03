"""simclr-compare: evaluate the from-scratch and library SimCLR side by side.

Writes logs/comparison.log, docs/results.json and the comparison figures in docs/figures/.
Run after `simclr-train --variant scratch` and `simclr-train --variant library`.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..config import VARIANTS, Variant
from ..evaluation import (METRIC_NAMES, classification_metrics, extract_features, knn_accuracy,
                          label_efficiency, load_run, sample_indices)
from ..models import LinearProbe, build_encoder
from ..utils import resolve_device, setup_logger
from ..visualization import (plot_contrastive_accuracy, plot_inference_grid,
                             plot_label_efficiency, plot_roc, plot_tsne)
from ..visualization.style import VARIANT_LABELS
from .common import (add_data_root, add_device, eval_dataset, load_probe, parser, positive_int,
                     raw_test_dataset)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = parser(__doc__)
    add_data_root(p)
    p.add_argument("--docs-dir", default="docs")
    add_device(p)
    p.add_argument("--fractions", type=float, nargs="+", default=[0.01, 0.1, 1.0],
                   help="label fractions for the label-efficiency study")
    p.add_argument("--num-images", type=positive_int, default=10)
    args = p.parse_args(argv)
    args.device = resolve_device(args.device)
    return args


def md_table(header: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def evaluate_encoder(probe: LinearProbe, variant: Variant,
                     args: argparse.Namespace) -> dict[str, Any]:
    """Frozen-feature evaluations shared by the trained variants and the random baseline."""
    train_ds = eval_dataset("train", variant, args.data_root)
    test_ds = eval_dataset("test", variant, args.data_root)
    y_tr, y_te = np.array(train_ds.labels), np.array(test_ds.labels)
    f_tr, _ = extract_features(probe, train_ds, args.device)
    f_te, p_te = extract_features(probe, test_ds, args.device)
    return dict(y_tr=y_tr, y_te=y_te, f_te=f_te, p_te=p_te,
                knn=knn_accuracy(f_tr, y_tr, f_te, y_te),
                eff=label_efficiency(f_tr, y_tr, f_te, y_te, fractions=args.fractions))


def run(args: argparse.Namespace) -> dict[str, Any]:
    fig_dir = Path(args.docs_dir) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    log = setup_logger("simclr_cxr.compare", "logs/comparison.log")

    evals: dict[str, dict[str, Any]] = {}
    results: dict[str, Any] = {}
    for v in VARIANTS:
        e = evals[v] = evaluate_encoder(load_probe(v, args.device), v, args)
        idx = sample_indices(e["y_te"], args.num_images, seed=0)
        pretrain = load_run("logs", v, "pretrain")
        results[v] = {
            "sample_images": classification_metrics(e["y_te"][idx],
                                                    (e["p_te"][idx] >= 0.5).astype(int),
                                                    e["p_te"][idx]),
            "full_test": classification_metrics(e["y_te"], (e["p_te"] >= 0.5).astype(int),
                                                e["p_te"]),
            "knn20_accuracy": e["knn"],
            "label_efficiency_auroc": {str(k): val for k, val in e["eff"].items()},
            "pretrain": {
                "final_val_contrastive_acc":
                    float(pretrain.epochs["pretrain_val/contrastive_acc"].iloc[-1]),
                "test": pretrain.test,
            },
        }

    # Baseline: untrained (random-init) encoder under the same frozen-feature evaluations
    torch.manual_seed(0)
    rand = LinearProbe(encoder=build_encoder()).eval().to(args.device)
    evals["random"] = evaluate_encoder(rand, "scratch", args)
    results["random_init_baseline"] = {
        "knn20_accuracy": evals["random"]["knn"],
        "label_efficiency_auroc": {str(k): val for k, val in evals["random"]["eff"].items()},
    }

    y_te, n_train = evals["scratch"]["y_te"], len(evals["scratch"]["y_tr"])
    probs = {v: evals[v]["p_te"] for v in VARIANTS}
    plot_contrastive_accuracy({v: load_run("logs", v, "pretrain").epochs for v in VARIANTS},
                              fig_dir / "contrastive_accuracy.png")
    plot_roc(y_te, probs, fig_dir / "roc_curves.png")
    plot_label_efficiency({v: evals[v]["eff"] for v in VARIANTS}, n_train,
                          fig_dir / "label_efficiency.png")
    plot_tsne({v: evals[v]["f_te"] for v in VARIANTS}, y_te, fig_dir / "tsne.png")
    raw = raw_test_dataset(args.data_root)
    idx = sample_indices(y_te, args.num_images, seed=0)
    plot_inference_grid({int(j): raw[int(j)][0] for j in idx}, idx, y_te, probs,
                        fig_dir / "inference_samples.png")

    names = [VARIANT_LABELS[v] for v in VARIANTS]
    for split, title in (("sample_images", f"{args.num_images} inference images (balanced, seed 0)"),
                         ("full_test", f"Full test split ({len(y_te)} images)")):
        log.info(f"\n### {title}\n")
        log.info(md_table(["Metric"] + names,
                          [[k] + [f"{results[v][split][k]:.4f}" for v in VARIANTS]
                           for k in METRIC_NAMES]))
    log.info("\n### Representation quality (frozen encoder)\n")
    cols = [*VARIANTS, "random"]
    rows = [["kNN (k=20, cosine) accuracy"] + [f"{evals[c]['knn']:.4f}" for c in cols]]
    for f in args.fractions:
        rows.append([f"LogReg AUROC, {f:.0%} labels"] +
                    [f"{evals[c]['eff'][f][0]:.4f} ± {evals[c]['eff'][f][1]:.4f}" for c in cols])
    rows.append(["Final val contrastive acc"] +
                [f"{results[v]['pretrain']['final_val_contrastive_acc']:.4f}" for v in VARIANTS]
                + ["—"])
    log.info(md_table(["Metric"] + names + ["Random-init encoder"], rows))

    (Path(args.docs_dir) / "results.json").write_text(json.dumps(results, indent=2))
    log.info(f"\nFigures written to {fig_dir}/")
    return results


def main(argv: Sequence[str] | None = None) -> None:
    run(parse_args(argv))
