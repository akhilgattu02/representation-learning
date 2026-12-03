"""Figures for docs/: training curves, comparisons, embeddings and per-image explanations."""

from .plots import (plot_contrastive_accuracy, plot_inference_grid, plot_label_efficiency,
                    plot_loss_curves, plot_roc, plot_tsne)
from .report import plot_prediction_report
from .sample import HEAT_CMAP, VariantExplanation, plot_sample_prediction

__all__ = ["plot_contrastive_accuracy", "plot_inference_grid", "plot_label_efficiency",
           "plot_loss_curves", "plot_roc", "plot_tsne", "plot_prediction_report", "HEAT_CMAP",
           "VariantExplanation", "plot_sample_prediction"]
