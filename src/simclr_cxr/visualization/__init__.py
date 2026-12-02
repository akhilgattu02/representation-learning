"""Figures for docs/: training curves, comparisons, embeddings and per-image explanations."""

from .abnormality import plot_prediction_report
from .gradcam import grad_cam
from .plots import (plot_contrastive_accuracy, plot_inference_grid, plot_label_efficiency,
                    plot_loss_curves, plot_roc, plot_tsne)
from .sample import plot_sample_prediction

__all__ = ["grad_cam", "plot_contrastive_accuracy", "plot_inference_grid", "plot_label_efficiency",
           "plot_loss_curves", "plot_roc", "plot_tsne", "plot_sample_prediction", "plot_prediction_report"]
