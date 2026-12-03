"""Classification metrics, frozen-representation probes and evidence localization."""

from .localization import EvidenceLocalization, localization_report
from .metrics import METRIC_NAMES, classification_metrics, sample_indices
from .representations import extract_features, knn_accuracy, label_efficiency
from .training_logs import STAGES, RunLog, load_run

__all__ = ["EvidenceLocalization", "localization_report", "METRIC_NAMES",
           "classification_metrics", "sample_indices", "extract_features", "knn_accuracy",
           "label_efficiency", "STAGES", "RunLog", "load_run"]
