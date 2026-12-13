"""Metric computations: AP/mAP, Cohen's kappa, confidence search, confusion matrix."""

from .ap import APMethod, PRObservation, build_pr_observations, compute_ap, compute_map
from .confidence import (
    ConfidenceOptimization,
    find_best_confidences,
    find_best_global_confidence,
    slice_by_conf,
)
from .confusion import get_confusion_matrix, get_confusions
from .kappa import compute_kappa
from .population import compute_metrics_from_matches, score_population

__all__ = [
    "compute_metrics_from_matches",
    "score_population",
    "APMethod",
    "PRObservation",
    "build_pr_observations",
    "ConfidenceOptimization",
    "compute_ap",
    "compute_kappa",
    "compute_map",
    "find_best_confidences",
    "find_best_global_confidence",
    "get_confusion_matrix",
    "get_confusions",
    "slice_by_conf",
]
