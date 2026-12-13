"""Score a fixed operating point against an independent AP population."""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from ..matching import MatchingStrategy
from ..types import Metrics, PredictMatch
from .ap import APMethod, PRObservation, _compute_map_with_observations
from .confidence import slice_by_conf
from .confusion import get_confusion_matrix


def compute_metrics_from_matches(
    matches: dict[str, list[PredictMatch]],
    classes: list[str],
    best_confidences: dict[str, float],
) -> dict[str, Metrics]:
    """Tally TP/FP/FN per class from match records into ``Metrics`` objects."""
    result: dict[str, Metrics] = {}
    for c in classes:
        m = Metrics()
        m.confidence = best_confidences.get(c, 0.0)
        for match in matches.get(c, []):
            pred_type = match.type.lower()
            setattr(m, pred_type, getattr(m, pred_type) + 1)
        result[c] = m
    return result


@dataclass(frozen=True)
class ScoredPopulation:
    matches: dict[str, list[PredictMatch]]
    metrics: dict[str, Metrics]
    cm: npt.NDArray[np.int64]
    labels: list[str]
    observations: list[PRObservation]


def score_population(
    matches: dict[str, list[PredictMatch]],
    classes: list[str],
    thresholds: dict[str, float],
    *,
    ap_truth: pd.DataFrame,
    ap_predictions: pd.DataFrame,
    images: list[str],
    method: APMethod,
    strategy: MatchingStrategy,
) -> ScoredPopulation:
    """Apply thresholds only to matching evidence. AP always uses unfiltered predictions."""
    sliced = slice_by_conf(matches, classes, thresholds)
    metrics = compute_metrics_from_matches(sliced, classes, thresholds)
    observations = _compute_map_with_observations(ap_truth, ap_predictions, metrics, images, method, strategy)
    cm, labels = get_confusion_matrix(sliced, classes)
    return ScoredPopulation(sliced, metrics, cm, labels, observations)
