"""Score a fixed operating point against an independent AP population."""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from ..matching import MatchingStrategy
from ..types import Metrics, PredictMatch
from ..validation import (
    normalize_image_ids,
    normalize_scoped_image_ids,
    validate_ap_method,
    validate_matching_strategy,
    validated_prediction_scores,
    validated_predictions,
)
from .ap import APMethod, PRObservation, _map_validated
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


@dataclass(frozen=True)
class _ScoringFrames:
    """One local snapshot shared by matching and AP. Never cache caller-owned frames."""

    truth: pd.DataFrame
    predictions: pd.DataFrame
    ranking: pd.DataFrame
    images: list[str]


def _scoring_frames(
    truth: pd.DataFrame,
    predictions: pd.DataFrame,
    ranking: pd.DataFrame,
    images: list[str] | None,
) -> _ScoringFrames:
    scores = validated_prediction_scores(predictions, truth)
    scope = pd.DataFrame({"image_name": truth["image_name"].unique() if images is None else images})
    if ranking is predictions:
        gt, fixed, scope = normalize_image_ids(truth, predictions, scope)
        ap = fixed
    else:
        ranked_scores = validated_predictions(ranking)
        gt, fixed, ap, scope = normalize_image_ids(truth, predictions, ranking, scope)
        ap["confidence"] = ranked_scores
    fixed["confidence"] = scores
    return _ScoringFrames(gt, fixed, ap, scope["image_name"].tolist())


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
    validate_ap_method(method)
    validate_matching_strategy(strategy)
    scores = validated_prediction_scores(ap_predictions, ap_truth)
    gt, predictions, scope = normalize_scoped_image_ids(ap_truth, ap_predictions, images)
    predictions["confidence"] = scores
    return _score_validated_population(
        matches,
        classes,
        thresholds,
        ap_truth=gt,
        ap_predictions=predictions,
        images=scope,
        method=method,
        strategy=strategy,
    )


def _score_validated_population(
    matches: dict[str, list[PredictMatch]],
    classes: list[str],
    thresholds: dict[str, float],
    *,
    ap_truth: pd.DataFrame,
    ap_predictions: pd.DataFrame,
    images: list[str] | None,
    method: APMethod,
    strategy: MatchingStrategy,
) -> ScoredPopulation:
    sliced = slice_by_conf(matches, classes, thresholds)
    metrics = compute_metrics_from_matches(sliced, classes, thresholds)
    observations = _map_validated(ap_truth, ap_predictions, metrics, images, method, strategy)
    cm, labels = get_confusion_matrix(sliced, classes)
    return ScoredPopulation(sliced, metrics, cm, labels, observations)
