"""Fixed native evaluation without calibration, preprocessing or application policy."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from .matching import MatchingStrategy
from .matching.matching import _match_validated
from .scoring import APMethod
from .scoring.ap import PRObservation, _ordered_observations
from .scoring.population import _score_validated_population, _scoring_frames
from .types import Metrics, PredictMatch
from .validation import (
    BBOX_COLS,
    in_unit_interval,
    validate_ap_method,
    validate_iou,
    validate_matching_strategy,
)


@dataclass(frozen=True)
class FixedEvaluationResult:
    """Exact fixed-threshold evidence plus independent unfiltered AP observations."""

    metrics: dict[str, Metrics]
    matches: dict[str, list[PredictMatch]]
    unfiltered_matches: dict[str, list[PredictMatch]]
    cm: npt.NDArray[np.int64]
    class_labels: list[str]
    gt_status: pd.DataFrame
    pred_status: pd.DataFrame
    pr_curves: list[PRObservation]


def evaluate_fixed(
    gt_df: pd.DataFrame,
    prepared_predictions: pd.DataFrame,
    ap_predictions: pd.DataFrame,
    *,
    classes: list[str],
    thresholds: Mapping[str, float],
    split_image_names: list[str] | None = None,
    iou_threshold: float = 0.5,
    matching_strategy: MatchingStrategy = "greedy",
    ap_method: APMethod = "interp",
    skip_cohen_kappa: bool = True,
) -> FixedEvaluationResult:
    """Score frozen thresholds with distinct fixed and unfiltered AP populations.

    The caller supplies scoped truth, geometry-valid unfiltered AP predictions
    and optionally preprocessed fixed predictions. No calibration, label
    restoration, unknown-class policy or source lineage is applied. Missing
    thresholds retain the existing slice_by_conf default of zero. Inputs and
    their row IDs are preserved; output statuses join using those row IDs.
    """
    validate_iou(iou_threshold)
    validate_matching_strategy(matching_strategy)
    validate_ap_method(ap_method)
    if not skip_cohen_kappa:
        raise ValueError("Fixed evaluation currently requires skip_cohen_kappa=True")
    for name, threshold in thresholds.items():
        if not in_unit_interval(threshold):
            raise ValueError(f"Threshold for {name!r} must be finite and in [0, 1]")
    frames = _scoring_frames(gt_df, prepared_predictions, ap_predictions, split_image_names)
    image_names = frames.images
    truth = frames.truth[frames.truth["image_name"].isin(image_names)]
    predictions = frames.predictions
    unfiltered_matches = _match_validated(
        truth,
        predictions,
        iou_threshold,
        strategy=matching_strategy,
        split_image_names=image_names,
    )
    scored = _score_validated_population(
        unfiltered_matches,
        classes,
        dict(thresholds),
        ap_truth=truth.dropna(subset=BBOX_COLS),
        ap_predictions=frames.ranking,
        images=image_names,
        method=ap_method,
        strategy=matching_strategy,
    )
    gt_status, pred_status = _statuses(truth, predictions, classes, scored.matches)
    return FixedEvaluationResult(
        metrics=scored.metrics,
        matches=scored.matches,
        unfiltered_matches=unfiltered_matches,
        cm=scored.cm,
        class_labels=scored.labels,
        gt_status=gt_status,
        pred_status=pred_status,
        pr_curves=_ordered_observations(scored.observations, classes, ap_method),
    )


def _statuses(
    truth: pd.DataFrame,
    predictions: pd.DataFrame,
    classes: list[str],
    matches: dict[str, list[PredictMatch]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    detected = {m.gt_index for records in matches.values() for m in records if m.type == "TP"}
    scored_gt = truth.dropna(subset=BBOX_COLS)
    scored_gt = scored_gt[scored_gt["instance_label"].isin(classes)]
    gt_status = pd.DataFrame(
        {
            "gt_index": scored_gt.index.to_numpy(),
            "image_name": scored_gt["image_name"].to_numpy(),
            "instance_label": scored_gt["instance_label"].to_numpy(),
            "detected": scored_gt.index.isin(detected),
        }
    )
    # Prediction identity is its supplied index; keep caller row order. This
    # accepts the legacy library's arbitrary hashable IDs without coercion.
    surviving = {m.pred_index: m.type == "TP" for records in matches.values() for m in records if m.pred_index != -1}
    scored_preds = predictions.loc[predictions.index.isin(surviving)]
    pred_status = pd.DataFrame(
        {
            "pred_index": scored_preds.index.to_numpy(),
            "image_name": scored_preds["image_name"].to_numpy(),
            "instance_label": scored_preds["instance_label"].to_numpy(),
            "is_tp": [surviving[index] for index in scored_preds.index],
        }
    )
    # An empty comprehension yields an object column; the status contract is bool.
    return gt_status, pred_status.astype({"is_tp": bool})
