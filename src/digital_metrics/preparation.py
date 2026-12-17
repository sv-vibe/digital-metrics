"""Frame preparation for native calibration, fixed scoring and unfiltered AP."""

from collections import Counter
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from typing import Literal

import pandas as pd
from detection_dataset_contract.evaluation import assign_source_ids as assign_source_ids
from detection_dataset_contract.evaluation import prepare_scoring_rows, validate_split_membership

from .calibration import ConfidenceCalibrator
from .matching import MatchingStrategy, compute_iou_matrix, find_duplicates_bboxes, match_boxes
from .preprocess import PredictionPreprocessor
from .scoring import ConfidenceOptimization
from .validation import (
    BBOX_COLS,
    normalize_image_ids,
    validate_option,
)


@dataclass(frozen=True)
class PreparedEvaluation:
    """Scoped source copies and their identified prepared and AP populations."""

    images: list[str]
    source_ground_truth: pd.DataFrame
    source_predictions: pd.DataFrame
    ground_truth: pd.DataFrame
    predictions: pd.DataFrame
    ap_predictions: pd.DataFrame
    excluded_ground_truth: dict[str, str]
    excluded_predictions: dict[str, str]

    @property
    def reason_counts(self) -> dict[str, int]:
        return dict(Counter((*self.excluded_ground_truth.values(), *self.excluded_predictions.values())))


def duplicate_indices(rows: pd.DataFrame, *, group_by: list[str]) -> list[Hashable]:
    """Collect original row indices. Callers own eligibility and grouping policy."""
    duplicates: list[Hashable] = []
    for _, group in rows.groupby(group_by, sort=False):
        if len(group) < 2:
            continue
        boxes = group[BBOX_COLS].to_numpy(dtype=float)
        positions = find_duplicates_bboxes(compute_iou_matrix(boxes, boxes))
        duplicates.extend(group.iloc[positions].index)
    return duplicates


def prepare_evaluation(
    ground_truth: pd.DataFrame,
    predictions: pd.DataFrame,
    *,
    images: Sequence[str],
    split: str | None = None,
    deduplicate: bool = False,
    conf_threshold: float | None = None,
    nms_containment_threshold: float | None = None,
    nms_iou_threshold: float | None = None,
    confidence_representation: Literal["normalized", "source"] = "normalized",
) -> PreparedEvaluation:
    """Prepare an explicit image population and preserve each source occurrence.

    When supplied, 'split' selects GT rows within the scope (e.g. validation
    replay). Training and other named splits may reuse images; validation and
    test ownership must be disjoint when the input supplies both split labels.
    Both confidence_representation options use float32 for scientific decisions.
    Source rows retain their original confidence values.
    """
    validate_option("confidence_representation", confidence_representation, ("normalized", "source"))
    src_gt = assign_source_ids(ground_truth, row_type="ground_truth")
    src_preds = assign_source_ids(predictions, row_type="prediction")
    src_gt, src_preds, scope = normalize_image_ids(src_gt, src_preds, pd.DataFrame({"image_name": list(images)}))
    if scope["image_name"].duplicated().any():
        raise ValueError("Image scope must contain distinct image names")
    if "split" in src_gt:
        validate_split_membership(src_gt)
    src_gt = src_gt.reset_index(drop=True)
    src_preds = src_preds.reset_index(drop=True)
    ap_preds, excluded_preds = prepare_scoring_rows(src_preds, src_gt)
    processor = PredictionPreprocessor(
        conf_threshold=conf_threshold,
        nms_containment_threshold=nms_containment_threshold,
        nms_iou_threshold=nms_iou_threshold,
    )
    prepared_preds = processor._process_validated(ap_preds, ap_preds["confidence"].to_numpy()).reset_index(drop=True)
    for source_id in ap_preds.loc[~ap_preds["source_row_id"].isin(prepared_preds["source_row_id"]), "source_row_id"]:
        excluded_preds[source_id] = "prediction_preprocessing"

    # Matching indices identify rows of the full prepared prediction table.
    # Select a split after preprocessing so replaying a split can join those IDs.
    src_preds = src_preds[src_preds["image_name"].isin(scope["image_name"])].copy()
    scoped_ids = set(src_preds["source_row_id"])
    excluded_preds = {key: value for key, value in excluded_preds.items() if key in scoped_ids}
    prepared_preds = prepared_preds[prepared_preds["source_row_id"].isin(scoped_ids)].copy()
    ap_preds = ap_preds[ap_preds["source_row_id"].isin(scoped_ids)].copy()

    duplicates = duplicate_indices(src_gt.dropna(subset=BBOX_COLS), group_by=["image_name"]) if deduplicate else []
    if split is not None:
        if "split" not in src_gt or split not in set(src_gt["split"].dropna()):
            raise ValueError(f"Unknown ground-truth split {split!r}")
        src_gt = src_gt[src_gt["split"] == split]
        unknown = set(scope["image_name"]) - set(src_gt["image_name"])
        if unknown:
            raise ValueError(f"Image scope contains images outside split {split!r}: {sorted(unknown)}")
    src_gt = src_gt[src_gt["image_name"].isin(scope["image_name"])].copy()
    removed = src_gt.index.isin(duplicates)
    excluded_gt = dict.fromkeys(src_gt.loc[removed, "source_row_id"], "duplicate_ground_truth")
    prepared_gt = src_gt.loc[~removed].reset_index(drop=True)
    return PreparedEvaluation(
        scope["image_name"].tolist(),
        src_gt,
        src_preds,
        prepared_gt,
        prepared_preds,
        ap_preds,
        excluded_gt,
        excluded_preds,
    )


def calibrate_frames(
    prepared: PreparedEvaluation,
    *,
    classes: Sequence[str],
    iou_threshold: float = 0.5,
    matching_strategy: MatchingStrategy = "greedy",
    confidence_optimization: ConfidenceOptimization = "per_class",
) -> dict[str, float]:
    """Fit thresholds once using only the supplied calibration population."""
    scope = set(prepared.images)
    if not scope or len(scope) != len(prepared.images) or scope != set(prepared.source_ground_truth["image_name"]):
        raise ValueError("Calibration image scope must match its source ground-truth population")
    if not prepared.predictions["image_name"].isin(scope).all():
        raise ValueError("Calibration requires prepared ground truth and predictions in its image scope")
    return calibrate_population(
        prepared.ground_truth,
        prepared.predictions,
        images=prepared.images,
        classes=classes,
        iou_threshold=iou_threshold,
        matching_strategy=matching_strategy,
        confidence_optimization=confidence_optimization,
    )


def calibrate_population(
    ground_truth: pd.DataFrame,
    predictions: pd.DataFrame,
    *,
    images: list[str],
    classes: Sequence[str],
    iou_threshold: float,
    matching_strategy: MatchingStrategy,
    confidence_optimization: ConfidenceOptimization,
) -> dict[str, float]:
    """Validate all predictions at matching entry, then restrict matching to calibration images."""
    if ground_truth.empty or not ground_truth["image_name"].isin(images).all():
        raise ValueError("Calibration requires prepared ground truth and predictions in its image scope")
    validate_option("confidence_optimization", confidence_optimization, ("per_class", "global"))
    matches = match_boxes(
        ground_truth,
        predictions,
        iou_threshold,
        strategy=matching_strategy,
        split_image_names=images,
    )
    return ConfidenceCalibrator(
        classes=list(classes),
        iou_threshold=iou_threshold,
        matching_strategy=matching_strategy,
        confidence_optimization=confidence_optimization,
    ).find_from_matches(matches)
