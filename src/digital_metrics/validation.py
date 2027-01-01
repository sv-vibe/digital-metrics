"""Metric settings and compatibility exports for the shared detection table contracts."""

import math
from collections.abc import Sequence

import pandas as pd
from detection_dataset_contract.evaluation import (
    BBOX_COLS,
    REQUIRED_COLS_GT,
    REQUIRED_COLS_PREDS,
    is_real_score_scalar,
    normalize_image_ids,
    normalize_scoped_image_ids,
    prediction_confidence,
    validate_dataframes,
    validate_row_index,
    validate_split_ownership,
    validated_prediction_scores,
    validated_predictions,
)

__all__ = [
    "BBOX_COLS",
    "REQUIRED_COLS_GT",
    "REQUIRED_COLS_PREDS",
    "drop_na_labels",
    "in_unit_interval",
    "is_real_score_scalar",
    "normalize_image_ids",
    "normalize_scoped_image_ids",
    "prediction_confidence",
    "validate_ap_method",
    "validate_dataframes",
    "validate_iou",
    "validate_matching_strategy",
    "validate_option",
    "validate_row_index",
    "validate_split",
    "validate_split_ownership",
    "validated_prediction_scores",
    "validated_predictions",
]


def validate_option(name: str, value: str, allowed: Sequence[str]) -> None:
    if value not in allowed:
        raise ValueError(f"{name} must be one of {tuple(allowed)}, got {value!r}.")


def validate_matching_strategy(value: str) -> None:
    validate_option("matching_strategy", value, ("ultralytics", "greedy", "iou_prior", "hungarian"))


def validate_ap_method(value: str) -> None:
    validate_option("ap_method", value, ("ultralytics", "interp", "continuous"))


def in_unit_interval(value: float) -> bool:
    return math.isfinite(value) and 0 <= value <= 1


def validate_iou(value: float) -> None:
    if not in_unit_interval(value):
        raise ValueError("iou_threshold must be finite and in [0, 1].")


def validate_split(frame: pd.DataFrame, split: str) -> None:
    if split == "all":
        return
    if "split" not in frame:
        raise ValueError(f"split={split!r} requires a 'split' column.")
    if split not in set(frame["split"].dropna()):
        raise ValueError(f"Requested split {split!r} is unavailable.")


def drop_na_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows whose ``instance_label`` is ``NA``.

    Empty images carry a placeholder ground-truth row with a ``NA`` label purely
    to keep the image in scope. It names no class, so it must not reach code that
    sorts, indexes or maps labels. Scope the image set *before* calling this.

    Args:
        df: Ground-truth or predictions DataFrame.

    Returns:
        The DataFrame without the ``NA``-label rows (the original object when
        there are none).
    """
    mask = df["instance_label"].notna()
    return df if bool(mask.all()) else df[mask]
