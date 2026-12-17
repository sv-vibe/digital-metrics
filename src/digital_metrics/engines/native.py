"""Native scoring engine: custom matching, calibration, mAP, kappa, CM."""

import numpy as np
from loguru import logger
from tqdm import tqdm

from ..calibration import ConfidenceCalibrator
from ..matching import MatchingStrategy
from ..matching.matching import _match_validated
from ..scoring import APMethod, compute_kappa
from ..scoring.population import _score_validated_population, _scoring_frames
from ..types import Metrics
from ..validation import BBOX_COLS, validate_ap_method, validate_iou, validate_matching_strategy
from .base import EvaluationResult, ScoringInputs


class NativeEngine:
    """This library's own evaluation pipeline (the default ``backend=None``)."""

    def __init__(
        self,
        *,
        classes: list[str],
        iou_threshold: float,
        matching_strategy: MatchingStrategy,
        ap_method: APMethod,
        skip_cohen_kappa: bool,
        calibrator: ConfidenceCalibrator,
    ) -> None:
        self._classes = classes
        self._iou_threshold = iou_threshold
        self._matching_strategy = matching_strategy
        self._ap_method = ap_method
        self._skip_cohen_kappa = skip_cohen_kappa
        self._calibrator = calibrator

    def resolve_calibration_split(self, calibration_split: str | None) -> str | None:
        """The native engine calibrates on any split, so this is a no-op."""
        return calibration_split

    def run(self, inputs: ScoringInputs) -> EvaluationResult:
        gt_df = inputs.gt_df
        preds_df = inputs.preds_df
        validate_iou(self._iou_threshold)
        validate_matching_strategy(self._matching_strategy)
        validate_ap_method(self._ap_method)
        frames = _scoring_frames(gt_df, preds_df, inputs.raw_preds_df, None)
        split_image_names = frames.images

        logger.info("Matching boxes...")
        matches = _match_validated(
            frames.truth,
            frames.predictions,
            self._iou_threshold,
            strategy=self._matching_strategy,
            split_image_names=split_image_names,
        )
        logger.info("Matching complete.")

        best_confidences = {c: 0.0 for c in self._classes}
        if inputs.calibration_split is not None:
            best_confidences = self._calibrator.calibrate_native(
                inputs.split_df, inputs.calibration_split, gt_df, preds_df
            )
        elif inputs.find_best_confs:
            logger.info("Finding best confidence thresholds (in-sample)...")
            best_confidences = self._calibrator.find_from_matches(matches)
            logger.info("Best thresholds found.")

        scored = _score_validated_population(
            matches,
            self._classes,
            best_confidences,
            ap_truth=frames.truth,
            ap_predictions=frames.ranking,
            images=split_image_names,
            method=self._ap_method,
            strategy=self._matching_strategy,
        )
        self._compute_cohen_kappa(scored.metrics, inputs)
        return EvaluationResult(
            metrics=scored.metrics,
            best_confidences=best_confidences,
            cm=scored.cm,
            class_labels=scored.labels,
            matches=scored.matches,
            unfiltered_matches=matches,
        )

    def _compute_cohen_kappa(self, metrics: dict[str, Metrics], inputs: ScoringInputs) -> None:
        # Sentinel -1 for every class (including any absent from this split), so
        # the column is uniform when kappa is skipped.
        if self._skip_cohen_kappa:
            for m in metrics.values():
                m.cohen_kappa = -1
            return

        gt_df = inputs.gt_df
        preds_df = inputs.preds_df
        missing = {"image_width", "image_height"} - set(gt_df.columns)
        if missing:
            raise ValueError(
                f"Cohen's kappa needs the optional column(s) {sorted(missing)} in the "
                "ground-truth DataFrame (image pixel dimensions for the masks). Add them "
                "or keep skip_cohen_kappa=True."
            )

        # dropna: empty images carry a placeholder GT row with a NA label that
        # names no class, so it has no Metrics entry to write the kappa into.
        for c in tqdm(
            gt_df["instance_label"].dropna().unique(),
            desc="Computing Cohen's Kappa",
            total=gt_df["instance_label"].nunique(),
        ):
            kappas: list[float] = []
            class_gt = gt_df[gt_df["instance_label"] == c]
            preds_gt = preds_df[preds_df["instance_label"] == c]

            for image_name in class_gt["image_name"].unique():
                gt_boxes = class_gt[class_gt["image_name"] == image_name]
                pred_boxes = preds_gt[preds_gt["image_name"] == image_name]
                # Plain (n, 4) arrays: compute_kappa indexes each box positionally.
                gt_box_list = gt_boxes[BBOX_COLS].to_numpy(np.float64)
                pred_box_list = pred_boxes[BBOX_COLS].to_numpy(np.float64)
                # Use this image's own dimensions, not the first image's.
                kappa = compute_kappa(
                    gt_box_list,
                    pred_box_list,
                    (int(gt_boxes.iloc[0]["image_width"]), int(gt_boxes.iloc[0]["image_height"])),
                )
                kappas.append(kappa)

            metrics[c].cohen_kappa = float(np.mean(kappas)) if kappas else -1.0
            logger.debug(f"Kappa for {c}: {metrics[c].cohen_kappa}")
