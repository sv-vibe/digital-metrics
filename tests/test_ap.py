import numpy as np
import pandas as pd
import pytest

from digital_metrics.scoring import APMethod, compute_ap, compute_map
from digital_metrics.scoring import ap as ap_module
from digital_metrics.types import Metrics

_BBOX = ["bbox_x_tl", "bbox_y_tl", "bbox_x_br", "bbox_y_br"]
_GT_COLS = ["image_name", "instance_label", *_BBOX, "split"]
_PRED_COLS = ["image_name", "instance_label", *_BBOX, "confidence"]


def test_ap_perfect_detector() -> None:
    # Recall rises from 0→1 with precision held at 1 → AP = 1.0
    recall = np.array([0.1, 0.2, 0.5, 1.0])
    precision = np.array([1.0, 1.0, 1.0, 1.0])
    assert compute_ap(recall, precision) == pytest.approx(1.0)


def test_ap_zero_precision() -> None:
    # All predictions are wrong; precision = 0 everywhere → AP = 0
    recall = np.array([0.0, 0.5, 1.0])
    precision = np.array([0.0, 0.0, 0.0])
    assert compute_ap(recall, precision) == pytest.approx(0.0)


def test_ap_in_unit_interval() -> None:
    rng = np.random.default_rng(42)
    recall = np.sort(rng.uniform(0, 1, 20))
    precision = rng.uniform(0, 1, 20)
    ap = compute_ap(recall, precision)
    assert 0.0 <= ap <= 1.0


def _make_perfect_dataset() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Perfect detector: one class, preds exactly match GTs."""
    cols_gt = _GT_COLS
    gt = pd.DataFrame(
        [("img1", "cat", 0, 0, 100, 100, "test"), ("img2", "cat", 0, 0, 100, 100, "test")],
        columns=cols_gt,
    )
    cols_p = _PRED_COLS
    preds = pd.DataFrame(
        [("img1", "cat", 0, 0, 100, 100, 0.99), ("img2", "cat", 0, 0, 100, 100, 0.95)],
        columns=cols_p,
    )
    return gt, preds


def test_compute_map_perfect() -> None:
    gt, preds = _make_perfect_dataset()
    metrics: dict[str, Metrics] = {"cat": Metrics()}
    compute_map(gt, preds, metrics)
    assert metrics["cat"].ap50 == pytest.approx(1.0, abs=1e-6)
    assert metrics["cat"].ap75 == pytest.approx(1.0, abs=1e-6)
    assert 0.0 <= metrics["cat"].ap50_95 <= 1.0


def test_compute_map_all_fp() -> None:
    """All predictions are FP (wrong location) → mAP ≈ 0."""
    cols_gt = _GT_COLS
    gt = pd.DataFrame(
        [("img1", "cat", 0, 0, 100, 100, "test")],
        columns=cols_gt,
    )
    cols_p = _PRED_COLS
    preds = pd.DataFrame(
        [("img1", "cat", 500, 500, 600, 600, 0.9)],  # no overlap with GT
        columns=cols_p,
    )
    metrics: dict[str, Metrics] = {"cat": Metrics()}
    compute_map(gt, preds, metrics)
    assert metrics["cat"].ap50 == pytest.approx(0.0, abs=1e-6)


def test_compute_map_ignores_predictions_outside_split() -> None:
    """Predictions for images outside gt_df must not be scored as FP.

    Real workflows often run inference once over the whole dataset, so
    preds_df may contain rows for train/test images while gt_df is scoped
    to e.g. "val". Those foreign predictions must be dropped before scoring,
    not counted as false positives (which would crater AP) nor interleaved
    into the confidence-sorted precision-recall curve.
    """
    cols_gt = _GT_COLS
    # Only "img1" belongs to the evaluated split; "img_other" does not appear
    # in gt_df at all (e.g. it's a train/test image).
    gt = pd.DataFrame(
        [("img1", "cat", 0, 0, 100, 100, "val")],
        columns=cols_gt,
    )
    cols_p = _PRED_COLS
    preds = pd.DataFrame(
        [
            ("img1", "cat", 0, 0, 100, 100, 0.99),  # perfect match → TP
            # Foreign predictions for an image outside this split, at very
            # high confidence so they would dominate a confidence-sorted
            # cumulative curve and would be marked FP if not filtered out.
            ("img_other", "cat", 10, 10, 110, 110, 0.999),
            ("img_other", "cat", 200, 200, 300, 300, 0.998),
        ],
        columns=cols_p,
    )
    metrics: dict[str, Metrics] = {"cat": Metrics()}
    compute_map(gt, preds, metrics)

    # A single TP and nothing else in-split → perfect AP, unaffected by the
    # foreign high-confidence predictions for img_other.
    assert metrics["cat"].ap50 == pytest.approx(1.0, abs=1e-6)
    assert metrics["cat"].ap75 == pytest.approx(1.0, abs=1e-6)


def test_compute_map_class_absent_from_split_is_nan() -> None:
    """A class with zero GT instances in this split must be NaN, not 0.0.

    Evaluation.metrics is keyed by all classes in split_df (across every
    split), but compute_map only scores classes present in the *current*
    split's GT. Classes absent here were never evaluated for AP — reporting
    0.0 would silently drag down a class-averaged mAP (nanmean must skip them
    to match how YOLO reports mAP50: mean only over classes seen in val).
    """
    gt, preds = _make_perfect_dataset()
    # "dog" never appears in gt — simulates a class present in split_df overall
    # (e.g. only in train/test) but absent from this evaluation split.
    metrics: dict[str, Metrics] = {"cat": Metrics(), "dog": Metrics()}
    compute_map(gt, preds, metrics)

    assert metrics["cat"].ap50 == pytest.approx(1.0, abs=1e-6)
    assert np.isnan(metrics["dog"].ap50)
    assert np.isnan(metrics["dog"].ap75)
    assert np.isnan(metrics["dog"].ap50_95)

    # nanmean over all classes must equal the score of the evaluated class only
    assert np.nanmean([metrics["cat"].ap50, metrics["dog"].ap50]) == pytest.approx(1.0)


def test_compute_map_empty_images_count_as_fp() -> None:
    """Predictions on empty split images (no GT at all) must be counted as FP.

    Without split_image_names, empty images are invisible (they have no rows
    in gt_df) so their predictions are silently dropped, inflating AP.
    With split_image_names the detections on empty images must be counted as
    FPs and AP must fall below 1.0.

    The FP must be the *highest*-confidence prediction so it appears first in
    the confidence-sorted curve and genuinely lowers AP.  A low-confidence FP
    ranked after the TP cannot lower AP because recall is already at its max.
    """
    cols_gt = _GT_COLS
    gt = pd.DataFrame(
        [("img1", "cat", 0, 0, 100, 100, "val")],
        columns=cols_gt,
    )
    cols_p = _PRED_COLS
    preds = pd.DataFrame(
        [
            # FP first in confidence ranking so it sits before the TP on the P-R curve.
            ("img_empty", "cat", 10, 10, 110, 110, 0.99),  # FP — empty image, high conf
            ("img1", "cat", 0, 0, 100, 100, 0.50),  # TP — annotated image, lower conf
        ],
        columns=cols_p,
    )

    # Without split_image_names: img_empty is invisible, only TP is scored → AP = 1.0 (wrong).
    metrics_no_empty: dict[str, Metrics] = {"cat": Metrics()}
    compute_map(gt, preds, metrics_no_empty)
    assert metrics_no_empty["cat"].ap50 == pytest.approx(1.0, abs=1e-6)

    # With split_image_names: the high-confidence FP on img_empty is counted → AP = 0.5.
    metrics_with_empty: dict[str, Metrics] = {"cat": Metrics()}
    compute_map(gt, preds, metrics_with_empty, split_image_names=["img1", "img_empty"])
    assert metrics_with_empty["cat"].ap50 == pytest.approx(0.5, abs=1e-6)


# --- interp (101-point COCO) method tests ---


@pytest.mark.parametrize("method", ["continuous", "interp"])
def test_ap_perfect_detector_both_methods(method: APMethod) -> None:
    recall = np.array([0.1, 0.2, 0.5, 1.0])
    precision = np.array([1.0, 1.0, 1.0, 1.0])
    assert compute_ap(recall, precision, method) == pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize("method", ["continuous", "interp"])
def test_ap_zero_precision_both_methods(method: APMethod) -> None:
    recall = np.array([0.0, 0.5, 1.0])
    precision = np.array([0.0, 0.0, 0.0])
    assert compute_ap(recall, precision, method) == pytest.approx(0.0, abs=1e-6)


def test_ap_interp_empty_recall_returns_zero() -> None:
    # interp method must not crash on empty arrays (no predictions made)
    assert compute_ap(np.array([]), np.array([]), method="interp") == pytest.approx(0.0)


def test_ap_interp_in_unit_interval() -> None:
    rng = np.random.default_rng(0)
    recall = np.sort(rng.uniform(0, 1, 20))
    precision = rng.uniform(0, 1, 20)
    ap = compute_ap(recall, precision, method="interp")
    assert 0.0 <= ap <= 1.0


def test_compute_map_interp_perfect() -> None:
    gt, preds = _make_perfect_dataset()
    metrics: dict[str, Metrics] = {"cat": Metrics()}
    compute_map(gt, preds, metrics, method="interp")
    assert metrics["cat"].ap50 == pytest.approx(1.0, abs=1e-3)
    assert metrics["cat"].ap75 == pytest.approx(1.0, abs=1e-3)
    assert 0.0 <= metrics["cat"].ap50_95 <= 1.0


def test_compute_map_interp_all_fp() -> None:
    cols_gt = _GT_COLS
    gt = pd.DataFrame([("img1", "cat", 0, 0, 100, 100, "test")], columns=cols_gt)
    cols_p = _PRED_COLS
    preds = pd.DataFrame([("img1", "cat", 500, 500, 600, 600, 0.9)], columns=cols_p)
    metrics: dict[str, Metrics] = {"cat": Metrics()}
    compute_map(gt, preds, metrics, method="interp")
    assert metrics["cat"].ap50 == pytest.approx(0.0, abs=1e-3)


def test_compute_map_strategy_greedy_vs_iou_prior() -> None:
    """Greedy and iou_prior give different AP when confidence and IoU rankings disagree.

    One GT; pred_a has higher confidence but lower IoU than pred_b.
    Greedy: pred_a wins the GT (TP first) → AP=1.0 at IoU=0.5.
    IoU-prior: pred_b wins the GT (higher IoU) → pred_a is FP first in the
    confidence-sorted curve → AP=0.5.
    """
    cols_gt = _GT_COLS
    gt = pd.DataFrame([("img", "cat", 0, 0, 100, 100, "test")], columns=cols_gt)
    cols_p = _PRED_COLS
    preds = pd.DataFrame(
        [
            ("img", "cat", 0, 0, 80, 100, 0.9),  # IoU=0.80, high conf
            ("img", "cat", 0, 0, 100, 100, 0.5),  # IoU=1.00, low conf
        ],
        columns=cols_p,
    )

    m_greedy: dict[str, Metrics] = {"cat": Metrics()}
    compute_map(gt, preds, m_greedy, strategy="greedy")
    assert m_greedy["cat"].ap50 == pytest.approx(1.0, abs=1e-6)
    # Above 0.80 the second prediction can claim the GT, giving AP=0.5.
    assert m_greedy["cat"].ap50_95 == pytest.approx((7 + 3 * 0.5) / 10)

    m_iou: dict[str, Metrics] = {"cat": Metrics()}
    compute_map(gt, preds, m_iou, strategy="iou_prior")
    assert m_iou["cat"].ap50 == pytest.approx(0.5, abs=1e-3)


def test_iou_prior_assigns_once_per_image_across_ap_thresholds(monkeypatch: pytest.MonkeyPatch) -> None:
    gt = pd.DataFrame([(image, "cat", 0, 0, 20, 10, "test") for image in ("a", "b")], columns=_GT_COLS)
    preds = pd.DataFrame(
        [
            ("a", "cat", 0, 0, 10, 10, 0.9),  # wins the IoU 0.50 tie in a
            ("empty", "cat", 0, 0, 20, 10, 0.8),
            ("b", "cat", 0, 0, 15, 10, 0.7),  # survives through 0.75
            ("a", "cat", 10, 0, 20, 10, 0.6),
        ],
        columns=_PRED_COLS,
    )
    assign = ap_module.assign_iou_prior
    calls = 0

    def counted(matrix: np.ndarray, threshold: float) -> list[tuple[int, int]]:
        nonlocal calls
        calls += 1
        return assign(matrix, threshold)

    monkeypatch.setattr(ap_module, "assign_iou_prior", counted)
    metrics = {"cat": Metrics()}
    compute_map(gt, preds, metrics, ["a", "b", "empty"], strategy="iou_prior")

    # AP is 5/6 at 0.50, 1/6 at each of 0.55 through 0.75, then zero.
    assert metrics["cat"].ap50 == pytest.approx(5 / 6)
    assert metrics["cat"].ap75 == pytest.approx(1 / 6)
    assert metrics["cat"].ap50_95 == pytest.approx(1 / 6)
    assert calls == 2


def test_iou_prior_preserves_overlaps_just_below_threshold() -> None:
    gt = pd.DataFrame([("a", "cat", 0, 0, 20, 10, "test")], columns=_GT_COLS)
    # IoU (15 - 1e-7) / 20 rounds up to 0.75 if the overlap is stored in float32.
    preds = pd.DataFrame([("a", "cat", 1e-7, 0, 15, 10, 0.9)], columns=_PRED_COLS)
    metrics = {"cat": Metrics()}
    compute_map(gt, preds, metrics, strategy="iou_prior")
    assert metrics["cat"].ap75 == 0.0
    assert metrics["cat"].ap50_95 == pytest.approx(0.5)


def test_hungarian_rematches_when_a_higher_threshold_removes_pairs() -> None:
    gt = pd.DataFrame(
        [("a", "cat", 2, 0, 12, 10, "test"), ("a", "cat", 4, 0, 14, 10, "test")],
        columns=_GT_COLS,
    )
    preds = pd.DataFrame(
        [("a", "cat", 2, 0, 12, 10, 0.9), ("a", "cat", 0, 0, 10, 10, 0.8)],
        columns=_PRED_COLS,
    )
    metrics = {"cat": Metrics()}
    compute_map(gt, preds, metrics, strategy="hungarian")
    # Two IoU=2/3 matches maximise cardinality at 0.50. At 0.75 only the
    # perfect pair remains, even though neither box was paired with its twin.
    assert metrics["cat"].ap50 == pytest.approx(1.0)
    assert metrics["cat"].ap75 == pytest.approx(0.5)


def test_compute_map_strategy_hungarian_perfect() -> None:
    """Hungarian matching on a perfect detector yields AP=1.0."""
    gt, preds = _make_perfect_dataset()
    metrics: dict[str, Metrics] = {"cat": Metrics()}
    compute_map(gt, preds, metrics, strategy="hungarian")
    assert metrics["cat"].ap50 == pytest.approx(1.0, abs=1e-6)
    assert metrics["cat"].ap75 == pytest.approx(1.0, abs=1e-6)


def test_compute_map_strategy_hungarian_iou_optimal() -> None:
    """Hungarian picks the higher-IoU pred regardless of confidence (like iou_prior).

    One GT; pred_a has higher confidence but lower IoU than pred_b.
      greedy:    pred_a wins GT (confidence-sorted first) → TP at high conf → AP=1.0
      iou_prior: pred_b wins GT (higher IoU)              → FP at high conf → AP=0.5
      hungarian: pred_b wins GT (globally optimal)        → FP at high conf → AP=0.5
    """
    cols_gt = _GT_COLS
    gt = pd.DataFrame([("img", "cat", 0, 0, 100, 100, "test")], columns=cols_gt)
    cols_p = _PRED_COLS
    preds = pd.DataFrame(
        [
            ("img", "cat", 0, 0, 80, 100, 0.9),  # pred_a: IoU=0.80, high conf
            ("img", "cat", 0, 0, 100, 100, 0.5),  # pred_b: IoU=1.00, low conf
        ],
        columns=cols_p,
    )

    m_hungarian: dict[str, Metrics] = {"cat": Metrics()}
    compute_map(gt, preds, m_hungarian, strategy="hungarian")
    assert m_hungarian["cat"].ap50 == pytest.approx(0.5, abs=1e-3)


def test_ap_interp_lower_than_continuous_for_imperfect_curve() -> None:
    # For a non-trivial PR curve the two methods produce different values.
    # Neither is universally larger; we just verify they differ.
    recall = np.array([0.2, 0.4, 0.6, 0.8])
    precision = np.array([0.9, 0.7, 0.5, 0.3])
    ap_cont = compute_ap(recall, precision, method="continuous")
    ap_interp = compute_ap(recall, precision, method="interp")
    assert ap_cont != pytest.approx(ap_interp, abs=1e-4)


@pytest.mark.parametrize(
    ("recall", "precision", "expected"),
    [
        ([], [], 0.0),
        ([1.0], [1.0], 1.0),
        # Recall points 0.00–0.50 see precision 1, points 0.51–1.00 see 2/3.
        ([0.5, 0.5, 1.0], [1.0, 0.5, 2 / 3], (51 + 50 * 2 / 3) / 101),
        # Nothing reaches the points past 0.50.
        ([0.5], [1.0], 51 / 101),
    ],
)
def test_ultralytics_ap_averages_envelope_at_first_detection(
    recall: list[float], precision: list[float], expected: float
) -> None:
    assert compute_ap(np.array(recall), np.array(precision), method="ultralytics") == pytest.approx(expected)


def test_ultralytics_strategy_gives_the_object_to_the_confident_box() -> None:
    gt = pd.DataFrame([("img", "cat", 0, 0, 100, 100, "test")], columns=_GT_COLS)
    preds = pd.DataFrame(
        [("img", "cat", 0, 0, 85, 100, 0.005), ("img", "cat", 0, 0, 80, 100, 0.94)],  # IoU 0.85 and 0.80
        columns=_PRED_COLS,
    )
    ap50 = {}
    for strategy in ("ultralytics", "iou_prior"):
        metrics = {"cat": Metrics()}
        compute_map(gt, preds, metrics, method="ultralytics", strategy=strategy)
        ap50[strategy] = metrics["cat"].ap50
    assert ap50 == pytest.approx({"ultralytics": 1.0, "iou_prior": 0.5})


def test_ultralytics_strategy_ranks_equal_confidences_by_image_name() -> None:
    """Row order across images does not change AP; only image "a" holds the object."""
    gt = pd.DataFrame([("a", "cat", 0, 0, 100, 100, "test")], columns=_GT_COLS)
    rows = [("a", "cat", 0, 0, 100, 100, 0.5), *((f"b{i}", "cat", 0, 0, 100, 100, 0.5) for i in range(40))]
    images = ["a", *(f"b{i}" for i in range(40))]
    for order in (rows, rows[::-1]):
        metrics = {"cat": Metrics()}
        compute_map(
            gt, pd.DataFrame(order, columns=_PRED_COLS), metrics, images, method="ultralytics", strategy="ultralytics"
        )
        assert metrics["cat"].ap50 == pytest.approx(1.0)


def test_ultralytics_ap_reaches_recall_points_exactly() -> None:
    """Nine of ten objects found: recall 0.9 must count at the 0.90 point, which float32 recall misses."""
    gt = pd.DataFrame([(f"i{k}", "cat", 0, 0, 10, 10, "test") for k in range(10)], columns=_GT_COLS)
    preds = pd.DataFrame([(f"i{k}", "cat", 0, 0, 10, 10, 0.9 - k / 100) for k in range(9)], columns=_PRED_COLS)
    metrics = {"cat": Metrics()}
    compute_map(gt, preds, metrics, method="ultralytics", strategy="ultralytics")
    assert metrics["cat"].ap50 == pytest.approx(91 / 101)


def test_ultralytics_strategy_keeps_row_order_of_equal_confidences() -> None:
    """At each confidence the hits are listed before the misses, which fixes the precision-recall curve."""
    boxes = [(20 * k, 0, 20 * k + 10, 10) for k in range(400)]
    gt = pd.DataFrame([("img", "cat", *box, "test") for box in boxes[:200]], columns=_GT_COLS)
    scores = [0.9 if k % 2 else 0.5 for k in range(400)]
    preds = pd.DataFrame([("img", "cat", *box, s) for box, s in zip(boxes, scores, strict=True)], columns=_PRED_COLS)
    metrics = {"cat": Metrics()}
    compute_map(gt, preds, metrics, method="ultralytics", strategy="ultralytics")
    # 100 hits, 100 misses, 100 hits, 100 misses: precision 1 up to recall 0.50, then 2/3.
    assert metrics["cat"].ap50 == pytest.approx((51 + 50 * 2 / 3) / 101)


def test_ultralytics_strategy_ranks_categorical_image_names_as_text() -> None:
    gt = pd.DataFrame([("10", "cat", 0, 0, 10, 10, "test")], columns=_GT_COLS)
    preds = pd.DataFrame([("2", "cat", 0, 0, 10, 10, 0.5), ("10", "cat", 0, 0, 10, 10, 0.5)], columns=_PRED_COLS)
    preds["image_name"] = pd.Categorical(preds["image_name"], categories=["2", "10"])
    metrics = {"cat": Metrics()}
    compute_map(gt, preds, metrics, ["2", "10"], method="ultralytics", strategy="ultralytics")
    assert metrics["cat"].ap50 == pytest.approx(1.0)
