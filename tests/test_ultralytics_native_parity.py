"""Native AP with the ``ultralytics`` strategy and AP method against the installed Ultralytics scorer."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("ultralytics", minversion="8.4.219")

from digital_metrics import Evaluation, compute_ultralytics_metrics  # noqa: E402

BOX = ["bbox_x_tl", "bbox_y_tl", "bbox_x_br", "bbox_y_br"]


def _crowded_split(seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Overlapping objects, many duplicates, tied confidences, empty images and shuffled image order."""
    rng = np.random.default_rng(seed)
    truth: list[tuple[object, ...]] = []
    predictions: list[tuple[object, ...]] = []
    for image in rng.permutation(40):
        name = f"image_{image}"
        boxes = []
        for _ in range(rng.integers(0, 6)):
            x, y = rng.uniform(0, 60, 2)
            width, height = rng.uniform(15, 50, 2)
            box, label = (x, y, x + width, y + height), str(rng.choice(["a", "b", "c"]))
            boxes.append((label, box))
            truth.append((name, label, *box, "test"))
        if not boxes:
            truth.append((name, None, np.nan, np.nan, np.nan, np.nan, "test"))
        found = []
        for label, box in [*boxes * 6, ("a", (0, 0, 30, 30)), ("b", (5, 5, 40, 40))]:
            jittered = np.array(box) + rng.normal(0, 4, 4)
            if jittered[2] - jittered[0] > 1 and jittered[3] - jittered[1] > 1:
                label = label if rng.random() > 0.1 else "c"
                found.append((name, label, *jittered, round(float(rng.uniform(0.01, 1)), 1)))
        # Ultralytics receives the boxes of an image in descending confidence.
        predictions.extend(sorted(found, key=lambda row: -float(row[-1])))
    return (
        pd.DataFrame(truth, columns=["image_name", "instance_label", *BOX, "split"]),
        pd.DataFrame(predictions, columns=["image_name", "instance_label", *BOX, "confidence"]),
    )


@pytest.mark.parametrize("seed", range(8))
def test_default_native_ap_equals_ultralytics(seed: int) -> None:
    truth, predictions = _crowded_split(seed)
    expected = compute_ultralytics_metrics(truth, predictions, split_image_names=truth["image_name"].unique().tolist())
    evaluation = Evaluation(predictions, truth)
    evaluation(split="test", find_best_confs=False)
    for label, metric in evaluation.metrics.items():
        for name in ("ap50", "ap75", "ap50_95"):
            assert getattr(metric, name) == pytest.approx(getattr(expected[label], name), abs=1e-9), (label, name)


@pytest.mark.parametrize("seed", range(3))
def test_iou_prior_is_not_ultralytics(seed: int) -> None:
    truth, predictions = _crowded_split(seed)
    expected = compute_ultralytics_metrics(truth, predictions, split_image_names=truth["image_name"].unique().tolist())
    evaluation = Evaluation(predictions, truth, matching_strategy="iou_prior", ap_method="ultralytics")
    evaluation(split="test", find_best_confs=False)
    assert all(metric.ap50 < expected[label].ap50 - 0.05 for label, metric in evaluation.metrics.items())
