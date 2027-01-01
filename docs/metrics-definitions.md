[← Documentation index](README.md)

# Metric definitions

**English** · [Русский](./metrics-definitions.ru.md) · [Latviešu](./metrics-definitions.lv.md)

## Standard metrics (YOLO-compatible)

- **IoU** — `intersection_area / union_area`
- **TP** — IoU ≥ threshold, correct label, GT not yet matched (one match per GT)
- **FP** — no GT matched (IoU below threshold, or all candidates already taken)
- **FN** — GT box with no matching prediction
- **Precision** — `TP / (TP + FP)`
- **Recall** — `TP / (TP + FN)`
- **F1** — `2 * P * R / (P + R)`
- **perebrak** — `1 - precision` (domain term; false-positive rate)
- **nedobrak** — `1 - recall` (domain term; miss rate)
- **CI** — Wilson interval on precision / recall

## mAP

mAP uses unfiltered predictions (`_raw_preds_df`) **independently** of P/R/F1 matching.

- Sort predictions by descending confidence within each class.
- Compute each image's IoU matrix once per class for all ten thresholds from 0.50 to 0.95.
- With `iou_prior`, match in descending IoU order at 0.50. At each higher threshold,
  keep the pairs whose IoU reaches that threshold. With the other strategies,
  repeat matching at each threshold because the winning pairs can change.
- Accumulate TP and FP in confidence order to build a precision-recall curve at each threshold.
- **AP** — area under P-R curve, method configurable (see AP Methods below).
- **mAP50** — AP at IoU = 0.50
- **mAP75** — AP at IoU = 0.75
- **mAP50-95** — mean of AP over all 10 thresholds

Classes with **no GT instances in the evaluated split** receive `float("nan")`
for `ap50`, `ap75`, and `ap50_95` — not `0.0`. This allows `nanmean` to correctly
exclude absent classes from averages.

**Preprocessing split**: confidence filtering and NMS are applied to `self.preds_df`
(used for P/R/F1/CM), but `compute_map` always receives `self._raw_preds_df`
(unfiltered original predictions), matching the Ultralytics design.

## AP Methods (`APMethod`)

Three AP integration methods are available via `ap_method=` on `Evaluation`. The
`Evaluation` constructor defaults to `"ultralytics"`; the lower-level
`compute_map` still defaults to `"continuous"`.

- **`"ultralytics"`** (Evaluation default) — takes the precision envelope at the
  first detection that reaches each of 101 equally-spaced recall points and
  averages it. Points past the maximum recall count as zero. Equals Ultralytics
  8.4.219 and later.
- **`"interp"`** — the 101-point trapezoid that Ultralytics used before 8.4.219,
  with its sentinels (`mpre[0] = 1.0`, `mrec[-1] = recall[-1] + 1e-4`),
  integrates with `np.trapezoid` over 101 equally-spaced recall points. Returns
  0.0 on empty recall.
- **`"continuous"`** — VOC 2010+ rectangle-area integration. Prepends `(0, 0)`
  and appends `(1, 0)` sentinels, right-to-left precision envelope, sums rectangle
  areas at recall change points.

On the fixture dataset `interp` and `continuous` differ by ≤ 0.001 on mean mAP50.

## What is NOT identical to YOLO

Precision, recall, F1, and the confusion matrix are computed from `match_boxes`
which runs once at a single IoU threshold with optional confidence filtering and
label-aware TP classification. YOLO does not expose per-threshold P/R/F1 in the
same way. These metrics are intentionally custom. Do not try to make them
numerically match YOLO's console output.

## Choose an AP integration method

```python
from digital_metrics import Evaluation, APMethod

ev = Evaluation(preds_df, split_df, ap_method="interp")

ev = Evaluation(preds_df, split_df, ap_method="continuous")
```
