# Backend-specific detection matching and AP

[English](./yolo-parity.md) · **Русский** · [Latviešu](./yolo-parity.lv.md)

Со значениями по умолчанию `matching_strategy="ultralytics"` и
`ap_method="ultralytics"` класс `Evaluation` даёт те же AP50, AP75 и AP50-95, что и
Ultralytics 8.4.219 и новее, для тех же рамок в пикселях и без установки Ultralytics.
Исключения: IoU, отличающийся от порога в пределах округления float32, и рамки
одного изображения, записанные не по убыванию уверенности. Ultralytics берёт их в
исходном порядке, а `Evaluation` сортирует. Результат `model.val()` может
отличаться, потому что он сам выполняет инференс, NMS и ограничивает число рамок на
изображение. Кроме того, он обходит изображения в другом порядке, а от него зависит
порядок равных уверенностей. Precision, recall и F1 рассчитываются в другой рабочей точке: см.
[определения метрик](metrics-definitions.ru.md).

Стратегии `greedy`, `iou_prior` и `hungarian`, а также методы AP `interp` и
`continuous` совпадения не гарантируют. TorchMetrics сопоставляет рамки по
уверенности, как COCO, и оставляет не более 100 рамок на изображение и класс.

For backend comparisons, score the same complete GT and prediction scope with
the same backend and installed backend version. Confidence filtering and NMS can
change matching, prediction ordering and the resulting AP curve. A threshold
only leaves AP unchanged in the optional backend APIs that explicitly compute AP
from the full prediction set while separately computing retained counts.

```python
from digital_metrics import Evaluation, ScoringConfig, PreprocessConfig

ev = Evaluation(
    preds_df, split_df, backend="ultralytics",
    scoring=ScoringConfig(confidence_optimization="per_class"),
    preprocessing=PreprocessConfig(),
)
ev(split="test", calibration_split="val")
```

Calibration selects an observed confidence and keeps every score `>=` that
threshold. It resolves equal objectives to the highest threshold. Thresholded
P/R/F1 carry observed TP/FP/FN; unthresholded backend summary readouts are not
observed counts. COCO limits retained detections to 100 per image/class; this
limit is not imposed on Ultralytics input DataFrames.

See [the detailed explanation](why_prf1_differs.ru.md) and
[dated verification](review-remediation-2026-10-04.md). The small checked-in CSVs
are synthetic examples; historical dataset aggregate parity claims are not
asserted to be reproducible from them.


Ultralytics `per_class` calibration uses deterministic coordinate ascent on the
realized whole-image macro-F1 when mixed-class IoU ties couple thresholds. Other
thresholds stay fixed during each sweep; candidates are the current class's
observed scores plus the highest dataset score. Sweeps repeat until no coordinate
improves, preferring higher thresholds on equal objectives. This guarantees a
coordinate-local optimum on that grid, without exhaustive joint optimality.
Global scalar calibration and independent COCO per-class calibration remain exact
on their observed-score grids. Cached IoUs and affected-image updates keep the
coordinate search from rematching unrelated images at every candidate.
