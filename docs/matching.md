[← Documentation index](README.md)

# Box matching strategies

**English** · [Русский](./matching.ru.md) · [Latviešu](./matching.lv.md)

```python
from digital_metrics import Evaluation, MatchingStrategy

# Default: the most confident matching prediction gets the object, as in Ultralytics
ev = Evaluation(preds_df, split_df, matching_strategy="ultralytics")

ev = Evaluation(preds_df, split_df, matching_strategy="greedy")
ev = Evaluation(preds_df, split_df, matching_strategy="iou_prior")
ev = Evaluation(preds_df, split_df, matching_strategy="hungarian")
```

Every strategy pairs boxes of the same class only. They differ in which
prediction gets an object that several predictions overlap:

| Strategy | Which prediction gets the object |
|---|---|
| `"ultralytics"` (default) | The most confident one. Each prediction takes its highest-IoU free object. AP ranks equal confidences by image name, then row order. |
| `"greedy"` | The same pairs as `"ultralytics"`. AP keeps the order of equal confidences used before `"ultralytics"` was added. |
| `"iou_prior"` | The one with the highest IoU, whatever its confidence. |
| `"hungarian"` | The set of pairs with the most matches, then the highest total IoU. Use it to audit annotations. |

`"iou_prior"` was the default through 0.14 and was wrongly described as the
Ultralytics assignment. If an object is overlapped by a box with confidence 0.94
and IoU 0.80 and by a box with confidence 0.005 and IoU 0.85, `"iou_prior"` gives
it to the second box and counts the first as a false positive. AP, precision and
recall drop, most of all for models that return many low-confidence duplicates.
Do not compare its scores with Ultralytics or COCO scores. Use it only to
reproduce earlier results, together with `ap_method="interp"`.
