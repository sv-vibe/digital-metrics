# Taisnstūru savietošana

[English](./matching.md) · [Русский](./matching.ru.md) · **Latviešu**

Izvēlieties, kā prognozes savienot ar anotācijām. Noklusējuma metode `iou_prior` dod priekšroku lielākam pārklājumam. Salīdzinot modeļus, saglabājiet vienu metodi un vienu IoU slieksni.

```python
from digital_metrics import Evaluation, MatchingStrategy

# Default: iou_prior (Ultralytics non-scipy style — IoU-sorted, label-aware)
ev = Evaluation(preds_df, split_df, matching_strategy="iou_prior")

# greedy (YOLO confidence-sorted) or hungarian (globally optimal, geometry-first)
ev = Evaluation(preds_df, split_df, matching_strategy="greedy")
ev = Evaluation(preds_df, split_df, matching_strategy="hungarian")
```

[Visas tēmas](README.lv.md)
