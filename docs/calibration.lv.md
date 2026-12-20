# Pārliecības sliekšņa izvēle

[English](./calibration.md) · [Русский](./calibration.ru.md) · **Latviešu**

Nosakiet sliekšņus validācijas kopā un izmantojiet tos testa kopā. Vienam attēlam nedrīkst būt vienāds nosaukums abās kopās. Var izvēlēties atsevišķu slieksni katrai klasei vai vienu visām klasēm.

```python
ev = Evaluation(preds_df, split_df, iou_threshold=0.5)
ev(split="test", calibration_split="val")
```

```python
from digital_metrics import Evaluation, ConfidenceOptimization

# Default: one threshold per class, each maximising that class's F1
ev = Evaluation(preds_df, split_df, confidence_optimization="per_class")

# YOLO-style: a single threshold shared by all classes
ev = Evaluation(preds_df, split_df, confidence_optimization="global")
ev(split="test", calibration_split="val")
```

[Visas tēmas](README.lv.md)
