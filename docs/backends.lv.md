# Ārējās vērtēšanas sistēmas

[English](./backends.md) · [Русский](./backends.ru.md) · **Latviešu**

Izvēlieties `ultralytics`, ja rezultātus salīdzināsiet ar YOLO, vai `torchmetrics`, ja vajadzīgs COCO mAP. Abas papildu pakotnes instalē PyTorch. Vērtēšanai tiek izmantotas sākotnējās prognozes.

```python
from digital_metrics import compute_detection_metrics

gt_df = split_df[split_df["split"] == "test"]

# YOLO-comparable (Ultralytics' own ap_per_class)
yolo = compute_detection_metrics(gt_df, preds_df, backend="ultralytics")

# General COCO mAP (torchmetrics' MeanAveragePrecision)
coco = compute_detection_metrics(gt_df, preds_df, backend="torchmetrics")

for cls, m in yolo.items():
    print(f"{cls}: P={m.precision:.3f} R={m.recall:.3f} F1={m.f1:.3f} "
          f"mAP50={m.ap50:.3f} mAP50-95={m.ap50_95:.3f}")
```

```bash
# from a clone
uv sync --extra ultralytics
uv sync --extra torchmetrics

# or directly
uv pip install "digital-metrics[ultralytics]"
uv pip install "digital-metrics[torchmetrics]"
```

```python
from digital_metrics import Evaluation

ev = Evaluation(preds_df, split_df, backend="ultralytics")  # or "torchmetrics"
ev(split="test")

ev.detection_metrics   # raw dict[str, DetectionMetrics] from the backend
ev.metrics             # the same numbers adapted to native Metrics
ev.get_dashboards()    # works — built from the backend's results

# Or run a backend without switching the whole Evaluation over:
yolo = ev.compute_metrics_ultralytics(split="test")
coco = ev.compute_metrics_torchmetrics(split="test")
```

  ```python
  ev = Evaluation(preds_df, split_df, backend="ultralytics",
                  confidence_optimization="per_class")
  ev(split="test", calibration_split="val")   # calibrate on val, report on test
  ```

[Visas tēmas](README.lv.md)
