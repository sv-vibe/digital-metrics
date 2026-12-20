# Darba sākšana

[English](./getting-started.md) · [Русский](./getting-started.ru.md) · **Latviešu**

Izmantojiet Python 3.12 vai jaunāku versiju. Pamatpakotnei nav vajadzīgs PyTorch. Izvēlieties vienu instalēšanas komandu un pēc vajadzības instalējiet papildu komponentus.

```bash
uv pip install digital-metrics
# or
pip install digital-metrics
```

```bash
uv pip install "digital-metrics[ultralytics]"
uv pip install "digital-metrics[torchmetrics]"
uv pip install "digital-metrics[clearml]"
```

## Ievaddati

Abās pandas tabulās iekļaujiet `image_name`, `instance_label`, `bbox_x_tl`, `bbox_y_tl`, `bbox_x_br`, `bbox_y_br`. Anotācijām pievienojiet `split` (`train`, `val` vai `test`), prognozēm — `confidence` no 0 līdz 1. Ja trūkst obligātas kolonnas vai pārliecības vērtības, rodas `ValueError`. Nezināmas klases tiek izlaistas ar brīdinājumu. Koena kappa aprēķinam vajadzīgi `image_width` un `image_height`.

```python
import pandas as pd
from digital_metrics import Evaluation

preds_df = pd.read_csv("predictions.csv", index_col=0)
split_df = pd.read_csv("ground_truth.csv", index_col=0)

ev = Evaluation(preds_df, split_df, iou_threshold=0.5)
ev(split="test", find_best_confs=True)

# Per-class metrics
for cls, m in ev.metrics.items():
    print(f"{cls}: P={m.precision:.3f}  R={m.recall:.3f}  F1={m.f1_score:.3f}  mAP50={m.ap50:.3f}")

# Confidence thresholds chosen to maximise per-class F1
print(ev.best_confidences)

# Confusion matrix
print(ev.cm)          # ndarray (n_classes+1, n_classes+1)
print(ev.class_labels)
```

[Visas tēmas](README.lv.md)
