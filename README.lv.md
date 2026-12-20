# digital-metrics

[English](./README.md) · [Русский](./README.ru.md) · **Latviešu**

Novērtējiet objektu detektoru ar pandas anotāciju un prognožu tabulām. Iegūsiet katras klases rādītājus, kļūdu matricu, Excel pārskatus un ticamības intervālu diagrammas.

## Instalēšana

Python ≥ 3.12

```bash
uv pip install digital-metrics
# or
pip install digital-metrics
```

Papildu komponenti YOLO, COCO un ClearML atbalstam

```bash
uv pip install "digital-metrics[ultralytics]"
uv pip install "digital-metrics[torchmetrics]"
uv pip install "digital-metrics[clearml]"
```

## Pirmais novērtējums

Abās pandas tabulās iekļaujiet `image_name`, `instance_label`, `bbox_x_tl`, `bbox_y_tl`, `bbox_x_br`, `bbox_y_br`. Anotācijām pievienojiet `split` (`train`, `val` vai `test`), prognozēm — `confidence` no 0 līdz 1. Ja trūkst obligātas kolonnas vai pārliecības vērtības, rodas `ValueError`. Nezināmas klases tiek izlaistas ar brīdinājumu. Koena kappa aprēķinam vajadzīgi `image_width` un `image_height`.

```python
import pandas as pd
from digital_metrics import Evaluation

preds_df = pd.read_csv("predictions.csv", index_col=0)
split_df = pd.read_csv("ground_truth.csv", index_col=0)

ev = Evaluation(preds_df, split_df, iou_threshold=0.5)
ev(split="test", calibration_split="val")   # calibrate on val, report on test

for cls, m in ev.metrics.items():
    print(f"{cls}: P={m.precision:.3f}  R={m.recall:.3f}  F1={m.f1_score:.3f}  mAP50={m.ap50:.3f}")

print(ev.best_confidences)   # per-class confidence thresholds
print(ev.cm, ev.class_labels)  # confusion matrix
ev.get_dashboards(save_to_excel=True, path="dashboards")
```

[Darba sākšana](docs/getting-started.lv.md) · [Visas tēmas](docs/README.lv.md)

## Izstrāde

```bash
git clone https://github.com/sv-vibe/digital-metrics
cd digital-metrics
uv venv && uv sync

uv run ruff check . --fix
uv run ruff format .
uv run mypy src/
uv run pytest --cov=src/digital_metrics tests/
```
