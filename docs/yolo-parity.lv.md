# Salīdzināšana ar YOLO

[English](./yolo-parity.md) · [Русский](./yolo-parity.ru.md) · **Latviešu**

Metode `iou_prior` precīzi neatkārto Ultralytics validāciju. Lai salīdzinātu rezultātus, izmantojiet vienu vērtēšanas sistēmu, vienādus ievaddatus un vienādus prognožu ierobežojumus. COCO un Ultralytics atšķiras gan pāru atlasē, gan AP aprēķinā.

```python
from digital_metrics import Evaluation, ScoringConfig, PreprocessConfig

ev = Evaluation(
    preds_df, split_df, backend="ultralytics",
    scoring=ScoringConfig(confidence_optimization="per_class"),
    preprocessing=PreprocessConfig(),
)
ev(split="test", calibration_split="val")
```

[Visas tēmas](README.lv.md)
