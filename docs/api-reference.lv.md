# Python API

[English](./api-reference.md) · [Русский](./api-reference.ru.md) · **Latviešu**

Nododiet prognožu un anotāciju tabulas konstruktoram `Evaluation`. Parametrus var apvienot konfigurācijas objektos. Pirms rezultātu nolasīšanas izpildiet vērtēšanu. Piemēros parādīti gan atsevišķi parametri, gan to grupas.

```python
Evaluation(
    preds_df: pd.DataFrame | str | None,   # DataFrame, CSV path, or None to predict first
    split_df: pd.DataFrame | str,
    iou_threshold: float = 0.5,
    preprocess: bool = False,       # deduplicate near-identical GT boxes
    skip_cohen_kappa: bool = True,  # kappa is expensive; enable only when needed
    matching_strategy: MatchingStrategy = "ultralytics",  # "ultralytics" | "greedy" | "iou_prior" | "hungarian"
    preprocess_preds_conf_threshold: float | None = None,
    preprocess_preds_nms_containment_threshold: float | None = None,
    preprocess_preds_nms_iou_threshold: float | None = None,
    ap_method: APMethod = "ultralytics",                 # "ultralytics" | "interp" | "continuous"
    confidence_optimization: ConfidenceOptimization = "per_class",  # "per_class" | "global"
    weights_path: str | None = None,   # YOLO weights to auto-predict from when preds_df is None
    backend: Backend | None = None,    # None = native; "ultralytics" | "torchmetrics"
    predict_kwargs: dict | None = None,  # extra model.predict(...) kwargs for the weights flow
    transliterated_labels: bool = False, # model predicts transliterated class names
    translit_match_cutoff: float = 0.8,  # fuzzy-match cutoff for the restoration above
)
```

```python
ev = Evaluation(None, "ground_truth.csv", weights_path="best.pt")
ev(split="val")   # predicts from best.pt, then evaluates
```

```python
from digital_metrics import Evaluation, ScoringConfig, PreprocessConfig, InferenceConfig

ev = Evaluation(
    preds_df,
    split_df,
    scoring=ScoringConfig(iou_threshold=0.5, matching_strategy="greedy"),
    preprocessing=PreprocessConfig(conf_threshold=0.25, nms_iou_threshold=0.5),
    inference=InferenceConfig(weights_path="best.pt", predict_kwargs={"imgsz": 1280}),
)
```

[Visas tēmas](README.lv.md)

## Visu rindu vērtēšana ar sliekšņu izvēli tajā pašā kopā

```python
ev(
    split="all",
    find_best_confs=True,
    calibration_split=None,
)
```
