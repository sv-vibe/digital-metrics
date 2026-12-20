# Общая оценка и сравнение моделей

[English](./shared-evaluation.md) · **Русский** · [Latviešu](./shared-evaluation.lv.md)

Сравнивайте модели на одном наборе изображений, включая пустые кадры. Передайте фиксированные пороги и отдельно сохраните исходные и обработанные предсказания. Старый `compute_map` меняет объекты `Metrics` на месте и возвращает `None`. По умолчанию он использует непрерывное интегрирование, а `Evaluation` — интерполяцию.

## Оценка с фиксированными порогами

```python
from digital_metrics import evaluate_fixed

result = evaluate_fixed(
    ground_truth, prepared_predictions, unfiltered_predictions,
    classes=["defect"], thresholds={"defect": 0.7},
    split_image_names=["image-1", "empty-image"],
    iou_threshold=0.5, matching_strategy="greedy", ap_method="interp",
)
```

## Парная статистика и отчёт

```python
from digital_metrics import compare_paired

paired = compare_paired(
    baseline.gt_status, baseline.pred_status,
    candidate.gt_status, candidate.pred_status,
    images=["image-1", "empty-image"], classes=["defect"],
    iterations=10_000, seed=0, q=0.05,
)
```

```python
from pathlib import Path
from digital_metrics import render_evaluation

rendered = render_evaluation(
    result.metrics, ground_truth, result.cm, result.class_labels,
    suffix="test", path="metrics/",
    artifact_paths={"precision": Path("plots/precision-test.png")},
    caption="Model: detector\nTraining task: example",
)
```

## Подготовка данных и сравнение

```python
from digital_metrics import calibrate_frames, evaluate_fixed, prepare_evaluation, project_evidence

validation = prepare_evaluation(truth, predictions, images=val_images, split="val", deduplicate=True)
thresholds = calibrate_frames(validation, classes=classes, confidence_optimization="per_class")
population = prepare_evaluation(truth, predictions, images=test_images, split="test", deduplicate=True)
fixed = evaluate_fixed(
    population.ground_truth, population.predictions, population.ap_predictions,
    classes=classes, thresholds=thresholds, split_image_names=population.images,
)
evidence = project_evidence(population, fixed, thresholds=thresholds)
```

```python
from digital_metrics import compare_outcomes

tables = compare_outcomes(
    baseline, candidate, images=test_images,
    baseline_classes=set(baseline_vocabulary), candidate_classes=set(candidate_vocabulary),
    thresholds_baseline=baseline_thresholds, thresholds_candidate=candidate_thresholds,
    iterations=10_000, seed=0, q=0.05,
)
```

```python
from digital_metrics import mean_available_ap

ap50_95 = {"dent": 0.75, "crack": 0.0, "stain": None}
classes = ["crack", "dent", "unknown", "stain", "crack"]
assert mean_available_ap(ap50_95.get(name) for name in classes) == 0.25
assert mean_available_ap([None]) is None
```

[Все разделы](README.ru.md)
