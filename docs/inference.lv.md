# Prognozes ar YOLO

[English](./inference.md) · [Русский](./inference.ru.md) · **Latviešu**

Ja jums ir modeļa svari, izmantojiet `Evaluation.predict_to_dataframe`. Anotāciju tabulas laukā `image_path` norādiet pilnu ceļu uz katru attēlu. Atsevišķs `data.yaml` nav vajadzīgs. Iegūto tabulu nododiet vērtēšanai.

```python
from digital_metrics import Evaluation

# Ground truth must carry an `image_path` column (full path to each image).
# Construct with preds_df=None, then generate predictions from the model:
ev = Evaluation(None, "ground_truth.csv", iou_threshold=0.5)
ev.predict_to_dataframe("best.pt", split="val")   # fills ev.preds_df
ev(split="val")                                    # evaluate as usual
```

[Visas tēmas](README.lv.md)
