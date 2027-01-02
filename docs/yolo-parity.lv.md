# Salīdzināšana ar YOLO

[English](./yolo-parity.md) · [Русский](./yolo-parity.ru.md) · **Latviešu**

Ar noklusējuma iestatījumiem `matching_strategy="ultralytics"` un `ap_method="ultralytics"` AP50, AP75 un AP50–95 tiem pašiem taisnstūriem sakrīt ar Ultralytics 8.4.219 un jaunākām versijām. Izņēmumi ir IoU, kas no sliekšņa atšķiras float32 noapaļošanas robežās, un viena attēla prognozes, kas nav sakārtotas dilstošā ticamības secībā. `model.val()` rezultāts var atšķirties, jo tas pats veic prognozēšanu un NMS, ierobežo taisnstūru skaitu attēlā un prognozes ar vienādu ticamību kārto citā attēlu secībā. Koordinātām jābūt pikseļos. Citas metodes, arī `iou_prior`, sakritību negarantē.

Lai salīdzinātu rezultātus, izmantojiet vienu vērtēšanas sistēmu, vienādus ievaddatus un vienādus prognožu ierobežojumus. COCO izmanto ne vairāk kā 100 prognozes attēlā katrai klasei, bet Ultralytics šāda ierobežojuma nav.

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
