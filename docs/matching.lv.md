# Taisnstūru savietošana

[English](./matching.md) · [Русский](./matching.ru.md) · **Latviešu**

Izvēlieties, kā prognozes savienot ar anotācijām. Noklusējuma metode `ultralytics` objektu piešķir ticamākajai atbilstošajai prognozei, tāpat kā Ultralytics. Salīdzinot modeļus, saglabājiet vienu metodi un vienu IoU slieksni.

```python
from digital_metrics import Evaluation, MatchingStrategy

# Default: the most confident matching prediction gets the object, as in Ultralytics
ev = Evaluation(preds_df, split_df, matching_strategy="ultralytics")

ev = Evaluation(preds_df, split_df, matching_strategy="greedy")
ev = Evaluation(preds_df, split_df, matching_strategy="iou_prior")
ev = Evaluation(preds_df, split_df, matching_strategy="hungarian")
```

Metode `greedy` veido tādus pašus pārus kā `ultralytics`, bet AP aprēķinā saglabā iepriekšējo secību prognozēm ar vienādu ticamību. Metode `hungarian` meklē vislabāko kopējo piešķīrumu.

Metode `iou_prior` objektu piešķir prognozei ar lielāko IoU un neņem vērā ticamību. Līdz versijai 0.14 (ieskaitot) tā bija noklusējuma metode un kļūdaini aprakstīta kā Ultralytics algoritms. Ja objektu pārklāj taisnstūris ar ticamību 0,94 un IoU 0,80 un taisnstūris ar ticamību 0,005 un IoU 0,85, objektu iegūst otrais, bet pirmais kļūst par FP. Tāpēc AP, precizitāte un pilnīgums samazinās, visvairāk modeļiem ar daudziem mazticamiem dublikātiem. Nesalīdziniet šos rezultātus ar Ultralytics vai COCO. Izmantojiet `iou_prior` kopā ar `ap_method="interp"` tikai agrāku rezultātu atkārtošanai.

[Visas tēmas](README.lv.md)
