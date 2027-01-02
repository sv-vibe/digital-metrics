# Rādītāju definīcijas

[English](./metrics-definitions.md) · [Русский](./metrics-definitions.ru.md) · **Latviešu**

IoU ir abu taisnstūru šķēluma laukums, dalīts ar apvienojuma laukumu. Precizitāte ir TP / (TP + FP), pilnīgums ir TP / (TP + FN), bet F1 ir abu rādītāju harmoniskais vidējais. AP raksturo precizitāti dažādās pilnīguma vērtībās. mAP ir vidējais AP pa klasēm. mAP50 izmanto IoU slieksni 0,50, savukārt mAP50–95 apkopo sliekšņus no 0,50 līdz 0,95 ar soli 0,05. Salīdzināšanai izmantojiet vienādu AP integrēšanas metodi.

mAP aprēķinam izmanto nefiltrētās prognozes neatkarīgi no P/R/F1 aprēķina. Katram attēlam un klasei IoU matricu aprēķina vienreiz. Ar `iou_prior` pārus izvēlas dilstošā IoU secībā pie sliekšņa 0,50. Paaugstinot slieksni, patur tikai tos pārus, kuru IoU sasniedz jauno slieksni. Ar pārējām metodēm pāri var mainīties, tāpēc tos nosaka no jauna katram slieksnim.

[Visas tēmas](README.lv.md)

## AP integrēšanas metodes izvēle

```python
from digital_metrics import Evaluation, APMethod

ev = Evaluation(preds_df, split_df, ap_method="ultralytics")

ev = Evaluation(preds_df, split_df, ap_method="interp")

ev = Evaluation(preds_df, split_df, ap_method="continuous")
```

Noklusējuma metode `ultralytics` ņem precizitātes apliecēju pirmajā prognozē, kas sasniedz katru no 101 pilnīguma punkta, un aprēķina vidējo. Tā atbilst Ultralytics 8.4.219 un jaunākām versijām. Metode `interp` interpolē 101 punktā un ir tuva Ultralytics versijām pirms 8.4.219, bet nesakrīt ar tām, bet `continuous` aprēķina laukumu zem pakāpju līknes.
