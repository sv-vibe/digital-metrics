# Rādītāju definīcijas

[English](./metrics-definitions.md) · [Русский](./metrics-definitions.ru.md) · **Latviešu**

IoU ir abu taisnstūru šķēluma laukums, dalīts ar apvienojuma laukumu. Precizitāte ir TP / (TP + FP), pilnīgums ir TP / (TP + FN), bet F1 ir abu rādītāju harmoniskais vidējais. AP raksturo precizitāti dažādās pilnīguma vērtībās. mAP ir vidējais AP pa klasēm. mAP50 izmanto IoU slieksni 0,50, savukārt mAP50–95 apkopo sliekšņus no 0,50 līdz 0,95 ar soli 0,05. Salīdzināšanai izmantojiet vienādu AP integrēšanas metodi.

[Visas tēmas](README.lv.md)

## AP integrēšanas metodes izvēle

```python
from digital_metrics import Evaluation, APMethod

ev = Evaluation(preds_df, split_df, ap_method="interp")

ev = Evaluation(preds_df, split_df, ap_method="continuous")
```
